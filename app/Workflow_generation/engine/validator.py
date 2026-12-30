"""Semantic checks on a compiled workflow.

Every error message is written so it can be handed straight back to the model:
it says what is wrong, on which step, and what would be accepted.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import platform as pf
from .compiler import Compiled, Issue

_REF = re.compile(r"\{\{node:([^/{}]+)/([^{}]+?)\}\}")
_ANY_BRACES = re.compile(r"\{\{(?!node:)[^{}]*\}\}")


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)


def _ancestors(workflow: dict) -> dict[str, set[str]]:
    parents: dict[str, list[str]] = {}
    for edge in workflow["edges"]:
        parents.setdefault(edge["to"], []).append(edge["from"])
    out: dict[str, set[str]] = {}
    for node in workflow["nodes"]:  # nodes are in topological order
        key = node["key"]
        out[key] = set()
        for parent in parents.get(key, []):
            out[key] |= {parent} | out.get(parent, set())
    return out


def validate(compiled: Compiled, request: str = "") -> Compiled:
    workflow = compiled.workflow
    if not workflow:
        return compiled
    nodes = {n["key"]: n for n in workflow["nodes"]}
    ancestors = _ancestors(workflow)

    def error(code: str, message: str, key: str | None = None) -> None:
        compiled.errors.append(Issue(code, message, key))

    def warn(code: str, message: str, key: str | None = None) -> None:
        compiled.warnings.append(Issue(code, message, key))

    for key, node in nodes.items():
        for text in _strings(node["config"]):
            if node["nodeTypeId"] != "code.run-code" and _ANY_BRACES.search(text):
                error("BAD_REFERENCE", f"'{key}': '{_ANY_BRACES.search(text).group(0)}' is not a valid "
                      "reference. Write {{node:<step id>/<output path>}}.", key)
            for source_key, path in _REF.findall(text):
                source = nodes.get(source_key)
                if source is None:
                    error("UNKNOWN_REFERENCE", f"'{key}' references step '{source_key}', which does not exist. "
                          f"Existing step ids: {', '.join(nodes)}.", key)
                elif source_key not in ancestors[key]:
                    error("NOT_UPSTREAM", f"'{key}' references '{source_key}', which does not run before it "
                          "(it is later or on a parallel branch). Reference an earlier step.", key)
                else:
                    problem = _path_problem(source, path.strip())
                    if problem:
                        error("BAD_OUTPUT_PATH", f"'{key}' uses {{{{node:{source_key}/{path}}}}}: {problem}", key)

    _check_structure(workflow, nodes, ancestors, error, warn, request)
    return compiled


def _path_problem(source: dict, path: str) -> str | None:
    """Why ``path`` cannot be read from ``source``; None when it can (or is unknowable)."""
    node_type, config = source["nodeTypeId"], source["config"]
    head, _, rest = path.partition(".")
    if node_type == pf.AI:
        if head != "Intelligence":
            return "AI results are read under Intelligence.Result."
        field, _, prop = rest.partition(".")
        if field != "Result":
            return None if field in ("SchemaValid", "FileName", "Pages", "Warnings", "Model", "RequestId") \
                else "use Intelligence.Result, Intelligence.SchemaValid or Intelligence.FileName."
        shape = pf.AI_OPERATIONS[config["inputType"]][config["operation"]][2]
        prop = prop.split(".")[0].split("[")[0]
        if not prop:
            return None
        if shape == "text":
            return "this operation returns plain text; use Intelligence.Result with nothing after it."
        if shape == "label":
            return None if prop in ("label", "confidence", "reason") \
                else "classification returns only Result.label, Result.confidence and Result.reason."
        try:
            schema = json.loads(config.get("schema") or "{}")
        except ValueError:
            return None
        properties = schema.get("properties") or {}
        if properties and prop not in properties:
            return f"the schema declares only: {', '.join(properties)}."
        return None
    if node_type == "form.on-submit":
        labels = [f["label"] for f in config.get("fields", [])]
        if head == "Submitted":
            return None
        if head != "Form" or (rest and rest not in labels):
            return f"form values are read as Form.<label>; labels are: {', '.join(labels)}."
        return None
    if node_type == "webhook.on-request":
        return None if head in ("Body", "Headers", "Query", "Raw") else "webhook data is under Body.<field>."
    if node_type == "schedule.every":
        return None if head == "Schedule" else "a schedule provides only Schedule.RunAt and Schedule.Timestamp."
    if node_type in pf.MAIL_TRIGGERS:
        have = pf.TRIGGER_FIELDS
        field = rest.split(".")[0]
        if node_type.startswith("outlook"):  # also accepts Graph's own casing
            have = tuple(h.lower() for h in have)
            field = field.lower()
        if head == "Message" and field in have:
            return None
        provider = node_type.split(".")[0]
        return (f"the trigger does not provide '{path}'. To read the body, add a {provider}.get-email step "
                "(target 'By ID', messageId = the trigger's Message.Id) and reference its Message.Body.")
    if node_type == "google-sheets.get-data":
        return None if head in ("Sheet_Data", "Row_Number") else "sheet columns are read as Sheet_Data.<column>."
    if node_type == "flow-control.approval":
        return None  # items pass through with Approval.Decision added
    if node_type == "code.run-code":
        script = str(config.get("jsCode") or config.get("pythonCode") or "")
        # Only scripts that build every output object literally can be checked.
        passes_items_on = re.search(r"\bjson\s*:\s*(?!\{)|\.\.\.|return\s+(?!\[\s*\{)", script)
        if passes_items_on or head in ("Response", "binary"):
            return None
        if not re.search(rf"\b{re.escape(head)}\b", script):
            return f"the script never returns a field named '{head}'."
    return None


def _check_structure(workflow: dict, nodes: dict, ancestors: dict, error, warn, request: str) -> None:
    types = {k: n["nodeTypeId"] for k, n in nodes.items()}
    children: dict[str, list[str]] = {}
    for edge in workflow["edges"]:
        children.setdefault(edge["from"], []).append(edge["to"])

    def descendants(key: str) -> list[str]:
        return [k for k in nodes if key in ancestors[k]]

    for key, node in nodes.items():
        node_type = node["nodeTypeId"]
        upstream = {types[a] for a in ancestors[key]}
        if node_type == "flow-control.approval":
            after = descendants(key)
            gated = any(types[k] == "flow-control.if" and "Approval.Decision" in json.dumps(nodes[k]["config"])
                        for k in after)
            if after and not gated:
                # Continuing regardless is legitimate unless the request cares about the outcome.
                cares = re.search(r"\breject|\bif approved|\bonce approved|\bafter approval|\bapproved\b", request.lower())
                (error if cares else warn)("APPROVAL_NOT_CHECKED", f"Rejected items would continue after approval '{key}'. Follow it "
                      f"with a flow-control.if: [\"{{{{node:{key}/Approval.Decision}}}}\", \"is equal to\", "
                      "\"approved\"] and put the approved actions in 'then'.", key)
        if node_type.endswith(".reply-email"):
            provider = node_type.split(".")[0]
            if not upstream & set(pf.MAIL_SOURCES[provider]) and not node["config"].get("messageId"):
                error("NOTHING_TO_REPLY_TO", f"'{key}' replies to a {provider} message but none is upstream. "
                      f"Use {provider}.send-message instead.", key)
        reads_file = (node_type == pf.AI and node["config"].get("inputType") != "Text")
        if reads_file and not upstream & {"webhook.on-request", "form.on-submit", "http.api-request",
                                          "transform.convert-to-file", "code.run-code",
                                          *pf.MAIL_SOURCES["gmail"], *pf.MAIL_SOURCES["outlook"]}:
            warn("NO_FILE_SOURCE", f"'{key}' reads a file, but no earlier step obviously provides one.", key)
        if node_type == pf.JOIN and sum(e["to"] == key for e in workflow["edges"]) < 2:
            warn("SINGLE_INPUT_JOIN", f"Join '{key}' merges only one branch.", key)


#: (pattern in the request, node ids that satisfy it, what to tell the model)
_INTENTS = (
    (r"\brouter\b", ("flow-control.router",), "a Router"),
    (r"\bjoin\b|\bmerge the (?:paths|routes|branches)\b", ("flow-control.join",), "a Join"),
    (r"\bloop\b|\bin batches\b", ("flow-control.loop",), "a Loop node"),
    (r"\bwait node\b|\bpause for \d", ("flow-control.wait",), "a Wait node"),
    (r"\bcode (?:node|step)\b", ("code.run-code",), "a Code node"),
    (r"\bapproval\b", ("flow-control.approval",), "an Approval step"),
    (r"\bsplit out\b|\bsplit the (?!flow|path|workflow)(?:\w+ )?(?:array|items|list)\b|\bsplit the line items\b", ("transform.split-out",), "a Split Out step"),
    (r"\baggregate step\b|\btransform aggregate\b", ("transform.aggregate",), "an Aggregate step"),
    (r"\bcsv\b.*\bfile\b|\bcsv file\b|\bconvert .{0,40}\bcsv\b", ("transform.convert-to-file",), "a Convert to File step"),
    (r"\bgoogle sheets?\b|\bspreadsheet\b", ("google-sheets.", "transform.read-spreadsheet", "transform.convert-to-file"), "a Google Sheets step"),
    (r"\bsap\b", ("sap.",), "a SAP step"),
    (r"\boutlook\b", ("outlook.",), "an Outlook step"),
    (r"\bgmail\b", ("gmail.",), "a Gmail step"),
    (r"\bhttp request\b|\bexternal api\b", ("http.",), "an HTTP request"),
    (r"\bcsrf\b", ("http.csrf-token",), "a CSRF token step"),
    (r"\bmuntq\b", ("muntq.",), "a MUNTQ AI operation"),
)


def intent_gaps(request: str, workflow: dict | None) -> list[str]:
    """Things the request names outright that the workflow does not contain."""
    if not workflow:
        return []
    from .normalize import clean_request

    used = [n["nodeTypeId"] for n in workflow["nodes"]]
    text = clean_request(request).lower()  # "x@gmail.com" is an address, not an app
    gaps = []
    for pattern, wanted, label in _INTENTS:
        if re.search(pattern, text) and not any(u == w or (w.endswith(".") and u.startswith(w))
                                                for u in used for w in wanted):
            gaps.append(f"The request mentions {label}, but the workflow has none.")
    return gaps


def unresolved_requirements(workflow: dict | None) -> list[str]:
    """Placeholders still waiting for a real value (the editor's counterpart to the compiler's list)."""
    out: list[str] = []
    for node in (workflow or {}).get("nodes", []):
        key, config = node["key"], node.get("config") or {}
        if node["nodeTypeId"].startswith("google-sheets.") and "spreadsheetId" in config \
                and not str(config["spreadsheetId"]).strip():
            out.append(f"Select the spreadsheet for step '{key}'.")
        for name in ("to", "cc", "bcc", "notifyEmail"):
            if "@example.com" in str(config.get(name) or ""):
                out.append(f"Set the real address for '{name}' on step '{key}' (placeholder: {config[name]}).")
        if "example.com" in str(config.get("url") or "") and "@" not in str(config.get("url")):
            out.append(f"Verify the URL of step '{key}'.")
        for name, value in config.items():
            if isinstance(value, str) and "REPLACE_WITH" in value and name != "url":
                out.append(f"Set {name} on step '{key}'.")
    return out
