"""Compile a nested workflow *spec* (what the model writes) into workflow JSON.

The spec is a tree, so the model never writes edges, positions, lanes or join
wiring -- and therefore cannot get them wrong:

    {"name": str, "trigger": step, "steps": [step, ...]}
    step = {"id", "node", "name", "config",
            "when": [[left, operator, right], ...], "match": "all"|"any",
            "then": [...], "else": [...],                  # flow-control.if
            "routes": [{"label", "when", "match", "steps"}],  # flow-control.router
            "on_error": [...]}                              # any step

Steps that follow a branching step in the same list run after the branches are
joined; the join node is inserted automatically.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from . import platform as pf
from .catalog import Catalog

_COL_W, _ROW_H, _X0, _Y0 = 320, 200, 80, 120
_REF = re.compile(r"\{\{\s*(?:node\s*:\s*)?([A-Za-z0-9_\-]+)\s*[/]\s*([^{}]+?)\s*\}\}")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@dataclass
class Issue:
    code: str
    message: str
    node_key: str | None = None
    edge: str | None = None


@dataclass
class Compiled:
    workflow: dict[str, Any] | None = None
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    #: node key -> the (normalised) spec step it was built from
    steps: dict[str, dict[str, Any]] = field(default_factory=dict)


def slug(text: str, fallback: str = "step") -> str:
    out = re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")
    return out[:48].strip("-") or fallback


def _as_list(value: Any) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


class Compiler:
    def __init__(self, catalog: Catalog, *, request: str = "", preserve_ids: bool = False,
                 lenient: bool = False, keep_single_joins: bool = False):
        """``preserve_ids`` keeps step ids verbatim as node keys (editing an existing workflow);
        ``lenient`` keeps nodes whose type is unavailable (reporting an error) so the graph stays whole."""
        self.catalog = catalog
        self.request = request
        self.preserve_ids = preserve_ids
        self.lenient = lenient
        self.keep_single_joins = keep_single_joins
        #: With no request text (tests, tooling) literal values are left alone.
        self.guard_literals = bool(request)

    # ------------------------------------------------------------------ #
    def compile(self, spec: Any, *, name: str | None = None) -> Compiled:
        self.result = Compiled()
        self.nodes: list[dict[str, Any]] = []
        self.edges: list[dict[str, Any]] = []
        self.ids: dict[str, str] = {}
        self.column: dict[str, int] = {}
        if not isinstance(spec, dict) or not isinstance(spec.get("trigger"), dict):
            self._error("NO_TRIGGER", "The spec must be an object with a 'trigger' step object.")
            return self.result
        steps = spec.get("steps")
        if not isinstance(steps, list):
            self._error("NO_STEPS", "'steps' must be a list.")
            return self.result

        trigger = spec["trigger"]
        self._assign_ids([trigger, *steps])
        key = self._add_node(trigger, [], "main", _Y0, is_trigger=True)
        if key:
            self._sequence(steps, [(key, "MAIN", None, None)], "main", _Y0, False)
        if len(self.nodes) < 2:
            self._error("EMPTY_WORKFLOW", "The workflow needs a trigger and at least one action.")
        if not self.nodes:
            return self.result

        self._finish_binary_inputs()
        for node in self.nodes:
            node["config"] = self._rewrite_refs(node["config"])
        self.result.workflow = {
            "muntqScenario": 1,
            "exportedAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "name": (name or str(spec.get("name") or "Generated workflow")).strip()[:200],
            "credentialsRemoved": [],
            "nodes": self.nodes,
            "edges": self.edges,
        }
        return self.result

    # ------------------------------------------------------------------ #
    def _error(self, code: str, message: str, node: str | None = None) -> None:
        self.result.errors.append(Issue(code, message, node))

    def _warn(self, code: str, message: str, node: str | None = None) -> None:
        self.result.warnings.append(Issue(code, message, node))

    def _need(self, text: str) -> None:
        if text not in self.result.unresolved:
            self.result.unresolved.append(text)

    def _walk(self, steps: list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            yield step
            for child in ("then", "else", "on_error"):
                yield from self._walk(_as_list(step.get(child)))
            config = step.get("config")
            nested = config.get("routes") if isinstance(config, dict) else None
            for route in _as_list(step.get("routes") or nested):
                if isinstance(route, dict):
                    yield from self._walk(_as_list(route.get("steps")))

    def _assign_ids(self, steps: list) -> None:
        used: set[str] = set()
        for step in self._walk(steps):
            raw = str(step.get("id") or step.get("name") or step.get("node") or "step")
            base = raw if self.preserve_ids and step.get("id") and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", raw) \
                else slug(raw)
            key, n = base, 1
            while key in used:
                n += 1
                key = f"{base}-{n}"
            if n > 1 and step.get("id"):
                self._error("DUPLICATE_ID", f"Two steps use id '{raw}'. Step ids must be unique.")
            used.add(key)
            step["_key"] = key
            self.ids.setdefault(raw, key)
        self.used_keys = used

    def _new_key(self, base: str) -> str:
        key, n = base, 1
        while key in self.used_keys:
            n += 1
            key = f"{base}-{n}"
        self.used_keys.add(key)
        return key

    # -- graph -------------------------------------------------------------
    def _add_node(self, step: dict, incoming: list, lane: str, y: int, *, is_trigger: bool = False) -> str | None:
        node_type = str(step.get("node") or step.get("nodeTypeId") or "")
        key = step.get("_key") or self._new_key(slug(node_type))
        node = self.catalog.get(node_type)
        if node is None:
            self._error("UNKNOWN_NODE", f"Step '{key}' uses node '{node_type}', which is not an available node. "
                        "Replace it with a node from the node reference.", key)
            if not self.lenient:
                return None
            node = {"name": step.get("name") or node_type}  # keep the graph whole; the error stays
        if self.catalog.get(node_type) is None:
            pass
        elif is_trigger and not node.get("isTrigger"):
            self._error("BAD_TRIGGER", f"'{node_type}' is not a trigger node.", key)
        if self.catalog.get(node_type) is not None and not is_trigger and node.get("isTrigger"):
            self._error("EXTRA_TRIGGER", f"'{node_type}' is a trigger and cannot be used inside steps. "
                        "A workflow has exactly one trigger.", key)
        config = dict(step.get("config") or {}) if self.catalog.get(node_type) is None \
            else self._config(node_type, step, key)
        if node_type.endswith(".get-email") and not step.get("note"):
            step["note"] = ("Fetches the full message. The mail trigger only provides sender, subject and "
                            "attachments, so steps that read the email text need this.")
        column = 1 + max((self.column[p[0]] for p in incoming), default=-1)
        self.column[key] = column
        self.result.steps[key] = step
        self.nodes.append({
            "key": key,
            "nodeTypeId": node_type,
            "position": len(self.nodes),
            "x": _X0 + _COL_W * column,
            "y": y,
            "laneKey": lane,
            "note": step.get("note") or None,
            "name": str(step.get("name") or node.get("name") or key),
            "config": config,
            "credentialType": self._credential(node_type, config),
        })
        for source, kind, label, order in incoming:
            self.edges.append({"from": source, "to": key, "kind": kind,
                               "routeLabel": label, "routeOrder": order, "conditions": None})
        return key

    def _credential(self, node_type: str, config: dict) -> str | None:
        if node_type.startswith("http.") and config.get("authType", "None") == "None":
            return None
        return self.catalog.credential(node_type)

    def _height(self, steps: list) -> int:
        height = 1
        for step in steps:
            if not isinstance(step, dict):
                continue
            branches = self._branches(step)
            if branches:
                height = max(height, sum(self._height(b[1]) for b in branches))
        return height

    def _branches(self, step: dict) -> list[tuple[str, list, dict]]:
        node_type = step.get("node")
        if node_type == "flow-control.if":
            return [("true", _as_list(step.get("then")), step), ("false", _as_list(step.get("else")), step)]
        if node_type == "flow-control.router":
            routes = step.get("routes") or (step.get("config") or {}).get("routes") or []
            return [(str(r.get("label") or f"Route {i + 1}"), _as_list(r.get("steps")), r)
                    for i, r in enumerate(routes) if isinstance(r, dict)]
        return []

    def _sequence(self, steps: list, incoming: list, lane: str, y: int, continues: bool) -> list:
        """Add ``steps`` after ``incoming``; return the open ends of the chain."""
        index = 0
        while index < len(steps):
            step = steps[index]
            index += 1
            if not isinstance(step, dict):
                self._error("BAD_STEP", "Every step must be an object.")
                continue
            node_type = step.get("node")
            if node_type == pf.JOIN and len(incoming) < 2 and not self.keep_single_joins:
                continue  # nothing to merge: the join would be a no-op
            key = self._add_node(step, incoming, lane, y)
            if key is None:
                continue
            incoming = [(key, "MAIN", None, None)]
            if step.get("on_error"):
                self._node(key)["config"]["onError"] = "Route to error handler"
                self._sequence(_as_list(step["on_error"]), [(key, "ERROR", None, None)],
                               "error", y + _ROW_H, False)
            if node_type not in pf.BRANCHING:
                if step.get("then") or step.get("else") or step.get("routes"):
                    self._error("BAD_BRANCH", f"'{key}' is not an If or Router, so it cannot have branches.", key)
                continue

            has_more = index < len(steps)
            branches = self._branches(step)
            if node_type == "flow-control.router" and len(branches) < 2:
                self._error("ROUTER_ROUTES", f"Router '{key}' needs at least two routes.", key)
            if not any(b[1] for b in branches):
                self._error("EMPTY_BRANCHES", f"'{key}' has no steps in any branch.", key)
            labels = [b[0] for b in branches]
            if len(set(labels)) != len(labels):
                self._error("DUPLICATE_ROUTE", f"Router '{key}' repeats a route label.", key)

            tails: list = []
            heights = [self._height(b[1]) for b in branches]
            top = y - (sum(heights) - 1) * _ROW_H // 2
            for order, ((label, sub, _), height) in enumerate(zip(branches, heights)):
                branch_y = top + (height - 1) * _ROW_H // 2
                top += height * _ROW_H
                start = [(key, "ROUTE", label, order)]
                if not sub:
                    if not (has_more or continues):
                        continue
                    # The branch does nothing but must still reach what follows.
                    sub = [{"node": "code.run-code", "name": f"Pass through ({label})",
                            "_key": self._new_key(f"continue-{slug(label)}"),
                            "config": {"jsCode": "return $input.all();"}}]
                tails += self._sequence(sub, start, label, branch_y, has_more or continues)
            incoming = tails
            if has_more and len(tails) > 1:
                following = steps[index] if isinstance(steps[index], dict) else {}
                if following.get("node") != pf.JOIN:
                    join_key = self._add_node(
                        {"node": pf.JOIN, "name": "Join branches", "_key": self._new_key(f"join-{key}")},
                        tails, lane, y)
                    incoming = [(join_key, "MAIN", None, None)]
        return incoming

    def _node(self, key: str) -> dict:
        return next(n for n in self.nodes if n["key"] == key)

    # -- configuration -----------------------------------------------------
    def _config(self, node_type: str, step: dict, key: str) -> dict:
        supplied = dict(step.get("config") or {})
        for name in ("when", "match", "then", "else", "on_error"):  # structure belongs beside config
            if name in supplied and step.get(name) is None:
                step[name] = supplied[name]
            supplied.pop(name, None)
        config = json.loads(json.dumps(pf.DEFAULTS.get(node_type, {})))
        allowed = self.catalog.input_keys(node_type)
        for name in list(supplied):
            if name not in allowed:
                self._warn("UNKNOWN_CONFIG_KEY", f"Dropped unsupported setting '{name}' on '{key}'.", key)
                supplied.pop(name)
        for name, value in list(supplied.items()):
            if value is None:
                supplied.pop(name)
                continue
            sheet_headers = name == "headers" and node_type.startswith("google-sheets.")  # a Yes/No select
            if name in pf.KV_KEYS and not sheet_headers:
                supplied[name] = self._kv(value, key, name)
            elif name in pf.JSON_TEXT_KEYS and isinstance(value, (dict, list)):
                supplied[name] = json.dumps(value, indent=2, ensure_ascii=False)
            elif isinstance(config.get(name), str) and isinstance(value, (int, float)) and not isinstance(value, bool):
                supplied[name] = str(value)
            options = self.catalog.options(node_type, name)
            if options and name not in ("operation", "inputType") and isinstance(supplied[name], str):
                match = next((o for o in options if o.lower() == supplied[name].strip().lower()), None)
                if match is None:
                    self._error("BAD_OPTION", f"'{key}'.{name} must be one of: {', '.join(options)}.", key)
                else:
                    supplied[name] = match

        if node_type == pf.AI:
            return self._ai_config(supplied, key)
        config.update(supplied)

        if node_type == "schedule.every" or node_type in pf.MAIL_TRIGGERS:
            self._schedule(config, supplied, key)
        if node_type in ("flow-control.if", "flow-control.filter"):
            raw = step.get("when") if step.get("when") is not None else config.get("conditions")
            config["conditions"] = self._conditions(raw, step.get("match"), key)
            if not config["conditions"]:
                self._error("NO_CONDITION", f"'{key}' needs a 'when' list of [left, operator, right].", key)
        if node_type == "flow-control.router":
            config["routes"] = [
                {"label": label,
                 "conditions": self._conditions(
                     route.get("when") if route.get("when") is not None else route.get("conditions"),
                     route.get("match"), key)}
                for label, _, route in self._branches(step)
            ]
        if node_type == "form.on-submit":
            self._form(config, step, key)
        if node_type == "http.api-request":
            if config.get("includeResponse") and "includeResponse" not in config["options"]:
                config["options"] = [*config["options"], "includeResponse"]
        if node_type == "gmail.get-email" or node_type == "outlook.get-email":
            if "{{" in str(config.get("messageId", "")) and "target" not in supplied:
                config["target"] = "By ID"
        if node_type == "gmail.get-email" and config["target"] == "Search":
            config.pop("messageId", None)

        self._literals(node_type, config, key)
        self._required(node_type, config, key)
        return config

    def _ai_config(self, supplied: dict, key: str) -> dict:
        kind = str(supplied.get("inputType") or "").strip().lower()
        input_type = {"file": "File / attachment", "file / attachment": "File / attachment",
                      "attachment": "File / attachment", "text": "Text", "image": "Image"}.get(kind)
        if input_type is None:
            input_type = "Text" if supplied.get("sourceText") else "File / attachment"
        wanted = str(supplied.get("operation") or "").strip().lower()
        operations = pf.AI_OPERATIONS[input_type]
        operation = next((o for o in operations if o.lower() == wanted), None)
        if operation is None:
            stem = wanted.split("(")[0].strip()
            aliases = {
                "extract": "Extract (with AI)", "parse / extract": "Extract (with AI)",
                "classify": "Classify text (with AI)" if input_type == "Text" else "Classify file (with AI)",
                "classify file": "Classify file (with AI)", "classify text": "Classify text (with AI)",
                "summarize": "Rewrite (with AI)" if input_type == "Text" else "Summarize (with AI)",
                "rewrite": "Rewrite (with AI)", "analyze": "Analyze (with AI)", "ocr": "OCR (raw text)",
                "document q&a": "Document Q&A",
            }
            operation = aliases.get(stem)
            if operation == "Rewrite (with AI)" and stem == "summarize":
                supplied.setdefault("style", supplied.get("instruction") or "Summarize the text concisely, "
                                    "keeping the important facts and names.")
        if operation not in operations:
            self._error("BAD_AI_OPERATION", f"'{key}': inputType '{input_type}' supports only: "
                        f"{', '.join(operations)}.", key)
            operation = next(iter(operations))
        required, optional, shape = operations[operation]
        config = {"inputType": input_type, "operation": operation}
        for name in required + optional:
            value = supplied.get(name)
            if name in required and not str(value or "").strip():
                self._error("AI_MISSING_INPUT", f"'{key}' ({input_type} / {operation}) needs config.{name}.", key)
            if value not in (None, ""):
                config[name] = ", ".join(map(str, value)) if name == "labels" and isinstance(value, list) else value
        if input_type != "Text":
            config.setdefault("attachmentKey", "")
        if shape == "schema":
            config["failOnInvalidSchema"] = bool(supplied.get("failOnInvalidSchema", True))
            self._check_schema(config.get("schema"), key)
        if supplied.get("onError"):
            config["onError"] = supplied["onError"]
        return config

    def _check_schema(self, schema: Any, key: str) -> None:
        if not schema:
            return
        try:
            parsed = json.loads(schema)
            if not isinstance(parsed, dict) or not (parsed.get("properties") or parsed.get("items")):
                raise ValueError("it declares no properties")
        except (ValueError, TypeError) as exc:
            self._error("BAD_SCHEMA", f"'{key}'.schema is not a usable JSON Schema: {exc}.", key)

    def _kv(self, value: Any, key: str, name: str) -> list:
        if isinstance(value, dict):
            pairs = list(value.items())
        else:
            pairs = []
            for row in _as_list(value):
                if isinstance(row, (list, tuple)) and len(row) >= 2:
                    pairs.append((row[0], row[1]))
                elif isinstance(row, dict) and ({"key", "name", "column", "field"} & set(row)):
                    label = next(row[k] for k in ("key", "name", "column", "field") if k in row)
                    pairs.append((label, row.get("value", "")))
                elif isinstance(row, dict) and len(row) == 1:
                    pairs.extend(row.items())
                elif isinstance(row, str):
                    pairs.append((row, row))
                else:
                    self._error("BAD_ROWS", f"'{key}'.{name} must be a list of [name, value] pairs.", key)
        return [[str(k), v if isinstance(v, str) else json.dumps(v)] for k, v in pairs]

    def _conditions(self, raw: Any, match: Any, key: str) -> list:
        if not raw:
            return []
        rows = _as_list(raw)
        if isinstance(rows[0], str):  # a single bare [left, op, right]
            rows = [rows]

        def rule(row: Any) -> dict:
            if isinstance(row, dict):
                left, op, right = row.get("left"), row.get("operator"), row.get("right", "")
            else:
                left, op, right = (list(row) + ["", "", ""])[:3]
            op = str(op or "").strip().lower()
            op = pf.OPERATOR_ALIASES.get(op, op)
            if op not in pf.OPERATORS:
                self._error("BAD_OPERATOR", f"'{key}': unknown operator '{op}'. Use: {', '.join(pf.OPERATORS)}.", key)
            if "{{" not in str(left):
                self._error("LITERAL_CONDITION", f"'{key}': the left side '{left}' must be a "
                            "{{node:<id>/<path>}} reference to an earlier step.", key)
            if isinstance(right, bool):
                right = "true" if right else "false"
            return {"left": str(left), "operator": op,
                    "right": "" if op in pf.VALUELESS_OPERATORS or right is None else str(right)}

        if isinstance(rows[0], dict) and "rules" in rows[0]:  # already platform shape
            return [{"combinator": g.get("combinator", "AND"), "rules": [rule(r) for r in g["rules"]]}
                    for g in rows]
        rules = [rule(r) for r in rows]
        if str(match or "all").lower() == "any":
            return [{"combinator": "AND", "rules": [r]} for r in rules]
        return [{"combinator": "AND", "rules": rules}]

    def _schedule(self, config: dict, supplied: dict, key: str) -> None:
        cron = str(supplied.get("cron") or "").strip()
        if cron and "pollMode" not in supplied:
            config["pollMode"] = "Custom (Cron)"
        mode = config["pollMode"]
        for name in ("pollHour", "pollMinute", "pollWeekday", "pollDayOfMonth"):
            config[name] = str(config[name])
        hour, minute = config["pollHour"], config["pollMinute"]
        days = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
        if mode == "Custom (Cron)":
            if len(cron.split()) != 5:
                self._error("BAD_CRON", f"'{key}' uses Custom (Cron) and needs a five-field cron.", key)
            return
        config["cron"] = {
            "Every Minute": "0 */2 * * *",  # unused by the platform in this mode
            "Every Hour": f"{minute} * * * *",
            "Every Day": f"{minute} {hour} * * *",
            "Every Week": f"{minute} {hour} * * {days.index(config['pollWeekday']) if config['pollWeekday'] in days else 1}",
            "Every Month": f"{minute} {hour} {config['pollDayOfMonth']} * *",
            "Every X minutes": f"*/{minute} * * * *",
        }.get(mode, config["cron"])

    def _form(self, config: dict, step: dict, key: str) -> None:
        fields = []
        for item in _as_list(config.get("fields")):
            if isinstance(item, str):
                item = {"label": item}
            if not isinstance(item, dict) or not str(item.get("label") or "").strip():
                self._error("BAD_FIELD", f"'{key}': every form field needs a label.", key)
                continue
            fields.append({**item, "type": item.get("type") or "Short text",
                           "required": bool(item.get("required", True)),
                           "options": _as_list(item.get("options"))})
        config["fields"] = fields
        if not fields:
            self._error("NO_FIELDS", f"Form '{key}' needs at least one field in config.fields.", key)
        config["title"] = config.get("title") or str(step.get("name") or "Request form")
        config["path"] = config.get("path") or slug(config["title"])

    def _literals(self, node_type: str, config: dict, key: str) -> None:
        """Never let the model invent ids or addresses the person did not give."""
        if "spreadsheetId" in config:
            value = str(config["spreadsheetId"])
            if "{{" not in value:
                if value and self.guard_literals and value not in self.request:
                    value = ""
                config["spreadsheetId"] = value
                if not value:
                    self._need(f"Select the spreadsheet for step '{key}'.")
        for name in ("to", "cc", "bcc", "notifyEmail"):
            value = str(config.get(name) or "")
            if not value or "{{" in value:
                continue
            for address in _EMAIL.findall(value):
                domain = address.split("@")[1].lower()
                if domain != "example.com" and self.guard_literals and address.lower() not in self.request.lower():
                    value = value.replace(address, f"{address.split('@')[0]}@example.com")
            if "@" not in value:
                value = f"{slug(value)}@example.com"
            config[name] = value
            if "@example.com" in value:
                self._need(f"Set the real address for '{name}' on step '{key}' (placeholder: {value}).")

    def _required(self, node_type: str, config: dict, key: str) -> None:
        def missing(name: str) -> bool:
            return not str(config.get(name) or "").strip() and not isinstance(config.get(name), list)

        def placeholder(name: str, value: str, what: str) -> None:
            if missing(name):
                config[name] = value
                self._need(f"Set {what} on step '{key}'.")

        if node_type in ("gmail.send-message", "outlook.send-message"):
            placeholder("to", "recipient@example.com", "the recipient")
        if node_type == "flow-control.approval":
            placeholder("notifyEmail", "approver@example.com", "the approver's address")
        if node_type in ("http.api-request", "http.csrf-token"):
            placeholder("url", "https://api.example.com/replace-me", "the real URL")
            url = str(config["url"])
            if "example.com" in url or (self.guard_literals and url.split("{{")[0] not in self.request):
                self._need(f"Verify the URL of step '{key}'.")
        if node_type == "sap.system":
            placeholder("odataService", "REPLACE_WITH_ODATA_SERVICE", "the SAP OData service")
            placeholder("entitySet", "REPLACE_WITH_ENTITY_SET", "the SAP entity set")
            if config["operation"] != "Get records" and missing("record"):
                self._error("MISSING_INPUT", f"'{key}' needs config.record (the JSON to write).", key)
            if config["operation"] == "Update record" and missing("recordKey"):
                self._error("MISSING_INPUT", f"'{key}' needs config.recordKey.", key)
        if node_type in ("sap.create-record", "sap.get-record"):
            placeholder("servicePath", "/sap/opu/odata/sap/REPLACE_WITH_SERVICE/EntitySet", "the SAP service path")
        wanted = {
            "gmail.send-message": ("subject", "message"), "outlook.send-message": ("subject", "message"),
            "gmail.reply-email": ("body",), "outlook.reply-email": ("body",),
            "google-sheets.get-data": ("sheetName",), "google-sheets.add-row": ("sheetName",),
            "google-sheets.update-row": ("sheetName",), "google-sheets.delete-sheet": ("sheetName",),
            "google-sheets.create-spreadsheet": ("title",), "google-sheets.create-sheet": ("title",),
            "sap.create-record": ("record",), "transform.split-out": ("field",),
        }.get(node_type, ())
        for name in wanted:
            if missing(name):
                self._error("MISSING_INPUT", f"'{key}' ({node_type}) needs config.{name}.", key)
        if node_type == "code.run-code":
            body = "pythonCode" if config.get("language") == "Python" else "jsCode"
            if missing(body):
                self._error("MISSING_INPUT", f"'{key}' needs config.{body}.", key)
        if node_type == "transform.edit-fields" and not config.get("assignments"):
            self._error("MISSING_INPUT", f"'{key}' needs config.assignments.", key)

    # -- post-processing ---------------------------------------------------
    def _finish_binary_inputs(self) -> None:
        """A step reading a file needs the source to actually download it."""
        needs_file = any(
            (n["nodeTypeId"] == pf.AI and n["config"].get("inputType") != "Text")
            or n["nodeTypeId"] == "transform.read-spreadsheet"
            or n["config"].get("attachmentFields") not in (None, "")
            for n in self.nodes)
        if not needs_file:
            return
        for node in self.nodes:
            node_type, config = node["nodeTypeId"], node["config"]
            if node_type in pf.MAIL_TRIGGERS:
                config["downloadAttachments"] = True
                config["hasAttachment"] = True
            elif node_type in ("gmail.get-email", "outlook.get-email"):
                config["downloadAttachments"] = True
            elif node_type == "webhook.on-request":
                config["acceptFiles"] = True

    def _rewrite_refs(self, value: Any) -> Any:
        if isinstance(value, str):
            def repl(match: re.Match) -> str:
                ref, path = match.group(1), match.group(2)
                return "{{node:%s/%s}}" % (self.ids.get(ref, ref), path)
            return _REF.sub(repl, value)
        if isinstance(value, list):
            return [self._rewrite_refs(v) for v in value]
        if isinstance(value, dict):
            return {k: self._rewrite_refs(v) for k, v in value.items()}
        return value
