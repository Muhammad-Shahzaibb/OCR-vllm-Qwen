"""Turn a hand-exported workflow JSON back into the nested spec language.

Used to build the few-shot example library from the manual workflows, and by
the tests to prove the spec language can express every one of them.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import platform as pf

_EMAIL = re.compile(r"\b([A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_DROP = {"drive", "searchMethod", "headerRow", "cc", "bcc", "replyTo", "senderName", "simplifyJson",
         "tableFrom", "tableColumns", "options", "outputFields", "triggerOn", "output", "maxEmails",
         "includeAttachmentNames", "maxAttachmentMb", "attachmentTypes", "rawFilter", "filters",
         "customCss", "ipAllowlist", "redirectUrl", "waitTab", "retryOnFail", "onError", "compact",
         "overwriteRegardless", "resource", "failOnInvalidSchema"}
_LEGACY_OPS = {"Extract": "Extract (with AI)", "Parse / extract": "Extract (with AI)",
               "Classify": "Classify file (with AI)"}


def scrub(value: Any) -> Any:
    """Examples must never leak real addresses or document ids into new workflows."""
    if isinstance(value, str):
        value = _EMAIL.sub(lambda m: f"{'team' if '.' in m.group(1) else m.group(1)}@example.com", value)
        # Smoke-test endpoints in the exports would teach the model to use them.
        value = re.sub(r"https?://(?:127\.0\.0\.1(?::\d+)?|localhost(?::\d+)?|jsonplaceholder\.typicode\.com|"
                       r"httpbin\.org|httpstat\.us)", "https://api.example.com", value)
        return value
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    return value


def _when(groups: list) -> dict:
    if not groups:
        return {}
    any_of = len(groups) > 1 and all(len(g["rules"]) == 1 for g in groups)
    rows = [[r["left"], r["operator"], r.get("right", "")] for g in groups for r in g["rules"]]
    out: dict[str, Any] = {"when": rows}
    if any_of:
        out["match"] = "any"
    return out


class ShapeError(ValueError):
    """The graph cannot be expressed as a nested spec (and so cannot be edited safely)."""


def _config(node: dict, *, strip_ids: bool, keep_all: bool = False) -> tuple[str, dict]:
    node_type, config = node["nodeTypeId"], dict(node.get("config") or {})
    if node_type == "flow-control.wait" and config.get("mode") == "Until resumed" and not keep_all:
        node_type = "flow-control.approval"
        config = {k: config[k] for k in ("notifyEmail", "approvalScope", "approvalFields", "approvalMessage")
                  if k in config}
    if node_type == pf.AI:
        config["operation"] = _LEGACY_OPS.get(config.get("operation"), config.get("operation"))
        if config.get("inputType") == "File":
            config["inputType"] = "File / attachment"
        table = pf.AI_OPERATIONS.get(config.get("inputType"), {}).get(config["operation"])
        if table and not keep_all:
            keep = {"inputType", "operation", *table[0], *table[1]}
            config = {k: v for k, v in config.items() if k in keep and v not in ("", None)}
        else:
            config = {k: v for k, v in config.items() if v not in ("", None, [])
                      and not (k == "failOnInvalidSchema" and v is True)
                      and not (k == "onError" and v in ("Route to error handler", "Stop scenario"))}
        return node_type, config
    defaults = pf.DEFAULTS.get(node_type, {})
    out = {}
    for key, value in config.items():
        if key in ("conditions", "routes"):
            continue
        if key == "onError" and value in ("Route to error handler", "Stop scenario"):
            continue
        if key in _DROP and not (keep_all and key not in ("onError", "retryOnFail", "compact", "customCss")):
            continue
        if key == "spreadsheetId" and strip_ids and "{{" not in str(value):
            continue
        if value in ("", None, []) or (key in defaults and value == defaults[key] and key != "pollMode"):
            continue
        if node_type == "schedule.every" or node_type in pf.MAIL_TRIGGERS:
            mode = config.get("pollMode")
            if key == "cron" and mode != "Custom (Cron)":
                continue
            if key == "pollWeekday" and mode != "Every Week":
                continue
            if key == "pollDayOfMonth" and mode != "Every Month":
                continue
            if key in ("pollHour", "pollMinute") and mode in ("Every Minute", "Custom (Cron)"):
                continue
        if (key == "skipCsrf" and value is False) or (key == "rawBody" and value == "{}"):
            continue
        if node_type == "flow-control.wait" and key.startswith(("schedule", "daily", "time", "mode")):
            continue
        out[key] = value
    return node_type, out


class _Walker:
    """Reads a graph as nested steps, refusing anything it cannot reproduce."""

    def __init__(self, workflow: dict, *, anonymise: bool, keep_all: bool):
        self.nodes = {n["key"]: n for n in workflow["nodes"]}
        self.out: dict[str, list[dict]] = {}
        self.into: dict[str, list[dict]] = {}
        for edge in workflow["edges"]:
            self.out.setdefault(edge["from"], []).append(edge)
            self.into.setdefault(edge["to"], []).append(edge)
        self.anonymise, self.keep_all = anonymise, keep_all
        self.order: list[str] = []

    def step_of(self, key: str) -> dict:
        if key in self.order:
            raise ShapeError(f"'{key}' is reached by more than one path without a Join, or sits in a loop.")
        self.order.append(key)
        node = self.nodes[key]
        node_type, config = _config(node, strip_ids=self.anonymise, keep_all=self.keep_all)
        step: dict[str, Any] = {"id": key, "node": node_type, "name": node.get("name") or node_type}
        if node_type in ("flow-control.if", "flow-control.filter"):
            step.update(_when((node.get("config") or {}).get("conditions", [])))
        if config:
            step["config"] = config
        return step

    def walk(self, key: str | None) -> tuple[list[dict], str | None]:
        """Steps from ``key`` until the chain ends (None) or reaches a join that is not ours (its key)."""
        steps: list[dict] = []
        while key is not None:
            if key not in self.nodes:
                raise ShapeError(f"An edge points at '{key}', which is not a node.")
            if self.nodes[key]["nodeTypeId"] == pf.JOIN and key not in self.order:
                return steps, key
            step = self.step_of(key)
            steps.append(step)
            edges = self.out.get(key, [])
            errors = [e for e in edges if e["kind"] == "ERROR"]
            if errors:
                step["on_error"] = self.walk(errors[0]["to"])[0]
            main = [e for e in edges if e["kind"] == "MAIN"]
            routes = sorted((e for e in edges if e["kind"] == "ROUTE"), key=lambda e: e.get("routeOrder") or 0)
            if len(main) > 1:
                raise ShapeError(f"'{key}' has {len(main)} outgoing connections. Use a Router for parallel work.")
            if step["node"] not in pf.BRANCHING:
                if routes:
                    raise ShapeError(f"'{key}' has branch connections but is not an If or Router.")
                key = main[0]["to"] if main else None
                continue
            if main:
                raise ShapeError(f"'{key}' is a branching node and cannot have a plain outgoing connection.")

            began = len(self.order)
            joins: list[str] = []

            def branch(target: str) -> list[dict]:
                sub, join = self.walk(target)
                if join:
                    joins.append(join)
                return sub

            if step["node"] == "flow-control.if":
                for edge in routes:
                    step["then" if edge["routeLabel"] == "true" else "else"] = branch(edge["to"])
            else:
                by_label = {e["routeLabel"]: e["to"] for e in routes}
                step["routes"] = []
                for route in (self.nodes[key].get("config") or {}).get("routes", []):
                    target = by_label.get(route["label"])
                    step["routes"].append({"label": route["label"], **_when(route.get("conditions", [])),
                                           "steps": branch(target) if target else []})
            if not joins:
                return steps, None
            if len(set(joins)) > 1:
                raise ShapeError(f"The branches of '{key}' end at different Join nodes.")
            join = joins[0]
            inside = {key, *self.order[began:]}
            if any(e["from"] not in inside for e in self.into.get(join, [])):
                return steps, join  # the join is shared with an enclosing branch
            after = self.out.get(join, [])
            if len(after) > 1:
                raise ShapeError(f"Join '{join}' has more than one outgoing connection.")
            steps.append(self.step_of(join))
            key = after[0]["to"] if after else None
        return steps, None


def decompile_detailed(workflow: dict, *, anonymise: bool = True, keep_all: bool = False,
                       is_trigger=None) -> tuple[dict, list[list[dict]]]:
    """Return ``(spec, unattached)``; ``unattached`` holds chains that are not connected to the trigger.

    ``keep_all`` keeps every non-default setting (editing a real workflow); ``is_trigger(node_type)`` picks
    the root by type, otherwise it is the first node nothing points at.  Raises ShapeError.
    """
    walker = _Walker(workflow, anonymise=anonymise, keep_all=keep_all)
    nodes, into = walker.nodes, walker.into
    if is_trigger:
        roots = [k for k, n in nodes.items() if is_trigger(n["nodeTypeId"])]
        if len(roots) != 1:
            raise ShapeError("A workflow must have exactly one trigger; this one has %d." % len(roots))
        root = roots[0]
        if into.get(root):
            raise ShapeError("The trigger has an incoming connection.")
    else:
        root = next(k for k in nodes if k not in into)
    chain, leftover = walker.walk(root)
    if leftover:
        raise ShapeError(f"A Join ('{leftover}') is reached before any branch.")
    unattached: list[list[dict]] = []
    for key in nodes:
        if key not in walker.order and not any(e["from"] not in walker.order for e in into.get(key, [])
                                                if e["from"] in nodes) and not into.get(key):
            steps, stop = walker.walk(key)
            unattached.append(steps)
            if stop:
                raise ShapeError(f"Loose steps run into the Join '{stop}'. Connect or delete them.")
    missing = [k for k in nodes if k not in walker.order]
    if missing:
        raise ShapeError("These steps cannot be placed in the flow: " + ", ".join(missing[:6]))
    spec = {"name": workflow.get("name") or "Workflow", "trigger": chain[0], "steps": chain[1:]}
    if anonymise:
        return scrub(spec), scrub(unattached)
    return spec, unattached


def decompile(workflow: dict, *, anonymise: bool = True) -> dict:
    return decompile_detailed(workflow, anonymise=anonymise)[0]
