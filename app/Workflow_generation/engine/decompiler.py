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


def _config(node: dict, *, strip_ids: bool) -> tuple[str, dict]:
    node_type, config = node["nodeTypeId"], dict(node.get("config") or {})
    if node_type == "flow-control.wait" and config.get("mode") == "Until resumed":
        node_type = "flow-control.approval"
        config = {k: config[k] for k in ("notifyEmail", "approvalScope", "approvalFields", "approvalMessage")
                  if k in config}
    if node_type == pf.AI:
        config["operation"] = _LEGACY_OPS.get(config.get("operation"), config.get("operation"))
        if config.get("inputType") == "File":
            config["inputType"] = "File / attachment"
        table = pf.AI_OPERATIONS.get(config.get("inputType"), {}).get(config["operation"])
        if table:
            keep = {"inputType", "operation", *table[0], *table[1]}
            config = {k: v for k, v in config.items() if k in keep and v not in ("", None)}
        return node_type, config
    defaults = pf.DEFAULTS.get(node_type, {})
    out = {}
    for key, value in config.items():
        if key in _DROP or key in ("conditions", "routes"):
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


def decompile(workflow: dict, *, anonymise: bool = True) -> dict:
    nodes = {n["key"]: n for n in workflow["nodes"]}
    out_edges: dict[str, list[dict]] = {}
    for edge in workflow["edges"]:
        out_edges.setdefault(edge["from"], []).append(edge)
    targets = {e["to"] for e in workflow["edges"]}
    root = next(k for k in nodes if k not in targets)

    def step_of(key: str) -> dict:
        node = nodes[key]
        node_type, config = _config(node, strip_ids=anonymise)
        step: dict[str, Any] = {"id": key, "node": node_type, "name": node.get("name") or node_type}
        if node_type in ("flow-control.if", "flow-control.filter"):
            step.update(_when(node["config"].get("conditions", [])))
        if config:
            step["config"] = config
        return step

    def walk(key: str | None) -> tuple[list[dict], str | None]:
        """Steps from ``key`` until the chain ends or reaches a join."""
        steps: list[dict] = []
        while key is not None:
            if nodes[key]["nodeTypeId"] == pf.JOIN:
                return steps, key
            step = step_of(key)
            steps.append(step)
            edges = out_edges.get(key, [])
            errors = [e for e in edges if e["kind"] == "ERROR"]
            if errors:
                step["on_error"] = walk(errors[0]["to"])[0]
            main = [e for e in edges if e["kind"] == "MAIN"]
            routes = sorted((e for e in edges if e["kind"] == "ROUTE"), key=lambda e: e.get("routeOrder") or 0)
            if step["node"] not in pf.BRANCHING:
                key = main[0]["to"] if main else None
                continue
            joins: list[str] = []

            def branch(target: str) -> list[dict]:
                sub, join = walk(target)
                if join:
                    joins.append(join)
                return sub

            if step["node"] == "flow-control.if":
                for edge in routes:
                    step["then" if edge["routeLabel"] == "true" else "else"] = branch(edge["to"])
            else:
                by_label = {e["routeLabel"]: e["to"] for e in routes}
                step["routes"] = []
                for route in nodes[key]["config"].get("routes", []):
                    target = by_label.get(route["label"])
                    step["routes"].append({"label": route["label"], **_when(route.get("conditions", [])),
                                           "steps": branch(target) if target else []})
            if not joins:
                return steps, None
            join = joins[0]
            after = out_edges.get(join, [])
            if not after:
                steps.append(step_of(join))
                return steps, None
            rest, outer = walk(after[0]["to"])
            steps.append(step_of(join))
            return steps + rest, outer
        return steps, None

    chain, _ = walk(root)
    spec = {"name": workflow["name"], "trigger": chain[0], "steps": chain[1:]}
    return scrub(spec) if anonymise else spec
