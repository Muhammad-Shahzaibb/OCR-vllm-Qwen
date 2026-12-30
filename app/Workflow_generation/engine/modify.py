"""Editing an existing workflow safely (no model calls in here).

    prepare()  check the input, turn it into the nested spec the model edits, and
               prove the spec compiles back to the very same graph
    merge()    rebuild the workflow from the edited spec, copying every node the
               model did not change verbatim from the original
    diff()     what changed, for the response and for the reviewer

The guarantee: nodes the model leaves alone keep every byte they had, including
fields this backend knows nothing about (selected credentials, UI state).
"""

from __future__ import annotations

import copy
import json
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from . import platform as pf
from .catalog import Catalog
from .compiler import Compiled, Compiler
from .decompiler import ShapeError, decompile_detailed
from .validator import validate

_STRUCTURE = ("then", "else", "on_error", "steps", "routes", "id", "note")
_SECRET_KEY = re.compile(r"secret|passw(?:or)?d|token|api[-_ ]?key|authorization|bearer|private[-_ ]?key|credential", re.I)
_MASK = "***"


class WorkflowInputError(ValueError):
    """The workflow sent for modification cannot be used; ``code`` is the API error code."""

    def __init__(self, code: str, message: str, problems: list[str] | None = None):
        super().__init__(message)
        self.code, self.problems = code, problems or []


# -- comparing steps -----------------------------------------------------------
def canon(value: Any) -> Any:
    """Normal form for comparing settings: 5 == "5", empties vanish."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value.replace("\r\n", "\n")
    if isinstance(value, (list, tuple)):
        return [canon(v) for v in value]
    if isinstance(value, dict):
        return {k: canon(v) for k, v in value.items() if v not in (None, "", [], {}) and not str(k).startswith("_")}
    return value


def _when_of(step: dict) -> Any:
    return canon({"when": step.get("when"), "match": None if step.get("match") in (None, "all") else step["match"]})


def _routes_of(step: dict) -> Any:
    return canon([[r.get("label"), _when_of(r)] for r in step.get("routes") or [] if isinstance(r, dict)])


def fingerprint(step: dict) -> Any:
    """Everything about a step except its place in the tree and its children."""
    body = {k: v for k, v in step.items() if k not in _STRUCTURE and not k.startswith("_")
            and k not in ("when", "match")}
    body["when"] = _when_of(step)
    body["routes"] = _routes_of(step)
    body["has_error_path"] = bool(step.get("on_error"))
    return canon(body)


def index_steps(spec: dict) -> dict[str, dict]:
    found: dict[str, dict] = {}

    def walk(steps: Any) -> None:
        for step in steps or []:
            if not isinstance(step, dict):
                continue
            if step.get("id") and step["id"] not in found:
                found[step["id"]] = step
            for child in ("then", "else", "on_error"):
                walk(step.get(child))
            for route in step.get("routes") or []:
                if isinstance(route, dict):
                    walk(route.get("steps"))

    walk([spec.get("trigger")])
    walk(spec.get("steps"))
    return found


def mask_secrets(value: Any, key: str = "") -> Any:
    """Copy of ``value`` safe to show the model: secret-looking settings become ***."""
    if isinstance(value, dict):
        return {k: mask_secrets(v, k) for k, v in value.items()}
    if isinstance(value, list):
        if len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], str) \
                and _SECRET_KEY.search(value[0]) and "{{" not in value[1] and value[1]:
            return [value[0], _MASK]
        return [mask_secrets(v, key) for v in value]
    if isinstance(value, str) and value and key != "tokenHeader" and _SECRET_KEY.search(key) and "{{" not in value:
        return _MASK
    return value


def unmask(new: Any, original: Any) -> Any:
    """Put real secret values back where the model echoed the mask."""
    if new == _MASK:
        return original if original is not None else new
    if isinstance(new, dict) and isinstance(original, dict):
        return {k: unmask(v, original.get(k)) for k, v in new.items()}
    if isinstance(new, list) and isinstance(original, list):
        out = []
        for row in new:
            if isinstance(row, list) and len(row) == 2 and row[1] == _MASK:
                match = next((o for o in original if isinstance(o, list) and o and o[0] == row[0]), None)
                out.append([row[0], match[1] if match else _MASK])
            else:
                out.append(row)
        return out
    return new


# -- input -----------------------------------------------------------------------
@dataclass
class Baseline:
    workflow: dict
    nodes: dict[str, dict]
    spec: dict                      # as the model sees it (secrets masked)
    unattached: list[list[dict]]
    compiled: Compiled              # the unmodified workflow, compiled and verified
    positions: dict[str, tuple[int, int]]
    problems: list[str] = field(default_factory=list)


def _edge_key(edge: dict) -> tuple:
    if edge["kind"] == "ROUTE":
        return (edge["from"], edge["to"], "ROUTE", edge.get("routeLabel"), edge.get("routeOrder"))
    return (edge["from"], edge["to"], edge["kind"])


def check_input(workflow: Any, *, max_nodes: int, max_bytes: int) -> None:
    if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list) \
            or not isinstance(workflow.get("edges"), list):
        raise WorkflowInputError("INVALID_WORKFLOW", "The workflow must be an object with 'nodes' and 'edges' lists.")
    if len(json.dumps(workflow, default=str)) > max_bytes:
        raise WorkflowInputError("INVALID_WORKFLOW", f"The workflow is larger than {max_bytes // 1000} KB.")
    if not workflow["nodes"]:
        raise WorkflowInputError("INVALID_WORKFLOW", "The workflow has no nodes.")
    if len(workflow["nodes"]) > max_nodes:
        raise WorkflowInputError("INVALID_WORKFLOW", f"The workflow has more than {max_nodes} nodes.")
    keys: set[str] = set()
    problems: list[str] = []
    for node in workflow["nodes"]:
        if not isinstance(node, dict) or not isinstance(node.get("key"), str) \
                or not isinstance(node.get("nodeTypeId"), str):
            raise WorkflowInputError("INVALID_WORKFLOW", "Every node needs a string 'key' and 'nodeTypeId'.")
        if not isinstance(node.get("config", {}), dict):
            raise WorkflowInputError("INVALID_WORKFLOW", f"Node '{node['key']}' has a config that is not an object.")
        node.setdefault("config", {})
        if node["key"] in keys:
            problems.append(f"Duplicate node key '{node['key']}'.")
        keys.add(node["key"])
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", node["key"]):
            problems.append(f"Node key '{node['key']}' may only use letters, digits, '-' and '_'.")
    for edge in workflow["edges"]:
        if not isinstance(edge, dict) or edge.get("from") not in keys or edge.get("to") not in keys \
                or edge.get("kind") not in ("MAIN", "ROUTE", "ERROR"):
            problems.append(f"Edge {json.dumps(edge, default=str)[:120]} does not connect two existing nodes.")
    if problems:
        raise WorkflowInputError("INVALID_WORKFLOW", problems[0], problems)


def prepare(workflow: Any, catalog: Catalog, *, max_nodes: int = 80, max_bytes: int = 600_000) -> Baseline:
    check_input(workflow, max_nodes=max_nodes, max_bytes=max_bytes)
    original = copy.deepcopy(workflow)
    try:
        spec, unattached = decompile_detailed(original, anonymise=False, keep_all=True, is_trigger=catalog.is_trigger)
    except ShapeError as exc:
        raise WorkflowInputError("UNSUPPORTED_WORKFLOW_SHAPE", str(exc), [str(exc)]) from exc

    compiled = Compiler(catalog, request=json.dumps(original, default=str), preserve_ids=True, lenient=True,
                        keep_single_joins=True).compile(copy.deepcopy(spec))
    rebuilt = compiled.workflow
    nodes = {n["key"]: n for n in original["nodes"]}
    attached = {n["key"] for n in rebuilt["nodes"]} if rebuilt else set()
    loose = {s["id"] for chain in unattached for s in _flatten(chain)}
    expected = {e for e in map(_edge_key, original["edges"]) if e[0] not in loose and e[1] not in loose}
    if rebuilt is None or attached != set(nodes) - loose or expected != set(map(_edge_key, rebuilt["edges"])):
        detail = "its connections cannot be reproduced exactly"
        if rebuilt:
            diff = sorted(expected ^ set(map(_edge_key, rebuilt["edges"])), key=str)[:3]
            detail += " (e.g. " + "; ".join(f"{d[0]} -> {d[1]}" for d in diff) + ")"
        raise WorkflowInputError(
            "UNSUPPORTED_WORKFLOW_SHAPE",
            f"This workflow has a shape the editor cannot change safely: {detail}. "
            "Branches that stop must not share a Join with branches that continue.", [detail])

    validate(compiled, "")
    problems = [e.message for e in compiled.errors]
    return Baseline(
        workflow=original, nodes=nodes,
        spec={"trigger": mask_secrets(spec["trigger"]), "steps": mask_secrets(spec["steps"]),
              **({"unattached": mask_secrets(unattached)} if unattached else {})},
        unattached=unattached, compiled=compiled,
        positions={n["key"]: (n["x"], n["y"]) for n in rebuilt["nodes"]}, problems=problems)


def _flatten(steps: list) -> list[dict]:
    out: list[dict] = []
    for step in steps or []:
        out.append(step)
        for child in ("then", "else", "on_error"):
            out += _flatten(step.get(child))
        for route in step.get("routes") or []:
            out += _flatten(route.get("steps"))
    return out


def unchanged_ids(base: Baseline, new_spec: dict) -> set[str]:
    old, new = index_steps(base.spec), index_steps(new_spec)
    return {key for key, step in new.items() if key in old and fingerprint(step) == fingerprint(old[key])}


# -- merging ---------------------------------------------------------------------
_POLL = ("pollMode", "pollHour", "pollMinute", "pollWeekday", "pollDayOfMonth", "cron")


def _patch(merged: dict, node: dict, new_step: dict, old_step: dict) -> None:
    """Apply only what the model changed on top of the original node."""
    config, fresh = merged["config"], node["config"]
    before, after = canon(old_step.get("config") or {}), canon(new_step.get("config") or {})
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    for key in changed:
        if key in fresh:
            config[key] = unmask(fresh[key], config.get(key))
        else:
            config.pop(key, None)
    if changed & set(_POLL) and "cron" in fresh:
        config["cron"] = fresh["cron"]
    if _when_of(old_step) != _when_of(new_step) and "conditions" in fresh:
        config["conditions"] = fresh["conditions"]
    if _routes_of(old_step) != _routes_of(new_step) and "routes" in fresh:
        config["routes"] = fresh["routes"]
    if bool(old_step.get("on_error")) != bool(new_step.get("on_error")):
        if new_step.get("on_error"):
            config["onError"] = "Route to error handler"
        elif config.get("onError") == "Route to error handler":
            config.pop("onError")
    for key, value in fresh.items():  # settings the original simply never had
        config.setdefault(key, value)
    if new_step.get("name") != old_step.get("name"):
        merged["name"] = node["name"]
    if merged["nodeTypeId"].startswith("http.") and node.get("credentialType") != merged.get("credentialType"):
        merged["credentialType"] = node.get("credentialType")


def merge(base: Baseline, compiled: Compiled, *, name: str | None = None) -> tuple[dict, str]:
    """The final workflow, and what happened to the canvas layout."""
    old_steps = index_steps(base.spec)
    nodes: list[dict] = []
    kept: set[str] = set()
    for node in compiled.workflow["nodes"]:
        key, original = node["key"], base.nodes.get(node["key"])
        if original and original["nodeTypeId"] == node["nodeTypeId"] and key in old_steps:
            merged = copy.deepcopy(original)
            new_step = compiled.steps[key]
            if fingerprint(new_step) != fingerprint(old_steps[key]):
                _patch(merged, node, new_step, old_steps[key])
            merged["position"], merged["laneKey"] = node["position"], node["laneKey"]
            merged["_fresh_xy"] = (node["x"], node["y"])
            kept.add(key)
            nodes.append(merged)
        else:
            nodes.append(node)

    final_keys = {n["key"] for n in nodes}
    structure_changed = final_keys != set(base.nodes) or \
        set(map(_edge_key, compiled.workflow["edges"])) != set(map(_edge_key, base.workflow["edges"]))
    layout = "unchanged"
    if structure_changed:
        arranged = any(
            abs(base.nodes[k].get("x", base.positions[k][0]) - base.positions[k][0]) > 1
            or abs(base.nodes[k].get("y", base.positions[k][1]) - base.positions[k][1]) > 1
            for k in kept if k in base.positions)
        if not arranged:
            layout = "recomputed"
            for n in nodes:
                n["x"], n["y"] = n.get("_fresh_xy") or (n["x"], n["y"])
        else:
            layout = "adjusted"
            deltas = [(base.nodes[k]["x"] - n["_fresh_xy"][0], base.nodes[k]["y"] - n["_fresh_xy"][1])
                      for n in nodes for k in [n["key"]] if k in kept and "_fresh_xy" in n]
            dx = int(statistics.median(d[0] for d in deltas)) if deltas else 0
            dy = int(statistics.median(d[1] for d in deltas)) if deltas else 0
            taken = [(n["x"], n["y"]) for n in nodes if n["key"] in kept]
            for n in nodes:
                if n["key"] in kept:
                    continue
                x, y = n["x"] + dx, n["y"] + dy
                while any(abs(x - tx) < 280 and abs(y - ty) < 120 for tx, ty in taken):
                    y += 160
                n["x"], n["y"] = x, y
                taken.append((x, y))
    for n in nodes:
        n.pop("_fresh_xy", None)

    workflow = {k: copy.deepcopy(v) for k, v in base.workflow.items() if k not in ("nodes", "edges")}
    workflow["exportedAt"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    if name:
        workflow["name"] = name.strip()[:200]
    workflow["nodes"], workflow["edges"] = nodes, compiled.workflow["edges"]
    return workflow, layout


# -- reporting ------------------------------------------------------------------
def diff(before: dict, after: dict) -> dict[str, Any]:
    old = {n["key"]: n for n in before["nodes"]}
    new = {n["key"]: n for n in after["nodes"]}

    def brief(node: dict) -> dict[str, str]:
        return {"key": node["key"], "name": node.get("name") or node["nodeTypeId"], "node_type": node["nodeTypeId"]}

    modified = []
    for key in new.keys() & old.keys():
        a, b = old[key], new[key]
        fields = []
        if a["nodeTypeId"] != b["nodeTypeId"]:
            fields.append("node_type")
        if a.get("name") != b.get("name"):
            fields.append("name")
        fields += sorted(f"config.{k}" for k in set(a["config"]) | set(b["config"])
                         if canon(a["config"].get(k)) != canon(b["config"].get(k)))
        if fields:
            modified.append({**brief(b), "changed": fields})
    added = [brief(new[k]) for k in new if k not in old]
    removed = [brief(old[k]) for k in old if k not in new]
    edges = lambda w: {_edge_key(e) for e in w["edges"]}  # noqa: E731
    rewired = edges(before) != edges(after)
    parts = []
    if added:
        parts.append("added " + ", ".join(f"'{n['name']}'" for n in added))
    if removed:
        parts.append("removed " + ", ".join(f"'{n['name']}'" for n in removed))
    if modified:
        parts.append("changed " + ", ".join(f"'{n['name']}'" for n in modified))
    if rewired and not (added or removed):
        parts.append("reconnected steps")
    return {"added": added, "removed": removed, "modified": modified,
            "unchanged_count": len(new.keys() & old.keys()) - len(modified), "connections_changed": rewired,
            "summary": ("Workflow " + "; ".join(parts) + ".") if parts else "No changes were needed."}


def describe_changes(changes: dict) -> str:
    lines = [f"added {n['key']} ({n['node_type']}: {n['name']})" for n in changes["added"]]
    lines += [f"removed {n['key']} ({n['node_type']}: {n['name']})" for n in changes["removed"]]
    lines += [f"changed {n['key']}: {', '.join(n['changed'])}" for n in changes["modified"]]
    if changes["connections_changed"]:
        lines.append("connections between steps changed")
    return "\n".join(lines) or "(no changes)"


_WANTS_REMOVAL = re.compile(
    r"\b(remov\w*|delet\w*|drop\w*|get rid|take out|discard\w*|without|no longer|don'?t (?:need|want)|do not "
    r"(?:need|want)|instead|replac\w*|swap\w*|switch\w*|chang\w*|rather than|rebuild|start over|from scratch|"
    r"skip\w*|stop\w*|cancel\w*|eliminat\w*|merge|combin\w*|simplif\w*|fix\w*|resolv\w*|repair\w*|correct\w*|"
    r"don'?t|do not|never|any ?more|no more|no need|leave out|exclude\w*|omit\w*|ignor\w*|disabl\w*|turn off|"
    r"error\w*|retir\w*|expir\w*|invalid|broken|clean\w*|only|just|move\w*|convert\w*|turn\w*)\b", re.I)
_WANTS_REBUILD = re.compile(r"rebuild|start over|from scratch|remove (?:all|everything)|delete (?:all|everything)", re.I)


def scope_issues(instruction: str, base: Baseline, final: dict) -> list[str]:
    """Removals nobody asked for: the commonest way a model edit goes wrong."""
    kept = {n["key"] for n in final["nodes"]}
    broken = {i.node_key for i in base.compiled.errors if i.node_key}
    removed = [k for k, n in base.nodes.items()
               if k not in kept and k not in broken and n["nodeTypeId"] != pf.JOIN
               and not k.startswith("continue-")]
    issues = []
    if removed and not _WANTS_REMOVAL.search(instruction):
        names = ", ".join(f"{k} ({base.nodes[k].get('name') or base.nodes[k]['nodeTypeId']})" for k in removed[:6])
        issues.append(f"These existing steps were removed but the instruction does not ask for that: {names}. "
                      "Put them back with their original ids and settings.")
    elif len(removed) > max(2, len(base.nodes) // 2) and not _WANTS_REBUILD.search(instruction):
        issues.append(f"{len(removed)} of {len(base.nodes)} existing steps were removed. Keep every step the "
                      "instruction does not mention.")
    return issues
