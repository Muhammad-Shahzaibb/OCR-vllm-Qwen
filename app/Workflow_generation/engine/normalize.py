"""Deterministic corrections applied to the model's spec before compiling.

Each rule fixes a mistake that is certain, never a matter of taste, so the
repair round-trip to the model is saved for genuine problems.
"""

from __future__ import annotations

import re
from typing import Any

from . import platform as pf
from .catalog import Catalog

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"https?://\S+")
_FULL_MESSAGE = re.compile(r"\b(?:full|whole|entire|complete) (?:message|email|mail)\b|\bfetch (?:the |each )?(?:message|email)\b")


def clean_request(text: str) -> str:
    """Request text without addresses and URLs: 'x@gmail.com' does not mention Gmail."""
    return _URL.sub(" ", _EMAIL.sub(" ", text or ""))


def mentioned_apps(request: str) -> set[str]:
    text = clean_request(request).lower()
    return {app for app, pattern in pf.APP_NAMES.items() if re.search(pattern, text)}


def _lists(steps: list):
    """Every step list in the tree (the list itself, so rules can splice it)."""
    yield steps
    for step in steps:
        if not isinstance(step, dict):
            continue
        for child in ("then", "else", "on_error"):
            if isinstance(step.get(child), list):
                yield from _lists(step[child])
        for route in step.get("routes") or []:
            if isinstance(route, dict) and isinstance(route.get("steps"), list):
                yield from _lists(route["steps"])


def _retarget(value: Any, old: str, new: str, only: re.Pattern | None = None) -> Any:
    """Point {{node:old/...}} references at ``new`` (optionally only matching paths)."""
    pattern = re.compile(r"\{\{\s*(?:node\s*:\s*)?" + re.escape(old) + r"\s*/\s*([^{}]*?)\s*\}\}")

    def fix(text: str) -> str:
        def repl(match: re.Match) -> str:
            if only and not only.match(match.group(1)):
                return match.group(0)
            return "{{node:%s/%s}}" % (new, match.group(1))
        return pattern.sub(repl, text)

    if isinstance(value, str):
        return fix(value)
    if isinstance(value, list):
        return [_retarget(v, old, new, only) for v in value]
    if isinstance(value, dict):
        return {k: _retarget(v, old, new, only) for k, v in value.items()}
    return value


def _refs_to(value: Any, key: str) -> list[str]:
    pattern = re.compile(r"\{\{\s*(?:node\s*:\s*)?" + re.escape(key) + r"\s*/\s*([^{}]*?)\s*\}\}")
    if isinstance(value, str):
        return pattern.findall(value)
    if isinstance(value, list):
        return [p for v in value for p in _refs_to(v, key)]
    if isinstance(value, dict):
        return [p for v in value.values() for p in _refs_to(v, key)]
    return []


def _trigger_has(path: str) -> bool:
    head, _, rest = path.strip().partition(".")
    return head == "Message" and rest.split(".")[0].lower() in {f.lower() for f in pf.TRIGGER_FIELDS}


def _provider(node: str) -> str:
    return node.split(".")[0]


def normalize(spec: dict, request: str, catalog: Catalog,
              protected: set[str] | frozenset[str] = frozenset()) -> tuple[dict, list[str]]:
    """Return the corrected spec (edited in place) and a note for each change.

    ``protected`` step ids belong to an existing workflow the person did not ask to change; the rules
    never rewrite those steps' own settings.
    """
    notes: list[str] = []
    trigger = spec.get("trigger")
    if not isinstance(trigger, dict) or not isinstance(spec.get("steps"), list):
        return spec, notes
    mail_trigger = trigger if trigger.get("node") in pf.MAIL_TRIGGERS else None
    if mail_trigger:
        _drop_redundant_get_email(spec, mail_trigger, request, notes, protected)
        # a rule may rebuild spec["trigger"], so each one re-reads it
        _hoist_filters(spec, spec["trigger"], catalog, notes, protected)
        _add_missing_get_email(spec, spec["trigger"], notes)
    _align_mail_app(spec, request, notes, protected)
    return spec, notes


# -- rules -----------------------------------------------------------------
def _hoist_filters(spec: dict, trigger: dict, catalog: Catalog, notes: list[str], protected=frozenset()) -> None:
    """If the first step only filters on subject/sender, that belongs in the trigger."""
    steps = spec["steps"]
    first = steps[0] if len(steps) == 1 and isinstance(steps[0], dict) else None
    if not first or first.get("id") in protected or trigger.get("id") in protected \
            or first.get("node") != "flow-control.if" or first.get("else") or \
            str(first.get("match", "all")).lower() == "any":
        return
    wanted = {"Subject": "subject", "From": "sender"}
    config = trigger.setdefault("config", {})
    settings = {}
    for row in first.get("when") or []:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            return
        left, op, right = str(row[0]), str(row[1]).lower(), str(row[2])
        match = re.fullmatch(r"\{\{\s*(?:node\s*:\s*)?" + re.escape(str(trigger.get("id", ""))) +
                             r"\s*/\s*Message\.(Subject|From)\s*\}\}", left)
        if not match or op not in ("contains", "is equal to", "==", "equals") or "{{" in right:
            return
        key = wanted[match.group(1)]
        if key not in catalog.input_keys(trigger["node"]) or config.get(key):
            return
        settings[key] = right
    if not settings:
        return
    config.update(settings)
    spec["steps"] = first.get("then") or []
    notes.append("moved the subject/sender filter into the trigger settings")


def _drop_redundant_get_email(spec: dict, trigger: dict, request: str, notes: list[str], protected=frozenset()) -> None:
    if _FULL_MESSAGE.search(request.lower()):
        return  # the request asked for the full message explicitly
    provider = _provider(trigger["node"])
    tid = trigger.get("id")
    for steps in list(_lists(spec["steps"])):
        for step in list(steps):
            if not (isinstance(step, dict) and step.get("node") == f"{provider}.get-email") \
                    or step.get("id") in protected:
                continue
            config = step.get("config") or {}
            if f"{tid}/" not in str(config.get("messageId", "")).replace(" ", ""):
                continue  # a search for other mail, not a second look at this one
            paths = _refs_to(spec, step.get("id", ""))
            if all(_trigger_has(p) for p in paths):
                steps.remove(step)
                rewritten = _retarget({"t": spec["trigger"], "s": spec["steps"]}, step["id"], tid)
                spec["trigger"], spec["steps"] = rewritten["t"], rewritten["s"]
                notes.append(f"removed '{step.get('id')}': the trigger already provides everything it was used for")
                return  # references changed; one removal per run is enough


def _add_missing_get_email(spec: dict, trigger: dict, notes: list[str]) -> None:
    provider, tid = _provider(trigger["node"]), trigger.get("id")
    body_refs = re.compile(r"Message\.(?!(?:%s)\b)" % "|".join(f.replace('.', r'\.') for f in pf.TRIGGER_FIELDS),
                           re.I)
    wants = [p for p in _refs_to(spec["steps"], tid) if body_refs.match(p.strip())]
    if not wants:
        return
    reader = next((s for steps in _lists(spec["steps"]) for s in steps
                   if isinstance(s, dict) and s.get("node") == f"{provider}.get-email"
                   and f"{tid}/" in str((s.get("config") or {}).get("messageId", "")).replace(" ", "")), None)
    if reader is None:
        existing = {s.get("id") for steps in _lists(spec["steps"]) for s in steps if isinstance(s, dict)}
        rid = next(i for i in (f"{tid}-read-email", *(f"{tid}-read-email-{n}" for n in range(2, 9)))
                   if i not in existing)
        reader = {"id": rid, "node": f"{provider}.get-email", "name": "Read the email",
                  "config": {"target": "By ID", "messageId": "{{node:%s/Message.Id}}" % tid}}
        spec["steps"].insert(0, reader)
        notes.append("added a get-email step: the body is not available from the trigger")
    spec["steps"] = _retarget(spec["steps"], tid, reader["id"], only=body_refs)


def _convert(step: dict, target: str) -> None:
    source = _provider(step["node"])
    kind = step["node"].split(".", 1)[1]
    config = dict(step.get("config") or {})
    keep = {"send-message": ("to", "subject", "message", "cc", "bcc", "replyTo", "emailType", "attachmentFields"),
            "reply-email": ("body", "emailType", "replyToSenderOnly", "attachmentFields", "cc", "bcc")}[kind]
    step["node"] = f"{target}.{kind}"
    step["config"] = {k: v for k, v in config.items() if k in keep or k == "onError"}
    if kind == "reply-email" and "messageId" in config and target == "outlook":
        step["config"]["messageId"] = config["messageId"]


def _align_mail_app(spec: dict, request: str, notes: list[str], protected=frozenset()) -> None:
    """Send and reply with the mail app the workflow reads from, or the one the request names."""
    steps = [s for lst in _lists(spec["steps"]) for s in lst if isinstance(s, dict)]
    mailbox = {_provider(s["node"]) for s in [spec["trigger"], *steps]
               if isinstance(s.get("node"), str) and s["node"].endswith(("message-received", "get-email"))}
    named = mentioned_apps(request)
    target = None
    if len(named) == 1:
        target = next(iter(named))
    elif not named and len(mailbox) == 1:
        target = next(iter(mailbox))
    for step in steps:
        node = str(step.get("node", ""))
        if not node.endswith(("send-message", "reply-email")) or _provider(node) not in pf.APP_NAMES \
                or step.get("id") in protected:
            continue
        wanted = target
        if node.endswith("reply-email") and len(mailbox) == 1:
            wanted = next(iter(mailbox))  # a reply must use the app that received the mail
        if wanted and wanted != _provider(node):
            _convert(step, wanted)
            notes.append(f"'{step.get('id')}' now uses {wanted}: the workflow's mail app")
    for step in steps:  # a get-email that looks up this trigger's message must use its app
        if step.get("node", "").endswith(".get-email") and spec["trigger"].get("node") in pf.MAIL_TRIGGERS \
                and step.get("id") not in protected:
            tid, app = spec["trigger"].get("id"), _provider(spec["trigger"]["node"])
            if f"{tid}/" in str((step.get("config") or {}).get("messageId", "")) and _provider(step["node"]) != app:
                step["node"] = f"{app}.get-email"
                notes.append(f"'{step.get('id')}' now uses {app}: it reads the trigger's message")
