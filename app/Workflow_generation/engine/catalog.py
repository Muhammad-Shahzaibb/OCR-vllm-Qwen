"""Loads the node catalog and renders the compact node reference for the model.

The whole usable catalog fits comfortably in the model's context, so there is
no node retrieval step: the model always sees every node it may use.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import platform as pf

#: Inputs that only clutter the reference (platform defaults are applied).
_HIDDEN = {
    "customCss", "ipAllowlist", "options", "ignoreBots", "rawBody_toggle", "redirectUrl",
    "oauthTokenUrl", "oauthClientId", "oauthClientSecret", "oauthScope", "basicUser",
    "basicPassword", "apiKeyName", "apiKeyValue", "apiKeyLocation", "mimeContent",
    "senderName", "replyTo", "skipCsrf", "noHeaderRow", "addBom", "base64",
}


class Catalog:
    def __init__(self, path: Path | str, *, policy: str = "available_only",
                 excluded: tuple[str, ...] = pf.EXCLUDED_NODES):
        self.path = Path(path)
        self.policy = policy
        self.excluded = tuple(excluded)
        self._lock = threading.Lock()
        self._nodes: dict[str, dict[str, Any]] = {}
        self._raw: dict[str, Any] = {}
        self._sha = ""
        self._mtime = None
        self._loaded_at = None

    # -- loading ----------------------------------------------------------
    def ensure_loaded(self) -> "Catalog":
        """(Re)load when the file changes, so a regenerated catalog needs no restart."""
        with self._lock:
            mtime = self.path.stat().st_mtime
            if mtime != self._mtime:
                data = self.path.read_bytes()
                raw = json.loads(data.decode("utf-8-sig"))
                self._nodes = {n["nodeTypeId"]: n for n in raw["nodes"]}
                self._raw = raw
                self._sha = hashlib.sha256(data).hexdigest()
                self._mtime = mtime
                self._loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return self

    def usable(self, node: dict[str, Any]) -> bool:
        if node["nodeTypeId"] in self.excluded:
            return False
        if self.policy == "include_retired":
            return True
        if not node.get("implemented", True):
            return False
        return self.policy == "implemented_only" or not node.get("retired")

    def get(self, node_type: str) -> dict[str, Any] | None:
        node = self._nodes.get(node_type)
        return node if node and self.usable(node) else None

    def all_usable(self) -> list[dict[str, Any]]:
        return [n for n in self._nodes.values() if self.usable(n)]

    def input_keys(self, node_type: str) -> set[str]:
        node = self._nodes.get(node_type) or {}
        keys = {i["key"] for i in node.get("inputs", [])}
        keys |= set(pf.DEFAULTS.get(node_type, {}))
        keys |= set(pf.EXTRA_KEYS.get(node_type, ()))
        return keys | set(pf.COMMON_KEYS)

    def options(self, node_type: str, key: str) -> list[str]:
        for item in (self._nodes.get(node_type) or {}).get("inputs", []):
            if item["key"] == key and item.get("options") and item.get("kind") in ("select", "segmented"):
                return [o.strip() for o in item["options"].split("\u00b7")]
        return []

    def is_trigger(self, node_type: str) -> bool:
        return bool((self._nodes.get(node_type) or {}).get("isTrigger"))

    def credential(self, node_type: str) -> str | None:
        return (self._nodes.get(node_type) or {}).get("credentialType")

    def status(self) -> dict[str, Any]:
        try:
            self.ensure_loaded()
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            return {"path": str(self.path), "exists": False, "error": str(exc), "node_count": 0}
        nodes = list(self._nodes.values())
        return {
            "path": str(self.path),
            "exists": True,
            "generated_at": self._raw.get("generatedAt"),
            "source": self._raw.get("source"),
            "file_modified_at": datetime.fromtimestamp(self._mtime, timezone.utc).isoformat(timespec="seconds"),
            "sha256": self._sha,
            "node_count": len(nodes),
            "available_count": len(self.all_usable()),
            "retired_count": sum(bool(n.get("retired")) for n in nodes),
            "unimplemented_count": sum(not n.get("implemented", True) for n in nodes),
            "app_count": len(self._raw.get("apps", [])),
            "duplicate_ids": [],
            "malformed": [],
            "availability_policy": self.policy,
            "loaded_at": self._loaded_at,
            "error": None,
        }

    # -- prompt reference ---------------------------------------------------
    def reference(self) -> str:
        lines: list[str] = []
        for node in self.all_usable():
            node_type = node["nodeTypeId"]
            tag = " [TRIGGER]" if node.get("isTrigger") else ""
            lines.append(f"## {node_type}{tag}: {node.get('summary') or node.get('description', '')}")
            keys = []
            for item in node.get("inputs", []):
                key = item["key"]
                if key in _HIDDEN or (node_type == pf.AI and key in ("operation", "inputType")):
                    continue
                if node_type in pf.BRANCHING + ("flow-control.filter",) and key in ("conditions", "routes"):
                    continue
                if key.startswith("poll") and node_type in pf.MAIL_TRIGGERS:
                    continue
                opts = self.options(node_type, key)
                keys.append(f"{key}({'|'.join(opts)})" if opts else key)
            keys += [k for k in pf.EXTRA_KEYS.get(node_type, ()) if k not in keys]
            if node_type in pf.MAIL_TRIGGERS:
                keys.append("pollMode, pollHour, pollMinute, cron")
            if keys:
                lines.append("config: " + ", ".join(keys))
            outputs = pf.OUTPUT_NOTES.get(node_type) or ", ".join(o["path"] for o in node.get("outputs", []))
            if outputs:
                lines.append("outputs: " + outputs)
        return "\n".join(lines)
