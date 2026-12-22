"""Pick the reference workflows most similar to a request (BM25, no dependencies)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

#: Words that decide the shape of a workflow get extra weight.
_SHAPE = {"webhook", "form", "outlook", "gmail", "sheets", "sap", "router", "join", "loop", "wait",
          "approval", "every", "attachment", "pdf", "image", "csv", "api", "split", "aggregate",
          "filter", "classify", "extract", "summarize", "retry", "fails", "csrf", "otherwise"}
_STOP = {"the", "a", "an", "and", "or", "to", "of", "in", "it", "is", "for", "with", "then", "that",
         "when", "whenever", "new", "use", "them", "as", "on", "from", "be"}


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def overlap(a: str, b: str) -> float:
    left, right = set(tokens(a)), set(tokens(b))
    return len(left & right) / max(1, len(left | right))


class ExampleIndex:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._items: list[dict[str, Any]] | None = None
        self.error: str | None = None

    @property
    def items(self) -> list[dict[str, Any]]:
        if self._items is None:
            try:
                self._items = json.loads(self.path.read_text(encoding="utf-8"))
                self.error = None
            except (OSError, ValueError) as exc:
                self._items, self.error = [], str(exc)
            self._docs = [Counter(tokens(i["prompt"])) for i in self._items]
        return self._items

    def ensure_index(self) -> dict[str, Any]:
        return self.index_status()

    def index_status(self) -> dict[str, Any]:
        count = len(self.items)
        return {"ready": count > 0, "backend": "bm25", "documents": count,
                "path": str(self.path), "error": self.error}

    def search(self, query: str, k: int = 3, *, max_chars: int = 24_000,
               exclude_similarity: float | None = None) -> list[dict[str, Any]]:
        """``exclude_similarity`` holds out near-identical prompts (for evaluation)."""
        items = self.items
        if not items or k <= 0:
            return []
        average = sum(sum(d.values()) for d in self._docs) / len(self._docs)
        terms = set(tokens(query))
        df = {t: sum(t in d for d in self._docs) for t in terms}
        scored = []
        for index, (item, doc) in enumerate(zip(items, self._docs)):
            if exclude_similarity is not None and overlap(query, item["prompt"]) >= exclude_similarity:
                continue
            length = sum(doc.values())
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    idf = math.log(1 + (len(items) - df[term] + 0.5) / (df[term] + 0.5))
                    score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / average)) \
                        * (2.0 if term in _SHAPE else 1.0)
            scored.append((score, -index, item))
        chosen, used = [], 0
        for _, _, item in sorted(scored, key=lambda s: s[:2], reverse=True):
            size = len(json.dumps(item["spec"]))
            if used + size <= max_chars:
                chosen.append(item)
                used += size
            if len(chosen) == k:
                break
        return chosen
