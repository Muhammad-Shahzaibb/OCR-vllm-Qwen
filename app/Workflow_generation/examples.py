"""Discovery of the shipped example workflows.

The example library lives in ``settings.examples_dir`` and is organised in
sub-folders (``10_Diverse_Workflows/``, ``More Workflows/``, ``generated/``),
so every consumer must scan **recursively** — a flat ``glob`` silently returns
nothing and disables few-shot examples, example config keys and the catalog
status listing.

Only files that parse to a workflow object (a JSON object carrying a ``nodes``
array) are returned; anything else in the tree (docs, exports without nodes)
is ignored.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def example_files(directory: Path | str) -> list[Path]:
    """Every workflow JSON below ``directory``, recursively, sorted by path.

    The pipeline's own outputs (``generated/``) are excluded: feeding them
    back as examples would let a run condition on its own previous answers
    (non-deterministic and self-reinforcing).
    """
    root = Path(directory)
    if not root.exists():
        return []
    files: list[Path] = []
    for path in sorted(root.rglob("*.json")):
        if any(part.startswith(".") for part in path.parts):
            continue
        try:
            relative = path.relative_to(root)
        except ValueError:
            relative = path
        if any(part.lower() == "generated" for part in relative.parts[:-1]):
            continue
        files.append(path)
    return files


def load_example(path: Path) -> dict[str, Any] | None:
    """Parse one example file; ``None`` when it is not a workflow object."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("nodes"), list):
        return None
    return data


def iter_examples(directory: Path | str):
    """Yield ``(path, data)`` for every usable example below ``directory``."""
    for path in example_files(directory):
        data = load_example(path)
        if data is not None:
            yield path, data
