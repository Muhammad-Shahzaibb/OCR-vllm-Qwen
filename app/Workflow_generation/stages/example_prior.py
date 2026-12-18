"""Few-shot node-selection prior from the shipped example workflows.

The example library (``10_Diverse_Workflows/``, ``More Workflows/``) contains
~40 real workflows whose *node names and workflow names* restate the same
kinds of requests the pipeline receives.  When a step's intent strongly
overlaps one of those examples, the node types that example actually used are
strong evidence for what this step should resolve to — evidence the pure
catalog-metadata score (``intent_score``) cannot see, because two candidates
with near-identical descriptions ("Create Sheet" vs "Create Spreadsheet") are
distinguished only by *how humans wire them*.

Design constraints:

* the prior can only **re-rank candidates that already passed the lexical
  gate and every hard filter** — it can never force a poorly-matching node;
* it is bounded (≤ ``MAX_BOOST``) so it refines rather than overrides the
  lexical/retrieval score;
* it is deterministic and cached per examples-directory signature.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from ..examples import iter_examples
from .matching import words

#: Maximum score boost a matched example may contribute in ``_rank``.
MAX_BOOST = 0.15

#: Rank decay for the matched examples (best match counts full, then 60 % …).
_RANK_WEIGHTS = (1.0, 0.6, 0.4, 0.25, 0.2)

#: A match must share at least this many content words with the step probe.
_MIN_OVERLAP = 3

#: …and at least this fraction of the probe (probes vary in length).
_MIN_COVERAGE = 0.35


class ExamplePrior:
    """Node-type frequencies over the examples most similar to a step."""

    def __init__(self, examples: list[tuple[str, set[str], Counter]]) -> None:
        self.examples = examples

    # -- construction ---------------------------------------------------- #

    @classmethod
    def build(cls, directory: Path | str) -> ExamplePrior:
        built: list[tuple[str, set[str], Counter]] = []
        for path, data in iter_examples(directory):
            nodes = [n for n in data.get("nodes") or [] if isinstance(n, dict)]
            if not nodes:
                continue
            parts: list[str] = [
                path.stem.replace("-", " ").replace("_", " "),
                str(data.get("name") or ""),
            ]
            counts: Counter = Counter()
            for node in nodes:
                type_id = str(node.get("nodeTypeId") or "")
                if not type_id:
                    continue
                counts[type_id] += 1
                parts.append(str(node.get("name") or ""))
                # node type ids are semantic too: "google-sheets.add-row"
                # contributes "google sheets add row".
                parts.append(type_id.replace(".", " ").replace("-", " "))
            if counts:
                built.append((path.name, words(" ".join(parts)), counts))
        return cls(built)

    # -- scoring --------------------------------------------------------- #

    def matches(self, probe: set[str]) -> list[tuple[str, Counter, float]]:
        """Examples overlapping ``probe``, best first: ``(name, counts, weight)``."""
        if not probe or not self.examples:
            return []
        scored: list[tuple[int, str, Counter]] = []
        for name, doc_words, counts in self.examples:
            overlap = len(probe & doc_words)
            if overlap < _MIN_OVERLAP:
                continue
            if overlap / max(1, len(probe)) < _MIN_COVERAGE:
                continue
            scored.append((overlap, name, counts))
        if not scored:
            return []
        scored.sort(key=lambda item: (-item[0], item[1]))
        out: list[tuple[str, Counter, float]] = []
        for rank, (overlap, name, counts) in enumerate(scored[: len(_RANK_WEIGHTS)]):
            weight = _RANK_WEIGHTS[rank]
            # a distant 3-word match must not count like a near-verbatim one
            strength = min(1.0, overlap / max(_MIN_OVERLAP + 2, 0.5 * len(probe)))
            out.append((name, counts, weight * strength))
        return out

    def score(self, probe: set[str], type_id: str) -> tuple[float, str]:
        """Prior in ``[0, MAX_BOOST]`` for ``type_id`` given the step's probe."""
        matched = self.matches(probe)
        if not matched:
            return 0.0, ""
        total = sum(weight for _, _, weight in matched)
        if total <= 0:
            return 0.0, ""
        hit = sum(weight for _, counts, weight in matched if counts.get(type_id))
        if hit <= 0:
            return 0.0, ""
        prior = hit / total
        best = matched[0][0]
        return round(MAX_BOOST * prior, 4), f"example {best}"


# --------------------------------------------------------------------------- #
# cached access
# --------------------------------------------------------------------------- #

_CACHE: dict[str, tuple[tuple, ExamplePrior]] = {}


def _signature(directory: Path) -> tuple:
    from ..examples import example_files

    sig: list[tuple[str, int, int]] = []
    for path in example_files(directory):
        try:
            stat = path.stat()
        except OSError:
            continue
        sig.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(sig)


def get_example_prior(directory: Path | str) -> ExamplePrior:
    """The prior for ``directory``, rebuilt only when its files change."""
    root = Path(directory)
    if not root.exists():
        return ExamplePrior([])
    try:
        sig = _signature(root)
    except OSError:
        return ExamplePrior([])
    key = str(root)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]
    prior = ExamplePrior.build(root)
    _CACHE[key] = (sig, prior)
    return prior


def reset_example_prior() -> None:
    """Drop the cache (tests / after the example library changes on disk)."""
    _CACHE.clear()
