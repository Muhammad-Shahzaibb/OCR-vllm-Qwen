"""Live end-to-end accuracy evaluation against ``PROMPT_SUITE.md``.

Parses every ground-truth prompt (D01-D10, M01-M20, X21-X29, N30-N31), runs
the real pipeline against the deployed Qwen endpoint, and scores node-selection
accuracy against the suite's expected node sequences.

Usage (from the repo root):

    python scripts/eval_promptsuite.py                 # all prompts
    python scripts/eval_promptsuite.py --limit 5       # smoke run
    python scripts/eval_promptsuite.py --only D01,M01  # specific prompts
    python scripts/eval_promptsuite.py --concurrency 2

Outputs:
    app/existing_workflows/generated/<ID>-<slug>.muntq.json   (per prompt)
    eval_reports/report-<timestamp>.json                      (scores)
    eval_reports/latest.json                                  (copy)

Scoring (node selection):
    multiset F1 over nodeTypeIds  — primary metric
    exact match                   — Counter(actual) == Counter(expected)
    trigger match                 — first node is the expected trigger
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SUITE = ROOT / "app" / "existing_workflows" / "PROMPT_SUITE.md"
GENERATED = ROOT / "app" / "existing_workflows" / "generated"
REPORTS = ROOT / "eval_reports"

_ENTRY_RE = re.compile(r"^\*\*([A-Z]+\d+)\s*[—–-]\s*.*?\*\*(.*)$")
_COUNT_RE = re.compile(r"^([a-z0-9][a-z0-9.\-]*)\s*(?:[x×]\s*(\d+))?")


def parse_suite(path: Path = SUITE) -> list[dict]:
    entries: list[dict] = []
    current: dict | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        m = _ENTRY_RE.match(line)
        if m and "→" in line:
            pid, rest = m.group(1), line.split("→", 1)[1]
            expected: list[str] = []
            for token in rest.split(","):
                token = token.strip()
                if not token:
                    continue
                cm = _COUNT_RE.match(token)
                if not cm:
                    continue
                type_id = cm.group(1)
                count = int(cm.group(2) or 1)
                expected.extend([type_id] * count)
            current = {"id": pid, "title": m.group(0)[2:].split("**")[0].strip(),
                       "expected": expected, "prompt": ""}
            entries.append(current)
            continue
        if current is not None and line.startswith(">"):
            text = line.lstrip("> ").strip()
            if text:
                current["prompt"] = (current["prompt"] + " " + text).strip()
    return [e for e in entries if e["prompt"] and e["expected"]]


def score(expected: list[str], actual: list[str]) -> dict:
    exp, act = Counter(expected), Counter(actual)
    overlap = sum((exp & act).values())
    n_act, n_exp = sum(act.values()), sum(exp.values())
    precision = overlap / n_act if n_act else 0.0
    recall = overlap / n_exp if n_exp else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact": exp == act,
        "trigger_ok": bool(actual and expected and actual[0] == expected[0]),
        "missing": sorted((exp - act).elements()),
        "extra": sorted((act - exp).elements()),
    }


async def run_one(pipeline, entry: dict, sem: asyncio.Semaphore, timeout: float) -> dict:
    started = time.time()
    record = {
        "id": entry["id"],
        "title": entry["title"],
        "prompt": entry["prompt"],
        "expected": entry["expected"],
        "elapsed_s": None,
        "status": "error",
        "actual": [],
        "validation_errors": [],
        "notes": [],
        "scores": None,
        "workflow_file": None,
    }
    async with sem:
        try:
            result = await asyncio.wait_for(
                pipeline.run(
                    entry["prompt"],
                    workflow_name=f"PROMPT_SUITE {entry['id']} — {entry['title']}"[:120],
                    options={"include_examples": True},
                    request_id=f"suite-{entry['id']}",
                ),
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            record["notes"] = [f"{type(exc).__name__}: {exc}"]
            record["elapsed_s"] = round(time.time() - started, 1)
            return record

    resp = result.response
    record["elapsed_s"] = round(time.time() - started, 1)
    record["status"] = resp.status
    record["notes"] = [str(n)[:300] for n in resp.metadata.notes[:12]]
    record["validation_errors"] = [
        {"code": e.code, "message": str(e.message)[:300], "node": e.node_key}
        for e in resp.validation.errors
    ]
    record["unresolved"] = [
        str(u)[:300] for u in (resp.validation.unresolved_requirements or [])
    ]
    payload = resp.workflow
    if payload:
        actual = [str(n.get("nodeTypeId")) for n in payload.get("nodes", [])]
        record["actual"] = actual
        record["scores"] = score(entry["expected"], actual)
        record["keys"] = [str(n.get("key")) for n in payload.get("nodes", [])]
        record["node_count"] = len(payload.get("nodes", []))
        GENERATED.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", entry["title"].lower()).strip("-")[:40]
        out = GENERATED / f"{entry['id']}-{slug}.muntq.json"
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        record["workflow_file"] = str(out.relative_to(ROOT))
    return record


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--resume", action="store_true",
                    help="skip prompts already scored in eval_reports/latest.json")
    args = ap.parse_args()

    entries = parse_suite()
    if args.only:
        wanted = {s.strip().upper() for s in args.only.split(",") if s.strip()}
        entries = [e for e in entries if e["id"] in wanted]
    if args.limit:
        entries = entries[: args.limit]

    done: dict[str, dict] = {}
    if args.resume and (REPORTS / "latest.json").exists():
        prev = json.loads((REPORTS / "latest.json").read_text(encoding="utf-8"))
        done = {r["id"]: r for r in prev.get("results", []) if r.get("scores")}
        entries = [e for e in entries if e["id"] not in done]

    if not entries:
        print("nothing to run")
        return 0

    print(f"running {len(entries)} prompts (concurrency={args.concurrency})", flush=True)

    from app.Workflow_generation.pipeline import WorkflowGenerationPipeline
    from app.Workflow_generation.config import get_workflow_settings

    settings = get_workflow_settings()
    pipeline = WorkflowGenerationPipeline(settings=settings)
    # warm the retrieval index once (catalog fingerprint may have changed)
    try:
        pipeline.retriever.ensure_index()
        print("retrieval index ready", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"index warning: {exc}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    tasks = [run_one(pipeline, e, sem, args.timeout) for e in entries]
    results: list[dict] = []
    for coro in asyncio.as_completed(tasks):
        rec = await coro
        results.append(rec)
        s = rec.get("scores") or {}
        print(
            f"[{rec['id']}] {rec['status']:>16} f1={s.get('f1', 0):.2f} "
            f"exact={s.get('exact')} trigger={s.get('trigger_ok')} "
            f"nodes={rec.get('node_count', 0)}/{len(rec['expected'])} "
            f"({rec['elapsed_s']}s) missing={s.get('missing')} extra={s.get('extra')}",
            flush=True,
        )

    all_results = list(done.values()) + results
    scored = [r for r in all_results if r.get("scores")]
    agg = {
        "prompts": len(all_results),
        "scored": len(scored),
        "mean_f1": round(sum(r["scores"]["f1"] for r in scored) / len(scored), 4)
        if scored else 0.0,
        "exact_rate": round(sum(r["scores"]["exact"] for r in scored) / len(scored), 4)
        if scored else 0.0,
        "trigger_rate": round(sum(r["scores"]["trigger_ok"] for r in scored) / len(scored), 4)
        if scored else 0.0,
        "valid_rate": round(
            sum(1 for r in all_results if r["status"] in ("valid", "valid_with_warnings"))
            / len(all_results), 4,
        ) if all_results else 0.0,
        "mean_nodes": round(
            sum(r.get("node_count", 0) for r in scored) / len(scored), 2) if scored else 0,
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "aggregate": agg,
        "results": sorted(all_results, key=lambda r: r["id"]),
    }
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    (REPORTS / f"report-{stamp}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (REPORTS / "latest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== AGGREGATE ===")
    print(json.dumps(agg, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
