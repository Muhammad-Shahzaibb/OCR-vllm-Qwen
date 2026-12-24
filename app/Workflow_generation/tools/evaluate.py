"""Score the live model against the manual workflows. Run from the repo root:

    python -m app.Workflow_generation.tools.evaluate
    python -m app.Workflow_generation.tools.evaluate --only more-4,diverse-5 --no-review

Each prompt's own example (and near-duplicates) is held out, so the model is
never shown the answer it is being scored on.  Workflows are written to
eval_reports/workflows/ so they can be imported and checked by hand.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from ..config import WorkflowSettings
from ..engine.compiler import Compiler
from ..pipeline import WorkflowGenerationPipeline


def f1(expected: Counter, actual: Counter) -> float:
    hit = sum((expected & actual).values())
    total = sum(expected.values()) + sum(actual.values())
    return 2 * hit / total if total else 1.0


def shape(workflow: dict) -> tuple[Counter, Counter]:
    types = {n["key"]: n["nodeTypeId"] for n in workflow["nodes"]}
    nodes = Counter(types.values())
    edges = Counter((types[e["from"]], types[e["to"]], e["kind"]) for e in workflow["edges"])
    return nodes, edges


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["library", "challenge"], default="library",
                        help="challenge = held-out prompts written after the library was built")
    parser.add_argument("--only", default="")
    parser.add_argument("--no-review", action="store_true")
    parser.add_argument("--thinking", choices=["never", "repair", "always"])
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()

    changes: dict = {"enable_review": not args.no_review, "request_timeout_s": 1800}
    if args.thinking:
        changes["thinking"] = args.thinking
    pipeline = WorkflowGenerationPipeline(WorkflowSettings(**changes))
    pipeline.catalog.ensure_loaded()
    wanted = {x for x in args.only.split(",") if x}
    if args.suite == "challenge":
        from .authored import CHALLENGE

        items = [{"id": f"challenge-{n}", "prompt": p, "spec": sp} for n, (p, sp) in enumerate(CHALLENGE, 1)]
    else:
        items = pipeline.retriever.items
    items = [i for i in items if not wanted or i["id"] in wanted]
    out = Path("eval_reports/workflows")
    out.mkdir(parents=True, exist_ok=True)
    gate = asyncio.Semaphore(args.concurrency)

    async def one(item: dict) -> dict:
        async with gate:
            result = await pipeline.run(item["prompt"], options={"holdout_similarity": 0.6})
        spec_notes = [n for n in result.response.metadata.notes if n.startswith("auto-fix")]
        response = result.response
        row = {"id": item["id"], "status": response.status, "node_f1": 0.0, "edge_f1": 0.0,
               "seconds": response.metadata.elapsed_ms / 1000,
               "errors": [e.message for e in response.validation.errors], "auto_fixes": spec_notes}
        if response.workflow:
            truth = Compiler(pipeline.catalog).compile(json.loads(json.dumps(item["spec"]))).workflow
            expected, actual = shape(truth), shape(response.workflow)
            row["node_f1"], row["edge_f1"] = (round(f1(e, a), 3) for e, a in zip(expected, actual))
            (out / f"{item['id']}.muntq.json").write_text(
                json.dumps(response.workflow, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{row['id']:<12} {row['status']:<20} node={row['node_f1']:.2f} "
              f"edge={row['edge_f1']:.2f} {row['seconds']:.0f}s", flush=True)
        return row

    rows = await asyncio.gather(*(one(i) for i in items))
    count = max(1, len(rows))
    summary = {
        "auto_fix_rate": round(sum(bool(r["auto_fixes"]) for r in rows) / count, 3),
        "prompts": len(rows),
        "node_f1": round(sum(r["node_f1"] for r in rows) / count, 3),
        "edge_f1": round(sum(r["edge_f1"] for r in rows) / count, 3),
        "exact_graph": round(sum(r["node_f1"] == r["edge_f1"] == 1.0 for r in rows) / count, 3),
        "valid": round(sum(r["status"].startswith("valid") for r in rows) / count, 3),
        "mean_seconds": round(sum(r["seconds"] for r in rows) / count, 1),
    }
    Path(f"eval_reports/v2-{args.suite}-latest.json").write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
