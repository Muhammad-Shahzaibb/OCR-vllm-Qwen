"""Live accuracy evaluation against the 29 manual exports (More workflows).

Parses the prompts straight out of ``More workflows.docx``, maps each prompt to
its manual JSON ground truth by content (verified by titles), runs the real
pipeline against the deployed endpoint, and scores node selection.

Mapping (content-based; the JSON folder's numbering is shifted for 16-19):

    docx  1..15  ->  JSON  1..15
    docx 17..20  ->  JSON 16..19
    docx 21..29  ->  JSON 21..29
    docx 16      ->  excluded (no manual JSON exists)
    prompt 10    ->  JSON 10 + google-sheets.create-sheet (the prompt demands
                     the tab setup that variant 10a carries)
    variants 3a / 10a / 20-* are ignored

Conflict policy: the prompt wins where a JSON contradicts its own prompt
(M03 wait, M08/X23/X27/X29 form triggers, M11 router, X26 reply) — those are
accepted near-misses, not regressions.

Usage (from the repo root):

    .\\venv\\Scripts\\python.exe scripts\\eval_more29.py
    .\\venv\\Scripts\\python.exe scripts\\eval_more29.py --only P05,P15
    .\\venv\\Scripts\\python.exe scripts\\eval_more29.py --concurrency 2 --resume

Outputs:
    app/existing_workflows/generated/<ID>-<slug>.muntq.json
    eval_reports/more29-<timestamp>.json
    eval_reports/more29-latest.json
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_promptsuite import run_one  # noqa: E402  (shared runner + score())

DOCX = ROOT / "app" / "existing_workflows" / "More Workflows" / "More workflows.docx"
MW_DIR = DOCX.parent
REPORTS = ROOT / "eval_reports"
FALLBACK_TXT = Path(r"C:\Users\My PC\AppData\Local\Temp\opencode\more_workflows_doc.txt")

#: docx prompt number -> manual JSON number (content-verified by titles).
GTMAP: dict[int, int] = {}
for _n in range(1, 16):
    GTMAP[_n] = _n
for _n in range(17, 21):
    GTMAP[_n] = _n - 1
for _n in range(21, 30):
    GTMAP[_n] = _n
# docx 16 (Weekly Regional Revenue) intentionally absent: no JSON exists.

_NUMBERED = re.compile(r"^(\d+)[.\s]")


def _docx_paragraphs(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml").decode("utf-8")
    out: list[str] = []
    for pm in re.finditer(r"<w:p[ >].*?</w:p>|<w:p/>", xml, re.S):
        runs = re.findall(r"<w:t[^>]*>(.*?)</w:t>", pm.group(0), re.S)
        out.append(html.unescape("".join(runs)).strip())
    return out


def _pairs_from_lines(lines: list[str]) -> list[tuple[int, str, str]]:
    pairs: list[tuple[int, str, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m = _NUMBERED.match(line)
        if not line or not m:
            i += 1
            continue
        number = int(m.group(1))
        j, parts = i + 1, []
        while j < len(lines) and not _NUMBERED.match(lines[j].strip()):
            if lines[j].strip():
                parts.append(lines[j].strip())
            j += 1
        if parts and 1 <= number <= 29:
            pairs.append((number, line, " ".join(parts)))
        i = j
    return pairs


def parse_prompts() -> dict[int, dict]:
    pairs = _pairs_from_lines(_docx_paragraphs(DOCX))
    if len(pairs) != 29 and FALLBACK_TXT.exists():
        pairs = _pairs_from_lines(FALLBACK_TXT.read_text(encoding="utf-8").splitlines())
    if len(pairs) != 29:
        raise SystemExit(f"expected 29 prompts, parsed {len(pairs)} from {DOCX}")
    return {
        number: {"number": number, "title": title, "prompt": prompt}
        for number, title, prompt in pairs
    }


def json_nodes(number: int) -> list[str]:
    files = [
        p
        for p in MW_DIR.glob(f"{number}-*.json")
        if not re.match(rf"^{number}[a-z]-", p.name)
    ]
    if not files:
        raise SystemExit(f"no manual JSON for number {number}")
    data = json.loads(files[0].read_text(encoding="utf-8"))
    nodes = [str(n.get("type") or n.get("nodeTypeId")) for n in data.get("nodes", [])]
    if number == 10:
        # the prompt demands the one-time tab setup variant 10a carries.
        nodes = [*nodes, "google-sheets.create-sheet"]
    return nodes


def build_entries() -> list[dict]:
    prompts = parse_prompts()
    entries: list[dict] = []
    for number in sorted(prompts):
        if number not in GTMAP:
            print(f"P{number:02d} skipped (no manual JSON ground truth)")
            continue
        meta = prompts[number]
        entries.append(
            {
                "id": f"P{number:02d}",
                "number": number,
                "title": meta["title"],
                "prompt": meta["prompt"],
                "expected": json_nodes(GTMAP[number]),
                "gt_json": GTMAP[number],
            }
        )
    return entries


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    entries = build_entries()
    if args.only:
        wanted = {s.strip().upper() for s in args.only.split(",") if s.strip()}
        entries = [e for e in entries if e["id"] in wanted]
    if args.limit:
        entries = entries[: args.limit]

    done: dict[str, dict] = {}
    latest = REPORTS / "more29-latest.json"
    if args.resume and latest.exists():
        prev = json.loads(latest.read_text(encoding="utf-8"))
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
        if scored
        else 0.0,
        "exact_rate": round(sum(r["scores"]["exact"] for r in scored) / len(scored), 4)
        if scored
        else 0.0,
        "trigger_rate": round(
            sum(r["scores"]["trigger_ok"] for r in scored) / len(scored), 4
        )
        if scored
        else 0.0,
        "valid_rate": round(
            sum(
                1
                for r in all_results
                if r["status"] in ("valid", "valid_with_warnings")
            )
            / len(all_results),
            4,
        )
        if all_results
        else 0.0,
        "mean_nodes": round(sum(r.get("node_count", 0) for r in scored) / len(scored), 2)
        if scored
        else 0,
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ground_truth": "manual JSONs (content-mapped), prompt wins on conflicts",
        "aggregate": agg,
        "results": sorted(all_results, key=lambda r: r["id"]),
    }
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    (REPORTS / f"more29-{stamp}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    latest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== AGGREGATE (manual-JSON ground truth) ===")
    print(json.dumps(agg, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
