"""Offline ranking diagnostic: why does the resolver pick node X for step Y?

Runs the real resolver internals (hard filters + intent score + example prior)
on hand-written step intents taken from the failing PROMPT_SUITE cases, and
prints the eligible candidates with their score components.

Usage: .\venv\Scripts\python.exe scripts\diag_rank.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.Workflow_generation.catalog.manager import NodeCatalogManager
from app.Workflow_generation.config import get_workflow_settings
from app.Workflow_generation.schemas import AbstractStep, AnalyzedRequirements, TriggerRequirement
from app.Workflow_generation.stages import capabilities as caps
from app.Workflow_generation.stages import resolver as res
from app.Workflow_generation.stages.example_prior import get_example_prior
from app.Workflow_generation.stages.matching import intent_score

CASES: list[tuple[str, str, str]] = [
    # (label, step intent, expected node id)
    ("D09 notify", "Send a notification to the support manager about the negative feedback", "gmail.send-message"),
    ("M09 email csv", "Email the generated CSV file to the data owner", "gmail.send-message"),
    ("N30 sap get", "Retrieve the specific customer record from SAP by its key", "sap.get-record"),
    ("M04 sap create", "Create a tracking record in SAP for the complaint", "sap.create-record"),
    ("M03 pause 2d", "Pause the workflow execution for 2 days", "flow-control.wait"),
    ("M20 wait approval", "Wait for the approval decision before notifying the on-call engineer", "flow-control.wait"),
    ("M03 send approval", "Send the extracted request for approval using the approval feature", "flow-control.approval"),
    ("N31 search gmail", "Search Gmail for the latest unread email from the customer with the subject Order confirmation", "gmail.get-email"),
    ("M15 search unread", "Search for unread emails from the last 24 hours that have attachments", "gmail.get-email"),
    ("X25 filter complaints", "Let only the complaints through and drop the rest", "flow-control.filter"),
    ("M16 aggregate", "Aggregate the sales rows into total revenue and order count per region", "transform.aggregate"),
]


def main() -> None:
    settings = get_workflow_settings()
    catalog = NodeCatalogManager(settings)
    catalog.ensure_loaded()
    prior = get_example_prior(settings.examples_dir)

    analysis = AnalyzedRequirements(
        workflow_name="diagnostic",
        trigger=TriggerRequirement(event="manual"),
    )

    for label, intent, expected in CASES:
        step = AbstractStep(id="s1", intent=intent, kind="action")
        ops = caps.step_operations(step, analysis)
        probe = res._probe(step, analysis)
        print(f"\n=== {label}  ops={sorted(ops)}")
        print(f"    probe={sorted(probe)}")
        rows = []
        for entry in catalog.all_nodes(include_unavailable=False):
            blocked, reason = res._hard_filters(step, entry, catalog, set(ops), None)
            if blocked:
                if str(entry.get("nodeTypeId")) == expected:
                    print(f"    REJECTED expected {expected}: {reason}")
                continue
            lex = min(1.0, intent_score(probe, entry))
            if lex < settings.resolution_min_score:
                if str(entry.get("nodeTypeId")) == expected:
                    print(f"    BELOW GATE expected {expected}: lex={lex:.3f}")
                continue
            score, reasons = res._rank(step, entry, lex, {}, catalog, set(), set(ops),
                                       probe=probe, prior=prior)
            rows.append((score, lex, str(entry.get("nodeTypeId")), reasons))
        rows.sort(key=lambda r: (-r[0], -r[1]))
        for score, lex, type_id, reasons in rows[:6]:
            mark = "  <== EXPECTED" if type_id == expected else ""
            print(f"    {score:.4f} lex={lex:.3f} {type_id} {reasons}{mark}")


if __name__ == "__main__":
    main()
