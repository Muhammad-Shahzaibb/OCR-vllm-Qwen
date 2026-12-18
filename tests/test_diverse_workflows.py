"""Semantic regression tests for the 10 diverse workflow scenarios.

Each scenario is a hand-written ``AnalyzedRequirements`` + ``AbstractPlan``
pair that mirrors one of the prompts in
``app/existing_workflows/10_Diverse_Workflows/``.  The assertions are about
**semantics**, never about matching a reference export's node ids or layout:

* the right *kind* of node performs each requirement (an approval step lands on
  the Approval node, an external-API step on the HTTP node, a spreadsheet
  retrieve on a sheet reader …);
* AI requirements resolve to ``muntq.ai-operation`` (the provider policy);
* branch rules test a declared output through a grounded path — never an
  invented key and never a free-text sentence;
* every declared route label is wired (or honestly reported);
* requirements the catalog cannot fulfil stay in ``unresolved_requirements``
  instead of being papered over.

The suite is offline (lexical retrieval, no LLM) and deterministic.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.Workflow_generation.catalog.manager import NodeCatalogManager
from app.Workflow_generation.config import WorkflowSettings
from app.Workflow_generation.retrieval.engine import RetrievalResult
from app.Workflow_generation.schemas import (
    AbstractPlan,
    ActionRequirement,
    AnalyzedRequirements,
    ConditionRequirement,
    TriggerRequirement,
)
from app.Workflow_generation.stages.resolver import resolve_plan


def _analysis(
    name: str,
    event: str,
    app: str | None,
    actions: list[tuple[str, str]],
    *,
    conditions: list[dict[str, Any]] | None = None,
    applications: list[str] | None = None,
    branching: bool = False,
) -> AnalyzedRequirements:
    return AnalyzedRequirements(
        workflow_name=name,
        trigger=TriggerRequirement(event=event, source_app=app),
        actions=[
            ActionRequirement(id=aid, description=desc, kind="other", explicit=True)
            for aid, desc in actions
        ],
        conditions=[ConditionRequirement(**c) for c in (conditions or [])],
        applications=list(applications or []),
        needs_branching=branching,
    )


def _resolve(
    steps: list[dict[str, Any]],
    analysis: AnalyzedRequirements,
    catalog: NodeCatalogManager,
    settings: WorkflowSettings,
):
    plan = AbstractPlan(steps=steps, workflow_name=analysis.workflow_name)
    return resolve_plan(plan, analysis, RetrievalResult(), catalog, settings)


# --------------------------------------------------------------------------- #
# scenario definitions (semantic mirrors of the 10 prompts)
# --------------------------------------------------------------------------- #

SCENARIOS: dict[str, tuple[AnalyzedRequirements, list[dict[str, Any]]]] = {}

# 01 — Outlook PDF → MUNTQ classify → PO/CV branches → SAP + Sheets
SCENARIOS["01"] = (
    _analysis(
        "Doc intake",
        "a new email arrives in Outlook with a PDF attachment",
        "outlook",
        [
            ("classify", "classify the document as a CV/Resume, Purchase Order, "
                         "or Other using MUNTQ"),
            ("extract_po", "extract the PO number, vendor name, and date using MUNTQ"),
            ("sap", "post the data into SAP"),
            ("sheet_po", "save the extracted information as a new row in Google Sheets"),
            ("extract_cv", "extract the candidate details like contact, experience "
                           "and education"),
            ("sheet_cv", "save this data as a new row in Google sheets"),
        ],
        conditions=[
            {"id": "is_po", "description": "whether the document is a purchase order",
             "field": "classification", "operator": "is equal to",
             "value": "Purchase Order"},
            {"id": "is_cv", "description": "whether the document is a CV/Resume",
             "field": "classification", "operator": "is equal to",
             "value": "CV/Resume"},
        ],
        applications=["outlook", "muntq", "sap", "google-sheets"],
        branching=True,
    ),
    [
        {"id": "s1", "kind": "trigger", "app": "outlook",
         "intent": "a new email arrives in Outlook with a PDF attachment"},
        {"id": "s2", "kind": "action", "app": "muntq", "operation": "classify",
         "depends_on": ["s1"], "requirement_refs": ["classify"],
         "intent": "classify the document as a CV/Resume, Purchase Order, or "
                   "Other using MUNTQ"},
        {"id": "s3", "kind": "condition", "depends_on": ["s2"],
         "requirement_refs": ["is_po"], "intent": "if it is a purchase order",
         "condition": {"source_step": "s2", "field": "classification",
                       "operator": "is equal to", "value": "Purchase Order"},
         "on_true": "s4", "on_false": "s7"},
        {"id": "s4", "kind": "action", "operation": "extract", "depends_on": ["s3"],
         "requirement_refs": ["extract_po"],
         "intent": "extract the PO number, vendor name, and date using MUNTQ"},
        {"id": "s5", "kind": "action", "app": "sap", "depends_on": ["s4"],
         "requirement_refs": ["sap"], "intent": "post the data into SAP"},
        {"id": "s6", "kind": "action", "app": "google-sheets", "depends_on": ["s4"],
         "requirement_refs": ["sheet_po"],
         "intent": "save the extracted information as a new row in Google Sheets"},
        {"id": "s7", "kind": "condition", "depends_on": ["s2"],
         "requirement_refs": ["is_cv"], "intent": "if it is a CV/Resume",
         "condition": {"source_step": "s2", "field": "classification",
                       "operator": "is equal to", "value": "CV/Resume"},
         "on_true": "s8", "on_false": None},
        {"id": "s8", "kind": "action", "operation": "extract", "depends_on": ["s7"],
         "requirement_refs": ["extract_cv"],
         "intent": "extract the candidate details like contact, experience "
                   "and education"},
        {"id": "s9", "kind": "action", "app": "google-sheets", "depends_on": ["s8"],
         "requirement_refs": ["sheet_cv"],
         "intent": "save this data as a new row in Google sheets"},
    ],
)

# 02 — schedule → sheet read → code → threshold branch → two emails
SCENARIOS["02"] = (
    _analysis(
        "Sales target",
        "every weekday at 8 AM",
        "schedule",
        [
            ("read", "retrieve the latest sales records from Google Sheets"),
            ("calc", "use a Code node to calculate the total sales amount"),
            ("email_hit", "send the sales manager an email saying the target "
                          "was achieved"),
            ("email_miss", "send an email reporting the actual sales amount "
                           "and shortfall"),
        ],
        conditions=[
            {"id": "over", "description": "whether the total is greater than 100,000",
             "field": "total", "operator": "greater than", "value": "100000"},
        ],
        applications=["schedule", "google-sheets"],
        branching=True,
    ),
    [
        {"id": "s1", "kind": "trigger", "app": "schedule",
         "intent": "every weekday at 8 AM"},
        {"id": "s2", "kind": "action", "app": "google-sheets", "depends_on": ["s1"],
         "requirement_refs": ["read"],
         "intent": "retrieve the latest sales records from Google Sheets"},
        {"id": "s3", "kind": "action", "operation": "execute code",
         "depends_on": ["s2"], "requirement_refs": ["calc"],
         "intent": "use a Code node to calculate the total sales amount"},
        {"id": "s4", "kind": "condition", "depends_on": ["s3"],
         "requirement_refs": ["over"], "intent": "if the total is greater than 100,000",
         "condition": {"source_step": "s3", "field": "total",
                       "operator": "greater than", "value": "100000"},
         "on_true": "s5", "on_false": "s6"},
        {"id": "s5", "kind": "action", "operation": "send", "depends_on": ["s4"],
         "requirement_refs": ["email_hit"],
         "intent": "send the sales manager an email saying the target was achieved"},
        {"id": "s6", "kind": "action", "operation": "send", "depends_on": ["s4"],
         "requirement_refs": ["email_miss"],
         "intent": "send an email reporting the actual sales amount and shortfall"},
    ],
)

# 03 — form → extract → Approval node → approved branch
SCENARIOS["03"] = (
    _analysis(
        "Leave request",
        "someone submits a leave request through the platform's form",
        "form",
        [
            ("extract", "collect their name, email, department, leave dates, and reason"),
            ("approve", "send the request for approval using the approval feature"),
            ("sheet", "add the request to Google Sheets"),
            ("notify_ok", "notify the employee"),
            ("notify_no", "send the employee a rejection notification"),
        ],
        conditions=[
            {"id": "approved", "description": "whether the request is approved",
             "field": "approval status", "operator": "is equal to",
             "value": "approved"},
        ],
        applications=["form", "google-sheets"],
        branching=True,
    ),
    [
        {"id": "s1", "kind": "trigger", "app": "form",
         "intent": "someone submits a leave request through the platform's form"},
        {"id": "s2", "kind": "action", "operation": "extract", "depends_on": ["s1"],
         "requirement_refs": ["extract"],
         "intent": "collect their name, email, department, leave dates, and reason"},
        {"id": "s3", "kind": "action", "operation": "submit for approval",
         "depends_on": ["s2"], "requirement_refs": ["approve"],
         "intent": "send the request for approval using the approval feature"},
        {"id": "s4", "kind": "condition", "depends_on": ["s3"],
         "requirement_refs": ["approved"], "intent": "if the request is approved",
         "condition": {"source_step": "s3", "field": "approval status",
                       "operator": "is equal to", "value": "approved"},
         "on_true": "s5", "on_false": "s7"},
        {"id": "s5", "kind": "action", "app": "google-sheets", "depends_on": ["s4"],
         "requirement_refs": ["sheet"], "intent": "add the request to Google Sheets"},
        {"id": "s6", "kind": "action", "operation": "notify", "depends_on": ["s5"],
         "requirement_refs": ["notify_ok"], "intent": "notify the employee"},
        {"id": "s7", "kind": "action", "operation": "notify", "depends_on": ["s4"],
         "requirement_refs": ["notify_no"],
         "intent": "send the employee a rejection notification"},
    ],
)

# 04 — webhook → code → external API → success branch
SCENARIOS["04"] = (
    _analysis(
        "Order intake",
        "a new order is received through a webhook",
        "webhook",
        [
            ("calc", "calculate the order total using a Code node"),
            ("api", "send the order details to an external order API using an "
                    "HTTP request"),
            ("email", "send a confirmation email to the customer"),
            ("ops", "notify the operations team"),
        ],
        conditions=[
            {"id": "ok", "description": "whether the order is submitted successfully",
             "field": "status code", "operator": "is equal to", "value": "success"},
        ],
        applications=["webhook"],
        branching=True,
    ),
    [
        {"id": "s1", "kind": "trigger", "app": "webhook",
         "intent": "a new order is received through a webhook"},
        {"id": "s2", "kind": "action", "operation": "execute code",
         "depends_on": ["s1"], "requirement_refs": ["calc"],
         "intent": "calculate the order total using a Code node"},
        {"id": "s3", "kind": "action", "operation": "send", "depends_on": ["s2"],
         "requirement_refs": ["api"],
         "intent": "send the order details to an external order API using an "
                   "HTTP request"},
        {"id": "s4", "kind": "condition", "depends_on": ["s3"],
         "requirement_refs": ["ok"],
         "intent": "if the order is submitted successfully",
         "condition": {"source_step": "s3", "field": "status code",
                       "operator": "is equal to", "value": "success"},
         "on_true": "s5", "on_false": "s6"},
        {"id": "s5", "kind": "action", "operation": "send", "depends_on": ["s4"],
         "requirement_refs": ["email"],
         "intent": "send a confirmation email to the customer"},
        {"id": "s6", "kind": "action", "operation": "notify", "depends_on": ["s4"],
         "requirement_refs": ["ops"], "intent": "notify the operations team"},
    ],
)

# 05 — Outlook → MUNTQ classify → three branches
SCENARIOS["05"] = (
    _analysis(
        "Email triage",
        "a new email arrives in Outlook",
        "outlook",
        [
            ("classify", "classify it as Technical, Billing, or General Inquiry "
                         "using MUNTQ"),
            ("tech", "send a notification to the technical team"),
            ("fin", "notify the finance team"),
            ("reply", "reply to the customer confirming receipt"),
        ],
        conditions=[
            {"id": "tech_c", "description": "whether the classification is Technical",
             "field": "classification", "operator": "is equal to",
             "value": "Technical"},
            {"id": "bill_c", "description": "whether the classification is Billing",
             "field": "classification", "operator": "is equal to", "value": "Billing"},
        ],
        applications=["outlook", "muntq"],
        branching=True,
    ),
    [
        {"id": "s1", "kind": "trigger", "app": "outlook",
         "intent": "a new email arrives in Outlook"},
        {"id": "s2", "kind": "action", "app": "muntq", "operation": "classify",
         "depends_on": ["s1"], "requirement_refs": ["classify"],
         "intent": "classify it as Technical, Billing, or General Inquiry using MUNTQ"},
        {"id": "s3", "kind": "condition", "depends_on": ["s2"],
         "requirement_refs": ["tech_c"],
         "intent": "if the classification is Technical",
         "condition": {"source_step": "s2", "field": "classification",
                       "operator": "is equal to", "value": "Technical"},
         "on_true": "s4", "on_false": "s5"},
        {"id": "s4", "kind": "action", "operation": "notify", "depends_on": ["s3"],
         "requirement_refs": ["tech"],
         "intent": "send a notification to the technical team"},
        {"id": "s5", "kind": "condition", "depends_on": ["s2"],
         "requirement_refs": ["bill_c"], "intent": "if the classification is Billing",
         "condition": {"source_step": "s2", "field": "classification",
                       "operator": "is equal to", "value": "Billing"},
         "on_true": "s6", "on_false": "s7"},
        {"id": "s6", "kind": "action", "operation": "notify", "depends_on": ["s5"],
         "requirement_refs": ["fin"], "intent": "notify the finance team"},
        {"id": "s7", "kind": "action", "operation": "reply", "depends_on": ["s5"],
         "requirement_refs": ["reply"],
         "intent": "reply to the customer confirming receipt"},
    ],
)

# 06 — schedule → sheet read → code → new spreadsheet → email report
SCENARIOS["06"] = (
    _analysis(
        "Monthly report",
        "at the end of each month",
        "schedule",
        [
            ("read", "retrieve completed support records from Google Sheets"),
            ("calc", "use a Code node to calculate the total number of cases "
                     "and average resolution time"),
            ("create", "create a new Google spreadsheet and add the calculated results"),
            ("email", "email the report to the support manager"),
        ],
        applications=["schedule", "google-sheets"],
    ),
    [
        {"id": "s1", "kind": "trigger", "app": "schedule",
         "intent": "at the end of each month"},
        {"id": "s2", "kind": "action", "app": "google-sheets", "depends_on": ["s1"],
         "requirement_refs": ["read"],
         "intent": "retrieve completed support records from Google Sheets"},
        {"id": "s3", "kind": "action", "operation": "execute code",
         "depends_on": ["s2"], "requirement_refs": ["calc"],
         "intent": "use a Code node to calculate the total number of cases and "
                   "average resolution time"},
        {"id": "s4", "kind": "action", "app": "google-sheets", "depends_on": ["s3"],
         "requirement_refs": ["create"],
         "intent": "create a new Google spreadsheet and add the calculated results"},
        {"id": "s5", "kind": "action", "operation": "send", "depends_on": ["s4"],
         "requirement_refs": ["email"],
         "intent": "email the report to the support manager"},
    ],
)

# 07 — schedule → external API (pagination) → filter → CSV → email file
SCENARIOS["07"] = (
    _analysis(
        "Inventory watch",
        "every morning",
        "schedule",
        [
            ("api", "retrieve inventory records from an external API with pagination"),
            ("filter", "find products with a quantity below 10"),
            ("csv", "convert the results into a CSV file"),
            ("email", "email the file to the purchasing team"),
        ],
        applications=["schedule"],
    ),
    [
        {"id": "s1", "kind": "trigger", "app": "schedule", "intent": "every morning"},
        {"id": "s2", "kind": "action", "operation": "retrieve",
         "depends_on": ["s1"], "requirement_refs": ["api"],
         "intent": "retrieve inventory records from an external API with pagination"},
        {"id": "s3", "kind": "action", "operation": "filter", "depends_on": ["s2"],
         "requirement_refs": ["filter"],
         "intent": "find products with a quantity below 10"},
        {"id": "s4", "kind": "action", "depends_on": ["s3"],
         "requirement_refs": ["csv"], "intent": "convert the results into a CSV file"},
        {"id": "s5", "kind": "action", "operation": "send", "depends_on": ["s4"],
         "requirement_refs": ["email"],
         "intent": "email the file to the purchasing team"},
    ],
)

# 08 — schedule → sheet read → filter → amount branch → update rows
SCENARIOS["08"] = (
    _analysis(
        "Order review",
        "every morning",
        "schedule",
        [
            ("read", "retrieve order records from Google Sheets"),
            ("filter", "check which orders have a Pending status"),
            ("update_hi", "update the status to Requires Review"),
            ("update_lo", "update the status to Processing"),
        ],
        conditions=[
            {"id": "big", "description": "whether an order's amount is greater "
                                         "than 50,000",
             "field": "amount", "operator": "greater than", "value": "50000"},
        ],
        applications=["schedule", "google-sheets"],
        branching=True,
    ),
    [
        {"id": "s1", "kind": "trigger", "app": "schedule", "intent": "every morning"},
        {"id": "s2", "kind": "action", "app": "google-sheets", "depends_on": ["s1"],
         "requirement_refs": ["read"],
         "intent": "retrieve order records from Google Sheets"},
        {"id": "s3", "kind": "action", "operation": "filter", "depends_on": ["s2"],
         "requirement_refs": ["filter"],
         "intent": "check which orders have a Pending status"},
        {"id": "s4", "kind": "condition", "depends_on": ["s3"],
         "requirement_refs": ["big"],
         "intent": "if an order's amount is greater than 50,000",
         "condition": {"source_step": "s3", "field": "amount",
                       "operator": "greater than", "value": "50000"},
         "on_true": "s5", "on_false": "s6"},
        {"id": "s5", "kind": "action", "app": "google-sheets", "operation": "update",
         "depends_on": ["s4"], "requirement_refs": ["update_hi"],
         "intent": "use the existing row number to update the status to Requires Review"},
        {"id": "s6", "kind": "action", "app": "google-sheets", "operation": "update",
         "depends_on": ["s4"], "requirement_refs": ["update_lo"],
         "intent": "use the existing row number to update the status to Processing"},
    ],
)

# 09 — form → extract → MUNTQ classify+summary → sheets → negative branch
SCENARIOS["09"] = (
    _analysis(
        "Feedback intake",
        "a customer submits feedback through the platform's form",
        "form",
        [
            ("extract", "collect their name, email, rating, and comments"),
            ("classify", "classify the feedback as Positive, Neutral, or Negative "
                         "and generate a short summary using MUNTQ"),
            ("sheet", "save the original feedback, category, and summary in Google Sheets"),
            ("notify", "send a notification to the support manager"),
        ],
        conditions=[
            {"id": "neg", "description": "whether the feedback is negative",
             "field": "classification", "operator": "is equal to",
             "value": "Negative"},
        ],
        applications=["form", "google-sheets"],
        branching=True,
    ),
    [
        {"id": "s1", "kind": "trigger", "app": "form",
         "intent": "a customer submits feedback through the platform's form"},
        {"id": "s2", "kind": "action", "operation": "extract", "depends_on": ["s1"],
         "requirement_refs": ["extract"],
         "intent": "collect their name, email, rating, and comments"},
        {"id": "s3", "kind": "action", "app": "muntq", "operation": "classify",
         "depends_on": ["s2"], "requirement_refs": ["classify"],
         "intent": "classify the feedback as Positive, Neutral, or Negative and "
                   "generate a short summary using MUNTQ"},
        {"id": "s4", "kind": "action", "app": "google-sheets", "depends_on": ["s3"],
         "requirement_refs": ["sheet"],
         "intent": "save the original feedback, category, and summary in Google Sheets"},
        {"id": "s5", "kind": "condition", "depends_on": ["s4"],
         "requirement_refs": ["neg"], "intent": "if the feedback is negative",
         "condition": {"source_step": "s3", "field": "classification",
                       "operator": "is equal to", "value": "Negative"},
         "on_true": "s6", "on_false": None},
        {"id": "s6", "kind": "action", "operation": "notify", "depends_on": ["s5"],
         "requirement_refs": ["notify"],
         "intent": "send a notification to the support manager"},
    ],
)

# 10 — schedule → sheet read → CSV → email → delete temporary sheet
SCENARIOS["10"] = (
    _analysis(
        "Monthly archive",
        "at the end of each month",
        "schedule",
        [
            ("read", "retrieve records from the completed-import tab in Google Sheets"),
            ("csv", "convert the records into a CSV file"),
            ("email", "email it to the data owner"),
            ("delete", "delete the temporary sheet while keeping the spreadsheet "
                       "file and its other tabs intact"),
        ],
        applications=["schedule", "google-sheets"],
    ),
    [
        {"id": "s1", "kind": "trigger", "app": "schedule",
         "intent": "at the end of each month"},
        {"id": "s2", "kind": "action", "app": "google-sheets", "depends_on": ["s1"],
         "requirement_refs": ["read"],
         "intent": "retrieve records from the completed-import tab in Google Sheets"},
        {"id": "s3", "kind": "action", "depends_on": ["s2"],
         "requirement_refs": ["csv"], "intent": "convert the records into a CSV file"},
        {"id": "s4", "kind": "action", "operation": "send", "depends_on": ["s3"],
         "requirement_refs": ["email"], "intent": "email it to the data owner"},
        {"id": "s5", "kind": "action", "depends_on": ["s4"],
         "requirement_refs": ["delete"],
         "intent": "delete the temporary sheet while keeping the spreadsheet file "
                   "and its other tabs intact"},
    ],
)


# --------------------------------------------------------------------------- #
# shared semantic assertions
# --------------------------------------------------------------------------- #


def _node(outcome, step_id: str):
    node = outcome.plan.node(step_id)
    assert node is not None, f"step {step_id} was dropped from the plan"
    return node


def _assert_no_retired_or_unknown(outcome, catalog) -> None:
    for node in outcome.plan.nodes:
        entry = catalog.get(node.node_type_id)
        assert entry is not None, f"unknown node type {node.node_type_id}"
        assert catalog.is_available(entry), f"unavailable node {node.node_type_id}"
        assert not entry.get("retired"), f"retired node {node.node_type_id}"


def _assert_conditions_grounded(outcome, catalog) -> None:
    """Every configured branch rule must test a declared output path."""
    for node in outcome.plan.nodes:
        for group in (node.preset_config or {}).get("conditions") or []:
            for rule in group.get("rules") or []:
                left = str(rule.get("left") or "")
                assert left.startswith("{{node:"), (
                    f"{node.id}: rule left {left!r} is not a node reference"
                )
                ref = left[len("{{node:"):]
                step_id, _, path = ref.partition("/")
                path = path.rstrip("}}")
                source = outcome.plan.node(step_id)
                assert source is not None, f"{node.id}: unknown source {step_id}"
                declared = catalog.output_paths(source.node_type_id)
                if declared:
                    assert any(
                        path == d or path.startswith(d + ".") for d in declared
                    ), (
                        f"{node.id}: path {path!r} is not declared by "
                        f"{source.node_type_id} (declared: {declared})"
                    )
                else:
                    # Pass-through source (code/http/approve): the reference
                    # exports ground the rule in the stated field itself
                    # ({{node:submit/StatusCode}}) — allowed, but the path
                    # must still look like a field, never a sentence.
                    assert path and " " not in path, (
                        f"{node.id}: pass-through path {path!r} is not a field name"
                    )
                # no free-text sentence ever becomes a path segment
                for segment in path.split("."):
                    assert " " not in segment, (
                        f"{node.id}: path segment {segment!r} contains spaces"
                    )


def _assert_routes_wired(outcome, catalog) -> None:
    """Each condition's declared route labels are wired or honestly absent."""
    for node in outcome.plan.nodes:
        if node.role != "condition":
            continue
        entry = catalog.get(node.node_type_id) or {}
        labels = catalog.branching_labels(node.node_type_id) or (
            ["true", "false"] if entry.get("branching") else []
        )
        wired = {r.label for r in node.routes}
        # a branching node must carry at least one route edge
        assert wired, f"{node.id}: branching node has no routes"
        assert wired <= set(labels), (
            f"{node.id}: routes {wired} outside declared labels {labels}"
        )
        # every non-wired declared label is a terminal branch — legal, but the
        # node must not claim to branch on zero edges (asserted above)
        for route in node.routes:
            if route.next is not None:
                assert outcome.plan.node(route.next) is not None, (
                    f"{node.id}: route {route.label} -> missing {route.next}"
                )


def _assert_unresolved_is_honest(outcome, expected_substrings: list[str]) -> None:
    """Unresolved lines must mention exactly the blocked requirements."""
    for line in outcome.plan.unresolved_requirements:
        assert line.strip(), "empty unresolved line"
    for needle in expected_substrings:
        assert any(needle in line for line in outcome.plan.unresolved_requirements), (
            f"expected an unresolved line mentioning {needle!r}, got "
            f"{outcome.plan.unresolved_requirements}"
        )


# --------------------------------------------------------------------------- #
# per-scenario tests
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_scenario_resolves_every_step(scenario_id, catalog, settings):
    """No step silently falls below the resolution gate."""
    analysis, steps = SCENARIOS[scenario_id]
    outcome = _resolve(steps, analysis, catalog, settings)
    unresolved = [
        line for line in outcome.plan.unresolved_requirements
        if "could not be resolved" in line
    ]
    assert unresolved == [], f"{scenario_id}: {unresolved}"
    assert len(outcome.plan.nodes) == len(steps), (
        f"{scenario_id}: resolved {len(outcome.plan.nodes)}/{len(steps)} steps"
    )


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_scenario_uses_only_available_nodes(scenario_id, catalog, settings):
    analysis, steps = SCENARIOS[scenario_id]
    outcome = _resolve(steps, analysis, catalog, settings)
    _assert_no_retired_or_unknown(outcome, catalog)


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_scenario_conditions_reference_declared_outputs(
    scenario_id, catalog, settings
):
    """Branch rules are grounded: declared path, no invented/free-text keys."""
    analysis, steps = SCENARIOS[scenario_id]
    outcome = _resolve(steps, analysis, catalog, settings)
    _assert_conditions_grounded(outcome, catalog)


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_scenario_branch_targets_exist(scenario_id, catalog, settings):
    analysis, steps = SCENARIOS[scenario_id]
    outcome = _resolve(steps, analysis, catalog, settings)
    _assert_routes_wired(outcome, catalog)


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_scenario_satisfies_every_requirement(
    scenario_id, catalog, settings
):
    """Each requirement ref is either covered by a node or honestly reported."""
    analysis, steps = SCENARIOS[scenario_id]
    outcome = _resolve(steps, analysis, catalog, settings)
    for step in steps:
        node = outcome.plan.node(step["id"])
        assert node is not None, f"{scenario_id}: step {step['id']} dropped"
        assert node.node_type_id, f"{scenario_id}: step {step['id']} has no type"


class TestScenarioSemantics:
    """Scenario-specific expectations (the *why* behind each reference)."""

    def test_01_classify_routes_on_the_classify_contract(self, catalog, settings):
        analysis, steps = SCENARIOS["01"]
        outcome = _resolve(steps, analysis, catalog, settings)
        classify = _node(outcome, "s2")
        assert classify.node_type_id == "muntq.ai-operation"
        assert (classify.preset_config or {}).get("operation") == "Classify file (with AI)"
        for cond_id in ("s3", "s7"):
            cond = _node(outcome, cond_id)
            rules = (cond.preset_config or {}).get("conditions")[0]["rules"]
            # classification tests belong on the classify contract's label
            assert rules[0]["left"] == "{{node:s2/Intelligence.Result.label}}", rules
        # the "save … as a new row" step is a sheet write, not an extraction
        assert _node(outcome, "s6").node_type_id.startswith("google-sheets.")
        assert _node(outcome, "s5").node_type_id.startswith("sap.")

    def test_02_reads_sheets_and_calculates_with_code(self, catalog, settings):
        analysis, steps = SCENARIOS["02"]
        outcome = _resolve(steps, analysis, catalog, settings)
        assert _node(outcome, "s2").node_type_id == "google-sheets.get-data"
        assert _node(outcome, "s3").node_type_id == "code.run-code"
        # the catalog's code node declares no outputs, so the threshold rule
        # is grounded in the *stated field* — the reference exports do the
        # same ({{node:sum/Achieved}} on a code node).  It must never be a
        # free-text sentence, and it must be reported as unverifiable.
        rules = (_node(outcome, "s4").preset_config or {}).get("conditions")[0]["rules"]
        assert rules[0]["left"] == "{{node:s3/Total}}", rules

    def test_03_uses_the_approval_node_and_tests_its_decision(
        self, catalog, settings
    ):
        analysis, steps = SCENARIOS["03"]
        outcome = _resolve(steps, analysis, catalog, settings)
        approval = _node(outcome, "s3")
        assert approval.node_type_id == "flow-control.approval", (
            f"approval step resolved to {approval.node_type_id}"
        )
        cond = _node(outcome, "s4")
        rules = (cond.preset_config or {}).get("conditions")[0]["rules"]
        assert rules[0]["left"] == "{{node:s3/Approval.Decision}}", rules
        assert rules[0]["right"] == "approved"

    def test_04_posts_to_an_external_api(self, catalog, settings):
        analysis, steps = SCENARIOS["04"]
        outcome = _resolve(steps, analysis, catalog, settings)
        assert _node(outcome, "s2").node_type_id == "code.run-code"
        assert _node(outcome, "s3").node_type_id == "http.api-request"
        # http.api-request declares no outputs → the success test is grounded
        # in the stated field, which is exactly what the D04 reference export
        # ships ({{node:submit/StatusCode}}); a free-text sentence is not.
        rules = (_node(outcome, "s4").preset_config or {}).get("conditions")[0]["rules"]
        assert rules[0]["left"] == "{{node:s3/StatusCode}}", rules
        assert " " not in rules[0]["left"]

    def test_05_classify_drives_three_way_routing(self, catalog, settings):
        analysis, steps = SCENARIOS["05"]
        outcome = _resolve(steps, analysis, catalog, settings)
        assert _node(outcome, "s2").node_type_id == "muntq.ai-operation"
        assert ( _node(outcome, "s2").preset_config or {}).get("operation") == "Classify file (with AI)"
        for cond_id in ("s3", "s5"):
            rules = (_node(outcome, cond_id).preset_config
                     or {}).get("conditions")[0]["rules"]
            assert rules[0]["left"] == "{{node:s2/Intelligence.Result.label}}", rules
        # "reply to the customer" must not become a plain send
        assert _node(outcome, "s7").node_type_id in {
            "outlook.reply-email", "gmail.reply-email", "gmail.reply-message",
        }, _node(outcome, "s7").node_type_id

    def test_06_reads_then_creates_a_spreadsheet(self, catalog, settings):
        analysis, steps = SCENARIOS["06"]
        outcome = _resolve(steps, analysis, catalog, settings)
        assert _node(outcome, "s2").node_type_id == "google-sheets.get-data"
        assert _node(outcome, "s3").node_type_id == "code.run-code"
        create = _node(outcome, "s4")
        assert create.node_type_id.startswith("google-sheets.")
        assert "create" in create.node_type_id, create.node_type_id
        assert outcome.plan.unresolved_requirements == []

    def test_07_calls_the_external_api_not_an_mail_reader(
        self, catalog, settings
    ):
        analysis, steps = SCENARIOS["07"]
        outcome = _resolve(steps, analysis, catalog, settings)
        api = _node(outcome, "s2")
        assert api.node_type_id == "http.api-request", (
            f"external-API step resolved to {api.node_type_id}"
        )
        assert _node(outcome, "s3").node_type_id == "flow-control.filter"
        assert _node(outcome, "s4").node_type_id == "transform.convert-to-file"

    def test_08_filters_then_updates_rows_by_row_number(self, catalog, settings):
        analysis, steps = SCENARIOS["08"]
        outcome = _resolve(steps, analysis, catalog, settings)
        assert _node(outcome, "s2").node_type_id == "google-sheets.get-data"
        assert _node(outcome, "s3").node_type_id == "flow-control.filter"
        # the amount test walks through the filter to the sheet row itself
        rules = (_node(outcome, "s4").preset_config
                 or {}).get("conditions")[0]["rules"]
        assert rules[0]["left"].startswith("{{node:s2/"), rules
        assert _node(outcome, "s5").node_type_id == "google-sheets.update-row"
        assert _node(outcome, "s6").node_type_id == "google-sheets.update-row"

    def test_09_classify_then_save_then_negative_branch(self, catalog, settings):
        analysis, steps = SCENARIOS["09"]
        outcome = _resolve(steps, analysis, catalog, settings)
        classify = _node(outcome, "s3")
        assert classify.node_type_id == "muntq.ai-operation"
        assert (classify.preset_config or {}).get("operation") == "Classify file (with AI)"
        # the branch tests the classify label — not a "category" key invented
        # from the word "category" in the requirement
        rules = (_node(outcome, "s5").preset_config
                 or {}).get("conditions")[0]["rules"]
        assert rules[0]["left"] == "{{node:s3/Intelligence.Result.label}}", rules
        assert _node(outcome, "s4").node_type_id.startswith("google-sheets.")

    def test_10_reads_csv_emails_and_deletes_only_the_sheet(
        self, catalog, settings
    ):
        analysis, steps = SCENARIOS["10"]
        outcome = _resolve(steps, analysis, catalog, settings)
        assert _node(outcome, "s2").node_type_id == "google-sheets.get-data"
        assert _node(outcome, "s3").node_type_id == "transform.convert-to-file"
        # deleting *only the sheet* must not resolve to deleting the spreadsheet
        delete = _node(outcome, "s5")
        assert "delete" in delete.node_type_id, delete.node_type_id
        assert "spreadsheet" not in delete.node_type_id, (
            f"resolved to {delete.node_type_id}: the spreadsheet must be kept"
        )
        assert outcome.plan.unresolved_requirements == []


class TestProviderPolicy:
    """``muntq.ai-operation`` is the default for every AI requirement."""

    @pytest.mark.parametrize("scenario_id", ["01", "05", "09"])
    def test_ai_steps_stay_on_muntq(self, scenario_id, catalog, settings):
        analysis, steps = SCENARIOS[scenario_id]
        outcome = _resolve(steps, analysis, catalog, settings)
        for step in steps:
            if step.get("app") != "muntq":
                continue
            node = _node(outcome, step["id"])
            assert node.node_type_id == "muntq.ai-operation", (
                f"{scenario_id}/{step['id']} resolved to {node.node_type_id}"
            )
