"""N-way router (``branches``) + export-key shape coverage.

The multi-way split is an architectural feature: the abstract plan may carry
``branches`` (label + optional condition + target) instead of
``on_true``/``on_false``, and the resolver must turn that into

* ROUTE edges carrying the plan's own labels (``conditions-per-route``),
* a ``routes`` config entry per branch in the reference export format,
* per-route rules grounded in a declared upstream output — or an honest
  unresolved line, never an invented one.

The key tests pin the export convention learned from the examples: short
semantic kebab slugs (≤ 4 significant words), never a truncated sentence.
"""

from __future__ import annotations

from typing import Any

from app.Workflow_generation.catalog.manager import NodeCatalogManager
from app.Workflow_generation.config import WorkflowSettings
from app.Workflow_generation.retrieval.engine import RetrievalResult
from app.Workflow_generation.schemas import (
    AbstractBranch,
    AbstractPlan,
    AbstractStep,
    ActionRequirement,
    AnalyzedRequirements,
    TriggerRequirement,
)
from app.Workflow_generation.stages.graph_builder import _key_base
from app.Workflow_generation.stages.resolver import resolve_plan


def _analysis(actions: list[tuple[str, str]] | None = None, *, branching: bool = True) -> AnalyzedRequirements:
    actions = actions or [
        ("normalize", "calculate the order tier with a code node"),
        ("expedite", "create an expedited order record"),
        ("log", "add the silver order as a new row in Google Sheets"),
        ("approve", "queue the order for manual approval"),
    ]
    return AnalyzedRequirements(
        workflow_name="Order tier routing",
        trigger=TriggerRequirement(event="an order arrives", source_app="webhook"),
        actions=[
            ActionRequirement(id=aid, description=desc, kind="other", explicit=True)
            for aid, desc in actions
        ],
        applications=["google-sheets"],
        needs_branching=branching,
    )


def _router_steps() -> list[dict[str, Any]]:
    return [
        {"id": "s1", "kind": "trigger", "intent": "a new order arrives through the webhook"},
        {"id": "s2", "kind": "action", "intent": "calculate the order tier with a code node",
         "depends_on": ["s1"]},
        {
            "id": "s3",
            "kind": "condition",
            "intent": "route the order by its tier bucket",
            "depends_on": ["s2"],
            "branches": [
                {"label": "Gold", "next": "s4",
                 "condition": {"field": "tier bucket", "operator": "is equal to",
                               "value": "gold"}},
                {"label": "Silver", "next": "s5",
                 "condition": {"field": "tier bucket", "operator": "is equal to",
                               "value": "silver"}},
                {"label": "Manual", "next": "s6"},
            ],
        },
        {"id": "s4", "kind": "action", "intent": "create an expedited order record",
         "depends_on": ["s3"]},
        {"id": "s5", "kind": "action",
         "intent": "add the silver order as a new row in Google Sheets",
         "depends_on": ["s3"]},
        {"id": "s6", "kind": "action", "intent": "queue the order for manual approval",
         "depends_on": ["s3"]},
    ]


def _resolve(steps, analysis, catalog, settings):
    plan = AbstractPlan(steps=steps, workflow_name=analysis.workflow_name)
    return resolve_plan(plan, analysis, RetrievalResult(), catalog, settings)


# --------------------------------------------------------------------------- #
# schema tolerance
# --------------------------------------------------------------------------- #


class TestAbstractBranchShape:
    def test_string_condition_is_coerced_not_rejected(self):
        """The model sometimes writes ``condition`` as a bare string."""
        step = AbstractStep.model_validate({
            "id": "s3", "kind": "condition", "intent": "route by tier",
            "branches": [{"label": "Gold", "next": "s4", "condition": "tier equals gold"}],
        })
        assert step.branches[0].condition is not None
        assert "tier equals gold" in step.branches[0].condition.description

    def test_single_branch_object_is_wrapped(self):
        step = AbstractStep.model_validate({
            "id": "s3", "kind": "condition", "intent": "route",
            "branches": {"label": "Gold", "next": "s4"},
        })
        assert isinstance(step.branches, list) and len(step.branches) == 1

    def test_aliases_for_label_and_next(self):
        branch = AbstractBranch.model_validate({"name": "Hot leads", "to": "s5"})
        assert branch.label == "Hot leads"
        assert branch.next == "s5"

    def test_string_condition_on_step_is_coerced(self):
        step = AbstractStep.model_validate({
            "id": "s3", "kind": "condition", "intent": "if amount is high",
            "condition": "amount > 100", "on_true": "s4", "on_false": "s5",
        })
        assert step.condition is not None
        assert step.condition.description == "amount > 100"


# --------------------------------------------------------------------------- #
# resolver: ROUTE edges + routes config
# --------------------------------------------------------------------------- #


class TestRouterResolution:
    def test_router_resolves_and_wires_three_routes(self, catalog, settings):
        analysis = _analysis()
        outcome = _resolve(_router_steps(), analysis, catalog, settings)
        router = next(
            (n for n in outcome.plan.nodes if n.node_type_id == "flow-control.router"), None
        )
        assert router is not None, [n.node_type_id for n in outcome.plan.nodes]

        assert [r.label for r in router.routes] == ["Gold", "Silver", "Manual"]
        assert [r.order for r in router.routes] == [0, 1, 2]
        # each route leads to a step (the validator's ROUTE-edge contract)
        assert [r.next for r in router.routes] == ["s4", "s5", "s6"]
        # a router routes only: no MAIN successors of its own
        assert router.next == []

    def test_router_routes_config_matches_reference_format(self, catalog, settings):
        analysis = _analysis()
        outcome = _resolve(_router_steps(), analysis, catalog, settings)
        router = next(n for n in outcome.plan.nodes if n.node_type_id == "flow-control.router")
        routes = (router.preset_config or {}).get("routes")
        assert isinstance(routes, list) and len(routes) == 3
        assert [r["label"] for r in routes] == ["Gold", "Silver", "Manual"]

        gold = routes[0]
        assert gold["conditions"], "a stated condition must produce a rule"
        rule = gold["conditions"][0]["rules"][0]
        assert rule["left"].startswith("{{node:") and rule["left"].endswith("}}")
        assert rule["operator"] == "is equal to"
        assert rule["right"] == "gold"
        assert gold["conditions"][0]["combinator"] == "AND"

        # a branch without a stated condition is a catch-all, not an invented rule
        manual = routes[2]
        assert manual["conditions"] == []

    def test_router_rules_are_grounded_in_a_declared_output(self, catalog, settings):
        analysis = _analysis()
        outcome = _resolve(_router_steps(), analysis, catalog, settings)
        router = next(n for n in outcome.plan.nodes if n.node_type_id == "flow-control.router")
        source = (router.condition.source_step if router.condition else None)
        assert source, "router condition should record the tested step"
        source_type = next(n.node_type_id for n in outcome.plan.nodes if n.id == source)
        outputs = catalog.output_paths(source_type)
        path = router.condition.source_path
        if outputs:
            # declared outputs: the rule must reference one of them verbatim
            assert path in outputs, f"{path} not among declared outputs {outputs}"
        else:
            # pass-through source (code/http…): grounded in the stated field,
            # exactly as the reference exports do (normalize-tier/TierBucket)
            assert path == "TierBucket", path
            rule = (router.preset_config.get("routes") or [])[0]["conditions"][0]["rules"][0]
            assert rule["left"] == "{{node:%s/TierBucket}}" % source

    def test_duplicate_branch_labels_are_disambiguated(self, catalog, settings):
        steps = _router_steps()
        steps[2]["branches"] = [
            {"label": "Gold", "next": "s4"},
            {"label": "Gold", "next": "s5"},
            {"label": "Manual", "next": "s6"},
        ]
        analysis = _analysis()
        outcome = _resolve(steps, analysis, catalog, settings)
        router = next(n for n in outcome.plan.nodes if n.node_type_id == "flow-control.router")
        labels = [r.label for r in router.routes]
        assert len(labels) == len(set(labels)), labels

    def test_repair_keeps_custom_route_labels(self, catalog, settings):
        """``conditions-per-route`` labels come from the plan, not the config."""
        from app.Workflow_generation.schemas import PlanNode, PlanRoute
        from app.Workflow_generation.stages.planner import _align_route_labels

        node = PlanNode(
            id="s3", node_type_id="flow-control.router", name="route by tier",
            role="condition",
            routes=[
                PlanRoute(label="Gold", order=0, next="s4"),
                PlanRoute(label="Silver", order=1, next="s5"),
                PlanRoute(label="Manual", order=2, next="s6"),
            ],
        )
        issues: list[str] = []
        aligned = _align_route_labels(node, catalog, settings, issues)
        assert [r.label for r in aligned] == ["Gold", "Silver", "Manual"]
        # no "declared labels" complaint: the catalog declares none for routers
        assert not [i for i in issues if "not declared" in i]


# --------------------------------------------------------------------------- #
# export key shape
# --------------------------------------------------------------------------- #


class TestExportKeyShape:
    def test_keys_drop_filler_and_cap_at_four_words(self):
        assert _key_base(
            "Send the sales manager an email saying the target was achieved", "gmail.send-message"
        ) == "send-sales-manager-email"

    def test_trigger_key_skips_start_and_workflow(self):
        assert _key_base(
            "Start the workflow every weekday at 8 AM", "schedule.every"
        ) == "weekday-8-am"

    def test_keys_are_kebab_and_bounded(self):
        samples = [
            "Retrieve the latest sales records from Google Sheets",
            "Calculate the total sales amount from the retrieved data",
            "Delete the completed import tab from the spreadsheet",
            "Reply to the same email thread with the generated summary",
            "Classify the incoming email as a question, complaint, or spam",
        ]
        for name in samples:
            key = _key_base(name, "x.y")
            assert len(key) <= 48, key
            assert len(key.split("-")) <= 4, key
            assert key == key.lower()
            assert " " not in key and "--" not in key

    def test_empty_name_falls_back_to_node_type(self):
        assert _key_base("", "google-sheets.add-row") == "add-row"
        assert _key_base(None, "flow-control.if") == "if"
