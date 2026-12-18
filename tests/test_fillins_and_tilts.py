"""Fill-ins are warnings, not gaps — and the ranking tilts that follow.

Two independent accuracy rules are pinned here:

* a value the user still owes (spreadsheet id, recipient, service path …) must
  never fail validation — it is blanked into the document and reported as a
  ``FILL_IN_REQUIRED_INPUT`` warning, while a *structural* gap (an unresolvable
  step, unwired branch rules) stays an unresolved requirement;
* the ranker's intent tilts: a duration is a time-pause (never an approval),
  a search head reads mail (never sends it), and an "aggregate … total …
  count" step may resolve below the lexical gate when nothing clears it.
"""

from __future__ import annotations

import asyncio

from app.Workflow_generation.catalog.manager import NodeCatalogManager
from app.Workflow_generation.config import WorkflowSettings
from app.Workflow_generation.pipeline import _split_fill_ins
from app.Workflow_generation.retrieval.engine import RetrievalResult
from app.Workflow_generation.schemas import (
    AbstractPlan,
    AnalyzedRequirements,
    ConfigurationBatch,
    NodeConfigProposal,
    PlanNode,
    WorkflowPlan,
)
from app.Workflow_generation.stages.configurator import configure_nodes
from app.Workflow_generation.stages.resolver import resolve_plan

from conftest import FakeLLM, make_analysis


def _configure(llm, plan, catalog, settings):
    return asyncio.run(
        configure_nodes(llm, plan, catalog, settings, prompt="do something useful")
    )


def _resolve(catalog, settings, intent: str, *, kind: str = "action", **step_kwargs):
    analysis = make_analysis(
        "tilt", trigger_event="the workflow starts", actions=[("a", intent)]
    )
    steps = [
        {"id": "s1", "intent": "when the workflow starts", "kind": "trigger"},
        {
            "id": "s2",
            "intent": intent,
            "kind": kind,
            "depends_on": ["s1"],
            **step_kwargs,
        },
    ]
    abstract = AbstractPlan(steps=steps)
    return resolve_plan(abstract, analysis, RetrievalResult(), catalog, settings)


class TestFillInBlanking:
    def test_missing_text_keys_are_blank_not_unresolved(self, catalog, settings):
        plan = WorkflowPlan(
            workflow_name="t",
            nodes=[
                PlanNode(
                    id="s1",
                    node_type_id="google-sheets.add-row",
                    name="Save the extracted rows",
                )
            ],
        )
        llm = FakeLLM(
            ConfigurationBatch=ConfigurationBatch(
                nodes=[NodeConfigProposal(step_id="s1", config={})]
            )
        )
        outcome = _configure(llm, plan, catalog, settings)

        assert outcome.configs["s1"].get("spreadsheetId") == ""
        assert outcome.configs["s1"].get("sheetName") == ""
        assert not any("needs a value" in line for line in outcome.unresolved)
        # the fill-in is still surfaced, as a note
        assert any("fill-in" in issue for issue in outcome.issues)


class TestSplitFillIns:
    def test_value_lines_become_warnings(self):
        kept, fills = _split_fill_ins(
            [
                "Google Sheets spreadsheet ID for step s6",
                "Email address of the sales manager is missing for steps s5 and s6",
                "s5: spreadsheetId",
            ],
            {},
            {"nodes": []},
        )
        assert kept == []
        assert len(fills) == 3

    def test_structural_gaps_stay_unresolved(self):
        gaps = [
            "Step 's2' (Log it) could not be resolved to an available node — "
            "no available node performs the required operation(s) [sheet.write]",
            "Condition 'tier equals gold' tests 's2' which declares no outputs; "
            "its branch rules were not configured.",
            "Node 'X' (s3) needs 'rowsFrom', but none of the upstream outputs "
            "matches it (typed data-flow mismatch).",
        ]
        kept, fills = _split_fill_ins(gaps, {}, {"nodes": []})
        assert kept == gaps
        assert fills == []

    def test_needs_key_line_follows_the_final_document(self):
        line = "Node 'Save it' (s6) needs a value for 'spreadsheetId'."
        step_to_key = {"s6": "save-it"}
        kept, fills = _split_fill_ins(
            [line], step_to_key, {"nodes": [{"key": "save-it", "config": {"spreadsheetId": ""}}]}
        )
        assert fills == [line]

        kept, fills = _split_fill_ins(
            [line], step_to_key, {"nodes": [{"key": "save-it", "config": {}}]}
        )
        assert kept == [line]
        assert fills == []

    def test_structural_config_keys_are_never_fill_ins(self):
        line = "s3: conditions[0].rules[0].left"
        kept, fills = _split_fill_ins([line], {}, {"nodes": []})
        assert kept == [line]
        assert fills == []


class TestRankingTilts:
    def test_duration_pause_is_a_wait_node_not_an_approval(self, catalog, settings):
        outcome = _resolve(
            catalog, settings, "Pause the workflow execution for 2 days"
        )
        node = outcome.plan.node("s2")
        assert node is not None and node.node_type_id == "flow-control.wait"

    def test_search_head_reads_mail_it_does_not_send(self, catalog, settings):
        outcome = _resolve(
            catalog,
            settings,
            "Search Gmail for the latest unread email from the customer with the "
            "subject Order confirmation",
        )
        node = outcome.plan.node("s2")
        assert node is not None and node.node_type_id == "gmail.get-email"

    def test_aggregate_step_resolves_even_below_the_gate(self, catalog, settings):
        outcome = _resolve(
            catalog,
            settings,
            "Aggregate the sales rows into total revenue and order count per region",
        )
        node = outcome.plan.node("s2")
        assert node is not None and node.node_type_id == "transform.aggregate"
        assert not any("could not be resolved" in u for u in outcome.unresolved)

    def test_named_provider_node_clears_the_gate(self, catalog, settings):
        # "MUNTQ AI Operation" shares no words with "write a short narrative
        # summary" — naming the provider must still select its node (M16).
        outcome = _resolve(
            catalog,
            settings,
            "use MUNTQ to write a short narrative summary of the aggregated numbers",
        )
        node = outcome.plan.node("s2")
        assert node is not None and node.node_type_id == "muntq.ai-operation"

    def test_duration_step_never_lands_on_approval(self, catalog, settings):
        outcome = _resolve(
            catalog,
            settings,
            "Pause the run for 2 days before the reminder email goes out",
        )
        node = outcome.plan.node("s2")
        assert node is not None and node.node_type_id == "flow-control.wait"


class TestTriggerOpsNeverLeakIntoActions:
    def test_inbox_wording_does_not_demand_a_trigger_node(self):
        from app.Workflow_generation.stages.capabilities import step_operations
        from app.Workflow_generation.schemas import (
            ActionRequirement,
            TriggerRequirement,
        )

        analysis = AnalyzedRequirements(
            workflow_name="x",
            trigger=TriggerRequirement(event="a webhook receives a customer message"),
            actions=[
                ActionRequirement(
                    id="a1",
                    description=(
                        "Create and send an Outlook email to the support inbox "
                        "containing the complaint message."
                    ),
                    kind="other",
                    explicit=True,
                )
            ],
        )
        step = AbstractPlan(
            steps=[
                {
                    "id": "s4",
                    "intent": "Send the complaint message to the Outlook support inbox",
                    "kind": "action",
                    "requirement_refs": ["a1"],
                }
            ]
        ).steps[0]
        ops = step_operations(step, analysis)
        assert not any(op.startswith("trigger.") for op in ops)
        # the send itself is still recognised
        assert "email.send" in ops


class TestStaleConditionPruning:
    LINES = [
        "Condition 'results exists' has no comparison value; supply it before "
        "the workflow can branch.",
        "Condition 'results exists' tests 's2', but none of its outputs "
        "(Message.Id) can be evaluated with 'exists'; its branch rules were "
        "not configured.",
    ]

    def test_configured_condition_key_prunes_stale_reports(self):
        from app.Workflow_generation.pipeline import _prune_satisfied_reports

        payload = {
            "nodes": [
                {
                    "key": "results-exists",
                    "config": {
                        "conditions": [
                            {
                                "combinator": "AND",
                                "rules": [
                                    {
                                        "left": "{{node:search/Message.Id}}",
                                        "operator": "is not empty",
                                        "right": "",
                                    }
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        assert _prune_satisfied_reports(self.LINES, None, None, payload) == []

    def test_empty_rule_sets_do_not_prune(self):
        from app.Workflow_generation.pipeline import _prune_satisfied_reports

        payload = {"nodes": [{"key": "results-exists", "config": {"conditions": []}}]}
        assert _prune_satisfied_reports(self.LINES, None, None, payload) == self.LINES


def _resolve_steps(catalog, settings, steps, actions, *, trigger_event: str):
    analysis = make_analysis(
        "fixbatch", trigger_event=trigger_event, actions=actions
    )
    abstract = AbstractPlan(steps=steps)
    return resolve_plan(abstract, analysis, RetrievalResult(), catalog, settings)


class TestPauseLexiconAndFilterHosts:
    """The post-eval fix batch, pinned offline.

    * a time pause ("Pause the workflow for 2 days") must select the Wait
      node even though the Approval node's own copy ("Pauses a run until a
      person approves…") lexically matches pause wording better (M03);
    * a genuine approval request keeps the Approval node untouched;
    * a filter-worded condition ("let only … through") is hosted by
      flow-control.filter with a MAIN successor, not an if-node with routes
      (X25/M11); a plain binary condition still selects flow-control.if;
    * a provider the planner names only in the covered requirement (the
      step intent drops "MUNTQ") still floors its operation node (M16).
    """

    def test_pause_head_with_duration_selects_wait_not_approval(
        self, catalog, settings
    ):
        outcome = _resolve(
            catalog,
            settings,
            "Pause the workflow for 2 days before sending the reminder email",
        )
        node = outcome.plan.node("s2")
        assert node is not None and node.node_type_id == "flow-control.wait"

    def test_genuine_approval_request_still_selects_approval(
        self, catalog, settings
    ):
        outcome = _resolve(
            catalog,
            settings,
            "Send the travel request for approval using the approval feature",
        )
        node = outcome.plan.node("s2")
        assert node is not None and node.node_type_id == "flow-control.approval"

    def test_filter_worded_condition_hosts_the_filter_node(
        self, catalog, settings
    ):
        outcome = _resolve_steps(
            catalog,
            settings,
            [
                {
                    "id": "s1",
                    "intent": "when a webhook receives a customer message",
                    "kind": "trigger",
                },
                {
                    "id": "s2",
                    "intent": "Classify the customer message with Muntq AI",
                    "kind": "action",
                    "depends_on": ["s1"],
                },
                {
                    "id": "s3",
                    "intent": "Let only the complaints through and drop the rest",
                    "kind": "condition",
                    "depends_on": ["s2"],
                    "condition": {
                        "source_step": "s2",
                        "field": "classification",
                        "operator": "is equal to",
                        "value": "complaint",
                    },
                    "on_true": "s4",
                    "on_false": None,
                },
                {
                    "id": "s4",
                    "intent": (
                        "Send the complaint to the support inbox as an Outlook email"
                    ),
                    "kind": "action",
                    "depends_on": ["s2"],
                },
            ],
            [("a1", "let only the complaints through and drop the rest")],
            trigger_event="a webhook receives a customer message",
        )
        node = outcome.plan.node("s3")
        assert node is not None and node.node_type_id == "flow-control.filter"
        # a pass-through test has one output: no branch routes, the on_true
        # target continues on the MAIN path (the reference wiring)
        assert node.routes == []
        assert "s4" in node.next

    def test_plain_binary_condition_still_hosts_the_if_node(
        self, catalog, settings
    ):
        outcome = _resolve_steps(
            catalog,
            settings,
            [
                {
                    "id": "s1",
                    "intent": "someone submits a request through the platform's form",
                    "kind": "trigger",
                },
                {
                    "id": "s2",
                    "intent": "send the request for approval using the approval feature",
                    "kind": "action",
                    "depends_on": ["s1"],
                },
                {
                    "id": "s3",
                    "intent": "if the request is approved",
                    "kind": "condition",
                    "depends_on": ["s2"],
                    "condition": {
                        "source_step": "s2",
                        "field": "approval status",
                        "operator": "is equal to",
                        "value": "approved",
                    },
                    "on_true": "s4",
                    "on_false": None,
                },
                {
                    "id": "s4",
                    "intent": "add the request to Google Sheets",
                    "kind": "action",
                    "depends_on": ["s3"],
                },
            ],
            [("a1", "if the request is approved, add it to Google Sheets")],
            trigger_event="someone submits a request through the platform's form",
        )
        node = outcome.plan.node("s3")
        assert node is not None and node.node_type_id == "flow-control.if"

    def test_provider_named_only_by_the_requirement_still_wins(
        self, catalog, settings
    ):
        outcome = _resolve_steps(
            catalog,
            settings,
            [
                {
                    "id": "s1",
                    "intent": "when the workflow starts",
                    "kind": "trigger",
                },
                {
                    "id": "s2",
                    "intent": "write a short narrative summary of the numbers",
                    "kind": "action",
                    "depends_on": ["s1"],
                    "requirement_refs": ["a1"],
                },
            ],
            [("a1", "use MUNTQ to write a short narrative summary of the numbers")],
            trigger_event="the workflow starts",
        )
        node = outcome.plan.node("s2")
        assert node is not None and node.node_type_id == "muntq.ai-operation"


class TestClassifyRoutePaths:
    """A route on a classify node tests the label whatever the plan calls the
    field — "document type", "type", "kind" all mean the classify payload
    (X22's router routes stayed unconfigured until tier 0 learned this)."""

    def _select(self, catalog, field, operator, value):
        from app.Workflow_generation.schemas import AbstractCondition
        from app.Workflow_generation.stages.resolver import _select_condition_path

        entry = catalog.get("muntq.ai-operation")
        outputs = catalog.output_paths("muntq.ai-operation")
        cond = AbstractCondition(
            source_step="s1", field=field, operator=operator, value=value
        )
        path, _basis = _select_condition_path(
            entry, outputs, cond, operator, value,
            operation="Classify file (with AI)",
        )
        return path

    def test_unknown_field_on_a_classify_node_maps_to_the_label(self, catalog):
        assert (
            self._select(catalog, "document type", "is equal to", "invoice")
            == "Intelligence.Result.label"
        )

    def test_confidence_stays_on_the_confidence_leaf(self, catalog):
        path = self._select(catalog, "confidence", "is greater than", "0.9")
        assert path is not None and path.endswith(".confidence")

    def test_a_declared_output_that_matches_the_field_keeps_tier_one(
        self, catalog
    ):
        path = self._select(catalog, "file name", "is equal to", "invoice.pdf")
        assert path == "Intelligence.FileName"
