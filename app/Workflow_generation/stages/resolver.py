"""Stage 3 — Deterministic node resolution (abstract plan → WorkflowPlan).

The model said *what* must happen; this stage decides *which real catalog node*
does it.  Everything here is pure Python:

1. **Hard filters first** — availability policy, trigger/branch/join role,
   operation-axis compatibility (``match_operation``), **capability**
   (``stages/capabilities.py``: the step's required operations must be
   performable by the node), the **provider policy** (MUNTQ by default, a
   third-party model only when the request names it) and IO compatibility.
   A candidate that fails any check is never ranked; a missing capability is
   never substituted by a vaguely related node.
2. **Ranking** — a lexical intent score (the shared ``matching`` helpers) gated
   at ``settings.resolution_min_score``, with the hybrid retrieval score used
   only as a *ranking* signal among candidates that already passed the gate.
   Embedding similarity alone can never select a node, and no candidate is ever
   forced: below the gate the step is reported unresolved.
3. **Configuration hints** — ``preset_config`` is derived from catalog metadata
   only (matched operation option, input type, condition rules built from the
   tested output path).  Never invented fields.
4. **Edges** — MAIN edges from ``depends_on``, ROUTE edges from
   ``on_true``/``on_false`` with catalog-declared labels, then the shared
   deterministic ``repair_plan`` normalisation (with trigger insertion disabled:
   a missing trigger is reported, not forced).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ..catalog.manager import NodeCatalogManager
from ..config import WorkflowSettings
from ..retrieval.engine import RetrievalResult
from ..schemas import (
    AbstractCondition,
    AbstractPlan,
    AbstractStep,
    AnalyzedRequirements,
    PlanNode,
    PlanRoute,
    PlannedCondition,
    WorkflowPlan,
)
from . import capabilities as caps
from .configurator import _SECRET_INPUTS, parse_options
from .matching import STOPWORDS, concept_match, intent_score, match_operation, plan_intent
from .planner import repair_plan

logger = logging.getLogger(__name__)

#: Capability words appended to the intent probe so a step matches on *role*
#: ("tests something and splits the flow") and not only on business nouns.
_KIND_MARKERS: dict[str, tuple[str, ...]] = {
    "condition": ("condition", "branch", "test"),
    "join": ("join", "merge"),
}

#: The unambiguous operation axis: an input literally named ``operation`` with
#: declared options (muntq/LLM/SAP/convert-to-file nodes).  ``mode`` is
#: deliberately excluded — its meaning differs per node.
_OPERATION_INPUT_KEY = "operation"

#: Plain-language operators → the strings the reference workflow uses.
_OPERATOR_MAP = {
    "equals": "is equal to",
    "is equal to": "is equal to",
    "=": "is equal to",
    "==": "is equal to",
    "not equals": "is not equal to",
    "not equal to": "is not equal to",
    "is not equal to": "is not equal to",
    "!=": "is not equal to",
    "greater than": "is greater than",
    "is greater than": "is greater than",
    ">": "is greater than",
    "less than": "is less than",
    "is less than": "is less than",
    "<": "is less than",
    "contains": "contains",
    "does not contain": "does not contain",
    "starts with": "starts with",
    "ends with": "ends with",
    "is empty": "is empty",
    "is not empty": "is not empty",
}

#: Operators that need no right-hand value.
_VALUELESS_OPERATORS = {"is empty", "is not empty"}


@dataclass
class ResolutionChoice:
    """Why one node type won for one abstract step (kept for tests/reports)."""

    step_id: str
    node_type_id: str
    score: float
    intent: float
    retrieval: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class ResolveOutcome:
    plan: WorkflowPlan
    issues: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    choices: dict[str, ResolutionChoice] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def resolve_plan(
    abstract: AbstractPlan,
    analysis: AnalyzedRequirements,
    retrieval: RetrievalResult,
    catalog: NodeCatalogManager,
    settings: WorkflowSettings,
    *,
    prompt: str | None = None,
) -> ResolveOutcome:
    catalog.ensure_loaded()
    issues: list[str] = []
    unresolved: list[str] = list(abstract.unresolved_requirements)
    choices: dict[str, ResolutionChoice] = {}

    # Provider policy: the request may name a model provider explicitly; the
    # deployment default (MUNTQ) applies to every other AI requirement.
    requested = caps.requested_provider(prompt, *caps.requirement_corpus(analysis))

    if not abstract.steps:
        unresolved.append(
            "The step plan is empty: no workflow could be derived from the request."
        )
        plan = WorkflowPlan(
            workflow_name=abstract.workflow_name or analysis.workflow_name,
            workflow_description=abstract.workflow_description,
            summary=abstract.summary,
            nodes=[],
            unresolved_requirements=list(unresolved),
            assumptions=list(dict.fromkeys([*abstract.assumptions, *analysis.assumptions])),
        )
        plan, repair_issues = repair_plan(
            plan, analysis, retrieval, catalog, settings, insert_trigger=False
        )
        issues.extend(repair_issues)
        return ResolveOutcome(plan=plan, issues=issues, unresolved=unresolved)

    ret_scores = _retrieval_scores(retrieval)
    resolved: dict[str, PlanNode] = {}
    known_apps = _known_apps(analysis)

    # --- 1. resolve every step against the active catalog ---------------- #
    for step in abstract.steps:
        step_ops = caps.step_operations(step, analysis)
        entry, choice, why = _resolve_step(
            step, analysis, ret_scores, catalog, settings, known_apps,
            step_ops=step_ops, requested=requested,
        )
        if entry is None:
            line = (
                f"Step '{step.id}' ({(step.intent or '').strip()[:90]}) could not be "
                f"resolved to an available node — {why}. The requirement it carried "
                "is not covered."
            )
            issues.append(f"resolve: {line}")
            unresolved.append(line)
            continue
        choices[step.id] = choice
        node, preset_issues, preset_unresolved = _build_node(step, entry, catalog, step_ops)
        resolved[step.id] = node
        # a step that names an application extends the workflow's app set
        known_apps |= _entry_apps(entry)
        issues.extend(preset_issues)
        unresolved.extend(preset_unresolved)

    # --- 2. edges: depends_on → MAIN, on_true/on_false → ROUTE ------------ #
    issues.extend(_wire_edges(abstract, resolved, catalog, settings, unresolved))

    # --- 3. condition rules from catalog output paths (needs both passes) -- #
    _apply_conditions(abstract, resolved, catalog, issues, unresolved)

    # --- 4. shared deterministic normalisation (never inserts a trigger) --- #
    plan = WorkflowPlan(
        workflow_name=abstract.workflow_name or analysis.workflow_name,
        workflow_description=abstract.workflow_description,
        summary=abstract.summary or "Resolved from the abstract step plan.",
        nodes=list(resolved.values()),
        join_required=abstract.join_required,
        unresolved_requirements=list(dict.fromkeys(unresolved)),
        assumptions=list(dict.fromkeys([*abstract.assumptions, *analysis.assumptions])),
    )
    plan, repair_issues = repair_plan(
        plan, analysis, retrieval, catalog, settings, insert_trigger=False
    )
    issues.extend(f"resolve: {i}" for i in repair_issues)

    # repair_plan may drop nodes (unreachable / unusable conditions); keep the
    # unresolved report aligned so nothing is claimed as covered.
    surviving = {n.id for n in plan.nodes}
    for step in abstract.steps:
        if step.id in resolved and step.id not in surviving:
            for ref in step.requirement_refs:
                line = f"Requirement '{ref}' (step '{step.id}') was dropped during graph repair."
                if line not in plan.unresolved_requirements:
                    plan.unresolved_requirements.append(line)

    if plan.nodes and not any(n.role == "trigger" for n in plan.nodes):
        line = (
            "No trigger could be resolved for this workflow — it cannot start until a "
            "trigger capability is available or the request names one."
        )
        if line not in plan.unresolved_requirements:
            plan.unresolved_requirements.append(line)

    plan.unresolved_requirements = list(dict.fromkeys(plan.unresolved_requirements))
    return ResolveOutcome(
        plan=plan,
        issues=issues,
        unresolved=list(plan.unresolved_requirements),
        choices=choices,
    )


# --------------------------------------------------------------------------- #
# 1a. hard filters + ranking
# --------------------------------------------------------------------------- #


def _resolve_step(
    step: AbstractStep,
    analysis: AnalyzedRequirements,
    ret_scores: dict[str, float],
    catalog: NodeCatalogManager,
    settings: WorkflowSettings,
    known_apps: set[str] | None = None,
    step_ops: frozenset[str] | set[str] | None = None,
    requested: str | None = None,
) -> tuple[dict[str, Any] | None, ResolutionChoice | None, str]:
    probe = _probe(step, analysis)
    primary_probe = _probe(step, analysis, primary=True)
    if not probe:
        return None, None, "the step carries no describable intent"
    known_apps = known_apps or set()
    required_ops = set(step_ops or ())

    gate = settings.resolution_min_score
    eligible: list[tuple[float, float, dict[str, Any], list[str]]] = []
    best_rejected: tuple[float, dict[str, Any]] | None = None  # (intent, entry)
    reject_reasons: dict[str, str] = {}

    for entry in catalog.all_nodes(include_unavailable=False):
        blocked, reason = _hard_filters(step, entry, catalog, required_ops, requested)
        if blocked:
            type_id = str(entry.get("nodeTypeId"))
            if type_id not in reject_reasons:
                reject_reasons[type_id] = reason
            continue
        lex = min(
            1.0,
            max(intent_score(probe, entry), intent_score(primary_probe, entry)),
        )
        if best_rejected is None or lex > best_rejected[0]:
            best_rejected = (lex, entry)
        if lex < gate:
            continue
        score, reasons = _rank(
            step, entry, lex, ret_scores, catalog, known_apps, required_ops
        )
        eligible.append((score, lex, entry, reasons))

    if not eligible:
        blocked = sorted(set(reject_reasons.values()))
        suffix = f" — {'; '.join(blocked[:2])}" if blocked else ""
        if best_rejected is not None:
            lex, entry = best_rejected
            return (
                None,
                None,
                f"best available candidate '{entry.get('nodeTypeId')}' scored "
                f"{lex:.2f} < resolution_min_score {gate:.2f}",
            )
        if required_ops:
            wanted = ", ".join(sorted(required_ops))
            return (
                None,
                None,
                "no available node performs the required operation(s) "
                f"[{wanted}]"
                + (f" for provider '{requested}'" if requested else "")
                + suffix,
            )
        return None, None, "the catalog has no candidate for this step's role" + suffix

    score, lex, entry, reasons = max(eligible, key=lambda t: (t[0], t[1]))
    type_id = str(entry.get("nodeTypeId"))
    choice = ResolutionChoice(
        step_id=step.id,
        node_type_id=type_id,
        score=round(score, 4),
        intent=round(lex, 4),
        retrieval=round(ret_scores.get(type_id, 0.0), 4),
        reasons=reasons,
    )
    return entry, choice, ""


def _known_apps(analysis: AnalyzedRequirements) -> set[str]:
    """Applications the request itself names — the workflow's app vocabulary."""
    out: set[str] = set()
    for value in (analysis.trigger.source_app, *analysis.applications):
        out |= _app_tokens(value)
    return out


def _entry_apps(entry: dict[str, Any]) -> set[str]:
    return _app_tokens(entry.get("appId")) | _app_tokens(entry.get("appName"))


def _app_tokens(value: Any) -> set[str]:
    text = str(value or "").strip().lower()
    if not text:
        return set()
    return {token for token in re.split(r"[^a-z0-9]+", text) if len(token) >= 3}


def _probe(step: AbstractStep, analysis: AnalyzedRequirements, *, primary: bool = False) -> set[str]:
    """Intent words for lexical scoring.

    ``primary=True`` keeps only the step's own statement (intent + its
    condition/trigger text).  The full probe adds the operation axis, the data
    dependencies and the covered requirement descriptions — useful extra
    evidence, but it *dilutes* the score of a clearly-worded intent, so the
    resolver scores a candidate with the better of the two.
    """
    parts: list[Any] = [step.intent]
    if not primary:
        parts += [step.operation or "", *step.requires, *step.produces]
        # The requirements the step claims to cover are the ground truth of *what*
        # it must do — a vague step intent must not lose them.
        for ref in step.requirement_refs:
            req = _requirement(analysis, ref)
            if req is None:
                continue
            parts += [
                getattr(req, "description", "") or "",
                getattr(req, "target_app", "") or "",
                getattr(req, "source_app", "") or "",
            ]
    if step.kind == "condition" and step.condition is not None:
        parts += [
            step.condition.description,
            step.condition.field or "",
            step.condition.operator or "",
        ]
    if step.kind == "trigger":
        parts += [analysis.trigger.event, analysis.trigger.source_app or ""]
    probe = plan_intent(parts)
    probe |= set(_KIND_MARKERS.get(step.kind, ()))
    return probe


def _requirement(analysis: AnalyzedRequirements, ref: str) -> Any | None:
    for group in (analysis.actions, analysis.conditions, analysis.error_handling):
        for req in group:
            if getattr(req, "id", "") == ref:
                return req
    return None


_TOKEN_SPAN = re.compile(r"[A-Za-z][A-Za-z0-9']*")

#: Verbs that demand a *new* object.  The object's head noun is then checked
#: against the candidate's own description: a node that says the object
#: "already exists" (or updates an "existing" one) cannot satisfy an intent
#: that asks to create it.
_CREATE_VERBS = frozenset({"create", "make", "generate", "build"})

#: Words that end the created object's noun phrase ("create a spreadsheet
#: **to hold** the report" → the object is "spreadsheet", not the whole rest).
_OBJECT_STOP = frozenset({
    "in", "into", "for", "to", "with", "from", "and", "or", "that", "which",
    "inside", "of", "on", "at", "by", "after", "before", "until", "while",
    "so", "then", "where", "whose", "per", "as", "via", "using", "because",
})

_ARTICLES_NEW = frozenset({"a", "an", "the", "new"})


def _head_action(intent: str) -> str:
    """The content word the step opens with — the action it asks for.

    "Add the calculated metrics …" opens with *add*; a node whose own title
    contains that verb ("Add a row") advertises exactly this action, while one
    titled "Create a sheet in a spreadsheet" offers a different one.
    """
    for raw in _TOKEN_SPAN.findall(intent or ""):
        word = raw.lower()
        if len(word) < 3 or word in STOPWORDS:
            continue
        stemmed = caps.stemmed_words(word)
        return next(iter(stemmed)) if stemmed else ""
    return ""


def _created_object(intent: str) -> str:
    """Head noun of the first create-verb clause ("create a new spreadsheet"
    → "spreadsheet"), articles and the word "new" skipped; "" when the intent
    contains no creation demand."""
    words = [w.lower() for w in _TOKEN_SPAN.findall(intent or "")]
    for i, word in enumerate(words):
        if word not in _CREATE_VERBS:
            continue
        object_words: list[str] = []
        for following in words[i + 1:]:
            if following in _OBJECT_STOP:
                break
            if following in _ARTICLES_NEW:
                continue
            object_words.append(following)
        if object_words:
            return object_words[-1]  # the noun-phrase head
        return ""
    return ""


def _hard_filters(
    step: AbstractStep,
    entry: dict[str, Any],
    catalog: NodeCatalogManager,
    required_ops: set[str] | None = None,
    requested: str | None = None,
) -> tuple[bool, str]:
    """Role / capability / provider / IO compatibility.  ``(True, reason)`` = rejected."""
    if step.kind == "trigger":
        if not entry.get("isTrigger"):
            return True, "not a trigger"
    elif step.kind == "condition":
        if not entry.get("branching"):
            return True, "cannot branch"
    elif step.kind == "join":
        if not entry.get("joins"):
            return True, "cannot join branches"
    else:  # action
        if entry.get("isTrigger"):
            return True, "a trigger cannot serve an action step"
        if entry.get("branching"):
            return True, "a branching node cannot serve a plain action step"
        if entry.get("joins"):
            return True, "a join node cannot serve a plain action step"
        # creation intent vs. a node that presupposes the object already
        # exists: "Create a new Google spreadsheet" cannot be served by the
        # node whose own description says it works on "a spreadsheet that
        # already exists" (and "create a new row" is not "an existing row").
        created = _created_object(step.intent or "")
        if created:
            evidence = " ".join(
                str(entry.get(k) or "")
                for k in ("name", "description", "summary")
            )
            noun = re.escape(created)
            contradiction = (
                rf"\b{noun} that already exists\b|\bexisting {noun}\b"
                rf"|\b{noun} already exists\b"
            )
            if re.search(contradiction, evidence, re.IGNORECASE):
                return (
                    True,
                    f"the step creates '{created}' but this node only works with "
                    f"one that already exists",
                )

    # operation axis: a node that HAS one must be able to perform the operation
    if step.operation:
        options = _operation_options(entry)
        if options and match_operation(step.operation, options) is None:
            # The operation hint is free text the planner wrote; the intent-
            # derived capabilities are stronger evidence. When the node
            # already performs a required operation, the hint's phrasing
            # ("convert to file" vs the node's "Convert to CSV") must not
            # overrule what the step actually says it needs.
            vouched = bool(required_ops) and (
                set(required_ops)
                & set(caps.implied_operations(caps.cached_node_operations(entry)))
            )
            if not vouched:
                return True, f"operation '{step.operation}' is not one of its operations"

    # capability axis: every operation the step requires must be performable by
    # this node — a missing capability is never papered over with a vaguely
    # related node.  The node's ops are closed under the generalisation table
    # (a sheet read *is* a data retrieval).
    if required_ops:
        node_ops = caps.implied_operations(caps.cached_node_operations(entry))
        if not (set(required_ops) & set(node_ops)):
            missing = ", ".join(sorted(set(required_ops) - set(node_ops)))
            return True, f"does not perform [{missing}]"

    # provider policy: MUNTQ by default, a third-party model only on request
    if not caps.provider_allows(entry, requested):
        return True, caps.provider_note(entry, requested)

    # IO compatibility: an action that needs upstream data must be able to take
    # it — a node without a single non-secret input cannot consume anything.
    if step.kind == "action" and step.requires:
        inputs = [i for i in (entry.get("inputs") or []) if isinstance(i, dict)]
        if not any(i.get("key") not in _SECRET_INPUTS for i in inputs):
            return True, "declares no input that could receive upstream data"

    return False, ""


def _rank(
    step: AbstractStep,
    entry: dict[str, Any],
    lex: float,
    ret_scores: dict[str, float],
    catalog: NodeCatalogManager,
    known_apps: set[str],
    required_ops: set[str] | None = None,
) -> tuple[float, list[str]]:
    type_id = str(entry.get("nodeTypeId"))
    reasons: list[str] = []
    score = lex
    if lex >= 0.5:
        reasons.append(f"intent {lex:.2f}")

    # Retrieval *refines* an already-plausible candidate; it can never make an
    # implausible one win, so its weight scales with the lexical score.
    ret = ret_scores.get(type_id, 0.0)
    if ret > 0:
        score = lex * (1.0 + 0.35 * ret)
        reasons.append(f"retrieval {ret:.2f}")

    if step.app:
        app = step.app.strip().lower()
        app_id = str(entry.get("appId") or "").lower()
        app_name = str(entry.get("appName") or "").lower()
        if app and (app in app_id or app in app_name or app_id in app or app_name in app):
            score += 0.15
            reasons.append(f"named app '{step.app}'")

    # Staying inside the application vocabulary the request already established
    # (the trigger's app, the apps the analysis named, the apps earlier steps
    # picked) — "email finance" after a Gmail trigger should not jump to Outlook.
    shared = _entry_apps(entry) & known_apps
    if shared:
        score += 0.15
        reasons.append(f"uses the workflow's app '{sorted(shared)[0]}'")

    if step.operation:
        options = _operation_options(entry)
        if options and match_operation(step.operation, options):
            score += 0.10
            reasons.append(f"operation '{step.operation}'")

    # The action the step opens with, echoed in the candidate's own title:
    # "Add the calculated metrics …" wants the node *titled* "Add a row", not
    # the one that creates an empty tab.  Matched against the name and the id's
    # capability part only — not the app prefix or the description, where
    # "Adds a new sheet" would blur the two.
    head = _head_action(getattr(step, "intent", "") or "")
    if head and head in caps.stemmed_words(
        f"{entry.get('name') or ''} {type_id.rsplit('.', 1)[-1]}"
    ):
        score += 0.12
        reasons.append(f"title offers '{head}'")

    # A candidate that can do *everything* the step asks for beats one that
    # merely intersects it (an "extract and email" step must not land on a
    # node that only emails).
    if required_ops:
        if required_ops <= set(
            caps.implied_operations(caps.cached_node_operations(entry))
        ):
            score += 0.10
            reasons.append("performs every required operation")

    if step.kind == "condition":
        labels = catalog.branching_labels(type_id)
        if labels == ["true", "false"]:
            score += 0.08
            reasons.append("boolean branch")

    if step.produces and not catalog.output_paths(type_id):
        score -= 0.12
        reasons.append("declares no outputs for the data it produces")

    return score, reasons


def _operation_options(entry: dict[str, Any]) -> list[str]:
    for spec in entry.get("inputs") or []:
        if isinstance(spec, dict) and spec.get("key") == _OPERATION_INPUT_KEY:
            return parse_options(spec.get("options"))
    return []


def _retrieval_scores(retrieval: RetrievalResult) -> dict[str, float]:
    out: dict[str, float] = {}
    for group in (retrieval.nodes, retrieval.triggers, retrieval.branching, retrieval.joins):
        for item in group:
            out[item.node_type_id] = max(out.get(item.node_type_id, 0.0), item.final_score)
    return out


# --------------------------------------------------------------------------- #
# 1b. node construction + catalog-backed preset configuration
# --------------------------------------------------------------------------- #


def _build_node(
    step: AbstractStep,
    entry: dict[str, Any],
    catalog: NodeCatalogManager,
    required_ops: set[str] | frozenset[str] | None = None,
) -> tuple[PlanNode, list[str], list[str]]:
    issues: list[str] = []
    unresolved: list[str] = []
    preset: dict[str, Any] = {}

    # --- operation axis --------------------------------------------------- #
    options = _operation_options(entry)
    if options and step.operation:
        matched = match_operation(step.operation, options)
        if matched:
            preset["operation"] = matched
    if "operation" not in preset and options:
        # No explicit hint: derive the catalog's own option from what the step
        # requires, so a classification step never runs as Extract.
        derived = caps.operation_option_for(set(required_ops or ()), options)
        if derived:
            preset["operation"] = derived

    # --- input type hint for the AI operation node ------------------------ #
    if entry.get("nodeTypeId") == "muntq.ai-operation":
        text = " ".join([step.intent, *step.requires, *step.produces]).lower()
        if any(w in text for w in ("pdf", "file", "attachment", "document", "image", "scan")):
            preset["inputType"] = "File"
        elif any(w in text for w in ("text", "message", "body", "chat", "content")):
            preset["inputType"] = "Text"

    name = step.intent.strip()[:100]
    if step.kind == "condition" and step.condition is not None and step.condition.description:
        name = step.condition.description.strip()[:100] or name
    node = PlanNode(
        id=step.id,
        node_type_id=str(entry.get("nodeTypeId")),
        role=step.kind,
        name=name or str(entry.get("name") or step.id),
        purpose=step.intent,
        requirement_refs=list(step.requirement_refs),
        preset_config=preset,
        notes=[],
    )
    return node, issues, unresolved


def _apply_conditions(
    abstract: AbstractPlan,
    resolved: dict[str, PlanNode],
    catalog: NodeCatalogManager,
    issues: list[str],
    unresolved: list[str],
) -> None:
    """Second pass: turn abstract conditions into catalog-backed rules."""
    non_condition_ids = {
        sid for sid, node in resolved.items() if node.role != "condition"
    }
    for step in abstract.steps:
        node = resolved.get(step.id)
        if node is None or node.role != "condition" or step.condition is None:
            continue
        entry = catalog.get(node.node_type_id)
        if entry is None or "conditions" not in catalog.input_keys(node.node_type_id):
            continue  # e.g. router: route rules format is undocumented — no preset

        cond = step.condition
        source_id = _condition_source(step, abstract, non_condition_ids, catalog, resolved)
        if source_id is None:
            line = (
                f"Condition '{(cond.description or step.intent)[:80]}' has no resolved "
                "upstream step to test; its branch rules were not configured."
            )
            issues.append(f"resolve: {step.id}: {line}")
            unresolved.append(line)
            continue

        source_node = resolved[source_id]
        source_entry = catalog.get(source_node.node_type_id) or {}
        outputs = catalog.output_paths(source_node.node_type_id)
        if not outputs:
            line = (
                f"Condition '{(cond.description or step.intent)[:80]}' tests "
                f"'{source_id}' which declares no outputs; its branch rules were not "
                "configured."
            )
            issues.append(f"resolve: {step.id}: {line}")
            unresolved.append(line)
            continue

        operator = _map_operator(cond.operator)
        value = (cond.value or "").strip()
        if not value and operator not in _VALUELESS_OPERATORS:
            line = (
                f"Condition '{(cond.description or step.intent)[:80]}' has no comparison "
                "value; supply it before the workflow can branch."
            )
            if line not in unresolved:
                unresolved.append(line)

        # Typed operand selection: never the first declared output, never an
        # output whose type cannot be evaluated with this operator.
        source_operation = (source_node.preset_config or {}).get("operation")
        path, basis = _select_condition_path(
            source_entry, outputs, cond, operator, value,
            operation=str(source_operation) if source_operation else None,
        )
        if path is None:
            line = (
                f"Condition '{(cond.description or step.intent)[:80]}' tests "
                f"'{source_id}', but none of its outputs ({', '.join(outputs)}) can be "
                f"evaluated with '{operator}'; its branch rules were not configured."
            )
            issues.append(f"resolve: {step.id}: {line}")
            if line not in unresolved:
                unresolved.append(line)
            continue

        left = "{{node:%s/%s}}" % (source_id, path)
        node.preset_config["conditions"] = [
            {
                "combinator": "AND",
                "rules": [{"left": left, "operator": operator, "right": value}],
            }
        ]
        node.condition = PlannedCondition(
            source_step=source_id,
            source_path=path,
            operator=operator,
            value=value,
            description=cond.description or step.intent,
        )
        issues.append(
            f"resolve: {step.id}: condition left = '{left}' ({basis})."
        )


def _condition_source(
    step: AbstractStep,
    abstract: AbstractPlan,
    candidate_ids: set[str],
    catalog: NodeCatalogManager,
    resolved: dict[str, PlanNode],
) -> str | None:
    """The tested step: explicit source, else the nearest resolved dependency.

    A source that declares no outputs can only be crossed when it *passes its
    items through* (a filter, a field edit) — then the tested value genuinely
    comes from further upstream.  A node that produces new data of its own (an
    API call) is never crossed: testing its upstream would silently evaluate
    the wrong value.
    """
    cond = step.condition
    seen: set[str] = set()
    queue: list[str] = []
    if cond is not None and cond.source_step:
        queue.append(cond.source_step)
    queue.extend(step.depends_on)

    def _enqueue(current: str) -> None:
        upstream = abstract.step(current)
        if upstream is None:
            return
        if upstream.condition is not None and upstream.condition.source_step:
            queue.append(upstream.condition.source_step)
        queue.extend(upstream.depends_on)

    while queue:
        current = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        if current in candidate_ids:
            node = resolved.get(current)
            node_type = node.node_type_id if node is not None else None
            if node_type and catalog.output_paths(node_type):
                return current
            if node is not None and _passes_items_through(catalog.get(node_type) or {}):
                _enqueue(current)
                continue
            return current
        _enqueue(current)
    return None


def _passes_items_through(entry: dict[str, Any]) -> bool:
    """Does this node forward its incoming items unchanged (catalog evidence)?"""
    if not isinstance(entry, dict):
        return False
    for spec in entry.get("inputs") or []:
        if isinstance(spec, dict) and spec.get("kind") == "conditions":
            return True  # filter / if: the tested items flow through
    return str(entry.get("nodeTypeId") or "") == "transform.edit-fields"


def _map_operator(raw: str | None) -> str:
    text = (raw or "").strip()
    if not text:
        return "is equal to"
    return _OPERATOR_MAP.get(text.lower(), text)


_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _sample_leaves(entry: dict[str, Any], container: str) -> list[str]:
    """Leaf keys the catalog's own ``sampleOutput`` shows under ``container``.

    These are the only sub-paths the catalog proves exist inside a structured
    output (``Intelligence.Result.invoice_no`` …).
    """
    sample = entry.get("sampleOutput")
    if not isinstance(sample, dict) or not container:
        return []
    current: Any = sample
    for part in container.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return []
    out: list[str] = []

    def walk(value: Any, prefix: str) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                walk(nested, f"{prefix}.{key}" if prefix else str(key))
        elif prefix:
            out.append(prefix)

    walk(current, "")
    return out


def _is_classification_field(field: str) -> bool:
    lowered = field.lower()
    return any(marker in lowered for marker in ("classif", "categor", "label"))


def _classify_container(entry: dict[str, Any], outputs: list[str]) -> str | None:
    """The structured output that holds an operation's result payload.

    The Classify contract's keys (``label``/``confidence``/``reason``) live
    under it, so a branch rule must reference ``<container>.label`` — a bare
    ``label`` is not a declared output path and ``UNKNOWN_OUTPUT_PATH`` is
    raised for it (the reference exports write ``Intelligence.Result.label``).
    """
    structured = [
        path for path in outputs
        if caps.output_type(entry, path) in caps.STRUCTURED_TYPES
    ]
    if not structured:
        return None
    ranked = sorted(
        structured,
        key=lambda path: (concept_match("result", path), -outputs.index(path)),
        reverse=True,
    )
    best = ranked[0]
    return best if concept_match("result", best) >= 0.45 else structured[0]


def _select_condition_path(
    entry: dict[str, Any],
    outputs: list[str],
    cond: AbstractCondition,
    operator: str,
    value: str,
    *,
    operation: str | None = None,
) -> tuple[str | None, str]:
    """Pick the output a branch rule may legally test — or ``None``.

    Deterministic tiers, and **no invented keys**:

    0. the source runs ``Classify`` — the platform's classify contract returns
       ``{"label", "confidence", "reason"}``, so a classification test belongs
       on ``<result container>.label`` (the container-prefixed path the
       validator accepts; never a free-text field name appended to the
       container, and never a bare ``label``, which is not declared);
    1. a declared path whose concept matches what the condition says it tests
       *and* whose type the operator can evaluate;
    2. a *grounded* sub-path: a leaf the catalog's own ``sampleOutput`` shows,
       or — for a row-shaped output keyed by the sheet's own headers — a
       single identifier the request itself names;
    3. failing that, a type-compatible declared path (any when the condition
       names no field, concept-matched otherwise).

    When nothing is compatible the condition stays unconfigured and is
    reported — an untestable rule must never be silently wired to whatever
    output happens to come first.
    """
    types = {path: caps.output_type(entry, path) for path in outputs}
    field = (cond.field or "").strip()

    # --- tier 0: the Classify result contract ---------------------------- #
    if operation == "Classify":
        # The contract's keys live *under* the node's structured result
        # output; a bare "label" is not a declared path and the validator
        # rejects it (the reference exports write Intelligence.Result.label).
        container = _classify_container(entry, outputs)
        if (
            container
            and _is_classification_field(field)
            and caps.operand_problem(caps.TEXT, operator, value) is None
        ):
            return (
                f"{container}.label",
                "the Classify result's 'label' (the platform's classify contract)",
            )
        if container:
            for leaf in ("confidence", "reason"):
                sub = f"{container}.{leaf}"
                leaf_type = caps.output_type(entry, sub)
                if (
                    concept_match(field, leaf) >= 0.45
                    and caps.operand_problem(leaf_type, operator, value) is None
                ):
                    return (
                        sub,
                        f"matched '{field}' in the Classify result ({leaf_type})",
                    )

    ranked = sorted(((concept_match(field, path), path) for path in outputs), reverse=True)
    for score, path in ranked:
        if score >= 0.45 and caps.operand_problem(types[path], operator, value) is None:
            return path, f"matched '{field}' ({types[path]}, concept {score:.2f})"

    # --- tier 2: grounded sub-paths only --------------------------------- #
    if field and "{{" not in field and "/" not in field:
        containers = sorted(
            (p for p in outputs if types[p] in caps.STRUCTURED_TYPES),
            key=lambda p: (concept_match(field, p), -outputs.index(p)),
            reverse=True,
        )
        for container in containers:
            # (a) leaves the catalog's sampleOutput proves exist
            best_leaf, best_score = None, 0.0
            for leaf in _sample_leaves(entry, container):
                sub = f"{container}.{leaf}"
                score = max(concept_match(field, leaf), concept_match(field, sub))
                if score > best_score:
                    best_leaf, best_score = leaf, score
            if best_leaf is not None and best_score >= 0.45:
                sub = f"{container}.{best_leaf}"
                sub_type = types.get(sub) or caps.output_type(entry, sub)
                if caps.operand_problem(sub_type, operator, value) is None:
                    return (
                        sub,
                        f"matched '{field}' in the sample of '{container}' "
                        f"(concept {best_score:.2f})",
                    )
            # (b) a mapping whose keys are data- or configuration-defined:
            # the sheet's own header names, the extraction schema's fields, a
            # form's own answers.  The *requirement* names the key (that is the
            # ``{{node:x/Container.key}}`` convention the reference exports
            # use); free-text field names are still rejected by the identifier
            # rule, so no sentence ever becomes a path.
            description = " ".join(
                str(o.get("description") or "")
                for o in entry.get("outputs") or []
                if isinstance(o, dict) and str(o.get("path") or "") == container
            ).lower()
            keys_are_data_defined = bool(_sample_leaves(entry, container)) or any(
                marker in description for marker in ("keyed", "header", "the row")
            )
            if _IDENTIFIER_RE.match(field) and keys_are_data_defined:
                sub = f"{container}.{field}"
                sub_type = types.get(sub) or caps.output_type(entry, sub)
                if caps.operand_problem(sub_type, operator, value) is None:
                    return (
                        sub,
                        f"'{field}' is a key of the row-shaped output '{container}'",
                    )

    # --- tier 3: declared, type-compatible, concept-plausible ------------ #
    compatible = [
        path for path in outputs
        if caps.operand_problem(types[path], operator, value) is None
    ]
    if not field:
        if compatible:
            best = max(compatible, key=lambda path: -outputs.index(path))
            return best, f"type-compatible {types[best]} output for '{operator}'"
        return None, ""
    for score, path in sorted(
        ((concept_match(field, path), path) for path in compatible), reverse=True
    ):
        if score >= 0.35:
            return path, f"matched '{field}' ({types[path]}, concept {score:.2f})"
    return None, ""


# --------------------------------------------------------------------------- #
# 2. edges
# --------------------------------------------------------------------------- #


def _wire_edges(
    abstract: AbstractPlan,
    resolved: dict[str, PlanNode],
    catalog: NodeCatalogManager,
    settings: WorkflowSettings,
    unresolved: list[str],
) -> list[str]:
    issues: list[str] = []

    # MAIN edges from depends_on (dependency → dependent)
    for step in abstract.steps:
        node = resolved.get(step.id)
        if node is None:
            continue
        for dep in step.depends_on:
            source = resolved.get(dep)
            if source is None or source.id == node.id:
                continue
            if node.id not in source.next:
                source.next.append(node.id)

    # ROUTE edges from on_true / on_false (null = explicit terminal branch)
    for step in abstract.steps:
        node = resolved.get(step.id)
        if node is None or node.role != "condition":
            continue
        labels = catalog.branching_labels(node.node_type_id) or list(settings.router_labels)
        true_label = "true" if "true" in labels else labels[0]
        false_label = "false" if "false" in labels else (
            labels[1] if len(labels) > 1 else labels[-1]
        )
        routes: list[PlanRoute] = []
        if step.on_true is not None:
            routes.append(PlanRoute(label=true_label, order=0, next=step.on_true))
        if step.on_false is not None:
            routes.append(PlanRoute(label=false_label, order=1, next=step.on_false))
        if not routes:
            # both targets explicitly null → terminal branch intent preserved;
            # the validator reports whether this runtime supports it.
            routes.append(PlanRoute(label=true_label, order=0, next=None))
            routes.append(PlanRoute(label=false_label, order=1, next=None))
        node.routes = routes
        node.next = []

    # An action that depends on a condition step but got no branch slot never
    # becomes a route target: the condition only exits through its routes
    # (wired above), so this step would silently become UNCONDITIONAL.  The
    # plan did not say which branch it belongs to — deterministic code cannot
    # guess — so it stays reachable on the main path AND the ambiguity is
    # reported instead of hidden.  A step that IS named by on_true/on_false is
    # already on its branch; that wiring is correct and never reported.
    route_targets = {
        route.next
        for node in resolved.values()
        for route in node.routes
        if route.next
    }
    for step in abstract.steps:
        node = resolved.get(step.id)
        if node is None or step.kind != "action" or step.id in route_targets:
            continue
        condition_deps = [
            dep for dep in step.depends_on
            if (resolved.get(dep) is not None and resolved[dep].role == "condition")
        ]
        if not condition_deps:
            continue
        line = (
            f"Step '{step.id}' ({(step.intent or '').strip()[:80]}) depends on a "
            f"branch condition ('{condition_deps[0]}') without naming which branch "
            "it belongs to; it was placed on the main path instead of a branch — "
            "confirm the branch it should run on."
        )
        issues.append(f"resolve: {step.id}: {line}")
        if line not in unresolved:
            unresolved.append(line)

    # Steps whose dependency did not resolve: keep them reachable by linking the
    # nearest resolved ancestor, otherwise the nearest preceding resolved step.
    # A step that already has incoming flow (e.g. it is a branch target) is
    # never given an extra MAIN edge.
    for index, step in enumerate(abstract.steps):
        node = resolved.get(step.id)
        if node is None or node.role == "trigger":
            continue
        if _has_incoming(node.id, resolved):
            continue
        source = _nearest_resolved_ancestor(step, abstract, resolved)
        if source is None:
            source = _nearest_preceding_resolved(index, abstract, resolved)
        if source is None:
            issues.append(
                f"resolve: step '{step.id}' has no resolved predecessor and could not "
                "be linked; it may be dropped as unreachable."
            )
            continue
        if node.id not in resolved[source].next:
            resolved[source].next.append(node.id)
            issues.append(
                f"resolve: step '{step.id}' inherited its unresolved dependency from "
                f"'{source}'."
            )
    return issues


def _has_incoming(node_id: str, resolved: dict[str, PlanNode]) -> bool:
    for other in resolved.values():
        if node_id in other.next:
            return True
        if any(r.next == node_id for r in other.routes):
            return True
    return False


def _nearest_resolved_ancestor(
    step: AbstractStep, abstract: AbstractPlan, resolved: dict[str, PlanNode]
) -> str | None:
    seen: set[str] = set()
    queue: list[str] = list(step.depends_on)
    if step.condition is not None and step.condition.source_step:
        queue.append(step.condition.source_step)
    while queue:
        current = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        node = resolved.get(current)
        # a condition only exits through its routes — never MAIN-link from it
        if node is not None and node.role != "condition":
            return current
        upstream = abstract.step(current)
        if upstream is not None:
            if upstream.condition is not None and upstream.condition.source_step:
                queue.append(upstream.condition.source_step)
            queue.extend(upstream.depends_on)
    return None


def _nearest_preceding_resolved(
    index: int, abstract: AbstractPlan, resolved: dict[str, PlanNode]
) -> str | None:
    for earlier in reversed(abstract.steps[:index]):
        node = resolved.get(earlier.id)
        if node is None or node.role == "condition":
            continue
        # an explicit terminal branch must stay terminal
        if any(r.next is None for r in node.routes):
            continue
        return node.id
    return None
