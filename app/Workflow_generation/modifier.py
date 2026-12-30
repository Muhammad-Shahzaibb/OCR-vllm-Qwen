"""Edit an existing workflow with a prompt.

    prepare (verify the input round-trips) -> editor (1 model call, sees the current spec and its
    known problems) -> auto-fix + compile + verify -> repair -> review the change list
    -> merge (untouched nodes copied verbatim) -> never worse than the original

See engine/modify.py for the guarantees about untouched nodes.
"""

from __future__ import annotations

import copy
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .engine import modify as M
from .engine import prompts
from .engine.compiler import Compiled, Compiler, Issue
from .engine.normalize import normalize
from .engine.retrieval import overlap
from .engine.validator import unresolved_requirements, validate
from .llm import LLMError, parse_json_object, strip_reasoning
from .schemas import (
    CatalogInfo,
    ChangedNode,
    GenerationMetadata,
    ModifyWorkflowResponse,
    ValidationIssue,
    ValidationResult,
    WorkflowChanges,
)
from .tools.authored_modify import EDITS

logger = logging.getLogger(__name__)


@dataclass
class ModifyResult:
    response: ModifyWorkflowResponse
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class Edit:
    spec: dict
    compiled: Compiled
    scope: list[str]
    reply: str
    summary: str = ""
    fixes: list[str] = field(default_factory=list)
    unchanged: set[str] = field(default_factory=set)

    @property
    def score(self) -> tuple[int, int]:
        return (0 if self.compiled.workflow else 1, len(self.compiled.errors) + len(self.scope))

    @property
    def problems(self) -> list[str]:
        return [e.message for e in self.compiled.errors] + self.scope


def _hint_text(item: Any) -> str:
    if isinstance(item, dict):
        where = f" (step '{item['node_key']}')" if item.get("node_key") else ""
        return f"{item.get('message') or item.get('code') or json.dumps(item)[:200]}{where}"
    return str(item)


def _pick_edits(instruction: str, problems: list[str], count: int) -> list[dict]:
    query = instruction + " " + " ".join(problems)
    scored = sorted(
        EDITS, key=lambda e: overlap(query, e[2]) + (0.4 if problems and e[1] else 0.0), reverse=True)[:count]
    turns: list[dict] = []
    for before, example_problems, text, summary, after, *loose in reversed(scored):
        shown = {"trigger": before["trigger"], "steps": before["steps"], **({"unattached": loose[0]} if loose else {})}
        turns.append({"role": "user", "content": prompts.modify_user_message(
            M.mask_secrets(shown), example_problems, text)})
        turns.append({"role": "assistant", "content": prompts.modify_answer(
            {"name": after["name"], "trigger": after["trigger"], "steps": after["steps"]}, summary)})
    return turns


async def run_modify(pipeline, workflow: Any, instruction: str, *, workflow_name: str | None = None,
                     options: dict[str, Any] | None = None, hints: list[Any] | None = None,
                     request_id: str | None = None) -> ModifyResult:
    started = time.monotonic()
    request_id = request_id or f"mod-{uuid.uuid4().hex[:12]}"
    settings, catalog, options = pipeline.settings, pipeline.catalog, options or {}
    catalog.ensure_loaded()
    instruction = instruction.strip()

    base = M.prepare(workflow, catalog, max_nodes=settings.modify_max_nodes, max_bytes=settings.modify_max_bytes)
    hint_lines = [_hint_text(h) for h in (hints or [])][:15]
    allowed = options.get("max_correction_attempts")
    allowed = settings.max_correction_attempts if allowed is None else allowed

    examples = []
    if options.get("include_examples", True):
        words = instruction + " " + " ".join({n["nodeTypeId"].split(".")[-1] for n in base.workflow["nodes"]})
        examples = pipeline.retriever.search(instruction, 2, max_chars=settings.example_char_budget // 3)
    head = [{"role": "system", "content": prompts.modify_system_prompt(catalog.reference(), examples)},
            *_pick_edits(instruction, base.problems, settings.modify_examples if options.get("include_examples", True) else 0),
            {"role": "user", "content": prompts.modify_user_message(base.spec, base.problems, instruction, hint_lines)}]
    notes = [f"edited {len(base.nodes)}-node workflow"]
    longest = 0.0
    guard_text = instruction + "\n" + json.dumps(base.workflow, default=str)

    async def ask(messages: list, *, repairing: bool) -> str:
        nonlocal longest
        thinking = settings.thinking == "always" or (settings.thinking == "repair" and repairing)
        began = time.monotonic()
        reply = await pipeline.llm.chat(messages, thinking=thinking)
        longest = max(longest, time.monotonic() - began)
        return reply

    def has_time() -> bool:
        return time.monotonic() - started + longest * 1.2 < settings.request_timeout_s

    def build(reply: str) -> Edit:
        try:
            spec = parse_json_object(reply)
        except ValueError as exc:
            return Edit({}, Compiled(errors=[Issue("INVALID_JSON", f"The reply was not valid JSON ({exc}).")]), [], reply)
        summary = str(spec.pop("summary", "") or "")[:400]
        spec.pop("unattached", None)
        fixes: list[str] = []
        try:
            unchanged = M.unchanged_ids(base, spec)
            fixed, fixes = normalize(copy.deepcopy(spec), instruction, catalog, protected=frozenset(unchanged))
            compiler = Compiler(catalog, request=guard_text, preserve_ids=True, lenient=True)
            compiled = validate(compiler.compile(fixed, name=base.workflow.get("name")), instruction)
            compiled.warnings = [w for w in compiled.warnings
                                 if not (w.code == "UNKNOWN_CONFIG_KEY" and w.node_key in unchanged)]
            scope = M.scope_issues(instruction, base, M.merge(base, compiled)[0]) if compiled.workflow else []
        except Exception as exc:  # noqa: BLE001 - a malformed spec becomes feedback
            logger.warning("edited spec could not be compiled: %r", exc)
            return Edit({}, Compiled(errors=[Issue("BAD_SPEC", f"The spec has the wrong shape ({exc!r}). "
                                                   "Return the complete spec in the format shown.")]), [], reply)
        return Edit(spec, compiled, scope, reply, summary, fixes, unchanged)

    def follow_up(edit: Edit, message: str) -> list:
        return head + [{"role": "assistant", "content": strip_reasoning(edit.reply)},
                       {"role": "user", "content": message}]

    best: Edit | None = None
    corrections = 0
    failure: str | None = None
    try:
        best = current = build(await ask(head, repairing=False))
        while current.problems and corrections < allowed and has_time():
            corrections += 1
            reply = await ask(follow_up(current, prompts.repair_message(current.problems)), repairing=True)
            current = build(reply)
            if current.score <= best.score:
                best = current

        if settings.enable_review and allowed and best.compiled.workflow and not best.problems and has_time():
            final, _ = M.merge(base, best.compiled)
            changes = M.diff(base.workflow, final)
            if changes["added"] or changes["removed"] or changes["modified"] or changes["connections_changed"]:
                issues = await _review(instruction, changes, best.spec, ask)
                if issues and has_time():
                    notes.append("review: " + "; ".join(issues)[:600])
                    corrections += 1
                    revised = build(await ask(follow_up(best, prompts.repair_message(issues)), repairing=True))
                    if revised.score <= best.score:
                        best = revised
                    else:
                        notes.append("review revision discarded: it did not pass the checks")
    except LLMError as exc:
        logger.error("request=%s %s", request_id, exc)
        failure = str(exc)
        notes.append(f"error: {exc}")
        if best is None:
            raise

    return _finish(pipeline, base, best, instruction, workflow_name, notes, corrections, started,
                   bool(examples), request_id)


async def _review(instruction: str, changes: dict, spec: dict, ask) -> list[str]:
    outline = json.dumps({"trigger": spec.get("trigger"), "steps": spec.get("steps")}, ensure_ascii=False,
                         separators=(",", ":"))[:12000]
    messages = [{"role": "system", "content": prompts.MODIFY_REVIEWER},
                {"role": "user", "content": prompts.modify_review_message(instruction, M.describe_changes(changes),
                                                                          outline)}]
    try:
        verdict = parse_json_object(await ask(messages, repairing=False))
    except Exception as exc:  # noqa: BLE001 - the review is advisory, never fatal
        logger.info("review skipped: %s", exc)
        return []
    if verdict.get("ok") is True:
        return []
    return [str(i) for i in verdict.get("issues") or [] if str(i).strip()][:8]


def _finish(pipeline, base: M.Baseline, best: Edit | None, instruction: str, name: str | None, notes: list[str],
            corrections: int, started: float, used_examples: bool, request_id: str) -> ModifyResult:
    catalog = pipeline.catalog
    baseline_errors = len(base.compiled.errors)
    applied = True
    workflow, layout, edit = None, "unchanged", best

    candidate_errors = len(best.compiled.errors) if best and best.compiled.workflow else None
    usable = best is not None and best.compiled.workflow is not None and not best.scope \
        and candidate_errors is not None and candidate_errors <= baseline_errors
    if usable:
        workflow, layout = M.merge(base, best.compiled, name=name)
        errors = list(best.compiled.errors)
        warnings = list(best.compiled.warnings)
    else:
        applied = False
        reasons = (best.problems if best else ["no usable edit was produced"])[:3]
        notes.append("the edit was not applied: " + "; ".join(reasons))
        workflow = copy.deepcopy(base.workflow)
        if name:
            workflow["name"] = name.strip()[:200]
        errors = list(base.compiled.errors)
        warnings = [w for w in base.compiled.warnings if w.code != "UNKNOWN_CONFIG_KEY"]

    changes = M.diff(base.workflow, workflow)
    if not applied:
        changes["summary"] = "No changes were applied. " + ("The requested edit could not be made without "
                                                           "breaking the workflow.")
    elif best and best.fixes:
        notes += [f"auto-fix: {f}" for f in best.fixes]

    status = "draft" if errors else ("valid_with_warnings" if warnings else "valid")

    def convert(issues: list[Issue]) -> list[ValidationIssue]:
        return [ValidationIssue(code=i.code, message=i.message, node_key=i.node_key, edge=i.edge) for i in issues]

    status_info = catalog.status()
    response = ModifyWorkflowResponse(
        status=status,
        applied=applied,
        workflow=workflow,
        validation=ValidationResult(valid=not errors, errors=convert(errors), warnings=convert(warnings),
                                    unresolved_requirements=unresolved_requirements(workflow)),
        changes=WorkflowChanges(
            summary=changes["summary"],
            description=(best.summary or None) if applied and best else None,
            added=[ChangedNode(**n) for n in changes["added"]],
            removed=[ChangedNode(**n) for n in changes["removed"]],
            modified=[ChangedNode(**n) for n in changes["modified"]],
            unchanged_count=changes["unchanged_count"],
            connections_changed=changes["connections_changed"],
            layout=layout,
        ),
        metadata=GenerationMetadata(
            model=getattr(pipeline._llm, "model", ""),
            catalog=CatalogInfo(**{k: status_info.get(k) for k in
                                   ("path", "generated_at", "sha256", "node_count", "available_count",
                                    "availability_policy")}),
            correction_attempts=min(corrections, 5),
            elapsed_ms=int((time.monotonic() - started) * 1000),
            retrieval_mode="lexical_only" if used_examples else "none",
            retrieval_backend="bm25" if used_examples else "none",
            notes=notes[:40],
        ),
    )
    logger.info("request=%s modify status=%s applied=%s corrections=%s ms=%s", request_id, status, applied,
                corrections, response.metadata.elapsed_ms)
    return ModifyResult(response, {"spec": best.spec if best else None})
