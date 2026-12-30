"""Request -> workflow.

    retrieve examples -> architect (1 model call) -> compile + verify
        -> repair with exact errors (bounded) -> review against the request
        -> revise (kept only if it is not worse)

The model decides *what* the workflow does; code decides *how* it is written.
"""

from __future__ import annotations

import copy
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .config import WorkflowSettings, get_workflow_settings
from .engine import prompts
from .engine.catalog import Catalog
from .engine.normalize import normalize
from .engine.compiler import Compiled, Compiler, Issue
from .engine.retrieval import ExampleIndex
from .engine.validator import intent_gaps, validate
from .llm import ChatModel, LLMError, parse_json_object, strip_reasoning
from .schemas import (
    CatalogInfo,
    GenerateWorkflowResponse,
    GenerationMetadata,
    ValidationIssue,
    ValidationResult,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    response: GenerateWorkflowResponse
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class Candidate:
    spec: dict
    compiled: Compiled
    gaps: list[str]
    reply: str
    fixes: list[str] = field(default_factory=list)

    @property
    def score(self) -> tuple[int, int, int]:
        """Lower is better: something usable, then errors, then missed asks."""
        return (0 if self.compiled.workflow else 1, len(self.compiled.errors), len(self.gaps))

    @property
    def problems(self) -> list[str]:
        return [e.message for e in self.compiled.errors] + self.gaps


class WorkflowGenerationPipeline:
    def __init__(self, settings: WorkflowSettings | None = None, llm: Any = None):
        self.settings = settings or get_workflow_settings()
        self.catalog = Catalog(self.settings.catalog_path, policy=self.settings.node_availability_policy)
        self.retriever = ExampleIndex(self.settings.example_library)
        self._llm = llm

    @property
    def llm(self) -> Any:
        if self._llm is None:
            from ..config import get_settings

            self._llm = ChatModel(get_settings(), self.settings)
        return self._llm

    def _build(self, reply: str, prompt: str, name: str | None) -> Candidate:
        try:
            spec = parse_json_object(reply)
        except ValueError as exc:
            compiled = Compiled(errors=[Issue("INVALID_JSON", f"The reply was not valid JSON ({exc}).")])
            return Candidate({}, compiled, [], reply)
        compiler = Compiler(self.catalog, request=prompt)
        fixes: list[str] = []
        try:
            fixed, fixes = normalize(copy.deepcopy(spec), prompt, self.catalog)
            reviewed = copy.deepcopy(fixed)  # compile() annotates its input
            compiled = validate(compiler.compile(fixed, name=name), prompt)
            spec = reviewed
        except Exception as exc:  # noqa: BLE001 - a bad spec shape must become feedback
            logger.warning("spec could not be compiled: %r", exc)
            compiled = Compiled(errors=[Issue("BAD_SPEC", f"The spec has the wrong shape ({exc!r}). "
                                              "Follow the spec format exactly.")])
        return Candidate(spec, compiled, intent_gaps(prompt, compiled.workflow), reply, fixes)

    async def run(
        self,
        prompt: str,
        *,
        workflow_name: str | None = None,
        options: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> PipelineResult:
        started = time.monotonic()
        request_id = request_id or f"wf-{uuid.uuid4().hex[:12]}"
        options = options or {}
        settings = self.settings
        self.catalog.ensure_loaded()
        attempts_allowed = options.get("max_correction_attempts")
        attempts_allowed = settings.max_correction_attempts if attempts_allowed is None else attempts_allowed

        examples = []
        if options.get("include_examples", True):
            examples = self.retriever.search(
                prompt, settings.max_examples_in_prompt, max_chars=settings.example_char_budget,
                exclude_similarity=options.get("holdout_similarity"))  # evaluation only
        head = [{"role": "system", "content": prompts.system_prompt(self.catalog.reference())},
                *prompts.example_turns(examples),
                {"role": "user", "content": prompt}]
        notes = ["reference examples: " + (", ".join(e["id"] for e in examples) or "none")]
        longest = 0.0

        async def ask(messages: list, *, repairing: bool) -> str:
            nonlocal longest
            thinking = settings.thinking == "always" or (settings.thinking == "repair" and repairing)
            began = time.monotonic()
            reply = await self.llm.chat(messages, thinking=thinking)
            longest = max(longest, time.monotonic() - began)
            return reply

        def has_time() -> bool:
            return time.monotonic() - started + longest * 1.2 < settings.request_timeout_s

        def follow_up(candidate: Candidate, message: str) -> list:
            return head + [{"role": "assistant", "content": strip_reasoning(candidate.reply)},
                           {"role": "user", "content": message}]

        best: Candidate | None = None
        corrections = 0
        failure: str | None = None
        try:
            best = current = self._build(await ask(head, repairing=False), prompt, workflow_name)
            while current.problems and corrections < attempts_allowed and has_time():
                corrections += 1
                reply = await ask(follow_up(current, prompts.repair_message(current.problems)), repairing=True)
                current = self._build(reply, prompt, workflow_name)
                if current.score <= best.score:
                    best = current

            if settings.enable_review and attempts_allowed and not best.compiled.errors and has_time():
                issues = await self._review(prompt, best.spec, ask)
                if issues and has_time():
                    notes.append("review: " + "; ".join(issues)[:600])
                    corrections += 1
                    reply = await ask(follow_up(best, prompts.repair_message(issues)), repairing=True)
                    revised = self._build(reply, prompt, workflow_name)
                    if revised.score <= best.score:
                        best = revised
                    else:
                        notes.append("review revision discarded: it did not pass the checks")
        except LLMError as exc:
            logger.error("request=%s %s", request_id, exc)
            failure = str(exc)
            notes.append(f"error: {exc}")

        elapsed = int((time.monotonic() - started) * 1000)
        response = self._response(best, notes, corrections, elapsed, bool(examples), failure)
        logger.info("request=%s status=%s corrections=%s ms=%s", request_id, response.status, corrections, elapsed)
        return PipelineResult(response, {"spec": best.spec if best else None})

    async def modify(self, workflow: Any, prompt: str, *, workflow_name: str | None = None,
                     options: dict[str, Any] | None = None, hints: list[Any] | None = None,
                     request_id: str | None = None):
        """Edit an existing workflow. Raises engine.modify.WorkflowInputError for unusable input."""
        from .modifier import run_modify

        return await run_modify(self, workflow, prompt, workflow_name=workflow_name, options=options,
                                hints=hints, request_id=request_id)

    async def _review(self, prompt: str, spec: dict, ask) -> list[str]:
        messages = [{"role": "system", "content": prompts.REVIEWER},
                    {"role": "user", "content": prompts.review_message(prompt, spec)}]
        try:
            verdict = parse_json_object(await ask(messages, repairing=False))
        except Exception as exc:  # noqa: BLE001 - the review is advisory, never fatal
            logger.info("review skipped: %s", exc)
            return []
        if verdict.get("ok") is True:
            return []
        return [str(i) for i in verdict.get("issues") or [] if str(i).strip()][:8]

    def _response(self, best: Candidate | None, notes: list[str], corrections: int, elapsed: int,
                  used_examples: bool, failure: str | None) -> GenerateWorkflowResponse:
        compiled = best.compiled if best else Compiled()
        errors = list(compiled.errors)
        warnings = list(compiled.warnings) + [Issue("INTENT_GAP", g) for g in (best.gaps if best else [])]
        workflow = compiled.workflow
        if not workflow:
            status = "failed"
            errors.append(Issue("NO_WORKFLOW", "No workflow could be generated: " + (failure or "see errors")))
            notes.append("No workflow could be generated: " + (failure or "; ".join(e.message for e in errors[:3])))
        elif errors:
            status = "draft"
        else:
            status = "valid_with_warnings" if warnings else "valid"
        if best:
            notes += [f"auto-fix: {f}" for f in best.fixes]
        if best and isinstance(best.spec.get("assumptions"), list):
            notes += [f"assumption: {a}" for a in best.spec["assumptions"][:8]]

        def convert(issues: list[Issue]) -> list[ValidationIssue]:
            return [ValidationIssue(code=i.code, message=i.message, node_key=i.node_key, edge=i.edge)
                    for i in issues]

        catalog = self.catalog.status()
        return GenerateWorkflowResponse(
            status=status,
            workflow=workflow,
            validation=ValidationResult(valid=not errors, errors=convert(errors), warnings=convert(warnings),
                                        unresolved_requirements=compiled.unresolved),
            metadata=GenerationMetadata(
                model=getattr(self._llm, "model", ""),
                catalog=CatalogInfo(**{k: catalog.get(k) for k in
                                       ("path", "generated_at", "sha256", "node_count", "available_count",
                                        "availability_policy")}),
                correction_attempts=min(corrections, 5),
                elapsed_ms=elapsed,
                retrieval_mode="lexical_only" if used_examples else "none",
                retrieval_backend="bm25" if used_examples else "none",
                notes=notes[:40],
            ),
        )


_pipeline: WorkflowGenerationPipeline | None = None


def get_pipeline() -> WorkflowGenerationPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = WorkflowGenerationPipeline()
    return _pipeline


def reset_pipeline() -> None:
    global _pipeline
    _pipeline = None
