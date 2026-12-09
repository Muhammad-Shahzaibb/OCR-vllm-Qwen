from __future__ import annotations

import asyncio
from datetime import datetime
import json
import logging
import sys
import os
import uuid
from typing import Any

# Ensure the project root is on sys.path so absolute imports resolve correctly
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from app.exceptions import InvalidInputError
from app.extractor import Extractor
from app.models import AiNodeResponse, ClassifyResultData, ExtractionResponse, ExtractionWarning
from app.node_catalog import DEFAULT_CLASSIFY_LABELS, NODE_CATALOG
from app.pdf_processor import (
    PageImage,
    batch_pages,
    encode_image_bytes,
    render_pdf_to_images,
)
from app.prompt_builder import pages_to_multimodal_content
from app.spreadsheet_processor import xlsx_bytes_to_extract_text, xlsx_bytes_to_text

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
TEXT_EXTS = {".txt"}
PDF_EXTS = {".pdf"}
XLSX_EXTS = {".xlsx", ".xlsm"}

CLASSIFY_SYSTEM = (
    "You classify documents. Reply with ONLY compact JSON: "
    '{"label": string, "confidence": number between 0 and 1, "reason": string}. '
    "Pick the best matching label from the allowed list. Use other if none fit."
)
TEXT_CLASSIFY_SYSTEM = (
    "You classify text based on the caller's instructions. Reply with ONLY compact JSON: "
    '{"label": string, "confidence": number between 0 and 1, "reason": string}. '
    "Choose the label that best fits the instructions. Use other if none fit."
)
SUMMARIZE_SYSTEM = (
    "You summarize documents accurately. Preserve language mix (English/Arabic). "
    "Do not invent facts that are not in the source."
)
REWRITE_SYSTEM = "You rewrite text. Preserve meaning. Follow the requested style. Output only the rewritten text."
ANALYZE_SYSTEM = (
    "You analyze images. Describe what you see and answer the user. "
    "Do not invent text that is not visible."
)
OCR_SYSTEM = (
    "You are an OCR engine. Output ONLY the visible text in reading order. "
    "Preserve original language and script. No commentary."
)


def _with_current_date(system_prompt: str) -> str:
    return f"{system_prompt}\n\nCurrent date: {datetime.now().strftime('%Y-%m-%d')}."


class OpenAINodeRunner:
    def __init__(self, settings: Any, extractor: Extractor, llm: Any):
        self._settings = settings
        self._extractor = extractor
        self._llm = llm

    async def run(
        self,
        *,
        input_type: str,
        operation: str,
        file_bytes: bytes | None,
        filename: str | None,
        source_text: str,
        json_schema: dict[str, Any] | None,
        instructions: str,
        labels: str,
        style: str,
    ) -> AiNodeResponse:
        if input_type not in NODE_CATALOG:
            raise InvalidInputError(f"Unknown input_type: {input_type}")
        ops = NODE_CATALOG[input_type].operations
        if operation not in ops:
            raise InvalidInputError(
                f"Operation {operation!r} is not valid for input_type {input_type!r}."
            )

        if not json_schema and operation == "extract" and input_type != "file":
            raise InvalidInputError(
                f"json_schema is required for {input_type}/{operation}."
            )

        if input_type == "file":
            return await self._run_file(
                operation, file_bytes, filename, json_schema, instructions, labels
            )
        if input_type == "text":
            return await self._run_text(operation, source_text, json_schema, instructions, style)
        return await self._run_image(
            operation, file_bytes, filename, json_schema, instructions
        )

    async def _run_file(
        self,
        operation: str,
        file_bytes: bytes | None,
        filename: str | None,
        json_schema: dict[str, Any] | None,
        instructions: str,
        labels: str,
    ) -> AiNodeResponse:
        kind, payload = self._load_file(file_bytes, filename)
        if operation == "extract":
            if kind == "pdf":
                result = await self._extractor.extract(payload, json_schema, instructions)
            elif kind == "image":
                page = encode_image_bytes(payload, self._settings)
                result = await self._extractor.extract_from_pages(
                    [page], json_schema, instructions
                )
            elif kind == "xlsx":
                text = xlsx_bytes_to_extract_text(payload, filename)
                result = await self._extractor.extract_from_text(
                    text, json_schema, instructions
                )
            else:
                result = await self._extractor.extract_from_text(
                    payload.decode("utf-8", errors="replace"),
                    json_schema,
                    instructions,
                )
            return _from_extract("file", "extract", result)
        if operation == "classify":
            return await self._classify(kind, payload, labels)
        if operation == "document_qa":
            return await self._document_qa(kind, payload, instructions)
        return await self._summarize(kind, payload, instructions)

    async def _run_text(
        self,
        operation: str,
        source_text: str,
        json_schema: dict[str, Any] | None,
        instructions: str,
        style: str,
    ) -> AiNodeResponse:
        text = (source_text or "").strip()
        if not text:
            raise InvalidInputError("Text input is required for this operation.")
        if operation == "extract":
            result = await self._extractor.extract_from_text(
                text, json_schema or {}, instructions
            )
            return _from_extract("text", "extract", result)
        if operation == "text-classify":
            if not instructions.strip():
                raise InvalidInputError(
                    "Instructions are required for the text-classify operation."
                )
            request_id = str(uuid.uuid4())
            prompt = (
                "Classify the following text based on the instructions.\n\n"
                f"Instructions:\n{instructions.strip()}\n\n"
                f"---\n{text}"
            )
            raw = await self._llm.complete(
                _with_current_date(TEXT_CLASSIFY_SYSTEM), prompt, request_id, temperature=0.0
            )
            classify = _normalize_classify(_parse_json_loose(raw), raw)
            return AiNodeResponse(
                input_type="text",
                operation="text-classify",
                output_kind="json",
                data=classify.model_dump(),
                classify=classify,
                model=self._settings.llm_model,
                request_id=request_id,
            )

        request_id = str(uuid.uuid4())
        prompt = (
            f"Rewrite the following text.\nStyle: {style.strip() or 'clear and concise'}\n\n"
            f"---\n{text}"
        )
        out = await self._llm.complete(
            _with_current_date(REWRITE_SYSTEM), prompt, request_id, temperature=0.4
        )
        return AiNodeResponse(
            input_type="text",
            operation="rewrite",
            output_kind="text",
            text=out,
            model=self._settings.llm_model,
            request_id=request_id,
        )

    async def _run_image(
        self,
        operation: str,
        file_bytes: bytes | None,
        filename: str | None,
        json_schema: dict[str, Any] | None,
        instructions: str,
    ) -> AiNodeResponse:
        if not file_bytes:
            raise InvalidInputError("An image file is required.")
        ext = _ext(filename)
        if ext not in IMAGE_EXTS:
            raise InvalidInputError("Image input_type only accepts png, jpg, jpeg, webp, tiff.")
        page = encode_image_bytes(file_bytes, self._settings)
        if operation == "extract":
            result = await self._extractor.extract_from_pages(
                [page], json_schema or {}, instructions
            )
            return _from_extract("image", "extract", result)
        if operation == "analyze":
            request_id = str(uuid.uuid4())
            intro = instructions.strip() or "Describe this image in detail."
            content = pages_to_multimodal_content(intro, [page])
            out = await self._llm.complete(_with_current_date(ANALYZE_SYSTEM), content, request_id)
            return AiNodeResponse(
                input_type="image",
                operation="analyze",
                output_kind="text",
                text=out,
                pages_processed=1,
                batches=1,
                model=self._settings.llm_model,
                request_id=request_id,
            )
        return await self._ocr_pages("image", "ocr", [page])

    async def _classify(
        self, kind: str, payload: bytes, labels: str
    ) -> AiNodeResponse:
        request_id = str(uuid.uuid4())
        # When no labels provided, let the LLM classify on its own based on file content
        intro = "Classify this document based on its content. Return JSON only: {\"label\": string, \"confidence\": number 0-1, \"reason\": string}."
        content, pages_n, batches = await self._payload_to_content(kind, payload, intro)
        raw = await self._llm.complete(_with_current_date(CLASSIFY_SYSTEM), content, request_id)
        parsed = _parse_json_loose(raw)
        classify = _normalize_classify(parsed, raw)
        return AiNodeResponse(
            input_type="file",
            operation="classify",
            output_kind="json",
            data=classify.model_dump(),
            classify=classify,
            pages_processed=pages_n,
            batches=batches,
            model=self._settings.llm_model,
            request_id=request_id,
        )

    async def _summarize(
        self, kind: str, payload: bytes, instructions: str
    ) -> AiNodeResponse:
        request_id = str(uuid.uuid4())
        # When no instructions given, just summarize the content directly
        intro = instructions.strip() or "Summarize the content of this document in a few short paragraphs."
        if kind == "pdf":
            out, pages_n, batches = await self._summarize_pdf(payload, intro, request_id)
        else:
            content, pages_n, batches = await self._payload_to_content(kind, payload, intro)
            out = await self._llm.complete(_with_current_date(SUMMARIZE_SYSTEM), content, request_id)
        return AiNodeResponse(
            input_type="file",
            operation="summarize",
            output_kind="text",
            text=out,
            pages_processed=pages_n,
            batches=batches,
            model=self._settings.llm_model,
            request_id=request_id,
        )

    async def _summarize_pdf(
        self, payload: bytes, intro: str, request_id: str
    ) -> tuple[str, int, int]:
        pages = render_pdf_to_images(payload, self._settings)
        batches = batch_pages(pages, self._settings.effective_pages_per_batch)
        if len(batches) == 1:
            content = pages_to_multimodal_content(intro, batches[0])
            out = await self._llm.complete(_with_current_date(SUMMARIZE_SYSTEM), content, request_id)
            return out, len(pages), 1

        semaphore = asyncio.Semaphore(self._settings.max_concurrent_llm_calls)
        seed_nums = ", ".join(str(p.page_number) for p in batches[0])
        seed_prompt = (
            f"You are reading pages [{seed_nums}] of a {len(pages)}-page document.\n"
            "Summarize all key information, facts, entities, numbers, and details from these pages.\n"
            f"Caller instructions: {intro}"
        )
        async with semaphore:
            seed_summary = await self._llm.complete(
                _with_current_date(SUMMARIZE_SYSTEM),
                pages_to_multimodal_content(seed_prompt, batches[0]),
                request_id,
            )
        seed_context = seed_summary.strip()[:1500]

        async def _summarize_batch(idx: int, batch: list[PageImage]) -> tuple[int, str]:
            page_nums = ", ".join(str(p.page_number) for p in batch)
            cont_prompt = (
                f"You are reading pages [{page_nums}] of a {len(pages)}-page document.\n"
                "Other pages are summarized separately. Summarize ONLY the new information, facts, "
                "entities, numbers, and details visible on these pages — do not repeat earlier pages.\n"
                f"Caller instructions: {intro}\n\n"
                f"### Context from start of document (pages [{seed_nums}])\n"
                f"{seed_context}"
            )
            async with semaphore:
                part = await self._llm.complete(
                    _with_current_date(SUMMARIZE_SYSTEM),
                    pages_to_multimodal_content(cont_prompt, batch),
                    request_id,
                )
            return idx, part

        if self._settings.extraction_parallel_after_seed:
            paired = await asyncio.gather(
                *[_summarize_batch(idx, b) for idx, b in enumerate(batches[1:], start=1)]
            )
            rest_summaries = [text for _, text in sorted(paired, key=lambda x: x[0])]
        else:
            rest_summaries = [
                (await _summarize_batch(idx, b))[1]
                for idx, b in enumerate(batches[1:], start=1)
            ]

        all_summaries = [seed_summary, *rest_summaries]
        sections = "\n\n".join(
            f"--- Pages {', '.join(str(p.page_number) for p in batch)} ---\n{text.strip()}"
            for batch, text in zip(batches, all_summaries)
            if text and text.strip()
        )
        final_prompt = (
            f"{intro}\n\n"
            f"Below are summaries from all {len(pages)} pages of the document, in order. "
            "Synthesize them into one complete, coherent final summary covering the entire document.\n\n"
            f"{sections}"
        )
        async with semaphore:
            final_out = await self._llm.complete(_with_current_date(SUMMARIZE_SYSTEM), final_prompt, request_id)
        return final_out, len(pages), len(batches)

    async def _document_qa(
        self, kind: str, payload: bytes, instructions: str
    ) -> AiNodeResponse:
        """Read the entire document (max 5 pages) and answer the question based on its content.
        
        `instructions` holds the question to ask about the document.
        """
        request_id = str(uuid.uuid4())
        question = instructions.strip()
        if not question:
            raise InvalidInputError("A question is required for document_qa operation.")
        # For PDF, render pages; for other files, convert to text
        if kind == "pdf":
            pages = render_pdf_to_images(payload, self._settings)
            if len(pages) > 5:
                # Only use first 5 pages
                pages = pages[:5]
            if len(pages) == 1:
                content = pages_to_multimodal_content(question, [pages[0]])
            else:
                # Combine multiple pages up to 5
                content = pages_to_multimodal_content(question, pages)
        else:
            # For non-PDF files, get the text content
            content, _, _ = await self._payload_to_content(kind, payload, question)
        
        out = await self._llm.complete(_with_current_date(SUMMARIZE_SYSTEM), content, request_id)
        return AiNodeResponse(
            input_type="file",
            operation="document_qa",
            output_kind="text",
            text=out,
            pages_processed=len(pages) if kind == "pdf" else 0,
            batches=1,
            model=self._settings.llm_model,
            request_id=request_id,
        )

    async def _ocr_pages(
        self, input_type: str, operation: str, pages: list[PageImage]
    ) -> AiNodeResponse:
        request_id = str(uuid.uuid4())
        batches = batch_pages(pages, self._settings.effective_pages_per_batch)
        parts: list[str] = []
        for batch in batches:
            intro = "Transcribe all visible text from these page image(s). Output text only."
            content = pages_to_multimodal_content(intro, batch)
            parts.append(await self._llm.complete(OCR_SYSTEM, content, request_id))
        return AiNodeResponse(
            input_type=input_type,
            operation=operation,
            output_kind="text",
            text="\n\n".join(p.strip() for p in parts if p.strip()),
            pages_processed=len(pages),
            batches=len(batches),
            model=self._settings.llm_model,
            request_id=request_id,
        )

    async def _payload_to_content(
        self, kind: str, payload: bytes, intro: str
    ) -> tuple[str | list[dict[str, Any]], int, int]:
        if kind == "text":
            return f"{intro}\n\n{payload.decode('utf-8', errors='replace')}", 0, 1
        if kind == "xlsx":
            text = xlsx_bytes_to_text(payload)
            return f"{intro}\n\n{text}", 0, 1
        if kind == "image":
            page = encode_image_bytes(payload, self._settings)
            return pages_to_multimodal_content(intro, [page]), 1, 1
        pages = render_pdf_to_images(payload, self._settings)
        first = batch_pages(pages, self._settings.effective_pages_per_batch)[0]
        note = intro
        if len(pages) > len(first):
            note += (
                f"\n(Using first {len(first)} of {len(pages)} pages due to the "
                f"{self._settings.llm_max_images_per_prompt}-image prompt limit.)"
            )
        return pages_to_multimodal_content(note, first), len(first), 1

    def _load_file(
        self, file_bytes: bytes | None, filename: str | None
    ) -> tuple[str, bytes]:
        if not file_bytes:
            raise InvalidInputError("A file attachment is required.")
        ext = _ext(filename)
        if ext in PDF_EXTS:
            return "pdf", file_bytes
        if ext in IMAGE_EXTS:
            return "image", file_bytes
        if ext in TEXT_EXTS:
            return "text", file_bytes
        if ext in XLSX_EXTS:
            return "xlsx", file_bytes
        raise InvalidInputError(
            f"Unsupported file type {ext or '(unknown)'}. "
            "Allowed: pdf, xlsx, xlsm, png, jpg, jpeg, webp, tiff, txt."
        )


def _ext(filename: str | None) -> str:
    name = (filename or "").lower()
    if "." not in name:
        return ""
    return "." + name.rsplit(".", 1)[-1]


def _from_extract(input_type: str, operation: str, result: ExtractionResponse) -> AiNodeResponse:
    data = result.data
    if not isinstance(data, (dict, list)):
        data = {"value": data}
    return AiNodeResponse(
        input_type=input_type,  # type: ignore[arg-type]
        operation=operation,
        output_kind="json",
        data=data,
        schema_valid=result.schema_valid,
        pages_processed=result.pages_processed,
        batches=result.batches,
        repair_attempts=result.repair_attempts,
        warnings=result.warnings,
        model=result.model,
        request_id=result.request_id,
    )


def _normalize_classify(parsed: Any, raw: str) -> ClassifyResultData:
    if isinstance(parsed, dict):
        label = str(parsed.get("label") or "other")
        try:
            confidence = float(parsed.get("confidence", 0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        reason = str(parsed.get("reason") or "")
        return ClassifyResultData(label=label, confidence=confidence, reason=reason)
    return ClassifyResultData(label="other", confidence=0.0, reason=(raw or "")[:500])


def _parse_json_loose(raw: str) -> Any | None:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
        if start < 0:
            return None
        try:
            return json.loads(text[start:])
        except json.JSONDecodeError:
            return None
