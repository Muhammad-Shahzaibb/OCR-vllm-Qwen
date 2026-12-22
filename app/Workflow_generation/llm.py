"""Streaming chat client for the locally deployed Qwen model (vLLM, OpenAI API).

Streaming keeps bytes flowing through the gateway, so long generations are not
cut off by an idle timeout.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


def strip_reasoning(text: str) -> str:
    """Qwen templates may open <think> inside the prompt, so only the close tag shows."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif text.lstrip().startswith("<think>"):
        return ""
    return text.strip()


def parse_json_object(text: str) -> dict[str, Any]:
    """First JSON object in the reply, tolerating fences and surrounding prose."""
    decoder = json.JSONDecoder()
    cleaned = re.sub(r"^```(?:json)?|```$", "", strip_reasoning(text), flags=re.M).strip()
    error = "no JSON object found"
    start = cleaned.find("{")
    if start >= 0:
        for candidate in (cleaned[start:], re.sub(r",(\s*[}\]])", r"\1", cleaned[start:])):
            try:
                value, _ = decoder.raw_decode(candidate)
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError as exc:
                error = f"{exc.msg} at character {exc.pos}"
    raise ValueError(error)


class ChatModel:
    def __init__(self, app_settings: Any, settings: Any):
        self.model: str = app_settings.llm_model
        self.settings = settings
        http_client = None if getattr(app_settings, "llm_verify_ssl", True) else httpx.AsyncClient(verify=False)
        self._client = AsyncOpenAI(
            base_url=app_settings.llm_base_url, api_key=app_settings.llm_api_key,
            timeout=settings.llm_call_timeout_s, max_retries=0, http_client=http_client,
        )
        self._slots = asyncio.Semaphore(settings.llm_concurrency)
        self._json_mode = settings.json_mode
        self._template_kwargs = True

    async def chat(self, messages: list[dict[str, str]], *, thinking: bool) -> str:
        """Return the reply text, retrying transient failures."""
        attempts = 0
        while True:
            request: dict[str, Any] = {
                "model": self.model, "messages": messages, "stream": True,
                "temperature": self.settings.temperature,
                "max_tokens": self.settings.max_output_tokens,
            }
            if self._template_kwargs:
                request["extra_body"] = {"chat_template_kwargs": {"enable_thinking": thinking}}
            # A JSON grammar would forbid the reasoning text, so only without thinking.
            if self._json_mode and not thinking:
                request["response_format"] = {"type": "json_object"}
            try:
                async with self._slots:
                    parts: list[str] = []
                    finish = None
                    async for chunk in await self._client.chat.completions.create(**request):
                        if chunk.choices:
                            parts.append(chunk.choices[0].delta.content or "")
                            finish = chunk.choices[0].finish_reason or finish
                text = "".join(parts)
                if finish == "length":
                    raise LLMError("The model hit the output limit (raise WORKFLOW_MAX_OUTPUT_TOKENS).")
                if strip_reasoning(text):
                    return text
                if "response_format" in request:  # some builds return nothing with a grammar
                    self._json_mode = False
                    continue
                raise LLMError("The model returned an empty reply.")
            except APIStatusError as exc:
                if exc.status_code in (400, 422) and ("response_format" in request or "extra_body" in request):
                    logger.warning("server rejected optional parameters, retrying without: %s", exc)
                    if "response_format" in request:
                        self._json_mode = False
                    else:
                        self._template_kwargs = False
                    continue
                if exc.status_code < 500 and exc.status_code != 429:
                    raise LLMError(f"Model endpoint returned HTTP {exc.status_code}: {exc}") from exc
                error: Exception = exc
            except (APIConnectionError, APITimeoutError, httpx.HTTPError) as exc:
                error = exc
            attempts += 1
            if attempts >= self.settings.llm_max_retries:
                raise LLMError(f"Model endpoint unavailable after {attempts} attempts: {error}") from error
            await asyncio.sleep(2 ** attempts)
