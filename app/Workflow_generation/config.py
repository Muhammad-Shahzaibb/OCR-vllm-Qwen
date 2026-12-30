"""Settings for workflow generation (environment prefix ``WORKFLOW_``).

The model endpoint itself comes from the application settings (``LLM_BASE_URL``,
``LLM_API_KEY``, ``LLM_MODEL``, ``LLM_VERIFY_SSL``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_PKG_DIR = Path(__file__).resolve().parent


class WorkflowSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="WORKFLOW_", extra="ignore")

    # --- knowledge --------------------------------------------------------
    catalog_dir: Path = _PKG_DIR / "node_catalog"
    #: available_only | implemented_only | include_retired
    node_availability_policy: str = "available_only"
    example_library: Path = _PKG_DIR / "examples" / "library.json"
    max_examples_in_prompt: int = Field(default=4, ge=0, le=10)
    example_char_budget: int = 24_000

    # --- model --------------------------------------------------------------
    temperature: float = 0.1
    #: Output cap per call, including any reasoning tokens.
    max_output_tokens: int = Field(default=12_000, ge=1000, le=32_000)
    #: never | repair | always -- when Qwen's reasoning mode is switched on.
    thinking: str = "repair"
    #: Ask vLLM for guaranteed-JSON output (turned off automatically if rejected).
    json_mode: bool = True
    #: Parallel calls to the model; match vLLM's max-num-seqs.
    llm_concurrency: int = Field(default=2, ge=1, le=16)
    llm_call_timeout_s: float = 300.0
    llm_max_retries: int = Field(default=2, ge=1, le=5)

    # --- pipeline -----------------------------------------------------------
    max_correction_attempts: int = Field(default=2, ge=0, le=5)
    #: Second model pass that compares the workflow with the request.
    enable_review: bool = True
    #: Soft deadline: no new repair/review round starts if it would not fit.
    request_timeout_s: float = 420.0

    # --- modify -------------------------------------------------------------
    modify_max_nodes: int = Field(default=80, ge=5, le=500)
    modify_max_bytes: int = Field(default=600_000, ge=10_000)
    #: Worked edits shown to the model (picked by similarity to the instruction).
    modify_examples: int = Field(default=3, ge=0, le=9)

    # --- API ------------------------------------------------------------------
    require_api_key: bool = False

    @property
    def catalog_path(self) -> Path:
        path = Path(self.catalog_dir)
        return path if path.is_file() else path / "nodes-catalog.json"


@lru_cache
def get_workflow_settings() -> WorkflowSettings:
    return WorkflowSettings()


def reset_workflow_settings_cache() -> None:
    get_workflow_settings.cache_clear()
