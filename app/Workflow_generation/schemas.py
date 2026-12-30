"""HTTP request/response models -- the contract the frontend depends on.

Unchanged from the previous implementation.  Do not rename or remove fields.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------------------------------- #
# API contract
# --------------------------------------------------------------------------- #


class WorkflowGenerationOptions(BaseModel):
    """Per-request overrides; every field falls back to server settings."""

    model_config = ConfigDict(extra="ignore")

    max_correction_attempts: int | None = Field(default=None, ge=0, le=5)
    retrieval_top_k: int | None = Field(default=None, ge=1, le=40)
    include_examples: bool = True
    #: Reject (422) instead of returning a draft when validation fails.
    strict: bool = False


class GenerateWorkflowRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt: str = Field(min_length=8, max_length=8000, description="Natural-language automation request.")
    workflow_name: str | None = Field(default=None, max_length=200, description="Optional display name override.")
    options: WorkflowGenerationOptions | None = None


class ValidationIssue(BaseModel):
    code: str
    message: str
    node_key: str | None = None
    edge: str | None = None
    path: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            k: v
            for k, v in {
                "code": self.code,
                "message": self.message,
                "node_key": self.node_key,
                "edge": self.edge,
                "path": self.path,
            }.items()
            if v is not None
        }


class ValidationResult(BaseModel):
    valid: bool = True
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    unresolved_requirements: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


class CatalogInfo(BaseModel):
    path: str | None = None
    generated_at: str | None = None
    sha256: str | None = None
    node_count: int = 0
    available_count: int = 0
    availability_policy: str = "available_only"


class GenerationMetadata(BaseModel):
    model: str = ""
    catalog: CatalogInfo = Field(default_factory=CatalogInfo)
    correction_attempts: int = 0
    elapsed_ms: int = 0
    retrieval_mode: Literal["hybrid", "lexical_only", "none"] = "none"
    retrieval_backend: str = "none"
    notes: list[str] = Field(default_factory=list)


class GenerateWorkflowResponse(BaseModel):
    """The workflow JSON is the deliverable; the rest is status around it."""

    status: Literal["valid", "valid_with_warnings", "draft", "failed"]
    workflow: dict[str, Any] | None = None
    validation: ValidationResult = Field(default_factory=ValidationResult)
    metadata: GenerationMetadata = Field(default_factory=GenerationMetadata)


class CatalogStatusResponse(BaseModel):
    status: str = "ok"
    catalog: dict[str, Any] = Field(default_factory=dict)
    index: dict[str, Any] = Field(default_factory=dict)
    examples: list[str] = Field(default_factory=list)


class WorkflowHealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    catalog_loaded: bool
    catalog_node_count: int
    embedding_backend: str
    index_ready: bool
    llm_model: str


# --------------------------------------------------------------------------- #
# Modify workflow (POST /api/v1/workflows/modify)
# --------------------------------------------------------------------------- #
class ModifyWorkflowOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    max_correction_attempts: int | None = Field(default=None, ge=0, le=5)
    include_examples: bool = True
    #: Reject (422) instead of returning a draft when the result still has errors.
    strict: bool = False


class ModifyWorkflowRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    workflow: dict[str, Any] = Field(description="The current workflow JSON, as returned by /generate or exported.")
    prompt: str = Field(min_length=3, max_length=8000,
                        description="What to change, or e.g. 'Fix the errors'.")
    workflow_name: str | None = Field(default=None, max_length=200, description="Optional new display name.")
    issues: list[str | dict[str, Any]] = Field(
        default_factory=list, max_length=50,
        description="Problems to fix: strings, or validation errors from an earlier response.")
    options: ModifyWorkflowOptions | None = None


class ChangedNode(BaseModel):
    key: str
    name: str = ""
    node_type: str = ""
    #: For modified nodes: "name", "node_type" and "config.<setting>" entries.
    changed: list[str] = Field(default_factory=list)


class WorkflowChanges(BaseModel):
    summary: str = ""
    #: The model's own one-line description of the edit.
    description: str | None = None
    added: list[ChangedNode] = Field(default_factory=list)
    removed: list[ChangedNode] = Field(default_factory=list)
    modified: list[ChangedNode] = Field(default_factory=list)
    unchanged_count: int = 0
    connections_changed: bool = False
    #: unchanged | recomputed (whole canvas re-laid out) | adjusted (your layout kept, new nodes placed)
    layout: Literal["unchanged", "recomputed", "adjusted"] = "unchanged"


class ModifyWorkflowResponse(BaseModel):
    status: Literal["valid", "valid_with_warnings", "draft"]
    #: False when the edit could not be applied safely and ``workflow`` is the unchanged original.
    applied: bool = True
    workflow: dict[str, Any] | None = None
    validation: ValidationResult = Field(default_factory=ValidationResult)
    changes: WorkflowChanges = Field(default_factory=WorkflowChanges)
    metadata: GenerationMetadata = Field(default_factory=GenerationMetadata)
