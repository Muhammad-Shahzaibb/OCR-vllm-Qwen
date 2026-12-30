"""HTTP surface for workflow generation and modification.

Four endpoints (no save/execute APIs):

* ``POST /api/v1/workflows/generate`` — natural language → workflow JSON
* ``POST /api/v1/workflows/modify``   — existing workflow + instruction → edited workflow
* ``GET  /api/v1/workflows/health``   — pipeline readiness
* ``GET  /api/v1/workflows/catalog/status`` — catalog + retrieval index status
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, status

from ..auth import require_ai_node_api_key
from .config import get_workflow_settings
from .pipeline import get_pipeline
from .schemas import (
    CatalogStatusResponse,
    GenerateWorkflowRequest,
    GenerateWorkflowResponse,
    ModifyWorkflowRequest,
    ModifyWorkflowResponse,
    WorkflowHealthResponse,
)
from .engine.modify import WorkflowInputError

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/workflows",
    tags=["Workflow Generation"],
)


# --------------------------------------------------------------------------- #
# auth — off by default (the spec's example request carries no header)
# --------------------------------------------------------------------------- #
def require_workflow_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    settings = get_workflow_settings()
    if not settings.require_api_key:
        return
    # Reuse the app-wide key check so there is one credential to manage.
    require_ai_node_api_key(x_api_key)


AuthDep = Depends(require_workflow_api_key)


# --------------------------------------------------------------------------- #
# POST /api/v1/workflows/generate
# --------------------------------------------------------------------------- #
@router.post(
    "/generate",
    response_model=GenerateWorkflowResponse,
    summary="Generate a workflow from a natural-language request",
    responses={
        401: {"description": "Missing/invalid X-API-Key (only when WORKFLOW_REQUIRE_API_KEY=true)"},
        422: {"description": "Invalid request body, or a draft returned under options.strict=true"},
        500: {"description": "Pipeline failure"},
    },
    dependencies=[AuthDep],
)
async def generate_workflow(request: GenerateWorkflowRequest) -> GenerateWorkflowResponse:
    pipeline = get_pipeline()
    options: dict[str, Any] = request.options.model_dump(exclude_none=True) if request.options else {}

    try:
        result = await pipeline.run(
            request.prompt.strip(),
            workflow_name=request.workflow_name,
            options=options,
        )
    except Exception as exc:  # noqa: BLE001 — same error shape as before
        logger.exception("workflow generation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "GENERATION_FAILED", "message": str(exc)},
        ) from exc

    response = result.response

    if options.get("strict") and response.status in {"draft", "failed"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "STRICT_VALIDATION_FAILED",
                "message": "Workflow did not validate and options.strict=true.",
                "validation": response.validation.model_dump(),
                "metadata": response.metadata.model_dump(),
            },
        )

    if response.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "GENERATION_FAILED",
                "message": "; ".join(response.metadata.notes) or "Generation failed.",
                "validation": response.validation.model_dump(),
            },
        )

    return response


# --------------------------------------------------------------------------- #
# POST /api/v1/workflows/modify
# --------------------------------------------------------------------------- #
@router.post(
    "/modify",
    response_model=ModifyWorkflowResponse,
    summary="Modify an existing workflow from a natural-language instruction",
    responses={
        401: {"description": "Missing/invalid X-API-Key (only when WORKFLOW_REQUIRE_API_KEY=true)"},
        422: {"description": "Invalid request, a workflow shape that cannot be edited safely "
                             "(INVALID_WORKFLOW / UNSUPPORTED_WORKFLOW_SHAPE), or a draft under options.strict=true"},
        500: {"description": "Pipeline failure (the workflow you sent is untouched)"},
    },
    dependencies=[AuthDep],
)
async def modify_workflow(request: ModifyWorkflowRequest) -> ModifyWorkflowResponse:
    pipeline = get_pipeline()
    options: dict[str, Any] = request.options.model_dump(exclude_none=True) if request.options else {}

    try:
        result = await pipeline.modify(
            request.workflow,
            request.prompt.strip(),
            workflow_name=request.workflow_name,
            options=options,
            hints=request.issues,
        )
    except WorkflowInputError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": exc.code, "message": str(exc), "problems": exc.problems[:10]},
        ) from exc
    except Exception as exc:  # noqa: BLE001 — same error shape as /generate
        logger.exception("workflow modification failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "MODIFICATION_FAILED", "message": str(exc)},
        ) from exc

    response = result.response
    if options.get("strict") and response.status == "draft":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "STRICT_VALIDATION_FAILED",
                "message": "Workflow did not validate and options.strict=true.",
                "validation": response.validation.model_dump(),
                "metadata": response.metadata.model_dump(),
            },
        )
    return response


# --------------------------------------------------------------------------- #
# GET /api/v1/workflows/health
# --------------------------------------------------------------------------- #
@router.get(
    "/health",
    response_model=WorkflowHealthResponse,
    summary="Pipeline readiness (catalog, index, model)",
    dependencies=[AuthDep],
)
async def workflow_health() -> WorkflowHealthResponse:
    pipeline = get_pipeline()
    catalog = pipeline.catalog.status()
    catalog_loaded = bool(catalog.get("exists")) and catalog.get("node_count", 0) > 0
    index = pipeline.retriever.index_status()
    index_ready = bool(index.get("ready"))

    try:
        from ..config import get_settings as get_app_settings

        llm_model = get_app_settings().llm_model
    except Exception:  # pragma: no cover
        llm_model = ""

    degraded = not (catalog_loaded and index_ready)
    return WorkflowHealthResponse(
        status="degraded" if degraded else "ok",
        catalog_loaded=catalog_loaded,
        catalog_node_count=catalog.get("node_count", 0),
        embedding_backend=index["backend"],
        index_ready=index_ready,
        llm_model=llm_model,
    )


# --------------------------------------------------------------------------- #
# GET /api/v1/workflows/catalog/status
# --------------------------------------------------------------------------- #
@router.get(
    "/catalog/status",
    response_model=CatalogStatusResponse,
    summary="Node catalog + retrieval index status",
    dependencies=[AuthDep],
)
async def workflow_catalog_status() -> CatalogStatusResponse:
    pipeline = get_pipeline()
    catalog = pipeline.catalog.status()
    index = pipeline.retriever.ensure_index()
    ok = bool(catalog.get("exists")) and bool(index.get("ready"))
    return CatalogStatusResponse(
        status="ok" if ok else "degraded",
        catalog=catalog,
        index=index,
        examples=sorted(item["id"] for item in pipeline.retriever.items),
    )
