"""Natural-language -> MUNTQ workflow JSON generation.

One architect model call produces a nested spec, deterministic code compiles
and verifies it, and failures are fed back for repair.  See README.md.
"""

__all__ = ["PipelineResult", "WorkflowGenerationPipeline", "get_pipeline", "reset_pipeline"]


def __getattr__(name: str):
    # Lazy, so the dependency-free engine and tools import without FastAPI/pydantic.
    if name in __all__:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)
