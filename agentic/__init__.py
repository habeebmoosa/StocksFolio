"""
StocksFolio — agentic pipeline (Pydantic AI).

The model-agnostic, typed-output replacement for the ADK ``sub_agents`` +
``analysis_pipeline``. Public entry points:

    from agentic import run_pipeline, run_pipeline_sync
"""

from .pipeline import run_pipeline, run_pipeline_sync

__all__ = ["run_pipeline", "run_pipeline_sync"]
