"""
SQLite persistence (SQLModel).

Replaces the ephemeral ``InMemoryRunner`` state. Every pipeline run is recorded
as a ``Run`` row (profile + full typed ``PipelineResult`` as JSON, plus a few
extracted columns for querying) along with a per-stage ``AgentOutput`` audit
trail. Local-first: a single ``stocksfolio.db`` file, zero config.
"""

from __future__ import annotations

import datetime as _dt
import uuid
from functools import lru_cache
from typing import Optional

from sqlalchemy import Column
from sqlalchemy import JSON as SA_JSON
from sqlmodel import Field, Session, SQLModel, create_engine, select

from agentic import config
from schemas import PipelineResult


def _utcnow() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


class Run(SQLModel, table=True):
    """One end-to-end pipeline execution."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex, primary_key=True)
    created_at: _dt.datetime = Field(default_factory=_utcnow, index=True)
    llm_model: str = ""
    status: str = Field(default="completed", index=True)  # completed | partial | failed
    capital: float = 0.0
    risk_score: int = 0
    num_positions: int = 0
    langfuse_trace_id: Optional[str] = Field(default=None, index=True)
    profile: dict = Field(default_factory=dict, sa_column=Column(SA_JSON))
    result: dict = Field(default_factory=dict, sa_column=Column(SA_JSON))
    error: Optional[str] = None


class AgentOutput(SQLModel, table=True):
    """Per-stage audit trail for a run."""

    id: Optional[int] = Field(default=None, primary_key=True)
    run_id: str = Field(foreign_key="run.id", index=True)
    stage: str
    ok: bool = True
    output: Optional[dict] = Field(default=None, sa_column=Column(SA_JSON))


_STAGES = [
    "macro_outlook", "top_sectors", "selected_stocks", "portfolio",
    "performance_report", "backtest_results", "final_report",
]


@lru_cache(maxsize=1)
def _engine(db_url: str | None = None):
    engine = create_engine(db_url or config.DB_URL, echo=False)
    SQLModel.metadata.create_all(engine)
    return engine


def init_db(db_url: str | None = None) -> None:
    """Create tables if they do not exist."""
    _engine(db_url)


def _status_for(result: PipelineResult) -> str:
    present = [getattr(result, s) is not None for s in _STAGES]
    if all(present):
        return "completed"
    if any(present):
        return "partial"
    return "failed"


def save_run(
    result: PipelineResult,
    *,
    llm_model: str = "",
    langfuse_trace_id: str | None = None,
    error: str | None = None,
    db_url: str | None = None,
) -> str:
    """Persist a pipeline result + per-stage audit trail. Returns the run id."""
    engine = _engine(db_url)
    dump = result.model_dump(by_alias=True, mode="json")

    run = Run(
        llm_model=llm_model,
        status="failed" if error else _status_for(result),
        capital=result.profile.capital,
        risk_score=result.profile.risk_score,
        num_positions=len(result.portfolio.positions) if result.portfolio else 0,
        langfuse_trace_id=langfuse_trace_id,
        profile=result.profile.model_dump(mode="json"),
        result=dump,
        error=error,
    )
    with Session(engine) as session:
        session.add(run)
        for stage in _STAGES:
            value = getattr(result, stage)
            session.add(AgentOutput(
                run_id=run.id, stage=stage, ok=value is not None,
                output=dump.get(stage),
            ))
        session.commit()
        session.refresh(run)
        return run.id


def get_run(run_id: str, *, db_url: str | None = None) -> Optional[Run]:
    engine = _engine(db_url)
    with Session(engine) as session:
        return session.get(Run, run_id)


def list_runs(limit: int = 50, *, db_url: str | None = None) -> list[Run]:
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(Run).order_by(Run.created_at.desc()).limit(limit)
        return list(session.exec(stmt).all())


__all__ = [
    "Run", "AgentOutput", "init_db", "save_run", "get_run", "list_runs",
]
