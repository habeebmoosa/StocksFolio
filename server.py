"""
StocksFolio — FastAPI Server

REST API + web UI for the StocksFolio agent system.

The autonomous portfolio path (`POST /api/generate-portfolio`) runs the typed
**Pydantic AI** pipeline (``agentic.run_pipeline``): every stage returns a
validated Pydantic model, the capital constraint is enforced deterministically,
runs are persisted to SQLite, and LLM calls are traced to Langfuse (if
configured). No more regex JSON-repair.

The conversational A2A endpoint (`POST /message:send`) remains on the legacy
ADK ``root_agent`` for now (multi-turn profile collection) pending its own
migration.

Usage:
    python server.py                         # → http://localhost:8001
    uvicorn server:app --reload --port 8001
"""

from __future__ import annotations

import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ── Paths & env ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(BASE_DIR, "ui")
load_dotenv(os.path.join(BASE_DIR, ".env"))

if not os.environ.get("GOOGLE_API_KEY"):
    print("WARNING: GOOGLE_API_KEY not found in environment variables!")

# ── New typed pipeline + infra ──────────────────────────────────────────────
from agentic import config, run_pipeline
from agentic.observability import flush, setup_observability, trace_pipeline
from persistence import get_run, init_db, list_runs, save_run
from risk import build_investor_profile
from schemas import InvestorProfile, PipelineResult

# ── A2A models (legacy conversational path) ─────────────────────────────────
from a2a_models import (
    AgentCapability, AgentCard, AgentInterface, AgentProvider,
    Artifact, Message, Part, SendMessageRequest, Task, TaskStatus,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()                 # create SQLite tables
    setup_observability()     # enable Langfuse tracing if creds present
    yield
    flush()                   # flush any pending traces on shutdown


app = FastAPI(
    title="StocksFolio Agent API",
    description="AI-powered investment portfolio manager (typed Pydantic AI pipeline)",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=UI_DIR), name="static")


# ── Request / response models ────────────────────────────────────────────────
class PortfolioRequest(BaseModel):
    capital: float = Field(..., description="Investment capital", ge=100)
    goal: str = Field(default="balanced_growth")
    horizon: str = Field(default="3_5_years")
    max_loss: int = Field(default=15, ge=5, le=50)
    experience: str = Field(default="intermediate")
    income_stability: str = Field(default="stable")


class PortfolioResponse(BaseModel):
    success: bool
    run_id: Optional[str] = None
    error: Optional[str] = None
    profile: Optional[Dict[str, Any]] = None
    macro_outlook: Optional[Dict[str, Any]] = None
    top_sectors: Optional[Dict[str, Any]] = None
    selected_stocks: Optional[Dict[str, Any]] = None
    portfolio: Optional[Dict[str, Any]] = None
    performance_report: Optional[Dict[str, Any]] = None
    backtest_results: Optional[Dict[str, Any]] = None
    final_report: Optional[str] = None


def _dump(model) -> Optional[Dict[str, Any]]:
    return model.model_dump(by_alias=True, mode="json") if model is not None else None


def _response_from_result(result: PipelineResult, run_id: Optional[str]) -> PortfolioResponse:
    return PortfolioResponse(
        success=True,
        run_id=run_id,
        profile=result.profile.model_dump(mode="json"),
        macro_outlook=_dump(result.macro_outlook),
        top_sectors=_dump(result.top_sectors),
        selected_stocks=_dump(result.selected_stocks),
        portfolio=_dump(result.portfolio),
        performance_report=_dump(result.performance_report),
        backtest_results=_dump(result.backtest_results),
        final_report=result.final_report.markdown if result.final_report else None,
    )


# ── Main endpoint: typed pipeline ────────────────────────────────────────────
@app.post("/api/generate-portfolio", response_model=PortfolioResponse)
async def generate_portfolio(request: PortfolioRequest):
    """Generate a portfolio via the typed Pydantic AI pipeline.

    macro → sectors → stock selection → construction (deterministic capital
    enforcement) → performance → backtest → report. Persisted + traced.
    """
    try:
        profile: InvestorProfile = build_investor_profile(
            capital=request.capital, goal=request.goal, horizon=request.horizon,
            max_loss=request.max_loss, experience=request.experience,
            income_stability=request.income_stability,
        )

        with trace_pipeline(
            "generate_portfolio", capital=profile.capital, risk_score=profile.risk_score
        ) as tr:
            result = await run_pipeline(profile)

        run_id = None
        try:
            run_id = save_run(
                result, llm_model=config.MODEL, langfuse_trace_id=tr.get("trace_id")
            )
        except Exception as e:  # persistence must never break the response
            print(f"WARNING: failed to persist run: {e}")
        finally:
            flush()

        return _response_from_result(result, run_id)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return PortfolioResponse(success=False, error=str(e))


@app.get("/api/runs")
async def get_runs(limit: int = 20):
    """List recent persisted runs (id, time, capital, risk, status)."""
    runs = list_runs(limit=limit)
    return {
        "runs": [
            {
                "id": r.id, "created_at": r.created_at.isoformat(), "model": r.llm_model,
                "status": r.status, "capital": r.capital, "risk_score": r.risk_score,
                "num_positions": r.num_positions, "langfuse_trace_id": r.langfuse_trace_id,
            }
            for r in runs
        ]
    }


@app.get("/api/runs/{run_id}")
async def get_run_detail(run_id: str):
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"id": run.id, "created_at": run.created_at.isoformat(),
            "status": run.status, "result": run.result}


# ── A2A discovery card ───────────────────────────────────────────────────────
@app.get("/.well-known/agent-card.json", response_model=AgentCard)
async def get_agent_card():
    return AgentCard(
        name="StocksFolio Agent",
        description="Autonomous AI agent for personalized investment portfolio creation.",
        version="2.0.0",
        supportedInterfaces=[AgentInterface(
            url="/message:send", protocolBinding="HTTP+JSON", protocolVersion="0.3")],
        provider=AgentProvider(organization="Habeeb Moosa", url="http://habeebmoosa.com"),
        capabilities=AgentCapability(streaming=False, pushNotifications=False, extensions=[]),
        defaultInputModes=["text/plain"],
        defaultOutputModes=["application/json", "text/markdown"],
    )


# ── A2A conversational endpoint (legacy ADK path) ───────────────────────────
# Imported lazily so the autonomous path/tests don't require ADK at import time.
_a2a_runners: Dict[str, Any] = {}
_a2a_sessions: Dict[str, Any] = {}
_JSON_FENCE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_json_blocks(text: str) -> Dict[str, Any]:
    """Minimal fenced-```json``` extractor for A2A artifacts (NOT the old
    multi-strategy repair parser — the typed pipeline path needs no parsing)."""
    out: Dict[str, Any] = {}
    for m in _JSON_FENCE.finditer(text or ""):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                out.update(obj)
        except (json.JSONDecodeError, ValueError):
            pass
    return out


async def _get_or_create_a2a(context_id: str):
    if context_id not in _a2a_runners:
        from google.adk.runners import InMemoryRunner
        from agent import root_agent
        runner = InMemoryRunner(agent=root_agent, app_name="portfolio_manager")
        _a2a_runners[context_id] = runner
        try:
            _a2a_sessions[context_id] = await runner.session_service.create_session(
                app_name="portfolio_manager", user_id=f"a2a_user_{context_id}")
        except Exception as e:
            print(f"Session creation warning: {e}")
            _a2a_sessions[context_id] = type("obj", (object,), {"id": context_id})
    return _a2a_runners[context_id], _a2a_sessions[context_id]


@app.post("/message:send", response_model=Dict[str, Any])
async def a2a_send_message(request: SendMessageRequest):
    """A2A multi-turn conversational portfolio creation (legacy ADK root_agent)."""
    try:
        from google.genai import types as genai_types

        context_id = request.contextId or request.conversationId or str(uuid.uuid4())
        runner, session = await _get_or_create_a2a(context_id)

        user_text = " ".join(p.text for p in (request.message.parts or []) if p.text).strip()
        if not user_text:
            raise HTTPException(status_code=400, detail="Message text is empty")

        adk_message = genai_types.Content(
            role="user", parts=[genai_types.Part.from_text(text=user_text)])

        agent_text = ""
        try:
            async for event in runner.run_async(
                user_id=f"a2a_user_{context_id}", session_id=session.id, new_message=adk_message):
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if getattr(part, "text", None):
                            agent_text += part.text
        except Exception as e:
            print(f"Agent execution error: {e}")
            agent_text = f"I encountered an error processing your request: {e}"

        parsed = _extract_json_blocks(agent_text)
        artifacts = [
            Artifact(artifactId=str(uuid.uuid4()), name=k.replace("_", " ").title(),
                     parts=[Part(text=json.dumps(v, indent=2), mediaType="application/json")])
            for k, v in parsed.items()
        ]
        task_id = str(uuid.uuid4())
        task = Task(
            id=task_id, contextId=context_id,
            status=TaskStatus(
                state="completed" if "portfolio" in parsed else "input_required",
                message=Message(
                    messageId=str(uuid.uuid4()), role="ROLE_AGENT",
                    parts=[Part(text=agent_text)], contextId=context_id,
                    taskId=task_id, created=datetime.utcnow()),
                timestamp=datetime.utcnow()),
            artifacts=artifacts or None,
        )
        return {"task": task.dict()}
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ── UI + meta ────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = os.path.join(UI_DIR, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>StocksFolio</h1><p>UI not found. See <a href='/docs'>/docs</a>.</p>")


@app.get("/health")
async def health_check():
    return {
        "status": "healthy", "service": "stocksfolio", "version": "2.0.0",
        "model": config.MODEL, "tracing": config.langfuse_configured(),
    }


@app.get("/api/info")
async def api_info():
    return {
        "name": "StocksFolio Agent", "version": "2.0.0",
        "engine": "Pydantic AI (typed pipeline)", "model": config.MODEL,
        "pipeline": ["macro", "sector", "stock_selection", "portfolio_construction",
                     "performance", "backtest", "report_synthesizer"],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
