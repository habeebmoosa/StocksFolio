"""
StocksFolio - FastAPI Server

This module provides the REST API and web interface for the StocksFolio agent.
It integrates Google ADK with FastAPI for serving the multi-agent system.

Usage:
    uvicorn portfolio_manager.server:app --reload --port 8001
"""

# Python 3.9 compatibility patch for Google ADK
import sys
import types

if sys.version_info < (3, 10):
    if not hasattr(types, 'UnionType'):
        types.UnionType = type(None)

import os
import re
import json
from typing import Optional, Dict, List, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dotenv import load_dotenv

# Load environment variables
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(_env_path)

if not os.environ.get("GOOGLE_API_KEY"):
    print("WARNING: GOOGLE_API_KEY not found in environment variables!")

# Google ADK imports
from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types

# Import the portfolio agent (use root_agent directly with autonomous prompt)
from agent import root_agent, analysis_pipeline

# Import A2A models
from a2a_models import (
    AgentCard, AgentInterface, AgentProvider, AgentCapability,
    Message, Task, TaskStatus, Artifact, Part, SendMessageRequest
)
from datetime import datetime
import uuid

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(BASE_DIR, "ui")
DATA_DIR = os.path.join(BASE_DIR, "data")

# FastAPI app
app = FastAPI(
    title="StocksFolio Agent API",
    description="AI-powered investment portfolio manager",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory=UI_DIR), name="static")


@app.get("/.well-known/agent-card.json", response_model=AgentCard)
async def get_agent_card():
    """Returns the A2A Agent Card for discovery."""
    return AgentCard(
        name="StocksFolio Agent",
        description="Autonomous AI agent for personalized investment portfolio creation and analysis.",
        version="2.0.0",
        supportedInterfaces=[
            AgentInterface(
                url="/message:send",
                protocolBinding="HTTP+JSON",
                protocolVersion="0.3"
            )
        ],
        provider=AgentProvider(
            organization="Habeeb Moosa",
            url="http://habeebmoosa.com"
        ),
        capabilities=AgentCapability(
            streaming=False,
            pushNotifications=False,
            extensions=[]
        ),
        defaultInputModes=["text/plain"],
        defaultOutputModes=["application/json", "text/markdown"]
    )


# Request/Response Models
class PortfolioRequest(BaseModel):
    """Request model for portfolio generation."""
    capital: float = Field(..., description="Investment capital", ge=100)
    goal: str = Field(default="balanced_growth", description="Investment goal")
    horizon: str = Field(default="3_5_years", description="Time horizon")
    max_loss: int = Field(default=15, description="Maximum acceptable loss %", ge=5, le=50)
    experience: str = Field(default="intermediate", description="Investment experience")
    income_stability: str = Field(default="stable", description="Income stability")


class PortfolioResponse(BaseModel):
    """Response model with agent-generated data."""
    success: bool
    error: Optional[str] = None
    profile: Optional[Dict[str, Any]] = None
    macro_outlook: Optional[Dict[str, Any]] = None
    top_sectors: Optional[Dict[str, Any]] = None
    selected_stocks: Optional[Dict[str, Any]] = None
    portfolio: Optional[Dict[str, Any]] = None
    performance_report: Optional[Dict[str, Any]] = None
    backtest_results: Optional[Dict[str, Any]] = None
    final_report: Optional[str] = None
    raw_response: Optional[str] = None


def calculate_risk_score(goal: str, max_loss: int, experience: str, horizon: str, income_stability: str = "stable") -> Dict[str, Any]:
    """Calculate risk profile from user inputs.

    Formula matches user_profile_agent: average of 5 factors, each scored 1-10.
    """
    goal_scores = {
        "preserve_capital": 1,
        "income": 3,
        "balanced_growth": 5,
        "aggressive_growth": 8
    }

    horizon_scores = {
        "less_than_1_year": 1,
        "1_3_years": 3,
        "3_5_years": 5,
        "5_10_years": 7,
        "10_plus_years": 9
    }

    exp_scores = {
        "none": 2,
        "beginner": 4,
        "intermediate": 6,
        "advanced": 8,
        "expert": 10
    }

    # Breakpoints match user_profile_agent: none=1, 5%=3, 10%=5, 20%=7, 30%+=10
    if max_loss >= 30:
        loss_score = 10
    elif max_loss >= 20:
        loss_score = 7
    elif max_loss >= 10:
        loss_score = 5
    elif max_loss >= 5:
        loss_score = 3
    else:
        loss_score = 1

    income_scores = {
        "very_unstable": 2,
        "unstable": 4,
        "somewhat_unstable": 4,
        "stable": 6,
        "very_stable": 8
    }

    goal_score = goal_scores.get(goal, 5)
    horizon_score = horizon_scores.get(horizon, 5)
    exp_score = exp_scores.get(experience, 6)
    income_score = income_scores.get(income_stability, 6)

    avg_score = (goal_score + horizon_score + loss_score + exp_score + income_score) / 5
    risk_score = max(1, min(10, round(avg_score)))
    
    categories = [
        "Ultra Conservative", "Very Conservative", "Conservative",
        "Moderately Conservative", "Moderate", "Moderately Aggressive",
        "Growth", "Aggressive", "Very Aggressive", "Maximum Risk"
    ]
    
    return {
        "risk_score": risk_score,
        "risk_category": categories[risk_score - 1],
        "goal_score": goal_score,
        "horizon_score": horizon_score,
        "experience_score": exp_score
    }


def extract_agent_outputs(response_text: str) -> Dict[str, Any]:
    """Parse all structured JSON outputs from agent response.

    Handles multiple formats:
    - Code-fenced JSON with outer wrapper key: ```json {"portfolio": {...}} ```
    - Code-fenced JSON without wrapper (direct content): ```json {"total_capital": ...} ```
    - Raw JSON blocks in the response text
    """
    outputs = {}

    # Key mapping: agent output key -> response field name
    key_mapping = {
        "macro_outlook": "macro_outlook",
        "top_sectors": "top_sectors",
        "selected_stocks": "selected_stocks",
        "portfolio": "portfolio",
        "performance_report": "performance_report",
        "backtest_results": "backtest_results"
    }

    # Keys that identify an "unwrapped" portfolio object directly
    PORTFOLIO_DIRECT_KEYS = {"total_capital", "positions", "invested_capital"}
    
    # Keys that identify performance_report
    PERFORMANCE_DIRECT_KEYS = {"expected_annual_return", "portfolio_volatility", "sharpe_ratio"}
    
    # Keys that identify backtest_results  
    BACKTEST_DIRECT_KEYS = {"backtest_period", "historical_return", "max_drawdown"}

    def try_assign(parsed: dict) -> bool:
        """Assign parsed dict to outputs based on key matching. Returns True if assigned."""
        for agent_key, output_key in key_mapping.items():
            if agent_key in parsed:
                outputs[output_key] = parsed[agent_key]
                return True
        # Fallback: if the dict itself looks like a portfolio (has total_capital + positions)
        if "total_capital" in parsed and "positions" in parsed and "portfolio" not in outputs:
            outputs["portfolio"] = parsed
            return True
        # Fallback: detect performance_report by its structure
        if any(k in parsed for k in PERFORMANCE_DIRECT_KEYS) and "performance_report" not in outputs:
            outputs["performance_report"] = parsed
            return True
        # Fallback: detect backtest_results by its structure
        if any(k in parsed for k in BACKTEST_DIRECT_KEYS) and "backtest_results" not in outputs:
            outputs["backtest_results"] = parsed
            return True
        return False

    # Strategy 1: code-fenced JSON blocks (```json ... ```)
    # Use a greedy inner match anchored by the closing fence to correctly capture nested JSON
    code_fence_pattern = re.compile(r'```json\s*(\{.*?\})\s*```', re.DOTALL)
    for match in code_fence_pattern.finditer(response_text):
        try:
            parsed = json.loads(match.group(1))
            try_assign(parsed)
        except (json.JSONDecodeError, ValueError):
            pass

    # Strategy 2: bare JSON blocks — find outermost {...} objects not inside code fences
    # Strip code fences first to avoid double-parsing
    stripped = code_fence_pattern.sub('', response_text)
    # Find all top-level JSON objects
    depth = 0
    start = None
    for i, ch in enumerate(stripped):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start is not None:
                candidate = stripped[start:i + 1]
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        try_assign(parsed)
                except (json.JSONDecodeError, ValueError):
                    pass
                start = None

    return outputs


def normalize_portfolio_to_capital(portfolio: dict, capital: float, risk_score: int = 5) -> dict:
    """Enforce the capital constraint on portfolio positions.

    Scales positions proportionally to ensure proper capital utilization.
    - If total invested exceeds capital: scale down
    - If total invested is significantly below target: scale up
    
    Recalculates shares (floor), values, weights, and cash reserve so that
    the portfolio properly reflects the user's capital.
    """
    if not portfolio:
        return portfolio
    
    # Normalize inconsistent LLM output formats
    # Handle 'holdings' vs 'positions' naming
    if "holdings" in portfolio and "positions" not in portfolio:
        portfolio["positions"] = portfolio.pop("holdings")
    
    # Handle nested 'summary' structure (LLM sometimes wraps data)
    if "summary" in portfolio and isinstance(portfolio["summary"], dict):
        summary = portfolio["summary"]
        if "total_capital" in summary:
            portfolio["total_capital"] = summary["total_capital"]
        if "invested_capital" in summary:
            portfolio["invested_capital"] = summary["invested_capital"]
        if "cash_reserve" in summary:
            portfolio["cash_reserve"] = summary["cash_reserve"]
    
    # If still no positions, try to extract from other keys
    if not portfolio.get("positions"):
        # Check if there's a stocks array or similar - LLM uses various names
        for alt_key in ["stocks", "stock_positions", "allocations", "portfolio_positions", 
                        "top_stocks", "selected_stocks", "stock_allocations", "investments"]:
            if alt_key in portfolio and isinstance(portfolio[alt_key], list):
                portfolio["positions"] = portfolio.pop(alt_key)
                print(f"DEBUG: Normalized '{alt_key}' to 'positions'")
                break
    
    if not portfolio.get("positions"):
        print(f"WARNING: Portfolio has no positions. Keys: {list(portfolio.keys())}")
        # Log what's actually in the portfolio for debugging
        for k, v in portfolio.items():
            if isinstance(v, list):
                print(f"  - {k}: list with {len(v)} items")
                if len(v) > 0:
                    print(f"    First item keys: {list(v[0].keys()) if isinstance(v[0], dict) else type(v[0])}")
            elif isinstance(v, dict):
                print(f"  - {k}: dict with keys {list(v.keys())}")
        return portfolio

    positions = portfolio["positions"]
    total_invested = sum(p.get("value", 0) for p in positions)
    
    if total_invested <= 0:
        return portfolio

    # Determine target investment based on risk profile
    # For conservative profiles (low risk), keep more cash; for aggressive, invest more
    if risk_score <= 3:
        target_invested_pct = 0.85  # 15% cash for conservative
    elif risk_score <= 6:
        target_invested_pct = 0.93  # 7% cash for moderate
    else:
        target_invested_pct = 0.97  # 3% cash for aggressive
    
    target_invested = capital * target_invested_pct
    
    # Check if we need to scale (either up or down)
    # Scale if invested differs from target by more than 5%
    ratio = total_invested / target_invested
    needs_scaling = ratio < 0.95 or ratio > 1.05
    
    if not needs_scaling:
        # Just update totals without scaling
        portfolio["total_capital"] = capital
        portfolio["invested_capital"] = round(total_invested, 2)
        portfolio["cash_reserve"] = {
            "amount": round(capital - total_invested, 2),
            "percentage": round((capital - total_invested) / capital * 100, 2)
        }
        return portfolio

    # Scale positions to reach target investment
    scale_factor = target_invested / total_invested

    for p in positions:
        price = p.get("price") or 0
        if price <= 0:
            continue
        old_value = p.get("value", 0)
        new_allocated = old_value * scale_factor
        new_shares = int(new_allocated / price)  # floor division
        p["shares"] = new_shares
        p["value"] = round(new_shares * price, 2)

    # Recalculate totals after rounding
    actual_invested = round(sum(p.get("value", 0) for p in positions), 2)
    cash_reserve = round(capital - actual_invested, 2)

    # Recalculate weights based on actual values vs total_capital
    for p in positions:
        p["weight"] = round((p.get("value", 0) / capital) * 100, 2) if capital > 0 else 0

    portfolio["total_capital"] = capital
    portfolio["invested_capital"] = actual_invested
    portfolio["cash_reserve"] = {
        "amount": cash_reserve,
        "percentage": round((cash_reserve / capital) * 100, 2) if capital > 0 else 0
    }

    return portfolio


async def run_autonomous_agent(profile: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run the portfolio agent pipeline with the given profile.
    Runs analysis_pipeline directly with pre-populated profile in session state.
    """
    # Create runner with analysis_pipeline (SequentialAgent) directly
    # This bypasses the conversational root_agent and runs the analysis immediately
    runner = InMemoryRunner(agent=analysis_pipeline, app_name="portfolio_manager")
    
    # Create session with pre-populated user_profile in state
    session = await runner.session_service.create_session(
        app_name="portfolio_manager",
        user_id="web_user",
        state={"user_profile": profile}  # Pre-populate profile for all sub-agents
    )
    
    print(f"\n=== DEBUG: Created session {session.id} with user_profile in state ===")
    
    # Build profile context for the agent prompt
    profile_json = json.dumps({"user_profile": profile}, indent=2)
    
    # Single message to trigger the pipeline with full context
    trigger_message = genai_types.Content(
        role="user",
        parts=[genai_types.Part.from_text(text=f"""Run the complete portfolio analysis pipeline.

The investor profile has been collected and is available in session state. Here it is for reference:

{profile_json}

Please execute all analysis steps sequentially:
1. Macro analysis - assess current economic conditions
2. Sector selection - identify top performing sectors
3. Stock selection - pick quality stocks from those sectors
4. Portfolio construction - allocate capital following risk constraints
5. Performance analysis - calculate expected metrics
6. Backtesting - validate with historical data
7. Final report - synthesize everything into a comprehensive report

Generate the complete portfolio now.""")]
    )
    
    # Collect all responses from the pipeline
    collected_responses = []
    
    try:
        async for event in runner.run_async(
            user_id="web_user",
            session_id=session.id,
            new_message=trigger_message
        ):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, 'text') and part.text:
                        collected_responses.append(part.text)
                        print(f"DEBUG: Received response chunk, len={len(part.text)}")
    except Exception as e:
        print(f"Pipeline execution error: {e}")
        import traceback
        traceback.print_exc()
    
    # Combine all responses
    full_response = "\n\n".join(collected_responses)
    
    # Debug: print response length and first 500 chars
    print(f"\n=== DEBUG: Collected {len(collected_responses)} responses ===")
    print(f"Total response length: {len(full_response)} chars")
    print(f"First 500 chars:\n{full_response[:500]}\n===\n")

    # ── Primary: read each sub-agent's output directly from ADK session state ──
    # Every LlmAgent with output_key="X" stores its final text in session.state["X"].
    # This is far more reliable than regex-scanning the entire concatenated conversation
    # because the portfolio/performance/backtest agents run late in the pipeline and
    # their JSON blocks can get lost in the combined text stream.
    parsed_outputs: Dict[str, Any] = {}
    OUTPUT_KEYS = [
        "macro_outlook", "top_sectors", "selected_stocks",
        "portfolio", "performance_report", "backtest_results",
        "final_report",
    ]

    try:
        final_session = await runner.session_service.get_session(
            app_name="portfolio_manager",
            user_id="web_user",
            session_id=session.id,
        )
        if final_session and getattr(final_session, "state", None):
            state = dict(final_session.state)
            print(f"\n=== DEBUG: Session state keys: {list(state.keys())} ===\n")
            for key in OUTPUT_KEYS:
                if key not in state:
                    continue
                val = state[key]
                print(f"DEBUG: Found {key} in state, type={type(val).__name__}, len={len(str(val))}")
                if isinstance(val, dict):
                    # ADK already parsed it — use directly
                    parsed_outputs[key] = val
                elif isinstance(val, str) and val.strip():
                    # Try to parse as JSON first
                    raw_val = val.strip()
                    
                    # Remove markdown code fences if present
                    if raw_val.startswith("```json"):
                        raw_val = raw_val[7:]
                    if raw_val.startswith("```"):
                        raw_val = raw_val[3:]
                    if raw_val.endswith("```"):
                        raw_val = raw_val[:-3]
                    raw_val = raw_val.strip()
                    
                    # Try direct JSON parse
                    try:
                        candidate = json.loads(raw_val)
                        if isinstance(candidate, dict):
                            # Check if it has the key as wrapper
                            if key in candidate:
                                parsed_outputs[key] = candidate[key]
                                print(f"DEBUG: Parsed {key} using wrapper key")
                            else:
                                # Use the whole object
                                parsed_outputs[key] = candidate
                                print(f"DEBUG: Parsed {key} as direct object")
                            continue
                    except (json.JSONDecodeError, ValueError):
                        pass
                    
                    # Fallback: extract embedded JSON using helper
                    extracted = extract_agent_outputs(val)
                    if key in extracted:
                        parsed_outputs[key] = extracted[key]
                        print(f"DEBUG: Parsed {key} via extract_agent_outputs")
    except Exception as e:
        print(f"Session state read warning: {e}")

    # ── Fallback: scan full conversation text for any keys still missing ──
    if len(parsed_outputs) < len(OUTPUT_KEYS):
        print(f"\n=== DEBUG: Using fallback text parsing. Got {len(parsed_outputs)} keys so far ===")
        text_outputs = extract_agent_outputs(full_response)
        print(f"DEBUG: Text parsing found keys: {list(text_outputs.keys())}")
        for key in OUTPUT_KEYS:
            if key not in parsed_outputs and key in text_outputs:
                parsed_outputs[key] = text_outputs[key]

    print(f"\n=== DEBUG: Final parsed keys: {list(parsed_outputs.keys())} ===\n")

    return {
        "raw_response": full_response,
        "parsed": parsed_outputs,
        "session_id": session.id,
    }


# Store active sessions for A2A
_a2a_runners: Dict[str, InMemoryRunner] = {}
_a2a_sessions: Dict[str, Any] = {}

async def get_or_create_runner_session(context_id: str):
    """Get or create a runner and session for a given context ID."""
    if context_id not in _a2a_runners:
        runner = InMemoryRunner(agent=root_agent, app_name="portfolio_manager")
        _a2a_runners[context_id] = runner
        try:
            # Create session using the runner's session service
            session = await runner.session_service.create_session(
                app_name="portfolio_manager",
                user_id=f"a2a_user_{context_id}"
            )
            _a2a_sessions[context_id] = session
        except Exception as e:
            # Fallback for older ADK versions or different runner implementations
            print(f"Session creation warning: {e}")
            _a2a_sessions[context_id] = type('obj', (object,), {'id': context_id})
            
    return _a2a_runners[context_id], _a2a_sessions[context_id]


@app.post("/message:send", response_model=Dict[str, Any])
async def a2a_send_message(request: SendMessageRequest):
    """
    A2A Protocol endpoint for sending messages to the agent.
    Supports multi-turn conversation for portfolio creation.
    """
    try:
        # Use contextId to maintain conversation state
        context_id = request.contextId or request.conversationId or str(uuid.uuid4())
        
        # Get runner and session
        runner, session = await get_or_create_runner_session(context_id)
        
        # Extract user text from message parts
        user_text = ""
        if request.message.parts:
            for part in request.message.parts:
                if part.text:
                    user_text += part.text + " "
        
        if not user_text.strip():
            raise HTTPException(status_code=400, detail="Message text is empty")

        # Create message for ADK runner
        adk_message = genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=user_text)]
        )
        
        # Run agent turn
        agent_response_text = ""
        artifacts = []
        
        try:
            # Collect response parts
            async for event in runner.run_async(
                user_id=f"a2a_user_{context_id}",
                session_id=session.id,
                new_message=adk_message
            ):
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if hasattr(part, 'text') and part.text:
                            agent_response_text += part.text
        except Exception as e:
            print(f"Agent execution error: {e}")
            agent_response_text = f"I encountered an error processing your request: {str(e)}"

        # Check for structured artifacts in the response (JSON blocks)
        # The agent outputs JSON for the final portfolio
        parsed_outputs = extract_agent_outputs(agent_response_text)
        
        if parsed_outputs:
            # If we have structured data, create artifacts
            for key, data in parsed_outputs.items():
                artifacts.append(Artifact(
                    artifactId=str(uuid.uuid4()),
                    name=key.replace("_", " ").title(),
                    parts=[Part(
                        text=json.dumps(data, indent=2),
                        mediaType="application/json"
                    )]
                ))

        # Generate unique Task ID for this interaction
        task_id = str(uuid.uuid4())
        
        # Determine status
        # If we have a full portfolio (all keys present), it's completed
        # Otherwise it's likely waiting for more input
        is_complete = "portfolio" in parsed_outputs
        
        response_status = TaskStatus(
            state="completed" if is_complete else "input_required",
            message=Message(
                messageId=str(uuid.uuid4()),
                role="ROLE_AGENT",
                parts=[Part(text=agent_response_text)],
                contextId=context_id,
                taskId=task_id,
                created=datetime.utcnow()
            ),
            timestamp=datetime.utcnow()
        )
        
        # Construct Task object
        task = Task(
            id=task_id,
            contextId=context_id,
            status=response_status,
            artifacts=artifacts if artifacts else None
        )
        
        return {"task": task.dict()}
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate-portfolio", response_model=PortfolioResponse)
async def generate_portfolio(request: PortfolioRequest):
    """
    Generate portfolio using the autonomous AI agent pipeline.
    
    The agent will:
    1. Analyze macroeconomic conditions
    2. Select optimal sectors
    3. Pick quality stocks
    4. Construct diversified portfolio
    5. Calculate performance metrics
    6. Run historical backtests
    7. Generate investment report
    """
    try:
        # Calculate risk profile
        risk_data = calculate_risk_score(
            request.goal,
            request.max_loss,
            request.experience,
            request.horizon,
            request.income_stability
        )
        
        # Build complete profile for agent
        profile = {
            "capital": request.capital,
            "currency": "USD",
            "investment_goal": request.goal,
            "time_horizon": request.horizon,
            "time_horizon_years": {
                "less_than_1_year": 0.5,
                "1_3_years": 2,
                "3_5_years": 4,
                "5_10_years": 7,
                "10_plus_years": 15
            }.get(request.horizon, 5),
            "risk_tolerance": request.max_loss,
            "max_loss_percent": request.max_loss,
            "investment_experience": request.experience,
            "income_stability": request.income_stability,
            "risk_score": risk_data["risk_score"],
            "risk_category": risk_data["risk_category"]
        }
        
        # Run agent pipeline
        result = await run_autonomous_agent(profile)

        raw_response = result.get("raw_response", "")
        parsed = result.get("parsed", {})

        # Debug: Log parsed portfolio structure
        if parsed.get("portfolio"):
            portfolio_debug = parsed["portfolio"]
            print(f"\n=== DEBUG: Portfolio before normalization ===")
            print(f"Portfolio keys: {list(portfolio_debug.keys()) if isinstance(portfolio_debug, dict) else 'not a dict'}")
            if isinstance(portfolio_debug, dict):
                positions = portfolio_debug.get("positions", [])
                print(f"Positions count: {len(positions) if isinstance(positions, list) else 'not a list'}")
                if positions and len(positions) > 0:
                    print(f"First position: {positions[0]}")

        # ── DP-383: Enforce capital constraint server-side ─────────────────
        # The LLM may compute incorrect position sizes; normalise here so the
        # total of all position values never exceeds the user's entered capital.
        if parsed.get("portfolio"):
            parsed["portfolio"] = normalize_portfolio_to_capital(
                parsed["portfolio"], profile["capital"], profile.get("risk_score", 5)
            )
            
            # Debug: Log after normalization
            print(f"\n=== DEBUG: Portfolio after normalization ===")
            portfolio_debug = parsed["portfolio"]
            print(f"Portfolio keys: {list(portfolio_debug.keys()) if isinstance(portfolio_debug, dict) else 'not a dict'}")
            if isinstance(portfolio_debug, dict):
                positions = portfolio_debug.get("positions", [])
                print(f"Positions count: {len(positions) if isinstance(positions, list) else 'not a list'}")

        # ── FALLBACK: Build portfolio from selected_stocks if portfolio is empty ──
        portfolio = parsed.get("portfolio", {})
        has_positions = portfolio and portfolio.get("positions") and len(portfolio.get("positions", [])) > 0
        
        if not has_positions and parsed.get("selected_stocks"):
            print("\n=== DEBUG: Portfolio empty, building from selected_stocks ===")
            selected = parsed["selected_stocks"]
            
            # Extract stocks list from various formats
            stocks_list = None
            if isinstance(selected, dict):
                for key in ["stocks", "selected_stocks", "top_stocks", "recommendations"]:
                    if key in selected and isinstance(selected[key], list):
                        stocks_list = selected[key]
                        break
            elif isinstance(selected, list):
                stocks_list = selected
            
            if stocks_list and len(stocks_list) > 0:
                # Build positions with equal weight
                capital = profile["capital"]
                risk_score = profile.get("risk_score", 5)
                
                # Target cash based on risk
                if risk_score <= 3:
                    target_invested_pct = 0.85
                elif risk_score <= 6:
                    target_invested_pct = 0.93
                else:
                    target_invested_pct = 0.97
                
                invested_capital = capital * target_invested_pct
                per_stock = invested_capital / len(stocks_list)
                
                positions = []
                total_invested = 0
                
                for stock in stocks_list:
                    if not isinstance(stock, dict):
                        continue
                    
                    symbol = stock.get("symbol") or stock.get("ticker") or ""
                    price = stock.get("price") or stock.get("current_price") or 100
                    
                    shares = int(per_stock / price)
                    value = shares * price
                    total_invested += value
                    
                    positions.append({
                        "symbol": symbol,
                        "name": stock.get("name") or stock.get("company") or symbol,
                        "sector": stock.get("sector") or "Unknown",
                        "shares": shares,
                        "price": price,
                        "value": round(value, 2),
                        "weight": round((value / capital) * 100, 2),
                        "allocation_rationale": "Equal-weight fallback allocation"
                    })
                
                if positions:
                    cash_reserve = capital - total_invested
                    parsed["portfolio"] = {
                        "total_capital": capital,
                        "currency": "USD",
                        "invested_capital": round(total_invested, 2),
                        "cash_reserve": {
                            "amount": round(cash_reserve, 2),
                            "percentage": round((cash_reserve / capital) * 100, 2)
                        },
                        "positions": positions,
                        "construction_notes": "Portfolio constructed from selected stocks with equal weighting (fallback mode)"
                    }
                    print(f"DEBUG: Built fallback portfolio with {len(positions)} positions")

        # Prefer the report_synthesizer_agent's dedicated output over the full
        # raw conversation text — it's cleaner and contains only the report.
        session_final_report = parsed.pop("final_report", None)
        if isinstance(session_final_report, str) and len(session_final_report) > 200:
            best_report = session_final_report
        elif len(raw_response) > 500:
            best_report = raw_response
        else:
            best_report = None

        # Debug: Final portfolio being sent to UI
        final_portfolio = parsed.get("portfolio")
        if final_portfolio:
            print(f"\n=== DEBUG: Portfolio being sent to UI ===")
            print(f"Portfolio type: {type(final_portfolio)}")
            if isinstance(final_portfolio, dict):
                print(f"Keys: {list(final_portfolio.keys())}")
                positions = final_portfolio.get("positions", [])
                print(f"Positions: {len(positions) if isinstance(positions, list) else positions}")
        else:
            print(f"\n=== DEBUG: NO PORTFOLIO in parsed! Keys: {list(parsed.keys())} ===")

        # Build response
        return PortfolioResponse(
            success=True,
            profile=profile,
            macro_outlook=parsed.get("macro_outlook"),
            top_sectors=parsed.get("top_sectors"),
            selected_stocks=parsed.get("selected_stocks"),
            portfolio=parsed.get("portfolio"),
            performance_report=parsed.get("performance_report"),
            backtest_results=parsed.get("backtest_results"),
            final_report=best_report,
            raw_response=raw_response,
        )
        
    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        print(f"Error: {error_msg}")
        return PortfolioResponse(
            success=False,
            error=str(e)
        )


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main UI page."""
    html_path = os.path.join(UI_DIR, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    else:
        return HTMLResponse(content="""
        <html>
        <body>
            <h1>StocksFolio Agent</h1>
            <p>UI files not found. Please ensure the ui/ folder exists.</p>
            <p>API documentation available at <a href="/docs">/docs</a></p>
        </body>
        </html>
        """)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "stocksfolio",
        "version": "1.0.0",
        "agent": "autonomous_agent"
    }


@app.get("/api/info")
async def api_info():
    """Get API and agent information."""
    return {
        "name": "StocksFolio Agent",
        "version": "1.0.0",
        "agent_type": "autonomous",
        "pipeline": [
            "macro_agent - Macroeconomic Analysis",
            "sector_agent - Sector Selection",
            "stock_selection_agent - Stock Analysis",
            "portfolio_construction_agent - Capital Allocation",
            "performance_agent - Metrics Calculation",
            "backtest_agent - Historical Validation",
            "report_synthesizer_agent - Report Generation"
        ],
        "endpoints": [
            {"method": "POST", "path": "/api/generate-portfolio", "description": "Generate portfolio via AI agents"},
            {"method": "GET", "path": "/health", "description": "Health check"},
            {"method": "GET", "path": "/docs", "description": "API documentation"}
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
