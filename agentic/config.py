"""
StocksFolio — runtime configuration.

Centralises model selection, API keys, persistence, and observability settings.
Read from environment (``.env`` is loaded). Model-agnostic by design: switch
between Gemini (free tier) and a local Ollama model by changing one env var.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_BASE_DIR, ".env"))


# ── Model ───────────────────────────────────────────────────────────────────
# Pydantic AI model identifier.
#   Gemini (free tier):  "google:gemini-2.5-flash"   (current prefix; 'google-gla:' is deprecated)
#   Local Ollama:        "openai:qwen3"  with OLLAMA_BASE_URL set (OpenAI-compatible)
MODEL = os.getenv("STOCKSFOLIO_MODEL", "google:gemini-2.5-flash")

# Output-validation retries: if the model returns data that fails schema
# validation, Pydantic AI re-prompts it up to this many times.
AGENT_RETRIES = int(os.getenv("STOCKSFOLIO_AGENT_RETRIES", "3"))

# Low temperature → more deterministic, structured-friendly output.
TEMPERATURE = float(os.getenv("STOCKSFOLIO_TEMPERATURE", "0.2"))


# ── API keys ─────────────────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY", "demo")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")


# ── Persistence (SQLite) ─────────────────────────────────────────────────────
DB_PATH = os.getenv("STOCKSFOLIO_DB", os.path.join(_BASE_DIR, "stocksfolio.db"))
DB_URL = os.getenv("STOCKSFOLIO_DB_URL", f"sqlite:///{DB_PATH}")


# ── Observability (Langfuse — externally hosted, never self-hosted here) ─────
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")


def langfuse_configured() -> bool:
    """True when enough Langfuse credentials are present to enable tracing."""
    return bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)


def build_model():
    """Return a configured Pydantic AI model instance for ``MODEL``.

    Kept as a function so the model (and provider/api-key wiring) is resolved
    lazily at call time, not import time — important for tests and for swapping
    models via env without reimporting.
    """
    from pydantic_ai.models import infer_model

    if MODEL.startswith("openai:") and "ollama" in OLLAMA_BASE_URL.lower() or MODEL.startswith("ollama:"):
        # Local Ollama via OpenAI-compatible endpoint.
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        model_name = MODEL.split(":", 1)[1]
        return OpenAIChatModel(
            model_name,
            provider=OpenAIProvider(base_url=OLLAMA_BASE_URL, api_key="ollama"),
        )

    return infer_model(MODEL)


__all__ = [
    "MODEL", "AGENT_RETRIES", "TEMPERATURE",
    "GOOGLE_API_KEY", "ALPHA_VANTAGE_API_KEY", "OLLAMA_BASE_URL",
    "DB_PATH", "DB_URL",
    "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST",
    "langfuse_configured", "build_model",
]
