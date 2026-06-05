# ── StocksFolio Agent — Docker Image ────────────────────────────────
# Base: Python 3.11 slim for a small final image
FROM python:3.11-slim

# Metadata
LABEL maintainer="Habeeb Moosa"
LABEL description="StocksFolio Agent — AI-powered investment portfolio manager using Google ADK + Gemini"

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# ── System dependencies ────────────────────────────────────────────────────
# curl for health checks, build-essential for numpy/pandas compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ────────────────────────────────────────────────────
# Install deps first (layer cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Application code ───────────────────────────────────────────────────────
# Copy the entire portfolio_manager package to preserve package structure
COPY . /app/portfolio_manager/

# ── Exposed port ───────────────────────────────────────────────────────────
# FastAPI/Uvicorn runs on port 8000 by default
EXPOSE 8000

# ── Health check ───────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl --fail http://localhost:8000/health || exit 1

# ── Entrypoint ─────────────────────────────────────────────────────────────
# Run FastAPI with Uvicorn using the package module notation
CMD ["uvicorn", "portfolio_manager.server:app", "--host", "0.0.0.0", "--port", "8000"]
