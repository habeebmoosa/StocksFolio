"""
StocksFolio — deterministic quant engine.

Real portfolio optimization (PyPortfolioOpt), rigorous metrics (incl. Deflated
Sharpe), and walk-forward backtesting. The LLM proposes intentions and explains
results; everything numeric is computed here, in tested Python.
"""

from .metrics import compute_metrics

__all__ = ["compute_metrics"]
