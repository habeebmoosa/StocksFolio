"""
StocksFolio - Multi-Agent Portfolio Manager

This module defines the main agent that orchestrates all sub-agents in the StocksFolio application. The root agent is responsible for collecting the user's investor profile through a conversational interface. Once the profile is complete, it delegates to a sequential pipeline of specialized sub-agents that perform macroeconomic analysis, sector selection, stock picking, portfolio construction, performance analysis, backtesting, and report generation.
"""

from .agent import root_agent

__all__ = ["root_agent"]
