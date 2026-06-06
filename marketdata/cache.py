"""
DuckDB-backed local cache for market data (TTL + provenance).

A single local ``marketdata.duckdb`` file is the analytical store: price bars,
fundamentals, and macro observations, each stamped with source + fetch time so
we never re-hit a rate-limited API within its freshness window. Using DuckDB
(vs flat JSON) also makes the cache queryable with SQL — a nice showcase touch.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Optional

import duckdb

from .types import FundamentalSnapshot, MacroSeries, PriceBar, PriceSeries

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB = os.getenv("MARKETDATA_DB", os.path.join(_BASE_DIR, "marketdata.duckdb"))

# Freshness windows (seconds)
TTL_PRICES = int(os.getenv("MD_TTL_PRICES", str(12 * 3600)))
TTL_FUNDAMENTALS = int(os.getenv("MD_TTL_FUNDAMENTALS", str(7 * 24 * 3600)))
TTL_MACRO = int(os.getenv("MD_TTL_MACRO", str(24 * 3600)))


class MarketDataCache:
    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or DEFAULT_DB
        self._lock = threading.Lock()
        self._con = duckdb.connect(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._con.execute("""
                CREATE TABLE IF NOT EXISTS price_bars (
                    symbol VARCHAR, date VARCHAR, open DOUBLE, high DOUBLE,
                    low DOUBLE, close DOUBLE, volume BIGINT,
                    source VARCHAR, fetched_at DOUBLE
                );
                CREATE TABLE IF NOT EXISTS fundamentals (
                    symbol VARCHAR PRIMARY KEY, payload VARCHAR,
                    source VARCHAR, fetched_at DOUBLE
                );
                CREATE TABLE IF NOT EXISTS macro_obs (
                    series_id VARCHAR, date VARCHAR, value DOUBLE,
                    source VARCHAR, fetched_at DOUBLE
                );
            """)

    # ── prices ────────────────────────────────────────────────────────────
    def get_prices(self, symbol: str, max_age: int = TTL_PRICES) -> Optional[PriceSeries]:
        with self._lock:
            row = self._con.execute(
                "SELECT max(fetched_at) FROM price_bars WHERE symbol = ?", [symbol]
            ).fetchone()
            if not row or row[0] is None or (time.time() - row[0]) > max_age:
                return None
            rows = self._con.execute(
                "SELECT date, open, high, low, close, volume, source "
                "FROM price_bars WHERE symbol = ? ORDER BY date", [symbol]
            ).fetchall()
        if not rows:
            return None
        bars = [PriceBar(date=r[0], open=r[1], high=r[2], low=r[3], close=r[4],
                         volume=int(r[5] or 0)) for r in rows]
        return PriceSeries(symbol=symbol, bars=bars, source=rows[0][6] or "cache")

    def put_prices(self, series: PriceSeries) -> None:
        now = time.time()
        with self._lock:
            self._con.execute("DELETE FROM price_bars WHERE symbol = ?", [series.symbol])
            if series.bars:
                self._con.executemany(
                    "INSERT INTO price_bars VALUES (?,?,?,?,?,?,?,?,?)",
                    [[series.symbol, b.date, b.open, b.high, b.low, b.close,
                      int(b.volume or 0), series.source, now] for b in series.bars],
                )

    # ── fundamentals ──────────────────────────────────────────────────────
    def get_fundamentals(self, symbol: str,
                         max_age: int = TTL_FUNDAMENTALS) -> Optional[FundamentalSnapshot]:
        with self._lock:
            row = self._con.execute(
                "SELECT payload, fetched_at FROM fundamentals WHERE symbol = ?", [symbol]
            ).fetchone()
        if not row or (time.time() - row[1]) > max_age:
            return None
        return FundamentalSnapshot(**json.loads(row[0]))

    def put_fundamentals(self, snap: FundamentalSnapshot) -> None:
        now = time.time()
        with self._lock:
            self._con.execute("DELETE FROM fundamentals WHERE symbol = ?", [snap.symbol])
            self._con.execute(
                "INSERT INTO fundamentals VALUES (?,?,?,?)",
                [snap.symbol, json.dumps(snap.to_dict()), snap.source, now],
            )

    # ── macro ─────────────────────────────────────────────────────────────
    def get_macro(self, series_id: str, max_age: int = TTL_MACRO) -> Optional[MacroSeries]:
        with self._lock:
            row = self._con.execute(
                "SELECT max(fetched_at) FROM macro_obs WHERE series_id = ?", [series_id]
            ).fetchone()
            if not row or row[0] is None or (time.time() - row[0]) > max_age:
                return None
            rows = self._con.execute(
                "SELECT date, value, source FROM macro_obs WHERE series_id = ? ORDER BY date",
                [series_id],
            ).fetchall()
        if not rows:
            return None
        return MacroSeries(series_id=series_id,
                           observations=[(r[0], r[1]) for r in rows], source=rows[0][2] or "cache")

    def put_macro(self, series: MacroSeries) -> None:
        now = time.time()
        with self._lock:
            self._con.execute("DELETE FROM macro_obs WHERE series_id = ?", [series.series_id])
            if series.observations:
                self._con.executemany(
                    "INSERT INTO macro_obs VALUES (?,?,?,?,?)",
                    [[series.series_id, d, v, series.source, now]
                     for (d, v) in series.observations],
                )

    def close(self) -> None:
        with self._lock:
            self._con.close()


__all__ = ["MarketDataCache", "TTL_PRICES", "TTL_FUNDAMENTALS", "TTL_MACRO", "DEFAULT_DB"]
