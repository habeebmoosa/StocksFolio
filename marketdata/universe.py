"""
Point-in-time, survivorship-bias-free S&P 500 universe.

Historical index membership (incl. tickers later delisted) so backtests can ask
"who was in the index on date D?" instead of using today's survivors — which
inflates returns and understates risk. Data: a free historical-constituents CSV
(fja05680/sp500), fetched once and cached locally.

Pure lookup logic (``HistoricalUniverse``) is offline-testable; ``load()`` does
the network fetch + cache.
"""

from __future__ import annotations

import csv
import io
import os
from datetime import date
from typing import Iterable, Optional

from . import http

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_FILE = os.getenv("SP500_HISTORY_CSV", os.path.join(_BASE_DIR, "sp500_historical_components.csv"))

# Current dated file first (kept up to date upstream), stable name as fallback.
DEFAULT_SOURCES = [
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes(01-17-2026).csv",
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes.csv",
]


class HistoricalUniverse:
    """Immutable point-in-time membership table."""

    def __init__(self, rows: Iterable[tuple[str, frozenset[str]]]):
        # sorted ascending by date
        self.rows: list[tuple[str, frozenset[str]]] = sorted(rows, key=lambda r: r[0])

    @classmethod
    def from_csv_text(cls, text: str) -> "HistoricalUniverse":
        reader = csv.reader(io.StringIO(text))
        header = next(reader, None)
        rows = []
        for r in reader:
            if len(r) < 2 or not r[0].strip():
                continue
            tickers = frozenset(t.strip().upper() for t in r[1].split(",") if t.strip())
            rows.append((r[0].strip(), tickers))
        return cls(rows)

    def _normalize(self, d: str | date | None) -> str:
        if d is None:
            return self.rows[-1][0] if self.rows else ""
        return d.isoformat() if isinstance(d, date) else str(d)[:10]

    def members_as_of(self, as_of: str | date | None = None) -> set[str]:
        """Constituents on the latest snapshot date <= as_of (default: latest)."""
        if not self.rows:
            return set()
        target = self._normalize(as_of)
        chosen: frozenset[str] = frozenset()
        for d, tickers in self.rows:
            if d <= target:
                chosen = tickers
            else:
                break
        return set(chosen)

    def current(self) -> set[str]:
        return set(self.rows[-1][1]) if self.rows else set()

    def was_member(self, ticker: str, as_of: str | date | None = None) -> bool:
        return ticker.upper() in self.members_as_of(as_of)

    def all_tickers(self) -> set[str]:
        """Union of every ticker that was ever a member (survivorship-aware pool)."""
        out: set[str] = set()
        for _, tickers in self.rows:
            out |= tickers
        return out

    @property
    def date_range(self) -> tuple[str, str]:
        return (self.rows[0][0], self.rows[-1][0]) if self.rows else ("", "")


def load(refresh: bool = False, cache_file: Optional[str] = None,
         sources: Optional[list[str]] = None) -> HistoricalUniverse:
    """Load the historical universe, fetching + caching the CSV on first use."""
    path = cache_file or CACHE_FILE
    if not refresh and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return HistoricalUniverse.from_csv_text(f.read())
    last_err: Exception | None = None
    for url in (sources or DEFAULT_SOURCES):
        try:
            text = http.get_text(url, timeout=30)
            if text and "404" not in text[:40]:
                try:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(text)
                except OSError:
                    pass
                return HistoricalUniverse.from_csv_text(text)
        except Exception as e:  # noqa: BLE001
            last_err = e
    if os.path.exists(path):  # stale cache better than nothing
        with open(path, "r", encoding="utf-8") as f:
            return HistoricalUniverse.from_csv_text(f.read())
    raise RuntimeError(f"could not load S&P 500 history: {last_err}")


__all__ = ["HistoricalUniverse", "load", "DEFAULT_SOURCES", "CACHE_FILE"]
