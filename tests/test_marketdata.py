"""Offline tests for the marketdata layer (cache + providers, mocked HTTP)."""

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marketdata import http  # noqa: E402
from marketdata.cache import MarketDataCache  # noqa: E402
from marketdata.providers import alphavantage, edgar, fred, tiingo  # noqa: E402
from marketdata.service import MarketData  # noqa: E402
from marketdata.types import (  # noqa: E402
    FundamentalSnapshot, MacroSeries, PriceBar, PriceSeries,
)


# ── Cache ────────────────────────────────────────────────────────────────────
@pytest.fixture()
def cache():
    path = tempfile.mktemp(suffix=".duckdb")
    c = MarketDataCache(db_path=path)
    yield c
    c.close()
    if os.path.exists(path):
        os.remove(path)


class TestCache:
    def test_price_roundtrip_and_ttl(self, cache):
        ps = PriceSeries("AAPL", [PriceBar("2026-01-02", 1, 2, 0.5, 1.5, 1000),
                                  PriceBar("2026-01-03", 1.5, 2, 1, 1.8, 1200)], source="tiingo")
        cache.put_prices(ps)
        got = cache.get_prices("AAPL")
        assert got and len(got.bars) == 2 and got.source == "tiingo"
        assert got.stats()["total_return"] == pytest.approx(0.2)
        assert cache.get_prices("AAPL", max_age=0) is None  # stale

    def test_fundamentals_upsert(self, cache):
        cache.put_fundamentals(FundamentalSnapshot(symbol="AAPL", name="Apple", source="edgar"))
        cache.put_fundamentals(FundamentalSnapshot(symbol="AAPL", name="Apple v2", source="edgar"))
        assert cache.get_fundamentals("AAPL").name == "Apple v2"

    def test_macro_roundtrip(self, cache):
        cache.put_macro(MacroSeries("UNRATE", [("2025-12-01", 4.1), ("2026-01-01", 4.0)]))
        got = cache.get_macro("UNRATE")
        assert got.latest == 4.0 and got.latest_date == "2026-01-01"


# ── FRED ─────────────────────────────────────────────────────────────────────
_CPI_CSV = "observation_date,CPIAUCSL\n" + "\n".join(
    f"2025-{m:02d}-01,{300 + m}" for m in range(1, 13)
) + "\n2026-01-01,330\n2026-01-02,.\n"  # includes a missing '.' row


class TestFred:
    def test_fetch_series_parses_and_skips_missing(self, monkeypatch):
        monkeypatch.setattr(http, "get_text", lambda *a, **k: _CPI_CSV)
        s = fred.fetch_series("CPIAUCSL")
        assert s.series_id == "CPIAUCSL"
        assert s.source == "FRED"
        assert all(isinstance(v, float) for _, v in s.observations)
        assert s.latest == 330.0           # last valid row
        assert ("2026-01-02", ".") not in s.observations  # missing skipped

    def test_build_indicators_computes_yoy_and_outlook(self):
        # 14 monthly CPI points → YoY computable; quarterly GDP 5 points
        cpi = MacroSeries("CPIAUCSL", [(f"2025-{m:02d}-01", 300.0) for m in range(1, 13)]
                          + [("2025-12-01", 300.0), ("2026-01-01", 309.0)])
        gdp = MacroSeries("GDPC1", [("2024-10-01", 100.0), ("2025-01-01", 101),
                                    ("2025-04-01", 102), ("2025-07-01", 103), ("2025-10-01", 103.0)])
        series_map = {
            "gdp": gdp, "inflation": cpi,
            "unemployment": MacroSeries("UNRATE", [("2026-01-01", 4.0)]),
            "interest_rate": MacroSeries("FEDFUNDS", [("2026-01-01", 3.5)]),
            "consumer_sentiment": MacroSeries("UMCSENT", [("2026-01-01", 70.0)]),
        }
        ind = fred.build_indicators(series_map)
        assert ind.unemployment == 4.0
        assert ind.interest_rate == 3.5
        assert ind.gdp_growth == pytest.approx(3.0, abs=0.01)  # 103 vs 100 over 4 quarters
        assert ind.inflation is not None
        assert "score" in ind.market_outlook
        assert 0 <= ind.market_outlook["score"] <= 100


@pytest.mark.live
class TestFredLive:
    """Network test — run with `pytest -m live`."""
    def test_get_indicators_live(self):
        ind = fred.get_indicators()
        assert ind.unemployment and ind.unemployment > 0
        assert ind.market_outlook.get("score") is not None


# ── SEC EDGAR ────────────────────────────────────────────────────────────────
def _facts():
    def usd(rows):
        return {"units": {"USD": rows}}
    return {"entityName": "Test Co", "facts": {"us-gaap": {
        "Revenues": usd([
            {"start": "2024-01-01", "end": "2024-12-31", "val": 1000, "form": "10-K", "fp": "FY"},
            {"start": "2023-01-01", "end": "2023-12-31", "val": 800, "form": "10-K", "fp": "FY"},
            {"start": "2024-01-01", "end": "2024-03-31", "val": 250, "form": "10-Q", "fp": "Q1"},
        ]),
        "NetIncomeLoss": usd([
            {"start": "2024-01-01", "end": "2024-12-31", "val": 200, "form": "10-K", "fp": "FY"}]),
        "StockholdersEquity": usd([
            {"end": "2024-12-31", "val": 2000, "form": "10-K", "fp": "FY"}]),
        "EarningsPerShareDiluted": {"units": {"USD/shares": [
            {"start": "2024-01-01", "end": "2024-12-31", "val": 2.5, "form": "10-K", "fp": "FY"}]}},
    }}}


class TestEdgar:
    def test_parse_companyfacts_derives_ratios(self):
        f = edgar.parse_companyfacts(_facts(), "TEST")
        assert f.symbol == "TEST" and f.name == "Test Co" and f.source == "edgar"
        assert f.revenue == 1000 and f.net_income == 200 and f.stockholders_equity == 2000
        assert f.eps == 2.5
        assert f.revenue_growth == pytest.approx(25.0)   # (1000-800)/800
        assert f.profit_margin == pytest.approx(20.0)     # 200/1000
        assert f.return_on_equity == pytest.approx(10.0)  # 200/2000
        assert f.as_of == "2024-12-31"

    def test_ignores_non_annual_periods(self):
        f = edgar.parse_companyfacts(_facts(), "TEST")
        # the 10-Q quarterly revenue (250) must not become the annual figure
        assert f.revenue == 1000


@pytest.mark.live
class TestEdgarLive:
    def test_get_fundamentals_live(self):
        f = edgar.get_fundamentals("AAPL")
        assert f and f.revenue and f.revenue > 1e11
        assert f.profit_margin and f.profit_margin > 0


# ── Tiingo ───────────────────────────────────────────────────────────────────
class TestTiingo:
    def test_parse_uses_adjusted_and_sorts(self):
        rows = [
            {"date": "2026-01-05T00:00:00.000Z", "open": 10, "high": 11, "low": 9,
             "close": 10.5, "volume": 100, "adjClose": 21, "adjOpen": 20,
             "adjHigh": 22, "adjLow": 18, "adjVolume": 200},
            {"date": "2026-01-02T00:00:00.000Z", "close": 19, "adjClose": 20},  # earlier date
        ]
        s = tiingo.parse_prices("aapl", rows)
        assert s.symbol == "AAPL" and s.source == "tiingo"
        assert [b.date for b in s.bars] == ["2026-01-02", "2026-01-05"]  # sorted
        assert s.bars[0].close == 20 and s.bars[1].close == 21            # adjusted used
        assert s.bars[1].open == 20 and s.bars[1].volume == 200
        assert s.stats()["total_return"] == pytest.approx((21 - 20) / 20)

    def test_skips_rows_without_close(self):
        s = tiingo.parse_prices("x", [{"date": "2026-01-02"}, {"date": "2026-01-03", "adjClose": 5}])
        assert len(s.bars) == 1 and s.bars[0].close == 5


# ── Service (provider chain + cache, all offline via monkeypatch) ────────────
@pytest.fixture()
def service(cache):
    return MarketData(cache=cache)


class TestService:
    def test_compose_price_ratios(self):
        snap = FundamentalSnapshot(symbol="X", eps=10.0, dividends_per_share=2.0,
                                   shares_outstanding=1000)
        prices = PriceSeries("X", [PriceBar("2026-01-02", 0, 0, 0, 100, 0)], source="t")
        MarketData._compose_price_ratios(snap, prices, None)
        assert snap.price == 100 and snap.pe_ratio == 10.0
        assert snap.dividend_yield == 2.0 and snap.market_cap == 100000

    def test_fundamentals_legacy_fallback(self, service, monkeypatch):
        monkeypatch.setattr(edgar, "get_fundamentals", lambda s: None)
        snap = service.get_fundamentals("AAPL")  # AAPL is in the legacy 20-stock cache
        assert snap and snap.source == "legacy_cache"
        assert snap.sector  # sector filled from the universe map

    def test_prices_provider_chain_then_cache(self, service, monkeypatch):
        monkeypatch.setattr(tiingo, "available", lambda: False)
        monkeypatch.setattr(alphavantage, "fetch_prices",
                            lambda sym, period="1year": PriceSeries(
                                sym.upper(),
                                [PriceBar("2026-01-02", 1, 1, 1, 1, 1),
                                 PriceBar("2026-01-03", 1, 1, 1, 2, 1)], source="alphavantage"))
        s = service.get_prices("ZZZ")
        assert s and s.source == "alphavantage" and len(s.bars) == 2

        def _boom(*a, **k):
            raise RuntimeError("no network")
        monkeypatch.setattr(alphavantage, "fetch_prices", _boom)
        s2 = service.get_prices("ZZZ")          # served from cache, not the failing provider
        assert s2 and len(s2.bars) == 2

    def test_macro_uses_cache_no_refetch(self, service, monkeypatch):
        calls = {"n": 0}

        def fake_fetch(sid):
            calls["n"] += 1
            return MacroSeries(sid, [("2026-01-01", 4.0)], source="FRED")
        monkeypatch.setattr(fred, "fetch_series", fake_fetch)

        ind1 = service.get_macro_indicators()
        n_after_first = calls["n"]
        assert n_after_first == len(fred.SERIES)   # one fetch per series
        ind2 = service.get_macro_indicators()       # second call fully cached
        assert calls["n"] == n_after_first          # no additional network calls
        assert ind1.unemployment == 4.0 and ind2.interest_rate == 4.0
