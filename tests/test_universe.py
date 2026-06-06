"""Tests for the point-in-time, survivorship-bias-free universe."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marketdata.universe import HistoricalUniverse, load  # noqa: E402

_CSV = (
    "date,tickers\n"
    '2000-01-01,"AAA,BBB,CCC"\n'
    '2005-06-01,"AAA,CCC,DDD"\n'
    '2010-01-01,"AAA,DDD,EEE"\n'
)


class TestHistoricalUniverse:
    def setup_method(self):
        self.u = HistoricalUniverse.from_csv_text(_CSV)

    def test_members_point_in_time(self):
        assert self.u.members_as_of("2000-01-01") == {"AAA", "BBB", "CCC"}
        assert self.u.members_as_of("2003-01-01") == {"AAA", "BBB", "CCC"}  # latest <= date
        assert self.u.members_as_of("2005-06-01") == {"AAA", "CCC", "DDD"}
        assert self.u.members_as_of("2012-12-31") == {"AAA", "DDD", "EEE"}

    def test_before_first_snapshot_is_empty(self):
        assert self.u.members_as_of("1999-01-01") == set()

    def test_default_is_latest(self):
        assert self.u.members_as_of() == {"AAA", "DDD", "EEE"}
        assert self.u.current() == {"AAA", "DDD", "EEE"}

    def test_was_member_handles_delisted(self):
        assert self.u.was_member("BBB", "2003-01-01") is True
        assert self.u.was_member("BBB", "2010-01-01") is False  # BBB dropped out

    def test_all_tickers_includes_delisted(self):
        # union across history → survivorship-aware candidate pool
        assert self.u.all_tickers() == {"AAA", "BBB", "CCC", "DDD", "EEE"}
        assert "BBB" not in self.u.current()  # but not in today's index

    def test_date_range(self):
        assert self.u.date_range == ("2000-01-01", "2010-01-01")


@pytest.mark.live
class TestUniverseLive:
    def test_load_real_history(self, tmp_path):
        u = load(refresh=True, cache_file=str(tmp_path / "sp500.csv"))
        assert len(u.current()) > 400          # ~500 names today
        assert len(u.all_tickers()) > len(u.current())  # includes delisted over time
        start, end = u.date_range
        assert start < end
