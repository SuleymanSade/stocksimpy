"""Tests for StockData.from_baostock (offline, using a fake baostock module)."""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from stocksimpy.core.backtester import Backtester
from stocksimpy.core.stock_data import StockData


class FakeResultSet:
    def __init__(self, rows=None, error_code="0", error_msg="success"):
        self._rows = rows or []
        self.error_code = error_code
        self.error_msg = error_msg
        self._index = -1

    def next(self):
        self._index += 1
        return self._index < len(self._rows)

    def get_row_data(self):
        return list(self._rows[self._index])


class FakeBaoStock:
    """Minimal stand-in for the parts of baostock that from_baostock uses."""

    def __init__(self, datasets, login_error=None, query_error=None):
        self.datasets = datasets
        self.login_error = login_error
        self.query_error = query_error
        self.calls = []
        self.logins = 0
        self.logouts = 0

    def login(self):
        self.logins += 1
        if self.login_error:
            return SimpleNamespace(error_code="1", error_msg=self.login_error)
        return SimpleNamespace(error_code="0", error_msg="success")

    def logout(self):
        self.logouts += 1
        return SimpleNamespace(error_code="0", error_msg="success")

    def query_history_k_data_plus(
        self,
        code,
        fields,
        start_date,
        end_date,
        frequency="d",
        adjustflag="3",
    ):
        self.calls.append(
            {
                "code": code,
                "fields": fields,
                "start_date": start_date,
                "end_date": end_date,
                "frequency": frequency,
                "adjustflag": adjustflag,
            }
        )
        if self.query_error:
            return FakeResultSet(error_code="1", error_msg=self.query_error)
        rows = [
            row
            for row in self.datasets.get(code, [])
            if start_date <= row[0] <= end_date
        ]
        return FakeResultSet(rows)


def make_rows(start: str, days: int, base: float = 100.0, skip=()) -> list[list[str]]:
    dates = pd.bdate_range(start, periods=days)
    rows = []
    for offset, ts in enumerate(dates):
        if offset in skip:
            continue
        price = base + offset
        rows.append(
            [
                ts.strftime("%Y-%m-%d"),
                f"{price:.4f}",
                f"{price * 1.01:.4f}",
                f"{price * 0.99:.4f}",
                f"{price + 0.5:.4f}",
                f"{1_000_000 + offset}",
            ]
        )
    return rows


@pytest.fixture
def fake_bs(monkeypatch):
    datasets = {
        "sz.002384": make_rows("2024-01-02", 12, base=100.0),
        "sh.600519": make_rows("2024-01-02", 12, base=500.0, skip={3}),
    }
    fake = FakeBaoStock(datasets)
    monkeypatch.setitem(sys.modules, "baostock", fake)
    return fake


@pytest.mark.parametrize(
    "ticker, bs_code, symbol",
    [
        ("002384", "sz.002384", "002384.SZ"),
        ("002384.SZ", "sz.002384", "002384.SZ"),
        ("sz.002384", "sz.002384", "002384.SZ"),
        ("600519", "sh.600519", "600519.SH"),
        ("600519.SH", "sh.600519", "600519.SH"),
        ("600519.SS", "sh.600519", "600519.SH"),
        ("sh.600519", "sh.600519", "600519.SH"),
        ("510300", "sh.510300", "510300.SH"),
        ("159915", "sz.159915", "159915.SZ"),
        ("830799", "bj.830799", "830799.BJ"),
    ],
)
def test_normalize_a_share_ticker(ticker, bs_code, symbol):
    assert StockData._normalize_a_share_ticker(ticker) == (bs_code, symbol)


@pytest.mark.parametrize(
    "ticker", ["", "   ", "AAPL", "12345", "002384.XX", "abc.def", "000001.HK"]
)
def test_normalize_a_share_ticker_invalid(ticker):
    with pytest.raises(ValueError):
        StockData._normalize_a_share_ticker(ticker)


def test_from_baostock_single_ticker(fake_bs):
    data = StockData.from_baostock("002384", "2024-01-02", "2024-01-15")

    assert list(data.df.columns) == [
        ("Open", "002384.SZ"),
        ("High", "002384.SZ"),
        ("Low", "002384.SZ"),
        ("Close", "002384.SZ"),
        ("Volume", "002384.SZ"),
    ]
    assert isinstance(data.df.index, pd.DatetimeIndex)
    assert len(data.df) == 10  # 12 business days minus the last 2 after Jan 15
    assert data.df[("Close", "002384.SZ")].iloc[0] == pytest.approx(100.5)
    assert pd.api.types.is_numeric_dtype(data.df[("Volume", "002384.SZ")])

    assert len(fake_bs.calls) == 1
    call = fake_bs.calls[0]
    assert call["code"] == "sz.002384"
    assert call["adjustflag"] == "2"  # qfq default
    assert call["frequency"] == "d"
    assert fake_bs.logins == 1 and fake_bs.logouts == 1

    # Directly usable by Backtester with the normalized display symbol
    bt = Backtester("002384.SZ", data, lambda df: "hold")
    bt.run_backtest_fixed()
    assert len(bt.portfolio.value_history) == len(data.df) - 1


@pytest.mark.parametrize(
    "adjust, adjustflag", [("qfq", "2"), ("2", "2"), ("hfq", "1"), ("1", "1"), ("none", "3"), ("3", "3")]
)
def test_adjust_flag_mapping(fake_bs, adjust, adjustflag):
    StockData.from_baostock("002384", "2024-01-02", "2024-01-10", adjust=adjust)
    assert fake_bs.calls[0]["adjustflag"] == adjustflag


def test_frequency_and_invalid_options(fake_bs):
    StockData.from_baostock(
        "002384", "2024-01-02", "2024-01-10", frequency="w"
    )
    assert fake_bs.calls[0]["frequency"] == "w"

    with pytest.raises(ValueError):
        StockData.from_baostock("002384", "2024-01-02", "2024-01-10", frequency="x")
    with pytest.raises(ValueError):
        StockData.from_baostock("002384", "2024-01-02", "2024-01-10", adjust="bad")
    with pytest.raises(ValueError):
        StockData.from_baostock("002384", days_before=-1)


def test_date_forms_and_default_end(fake_bs):
    data_str = StockData.from_baostock("002384", "2024-01-02", "2024-01-15")
    data_date = StockData.from_baostock(
        "002384", date(2024, 1, 2), date(2024, 1, 15)
    )
    pd.testing.assert_frame_equal(data_str.df, data_date.df)
    assert fake_bs.calls[-1]["end_date"] == "2024-01-15"

    # end_date omitted -> today
    data_default_end = StockData.from_baostock("002384", "2024-01-02")
    assert fake_bs.calls[-1]["end_date"] == date.today().isoformat()
    assert len(data_default_end.df) == 12  # all fake rows up to today

    with pytest.raises(ValueError):
        StockData.from_baostock("002384", "2024-02-01", "2024-01-01")
    with pytest.raises(ValueError):
        StockData.from_baostock("002384")


def test_days_before_overrides_dates(monkeypatch):
    today = date.today()
    dates = pd.bdate_range(end=today, periods=15)
    rows = [
        [ts.strftime("%Y-%m-%d"), "10", "11", "9", "10.5", "100"] for ts in dates
    ]
    fake = FakeBaoStock({"sz.002384": rows})
    monkeypatch.setitem(sys.modules, "baostock", fake)

    data = StockData.from_baostock(
        "002384", "2024-01-02", "2024-01-10", days_before=7
    )
    call = fake.calls[-1]
    assert call["start_date"] == (today - timedelta(days=7)).isoformat()
    assert call["end_date"] == today.isoformat()
    assert data.df.index.min() >= pd.Timestamp(today - timedelta(days=7))
    assert data.df.index.max() <= pd.Timestamp(today)


def test_multi_ticker_inner_join_and_backtest(fake_bs):
    data = StockData.from_baostock(["002384", "600519"], "2024-01-02", "2024-01-15")

    assert len(data.df) == 9  # 10 common dates minus one skipped MSFT-like day
    assert ("Close", "002384.SZ") in data.df.columns
    assert ("Close", "600519.SH") in data.df.columns
    assert not data.df.isna().any().any()
    assert [c["code"] for c in fake_bs.calls] == ["sz.002384", "sh.600519"]
    assert fake_bs.logins == 1  # one login for all tickers

    bt = Backtester("600519.SH", data, lambda df: "hold")
    bt.run_backtest_fixed()
    assert len(bt.portfolio.value_history) == len(data.df) - 1


def test_duplicate_tickers_rejected(fake_bs):
    with pytest.raises(ValueError, match="Duplicate"):
        StockData.from_baostock(["002384", "002384.SZ"], "2024-01-02", "2024-01-15")
    with pytest.raises(ValueError):
        StockData.from_baostock([], "2024-01-02", "2024-01-15")


def test_missing_baostock_raises_helpful_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "baostock", None)
    with pytest.raises(ImportError, match="pip install baostock"):
        StockData.from_baostock("002384", "2024-01-02", "2024-01-15")


def test_login_and_query_errors(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "baostock",
        FakeBaoStock({}, login_error="service down"),
    )
    with pytest.raises(RuntimeError, match="login failed: service down"):
        StockData.from_baostock("002384", "2024-01-02", "2024-01-15")

    monkeypatch.setitem(
        sys.modules,
        "baostock",
        FakeBaoStock({}, query_error="invalid code"),
    )
    with pytest.raises(RuntimeError, match="query failed for sz.002384: invalid code"):
        StockData.from_baostock("002384", "2024-01-02", "2024-01-15")


def test_empty_and_dirty_rows(monkeypatch):
    monkeypatch.setitem(sys.modules, "baostock", FakeBaoStock({}))
    with pytest.raises(ValueError, match="no data"):
        StockData.from_baostock("002384", "2024-01-02", "2024-01-15")

    rows = make_rows("2024-01-02", 4)
    rows.append(["2024-01-08", "10", "11", "9", "10.5", ""])  # empty volume
    rows.append(["", "10", "11", "9", "10.5", "100"])  # missing date
    fake = FakeBaoStock({"sz.002384": rows})
    monkeypatch.setitem(sys.modules, "baostock", fake)
    data = StockData.from_baostock("002384", "2024-01-02", "2024-01-08")
    assert len(data.df) == 4
    assert not data.df.isna().any().any()


def test_cache_hit_works_offline(fake_bs, monkeypatch, tmp_path):
    data_first = StockData.from_baostock(
        "002384", "2024-01-02", "2024-01-15", cache_dir=tmp_path
    )
    assert len(fake_bs.calls) == 1
    cache_csv = tmp_path / "002384.SZ_d_qfq.csv"
    assert cache_csv.exists()
    assert (tmp_path / "002384.SZ_d_qfq.meta.json").exists()

    # Second call: baostock import would fail, but cache serves the request
    monkeypatch.setitem(sys.modules, "baostock", None)
    data_cached = StockData.from_baostock(
        ["002384"], "2024-01-02", "2024-01-15", cache_dir=tmp_path
    )
    pd.testing.assert_frame_equal(data_first.df, data_cached.df)

    # Sub-range and alias forms also hit the cache
    sub = StockData.from_baostock(
        "sz.002384", "2024-01-03", "2024-01-09", cache_dir=tmp_path
    )
    assert 0 < len(sub.df) < len(data_first.df)
    assert len(fake_bs.calls) == 1


def test_cache_starts_on_holiday_then_hits_cache(fake_bs, monkeypatch, tmp_path):
    # Data starts 2024-01-02, request starts 2024-01-01 (holiday, no bar)
    first = StockData.from_baostock(
        "002384", "2024-01-01", "2024-01-15", cache_dir=tmp_path
    )
    assert first.df.index.min() == pd.Timestamp("2024-01-02")

    monkeypatch.setitem(sys.modules, "baostock", None)
    second = StockData.from_baostock(
        "002384", "2024-01-01", "2024-01-15", cache_dir=tmp_path
    )
    pd.testing.assert_frame_equal(first.df, second.df)


def test_cache_is_extended_and_merged(fake_bs, tmp_path):
    # Dataset covers 12 business days from 2024-01-02 (through 2024-01-17)
    sub = StockData.from_baostock(
        "002384", "2024-01-08", "2024-01-15", cache_dir=tmp_path
    )
    assert sub.df.index.min() == pd.Timestamp("2024-01-08")
    assert len(fake_bs.calls) == 1

    wider = StockData.from_baostock(
        "002384", "2024-01-02", "2024-01-17", cache_dir=tmp_path
    )
    assert len(fake_bs.calls) == 2
    assert wider.df.index.min() == pd.Timestamp("2024-01-02")
    assert wider.df.index.max() == pd.Timestamp("2024-01-17")

    cached = pd.read_csv(tmp_path / "002384.SZ_d_qfq.csv", parse_dates=["Date"])
    assert cached["Date"].min() == pd.Timestamp("2024-01-02")
    assert cached["Date"].max() == pd.Timestamp("2024-01-17")
    assert len(cached) == len(fake_bs.datasets["sz.002384"])
    assert not cached["Date"].duplicated().any()


def test_no_cache_files_written_by_default(fake_bs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    StockData.from_baostock("002384", "2024-01-02", "2024-01-15")
    assert list(tmp_path.iterdir()) == []
