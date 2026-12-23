import numpy as np
import pandas as pd
import pytest

from verity import Alpha, AlphaError, DataError, audit, load_csv, synthetic_market
from verity.alpha import OPERATORS
from verity.data import Panel
from verity.gauntlet import check_causality

ARGS = {"x": "ret", "w": "7", "c": "0.01"}


@pytest.mark.parametrize("name", OPERATORS)
def test_every_operator_is_causal(name, market):
    sig = OPERATORS[name][1]
    alpha = Alpha(f"{name}({', '.join('volume' if i and k == 'x' else ARGS[k] for i, k in enumerate(sig))})")
    assert check_causality(alpha.evaluate, market)["causal"]
    assert np.isfinite(alpha.evaluate(market).to_numpy()).any()


@pytest.mark.parametrize("leak", [
    lambda p: p.returns.shift(-1),
    lambda p: (p.close - p.close.mean()) / p.close.std(),   # full-sample normalisation
    lambda p: p.returns.rolling(5, center=True).mean(),
    lambda p: p.close.bfill() / p.close.iloc[-1],
])
def test_leaky_python_signals_are_caught(leak, market):
    assert not check_causality(leak, market)["causal"]


@pytest.mark.parametrize("bad", [
    "", "1 + 2", "__import__('os').system('x')", "ret.__class__", "delay(ret, -1)", "delay(ret, 0)", "delay(ret, 2.0)",
    "delay(ret, True)", "delay(ret, close)", "ts_mean(ret, 9999)", "foo(ret)", "close[0]", "lambda: ret", "ret if ret else ret",
    "rank(ret, 2)", "rank(x=ret)", "ret ** close", "ret ** 99", "a", "ret; ret", "1 < ret < 2", "ret @ ret", "ret and close",
    "'ret'", "ret + 1e99", "(" * 300 + "ret" + ")" * 300, "+".join(["ret"] * 400), "[ret for i in close]", "\x00",
])
def test_language_rejects(bad):
    with pytest.raises(AlphaError):
        Alpha(bad)


def test_values_match_pandas(market):
    c = market.close
    got = Alpha("ts_mean(close, 5) / delay(close, 3) - 1").evaluate(market)
    pd.testing.assert_frame_equal(got, c.rolling(5).mean() / c.shift(3) - 1)
    corr = Alpha("ts_corr(ret, volume, 30)").evaluate(market)
    want = market.returns.rolling(30).corr(market.volume)
    np.testing.assert_allclose(corr.to_numpy()[60:], want.to_numpy()[60:], atol=1e-6)


def test_perturb_always_moves_windows():
    assert Alpha("ts_mean(ret, 10)").perturb(1.5).windows == [15]
    assert Alpha("ts_mean(ret, 2)").perturb(1.1).windows == [3]
    assert Alpha("delay(ret, 1)").perturb(0.5).windows == [1]


def test_missing_field_is_explained(market):
    with pytest.raises(AlphaError, match="high"):
        Alpha("rank(high)").evaluate(market)


DATES = pd.bdate_range("2020-01-01", periods=30)


def test_csv_wide_and_long_agree():
    rng = np.random.default_rng(0)
    wide = pd.DataFrame(100 + rng.random((30, 2)), DATES, ["AAA", "BBB"])
    a = load_csv(wide.iloc[::-1].to_csv(index_label="Date"))  # unsorted input
    long = wide.rename_axis("date").reset_index().melt("date", var_name="Symbol", value_name="Close")
    b = load_csv(long.to_csv(index=False))
    pd.testing.assert_frame_equal(a.close, b.close, check_freq=False)
    assert a.fingerprint() == b.fingerprint()


def test_csv_adjusted_close_rescales_range():
    df = pd.DataFrame({"date": DATES, "symbol": "A", "high": 12.0, "close": 10.0, "adj close": 5.0})
    p = load_csv(df.to_csv(index=False))
    assert p.close.iloc[0, 0] == 5 and p.high.iloc[0, 0] == 6


@pytest.mark.parametrize("text", ["date,A\nnope,1\n", "x\n1\n", "date,A\n2020-01-01,-5\n2020-01-02,1\n",
                                  "date,A\n2020-01-01,1\n2020-01-01,2\n", "date,symbol,close\n2020-01-01,A,1\n2020-01-01,A,2\n"])
def test_bad_csv_is_rejected(text):
    with pytest.raises(DataError):
        load_csv(text)


def test_calendar_detection():
    f = lambda idx: Panel(pd.DataFrame(1.0, idx, ["A"])).periods_per_year
    assert f(DATES) == 252
    assert f(pd.date_range("2020", periods=60)) == 365
    assert f(pd.date_range("2020", periods=60, freq="W")) == 52
    assert f(pd.date_range("2020", periods=60, freq="MS")) == 12


def test_audit_finds_planted_problems():
    p = synthetic_market(12, 900, seed=1)
    checks = lambda panel: {i["check"] for i in audit(panel)["issues"]}
    c = p.close.copy()
    c.iloc[400:, 0] /= 4
    assert "unadjusted_splits" in checks(Panel(c))
    c = p.close.copy()
    c.iloc[500, 1] *= 3
    assert "bad_ticks" in checks(Panel(c))
    c = p.close.copy()
    c.iloc[300:420, 2] = np.nan
    assert "missing_prices" in checks(Panel(c))
    c = p.close.copy()
    c.iloc[:200, 3] = np.nan  # a late listing is not a data error
    assert "missing_prices" not in checks(Panel(c))
    assert "survivorship" in checks(Panel(p.close))


def test_missing_price_is_not_a_zero_return():
    p = synthetic_market(3, 300)
    c = p.close.copy()
    c.iloc[100, 0] = np.nan
    assert Panel(c).returns.iloc[100:102, 0].isna().all()


def test_yahoo_loader_parses_the_download_shape(monkeypatch):
    import sys
    from types import SimpleNamespace

    from verity import load_yahoo
    cols = pd.MultiIndex.from_product([["Close", "High", "Low", "Open", "Volume"], ["AAA", "GONE"]])
    raw = pd.DataFrame(10.0, DATES, cols)
    raw.loc[:, (slice(None), "GONE")] = np.nan
    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=lambda *a, **k: raw))
    p = load_yahoo(["AAA", "GONE"], "2020-01-01")
    assert p.assets == ["AAA"] and set(p.fields) == {"close", "open", "high", "low", "volume"}


def fake_yahoo(monkeypatch, close, dividends=None, volume=1000.0, adj=None):
    import sys
    from types import SimpleNamespace
    fields = {"Close": close, "Open": close, "High": close, "Low": close,
              "Volume": volume if isinstance(volume, pd.DataFrame) else close * 0 + volume,
              "Dividends": close * 0 if dividends is None else dividends, "Adj Close": close if adj is None else adj}
    raw = pd.concat(fields, axis=1)
    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=lambda *a, **k: raw))


def test_yahoo_loader_applies_dividends_that_yahoo_ignored(monkeypatch):
    from verity import load_yahoo
    close = synthetic_market(2, 300, seed=3).close.set_axis(["MTN.JO", "CLEAN"], axis=1) * 100
    div = close * 0
    close.iloc[150:, 0] *= 0.95
    div.iloc[150, 0] = 0.05 * close.iloc[149, 0]
    fake_yahoo(monkeypatch, close, div)  # its adjusted close equals its raw close: nothing was adjusted
    p = load_yahoo(["MTN.JO", "CLEAN"], "2020-01-01")
    expected = close.iloc[150, 0] / (close.iloc[149, 0] * 0.95) - 1
    assert p.returns.iloc[150, 0] == pytest.approx(expected)
    others = [i for i in range(1, 300) if i != 150]
    np.testing.assert_allclose(p.returns.iloc[others], close.pct_change().iloc[others])
    np.testing.assert_allclose(p.open, p.close)
    assert p.close.iloc[-1, 0] == pytest.approx(close.iloc[-1, 0])
    note = [i["detail"] for i in audit(p)["issues"] if i["check"] == "source"]
    assert len(note) == 1 and "MTN.JO" in note[0] and "CLEAN" not in note[0]


def test_yahoo_loader_repairs_units_and_drops_idle_days(monkeypatch):
    from verity import load_yahoo
    truth = synthetic_market(3, 300, seed=4).close
    close, volume = truth.copy(), truth * 0 + 1000
    close.iloc[100:102, 1] /= 100
    volume.iloc[200] = 0
    fake_yahoo(monkeypatch, close, volume=volume)
    p = load_yahoo(list(close), "2020-01-01")
    np.testing.assert_allclose(p.close, truth.drop(truth.index[200]))
    assert len(p.meta["notes"]) == 2
    close = truth.copy()
    close.iloc[-3:, 1] /= 100  # never recovers, so it is reported rather than guessed at
    fake_yahoo(monkeypatch, close)
    report = audit(load_yahoo(list(close), "2020-01-01"))
    assert not report["ok"] and "unit_errors" in {i["check"] for i in report["issues"]}


def test_audit_flags_unit_errors_and_filled_holidays():
    c = synthetic_market(12, 900, seed=1).close
    checks = lambda close: {i["check"] for i in audit(Panel(close))["issues"]}
    assert not {"unit_errors", "non_trading_days"} & checks(c)
    bad = c.copy()
    bad.iloc[500, 1] /= 100
    bad.iloc[700, 1] *= 3  # must not be hidden by the far larger unit error
    assert {"unit_errors", "bad_ticks"} <= checks(bad)
    flat = c.copy()
    flat.iloc[300] = flat.iloc[299]
    assert "non_trading_days" in checks(flat)
