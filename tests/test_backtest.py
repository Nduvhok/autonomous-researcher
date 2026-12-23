import numpy as np
import pandas as pd
import pytest

from verity import Alpha, BacktestConfig, run_backtest
from verity.backtest import simulate, target_weights
from verity.data import Panel
from verity.metrics import summarize


def panel(rows, cols="AB", **kw):
    return Panel(pd.DataFrame(rows, pd.bdate_range("2020-01-01", periods=len(rows)), list(cols), dtype=float), **kw)


def test_hand_calculated_pnl_with_lag_drift_and_costs():
    p = panel([[100, 100], [100, 100], [110, 100], [110, 90], [121, 90]])
    target = pd.DataFrame(0.5, p.close.index, p.close.columns)
    cfg = BacktestConfig("long_only", rebalance=100, lag=1, cost_bps=10, max_weight=1)
    r = simulate(target, p, cfg)
    # Signal at bar 0, trade at bar 1, first profit at bar 2.
    assert r.turnover.tolist() == [0, 1, 0, 0, 0]
    assert r.net.iloc[1] == pytest.approx(-0.001)
    assert r.gross.iloc[2] == pytest.approx(0.05)
    # Weights drift to 0.55/1.05 and 0.50/1.05 rather than being reset for free.
    assert r.gross.iloc[3] == pytest.approx(-0.1 * 0.5 / 1.05)
    a, b = 0.55, 0.45
    assert r.gross.iloc[4] == pytest.approx(0.1 * a / (a + b))
    # Buy and hold must compound to the exact value of the shares held.
    assert (1 + r.gross).prod() == pytest.approx(0.5 * 1.21 + 0.5 * 0.9)


def test_short_borrow_and_drift():
    p = panel([[100, 100], [100, 100], [110, 100], [121, 100]])
    t = pd.DataFrame([[-0.5, 0.5]] * 4, p.close.index, p.close.columns)
    r = simulate(t, p, BacktestConfig(rebalance=100, lag=0, cost_bps=0, borrow_bps=252, max_weight=1))
    assert r.costs.iloc[1] == pytest.approx(0.5 * 0.0252 / 252)
    assert (1 + r.gross).prod() == pytest.approx(1 - 0.5 * 0.21)


def test_lag_removes_same_bar_foresight(market):
    # Knowing today's return is worth nothing if you can only trade after it.
    same_day = market.returns
    r = run_backtest(same_day, market, BacktestConfig(rebalance=1, lag=0, cost_bps=0))
    foresight = run_backtest(same_day.shift(-1), market, BacktestConfig(rebalance=1, lag=0, cost_bps=0))
    assert summarize(foresight.net)["sharpe"] > 20
    assert abs(summarize(r.net)["sharpe"]) < 5


@pytest.mark.parametrize("construction", ["long_short", "quantile", "long_only", "time_series"])
def test_construction_invariants(construction, market):
    cfg = BacktestConfig(construction, max_weight=0.15)
    w = target_weights(Alpha("rank(-ts_sum(ret, 5))").evaluate(market), market, cfg).iloc[80:]
    assert (w.abs().sum(axis=1) <= 1 + 1e-9).all()
    assert (w.abs() <= 0.15 + 1e-9).all().all()
    if construction in ("long_short", "quantile"):
        assert w.sum(axis=1).abs().max() < 1e-9
    if construction == "long_only":
        assert (w >= 0).all().all() and ((w > 0).sum(axis=1) == 4).all()
    if construction == "quantile":
        assert ((w > 0).sum(axis=1) == 4).all() and ((w < 0).sum(axis=1) == 4).all()


def test_constant_signal_takes_no_position(market):
    flat = market.close * 0 + 1
    for c in ("long_short", "quantile", "long_only"):
        assert target_weights(flat, market, BacktestConfig(c)).abs().to_numpy().sum() == 0


def test_cannot_trade_without_a_price():
    p = panel([[100, 100], [np.nan, 100], [np.nan, 100], [50, 100]])
    t = pd.DataFrame([[1.0, 0.0]] * 4, p.close.index, p.close.columns)
    r = simulate(t, p, BacktestConfig("long_only", rebalance=1, lag=1, cost_bps=10, max_weight=1))
    assert r.weights["A"].tolist() == [0, 0, 0, 1]


def test_costs_only_hurt_and_impact_grows_with_size(market):
    s = Alpha("rank(-ts_sum(ret, 5))").evaluate(market)
    total = [run_backtest(s, market, BacktestConfig(cost_bps=c, capital=k)).net.sum()
             for c, k in ((0, 0), (5, 0), (5, 1e7), (5, 1e9))]
    assert total == sorted(total, reverse=True) and len(set(total)) == 4


@pytest.mark.parametrize("bad", [{"lag": -1}, {"rebalance": 0}, {"cost_bps": -1}, {"construction": "x"},
                                 {"quantile": 0.9}, {"max_weight": 0}])
def test_config_validation(bad):
    with pytest.raises(ValueError):
        BacktestConfig(**bad)
