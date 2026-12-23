import numpy as np
import pandas as pd
import pytest

from verity import inference as inf
from verity import portfolio as pf
from verity import risk
from verity.metrics import alpha_beta, drawdown, newey_west_tstat, summarize


def test_deflated_sharpe_matches_the_published_example():
    # Bailey & Lopez de Prado (2014): SR 2.5 annual, 5 years daily, skew -3, kurtosis 10,
    # 100 trials with annual Sharpe variance 1/2 gives a 0.1132 hurdle and DSR of 0.9004.
    hurdle = inf.expected_max_sharpe(100, np.sqrt(0.5 / 250))
    assert hurdle == pytest.approx(0.1132, abs=2e-4)
    assert inf.psr_from_moments(2.5 / np.sqrt(250), 1250, -3, 10, hurdle) == pytest.approx(0.9004, abs=2e-3)


def test_expected_max_sharpe_matches_simulation():
    best = np.random.default_rng(0).standard_normal((20_000, 50)).max(axis=1).mean()
    assert inf.expected_max_sharpe(50, 1.0) == pytest.approx(best, rel=0.02)


def test_deflated_sharpe_controls_false_discoveries():
    rng = np.random.default_rng(1)
    hits = naive = 0
    for _ in range(300):
        X = rng.standard_normal((500, 40)) * 0.01
        sr = X.mean(axis=0) / X.std(axis=0, ddof=1)
        best = X[:, sr.argmax()]
        hits += inf.deflated_sharpe(best, sr)["dsr"] > 0.95
        naive += inf.probabilistic_sharpe(best) > 0.95
    assert hits / 300 < 0.05 and naive / 300 > 0.8


def test_pbo_separates_noise_from_skill():
    rng = np.random.default_rng(2)
    noise = [inf.pbo(rng.standard_normal((600, 20)))["pbo"] for _ in range(25)]
    assert 0.35 < np.mean(noise) < 0.65
    X = rng.standard_normal((600, 20))
    X[:, 7] += 0.25
    assert inf.pbo(X)["pbo"] < 0.02


def test_pbo_block_arithmetic_matches_direct_computation():
    X = np.random.default_rng(3).standard_normal((80, 5)) + 0.05
    got = inf.pbo(X, n_blocks=4)
    inside = X[:40]  # the first combination is blocks (0, 1)
    assert got["n_splits"] == 6
    assert got["is_sharpe"][0] == pytest.approx((inside.mean(0) / inside.std(0, ddof=1)).max())


def test_spa_has_correct_size_and_power():
    rng = np.random.default_rng(4)
    p = [inf.spa_test(rng.standard_normal((300, 10)), 300, seed=i)["p_value"] for i in range(200)]
    assert np.mean(np.array(p) < 0.05) < 0.11
    X = rng.standard_normal((300, 10))
    X[:, 0] += 0.3
    assert inf.spa_test(X, 500)["p_value"] < 0.01
    assert inf.spa_test(X - 1, 100)["p_value"] == 1.0


def test_stationary_bootstrap_block_length():
    idx = inf.stationary_bootstrap(1000, 50, 10, np.random.default_rng(0))
    jumps = (np.diff(idx, axis=1) % 1000 != 1).mean()
    assert idx.min() >= 0 and idx.max() < 1000 and jumps == pytest.approx(0.1, abs=0.01)


def test_bootstrap_interval_coverage():
    rng = np.random.default_rng(5)
    true = 0.05
    inside = [r["low"] <= true <= r["high"] for r in
              (inf.sharpe_interval(rng.standard_normal(500) + true, 1, n_boot=300, seed=i) for i in range(200))]
    assert 0.88 < np.mean(inside) <= 0.99


def test_min_track_record_is_consistent_with_psr():
    x = np.random.default_rng(6).standard_normal(400) * 0.01 + 0.001
    n = inf.min_track_record(x)
    sr = x.mean() / x.std(ddof=1)
    assert inf.psr_from_moments(sr, n, *inf._moments(x)) == pytest.approx(0.95, abs=1e-6)
    assert inf.min_track_record(-np.abs(x)) is None


def test_effective_trials_counts_ideas_not_copies():
    rng = np.random.default_rng(7)
    base = rng.standard_normal((500, 3))
    X = np.hstack([base + 0.1 * rng.standard_normal((500, 3)) for _ in range(5)])
    assert inf.effective_trials(X) == 3


def test_benjamini_hochberg():
    p = np.array([0.001, 0.8, 0.012, 0.03, 0.5])
    assert inf.benjamini_hochberg(p, 0.05).tolist() == [True, False, True, True, False]


def test_newey_west_reduces_to_ols_and_penalises_autocorrelation():
    x = np.random.default_rng(8).standard_normal(2000) + 0.1
    assert newey_west_tstat(x, 0) == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(2000), rel=1e-6)
    smooth = np.convolve(x, np.ones(10) / 10, "valid")
    assert newey_west_tstat(smooth, 20) < 0.6 * newey_west_tstat(smooth, 0)


def test_alpha_beta_recovers_truth():
    rng = np.random.default_rng(9)
    m = pd.Series(rng.standard_normal(5000) * 0.01)
    out = alpha_beta(0.0004 + 1.3 * m + rng.standard_normal(5000) * 0.002, m)
    assert out["beta"] == pytest.approx(1.3, abs=0.01) and out["alpha_annual"] == pytest.approx(0.1, abs=0.03)


def test_summary_on_known_path():
    r = pd.Series([0.1, -0.5, 0.2])
    assert drawdown(r).min() == pytest.approx(-0.5)
    assert drawdown(pd.Series([-0.1, 0.05])).iloc[0] == pytest.approx(-0.1)  # loss from the first day counts
    s = summarize(r)
    assert s["total_return"] == pytest.approx(1.1 * 0.5 * 1.2 - 1) and s["longest_drawdown"] == 2


def test_ledoit_wolf_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.covariance")
    X = np.random.default_rng(10).standard_normal((60, 25)) @ np.diag(np.linspace(0.5, 2, 25))
    cov, k = risk.ledoit_wolf(X)
    want, k2 = sk.ledoit_wolf(X)
    assert k == pytest.approx(k2) and np.allclose(cov, want)


def test_garch_recovers_parameters():
    rng = np.random.default_rng(11)
    a, b, w = 0.08, 0.90, 2e-6
    h, r = w / (1 - a - b), np.zeros(8000)
    for t in range(8000):
        r[t] = np.sqrt(h) * rng.standard_normal()
        h = w + a * r[t] ** 2 + b * h
    g = risk.fit_garch(r)
    assert g["alpha"] == pytest.approx(a, abs=0.02) and g["beta"] == pytest.approx(b, abs=0.03)
    assert g["forecast"] == pytest.approx(np.sqrt(h), rel=0.05)


def test_ewma_forecast_uses_only_the_past():
    r = np.random.default_rng(12).standard_normal(300)
    r2 = r.copy()
    r2[200] = 50
    a, b = risk.ewma_volatility(r), risk.ewma_volatility(r2)
    assert np.array_equal(a[:201], b[:201]) and b[201] > a[201]
    assert a[100] ** 2 == pytest.approx(0.94 * a[99] ** 2 + 0.06 * r[99] ** 2)


def test_var_on_gaussian_data_and_its_validation():
    x = np.random.default_rng(13).standard_normal(4000) * 0.01
    v = risk.value_at_risk(x, 0.99)
    for m in v.values():
        assert m["var"] == pytest.approx(0.0233, rel=0.1)
    assert v["gaussian"]["es"] == pytest.approx(0.02665, rel=0.06)
    s = pd.Series(x)
    assert risk.backtest_var(s)["models"]["gaussian"]["adequate"]
    s.iloc[2000:] *= 3  # volatility regime change
    bt = risk.backtest_var(s)["models"]
    assert bt["gaussian"]["kupiec_p"] < 0.05 and bt["ewma_filtered"]["kupiec_p"] > bt["gaussian"]["kupiec_p"]


def test_stress_episodes_do_not_overlap():
    idx = pd.bdate_range("2020", periods=200)
    r = pd.DataFrame(0.001, idx, ["A"])
    r.iloc[50] = -0.2
    r.iloc[120] = -0.1
    out = risk.stress_test(pd.Series({"A": 1.0}), r, top=2)
    assert out[0]["loss"] < -0.19 and -0.11 < out[1]["loss"] < -0.09


@pytest.fixture(scope="module")
def cov():
    A = np.random.default_rng(14).standard_normal((500, 8)) @ np.random.default_rng(15).standard_normal((8, 8))
    return np.cov(A, rowvar=False) * 1e-4


@pytest.mark.parametrize("name", pf.ALLOCATORS)
@pytest.mark.parametrize("cap", [1.0, 0.2])
def test_allocators_are_valid_portfolios(name, cap, cov):
    w = pf.ALLOCATORS[name](cov, cap)
    assert w.sum() == pytest.approx(1) and (w >= -1e-9).all() and (w <= cap + 1e-6).all()


def test_allocator_optimality(cov):
    rng = np.random.default_rng(16)
    others = rng.dirichlet(np.ones(8), 3000)
    var = lambda w: w @ cov @ w
    div = lambda w: w @ np.sqrt(np.diag(cov)) / np.sqrt(var(w))
    assert var(pf.minimum_variance(cov)) <= min(map(var, others)) + 1e-12
    assert div(pf.maximum_diversification(cov)) >= max(map(div, others)) - 1e-9
    assert np.allclose(risk.risk_contributions(pf.risk_parity(cov), cov), 1 / 8, atol=1e-6)


def test_infeasible_cap_is_rejected(cov):
    with pytest.raises(ValueError):
        pf.minimum_variance(cov, 0.05)


def test_walk_forward_never_uses_the_future(market):
    a = pf.walk_forward(market, "risk_parity", 126)
    b = pf.walk_forward(market.slice(0, 900), "risk_parity", 126)
    pd.testing.assert_series_equal(a.net.iloc[:899], b.net.iloc[:899], check_freq=False)


def test_independent_bets():
    same = np.full((10, 10), 1.0)
    assert risk.independent_bets(np.full(10, 0.1), same) == pytest.approx(1)
    assert risk.independent_bets(np.full(10, 0.1), np.eye(10)) == pytest.approx(10)
