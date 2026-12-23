"""Long-only allocators that need no return forecasts, plus a costed walk-forward comparison."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from .backtest import BacktestConfig, BacktestResult, simulate
from .data import Panel
from .risk import ledoit_wolf


def equal_weight(cov: np.ndarray, cap: float = 1.0) -> np.ndarray:
    return np.full(len(cov), 1 / len(cov))


def inverse_volatility(cov: np.ndarray, cap: float = 1.0) -> np.ndarray:
    w = 1 / np.sqrt(np.diag(cov))
    return cap_weights(w / w.sum(), cap)


def cap_weights(w: np.ndarray, cap: float) -> np.ndarray:
    """Clip at ``cap`` and hand the excess to uncapped names, keeping the sum at 1."""
    if cap * len(w) < 1 - 1e-9:
        raise ValueError(f"A cap of {cap:.1%} cannot reach 100% with {len(w)} assets.")
    w = w.copy()
    fixed = np.zeros(len(w), dtype=bool)
    while (w > cap + 1e-12).any():
        fixed |= w >= cap - 1e-12
        w[fixed] = cap
        free = ~fixed
        rest = 1 - cap * fixed.sum()
        if not free.any():
            break
        base = w[free].sum()
        w[free] = w[free] / base * rest if base > 0 else rest / free.sum()
    return w


def _solve(fun: Callable, jac: Callable, n: int, cap: float) -> np.ndarray:
    if cap * n < 1 - 1e-9:
        raise ValueError(f"A cap of {cap:.1%} cannot reach 100% with {n} assets.")
    res = optimize.minimize(fun, np.full(n, 1 / n), jac=jac, method="SLSQP", bounds=[(0, cap)] * n,
                            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
                            options={"maxiter": 500, "ftol": 1e-12})
    if not np.isfinite(res.x).all():
        raise RuntimeError(f"Optimiser failed: {res.message}")
    w = np.clip(res.x, 0, cap)
    return w / w.sum()


def minimum_variance(cov: np.ndarray, cap: float = 1.0) -> np.ndarray:
    C = cov / np.mean(np.diag(cov))
    return _solve(lambda w: float(w @ C @ w), lambda w: 2 * C @ w, len(C), cap)


def maximum_diversification(cov: np.ndarray, cap: float = 1.0) -> np.ndarray:
    C = cov / np.mean(np.diag(cov))
    s = np.sqrt(np.diag(C))

    def fun(w: np.ndarray) -> float:
        return -float(w @ s / np.sqrt(w @ C @ w))

    def jac(w: np.ndarray) -> np.ndarray:
        v = np.sqrt(w @ C @ w)
        return -(s / v - (w @ s) * (C @ w) / v**3)

    return _solve(fun, jac, len(C), cap)


def risk_parity(cov: np.ndarray, cap: float = 1.0) -> np.ndarray:
    """Equal risk contribution, by cyclical coordinate descent on the convex form."""
    C = cov / np.mean(np.diag(cov))
    n = len(C)
    x = 1 / np.sqrt(np.diag(C))
    x /= np.sqrt(x @ C @ x)
    for _ in range(500):
        old = x.copy()
        for i in range(n):
            a = C[i] @ x - C[i, i] * x[i]
            x[i] = (-a + np.sqrt(a * a + 4 * C[i, i] / n)) / (2 * C[i, i])
        if np.abs(x - old).max() < 1e-10:
            break
    return cap_weights(x / x.sum(), cap)


def hierarchical_risk_parity(cov: np.ndarray, cap: float = 1.0) -> np.ndarray:
    """Lopez de Prado (2016): cluster by correlation, then split risk down the tree."""
    n = len(cov)
    if n < 3:
        return inverse_volatility(cov, cap)
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1, 1)
    dist = np.sqrt(np.maximum((1 - corr) / 2, 0))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), "single"))
    w = np.ones(n)

    def cluster_var(ix: np.ndarray) -> float:
        sub = cov[np.ix_(ix, ix)]
        iv = 1 / np.diag(sub)
        iv /= iv.sum()
        return float(iv @ sub @ iv)

    stack = [order]
    while stack:
        ix = stack.pop()
        if len(ix) < 2:
            continue
        a, b = ix[: len(ix) // 2], ix[len(ix) // 2:]
        va, vb = cluster_var(a), cluster_var(b)
        w[a] *= vb / (va + vb)
        w[b] *= va / (va + vb)
        stack += [a, b]
    return cap_weights(w / w.sum(), cap)


ALLOCATORS: dict[str, Callable[..., np.ndarray]] = {
    "equal_weight": equal_weight,
    "inverse_volatility": inverse_volatility,
    "minimum_variance": minimum_variance,
    "maximum_diversification": maximum_diversification,
    "risk_parity": risk_parity,
    "hierarchical_risk_parity": hierarchical_risk_parity,
}


def allocate(returns: pd.DataFrame, method: str, cap: float = 1.0) -> pd.Series:
    """Weights from a window of returns. Assets with missing data in the window get zero."""
    if method not in ALLOCATORS:
        raise ValueError(f"method must be one of {', '.join(ALLOCATORS)}")
    good = returns.columns[returns.notna().all() & (returns.std() > 1e-10)]
    if len(good) < 2:
        raise ValueError("Need at least two assets with complete, moving prices.")
    cov, _ = ledoit_wolf(returns[good].to_numpy())
    return pd.Series(ALLOCATORS[method](cov, cap), good).reindex(returns.columns).fillna(0.0)


def walk_forward(panel: Panel, method: str, lookback: int = 252, rebalance: int = 21, cap: float = 1.0,
                 cost_bps: float = 5.0) -> BacktestResult:
    """Re-estimate on trailing data only, trade one bar later, pay costs."""
    if len(panel) < lookback + 2 * rebalance:
        raise ValueError(f"Need more than {lookback + 2 * rebalance} observations.")
    r = panel.returns
    targets = pd.DataFrame(0.0, panel.close.index, panel.close.columns)
    trades = np.zeros(len(panel), dtype=bool)
    for t in range(lookback, len(panel) - 1, rebalance):
        targets.iloc[t] = allocate(r.iloc[t - lookback + 1: t + 1], method, cap)
        trades[t + 1] = True
    cfg = BacktestConfig(construction="long_only", lag=1, cost_bps=cost_bps, max_weight=1.0)
    return simulate(targets, panel, cfg, trades)
