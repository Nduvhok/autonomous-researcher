"""Performance statistics for a series of periodic simple returns."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


def sharpe(r: np.ndarray, ppy: int = 252) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * np.sqrt(ppy)) if sd > 1e-12 else 0.0


def drawdown(r: pd.Series) -> pd.Series:
    equity = (1 + r).cumprod()
    return equity / np.maximum(equity.cummax(), 1.0) - 1


def trim(r: pd.Series) -> pd.Series:
    """Drop the leading flat stretch while signals warm up; it would dilute volatility."""
    nz = np.flatnonzero(r.to_numpy() != 0)
    return r.iloc[nz[0]:] if len(nz) else r.iloc[:0]


def summarize(r: pd.Series, ppy: int = 252) -> dict:
    r = r.dropna()
    n = len(r)
    if n < 2:
        return {"observations": n}
    x = r.to_numpy()
    growth = float(np.prod(1 + x))
    cagr = growth ** (ppy / n) - 1 if growth > 0 else -1.0
    dd = drawdown(r)
    mdd = float(dd.min())
    downside = float(np.sqrt(np.mean(np.minimum(x, 0) ** 2)))
    q05 = float(np.quantile(x, 0.05))
    active = x[x != 0]
    under = (dd < 0).to_numpy()
    longest = run = 0
    for flag in under:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return {
        "observations": n,
        "total_return": growth - 1,
        "cagr": cagr,
        "volatility": float(x.std(ddof=1) * np.sqrt(ppy)),
        "sharpe": sharpe(x, ppy),
        "sortino": float(x.mean() / downside * np.sqrt(ppy)) if downside > 1e-12 else 0.0,
        "calmar": cagr / -mdd if mdd < 0 else 0.0,
        "max_drawdown": mdd,
        "longest_drawdown": longest,
        "hit_rate": float((active > 0).mean()) if len(active) else 0.0,
        "skew": float(stats.skew(x)) if x.std() > 1e-12 else 0.0,
        "kurtosis": float(stats.kurtosis(x, fisher=False)) if x.std() > 1e-12 else 3.0,
        "var_95": -q05,
        "cvar_95": -float(x[x <= q05].mean()),
    }


def newey_west_tstat(x: np.ndarray, lags: Optional[int] = None) -> float:
    """t-statistic of the mean, robust to autocorrelation and heteroskedasticity."""
    x = np.asarray(x, dtype=float)
    return float(newey_west_ols(x, np.ones((len(x), 1)), lags)[1][0])


def newey_west_ols(y: np.ndarray, X: np.ndarray, lags: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    n, k = X.shape
    if n <= k + 1:
        return np.zeros(k), np.zeros(k)
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    XtX = np.linalg.pinv(X.T @ X)
    b = XtX @ X.T @ y
    u = X * (y - X @ b)[:, None]
    S = u.T @ u
    for lag in range(1, lags + 1):
        g = u[lag:].T @ u[:-lag]
        S += (1 - lag / (lags + 1)) * (g + g.T)
    se = np.sqrt(np.maximum(np.diag(XtX @ S @ XtX) * n / (n - k), 0))
    return b, np.divide(b, se, out=np.zeros(k), where=se > 1e-15)


def alpha_beta(r: pd.Series, benchmark: pd.Series, ppy: int = 252) -> dict:
    """Return left after removing benchmark exposure, with a robust t-statistic."""
    df = pd.concat([r, benchmark], axis=1).dropna()
    y, m = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
    b, t = newey_west_ols(y, np.column_stack([np.ones(len(m)), m]))
    return {"alpha_annual": float(b[0] * ppy), "alpha_tstat": float(t[0]), "beta": float(b[1]),
            "beta_tstat": float(t[1])}
