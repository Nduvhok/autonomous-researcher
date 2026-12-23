"""Covariance estimation, volatility models, Value-at-Risk and its validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, signal, stats


def ledoit_wolf(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Shrink the sample covariance toward a scaled identity. Returns (cov, intensity)."""
    X = np.asarray(X, dtype=float)
    T, N = X.shape
    X = X - X.mean(axis=0)
    S = X.T @ X / T
    mu = np.trace(S) / N
    d2 = ((S - mu * np.eye(N)) ** 2).sum() / N
    b2 = min((((X**2).T @ (X**2)).sum() / T - (S**2).sum()) / (T * N), d2)
    k = float(b2 / d2) if d2 > 0 else 0.0
    return k * mu * np.eye(N) + (1 - k) * S, k


def ewma_volatility(r: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """One-step-ahead volatility: element t uses returns before t only."""
    r = np.asarray(r, dtype=float)
    seed = float(np.mean(r[:21] ** 2)) if len(r) else 0.0
    h = signal.lfilter([1 - lam], [1, -lam], r**2, zi=[lam * seed])[0]
    return np.sqrt(np.concatenate([[seed], h[:-1]]))


def fit_garch(r: np.ndarray) -> dict:
    """GARCH(1,1) by Gaussian quasi-maximum likelihood with variance targeting."""
    x = np.asarray(r, dtype=float)
    x = x - x.mean()
    var = x.var()
    if len(x) < 250 or var < 1e-14:
        raise ValueError("GARCH needs at least 250 returns with non-zero variance.")

    def filtered(a: float, b: float) -> np.ndarray:
        shock = np.concatenate([[var], x**2])
        h = signal.lfilter([1], [1, -b], var * (1 - a - b) + a * shock, zi=[b * var])[0]
        return h  # length n+1; the last element is the forecast

    def nll(p: np.ndarray) -> float:
        a, b = p
        if a < 0 or b < 0 or a + b >= 0.9999:
            return 1e10
        h = np.maximum(filtered(a, b)[:-1], 1e-16)
        return 0.5 * float(np.sum(np.log(h) + x**2 / h))

    best = min((optimize.minimize(nll, s, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6})
                for s in ([0.05, 0.90], [0.10, 0.80], [0.03, 0.96])), key=lambda o: o.fun)
    a, b = map(float, best.x)
    h = filtered(a, b)
    return {"alpha": a, "beta": b, "omega": float(var * (1 - a - b)), "persistence": a + b,
            "volatility": np.sqrt(h[:-1]), "forecast": float(np.sqrt(h[-1])), "log_likelihood": -float(best.fun)}


def value_at_risk(r: np.ndarray, level: float = 0.99) -> dict:
    """One-period VaR and expected shortfall as positive losses, by several models."""
    r = np.asarray(r, dtype=float)
    if len(r) < 100:
        raise ValueError("VaR needs at least 100 returns.")
    p = 1 - level
    mu, sd = r.mean(), r.std(ddof=1)
    z = stats.norm.ppf(p)
    out: dict[str, dict] = {}

    def empirical(x: np.ndarray, scale: float = 1.0) -> dict:
        q = np.quantile(x, p)
        return {"var": float(-q * scale), "es": float(-x[x <= q].mean() * scale)}

    out["historical"] = empirical(r)
    out["gaussian"] = {"var": float(-(mu + z * sd)), "es": float(-mu + sd * stats.norm.pdf(z) / p)}
    s, k = stats.skew(r), stats.kurtosis(r)
    zcf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    out["cornish_fisher"] = {"var": float(-(mu + zcf * sd)), "es": None}
    if len(r) >= 250 and sd > 1e-7:
        g = fit_garch(r)
        out["garch_filtered"] = empirical((r - mu) / g["volatility"], g["forecast"])
    return out


def _lr(p: float, hits: int, n: int) -> float:
    """Bernoulli log-likelihood with 0*log(0) = 0."""
    return float(stats.binom.logpmf(hits, n, p) - stats.binom.logpmf(hits, n, 0.5))


def backtest_var(r: pd.Series, level: float = 0.99, window: int = 250) -> dict:
    """Replay daily VaR forecasts and test whether breaches had the promised frequency and independence."""
    x = r.to_numpy(dtype=float)
    n = len(x) - window
    if n < 100:
        raise ValueError("Not enough history to validate VaR.")
    p = 1 - level
    past = np.lib.stride_tricks.sliding_window_view(x, window)[:-1]
    sig = np.maximum(ewma_volatility(x), 1e-9)
    z_past = np.lib.stride_tricks.sliding_window_view(x / sig, window)[:-1]
    forecasts = {
        "historical": -np.quantile(past, p, axis=1),
        "gaussian": -(past.mean(axis=1) + stats.norm.ppf(p) * past.std(axis=1, ddof=1)),
        "ewma_filtered": -np.quantile(z_past, p, axis=1) * sig[window:],
    }
    actual = x[window:]
    out = {}
    for name, var in forecasts.items():
        hit = actual < -var
        k = int(hit.sum())
        kupiec = 1 - stats.chi2.cdf(max(-2 * (_lr(p, k, n) - _lr(k / n, k, n)), 0), 1)
        a, b = hit[:-1], hit[1:]
        n01, n11 = int((~a & b).sum()), int((a & b).sum())
        n0, n1 = int((~a).sum()), int(a.sum())
        pool = (n01 + n11) / (n - 1)
        ind = 1.0
        if n1 and k:
            ll1 = _lr(n01 / n0, n01, n0) + _lr(n11 / n1, n11, n1)
            ll0 = _lr(pool, n01, n0) + _lr(pool, n11, n1)
            ind = float(1 - stats.chi2.cdf(max(-2 * (ll0 - ll1), 0), 1))
        out[name] = {"breaches": k, "expected": n * p, "breach_rate": k / n, "kupiec_p": float(kupiec),
                     "independence_p": ind, "adequate": bool(kupiec > 0.05 and ind > 0.05)}
    return {"level": level, "observations": n, "models": out}


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of portfolio variance from each position (sums to 1)."""
    w = np.asarray(w, dtype=float)
    total = float(w @ cov @ w)
    return w * (cov @ w) / total if total > 0 else np.zeros_like(w)


def independent_bets(w: np.ndarray, cov: np.ndarray) -> float:
    """Squared diversification ratio (Choueifaty): how many uncorrelated bets the book amounts to."""
    w = np.asarray(w, dtype=float)
    var = float(w @ cov @ w)
    return float((np.abs(w) @ np.sqrt(np.diag(cov))) ** 2 / var) if var > 0 else 0.0


def stress_test(w: pd.Series, returns: pd.DataFrame, horizon: int = 5, top: int = 5) -> list[dict]:
    """What today's portfolio would have lost in its worst historical episodes (non-overlapping)."""
    daily = returns[w.index].fillna(0.0)
    window = (1 + daily).rolling(horizon).apply(np.prod, raw=True) - 1
    pnl = (window @ w).dropna()
    out: list[dict] = []
    pos = {d: i for i, d in enumerate(returns.index)}
    taken: list[int] = []
    for date, loss in pnl.sort_values().items():
        i = pos[date]
        if all(abs(i - j) >= horizon for j in taken):
            taken.append(i)
            out.append({"start": str(returns.index[i - horizon + 1].date()), "end": str(date.date()), "loss": float(loss)})
        if len(out) == top:
            break
    return out
