"""Is it skill or luck? Inference that accounts for how many things were tried.

References
----------
Bailey & Lopez de Prado (2012), The Sharpe Ratio Efficient Frontier.
Bailey & Lopez de Prado (2014), The Deflated Sharpe Ratio.
Bailey, Borwein, Lopez de Prado & Zhu (2017), The Probability of Backtest Overfitting.
Hansen (2005), A Test for Superior Predictive Ability.
Politis & Romano (1994), The Stationary Bootstrap.

All Sharpe ratios in this module are per period unless a name says ``annual``.
"""
from __future__ import annotations

from itertools import combinations
from typing import Optional

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

EULER = 0.5772156649015329


def _sr(x: np.ndarray) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 1e-12 else 0.0


def _moments(x: np.ndarray) -> tuple[float, float]:
    if x.std() < 1e-12:
        return 0.0, 3.0
    return float(stats.skew(x)), float(stats.kurtosis(x, fisher=False))


def _sr_scale(sr: float, skew: float, kurt: float) -> float:
    """sqrt(1 - skew*SR + (kurt-1)/4*SR^2): the non-normality term of the Sharpe standard error."""
    return float(np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-6)))


def psr_from_moments(sr: float, n: int, skew: float, kurt: float, benchmark: float = 0.0) -> float:
    return float(stats.norm.cdf((sr - benchmark) * np.sqrt(n - 1) / _sr_scale(sr, skew, kurt)))


def probabilistic_sharpe(x: np.ndarray, benchmark: float = 0.0) -> float:
    """P(true Sharpe > benchmark), allowing for sample length, skew and fat tails."""
    x = np.asarray(x, dtype=float)
    if len(x) < 10 or x.std() < 1e-12:
        return 0.0
    return psr_from_moments(_sr(x), len(x), *_moments(x), benchmark)


def expected_max_sharpe(n_trials: float, sr_std: float) -> float:
    """Best Sharpe expected from ``n_trials`` strategies that have no skill at all."""
    if n_trials <= 1:
        return 0.0
    return float(sr_std * ((1 - EULER) * stats.norm.ppf(1 - 1 / n_trials)
                           + EULER * stats.norm.ppf(1 - 1 / (n_trials * np.e))))


def effective_trials(returns: np.ndarray, threshold: float = 0.5) -> int:
    """Number of distinct ideas: clusters whose average correlation exceeds ``threshold``."""
    X = returns[:, returns.std(axis=0) > 1e-12]
    if X.shape[1] < 2:
        return X.shape[1]
    c = np.clip(np.corrcoef(X, rowvar=False), -1, 1)
    d = (1 - c + (1 - c).T) / 2
    np.fill_diagonal(d, 0)
    return int(fcluster(linkage(squareform(d, checks=False), "average"), 1 - threshold, "distance").max())


def deflated_sharpe(x: np.ndarray, trial_sharpes: np.ndarray, n_trials: Optional[int] = None) -> dict:
    """Probabilistic Sharpe measured against the best result luck alone would give.

    ``dsr`` uses 1/T, the sampling variance of a skill-less strategy's Sharpe, for
    the spread of trials. ``dsr_published`` uses the empirical variance across
    trials as in the paper. The empirical version misbehaves in automated search:
    near-duplicate trials shrink it toward zero (hurdle vanishes) while costly
    losers inflate it (hurdle becomes unreachable). Both are reported; gates use ``dsr``.
    """
    x = np.asarray(x, dtype=float)
    ts = np.asarray(trial_sharpes, dtype=float)
    n = max(int(n_trials or 0), len(ts), 1)
    hurdle = expected_max_sharpe(n, 1 / np.sqrt(max(len(x), 2)))
    published = expected_max_sharpe(n, float(ts.std(ddof=1)) if len(ts) > 1 else 0.0)
    return {"dsr": probabilistic_sharpe(x, hurdle), "hurdle": hurdle, "n_trials": n,
            "dsr_published": probabilistic_sharpe(x, published), "hurdle_published": published,
            "sharpe": _sr(x) if len(x) > 1 else 0.0}


def min_track_record(x: np.ndarray, benchmark: float = 0.0, confidence: float = 0.95) -> Optional[float]:
    """Observations needed before the Sharpe beats ``benchmark`` at ``confidence``."""
    x = np.asarray(x, dtype=float)
    sr = _sr(x)
    if sr <= benchmark:
        return None
    return float(1 + (_sr_scale(sr, *_moments(x)) * stats.norm.ppf(confidence) / (sr - benchmark)) ** 2)


def pbo(returns: np.ndarray, n_blocks: int = 12) -> dict:
    """Probability of backtest overfitting by combinatorially symmetric cross-validation.

    Split time into blocks, take every half/half split, pick the best strategy
    in-sample and see where it ranks out-of-sample. PBO is how often the winner
    lands in the bottom half.
    """
    X = np.asarray(returns, dtype=float)
    X = X[:, X.std(axis=0) > 1e-12]
    T, N = X.shape
    if N < 2:
        raise ValueError("PBO needs at least two strategies with non-constant returns.")
    if n_blocks % 2 or n_blocks < 4 or T < 10 * n_blocks:
        raise ValueError("PBO needs an even number of blocks (>=4) and 10+ observations in each.")
    size = T // n_blocks
    B = X[T - size * n_blocks:].reshape(n_blocks, size, N)
    s1, s2 = B.sum(axis=1), (B**2).sum(axis=1)
    combos = list(combinations(range(n_blocks), n_blocks // 2))
    M = np.zeros((len(combos), n_blocks))
    M[np.arange(len(combos))[:, None], np.array(combos)] = 1

    def block_sharpe(mask: np.ndarray) -> np.ndarray:
        n = size * n_blocks / 2
        mean = mask @ s1 / n
        var = (mask @ s2 / n - mean**2) * n / (n - 1)
        return mean / np.sqrt(np.maximum(var, 1e-18))

    inside, outside = block_sharpe(M), block_sharpe(1 - M)
    rows = np.arange(len(M))
    best = inside.argmax(axis=1)
    rank = stats.rankdata(outside, axis=1)[rows, best] / (N + 1)
    logits = np.log(rank / (1 - rank))
    is_best, oos_best = inside[rows, best], outside[rows, best]
    slope = float(np.polyfit(is_best, oos_best, 1)[0]) if is_best.std() > 1e-12 else 0.0
    return {"pbo": float((logits <= 0).mean()), "logits": logits, "ranks": rank, "n_splits": len(M), "n_strategies": N,
            "prob_oos_loss": float((oos_best < 0).mean()), "degradation_slope": slope,
            "is_sharpe": is_best, "oos_sharpe": oos_best}


def stationary_bootstrap(n: int, n_boot: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Resampled indices (n_boot x n) that preserve short-range dependence."""
    restart = rng.random((n_boot, n)) < 1 / mean_block
    restart[:, 0] = True
    starts = rng.integers(0, n, (n_boot, n))
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(restart, pos, 0), axis=1)
    return (np.take_along_axis(starts, last, axis=1) + pos - last) % n


def sharpe_interval(x: np.ndarray, ppy: int, level: float = 0.95, n_boot: int = 2000, seed: int = 0) -> dict:
    """Percentile bootstrap interval for the annualised Sharpe ratio."""
    x = np.asarray(x, dtype=float)
    if len(x) < 30 or x.std() < 1e-12:
        return {"low": 0.0, "high": 0.0, "level": level}
    idx = stationary_bootstrap(len(x), n_boot, max(5.0, len(x) ** (1 / 3)), np.random.default_rng(seed))
    s = x[idx]
    sr = s.mean(axis=1) / np.maximum(s.std(axis=1, ddof=1), 1e-12) * np.sqrt(ppy)
    lo, hi = np.quantile(sr, [(1 - level) / 2, (1 + level) / 2])
    return {"low": float(lo), "high": float(hi), "level": level}


def spa_test(returns: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Hansen's test. H0: no strategy in the whole set has a positive expected return."""
    X = np.asarray(returns, dtype=float)
    X = X[:, X.std(axis=0) > 1e-12]
    T, N = X.shape
    if N == 0:
        return {"p_value": 1.0, "statistic": 0.0}
    mean = X.mean(axis=0)
    idx = stationary_bootstrap(T, n_boot, max(5.0, T ** (1 / 3)), np.random.default_rng(seed))
    # Resampled means as (counts @ X): far cheaper than fancy-indexing a 3-D array.
    counts = np.zeros((n_boot, T))
    for b in range(n_boot):
        counts[b] = np.bincount(idx[b], minlength=T)
    means = counts @ X / T
    omega = np.maximum(np.sqrt(T) * (means - mean).std(axis=0), 1e-12)
    stat = max(float((np.sqrt(T) * mean / omega).max()), 0.0)
    # Clearly bad strategies are not re-centred, so padding with junk cannot mask a real one.
    keep = np.sqrt(T) * mean / omega >= -np.sqrt(2 * np.log(np.log(T)))
    z = np.sqrt(T) * (means - np.where(keep, mean, 0.0)) / omega
    null = np.maximum(z.max(axis=1), 0)
    return {"p_value": float((1 + (null >= stat).sum()) / (n_boot + 1)) if stat > 0 else 1.0,
            "statistic": stat}


def benjamini_hochberg(p_values: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Boolean mask of discoveries at false-discovery rate ``q``."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    passed = np.flatnonzero(p[order] <= q * np.arange(1, len(p) + 1) / len(p))
    out = np.zeros(len(p), dtype=bool)
    if len(passed):
        out[order[: passed[-1] + 1]] = True
    return out
