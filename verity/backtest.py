"""Event-ordered portfolio backtest with drift, lag and costs.

Timing for ``lag=1`` (default), which is deliberately conservative::

    close t      signal computed
    close t+1    trades executed, costs paid
    close t+2    first profit or loss from the new position
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .data import Panel

CONSTRUCTIONS = ("long_short", "quantile", "long_only", "time_series")


@dataclass(frozen=True)
class BacktestConfig:
    construction: str = "long_short"
    rebalance: int = 5            # bars between trades
    lag: int = 1                  # bars from signal to execution
    cost_bps: float = 5.0         # commission + half spread, per unit traded
    borrow_bps: float = 50.0      # annual fee on short exposure
    quantile: float = 0.2         # tail held by 'quantile' and 'long_only'
    max_weight: float = 0.10      # per-asset cap, applied after scaling to gross 1
    capital: float = 0.0          # >0 turns on square-root market impact (needs volume)
    impact_coef: float = 1.0

    def __post_init__(self) -> None:
        if self.construction not in CONSTRUCTIONS:
            raise ValueError(f"construction must be one of {', '.join(CONSTRUCTIONS)}")
        if not 1 <= self.rebalance <= 252:
            raise ValueError("rebalance must be 1-252 bars")
        if not 0 <= self.lag <= 21:
            raise ValueError("lag must be 0-21 bars; negative lags would trade on the future")
        if self.cost_bps < 0 or self.borrow_bps < 0 or self.capital < 0 or self.impact_coef < 0:
            raise ValueError("costs and capital cannot be negative")
        if not 0 < self.quantile <= 0.5:
            raise ValueError("quantile must be in (0, 0.5]")
        if not 0 < self.max_weight <= 1:
            raise ValueError("max_weight must be in (0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BacktestResult:
    net: pd.Series
    gross: pd.Series
    costs: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame   # held after trading at each close

    @property
    def active(self) -> pd.Index:
        """Dates from the first position onward."""
        held = np.flatnonzero(self.weights.abs().sum(axis=1).to_numpy() > 0)
        return self.net.index[held[0] + 1:] if len(held) else self.net.index[:0]


def target_weights(signal: pd.DataFrame, panel: Panel, cfg: BacktestConfig) -> pd.DataFrame:
    """Turn a signal into target weights with gross exposure of at most 1."""
    s = signal.where(panel.close.notna())
    if cfg.construction == "long_short":
        w = s.sub(s.mean(axis=1), axis=0)
    elif cfg.construction == "time_series":
        # Inverse-volatility sizing so no single wild asset dominates.
        vol = panel.returns.rolling(63, min_periods=21).std()
        w = np.sign(s) / vol.where(vol > 1e-6)
    else:
        pct = s.rank(axis=1, pct=True, method="first")
        count = s.notna().sum(axis=1)
        k = np.maximum(np.floor(count * cfg.quantile), 1)
        top = pct.mul(count, axis=0).sub(count - k, axis=0) > 1e-6
        w = top.astype(float)
        if cfg.construction == "quantile":
            w = w - (pct.mul(count, axis=0).sub(k, axis=0) < 1e-6).astype(float)
        # A constant cross-section carries no ranking information.
        w = w.where(s.max(axis=1) > s.min(axis=1), 0.0)
        w = w.where(s.notna(), 0.0)
    gross = w.abs().sum(axis=1)
    w = w.div(gross.where(gross > 1e-12), axis=0).fillna(0.0)
    # The cap reduces exposure rather than pushing weight into other names.
    capped = w.clip(-cfg.max_weight, cfg.max_weight)
    if cfg.construction in ("long_short", "quantile"):
        longs, shorts = capped.clip(lower=0).sum(axis=1), -capped.clip(upper=0).sum(axis=1)
        side = np.minimum(longs, shorts)
        capped = (capped.clip(lower=0).mul((side / longs.where(longs > 0)).fillna(0), axis=0)
                  + capped.clip(upper=0).mul((side / shorts.where(shorts > 0)).fillna(0), axis=0))
    return capped


def simulate(targets: pd.DataFrame, panel: Panel, cfg: BacktestConfig,
             trade_dates: Optional[np.ndarray] = None) -> BacktestResult:
    """Hold ``targets`` (decided at each close) through the market."""
    close = panel.close
    T, N = close.shape
    R = panel.returns.to_numpy()
    R0 = np.nan_to_num(R)
    W = targets.reindex(index=close.index, columns=close.columns).fillna(0.0).to_numpy()
    tradable = close.notna().to_numpy()
    if trade_dates is None:
        trade_dates = np.zeros(T, dtype=bool)
        trade_dates[cfg.lag::cfg.rebalance] = True
    ppy = panel.periods_per_year
    borrow = cfg.borrow_bps / 1e4 / ppy

    impact = None
    if cfg.capital > 0 and panel.volume is not None:
        adv = (close * panel.volume).rolling(21, min_periods=5).mean()
        sigma = panel.returns.rolling(21, min_periods=5).std()
        impact = (cfg.impact_coef * sigma * np.sqrt(cfg.capital / adv.where(adv > 0))).to_numpy()
        # Where liquidity is unknown assume the worst seen that day, never free trading.
        worst = np.nanmax(np.where(np.isfinite(impact), impact, 0.0), axis=1, keepdims=True)
        impact = np.where(np.isfinite(impact), impact, np.maximum(worst, 0.01))

    held = np.zeros((T, N))
    gross, costs, turnover = np.zeros(T), np.zeros(T), np.zeros(T)
    w = np.zeros(N)
    for t in range(T):
        if t:
            pnl = float(w @ R0[t])
            gross[t] = pnl
            costs[t] = borrow * -np.minimum(w, 0).sum()
            w = w * (1 + R0[t]) / max(1 + pnl, 1e-6)
        if trade_dates[t] and t >= cfg.lag:
            target = np.where(tradable[t], W[t - cfg.lag], w)  # cannot trade what has no price
            trade = np.abs(target - w)
            size = trade.sum()
            if size > 1e-12:
                turnover[t] = size
                costs[t] += size * cfg.cost_bps / 1e4
                if impact is not None:
                    costs[t] += float((trade**1.5 * impact[t]).sum())
                w = target.copy()
        held[t] = w
    idx = close.index
    g, c = pd.Series(gross, idx), pd.Series(costs, idx)
    return BacktestResult((g - c).clip(lower=-1.0), g, c, pd.Series(turnover, idx),
                          pd.DataFrame(held, idx, close.columns))


def run_backtest(signal: pd.DataFrame, panel: Panel, cfg: BacktestConfig = BacktestConfig()) -> BacktestResult:
    return simulate(target_weights(signal, panel, cfg), panel, cfg)
