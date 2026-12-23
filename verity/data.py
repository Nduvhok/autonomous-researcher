"""Market data: the Panel container, loaders, integrity audit and synthetic markets."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np
import pandas as pd

FIELDS = ("close", "open", "high", "low", "volume")


class DataError(ValueError):
    """The supplied market data cannot be used."""


@dataclass(frozen=True)
class Panel:
    """Aligned (dates x assets) frames. ``close`` is required; the rest are optional."""

    close: pd.DataFrame
    open: Optional[pd.DataFrame] = None
    high: Optional[pd.DataFrame] = None
    low: Optional[pd.DataFrame] = None
    volume: Optional[pd.DataFrame] = None
    name: str = "panel"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        close = self.close
        if not isinstance(close.index, pd.DatetimeIndex):
            raise DataError("Prices must be indexed by date.")
        if close.empty or close.shape[1] == 0:
            raise DataError("No price data.")
        if not close.index.is_monotonic_increasing or close.index.has_duplicates:
            raise DataError("Dates must be unique and sorted ascending.")
        if close.columns.has_duplicates:
            raise DataError("Asset names must be unique.")
        if (close <= 0).any().any():
            raise DataError("Prices must be strictly positive.")
        for name in FIELDS[1:]:
            frame = getattr(self, name)
            if frame is not None and not (
                frame.index.equals(close.index) and frame.columns.equals(close.columns)
            ):
                raise DataError(f"'{name}' is not aligned with 'close'.")

    @property
    def returns(self) -> pd.DataFrame:
        # fill_method=None: a missing price stays missing instead of becoming a 0% return.
        return self.close.pct_change(fill_method=None)

    @property
    def assets(self) -> list[str]:
        return [str(c) for c in self.close.columns]

    @property
    def fields(self) -> list[str]:
        return [f for f in FIELDS if getattr(self, f) is not None]

    @property
    def periods_per_year(self) -> int:
        return infer_periods_per_year(self.close.index)

    def __len__(self) -> int:
        return len(self.close)

    def slice(self, start: int, stop: int) -> "Panel":
        """Positional time slice applied to every field."""
        frames = {
            f: getattr(self, f).iloc[start:stop] for f in FIELDS if getattr(self, f) is not None
        }
        return replace(self, **frames)

    def fingerprint(self) -> str:
        """Content hash. The trial ledger is keyed on this, not on a user-chosen name."""
        h = hashlib.sha256()
        h.update("|".join(self.assets).encode())
        h.update(np.asarray(self.close.index.astype("datetime64[ns]").asi8).tobytes())
        for f in self.fields:
            h.update(f.encode())
            h.update(getattr(self, f).to_numpy(dtype=float).round(8).tobytes())
        return h.hexdigest()[:16]


def infer_periods_per_year(index: pd.DatetimeIndex) -> int:
    if len(index) < 3:
        return 252
    gap = float(np.median(np.diff(index.asi8 if index.unit == "ns" else index.as_unit("ns").asi8)))
    days = gap / 86_400e9
    if days < 0.9:
        raise DataError("Intraday data is not supported; resample to daily or slower.")
    if days <= 3:
        # Weekend observations mean a 24/7 market such as crypto.
        return 365 if (index.dayofweek >= 5).mean() > 0.2 else 252
    if days <= 10:
        return 52
    return 12 if days <= 45 else 4


def load_csv(source: Any, name: str = "csv") -> Panel:
    """Load prices from a path, buffer or CSV text.

    Wide: ``date, AAPL, MSFT, ...`` (closing prices).
    Long: ``date, symbol, close[, open, high, low, volume]``; ``adj close`` is
    preferred over ``close`` when both exist.
    """
    if isinstance(source, str) and "\n" in source:
        source = io.StringIO(source)
    try:
        df = pd.read_csv(source)
    except Exception as exc:
        raise DataError(f"Could not parse CSV: {exc}") from exc
    if df.shape[1] < 2:
        raise DataError("Need a date column plus at least one price column.")

    lower = {str(c).strip().lower().replace("_", " "): c for c in df.columns}
    date_col = next((lower[k] for k in ("date", "datetime", "timestamp", "time") if k in lower), df.columns[0])
    try:
        dates = pd.to_datetime(df[date_col], utc=True).dt.tz_localize(None).dt.normalize()
    except Exception as exc:
        raise DataError(f"Column '{date_col}' does not contain dates: {exc}") from exc
    if dates.isna().any():
        raise DataError(f"Column '{date_col}' has missing dates.")

    symbol_col = next((lower[k] for k in ("symbol", "ticker", "asset") if k in lower), None)
    price_key = next((k for k in ("adj close", "adjclose", "close", "price") if k in lower), None)
    ohlcv = {"date", "open", "high", "low", "close", "volume", "adj close"}
    single = symbol_col is None and price_key is not None and set(lower) - {str(date_col).lower()} <= ohlcv

    if symbol_col is not None or single:
        if price_key is None:
            raise DataError("Long format needs a 'close' column.")
        long = pd.DataFrame({"date": dates, "symbol": df[symbol_col].astype(str) if symbol_col is not None else name})
        long["close"] = pd.to_numeric(df[lower[price_key]], errors="coerce")
        for f in FIELDS[1:]:
            if f in lower:
                long[f] = pd.to_numeric(df[lower[f]], errors="coerce")
        if price_key.startswith("adj") and "close" in lower:
            # Bring O/H/L onto the adjusted scale, otherwise range signals break on splits.
            ratio = long["close"] / pd.to_numeric(df[lower["close"]], errors="coerce")
            for f in ("open", "high", "low"):
                if f in long:
                    long[f] *= ratio
        if long.duplicated(["date", "symbol"]).any():
            raise DataError("Duplicate (date, symbol) rows.")
        frames = {f: long.pivot(index="date", columns="symbol", values=f).sort_index()
                  for f in FIELDS if f in long}
    else:
        close = df.drop(columns=[date_col]).apply(pd.to_numeric, errors="coerce")
        close.index = pd.DatetimeIndex(dates)
        frames = {"close": close.sort_index()}

    empty = frames["close"].columns[frames["close"].isna().all()]
    for f in frames:
        frames[f] = frames[f].drop(columns=empty).rename_axis(index=None, columns=None).astype(float)
        frames[f].columns = [str(c).strip() for c in frames[f].columns]
    return Panel(name=name, **frames)


def load_yahoo(symbols: list[str], start: str, end: Optional[str] = None, name: str = "yahoo") -> Panel:
    """Split/dividend-adjusted OHLCV via the optional ``yfinance`` package."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise DataError("Install yfinance to download prices: pip install yfinance") from exc
    raw = yf.download(symbols, start=start, end=end, auto_adjust=True, progress=False, group_by="column")
    if raw is None or raw.empty:
        raise DataError("Yahoo returned no data for those symbols and dates.")
    if not isinstance(raw.columns, pd.MultiIndex):
        raw.columns = pd.MultiIndex.from_product([raw.columns, symbols[:1]])
    frames = {f: raw[f.capitalize()].astype(float) for f in FIELDS if f.capitalize() in raw.columns.levels[0]}
    keep = frames["close"].columns[frames["close"].notna().any()]
    index = pd.DatetimeIndex(frames["close"].index).tz_localize(None).normalize()
    frames = {f: v[keep].set_axis(index).rename_axis(index=None, columns=None) for f, v in frames.items()}
    return Panel(name=name, **frames)


def audit(panel: Panel) -> dict:
    """Look for the data problems that most often manufacture fake alpha."""
    r = panel.returns
    close = panel.close
    issues: list[dict] = []

    def add(severity: str, check: str, detail: str) -> None:
        issues.append({"severity": severity, "check": check, "detail": detail})

    # Holes inside an asset's life; late listings and delistings are normal.
    alive = close.ffill().notna() & close.bfill().notna()
    gaps = (alive & close.isna()).sum()
    gap_rate = float(gaps.sum() / max(alive.to_numpy().sum(), 1))
    if gap_rate > 0:
        add("error" if gap_rate > 0.05 else "warning", "missing_prices",
            f"{int(gaps.sum())} missing prices inside asset lifetimes ({gap_rate:.2%}).")

    sigma = r.std()
    spike = (r.abs() > 12 * sigma) & (r.abs() > 0.25)
    # A big move that is mostly undone next day is a bad tick, not news.
    undone = ((1 + r) * (1 + r.shift(-1)) - 1).abs() < 0.2 * r.abs()
    ticks = int((spike & undone).to_numpy().sum())
    if ticks:
        add("error", "bad_ticks", f"{ticks} extreme moves reversed the next day; likely bad prints.")
    # A split day also carries a normal day's move, so allow a few robust sigmas around each ratio.
    robust = 1.4826 * (r - r.median()).abs().median()
    tol = (3 * robust).clip(0.01, 0.06)
    is_split = pd.DataFrame(False, r.index, r.columns)
    for ratio in (1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10, 1 / 20, 2, 3, 4, 5, 10):
        is_split |= ((1 + r) / ratio - 1).abs() < tol
    splits = int((is_split & ~undone).to_numpy().sum())
    if splits:
        add("error", "unadjusted_splits", f"{splits} returns match a split ratio; prices may be unadjusted.")

    stale = (r == 0).rolling(5).sum().eq(5).mean()
    stale_assets = [str(c) for c in stale.index[stale > 0.02]]
    if stale_assets:
        add("warning", "stale_prices", f"Runs of unchanged prices in {', '.join(stale_assets[:5])}.")

    last = close.apply(pd.Series.last_valid_index)
    ended = int((last < close.index[-1]).sum())
    if not panel.meta.get("synthetic") and ended == 0 and close.shape[1] >= 10 and len(close) > 3 * panel.periods_per_year:
        add("warning", "survivorship",
            "Every asset survives to the last date. If this universe was picked with hindsight, "
            "results are biased upward and no statistical test here can detect that.")
    if len(close) < 2 * panel.periods_per_year:
        add("warning", "short_history", f"Only {len(close)} observations; tests will have little power.")

    return {
        "ok": not any(i["severity"] == "error" for i in issues),
        "observations": len(close),
        "assets": close.shape[1],
        "start": str(close.index[0].date()),
        "end": str(close.index[-1].date()),
        "periods_per_year": panel.periods_per_year,
        "fields": panel.fields,
        "issues": issues,
    }


def synthetic_market(
    n_assets: int = 40,
    n_days: int = 2520,
    seed: int = 7,
    edge: float = 0.0,
    n_sectors: int = 5,
    name: Optional[str] = None,
) -> Panel:
    """Simulated equities with a known ground truth.

    Returns have a market factor with volatility regimes, sector factors and
    fat-tailed idiosyncratic noise. ``edge`` plants a 5-day cross-sectional
    reversal: each day's expected idiosyncratic return is ``-edge`` daily
    idiosyncratic sigmas per unit of trailing 5-day z-score. With ``edge=0`` no
    strategy has positive expected risk-adjusted alpha, so every "discovery" is
    false by construction.
    """
    if not (2 <= n_assets <= 500 and 100 <= n_days <= 20_000):
        raise DataError("Synthetic markets support 2-500 assets and 100-20,000 days.")
    rng = np.random.default_rng(seed)
    p_stay = np.array([0.99, 0.96])  # calm, stressed
    vol = np.array([0.007, 0.018])
    state = np.zeros(n_days, dtype=int)
    u = rng.random(n_days)
    for t in range(1, n_days):
        state[t] = state[t - 1] if u[t] < p_stay[state[t - 1]] else 1 - state[t - 1]
    market = np.array([0.0005, -0.0004])[state] + vol[state] * rng.standard_normal(n_days)
    sector_id = np.arange(n_assets) % n_sectors
    sector = 0.005 * rng.standard_normal((n_days, n_sectors))
    beta = rng.uniform(0.6, 1.4, n_assets)
    idio_vol = rng.uniform(0.009, 0.02, n_assets)
    df = 5
    eps = rng.standard_t(df, (n_days, n_assets)) * np.sqrt((df - 2) / df)
    z = eps.copy()
    if edge:
        for t in range(5, n_days):
            z[t] -= edge * z[t - 5:t].sum(axis=0) / np.sqrt(5)
    r = np.clip(beta * market[:, None] + sector[:, sector_id] + z * idio_vol, -0.6, 1.5)
    r[0] = 0.0
    index = pd.bdate_range(end="2025-12-31", periods=n_days)
    cols = [f"S{sector_id[i] + 1}_{i + 1:03d}" for i in range(n_assets)]
    close = pd.DataFrame(rng.uniform(20, 200, n_assets) * np.cumprod(1 + r, axis=0), index, cols)
    base = np.exp(rng.normal(14, 0.8, n_assets))
    volume = pd.DataFrame(base * np.exp(0.35 * rng.standard_normal(r.shape) + 8 * np.abs(r)), index, cols).round()
    return Panel(close=close, volume=volume,
                 name=name or f"synthetic-{'edge' if edge else 'null'}-{seed}",
                 meta={"synthetic": True, "edge": edge, "seed": seed})
