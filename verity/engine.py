"""The facade shared by the CLI, HTTP API, MCP server and AI agents.

Every evaluation goes through :meth:`Engine.evaluate`, which is what guarantees
that no trial escapes the ledger and nobody sees holdout numbers early.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

import numpy as np
import pandas as pd

from . import gauntlet, inference, portfolio, risk
from .alpha import Alpha
from .backtest import BacktestConfig, run_backtest
from .data import FIELDS, INTEGRITY_CHECKS, DataError, Panel, audit
from .ledger import Ledger
from .metrics import alpha_beta, drawdown, sharpe, summarize

HOLDOUT_FRACTION = 0.2
Signal = Union[str, Alpha, Callable[[Panel], pd.DataFrame]]


def jsonable(x: Any) -> Any:
    """Plain JSON types; NaN and infinity become null."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray, pd.Index)):
        return [jsonable(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def curve(net: pd.Series, points: int = 400) -> dict:
    if net.empty:
        return {"dates": [], "equity": [], "drawdown": []}
    eq, dd = (1 + net).cumprod(), drawdown(net)
    keep = np.unique(np.linspace(0, len(net) - 1, min(points, len(net))).astype(int))
    keep = np.union1d(keep, [int(dd.to_numpy().argmin())])  # never thin out the worst point
    return jsonable({"dates": [str(d.date()) for d in net.index[keep]],
                     "equity": eq.iloc[keep].to_numpy(), "drawdown": dd.iloc[keep].to_numpy()})


class Engine:
    def __init__(self, home: Union[str, Path, None] = None) -> None:
        self.home = Path(home or os.environ.get("VERITY_HOME", ".verity"))
        self.data_dir = self.home / "datasets"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(self.home / "ledger.db")
        self._cache: dict[str, Panel] = {}

    # ---- datasets ---------------------------------------------------------

    def add_dataset(self, panel: Panel) -> dict:
        if len(panel) < 250:
            raise DataError(f"Need at least 250 observations, got {len(panel)}.")
        if panel.close.shape[1] < 2:
            raise DataError("Need at least two assets.")
        ds = panel.fingerprint()
        arrays = {f: getattr(panel, f).to_numpy(dtype=float) for f in panel.fields}
        np.savez_compressed(self.data_dir / f"{ds}.npz", _assets=np.array(panel.assets, dtype=str),
                            _dates=panel.close.index.to_numpy().astype("datetime64[ns]").astype("int64"), **arrays)
        (self.data_dir / f"{ds}.json").write_text(json.dumps({"name": panel.name, "meta": panel.meta}))
        self._cache[ds] = panel
        return self.describe(ds)

    def panel(self, dataset: str) -> Panel:
        if dataset in self._cache:
            return self._cache[dataset]
        path = self.data_dir / f"{dataset}.npz"
        if not re.fullmatch(r"[0-9a-f]{16}", str(dataset)) or not path.exists():
            raise DataError(f"Unknown dataset '{dataset}'.")
        info = json.loads(path.with_suffix(".json").read_text())
        with np.load(path, allow_pickle=False) as z:
            index = pd.DatetimeIndex(z["_dates"].astype("datetime64[ns]"))
            cols = [str(a) for a in z["_assets"]]
            frames = {f: pd.DataFrame(z[f], index, cols) for f in FIELDS if f in z.files}
        self._cache[dataset] = Panel(name=info["name"], meta=info["meta"], **frames)
        return self._cache[dataset]

    def datasets(self) -> list[dict]:
        out = []
        for path in sorted(self.data_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            p = self.panel(path.stem)
            out.append({"id": path.stem, "name": p.name, "assets": p.close.shape[1], "observations": len(p),
                        "trials": self.ledger.count(path.stem)})
        return out

    def split(self, dataset: str) -> int:
        return int(len(self.panel(dataset)) * (1 - HOLDOUT_FRACTION))

    def dev(self, dataset: str) -> Panel:
        """The only data that research may see."""
        return self.panel(dataset).slice(0, self.split(dataset))

    def audit(self, dataset: str) -> dict:
        """Audit the development data, plus data defects (never performance) in the holdout."""
        report = audit(self.dev(dataset))
        everywhere = audit(self.panel(dataset))["issues"]
        report["issues"] = ([i for i in everywhere if i["check"] in INTEGRITY_CHECKS]
                            + [i for i in report["issues"] if i["check"] not in INTEGRITY_CHECKS])
        report["ok"] = not any(i["severity"] == "error" for i in report["issues"])
        return report

    def describe(self, dataset: str) -> dict:
        p, cut = self.panel(dataset), self.split(dataset)
        dates = p.close.index
        return jsonable({
            "id": dataset, "name": p.name, "meta": p.meta, "audit": self.audit(dataset),
            "asset_names": p.assets[:200], "trials": self.ledger.count(dataset),
            "holdout": {"starts": str(dates[cut].date()), "ends": str(dates[-1].date()),
                        "observations": len(p) - cut, "looks": self.ledger.looks(dataset)}})

    # ---- research ---------------------------------------------------------

    @staticmethod
    def _resolve(signal: Signal, label: Optional[str]) -> tuple[str, Optional[Alpha], Callable[[Panel], pd.DataFrame]]:
        if callable(signal) and not isinstance(signal, Alpha):
            if not label:
                raise ValueError("Python signals need a label that identifies this exact version.")
            return f"python:{label}", None, signal
        alpha = signal if isinstance(signal, Alpha) else Alpha(signal)
        return alpha.expression, alpha, alpha.evaluate

    def luck_hurdle(self, dataset: str, trials: Optional[int] = None) -> float:
        """Annualised best Sharpe that chance alone would produce by now."""
        n = self.ledger.count(dataset) if trials is None else trials
        ppy = self.panel(dataset).periods_per_year
        return inference.expected_max_sharpe(n, math.sqrt(ppy / self.split(dataset)))

    def evaluate(self, dataset: str, signal: Signal, config: Optional[BacktestConfig] = None,
                 source: str = "user", label: Optional[str] = None, with_curve: bool = False) -> dict:
        """Backtest on development data and log the trial. Never reveals the holdout."""
        cfg = config or BacktestConfig()
        name, _, fn = self._resolve(signal, label)
        dev = self.dev(dataset)
        res = run_backtest(fn(dev), dev, cfg)
        net = res.net[res.active]
        if len(net) < 60 or net.std() < 1e-10:
            raise ValueError("This signal almost never takes a position on this dataset. "
                             "Check for constant values or windows longer than the history.")
        ppy = dev.periods_per_year
        m = summarize(net, ppy)
        turn = float(res.turnover.sum())
        bench = dev.returns.mean(axis=1).fillna(0.0).reindex(net.index)
        m.update(alpha_beta(net, bench, ppy))
        m.update(annual_turnover=turn / len(net) * ppy, gross_sharpe=sharpe(res.gross[res.active].to_numpy(), ppy),
                 breakeven_bps=float(res.net.sum() / turn * 1e4 + cfg.cost_bps) if turn > 0 else None,
                 average_exposure=float(res.weights.loc[net.index].abs().sum(axis=1).mean()))
        m = jsonable(m)
        tid, new = self.ledger.record(dataset, name, cfg.to_dict(), m["sharpe"], m, res.net.to_numpy(), source)
        out = {"trial_id": tid, "signal": name, "config": cfg.to_dict(), "metrics": m, "is_new_trial": new,
               "trials_so_far": self.ledger.count(dataset), "luck_hurdle": self.luck_hurdle(dataset)}
        if with_curve:
            out["curve"] = curve(net)
            # Sampled on the strategy's dates so the two lines can share an axis.
            at = pd.DatetimeIndex(out["curve"]["dates"])
            out["benchmark_equity"] = (1 + bench).cumprod().reindex(at).to_numpy()
        return jsonable(out)

    def leaderboard(self, dataset: str, limit: int = 50) -> dict:
        self.panel(dataset)
        rows = self.ledger.trials(dataset)
        for r in rows:
            seen = self.ledger.holdout_result(dataset, r["trial_id"])
            r["holdout_sharpe"] = seen["sharpe"] if seen else None
        return jsonable({"trials": rows[:limit], "total": len(rows), "luck_hurdle": self.luck_hurdle(dataset)})

    def run_gauntlet(self, dataset: str, signal: Signal, config: Optional[BacktestConfig] = None,
                     source: str = "user", label: Optional[str] = None) -> dict:
        cfg = config or BacktestConfig()
        base = self.evaluate(dataset, signal, cfg, source, label, with_curve=True)
        name, alpha, fn = self._resolve(signal, label)
        dev = self.dev(dataset)
        ids, matrix = self.ledger.matrix(dataset)
        per_period = np.array([matrix[:, i].mean() / max(matrix[:, i].std(ddof=1), 1e-12) for i in range(len(ids))])
        gates, extras = gauntlet.development_gates(fn, alpha, dev, cfg, matrix, per_period, self.audit(dataset))

        seen = self.ledger.holdout_result(dataset, base["trial_id"])
        if seen is None and not any(g["critical"] and g["status"] == "fail" for g in gates):
            seen = self._open_holdout(dataset, base["trial_id"], fn, cfg)
        gates.append(gauntlet.holdout_gate(seen))
        return jsonable({**base, "gates": gates, "verdict": gauntlet.verdict(gates), **extras,
                         "holdout_looks": self.ledger.looks(dataset)})

    def _open_holdout(self, dataset: str, trial_id: str, fn: Callable, cfg: BacktestConfig) -> dict:
        full, cut = self.panel(dataset), self.split(dataset)
        # History before the cut only warms up signals; scoring starts after it.
        net = run_backtest(fn(full), full, cfg).net.iloc[cut:]
        x = net.to_numpy()
        return self.ledger.open_holdout(dataset, trial_id, jsonable({
            "psr": inference.probabilistic_sharpe(x), "sharpe": sharpe(x, full.periods_per_year),
            "observations": len(x), "total_return": float(np.prod(1 + x) - 1), "curve": curve(net, 200)}))

    # ---- risk and allocation ----------------------------------------------

    def risk_report(self, dataset: str, weights: Optional[dict[str, float]] = None, level: float = 0.99) -> dict:
        """Risk of a book held today. Uses the full history: this measures risk, it does not select signals."""
        p = self.panel(dataset)
        r = p.returns.iloc[1:]
        if weights:
            unknown = set(weights) - set(p.assets)
            if unknown:
                raise ValueError(f"Unknown assets: {', '.join(sorted(unknown)[:5])}")
            w = pd.Series(weights, dtype=float)
        else:
            w = pd.Series(1 / p.close.shape[1], p.close.columns)
        if not np.isfinite(w).all() or w.abs().sum() == 0:
            raise ValueError("Weights must be finite and not all zero.")
        pnl = (r[w.index].fillna(0.0) @ w).rename("pnl")
        recent = r[w.index].iloc[-504:].dropna(axis=1)
        cov, shrink = risk.ledoit_wolf(recent.to_numpy())
        wr = w.reindex(recent.columns)
        rc = pd.Series(risk.risk_contributions(wr.to_numpy(), cov), recent.columns)
        top = rc.abs().sort_values(ascending=False).index[:12]
        return jsonable({
            "summary": summarize(pnl, p.periods_per_year), "level": level,
            "gross": w.abs().sum(), "net": w.sum(),
            "var": risk.value_at_risk(pnl.to_numpy(), level), "var_backtest": risk.backtest_var(pnl, level),
            "forecast_volatility": risk.ewma_volatility(np.append(pnl.to_numpy(), 0.0))[-1] * math.sqrt(p.periods_per_year),
            "independent_bets": risk.independent_bets(wr.to_numpy(), cov), "covariance_shrinkage": shrink,
            "contributions": [{"asset": a, "weight": wr[a], "risk_share": rc[a]} for a in top],
            "stress": risk.stress_test(w, r)})

    def compare_allocators(self, dataset: str, cap: float = 0.25, lookback: int = 252, rebalance: int = 21,
                           cost_bps: float = 5.0, methods: Optional[Iterable[str]] = None) -> dict:
        """Performance is measured on development data only; ``weights`` are what each method holds today."""
        p, dev = self.panel(dataset), self.dev(dataset)
        cap = max(cap, 1 / p.close.shape[1])
        rows = []
        for m in methods or portfolio.ALLOCATORS:
            res = portfolio.walk_forward(dev, m, lookback, rebalance, cap, cost_bps)
            net = res.net[res.active]
            now = portfolio.allocate(p.returns.iloc[-lookback:], m, cap)
            rows.append({"method": m, "metrics": summarize(net, p.periods_per_year), "curve": curve(net, 250),
                         "annual_turnover": res.turnover.sum() / len(net) * p.periods_per_year,
                         "weights": now[now > 1e-4].sort_values(ascending=False).to_dict()})
        return jsonable({"rows": rows, "cap": cap, "lookback": lookback, "rebalance": rebalance})
