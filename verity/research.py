"""Autonomous alpha search that needs no API key, and the study that checks the engine itself."""
from __future__ import annotations

import ast
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Optional

import numpy as np

from .alpha import INPUTS, Alpha, AlphaError
from .backtest import BacktestConfig
from .data import synthetic_market
from .engine import Engine
from .inference import probabilistic_sharpe

# Published effects and common variations, each with the economic story it stands for.
SEEDS: list[tuple[str, str]] = [
    ("Short-term reversal", "rank(-ts_sum(ret, 5))"),
    ("12-1 momentum", "rank(delay(close, 21) / delay(close, 252))"),
    ("6-month momentum", "rank(delay(close, 5) / delay(close, 126))"),
    ("Low volatility", "rank(-ts_std(ret, 63))"),
    ("Trend quality", "rank(ts_mean(ret, 126) / ts_std(ret, 126))"),
    ("Distance from high", "rank(close / ts_max(close, 252))"),
    ("Mean reversion to trend", "rank(-ts_zscore(close, 21))"),
    ("Volatility-scaled reversal", "rank(-ts_sum(ret, 5) / ts_std(ret, 63))"),
    ("Monthly reversal", "rank(-ts_sum(ret, 21))"),
    ("Lottery aversion", "rank(-ts_max(ret, 21))"),
    ("Price-volume divergence", "rank(-ts_corr(close, volume, 21))"),
    ("Abnormal volume", "rank(volume / ts_mean(volume, 63))"),
    ("Illiquidity", "rank(ts_mean(abs(ret) / dollar_volume, 63))"),
    ("Volume-confirmed reversal", "rank(-ts_sum(ret, 5)) * ts_rank(volume, 63)"),
    ("Range compression", "rank(-(high - low) / close)"),
]


def _ranked(expr: str) -> str:
    """Put a signal on the common rank scale unless it already is a single rank(...)."""
    node = Alpha(expr).tree
    is_rank = isinstance(node, ast.Call) and node.func.id == "rank"
    return expr if is_rank else f"rank({expr})"


def _mutate(a: str, pool: list[str], rng: random.Random) -> str:
    move = rng.choice(["window", "window", "smooth", "combine", "scale"])
    if move == "window":
        return Alpha(a).perturb(rng.choice([0.5, 0.7, 1.4, 2.0])).expression
    if move == "smooth":
        return f"ewma({a}, {rng.choice([3, 5, 10])})"
    if move == "combine" and len(pool) > 1:
        return f"{_ranked(a)} + {_ranked(rng.choice([p for p in pool if p != a]))}"
    return f"({a}) / ts_std(ret, {rng.choice([21, 63])})"


def autopilot(engine: Engine, dataset: str, budget: int = 40, config: Optional[BacktestConfig] = None,
              seed: int = 0, on_trial: Optional[Callable[[dict], None]] = None) -> dict:
    """Try known effects, evolve the best ones, then put the single winner through the gauntlet."""
    if not 1 <= budget <= 500:
        raise ValueError("budget must be 1-500 trials")
    rng = random.Random(seed)
    cfg = config or BacktestConfig()
    available = set(engine.panel(dataset).fields) | {"ret"}
    needs = {"dollar_volume": {"close", "volume"}, "vwap_proxy": {"high", "low", "close"}}
    scored: dict[str, float] = {}
    skipped: list[dict] = []

    def attempt(expr: str) -> None:
        try:
            alpha = Alpha(expr)
            if alpha.expression in scored:
                return
            out = engine.evaluate(dataset, alpha, cfg, source="autopilot")
        except (AlphaError, ValueError) as exc:
            skipped.append({"expression": expr, "reason": str(exc)})
            return
        scored[alpha.expression] = out["metrics"]["sharpe"]
        if on_trial:
            on_trial(out)

    for _, expr in SEEDS:
        used = set().union(*(needs.get(i, {i}) for i in Alpha(expr).inputs))
        if used <= available and len(scored) < budget:
            attempt(expr)
    tries = 0
    while scored and len(scored) < budget and tries < 20 * budget:
        tries += 1
        elite = sorted(scored, key=scored.get, reverse=True)[:6]
        attempt(_mutate(rng.choice(elite), elite, rng))
    if not scored:
        raise ValueError("No strategy could be evaluated on this dataset.")
    winner = max(scored, key=scored.get)
    return {"trials_run": len(scored), "skipped": skipped, "winner": winner,
            "report": engine.run_gauntlet(dataset, winner, cfg, source="autopilot")}


def _calibration_run(args: tuple[int, float, int, int, int]) -> dict:
    seed, edge, budget, n_assets, n_days = args
    # Zero costs is the hardest setting: friction would otherwise sink false discoveries by itself.
    cfg = BacktestConfig(cost_bps=0.0, borrow_bps=0.0)
    with tempfile.TemporaryDirectory() as home:
        eng = Engine(home)
        ds = eng.add_dataset(synthetic_market(n_assets, n_days, seed=seed, edge=edge))["id"]
        out = autopilot(eng, ds, budget, cfg, seed=seed)
        rep = out["report"]
        ids, X = eng.ledger.matrix(ds)
        x = X[:, ids.index(rep["trial_id"])]
    return {"seed": seed, "sharpe": rep["metrics"]["sharpe"], "naive": probabilistic_sharpe(x) >= 0.95,
            "verdict": rep["verdict"]["label"],
            "gates": {g["key"]: g["status"] for g in rep["gates"]},
            "holdout_opened": rep["holdout_looks"] > 0}


def calibrate(markets: int = 40, budget: int = 30, edge: float = 0.0, n_assets: int = 30, n_days: int = 1764,
              workers: Optional[int] = None, seed: int = 1000) -> dict:
    """Run the whole search on simulated markets with a known answer.

    With ``edge=0`` every accepted strategy is a false discovery. The naive rule
    accepts the winner if its own Sharpe is significant at 95%, ignoring the search.
    """
    jobs = [(seed + i, edge, budget, n_assets, n_days) for i in range(markets)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_calibration_run, jobs))
    keys = list(rows[0]["gates"])
    return {
        "markets": markets, "budget": budget, "edge": edge,
        "mean_winning_sharpe": float(np.mean([r["sharpe"] for r in rows])),
        "naive_accept_rate": float(np.mean([r["naive"] for r in rows])),
        "accept_rate": float(np.mean([r["verdict"] != "rejected" for r in rows])),
        "supported_rate": float(np.mean([r["verdict"] == "supported" for r in rows])),
        "holdout_opened_rate": float(np.mean([r["holdout_opened"] for r in rows])),
        "gate_pass_rate": {k: float(np.mean([r["gates"][k] == "pass" for r in rows])) for k in keys},
    }
