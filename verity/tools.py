"""One tool layer for every AI client (Gemini agent, MCP, your own code).

Tools return plain dicts. Mistakes come back as ``{"error": ...}`` written for
the model to act on, instead of exceptions that end the run.
"""
from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional

from . import research
from .alpha import describe_language
from .backtest import BacktestConfig
from .data import synthetic_market
from .engine import Engine

SYSTEM_PROMPT = """You are a skeptical quantitative researcher using the Verity engine.

Your job is to find out whether an idea is real, not to produce an attractive backtest.

How to work:
1. Call describe_dataset, then alpha_language.
2. State an economic reason BEFORE testing each idea: who is on the other side of the trade, and why would they
   keep losing?
3. Call evaluate_alpha. Every distinct call is a trial, is logged permanently, and raises the luck hurdle for
   everything on this dataset. A few reasoned tests beat many random ones.
4. When you have ONE best-reasoned candidate, call run_gauntlet. Do not run it to browse: it can open the sealed
   holdout, and every extra look makes the holdout test stricter.
5. Report the verdict as given. Never call a rejected strategy promising, never describe results as guaranteed, and
   say how many trials you ran. "Nothing here survives" is a valuable finding.

Results describe simulated historical performance. They are not investment advice."""


def _safe(fn: Callable[..., dict]) -> Callable[..., dict]:
    @functools.wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> dict:
        try:
            return fn(*args, **kwargs)
        except (ValueError, RuntimeError, TypeError) as exc:
            return {"error": str(exc)}
    return wrapped


def _brief_gauntlet(rep: dict) -> dict:
    """Drop chart payloads that would only burn the model's context."""
    keep = ("trial_id", "signal", "config", "metrics", "trials_so_far", "luck_hurdle", "verdict", "regimes",
            "capacity", "holdout_looks")
    return {**{k: rep[k] for k in keep},
            "gates": [{k: g[k] for k in ("key", "title", "status", "critical", "summary")} for g in rep["gates"]]}


def build_tools(engine: Engine, source: str = "agent") -> dict[str, Callable[..., dict]]:
    """Tools bound to ``engine``. Signatures and docstrings double as the model-facing schema."""

    def list_datasets() -> dict:
        """List available market datasets with their ids and how many trials each has absorbed."""
        return {"datasets": engine.datasets()}

    def create_synthetic_dataset(n_assets: int = 40, n_days: int = 2520, seed: int = 7, edge: float = 0.0) -> dict:
        """Create a simulated market for practice. edge=0 has no exploitable alpha; edge=0.08 plants a short-term reversal."""
        return engine.add_dataset(synthetic_market(n_assets, n_days, seed, edge))

    def describe_dataset(dataset: str) -> dict:
        """Dataset dates, fields, data-quality audit, trial count and holdout status. Call this first."""
        return engine.describe(dataset)

    def alpha_language() -> dict:
        """The inputs, operators and examples you can use to write alpha expressions."""
        return describe_language()

    def evaluate_alpha(dataset: str, expression: str, construction: str = "long_short", rebalance: int = 5,
                       cost_bps: float = 5.0) -> dict:
        """Backtest one alpha expression on development data, net of costs. Counts as a trial.

        Args:
            dataset: Dataset id.
            expression: For example "rank(-ts_sum(ret, 5))". Higher values mean hold more.
            construction: long_short, quantile, long_only or time_series.
            rebalance: Bars between trades, 1 to 252.
            cost_bps: Cost per unit traded, in basis points.
        """
        cfg = BacktestConfig(construction=construction, rebalance=int(rebalance), cost_bps=float(cost_bps))
        return engine.evaluate(dataset, expression, cfg, source=source)

    def leaderboard(dataset: str, limit: int = 15) -> dict:
        """Best trials so far on this dataset, with the Sharpe that luck alone would produce."""
        return engine.leaderboard(dataset, max(1, min(int(limit), 100)))

    def run_gauntlet(dataset: str, expression: str, construction: str = "long_short", rebalance: int = 5,
                     cost_bps: float = 5.0) -> dict:
        """Full evidence review of one finalist. May spend a look at the sealed holdout, so use it sparingly.

        Args:
            dataset: Dataset id.
            expression: The finalist's alpha expression.
            construction: long_short, quantile, long_only or time_series.
            rebalance: Bars between trades, 1 to 252.
            cost_bps: Cost per unit traded, in basis points.
        """
        cfg = BacktestConfig(construction=construction, rebalance=int(rebalance), cost_bps=float(cost_bps))
        return _brief_gauntlet(engine.run_gauntlet(dataset, expression, cfg, source=source))

    def autopilot(dataset: str, budget: int = 40) -> dict:
        """Search known effects and variations automatically, then review the winner. Uses up to `budget` trials."""
        out = research.autopilot(engine, dataset, int(budget))
        return {**out, "report": _brief_gauntlet(out["report"])}

    def risk_report(dataset: str, weights: Optional[dict[str, float]] = None) -> dict:
        """VaR, expected shortfall, VaR model validation, risk contributions and worst episodes for a portfolio.

        Args:
            dataset: Dataset id.
            weights: Asset name to portfolio weight. Leave out for equal weight.
        """
        return engine.risk_report(dataset, weights)

    def compare_allocators(dataset: str, max_weight: float = 0.25) -> dict:
        """Walk-forward comparison, after costs, of six ways to weight a long-only portfolio, with today's weights."""
        out = engine.compare_allocators(dataset, cap=float(max_weight))
        for row in out["rows"]:
            row.pop("curve")
        return out

    fns = (list_datasets, create_synthetic_dataset, describe_dataset, alpha_language, evaluate_alpha, leaderboard,
           run_gauntlet, autopilot, risk_report, compare_allocators)
    return {f.__name__: _safe(f) for f in fns}


def catalogue(tools: dict[str, Callable[..., dict]]) -> list[dict]:
    return [{"name": k, "description": (inspect.getdoc(f) or "").split("\n")[0]} for k, f in tools.items()]
