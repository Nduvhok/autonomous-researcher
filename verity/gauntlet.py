"""The evidence gauntlet: eleven different ways for a backtest to be wrong.

Development gates run first. The sealed holdout is opened only if every critical
development gate passes, so weak ideas cannot use it up.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import inference
from .alpha import Alpha
from .backtest import BacktestConfig, run_backtest
from .data import Panel
from .metrics import alpha_beta, sharpe

SignalFn = Callable[[Panel], pd.DataFrame]

DSR_MIN = 0.95
PBO_MAX = 0.20
SPA_MAX = 0.05
HOLDOUT_ALPHA = 0.10


def gate(key: str, title: str, question: str, status: Optional[bool], summary: str,
         critical: bool = False, **data) -> dict:
    return {"key": key, "title": title, "question": question, "critical": critical,
            "status": "skipped" if status is None else "pass" if status else "fail",
            "summary": summary, "data": data}


def check_causality(fn: SignalFn, panel: Panel, probes: int = 6, seed: int = 0) -> dict:
    """Delete the future and recompute. If a past signal value changes, it used the future."""
    full = fn(panel)
    rng = np.random.default_rng(seed)
    T = len(panel)
    cuts = np.unique(np.concatenate([[T - 2], rng.integers(T // 3, T - 1, probes - 1)]))
    leaks = []
    for t in cuts:
        a = full.iloc[: t + 1].to_numpy(dtype=float)
        b = fn(panel.slice(0, int(t) + 1)).to_numpy(dtype=float)
        if a.shape != b.shape or not np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True):
            leaks.append(str(panel.close.index[t].date()))
    return {"causal": not leaks, "probes": len(cuts), "leaks": leaks}


def parameter_stability(alpha: Alpha, panel: Panel, cfg: BacktestConfig) -> Optional[dict]:
    if not alpha.windows:
        return None
    rows, seen = [], {alpha.expression}
    for factor in (0.6, 0.8, 1.25, 1.5):
        near = alpha.perturb(factor)
        if near.expression in seen:
            continue
        seen.add(near.expression)
        res = run_backtest(near.evaluate(panel), panel, cfg)
        rows.append({"factor": factor, "expression": near.expression,
                     "sharpe": sharpe(res.net[res.active].to_numpy(), panel.periods_per_year)})
    return {"neighbours": rows, "median": float(np.median([r["sharpe"] for r in rows]))} if rows else None


def regime_breakdown(net: pd.Series, benchmark: pd.Series, ppy: int) -> list[dict]:
    """Sharpe by the market volatility that was already visible the day before."""
    vol = benchmark.rolling(63, min_periods=42).std().shift(1).reindex(net.index).dropna()
    if len(vol) < 120:
        return []
    bucket = pd.qcut(vol.rank(method="first"), 3, labels=["Calm", "Normal", "Stressed"])
    return [{"regime": str(k), "sharpe": sharpe(g.to_numpy(), ppy), "days": len(g)}
            for k, g in net.reindex(vol.index).groupby(bucket, observed=True)]


def capacity_curve(signal: pd.DataFrame, panel: Panel, cfg: BacktestConfig) -> list[dict]:
    if panel.volume is None:
        return []
    out = []
    for capital in (1e6, 1e7, 1e8, 1e9):
        res = run_backtest(signal, panel, replace(cfg, capital=capital))
        out.append({"capital": capital, "sharpe": sharpe(res.net[res.active].to_numpy(), panel.periods_per_year)})
    return out


def development_gates(fn: SignalFn, alpha: Optional[Alpha], dev: Panel, cfg: BacktestConfig,
                      trial_matrix: np.ndarray, trial_sharpes: np.ndarray, integrity: dict) -> tuple[list[dict], dict]:
    ppy = dev.periods_per_year
    signal = fn(dev)
    res = run_backtest(signal, dev, cfg)
    net = res.net[res.active]
    x = net.to_numpy()
    base = sharpe(x, ppy)
    ann = np.sqrt(ppy)
    bench = dev.returns.mean(axis=1).fillna(0.0)
    gates = []

    errors = [i["detail"] for i in integrity["issues"] if i["severity"] == "error"]
    gates.append(gate("integrity", "Data integrity", "Is the data itself manufacturing the result?", not errors,
                      errors[0] if errors else "No bad ticks, split errors or serious gaps found.", critical=True,
                      issues=integrity["issues"]))

    c = check_causality(fn, dev)
    gates.append(gate("causality", "No look-ahead", "Does deleting the future change past signals?", c["causal"],
                      f"Signals were identical in all {c['probes']} truncation probes." if c["causal"]
                      else f"Signals changed when data after {c['leaks'][0]} was removed: the future is leaking in.",
                      critical=True, **c))

    ci = inference.sharpe_interval(x, ppy)
    gates.append(gate("significance", "Profitable after costs", "Is the net Sharpe distinguishable from zero?",
                      ci["low"] > 0, f"Net Sharpe {base:.2f}, 95% interval {ci['low']:.2f} to {ci['high']:.2f}.",
                      critical=True, sharpe=base, **ci))

    n = max(len(trial_sharpes), 1)
    d = inference.deflated_sharpe(x, trial_sharpes, n)
    gates.append(gate("deflated_sharpe", "Beats the luck hurdle",
                      "Is it better than the best of this many random tries?", d["dsr"] >= DSR_MIN,
                      f"After {n} trial{'s' if n != 1 else ''}, luck alone would produce a best Sharpe near "
                      f"{d['hurdle'] * ann:.2f}. Probability this one is genuinely above that: {d['dsr']:.1%}.",
                      critical=True, dsr=d["dsr"], threshold=DSR_MIN, n_trials=n, hurdle=d["hurdle"] * ann,
                      sharpe=base, dsr_published=d["dsr_published"],
                      effective_trials=inference.effective_trials(trial_matrix) if trial_matrix.size else 1,
                      curve=[{"trials": k, "hurdle": inference.expected_max_sharpe(k, ann / np.sqrt(max(len(x), 2)))}
                             for k in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)]))

    # Search-level tests need a population of trials.
    if trial_matrix.ndim == 2 and trial_matrix.shape[1] >= 5 and trial_matrix.shape[0] >= 120:
        p = inference.pbo(trial_matrix)
        counts, edges = np.histogram(p["ranks"], bins=10, range=(0, 1))
        gates.append(gate("overfitting", "Selection generalises",
                          "Does picking the best in-sample pick a winner out-of-sample?", p["pbo"] <= PBO_MAX,
                          f"The in-sample winner landed in the bottom half {p['pbo']:.0%} of the time across "
                          f"{p['n_splits']} splits.", pbo=p["pbo"], threshold=PBO_MAX, n_splits=p["n_splits"],
                          prob_oos_loss=p["prob_oos_loss"], histogram={"counts": counts, "edges": edges}))
        s = inference.spa_test(trial_matrix)
        gates.append(gate("snooping", "Survives data snooping", "Could the whole search be explained by chance?",
                          s["p_value"] < SPA_MAX, f"Superior predictive ability p-value {s['p_value']:.3f} over "
                          f"{trial_matrix.shape[1]} trials.", p_value=s["p_value"], threshold=SPA_MAX))
    else:
        why = "Needs at least five recorded trials."
        gates.append(gate("overfitting", "Selection generalises",
                          "Does picking the best in-sample pick a winner out-of-sample?", None, why))
        gates.append(gate("snooping", "Survives data snooping",
                          "Could the whole search be explained by chance?", None, why))

    double = run_backtest(signal, dev, replace(cfg, cost_bps=2 * cfg.cost_bps, borrow_bps=2 * cfg.borrow_bps))
    late = run_backtest(signal, dev, replace(cfg, lag=min(cfg.lag + 1, 21)))
    s2, sl = (sharpe(r.net[r.active].to_numpy(), ppy) for r in (double, late))
    turn = float(res.turnover.sum())
    breakeven = float(res.net.sum() / turn * 1e4 + cfg.cost_bps) if turn > 0 else 0.0
    gates.append(gate("costs", "Survives friction", "Does it hold with double costs and a day's delay?",
                      s2 > 0 and sl > 0, f"Sharpe {s2:.2f} at double costs and {sl:.2f} one bar later. "
                      f"Breaks even at {breakeven:.1f} bps per trade.", double_cost_sharpe=s2, late_sharpe=sl,
                      breakeven_bps=breakeven, cost_bps=cfg.cost_bps))

    stab = parameter_stability(alpha, dev, cfg) if alpha is not None else None
    if stab is None:
        gates.append(gate("parameters", "Not a lucky setting", "Do neighbouring parameters work too?", None,
                          "This signal has no window parameters to vary."))
    else:
        positive = np.mean([r["sharpe"] > 0 for r in stab["neighbours"]])
        ok = base > 0 and stab["median"] >= 0.5 * base and positive >= 0.75
        gates.append(gate("parameters", "Not a lucky setting", "Do neighbouring parameters work too?", bool(ok),
                          f"Median Sharpe with shifted windows is {stab['median']:.2f} against {base:.2f} as chosen.",
                          base=base, **stab))

    parts = [sharpe(p, ppy) for p in np.array_split(x, 4)] if len(x) >= 80 else [0.0] * 4
    good = sum(p > 0 for p in parts)
    gates.append(gate("time", "Consistent through time", "Does it work in most sub-periods?", good >= 3,
                      f"Positive in {good} of 4 equal sub-periods.", sharpes=parts))

    ab = alpha_beta(net, bench.reindex(net.index), ppy)
    gates.append(gate("benchmark", "Not just market exposure", "Is anything left after removing market beta?",
                      ab["alpha_tstat"] > 2, f"Alpha {ab['alpha_annual']:.1%} a year (t = {ab['alpha_tstat']:.1f}), "
                      f"beta {ab['beta']:.2f}.", **ab))

    extras = {"regimes": regime_breakdown(net, bench, ppy), "capacity": capacity_curve(signal, dev, cfg),
              "min_track_record": inference.min_track_record(x), "observations": len(x)}
    return gates, extras


def holdout_gate(result: Optional[dict]) -> dict:
    title, question = "Works on unseen data", "Does it hold up on data the search never touched?"
    if result is None:
        return gate("holdout", title, question, None,
                    "Kept sealed: a critical test above failed, so there is no reason to spend it.", critical=True)
    threshold = 1 - HOLDOUT_ALPHA / result["look"]
    ok = result["psr"] >= threshold
    return gate("holdout", title, question, ok,
                f"Holdout Sharpe {result['sharpe']:.2f}. Confidence it is above zero: {result['psr']:.1%} "
                f"(needs {threshold:.1%} on look #{result['look']}).",
                critical=True, threshold=threshold, **result)


def verdict(gates: list[dict]) -> dict:
    failed = [g for g in gates if g["status"] == "fail"]
    critical = [g for g in failed if g["critical"]]
    skipped = [g for g in gates if g["status"] == "skipped"]
    if critical:
        label, text = "rejected", f"Failed the critical test \"{critical[0]['title']}\". Treat the backtest as luck or error."
    elif failed:
        label = "fragile"
        text = f"The core evidence holds, but it failed {', '.join(g['title'].lower() for g in failed)}."
    elif skipped:
        label = "supported"
        text = "Every test that could run passed, but some could not run: " \
               f"{', '.join(g['title'].lower() for g in skipped)}."
    else:
        label, text = "supported", "Passed every test. Next step: paper trading, not real capital."
    return {"label": label, "text": text, "passed": sum(g["status"] == "pass" for g in gates),
            "failed": len(failed), "skipped": len(skipped)}
