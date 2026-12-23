"""A small, safe expression language for trading signals.

Why a language rather than Python callbacks:

* **Causal by construction.** Every operator uses data up to and including the
  current bar only. There is no way to write a negative delay, a centred window
  or a full-sample normalisation, so an AI agent cannot leak the future by accident.
* **Safe.** Expressions are parsed to an AST and checked against a whitelist.
  Nothing is ever passed to ``eval``.
* **Analysable.** Windows can be perturbed automatically to see whether an
  effect is a robust plateau or a lucky spike.

Example: ``rank(-ts_sum(ret, 5)) * (ts_std(ret, 21) < ts_std(ret, 126))``
"""
from __future__ import annotations

import ast
import operator
from typing import Any, Callable

import numpy as np
import pandas as pd

from .data import FIELDS, Panel

MAX_LENGTH, MAX_NODES, MAX_WINDOW = 600, 120, 504


class AlphaError(ValueError):
    """The expression is not a valid alpha."""


def _roll(x: pd.DataFrame, w: int):
    return x.rolling(w, min_periods=w)


def _corr(a: pd.DataFrame, b: pd.DataFrame, w: int) -> pd.DataFrame:
    ok = a.notna() & b.notna()
    a, b = a.where(ok), b.where(ok)
    ma, mb = _roll(a, w).mean(), _roll(b, w).mean()
    cov = _roll(a * b, w).mean() - ma * mb
    va, vb = _roll(a * a, w).mean() - ma**2, _roll(b * b, w).mean() - mb**2
    # Guard against round-off on constant windows.
    good = (va > 1e-12 * (ma**2 + 1e-12)) & (vb > 1e-12 * (mb**2 + 1e-12))
    return (cov / np.sqrt((va * vb).where(good))).clip(-1, 1)


def _zscore_cs(x: pd.DataFrame) -> pd.DataFrame:
    sd = x.std(axis=1)
    return x.sub(x.mean(axis=1), axis=0).div(sd.where(sd > 0), axis=0)


def _zscore_ts(x: pd.DataFrame, w: int) -> pd.DataFrame:
    sd = _roll(x, w).std()
    return (x - _roll(x, w).mean()) / sd.where(sd > 1e-12)


# name -> (function, signature, description). Signature: x = expression, w = window, c = constant.
OPERATORS: dict[str, tuple[Callable[..., pd.DataFrame], str, str]] = {
    "delay": (lambda x, w: x.shift(w), "xw", "Value w bars ago"),
    "delta": (lambda x, w: x - x.shift(w), "xw", "Change over w bars"),
    "ts_mean": (lambda x, w: _roll(x, w).mean(), "xw", "Trailing mean"),
    "ts_sum": (lambda x, w: _roll(x, w).sum(), "xw", "Trailing sum"),
    "ts_std": (lambda x, w: _roll(x, max(w, 2)).std(), "xw", "Trailing standard deviation"),
    "ts_min": (lambda x, w: _roll(x, w).min(), "xw", "Trailing minimum"),
    "ts_max": (lambda x, w: _roll(x, w).max(), "xw", "Trailing maximum"),
    "ts_rank": (lambda x, w: _roll(x, w).rank(pct=True), "xw", "Percentile within own trailing window"),
    "ts_zscore": (lambda x, w: _zscore_ts(x, max(w, 2)), "xw", "Z-score against own trailing window"),
    "ts_corr": (lambda a, b, w: _corr(a, b, max(w, 3)), "xxw", "Trailing correlation of two series"),
    "ewma": (lambda x, w: x.ewm(span=max(w, 1), min_periods=w).mean(), "xw", "Exponential mean with span w"),
    "rank": (lambda x: x.rank(axis=1, pct=True) - 0.5, "x", "Cross-sectional rank, centred near 0"),
    "zscore": (_zscore_cs, "x", "Cross-sectional z-score"),
    "demean": (lambda x: x.sub(x.mean(axis=1), axis=0), "x", "Subtract the cross-sectional mean"),
    "abs": (lambda x: x.abs(), "x", "Absolute value"),
    "sign": (lambda x: np.sign(x), "x", "Sign"),
    "log": (lambda x: np.log(x.where(x > 0)), "x", "Natural log (missing if not positive)"),
    "sqrt": (lambda x: np.sqrt(x.where(x >= 0)), "x", "Square root (missing if negative)"),
    "clip": (lambda x, lo, hi: x.clip(min(lo, hi), max(lo, hi)), "xcc", "Clip to [low, high]"),
}
INPUTS = ("ret", "vwap_proxy", "dollar_volume", *FIELDS)
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def _const(node: ast.AST) -> float:
    sign = 1.0
    while isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign *= -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 1e9:
        return sign * node.value
    raise AlphaError("Expected a plain number.")


class Alpha:
    """A parsed, validated expression. Build with ``Alpha("rank(-ts_sum(ret, 5))")``."""

    def __init__(self, expression: str) -> None:
        text = str(expression).strip()
        if not text:
            raise AlphaError("The expression is empty.")
        if len(text) > MAX_LENGTH:
            raise AlphaError(f"The expression is longer than {MAX_LENGTH} characters.")
        try:
            self.tree = ast.parse(text, mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            raise AlphaError(f"Syntax error: {getattr(exc, 'msg', exc)}") from exc
        if sum(1 for _ in ast.walk(self.tree)) > 4 * MAX_NODES:
            raise AlphaError("The expression is too complex.")
        self.inputs: set[str] = set()
        self._window_nodes: list[ast.Constant] = []
        self._check(self.tree)
        if not self.inputs:
            raise AlphaError("The expression must use at least one market input, such as 'ret'.")
        self.expression = ast.unparse(self.tree)

    def __repr__(self) -> str:
        return f"Alpha({self.expression!r})"

    @property
    def windows(self) -> list[int]:
        return [n.value for n in self._window_nodes]

    def _check(self, node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            _const(node)
        elif isinstance(node, ast.Name):
            if node.id not in INPUTS:
                raise AlphaError(f"Unknown input '{node.id}'. Available: {', '.join(INPUTS)}.")
            self.inputs.add(node.id)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            self._check(node.operand)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            self._check(node.left)
            self._check(node.right)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            self._check(node.left)
            if not 0 <= _const(node.right) <= 4:
                raise AlphaError("Exponents must be constants between 0 and 4.")
        elif isinstance(node, ast.Compare):
            if len(node.ops) != 1 or type(node.ops[0]) not in _CMP:
                raise AlphaError("Use a single <, <=, > or >= comparison.")
            self._check(node.left)
            self._check(node.comparators[0])
        elif isinstance(node, ast.Call):
            self._check_call(node)
        else:
            raise AlphaError(f"'{type(node).__name__}' is not allowed in an alpha expression.")

    def _check_call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name) or node.func.id not in OPERATORS:
            shown = node.func.id if isinstance(node.func, ast.Name) else "that call"
            raise AlphaError(f"Unknown operator '{shown}'. Available: {', '.join(OPERATORS)}.")
        name = node.func.id
        sig = OPERATORS[name][1]
        if node.keywords or len(node.args) != len(sig):
            raise AlphaError(f"{name} takes {len(sig)} positional argument(s).")
        for kind, arg in zip(sig, node.args):
            if kind == "x":
                self._check(arg)
            elif kind == "c":
                _const(arg)
            elif isinstance(arg, ast.Constant) and type(arg.value) is int and 1 <= arg.value <= MAX_WINDOW:
                self._window_nodes.append(arg)
            else:
                raise AlphaError(f"{name}: the window must be a whole number from 1 to {MAX_WINDOW} "
                                 "(looking ahead is impossible by design).")

    def evaluate(self, panel: Panel) -> pd.DataFrame:
        cache: dict[str, Any] = {}

        def load(name: str) -> pd.DataFrame:
            if name == "ret":
                return panel.returns
            need = {"vwap_proxy": ("high", "low", "close"), "dollar_volume": ("close", "volume")}.get(name, (name,))
            missing = [f for f in need if getattr(panel, f) is None]
            if missing:
                raise AlphaError(f"'{name}' needs {', '.join(missing)}, which this dataset does not have.")
            if name == "vwap_proxy":
                return (panel.high + panel.low + panel.close) / 3
            if name == "dollar_volume":
                return panel.close * panel.volume
            return getattr(panel, name)

        def frame(x: Any) -> pd.DataFrame:
            return x if isinstance(x, pd.DataFrame) else pd.DataFrame(
                float(x), panel.close.index, panel.close.columns)

        def run(node: ast.AST) -> Any:
            key = ast.dump(node)
            if key not in cache:
                cache[key] = compute(node)
            return cache[key]

        def compute(node: ast.AST) -> Any:
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.Name):
                return load(node.id)
            if isinstance(node, ast.UnaryOp):
                v = run(node.operand)
                return -v if isinstance(node.op, ast.USub) else v
            if isinstance(node, ast.BinOp):
                a, b = run(node.left), run(node.right)
                if isinstance(node.op, ast.Pow):
                    a = frame(a)
                    return np.sign(a) * a.abs() ** b if b % 1 else a**b
                if isinstance(node.op, ast.Div):
                    a = frame(a)
                    return (a / b).replace([np.inf, -np.inf], np.nan) if isinstance(b, pd.DataFrame) or b else a * np.nan
                return _BIN[type(node.op)](a, b)
            if isinstance(node, ast.Compare):
                a, b = frame(run(node.left)), frame(run(node.comparators[0]))
                return _CMP[type(node.ops[0])](a, b).astype(float).where(a.notna() & b.notna())
            fn, sig, _ = OPERATORS[node.func.id]
            args = [frame(run(a)) if k == "x" else (a.value if k == "w" else _const(a))
                    for k, a in zip(sig, node.args)]
            return fn(*args)

        with np.errstate(all="ignore"):
            return frame(run(self.tree)).replace([np.inf, -np.inf], np.nan).astype(float)

    def perturb(self, factor: float) -> "Alpha":
        """Scale every window by ``factor`` (always moving by at least one bar)."""
        clone = Alpha(self.expression)
        for node in clone._window_nodes:
            new = int(round(node.value * factor))
            if new == node.value and factor != 1:
                new += 1 if factor > 1 else -1
            node.value = int(np.clip(new, 1, MAX_WINDOW))
        return Alpha(ast.unparse(clone.tree))


def describe_language() -> dict:
    return {
        "inputs": {
            "ret": "Close-to-close return", "close": "Close", "open": "Open", "high": "High", "low": "Low",
            "volume": "Share volume", "dollar_volume": "close * volume", "vwap_proxy": "(high + low + close) / 3",
        },
        "operators": {k: {"signature": f"{k}({', '.join({'x': 'x', 'w': 'window', 'c': 'number'}[c] for c in s)})",
                          "description": d} for k, (_, s, d) in OPERATORS.items()},
        "arithmetic": "+ - * / ** (exponent 0-4) and a single < <= > >= comparison (gives 1 or 0)",
        "examples": [
            "rank(-ts_sum(ret, 5))",
            "rank(delay(close, 21) / delay(close, 252))",
            "rank(-ts_std(ret, 63))",
            "rank(-ts_corr(close, volume, 21))",
        ],
    }
