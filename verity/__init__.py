"""Verity: an evidence-first analytics engine for financial AI."""
from .alpha import Alpha, AlphaError, describe_language
from .backtest import BacktestConfig, BacktestResult, run_backtest
from .data import DataError, Panel, audit, load_csv, load_yahoo, synthetic_market
from .engine import Engine
from .research import autopilot, calibrate

__version__ = "0.1.0"
__all__ = ["Alpha", "AlphaError", "BacktestConfig", "BacktestResult", "DataError", "Engine", "Panel", "audit",
           "autopilot", "calibrate", "describe_language", "load_csv", "load_yahoo", "run_backtest", "synthetic_market"]
