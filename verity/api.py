"""HTTP routes, mounted by ``api_server.py`` under ``/api/quant``."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .alpha import describe_language
from .backtest import BacktestConfig
from .data import load_csv, synthetic_market
from .engine import Engine
from .research import autopilot

router = APIRouter(prefix="/api/quant", tags=["quant"])


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    import os
    return Engine(os.environ.get("VERITY_HOME") or Path(__file__).resolve().parent.parent / ".verity")


class SyntheticRequest(BaseModel):
    n_assets: int = Field(40, ge=2, le=200)
    n_days: int = Field(2520, ge=300, le=7560)
    seed: int = Field(7, ge=0, le=2**31 - 1)
    edge: float = Field(0.0, ge=0, le=0.3)


class CsvRequest(BaseModel):
    name: str = Field("uploaded", min_length=1, max_length=80)
    csv: str = Field(..., min_length=10, max_length=60_000_000)


class AlphaRequest(BaseModel):
    dataset: str
    expression: str = Field(..., max_length=600)
    construction: Literal["long_short", "quantile", "long_only", "time_series"] = "long_short"
    rebalance: int = Field(5, ge=1, le=252)
    cost_bps: float = Field(5.0, ge=0, le=500)

    def config(self) -> BacktestConfig:
        return BacktestConfig(construction=self.construction, rebalance=self.rebalance, cost_bps=self.cost_bps)


class AutopilotRequest(BaseModel):
    dataset: str
    budget: int = Field(40, ge=5, le=200)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class RiskRequest(BaseModel):
    dataset: str
    weights: Optional[dict[str, float]] = None


class AllocatorRequest(BaseModel):
    dataset: str
    cap: float = Field(0.25, gt=0, le=1)


def _call(fn, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# Plain ``def`` handlers: FastAPI runs them in worker threads, so long jobs do not block the server.

@router.get("/language")
def language() -> dict:
    return describe_language()


@router.get("/datasets")
def datasets() -> list[dict]:
    return _call(get_engine().datasets)


@router.post("/datasets/synthetic")
def add_synthetic(req: SyntheticRequest) -> dict:
    return _call(lambda: get_engine().add_dataset(synthetic_market(req.n_assets, req.n_days, req.seed, req.edge)))


@router.post("/datasets/csv")
def add_csv(req: CsvRequest) -> dict:
    return _call(lambda: get_engine().add_dataset(load_csv(req.csv.strip() + "\n", req.name)))


@router.get("/datasets/{dataset}")
def describe(dataset: str) -> dict:
    return _call(get_engine().describe, dataset)


@router.get("/datasets/{dataset}/leaderboard")
def leaderboard(dataset: str) -> dict:
    return _call(get_engine().leaderboard, dataset)


@router.post("/evaluate")
def evaluate(req: AlphaRequest) -> dict:
    return _call(get_engine().evaluate, req.dataset, req.expression, req.config(), with_curve=True)


@router.post("/gauntlet")
def gauntlet(req: AlphaRequest) -> dict:
    return _call(get_engine().run_gauntlet, req.dataset, req.expression, req.config())


@router.post("/autopilot")
def run_autopilot(req: AutopilotRequest) -> dict:
    return _call(autopilot, get_engine(), req.dataset, req.budget, seed=req.seed)


@router.post("/risk")
def risk(req: RiskRequest) -> dict:
    return _call(get_engine().risk_report, req.dataset, req.weights)


@router.post("/allocators")
def allocators(req: AllocatorRequest) -> dict:
    return _call(get_engine().compare_allocators, req.dataset, req.cap)
