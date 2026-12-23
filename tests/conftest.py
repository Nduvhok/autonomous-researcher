import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from verity import Engine, synthetic_market  # noqa: E402


@pytest.fixture
def engine(tmp_path):
    return Engine(tmp_path / "home")


@pytest.fixture(scope="session")
def market():
    return synthetic_market(n_assets=20, n_days=1300, seed=3, edge=0.1)


@pytest.fixture
def dataset(engine, market):
    return engine.add_dataset(market)["id"]
