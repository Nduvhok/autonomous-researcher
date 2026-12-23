import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from verity import BacktestConfig, DataError, Engine, autopilot, calibrate, synthetic_market
from verity.data import Panel
from verity.tools import build_tools

GOOD = "rank(-ts_sum(ret, 5))"


def test_dataset_round_trip(engine, dataset, market):
    fresh = Engine(engine.home).panel(dataset)
    assert np.array_equal(fresh.close.to_numpy(), market.close.to_numpy()) and fresh.fingerprint() == dataset
    for bad in ("nope", "../../etc/passwd", "0" * 16):
        with pytest.raises(DataError):
            engine.panel(bad)


def test_every_distinct_trial_is_counted_once_and_survives_restart(engine, dataset):
    assert engine.evaluate(dataset, GOOD)["is_new_trial"]
    assert not engine.evaluate(dataset, "rank( -ts_sum(ret,5) )")["is_new_trial"]  # same after parsing
    assert engine.evaluate(dataset, GOOD, BacktestConfig(rebalance=10))["trials_so_far"] == 2
    again = Engine(engine.home)
    assert again.evaluate(dataset, "rank(ret)")["trials_so_far"] == 3


def test_renaming_a_dataset_does_not_reset_the_count(engine, dataset, market):
    engine.evaluate(dataset, GOOD)
    renamed = Panel(close=market.close, volume=market.volume, name="totally new data")
    assert engine.add_dataset(renamed)["trials"] == 1


def test_development_results_cannot_depend_on_the_holdout(engine, market):
    cut = int(len(market) * 0.8)
    c = market.close.copy()
    c.iloc[cut:] *= np.linspace(1, 5, len(c) - cut)[:, None]
    a = engine.add_dataset(market)["id"]
    b = engine.add_dataset(Panel(close=c, volume=market.volume))["id"]
    assert a != b
    assert engine.evaluate(a, GOOD)["metrics"] == engine.evaluate(b, GOOD)["metrics"]


def test_data_defects_in_the_holdout_are_reported_and_block_a_verdict(engine, market):
    assert engine.audit(engine.add_dataset(market)["id"])["ok"]
    c = market.close.copy()
    c.iloc[-20, 0] /= 100
    described = engine.add_dataset(Panel(close=c, volume=market.volume))
    report = described["audit"]
    assert not report["ok"] and "unit_errors" in {i["check"] for i in report["issues"]}
    assert report["end"] < described["holdout"]["starts"]  # the audited period is still the development one
    gates = {g["key"]: g for g in engine.run_gauntlet(described["id"], GOOD)["gates"]}
    assert gates["integrity"]["status"] == "fail"


def test_holdout_stays_sealed_for_weak_ideas(engine, dataset):
    rep = engine.run_gauntlet(dataset, "rank(ts_sum(ret, 5))")  # the wrong way round
    assert rep["verdict"]["label"] == "rejected"
    assert rep["gates"][-1]["status"] == "skipped" and rep["holdout_looks"] == 0


def test_each_holdout_look_raises_the_bar(engine):
    dataset = engine.add_dataset(synthetic_market(40, 1300, seed=3, edge=0.25))["id"]
    first = engine.run_gauntlet(dataset, GOOD)
    assert first["gates"][-1]["data"]["threshold"] == pytest.approx(0.9)
    repeat = engine.run_gauntlet(dataset, GOOD)
    assert repeat["holdout_looks"] == 1
    second = engine.run_gauntlet(dataset, "rank(-ts_sum(ret, 6))")
    assert second["gates"][-1]["data"]["threshold"] == pytest.approx(0.95)
    json.dumps(second, allow_nan=False)


def test_leaky_python_signal_is_rejected_despite_a_huge_sharpe(engine, dataset):
    rep = engine.run_gauntlet(dataset, lambda p: p.returns.shift(-2), label="leak-v1")
    assert rep["metrics"]["sharpe"] > 3
    assert rep["verdict"]["label"] == "rejected" and rep["holdout_looks"] == 0
    assert next(g for g in rep["gates"] if g["key"] == "causality")["status"] == "fail"
    with pytest.raises(ValueError, match="label"):
        engine.evaluate(dataset, lambda p: p.returns)


def test_degenerate_signal_is_explained_and_not_logged(engine, dataset):
    with pytest.raises(ValueError, match="never takes a position"):
        engine.evaluate(dataset, "ret * 0")
    assert engine.ledger.count(dataset) == 0


def test_autopilot_respects_budget(engine, dataset):
    out = autopilot(engine, dataset, budget=18)
    assert out["trials_run"] == 18 == engine.ledger.count(dataset)
    assert out["report"]["signal"] == out["winner"]


def test_calibration_noise_is_rejected():
    out = calibrate(markets=6, budget=12, n_assets=12, n_days=800, workers=3)
    assert out["supported_rate"] == 0


def test_risk_and_allocation(engine, dataset, market):
    r = engine.risk_report(dataset, {market.assets[0]: 0.6, market.assets[1]: -0.4})
    assert r["gross"] == pytest.approx(1) and r["net"] == pytest.approx(0.2)
    assert sum(c["risk_share"] for c in r["contributions"]) == pytest.approx(1)
    with pytest.raises(ValueError, match="Unknown"):
        engine.risk_report(dataset, {"NOPE": 1})
    a = engine.compare_allocators(dataset, methods=["equal_weight", "risk_parity"])
    assert all(sum(x["weights"].values()) == pytest.approx(1, abs=0.01) for x in a["rows"])


def test_tools_return_errors_instead_of_raising(engine, dataset):
    t = build_tools(engine)
    assert "Unknown operator" in t["evaluate_alpha"](dataset, "future(ret)")["error"]
    assert "Unknown dataset" in t["describe_dataset"]("zzz")["error"]
    assert "curve" not in json.dumps(t["run_gauntlet"](dataset, GOOD))
    for name, fn in t.items():
        assert fn.__doc__, name


def test_http_api(engine, dataset, monkeypatch):
    from fastapi.testclient import TestClient

    import api_server
    import verity.api as api
    monkeypatch.setattr(api, "get_engine", lambda: engine)
    c = TestClient(api_server.app)
    assert c.get("/api/quant/datasets").json()[0]["id"] == dataset
    ok = c.post("/api/quant/gauntlet", json={"dataset": dataset, "expression": GOOD})
    assert ok.status_code == 200 and len(ok.json()["gates"]) == 11
    bad = c.post("/api/quant/evaluate", json={"dataset": dataset, "expression": "nope(ret)"})
    assert bad.status_code == 422 and "Unknown operator" in bad.json()["detail"]
    csv = synthetic_market(3, 400).close.to_csv(index_label="date")
    up = c.post("/api/quant/datasets/csv", json={"name": "mine", "csv": csv})
    assert up.status_code == 200 and up.json()["audit"]["assets"] == 3
    assert c.post("/api/quant/risk", json={"dataset": dataset}).status_code == 200
    assert c.get("/api/health").status_code == 200


def test_mcp_server_lists_and_calls_tools(engine, dataset):
    pytest.importorskip("mcp")
    import asyncio

    from verity.mcp_server import build_server
    server = build_server(engine)
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    assert {"evaluate_alpha", "run_gauntlet", "risk_report"} <= set(tools)
    result = asyncio.run(server.call_tool("evaluate_alpha", {"dataset": dataset, "expression": GOOD}))
    assert "luck_hurdle" in str(result)


def test_gemini_agent_loop_with_a_scripted_model(engine, dataset):
    types = pytest.importorskip("google.genai.types")
    from quant_agent import run_quant_loop
    part, seen = types.Part, []
    script = [
        [part.from_function_call(name="evaluate_alpha", args={"dataset": dataset, "expression": "bad(ret)"}),
         part.from_function_call(name="evaluate_alpha", args={"dataset": dataset, "expression": GOOD})],
        [part.from_function_call(name="nonexistent", args={})],
        [part.from_text(text="Verdict: real.")],
    ]

    def generate_content(model, contents, config):
        seen.append(list(contents))
        return NS(candidates=[NS(content=types.Content(role="model", parts=script[len(seen) - 1]))])

    text = run_quant_loop("test", dataset, engine=engine, client=NS(models=NS(generate_content=generate_content)))
    assert text == "Verdict: real."
    replies = [p.function_response.response for p in seen[1][-1].parts]
    assert "error" in replies[0] and replies[1]["trials_so_far"] == 1
    assert "Unknown tool" in seen[2][-1].parts[0].function_response.response["error"]
