import importlib.util
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "components" / "hex" / "tools" / "ensemble_spread_skill.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("ensemble_spread_skill_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _old_fair_crps(members, obs):
    n = members.shape[0]
    a = np.abs(members - obs[None]).mean(0)
    s = np.sort(members, axis=0)
    k = np.arange(1, n + 1)[:, None, None]
    pair = 2.0 * ((2 * k - n - 1) * s).sum(0)
    return a - pair / (2.0 * n * (n - 1))


def _stack(tool, n=6, seed=0):
    rng = np.random.default_rng(seed)
    shape = (n, tool.NY, tool.NX)
    z = rng.normal(size=shape) * 8 + 5500
    u, v = rng.normal(size=shape), rng.normal(size=shape)
    analysis = {"z500": 5500 + rng.normal(size=shape[1:]) * 6, "w250": (rng.normal(size=shape[1:]), rng.normal(size=shape[1:]))}
    return {"z500": z, "w250": (u, v)}, analysis


def test_no_weights_and_equal_weights_are_todays_words(tool):
    stack, analysis = _stack(tool)
    assert np.array_equal(tool.fair_crps(stack["z500"], analysis["z500"]), _old_fair_crps(stack["z500"], analysis["z500"]))
    base = tool.score_ensemble(stack, analysis)
    assert tool.score_ensemble(stack, analysis, None, [2.0] * 6) == base
    assert "pit" not in base["z500"]["NH"] and base["z500"]["NH"]["consistency_ratio"] == pytest.approx(
        np.sqrt(7 / 6) * base["z500"]["NH"]["spread"] / base["z500"]["NH"]["rmse_mean"], rel=0, abs=0)


def test_unequal_weights_are_weighted_by_default(tool):
    stack, analysis = _stack(tool)
    weights = [1.0, 1.0, 1.0, 1.0, 1.0, 5.0]
    base = tool.score_ensemble(stack, analysis)["z500"]["NH"]
    got = tool.score_ensemble(stack, analysis, None, weights)["z500"]["NH"]
    assert got["rmse_mean"] != base["rmse_mean"] and got["crps"] != base["crps"]
    assert sum(got["pit"]) > 0 and len(got["pit"]) == 10
    w = np.array(weights) / sum(weights)
    n_eff = 1 / np.sum(w * w)
    assert got["consistency_ratio"] == pytest.approx(np.sqrt(1 + 1 / n_eff) * got["spread"] / got["rmse_mean"])
    wind = tool.score_ensemble(stack, analysis, None, weights)["w250"]["NH"]
    assert "pit" not in wind and "crps" not in wind


def test_member_weights_spec(tool):
    assert tool.member_weights(None, ["a", "b"]) is None
    assert tool.member_weights("b=2,a=1", ["a", "b"]) == [1.0, 2.0]
    for bad in ("a=1", "a=1,a=2,b=1", "a"):
        with pytest.raises(SystemExit):
            tool.member_weights(bad, ["a", "b"])
