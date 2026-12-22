"""Branched ensembles: --members N --branch-at-hours H on the global door.

CPU only: the forecast door is answered by a stand-in that writes the control's checkpoint."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pytest

from woof.ensemble.lineage import validate_record
from woof.ensemble.seeds import replay_branch_key
from woof.hex import branch_ensemble, global_door, global_ensemble
from woof.hex.stochastic import StochasticConfig


def _plan(tmp_path, **extra):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    global_door.add_global_parser(commands)
    argv = ["global", "--row", "global-120km", "--cycle", "2026-10-16T00", "--work-dir", str(tmp_path),
            "--source", "era5", "--hours", "12", "--physics-row", "mpas"]
    for key, value in extra.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return global_door.plan(parser.parse_args(argv)), parser.parse_args(argv)


class _Status:
    def stage(self, *a, **k):
        pass

    def step(self, *a, **k):
        pass

    def note(self, *a, **k):
        pass


def test_count_not_roster():
    assert branch_ensemble.parse_count("4") == 4
    for bad in ("1", "0", "1-4", "0,1,2", "gefs", ""):
        with pytest.raises(branch_ensemble.BranchRefusal, match="count of at least 2"):
            branch_ensemble.parse_count(bad)


def test_plan_shares_one_start_and_records_the_settings(tmp_path):
    value, _ = _plan(tmp_path, members=4, branch_at_hours=6)
    assert [m["run_id"] for m in value["members"]] == ["mem000", "mem001", "mem002", "mem003"]
    assert len({m["init"] for m in value["members"]}) == 1
    branch = value["branch"]
    assert (branch["hours"], branch["seconds"], branch["kind"], branch["members"]) == (6.0, 21600.0, "reseed", 4)


@pytest.mark.parametrize("extra,match", [
    (dict(members="1-3", branch_at_hours=6), "count of at least 2"),
    (dict(members=3, branch_at_hours=12), "not before the end"),
    (dict(members=3, branch_at_hours=0), "positive"),
    (dict(members=3, branch_at_hours=6, lagged="0,6"), "own start"),
    (dict(members=3, branch_at_hours=6, branch_inflation=2), "random-field"),
    (dict(members=3, branch_at_hours=6, branch_perturbation="random-field", branch_amplitude="wind=1"), "VAR"),
    (dict(members=3, branch_at_hours=6, cards_per_member=2), "one card"),
    (dict(members=3, branch_at_hours=6, stochastic='{"sppt":false,"skeb":false}'), "repeated source input"),
])
def test_refusals(tmp_path, extra, match):
    with pytest.raises((branch_ensemble.BranchRefusal, global_door.GlobalDoorError), match=match):
        _plan(tmp_path, **extra)


def test_branch_words_need_the_branch(tmp_path):
    _, args = _plan(tmp_path, members=3)
    args.branch_inflation = 2.0
    assert "--branch-at-hours" in global_ensemble.ensemble_words_refusal(args)
    _, args = _plan(tmp_path, members=3, branch_at_hours=6)
    args.members = None
    assert "--members N" in global_ensemble.ensemble_words_refusal(args)


def test_unbranched_plans_are_unchanged(tmp_path):
    value, _ = _plan(tmp_path, members="1-3")
    assert "branch" not in value


def _run(tmp_path, monkeypatch, **extra):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    value, args = _plan(tmp_path, members=3, branch_at_hours=6, devices="0", **extra)
    calls = []

    def command(argv, log, env):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("ok")
        out = Path(argv[argv.index("--out") + 1])
        if "--checkpoint-hours" in argv:
            out.mkdir(parents=True, exist_ok=True)
            (out / "checkpoint.f006.pkl").write_bytes(b"control state")
        calls.append((argv, env))
        return 0

    monkeypatch.setattr(global_ensemble, "_cli", command)
    result = global_ensemble.run_forecasts(value, value["members"], args, _Status(), {})
    return value, calls, result


def test_control_checkpoints_and_children_restore_it(tmp_path, monkeypatch):
    value, calls, result = _run(tmp_path, monkeypatch)
    assert result["failed"] == []
    control, *children = calls
    assert control[0][control[0].index("--checkpoint-hours") + 1] == "6"
    assert "--restart-from" not in control[0] and branch_ensemble.ENV not in control[1]
    assert len(children) == 2
    checkpoint = str(next(Path(tmp_path).rglob("checkpoint.f006.pkl")))
    for argv, env in children:
        assert argv[argv.index("--restart-from") + 1] == checkpoint
        assert argv[argv.index("--hours") + 1] == control[0][control[0].index("--hours") + 1]
        spec = json.loads(env[branch_ensemble.ENV])
        assert spec["kind"] == "reseed" and spec["increment"] is None
        stochastic = json.loads(argv[argv.index("--stochastic") + 1])
        assert stochastic["branch"] is True and stochastic["seed"] == spec["key"]["seed"]
        replay_branch_key(spec["key"])
    summary = json.loads((tmp_path / "branch-ensemble.json").read_text())
    assert summary["parent_checkpoint"]["sha256"] == branch_ensemble.file_sha256(checkpoint)
    assert [c["member"] for c in summary["children"]] == [1, 2]
    for child in summary["children"]:
        validate_record(child["lineage"])
        assert child["lineage"]["branch"]["key"] == child["key"]
        assert child["lineage"]["seed"] == child["key"]["seed"]
    before = summary["statistics_before_branch"]
    assert before["policy"] == "suppressed" and [w["member_id"] for w in before["weights"]["member_weights"]] == [0]
    assert len(summary["statistics_after_branch"]["weights"]["member_weights"]) == 3
    assert summary["cost_fraction"] == pytest.approx((1 + 2 * 0.5) / 3)
    assert "0.6" in summary["dispersion_warning"]


def test_children_run_one_key_each_and_the_keys_are_pure(tmp_path, monkeypatch):
    _, calls, _ = _run(tmp_path, monkeypatch)
    again = tmp_path / "again"
    _, more, _ = _run(again, monkeypatch)
    seeds = [json.loads(env[branch_ensemble.ENV])["key"] for _, env in calls[1:]]
    assert len({k["seed"] for k in seeds}) == 2
    assert seeds == [json.loads(env[branch_ensemble.ENV])["key"] for _, env in more[1:]]


def test_random_field_children_keep_the_controls_stochastic_keys(tmp_path, monkeypatch):
    value, calls, _ = _run(tmp_path, monkeypatch, branch_perturbation="random-field", branch_amplitude="theta=0.3,qv=0",
                           branch_inflation=2)
    control = json.loads(calls[0][0][calls[0][0].index("--stochastic") + 1])
    for argv, env in calls[1:]:
        assert json.loads(argv[argv.index("--stochastic") + 1]) == control
        spec = json.loads(env[branch_ensemble.ENV])
        assert spec["increment"] == {"theta": 0.6, "qv": 0.0}


def test_a_missing_checkpoint_fails_every_child_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    value, args = _plan(tmp_path, members=3, branch_at_hours=6, devices="0")

    def command(argv, log, env):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("ok")
        return 0

    monkeypatch.setattr(global_ensemble, "_cli", command)
    result = global_ensemble.run_forecasts(value, value["members"], args, _Status(), {})
    assert result["failed"] == ["mem000", "mem001", "mem002"]
    assert "wrote no checkpoint" in value["members"][0]["forecast_error"]


def test_smooth_field_is_pure_and_has_the_length_scale():
    lat = np.linspace(-0.2, 0.2, 400)
    lon = np.zeros(400)
    a = branch_ensemble.smooth_field(lat, lon, seed=7, length_m=500e3)
    assert np.array_equal(a, branch_ensemble.smooth_field(lat, lon, seed=7, length_m=500e3))
    assert not np.array_equal(a, branch_ensemble.smooth_field(lat, lon, seed=8, length_m=500e3))
    lat = np.random.default_rng(0).uniform(-1.2, 1.2, 4000)
    lon = np.random.default_rng(1).uniform(-3, 3, 4000)
    wide = branch_ensemble.smooth_field(lat, lon, seed=3, length_m=2000e3, features=2048)
    assert abs(wide.std() - 1) < 0.25
    assert np.abs(np.diff(branch_ensemble.smooth_field(np.linspace(0, .01, 50), np.zeros(50), seed=3,
                                                       length_m=500e3))).max() < 0.1


def test_zero_amplitude_changes_nothing():
    spec = {"kind": "random-field", "key": {"seed": 1}, "increment": {"theta": 0.0, "qv": 0.0}, "length_m": 5e5}
    row = branch_ensemble.apply_child(spec, None, None, ())
    assert row["applied"] is False and row["variables"] == []


def test_the_profile_is_zero_at_the_ends():
    profile = branch_ensemble.vertical_profile(55)
    assert profile.max() == pytest.approx(1, abs=1e-2) and profile[0] < 0.06 and profile[-1] < 0.06


def test_branch_stochastic_restores_under_new_keys_only():
    control = StochasticConfig(sppt=True, skeb=True, member=0, seed=53, sppt_scales=((0.5, 5e5, 2e4, 9),))
    child = StochasticConfig(sppt=True, skeb=True, member=3, seed=77, sppt_scales=((0.5, 5e5, 2e4, 12),), branch=True)
    saved = control.state_json()
    assert not control.restores(child.state_json()) and "branch" not in saved
    assert child.restores(saved) and child.restores(child.state_json())
    other = StochasticConfig(sppt=True, skeb=True, amplitude=0.7, branch=True, sppt_scales=((0.5, 5e5, 2e4, 12),))
    assert not other.restores(saved)
    assert control.restores(saved) and not StochasticConfig(sppt=True, skeb=True, member=1).restores(saved)


def test_default_stochastic_words_are_unchanged():
    assert json.loads(StochasticConfig(sppt=True).state_json()).keys() == {
        k for k in json.loads(StochasticConfig(sppt=True).json()) if k not in ("restart_required", "branch")}


def test_prepare_ahead_is_refused(tmp_path):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    global_door.add_global_parser(commands)
    args = parser.parse_args(["global", "--row", "global-120km", "--cycle", "2026-10-16T00", "--work-dir", str(tmp_path),
                              "--source", "era5", "--hours", "12", "--physics-row", "mpas", "--members", "3",
                              "--branch-at-hours", "6", "--prepare-ahead"])
    with pytest.raises((branch_ensemble.BranchRefusal, global_door.GlobalDoorError), match="prepare-ahead"):
        global_door.plan(args)


def test_a_member_without_its_start_stops_the_branch(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    value, args = _plan(tmp_path, members=3, branch_at_hours=6, devices="0")
    with pytest.raises(global_ensemble.EnsembleDoorError, match="needs every member's start"):
        global_ensemble.run_forecasts(value, value["members"][1:], args, _Status(), {}, ensemble=value["members"])


def test_a_doubled_checkpoint_word_is_refused():
    with pytest.raises(branch_ensemble.BranchRefusal, match="repeat"):
        branch_ensemble.refuse_route(["forecast", "--physics-suite", "convection_permitting", "--checkpoint-hours=3"])
