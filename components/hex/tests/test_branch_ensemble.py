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
    assert (branch["hours"], branch["seconds"], branch["fanout"], branch["kind"], branch["members"]) == (
        [6.0], [21600.0], [4], "reseed", 4)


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
        assert "--checkpoint-hours" not in argv
        spec = json.loads(env[branch_ensemble.ENV])
        assert spec["kind"] == "reseed" and spec["increment"] is None
        stochastic = json.loads(argv[argv.index("--stochastic") + 1])
        assert stochastic["branch"] is True and stochastic["seed"] == spec["key"]["seed"]
        replay_branch_key(spec["key"])
    summary = json.loads((tmp_path / "branch-ensemble.json").read_text())
    assert summary["parent_checkpoints"]["0:1"]["sha256"] == branch_ensemble.file_sha256(checkpoint)
    assert [c["member"] for c in summary["children"]] == [1, 2]
    for child in summary["children"]:
        validate_record(child["lineage"])
        assert child["lineage"]["branch"]["key"] == child["key"]
        assert child["lineage"]["seed"] == child["key"]["seed"]
    before, after = summary["statistics_before_branch"], summary["epochs"]
    assert before["policy"] == "suppressed" and before["until_hours"] == 6.0
    assert after[0]["suppressed"] and [w["member_id"] for w in after[0]["weights"]["member_weights"]] == [0]
    assert len(after[1]["weights"]["member_weights"]) == 3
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
    with pytest.raises(ValueError, match="branched child"):
        control.restores(child.state_json())
    assert "branch" not in saved
    assert child.restores(saved) and child.restores(child.state_json())
    other = StochasticConfig(sppt=True, skeb=True, amplitude=0.7, branch=True, sppt_scales=((0.5, 5e5, 2e4, 12),))
    assert not other.restores(saved)
    assert control.restores(saved) and not StochasticConfig(sppt=True, skeb=True, member=1).restores(saved)


def test_default_stochastic_words_are_unchanged():
    assert json.loads(StochasticConfig(sppt=True).state_json()).keys() == {
        k for k in json.loads(StochasticConfig(sppt=True).json()) if k not in ("restart_required", "branch", "surface_levels")}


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


@pytest.mark.gpu
def test_gpu_reseeded_child_equals_a_fresh_restore_with_its_key_and_leaves_the_control_alone():
    from test_stochastic import basis_resource, gpu
    cp = gpu()
    r = basis_resource(cp)
    from woof.hex.stochastic import SphericalPattern
    control = StochasticConfig(sppt=True, member=0, seed=53, degree=12)
    child = StochasticConfig(sppt=True, member=2, seed=991, degree=12, branch=True)
    a = SphericalPattern(r, control)
    a.advance(0)
    a.advance(60)
    saved = a.snapshot()
    one, two = SphericalPattern(r, child), SphericalPattern(r, child)
    one.restore(saved)
    two.restore(saved)
    words = lambda pattern: pattern.view(cp.uint32)
    again = SphericalPattern(r, control)
    again.restore(saved)
    kept = again.advance(120).copy()
    assert bool(cp.array_equal(words(a.advance(120)), words(kept)))
    x, y = one.advance(120).copy(), two.advance(120).copy()
    assert bool(cp.array_equal(words(x), words(y)))
    assert not bool(cp.array_equal(words(x), words(kept)))
    with pytest.raises(ValueError, match="configuration differs"):
        SphericalPattern(r, StochasticConfig(sppt=True, member=2, seed=991, degree=12)).restore(saved)


@pytest.mark.gpu
def test_gpu_increment_is_proportional_zero_is_a_no_op_and_stays_in_the_column():
    from test_stochastic import gpu
    cp = gpu()
    from types import SimpleNamespace
    levels, cells = 10, 500
    rng = np.random.default_rng(0)
    lat = rng.uniform(-1.2, 1.2, cells)
    lon = rng.uniform(-3.0, 3.0, cells)

    def atmosphere():
        arr = lambda: cp.asarray(rng.uniform(1.0, 2.0, (levels, cells + 1)), dtype=cp.float32)
        state = SimpleNamespace(rho=arr(), rho_theta=arr(), scalars=cp.asarray(
            rng.uniform(0.0, 1e-2, (2, levels, cells + 1)), dtype=cp.float32))
        saved = SimpleNamespace(theta_m=arr(), rho_theta_perturbation=arr())
        return SimpleNamespace(state=state, saved=saved)

    mesh = SimpleNamespace(n_cells=cells, arrays={"latCell": lat, "lonCell": lon})
    base = atmosphere()
    before = {name: getattr(base.state, name).copy() for name in ("rho", "rho_theta", "scalars")}
    key = {"seed": 12345}
    spec = {"kind": "random-field", "key": key, "increment": {"theta": 0.0, "qv": 0.0}, "length_m": 5e5}
    assert branch_ensemble.apply_child(spec, base, mesh, ("qv", "qc"))["applied"] is False
    for name, value in before.items():
        assert bool(cp.array_equal(getattr(base.state, name), value))
    spec["increment"] = {"theta": 0.5, "qv": 0.1}
    row = branch_ensemble.apply_child(spec, base, mesh, ("qv", "qc"))
    assert row["applied"] and row["variables"] == ["qv", "theta"]
    delta = (base.state.rho_theta - before["rho_theta"])[:, :cells]
    dtheta = delta / base.state.rho[:, :cells]
    expected = 0.5 * cp.asarray(branch_ensemble.vertical_profile(levels)[:, None], dtype=cp.float32) * cp.asarray(
        branch_ensemble.smooth_field(lat, lon, seed=12345, length_m=5e5), dtype=cp.float32)[None, :]
    cp.testing.assert_allclose(dtheta, expected, rtol=1e-4, atol=1e-5)
    assert bool(cp.array_equal(base.state.rho_theta[:, cells], before["rho_theta"][:, cells]))
    assert bool(cp.array_equal(base.state.scalars[1], before["scalars"][1]))
    assert float(base.state.scalars[0].min()) >= 0.0


def test_a_tree_runs_in_waves_and_every_child_restores_its_parents_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    value, args = _plan(tmp_path, members=6, branch_at_hours="3,6", branch_fanout="3,2", devices="0", hours=12)
    assert value["branch"]["fanout"] == [3, 2] and value["branch"]["hours"] == [3.0, 6.0]
    seen = []

    def command(argv, log, env):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("ok")
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        if "--checkpoint-hours" in argv:
            for hour in argv[argv.index("--checkpoint-hours") + 1].split(","):
                (out / f"checkpoint.f{int(float(hour)):03d}.pkl").write_bytes(f"{out.name} {hour}".encode())
        seen.append((out.name, argv, env))
        return 0

    monkeypatch.setattr(global_ensemble, "_cli", command)
    result = global_ensemble.run_forecasts(value, value["members"], args, _Status(), {})
    assert result["failed"] == []
    names = [name for name, _, _ in seen]
    assert names[0] == "mem000" and sorted(names[1:3]) == ["mem001", "mem002"] and sorted(names[3:]) == [
        "mem003", "mem004", "mem005"]
    by = {name: (argv, env) for name, argv, env in seen}
    assert by["mem000"][0][by["mem000"][0].index("--checkpoint-hours") + 1] == "3,6"
    for child in ("mem001", "mem002"):
        argv = by[child][0]
        assert argv[argv.index("--checkpoint-hours") + 1] == "6"
        assert Path(argv[argv.index("--restart-from") + 1]).name == "checkpoint.f003.pkl"
        assert Path(argv[argv.index("--restart-from") + 1]).parent.name == "mem000"
    expected_parent = {"mem003": "mem000", "mem004": "mem001", "mem005": "mem002"}
    for child, parent in expected_parent.items():
        argv = by[child][0]
        assert "--checkpoint-hours" not in argv
        restart = Path(argv[argv.index("--restart-from") + 1])
        assert restart.name == "checkpoint.f006.pkl" and restart.parent.name == parent
        assert json.loads(by[child][1][branch_ensemble.ENV])["at_hours"] == 6.0
    summary = json.loads((tmp_path / "branch-ensemble.json").read_text())
    rows = {c["member"]: c for c in summary["children"]}
    assert [rows[i]["parent"] for i in range(1, 6)] == [0, 0, 0, 1, 2]
    # a child names its parent's lineage inside its own, and its key hashes that parent's label
    assert rows[4]["lineage"]["parent"]["label"] == rows[1]["lineage"]["label"]
    assert len({c["key"]["seed"] for c in rows.values()}) == 5
    masses = [{w["member_id"]: w["weight"] for w in e["weights"]["member_weights"]} for e in summary["epochs"]]
    assert masses[0] == {0: 1.0} and set(masses[1]) == {0, 1, 2} and len(masses[2]) == 6
    assert summary["cost_fraction"] == pytest.approx((1 + 2 * (9 / 12) + 3 * (6 / 12)) / 6)


def test_tree_weights_are_inherited_and_sum_to_one():
    from woof.ensemble import branch_tree
    nodes = branch_tree.tree([3, 2, 2])
    assert len(nodes) == branch_tree.members([3, 2, 2]) == 12
    for epoch in branch_tree.epoch_weights(nodes, [3, 2, 2]):
        assert sum(epoch.values()) == pytest.approx(1.0)
    first, second = branch_tree.epoch_weights(nodes, [3, 2, 2])[1:3]
    assert first[1] == first[0] == pytest.approx(1 / 3) and second[3] == pytest.approx(first[0] / 2)
    assert branch_tree.frame_weights(nodes, [3, 2, 2], [3, 6, 9], 2) == {0: 1.0}
    assert len(branch_tree.frame_weights(nodes, [3, 2, 2], [3, 6, 9], 6)) == 6
    assert [len(w) for w in branch_tree.waves(nodes)] == [1, 2, 3, 6]


@pytest.mark.parametrize("hours,fanout,members,match", [
    ("3,6", None, 6, "fan-out each"),
    ("3,6", "3", 3, "one fan-out per branch time"),
    ("6,3", "2,2", 4, "increase"),
    ("3,6", "3,2", 5, "makes 6 members"),
    ("3,6", "3,1", 3, "at least 2"),
    ("3,12", "2,2", 4, "not before the end"),
])
def test_tree_refusals(tmp_path, hours, fanout, members, match):
    extra = dict(members=members, branch_at_hours=hours)
    if fanout is not None:
        extra["branch_fanout"] = fanout
    with pytest.raises((branch_ensemble.BranchRefusal, global_door.GlobalDoorError), match=match):
        _plan(tmp_path, **extra)


def test_a_branch_childs_checkpoint_is_refused_by_an_ordinary_run_by_name():
    child = StochasticConfig(sppt=True, member=2, seed=9, branch=True)
    ordinary = StochasticConfig(sppt=True, member=2, seed=9)
    with pytest.raises(ValueError, match="written by a branched child"):
        ordinary.restores(child.state_json())
    assert child.restores(child.state_json()) and ordinary.restores(ordinary.state_json())
