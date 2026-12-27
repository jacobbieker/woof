"""Ensemble initial conditions from the Earth-2 analysis rows (woof/obs/e2s_da_ensemble.py and its doors).

CPU only: no GPU, model or earth2studio (stand-ins where the runner is exercised); numpy, pandas, xarray and
netCDF4 are real.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from woof import earth2_run, earth2_runner
from woof.obs import e2s_aida
from woof.obs import e2s_da_ensemble as ens
from woof.obs.obserr_wrfda import ObsErrTable

T = datetime(2026, 11, 5, 7, 40)
GRAMMAR = "gefs-ensemble-grib2-members-v1"
T0 = np.datetime64("2026-11-05T00:00", "ns")


def _reports(n=6000, seed=1):
    """A PrepBUFR-like wide frame: surface reports in two classes and two types, and soundings of three levels."""
    rng = np.random.default_rng(seed)
    surface = pd.DataFrame({
        "time": pd.Timestamp("2026-11-05T07:00") + pd.to_timedelta(rng.integers(0, 5400, n), "s"),
        "lat": rng.uniform(-80, 80, n), "lon": rng.uniform(0, 360, n),
        "station": [f"S{i:05d}" for i in range(n)], "class": rng.choice(["ADPSFC", "SFCSHP"], n),
        "type": rng.choice([181, 187], n).astype("float32"), "pres": np.full(n, 100000.0, dtype="float32"),
        "observation_t": rng.normal(285, 8, n).astype("float32"),
        "observation_q": rng.uniform(0.001, 0.02, n).astype("float32"),
        "observation_u": rng.normal(0, 5, n).astype("float32"),
        "observation_pres": rng.normal(100000, 500, n).astype("float32")})
    levels = []
    for index in range(200):
        for pressure in (85000.0, 50000.0, 25000.0):
            levels.append({"time": pd.Timestamp("2026-11-05T07:30"), "report_time": pd.Timestamp("2026-11-05T07:30"),
                           "lat": -60.0 + index * 0.6, "lon": index * 1.7, "station": f"U{index:04d}",
                           "class": "ADPUPA", "type": 120.0, "pres": pressure, "observation_t": 250.0 + index % 7,
                           "observation_q": 0.002, "observation_u": 10.0, "observation_pres": pressure})
    upper = pd.DataFrame(levels).astype({"type": "float32", "pres": "float32", "observation_t": "float32",
                                         "observation_q": "float32", "observation_u": "float32",
                                         "observation_pres": "float32"})
    upper = upper.drop(columns=["report_time"])
    frame = pd.concat([surface, upper], ignore_index=True)
    frame.attrs["request_time"] = np.array([np.datetime64(T, "ns")])
    return frame


# --------------------------------------------------------------------------- seeds
def test_member_seeds_are_seedsequence_spawns_and_reproducible():
    plan = ens.member_plan(1234, range(5))
    children = np.random.SeedSequence(1234).spawn(5)
    assert [item["spawn_key"] for item in plan] == [[k] for k in range(5)]
    assert [item["seed"] for item in plan] == [int(c.generate_state(1, np.uint32)[0]) for c in children]
    assert plan == ens.member_plan(1234, range(5))
    # A member's seed does not depend on which other members run.
    assert ens.member_plan(1234, [0, 3])[1] == plan[3]
    assert plan[0]["control"] and plan[0]["noise_ids"] == {}
    assert plan[2]["noise_ids"] == {"thin": "1234/2/0", "perturb": "1234/2/1"}
    keys = {ens.stream_key(1234, m, op, s) for m in (1, 2) for op in ("thin", "perturb") for s in (0, 1)}
    assert len(keys) == 8 and ens.stream_key(1234, 1, "thin", 0) == ens.stream_key(1234, 1, "thin", 0)


def test_the_default_seed_comes_from_the_row_and_the_cycle():
    seed = ens.default_seed("aida", T)
    assert seed == ens.default_seed("aida", "2026-11-05T07:40") and 0 <= seed < 2**63
    assert seed != ens.default_seed("healda-v2", T) and seed != ens.default_seed("aida", datetime(2026, 11, 5, 7))
    _, row = earth2_run.resolve_model("aida")
    spec = earth2_run.analysis_ensemble("aida", row, T, [0, 1, 2], thin=0.8)
    assert spec["base_seed"] == seed and "derived from the row and the cycle" in spec["seed_source"]
    given = earth2_run.analysis_ensemble("aida", row, T, [0, 1, 2], thin=0.8, seed=7)
    assert given["base_seed"] == 7 and given["seed_source"] == "--seed"
    assert given["member_plan"] == ens.member_plan(7, [0, 1, 2])


# --------------------------------------------------------------------------- member 0 is today's analysis
def test_member_zero_reads_the_frames_as_fetched():
    frames = [_reports(), None, _reports(50)]
    spec = {"base_seed": 5, "thin": 0.5, "perturb": 1.0, "obs_error_table": ens.obs_error_table(), "deny": []}
    out, record = ens.apply_member(frames, ["prepbufr", "gpsro", "satwnd"], spec, 0)
    assert all(a is b for a, b in zip(out, frames)) and record["thin"] == {} and record["perturb"] == {}
    other, _ = ens.apply_member(frames, ["prepbufr", "gpsro", "satwnd"], spec, 1)
    assert other[0] is not frames[0] and other[1] is None


@pytest.fixture
def request_capture(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    monkeypatch.setenv("WOOF_EARTH2_CACHE", str(tmp_path / "weights"))
    monkeypatch.setattr(earth2_run.sys, "platform", "linux")
    from woof import hf_fetch
    monkeypatch.setattr(hf_fetch, "fetch", lambda *_: {"package_root": str(tmp_path / "package")})
    monkeypatch.setattr(earth2_run, "_donor", lambda **kwargs: {"parallelism": "1 thread"})
    monkeypatch.setattr(earth2_run, "earth2_python", lambda extras=(): sys.executable)
    seen = []

    def run(command, **kwargs):
        seen.append(json.loads(Path(command[-1]).read_text()))
        kwargs["stdout"].write(json.dumps({"schema": "gpuwm-earth2-loader-preparation-v2", "stages": [],
                                          "model_constructed": False, "gpu_used": False}) + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(earth2_run.subprocess, "run", run)

    def request(name, **kwargs):
        earth2_run.run_model(cycle=T, hours=0, area=None, out=tmp_path / name, prepare_only=True, **kwargs)
        return seen[-1]
    return request


def test_without_the_flags_the_request_is_unchanged_and_member_zero_keeps_its_seed(request_capture):
    plain = request_capture("plain", model="earth2-aida")
    assert "ensemble" not in plain and plain["members"] == [0]
    member = request_capture("member0", model="earth2-aida", member="0")
    assert {k: v for k, v in member.items() if k not in ("output", "data_cache")} == \
        {k: v for k, v in plain.items() if k not in ("output", "data_cache")}
    ensemble = request_capture("ensemble", model="earth2-aida", member="0,1,2", da_obs_thin=0.8,
                               da_obs_perturb=1.0, seed=11)
    # The ensemble request is the plain one plus its member list and ensemble block: the control's seed, output
    # name, observations and background are today's.
    trimmed = {k: v for k, v in ensemble.items() if k not in ("ensemble", "members", "output", "data_cache")}
    assert trimmed == {k: v for k, v in plain.items() if k not in ("members", "output", "data_cache")}
    assert ensemble["members"] == [0, 1, 2] and ensemble["seed"] == plain["seed"]
    assert ensemble["ensemble"]["base_seed"] == 11 and ensemble["ensemble"]["thin"] == 0.8
    assert Path(ensemble["output"]).name == "earth2-aida-20261105T0740.nc"


def test_a_member_list_without_an_ensemble_option_is_refused(request_capture):
    with pytest.raises(ValueError, match="an analysis ensemble also needs --da-obs-thin"):
        request_capture("x", model="earth2-aida", member="0,1")
    with pytest.raises(ValueError, match="member 0 is the unperturbed control"):
        request_capture("y", model="earth2-aida", member="0", da_obs_thin=0.5)
    with pytest.raises(ValueError, match="--seed seeds an analysis ensemble"):
        request_capture("z", model="earth2-aida", seed=3)
    _, forecast = earth2_run.resolve_model("fcn3")
    with pytest.raises(ValueError, match="is not an analysis row"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5), hours=6, area=None,
                             out=Path("/nonexistent"), prepare_only=True, da_obs_thin=0.5)


# --------------------------------------------------------------------------- thinning
def test_thinning_keeps_the_fraction_per_stratum_and_differs_by_member():
    frame = _reports(20000)
    kept = {}
    for member in (1, 2):
        out, record = ens.thin(frame, "prepbufr", 0.7, ens.stream_key(9, member, "thin", 0), bin_degrees=30.0)
        kept[member] = out
        assert record["reports"] == 20000 + 200 and out.attrs == frame.attrs
        # every stratum keeps floor or ceil of 0.7 n
        ids, first = ens.report_ids(frame)
        stratum, _ = ens.strata(frame, first, "prepbufr", 30.0)
        before = np.bincount(stratum)
        out_ids, out_first = ens.report_ids(out)
        mapping = dict(zip(frame.iloc[first]["station"], stratum))
        after = np.bincount([mapping[s] for s in out.iloc[out_first]["station"]], minlength=len(before))
        assert np.all(np.abs(after - 0.7 * before) <= 1.0)
        # a kept sounding keeps all its levels
        upper = out[out["class"] == "ADPUPA"]
        assert (upper.groupby("station").size() == 3).all()
    assert set(kept[1]["station"]) != set(kept[2]["station"])
    again, _ = ens.thin(frame, "prepbufr", 0.7, ens.stream_key(9, 1, "thin", 0), bin_degrees=30.0)
    pd.testing.assert_frame_equal(again, kept[1])
    # the draw is keyed by report identity, not row order
    shuffled = frame.sample(frac=1.0, random_state=3)
    shuffled.attrs = frame.attrs
    other, _ = ens.thin(shuffled, "prepbufr", 0.7, ens.stream_key(9, 1, "thin", 0), bin_degrees=30.0)
    assert set(other["station"]) == set(kept[1]["station"])


# --------------------------------------------------------------------------- deny
def test_deny_removes_types_classes_and_streams_from_every_member():
    frame = _reports(3000)
    out, removed = ens.deny(frame, "prepbufr", ["ADPUPA"])
    assert removed == 600 and "ADPUPA" not in set(out["class"]) and out.attrs == frame.attrs
    out, removed = ens.deny(frame, "prepbufr", ["type:187"])
    assert 187 not in set(out["type"]) and removed == int((frame["type"] == 187).sum())
    out, removed = ens.deny(frame, "prepbufr", ["stream:prepbufr"])
    assert len(out) == 0 and removed == len(frame) and list(out.columns) == list(frame.columns)
    out, removed = ens.deny(frame, "satwnd", ["class:sfcshp", "metop-b"])
    assert "SFCSHP" not in set(out["class"])
    spec = {"deny": ["adpupa", "class:SFCSHP"]}
    frames = [frame, _reports(100)]
    for member in (0, 1):
        out, record = ens.apply_member(frames, ["adpupa", "adpsfc"], spec, member)
        assert len(out[0]) == 0 and "SFCSHP" not in set(out[1]["class"])
        assert record["deny"]["adpupa"] == len(frame)


# --------------------------------------------------------------------------- perturbation
def test_perturbation_sigma_is_obsprocs_and_reproducible():
    table = ens.obs_error_table()
    obsproc = ObsErrTable.load()
    pressure = np.array([100000.0, 92500.0, 62000.0, 50000.0, 31000.0, 1500.0])
    for platform, fm in (("SOUND", 35), ("SYNOP", 12), ("SATOB", 88), ("DEFAULT", 0)):
        names = np.full(len(pressure), platform)
        for slot, key in (("t", "t"), ("u", "u"), ("p", "p")):
            expected = [obsproc.errors(fm, p)[key] for p in pressure]
            np.testing.assert_allclose(ens.sigma(table, names, slot, pressure), expected, rtol=1e-6)
    assert "obserr.txt" in table["source"] and "OBSPROC" in table["source"]
    frame = _reports(20000)
    key = ens.stream_key(3, 1, "perturb", 0)
    out, record = ens.perturb(frame, "prepbufr", 0.5, key, table)
    again, _ = ens.perturb(frame, "prepbufr", 0.5, key, table)
    pd.testing.assert_frame_equal(out, again)
    surface = (frame["class"] == "ADPSFC").to_numpy()
    sigma_t = ens.sigma(table, ens.row_platforms(frame, "prepbufr"), "t", ens.row_pressure(frame))
    z = (out["observation_t"].to_numpy(float) - frame["observation_t"].to_numpy(float)) / (0.5 * sigma_t)
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1.0) < 0.05
    np.testing.assert_allclose(sigma_t[surface], obsproc.errors(12, 100000.0)["t"])
    # humidity untouched; station pressure perturbed at the surface only (a sounding's pressure is its level)
    assert np.array_equal(out["observation_q"].to_numpy(), frame["observation_q"].to_numpy())
    upper = (frame["class"] == "ADPUPA").to_numpy()
    assert np.array_equal(out["observation_pres"].to_numpy()[upper], frame["observation_pres"].to_numpy()[upper])
    assert not np.array_equal(out["observation_pres"].to_numpy()[surface], frame["observation_pres"].to_numpy()[surface])
    assert out["observation_t"].dtype == frame["observation_t"].dtype
    assert record["observation_t"]["perturbed"] == len(frame)
    other, _ = ens.perturb(frame, "prepbufr", 0.5, ens.stream_key(3, 2, "perturb", 0), table)
    assert not np.array_equal(other["observation_t"].to_numpy(), out["observation_t"].to_numpy())


# --------------------------------------------------------------------------- refusals
def test_healda_refuses_background_members_and_aida_bounds_them():
    _, healda = earth2_run.resolve_model("healda-v2")
    with pytest.raises(ValueError, match="no background to vary"):
        earth2_run.analysis_ensemble("healda-v2", healda, T, [0, 1], background_members=True)
    spec = earth2_run.analysis_ensemble("healda-v2", healda, T, [0, 1], thin=0.5, perturb=1.0, deny=["amsua"])
    assert spec["thin"] == 0.5 and spec["deny"] == ["amsua"] and not spec["background_members"]
    _, aida = earth2_run.resolve_model("aida")
    spec = earth2_run.analysis_ensemble("aida", aida, T, [0, 1, 2], background_members=True)
    assert spec["background_mapping"] == {"0": 1, "1": 2, "2": 3}
    with pytest.raises(ValueError, match="50 perturbed members"):
        earth2_run.analysis_ensemble("aida", aida, T, list(range(51)), background_members=True)
    with pytest.raises(ValueError, match="takes IFS ENS members"):
        earth2_run.analysis_ensemble("aida", aida, T, [0, 1], background_members=True, background="gfs")
    # deny alone is a single analysis
    assert earth2_run.analysis_ensemble("aida", aida, T, [0], deny=["satwnd"]) == {"deny": ["satwnd"]}


def test_the_fetch_words_reach_run_model():
    from woof import fetch
    parser = argparse.ArgumentParser()
    fetch.register_cli(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["fetch", "--source", "earth2-aida", "--member", "0,1,2", "--da-obs-thin", "0.8",
                              "--da-obs-deny", "satwnd, ADPUPA", "--da-obs-perturb", "1", "--da-background-members",
                              "--seed", "42"])
    assert earth2_run.ensemble_arguments(args) == {"da_obs_thin": 0.8, "da_obs_deny": ("satwnd", "ADPUPA"),
                                                   "da_obs_perturb": 1.0, "da_background_members": True, "seed": 42}
    assert earth2_run.ensemble_arguments(parser.parse_args(["fetch", "--source", "earth2-aida"])) == {}


# --------------------------------------------------------------------------- runner: the member loop
@pytest.fixture
def runtime(monkeypatch):
    calls = {"model": []}
    modules = {name: ModuleType(name) for name in
               ("earth2studio", "earth2studio.data", "earth2studio.grids", "earth2studio.models",
                "earth2studio.models.da", "earth2studio.models.auto", "torch")}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    torch = modules["torch"]
    torch.device = lambda value: value
    torch.cuda = SimpleNamespace(synchronize=lambda: None)
    modules["earth2studio.grids"].infer_grid = lambda signature: "grid"
    modules["earth2studio.models.auto"].Package = lambda root, cache=False: root
    lead = np.array([np.timedelta64(-6, "h")])

    def signature(variables):
        return xr.DataArray(np.zeros((1, len(variables))), dims=("lead_time", "variable"),
                            coords={"lead_time": lead, "variable": variables})

    class IFS:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Model:
        assimilation_steps = 2

        @classmethod
        def load_model(cls, package, **kwargs):
            calls["loads"] = calls.get("loads", 0) + 1
            return cls()

        def to(self, device):
            return self

        def input_coords(self):
            return (signature(["z500", "t2m"]), signature(["sst"]),
                    *({"variable": [slot]} for slot in e2s_aida.SLOTS))

        def default_sources(self):
            return (IFS(source="google", member=1), "oisst",
                    *(None if slot == "windborne" else f"nnja-{slot}" for slot in e2s_aida.SLOTS))

        def __call__(self, background, sst, *frames):
            calls["model"].append((background, frames))
            return xr.DataArray(np.ones((1, 1, 2, 2, 2)), dims=("time", "lead_time", "variable", "lat", "lon"),
                                coords={"time": [T0], "lead_time": [np.timedelta64(0, "h")],
                                        "variable": ["z500", "t2m"], "lat": [10.0, 0.0], "lon": [0.0, 90.0]})

    modules["earth2studio.models.da"].AIDA = Model
    modules["earth2studio.data"].fetch_data = lambda source, time, variable, lead_time, target_grid: source

    def fetch_dataframes(requests, time):
        frames = []
        for source, _ in requests:
            frame = _reports(400, seed=len(frames)) if source == "nnja-adpsfc" else pd.DataFrame({"x": range(3)})
            frames.append(frame)
        calls["fetched"] = frames
        return frames

    modules["earth2studio.data"].fetch_dataframes = fetch_dataframes

    class Writer:
        def __init__(self, output, members, seed, workers, seeds=None, attributes=None):
            calls["writer"] = dict(members=members, seed=seed, seeds=seeds)
            calls["written"] = []

        def add_array(self, array):
            pass

        def write(self, array):
            calls["written"].append(array)

        def close(self):
            return ["frames"]

    monkeypatch.setattr(earth2_runner, "ParallelFrames", Writer)
    return calls


def _request(tmp_path, members, spec=None):
    _, row = earth2_run.resolve_model("aida")
    obs = earth2_run.analysis_observations("aida", row, datetime(2026, 11, 5))
    request = {"model_class": "AIDA", "init": "2026-11-05T00:00:00", "observations": obs, "members": members,
               "seed": 0, "output": str(tmp_path / "out.nc"), "loader_kwargs": {"assimilation_steps": 2},
               "package_root": str(tmp_path), "cuda_only": "aida: " + row["cuda_only"]}
    if spec is not None:
        request["ensemble"] = spec
    return request


def test_the_runner_loads_once_and_loops_the_members(runtime, tmp_path):
    _, row = earth2_run.resolve_model("aida")
    plain = earth2_runner.assimilate(_request(tmp_path, [0]), 2, 0.0, None, lambda *_: None, "cuda")
    control_background, control_frames = runtime["model"][0]
    assert "ensemble" not in plain and runtime["writer"]["seeds"] is None
    runtime["model"].clear()
    spec = earth2_run.analysis_ensemble("aida", row, datetime(2026, 11, 5), [0, 1, 2], thin=0.5, perturb=1.0,
                                        background_members=True, seed=21)
    result = earth2_runner.assimilate(_request(tmp_path, [0, 1, 2], spec), 2, 0.0, None, lambda *_: None, "cuda")
    assert runtime["loads"] == 2 and len(runtime["model"]) == 3  # one load per run, one call per member
    backgrounds = [call[0] for call in runtime["model"]]
    assert backgrounds[0].kwargs == {"source": "google", "member": 1}
    assert [b.kwargs["member"] for b in backgrounds[1:]] == [2, 3]
    # member 0's frames are the fetched frames themselves
    slot = e2s_aida.SLOTS.index("adpsfc")
    assert all(a is b for a, b in zip(runtime["model"][0][1], runtime["fetched_frames"]
                                      if "fetched_frames" in runtime else runtime["model"][0][1]))
    assert len(runtime["model"][1][1][slot]) < len(runtime["model"][0][1][slot])
    assert [int(a["ensemble"].values[0]) for a in runtime["written"]] == [0, 1, 2]
    seeds = runtime["writer"]["seeds"]
    assert seeds[0] == 0 and seeds[1:] == [item["seed"] for item in spec["member_plan"][1:]]
    record = result["ensemble"]
    assert record["execution"] == "loop" and record["base_seed"] == 21
    assert [m["member"] for m in record["members"]] == [0, 1, 2]
    assert record["members"][1]["noise_ids"] == {"thin": "21/1/0", "perturb": "21/1/1"}
    assert record["members"][1]["background"]["ens_member"] == 2
    assert record["members"][1]["thin"]["adpsfc"]["kept"] < record["members"][1]["thin"]["adpsfc"]["reports"]


def test_a_planned_background_takes_the_members_ens_member(monkeypatch):
    calls = []
    modules = {name: ModuleType(name) for name in ("earth2studio", "earth2studio.data", "earth2studio.lexicon")}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    modules["earth2studio.lexicon"].IFSLexicon = SimpleNamespace(VOCAB={"t2m": "2t", "z500": "z::500"})

    class Source:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
    modules["earth2studio.data"].IFS_ENS_FX = Source

    def fetch_data(source, time, variable, lead_time, target_grid):
        calls.append(source.kwargs)
        leads = np.asarray(lead_time)
        return xr.DataArray(np.zeros((1, len(leads), len(variable), 2, 2)),
                            dims=("time", "lead_time", "variable", "lat", "lon"),
                            coords={"time": time, "lead_time": leads, "variable": list(variable),
                                    "lat": [10.0, 0.0], "lon": [0.0, 90.0]})
    _, row = earth2_run.resolve_model("aida")
    obs = earth2_run.analysis_observations("aida", row, T)
    lead = np.array([np.timedelta64(-6, "h")]).astype("timedelta64[ns]")
    signature = lambda names: xr.DataArray(np.zeros((1, len(names))), dims=("lead_time", "variable"),
                                           coords={"lead_time": lead, "variable": names})
    background, record = earth2_runner._aida_member_background(
        obs, [signature(["z500", "t2m"]), signature(["sst"])], [None], np.array([np.datetime64(T)], "datetime64[ns]"),
        lead, fetch_data, lambda sig: "grid", 7)
    assert calls == [{"source": "google", "member": 7}] and record["ens_member"] == 7
    assert "sst" not in record and background.shape == (1, 1, 2, 2, 2)


# --------------------------------------------------------------------------- outputs and handoffs
def test_member_frames_are_named_like_the_forecast_rows_members(tmp_path):
    submitted = []
    writer = earth2_runner.ParallelFrames(str(tmp_path / "earth2-aida-20261105T0740.nc"), [0, 1, 2], 0, 1,
                                          [0, 11, 22])
    writer.executor.shutdown()
    writer.executor = SimpleNamespace(submit=lambda fn, path, *args: submitted.append((Path(path).name, args[3],
                                                                                        args[4])) or
                                    SimpleNamespace(result=lambda: None))
    frame = xr.DataArray(np.zeros((3, 1, 1, 2, 2, 2)), dims=("ensemble", "time", "lead_time", "variable", "lat", "lon"),
                         coords={"ensemble": [0, 1, 2], "time": [T0], "lead_time": [np.timedelta64(0, "h")],
                                 "variable": ["z500", "t2m"], "lat": [1.0, 0.0], "lon": [0.0, 1.0]})
    for index in range(3):
        writer.write(frame.isel(ensemble=[index]))
    assert submitted == [(f"earth2-aida-20261105T0740-m{m:04d}-f0000.nc", m, s) for m, s in ((0, 0), (1, 11), (2, 22))]


def _ensemble_folder(root, members=(0, 1, 2), deny=()):
    from netCDF4 import Dataset
    _, row = earth2_run.resolve_model("aida")
    root.mkdir(parents=True)
    plan = {item["member"]: item["seed"] for item in ens.member_plan(5, members)}
    files = []
    for member in members:
        path = root / f"earth2-aida-20261105T0740-m{member:04d}-f0000.nc"
        seed = 0 if member == 0 else plan[member]
        with Dataset(path, "w") as frame:
            frame.setncattr("earth2_member", member)
            frame.setncattr("earth2_generation_seed", seed)
        data = path.read_bytes()
        files.append({"path": str(path), "member": member, "lead_hours": 0, "seed": seed,
                      "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    donor = root / "donor.nc"
    donor.write_bytes(b"donor")
    spec = earth2_run.analysis_ensemble("aida", row, T, list(members), thin=0.8, seed=5, deny=deny)
    receipt = {"schema": "gpuwm-earth2-fetch-v2", "source": "earth2-aida", "model": "aida", "model_row": row,
               "model_table_sha256": hashlib.sha256(earth2_run.TABLE.read_bytes()).hexdigest(),
               "initial_condition_source": "nnja", "cycle": T.isoformat(), "hours": 0, "forecast_start_hour": 0,
               "area": None, "members": list(members), "forecast": [item["path"] for item in files],
               "donor": {"analysis": str(donor), "sha256": hashlib.sha256(b"donor").hexdigest(),
                         "supplements": {"physical_analysis_surface_data": str(donor)}, "profile": row["profile"]},
               "runner": {"files": files, "seed": 0, "weights": {}, "output": str(root / "earth2-aida-20261105T0740.nc")},
               "analysis_ensemble": earth2_run.ensemble_receipt(spec, None)}
    (root / earth2_run.RECEIPT).write_text(json.dumps(receipt))
    earth2_run.publish_handoffs(receipt, root)
    return root, receipt


def test_the_wrf_member_handoff_takes_a_minute_analysis_member(tmp_path):
    root, _ = _ensemble_folder(tmp_path / "ens")
    handoff = json.loads((root / "member-0002" / "prep-arguments.json").read_text())
    assert handoff["cycle"] == "2026-11-05T07:40" and handoff["member"] == "2"
    assert handoff["argv"][handoff["argv"].index("--input-list") + 1] == str(root / "inputs-m0002.txt")
    verified = earth2_run.verify_handoff({"source": "earth2-aida", "member": "2", "cycle": "2026-11-05T07:40"},
                                         handoff, out=tmp_path / "verified")
    assert verified["member"] == "2" and verified["files"][0]["path"].endswith("-m0002-f0000.nc")
    from woof.prep_handoff import preparation_arguments
    assert preparation_arguments(handoff) == handoff["argv"]


def test_a_member_is_adopted_from_a_handed_folder_never_from_its_own(tmp_path):
    root, receipt = _ensemble_folder(tmp_path / "ens")
    _, row = earth2_run.resolve_model("aida")
    common = dict(model_id="aida", row=row, cycle=T, hours=0, crop=None, ic_source="nnja",
                  forecast_start_hour=0)
    # a plain request in the ensemble's own folder does not take member 0 as its analysis
    assert earth2_run.reuse_completed(root=root, out=root, members=[0], **common) is None
    adopted = earth2_run.reuse_completed(root=root, out=tmp_path / "m2", members=[2], **common)
    assert adopted["members"] == [2] and adopted["analysis_ensemble"] == receipt["analysis_ensemble"]
    assert json.loads((tmp_path / "m2" / "prep-arguments.json").read_text())["member"] == "2"
    # the same ensemble request reuses its folder; another one does not
    same = earth2_run.ensemble_identity(earth2_run.analysis_ensemble("aida", row, T, [0, 1, 2], thin=0.8, seed=5))
    assert earth2_run.reuse_completed(root=root, out=root, members=[0, 1, 2], analysis_ensemble=same, **common)
    other = dict(same, base_seed=6)
    assert earth2_run.reuse_completed(root=root, out=root, members=[0, 1, 2], analysis_ensemble=other, **common) is None


def test_hex_members_take_the_analysis_members_from_the_handed_folder(tmp_path):
    from woof.hex import regional_ensemble
    from woof.hex.init_sources import generation_reuse, load_table, resolve_source
    from woof.hex.member_spec import parse_member_spec
    root, _ = _ensemble_folder(tmp_path / "ens")
    table = load_table()
    row = resolve_source(table, "earth2-aida")
    refs = parse_member_spec("m0000-m0002", row, table)
    assert [ref.number for ref in refs] == [0, 1, 2] and refs[1].tag == "m0001"
    assert generation_reuse(row, datetime(2026, 11, 5, 7, 40, tzinfo=timezone.utc), 2, [root]) == root.absolute()
    assert generation_reuse(row, datetime(2026, 11, 5, 7, 40, tzinfo=timezone.utc), 3, [root]) is None
    # --earth2-input is one folder (upstream 1.2.10's regional door; sync decision)
    args = argparse.Namespace(earth2_input=root, earth2_ic_source=None)
    requests = [{"key": ref.key, "row": ref.row, "member": ref.number, "member_tag": ref.tag,
                 "source_cycle": regional_ensemble._stamp_cycle(T), "lead_hours": 0,
                 "work_dir": str(tmp_path / "run" / "members" / ref.key)} for ref in refs]
    regional_ensemble._ml_members(args, requests, table, tmp_path / "run")
    ml = requests[2]["ml"]
    assert ml["analysis_ensemble"] and ml["seed"] is None and ml["inference_cycle"] == "2026-11-05T07:40"
    assert ml["earth2_input"] == [str(root.absolute())] and requests[2]["parent_family"] == "ai"
    argv = regional_ensemble.member_argv(args, requests[2], [], argparse.ArgumentParser())
    assert "--source=earth2-aida" in argv and "--cycle=2026-11-05T07:40" in argv and "--member=2" in argv
    assert f"--earth2-input={root.absolute()}" in argv
    assert regional_ensemble._cycle_parse("2026-11-05T07:40") == datetime(2026, 11, 5, 7, 40, tzinfo=timezone.utc)


def test_the_member_preparation_cycle_may_carry_the_minute(monkeypatch, tmp_path):
    from woof import member_prep, prep_handoff
    assert member_prep.cycle_label(T) == "20261105T0740Z" and member_prep.cycle_label(datetime(2026, 11, 5)) == \
        "20261105T00Z"
    assert member_prep.cycle_stamp(T) == "2026-11-05T07:40:00Z"
    assert member_prep.cycle_stamp(datetime(2026, 11, 5, 6)) == "2026-11-05T06:00:00Z"
    seen = {}

    def prepare(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")
    monkeypatch.setattr(member_prep, "prepare_member", prepare)
    handoff = {"argv": ["--input-list", str(tmp_path / "list.txt")], "member_set": GRAMMAR, "member": "c00",
               "cycle": "2026-11-05T07:40",
               "member_prep": {"set": GRAMMAR, "member": "c00", "cycle": "2026-11-05T07:40", "steps": [0],
                               "inputs": str(tmp_path), "output": str(tmp_path), "input_list_after": "x"}}
    with pytest.raises(RuntimeError, match="stop"):
        prep_handoff.preparation_arguments(handoff)
    assert seen["cycle"] == T


# --------------------------------------------------------------------------- spread-skill
def _tool():
    path = Path(__file__).resolve().parents[1] / "tools" / "earth2_da_spread_skill.py"
    spec = importlib.util.spec_from_file_location("earth2_da_spread_skill", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_spread_skill_of_a_synthetic_ensemble(tmp_path):
    tool = _tool()
    lat = np.linspace(90, -90, 19)
    lon = np.arange(0, 360, 10.0)
    rng = np.random.default_rng(4)
    truth = 280 + rng.normal(0, 3, (19, 36))
    frames = []
    for member in range(8):
        values = truth + rng.normal(0, 1.0, truth.shape)
        frames.append(xr.Dataset({"t2m": (("lat", "lon"), values), "t500": (("lat", "lon"), values - 30)},
                                 coords={"lat": lat, "lon": lon}))
    n = 4000
    reports = pd.DataFrame({"type": np.r_[np.full(n, 181), np.full(n, 120)],
                            "variable": "t", "lat": rng.uniform(-80, 80, 2 * n), "lon": rng.uniform(0, 360, 2 * n),
                            "pres": np.r_[np.full(n, 100000.0), np.full(n, 50000.0)]})
    grid = xr.DataArray(truth, coords={"lat": lat, "lon": lon}, dims=("lat", "lon"))
    exact = tool.bilinear(grid.values, lat, lon, reports["lat"], reports["lon"])
    reports["observation"] = exact - np.r_[np.zeros(n), np.full(n, 30.0)] + rng.normal(0, 0.5, 2 * n)
    scores = tool.score(frames, tool.report_sets(reports))
    surface = scores["surface_t2m"]
    assert surface["n"] == n and surface["members"] == 8
    # members scatter 1 K about the truth at the grid points; bilinear weights shrink that between them
    assert 0.6 < surface["spread"] < 1.05 and surface["rmse_mean"] < 1.0
    assert scores["sonde_t_500"]["n"] == n and scores["sonde_u"] == {"n": 0}
    assert np.isclose(tool.bilinear(grid.values, lat, lon, [lat[3]], [lon[5]])[0], truth[3, 5])


# --------------------------------------------------------------------------- review fixes
def test_a_reports_stratum_does_not_depend_on_the_order_of_its_rows():
    # Soundings that drift across a 10 degree box between levels: the box comes from a canonical row.
    rows = []
    for index in range(400):
        for level, pressure in enumerate((85000.0, 50000.0, 25000.0)):
            rows.append({"time": pd.Timestamp("2026-11-05T07:30"), "station": f"U{index:04d}", "class": "ADPUPA",
                         "type": 120.0, "pres": pressure, "lat": 9.0 + 0.9 * level + (index % 3) * 0.01,
                         "lon": 9.5 + 0.4 * level, "observation_t": 250.0})
    frame = pd.DataFrame(rows)
    key = ens.stream_key(4, 1, "thin", 0)
    kept, record = ens.thin(frame, "prepbufr", 0.5, key)
    for seed in (1, 2, 3):
        shuffled = frame.sample(frac=1.0, random_state=seed)
        again, other = ens.thin(shuffled, "prepbufr", 0.5, key)
        assert set(again["station"]) == set(kept["station"]) and other["strata"] == record["strata"]
        ids, _ = ens.report_ids(shuffled)
        first = ens.canonical_rows(shuffled, ids)
        codes, _ = ens.strata(shuffled, first, "prepbufr", ens.BIN_DEGREES)
        assert len(set(codes)) == record["strata"]


def test_a_plain_request_never_adopts_a_deny_folder_and_adopts_noise_members_on_record(tmp_path, request_capture):
    _, row = earth2_run.resolve_model("aida")
    common = dict(model_id="aida", row=row, cycle=T, hours=0, crop=None, ic_source="nnja", forecast_start_hour=0)
    denied, _ = _ensemble_folder(tmp_path / "denied", deny=("satwnd",))
    for members in ([0], [2]):
        assert earth2_run.reuse_completed(root=denied, out=tmp_path / f"d{members[0]}", members=members,
                                          **common) is None
    noise, _ = _ensemble_folder(tmp_path / "noise")
    control = earth2_run.reuse_completed(root=noise, out=tmp_path / "c", members=[0], **common)
    assert control["adopted_analysis_members"]["control"] == [0]
    assert control["adopted_analysis_members"]["ensemble_members"] == []
    member = earth2_run.reuse_completed(root=noise, out=tmp_path / "m", members=[2], **common)
    assert member["adopted_analysis_members"] == {"control": [], "ensemble_members": [2], "from": str(noise)}
    # with nothing to adopt, a plain member past 0 is not a deterministic analysis to make
    with pytest.raises(ValueError, match="an analysis has one member"):
        request_capture("lone", model="earth2-aida", member="2")


def test_deny_refuses_unknown_prefixes_and_tokens_that_match_nothing():
    _, row = earth2_run.resolve_model("aida")
    with pytest.raises(ValueError, match="unknown prefix 'platform'"):
        earth2_run.analysis_ensemble("aida", row, T, [0], deny=["platform:SYNOP"])
    with pytest.raises(ValueError, match="unknown prefix"):
        ens.deny(_reports(10), "prepbufr", ["kind:x"])
    frames = [_reports(200), _reports(50)]
    with pytest.raises(ValueError, match="matched no report in any stream"):
        ens.apply_member(frames, ["adpsfc", "adpupa"], {"deny": ["ADPUPA", "type:999"]}, 0)
    out, record = ens.apply_member(frames, ["adpsfc", "adpupa"], {"deny": ["ADPUPA"]}, 0)
    assert record["deny"] == {"adpsfc": 600, "adpupa": 650}  # the token also names the adpupa stream


def test_streams_are_left_unfetched_only_when_every_token_names_one():
    streams = ["prepbufr", "gpsro", "satwnd", "amsua"]
    assert ens.denied_streams(["satwnd", "stream:GPSRO"], streams) == ["gpsro", "satwnd"]
    # The other token has to see prepbufr's rows: it matches there, or is refused
    for other in ("ADPUPA", "class:amsua", "120", "none"):
        assert ens.denied_streams(["prepbufr", other], streams) == []
    assert ens.denied_streams(streams, streams) == [] == ens.denied_streams([], streams)  # one must be left


def test_a_stream_that_was_not_loaded_gives_the_same_set_as_an_emptied_one():
    frame, spec = _reports(200), {"deny": ["satwnd"]}
    loaded, _ = ens.apply_member([frame, _reports(50)], ["prepbufr", "satwnd"], spec, 0)
    out, record = ens.apply_member([frame, None], ["prepbufr", "satwnd"], spec, 0, ["satwnd"])
    pd.testing.assert_frame_equal(out[0], loaded[0])
    assert out[1] is None and len(loaded[1]) == 0 and record["deny"]["satwnd"] == "not loaded"


def test_a_perturbation_that_perturbs_nothing_is_refused():
    spec = {"base_seed": 1, "perturb": 1.0, "obs_error_table": ens.obs_error_table(), "deny": []}
    radiances = pd.DataFrame({"lat": [1.0, 2.0], "lon": [3.0, 4.0], "observation": [250.0, 251.0]})
    with pytest.raises(ValueError, match="no conventional temperature"):
        ens.apply_member([radiances], ["1bamua"], spec, 1)
    out, record = ens.apply_member([radiances, _reports(50)], ["1bamua", "adpsfc"], spec, 1)
    assert set(record["perturb"]) == {"adpsfc"}


def test_spread_skill_leaves_out_reports_off_a_regional_frame():
    tool = _tool()
    lat = np.array([50.0, 45.0, 40.0])
    lon = np.array([350.0, 355.0, 0.0, 5.0])
    values = np.arange(12.0).reshape(3, 4)
    got = tool.bilinear(values, lat, lon, [45.0, 45.0, 60.0, 45.0, 45.0], [355.0, -2.5, 45.0, 20.0, 340.0])
    assert got[0] == values[1, 1] and np.isclose(got[1], (values[1, 1] + values[1, 2]) / 2)
    assert np.isnan(got[2:]).all()  # north of the frame, east of it, and west (no wrap on a regional axis)
    world = np.arange(36.0)[None, :].repeat(3, axis=0)
    wrapped = tool.bilinear(world, lat, np.arange(0, 360, 10.0), [45.0], [355.0])
    assert np.isclose(wrapped[0], 17.5)  # global: 350 to 0 wraps
    stats = tool.spread_skill(np.array([[1.0, np.nan], [2.0, np.nan]]), np.array([1.5, 3.0]))
    assert stats["n"] == 1


def test_member_zero_keeps_the_row_seed_in_any_member_order(request_capture):
    request = request_capture("order", model="earth2-aida", member="2,0", da_obs_thin=0.8, seed=11)
    spec = request["ensemble"]
    plan = {item["member"]: item["seed"] for item in spec["member_plan"]}
    plain = request_capture("plain0", model="earth2-aida")
    assert spec["control_seed"] == plain["seed"] != request["seed"]
    assert earth2_runner._frame_seeds(request, spec) == [plan[2], plain["seed"]]


def test_a_negative_seed_is_refused():
    _, row = earth2_run.resolve_model("aida")
    with pytest.raises(ValueError, match="non-negative integer"):
        earth2_run.analysis_ensemble("aida", row, T, [0, 1], thin=0.5, seed=-1)


def test_hex_cycle_words_keep_a_minute():
    from woof.hex import packaged_intermediate
    argv = packaged_intermediate.fetch_argv({"engine_source_id": "earth2-aida"}, T, (0,), Path("g"))
    assert argv[argv.index("--cycle") + 1] == "2026-11-05T07:40"
    hourly = packaged_intermediate.fetch_argv({"engine_source_id": "gfs"}, datetime(2026, 11, 5, 6), (0, 6), Path("g"))
    assert hourly[hourly.index("--cycle") + 1] == "2026-11-05T06"


# --------------------------------------------------------------------------- --da-inflate (opt-in)
def test_inflate_is_off_by_default_and_named_only_when_given():
    _, row = earth2_run.resolve_model("aida")
    plain = earth2_run.analysis_ensemble("aida", row, T, [0, 1, 2], thin=0.5, seed=3)
    inflated = earth2_run.analysis_ensemble("aida", row, T, [0, 1, 2], thin=0.5, seed=3, inflate=2.5)
    assert "inflate" not in plain and "inflate" not in earth2_run.ensemble_identity(plain)
    assert inflated["inflate"] == 2.5 and earth2_run.ensemble_identity(inflated) == dict(
        earth2_run.ensemble_identity(plain), inflate=2.5)
    assert earth2_runner._member_runs({"members": [0, 1, 2]}, plain) == [(0, 0, True), (1, 1, True), (2, 2, True)]


@pytest.mark.parametrize("words,match", [({"inflate": 2.0}, "give --da-obs-thin"),
                                         ({"thin": 0.5, "inflate": 0.0}, "positive factor other than 1"),
                                         ({"thin": 0.5, "inflate": -1.0}, "positive factor other than 1"),
                                         ({"thin": 0.5, "inflate": 1.0}, "1 changes nothing"),
                                         ({"thin": 0.5, "inflate": float("inf")}, "finite positive factor")])
def test_inflate_refusals(words, match):
    _, row = earth2_run.resolve_model("aida")
    with pytest.raises(ValueError, match=match):
        earth2_run.analysis_ensemble("aida", row, T, [0, 1], **words)


def test_a_forecast_row_refuses_inflate(request_capture, tmp_path):
    with pytest.raises(ValueError, match="--da-inflate"):
        earth2_run.run_model(model="earth2-fcn3", cycle=datetime(2026, 11, 5), hours=6, area=None,
                             out=tmp_path / "fcn3", prepare_only=True, da_inflate=2.0)


def test_the_fetch_word_inflate_reaches_run_model():
    from woof import fetch
    parser = argparse.ArgumentParser()
    fetch.register_cli(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["fetch", "--source", "earth2-aida", "--member", "0,1", "--da-obs-thin", "0.8",
                              "--da-inflate", "3"])
    assert earth2_run.ensemble_arguments(args) == {"da_obs_thin": 0.8, "da_inflate": 3.0}


def _counting_model(runtime):
    model = sys.modules["earth2studio.models.da"].AIDA
    plain = model.__call__

    def call(self, background, sst, *frames):
        return plain(self, background, sst, *frames) * float(len(runtime["model"]))  # call k gives k
    model.__call__ = call


def test_inflate_scales_members_about_the_control_and_keeps_member_zero(runtime, tmp_path):
    _counting_model(runtime)
    _, row = earth2_run.resolve_model("aida")
    words = dict(thin=0.5, seed=21)
    plain = earth2_run.analysis_ensemble("aida", row, datetime(2026, 11, 5), [0, 1, 2], **words)
    earth2_runner.assimilate(_request(tmp_path, [0, 1, 2], plain), 2, 0.0, None, lambda *_: None, "cuda")
    before = [a.values.copy() for a in runtime["written"]]
    runtime["model"].clear()
    spec = earth2_run.analysis_ensemble("aida", row, datetime(2026, 11, 5), [0, 1, 2], inflate=2.0, **words)
    result = earth2_runner.assimilate(_request(tmp_path, [0, 1, 2], spec), 2, 0.0, None, lambda *_: None, "cuda")
    after = [a.values for a in runtime["written"]]
    assert np.array_equal(after[0], before[0])  # the control, bit for bit
    for got, was in zip(after[1:], before[1:]):
        assert np.array_equal(got, before[0] + 2.0 * (was - before[0]))
    assert [m["member"] for m in result["ensemble"]["members"]] == [0, 1, 2]


def test_inflate_runs_the_control_unwritten_when_it_is_not_requested(runtime, tmp_path):
    _counting_model(runtime)
    _, row = earth2_run.resolve_model("aida")
    spec = earth2_run.analysis_ensemble("aida", row, datetime(2026, 11, 5), [2, 1], thin=0.5, seed=21, inflate=3.0)
    assert earth2_runner._member_runs({"members": [2, 1]}, spec) == [(0, 0, False), (0, 2, True), (1, 1, True)]
    result = earth2_runner.assimilate(_request(tmp_path, [2, 1], spec), 2, 0.0, None, lambda *_: None, "cuda")
    assert len(runtime["model"]) == 3 and len(runtime["written"]) == 2
    assert [float(a.values.flat[0]) for a in runtime["written"]] == [1 + 3 * (2 - 1), 1 + 3 * (3 - 1)]
    assert [int(a["ensemble"].values[0]) for a in runtime["written"]] == [0, 1]
    assert [m["member"] for m in result["ensemble"]["members"]] == [2, 1]
    assert result["ensemble"]["inflate"] == {"alpha": 3.0, "about": "member 0 (the control)",
                                             "control_written": False}


def test_spread_skill_gross_error_check_is_opt_in_and_uses_obsproc_sigma():
    # Sonde u reports up to 249 m/s (bad decodes) inflated the O-A RMS; --gross-error K drops |O-A| > K sigma_o.
    from woof.obs.obserr_wrfda import ObsErrTable
    tool = _tool()
    lat, lon = np.linspace(90, -90, 19), np.arange(0, 360, 10.0)
    rng = np.random.default_rng(9)
    frames = [xr.Dataset({"u500": (("lat", "lon"), 10 + rng.normal(0, 0.5, (19, 36))),
                          "t2m": (("lat", "lon"), 285 + rng.normal(0, 0.5, (19, 36)))},
                         coords={"lat": lat, "lon": lon}) for _ in range(4)]
    n = 200
    sonde = pd.DataFrame({"type": 220, "variable": "u", "lat": rng.uniform(-60, 60, n),
                          "lon": rng.uniform(0, 350, n), "pres": 50000.0, "observation": 10 + rng.normal(0, 1, n)})
    sonde.loc[:4, "observation"] = 249.0
    surface = pd.DataFrame({"type": 181, "variable": "t", "lat": rng.uniform(-60, 60, n),
                            "lon": rng.uniform(0, 350, n), "pres": np.r_[np.full(n - 1, 100000.0), np.nan],
                            "observation": 285 + rng.normal(0, 1, n)})
    surface.loc[n - 2:, "observation"] = 330.0  # one with a pressure, one without
    sets = tool.report_sets(pd.concat([sonde, surface], ignore_index=True))
    plain = tool.score(frames, sets)
    checked = tool.score(frames, sets, gross=5.0)
    assert "gross_rejected" not in plain["sonde_u"] and plain["sonde_u"]["rmse_mean"] > 30
    assert checked["sonde_u"]["gross_rejected"] == 5 and checked["sonde_u"]["n"] == n - 5
    assert checked["sonde_u_500"]["gross_rejected"] == 5 and checked["sonde_u"]["rmse_mean"] < 2
    assert checked["surface_t2m"]["gross_rejected"] == 1 and checked["surface_t2m"]["n"] == n - 1
    sigma = tool.obs_sigma("sonde_u", sets["sonde_u"].head(1))
    assert sigma[0] == ObsErrTable.load().errors(35, 50000.0)["u"]
    assert tool.obs_sigma("sonde_q", sets["sonde_u"]) is None


def test_spread_skill_obs_error_is_opt_in_and_adds_obsproc_sigma():
    from woof.obs.obserr_wrfda import ObsErrTable
    tool = _tool()
    lat, lon = np.linspace(90, -90, 19), np.arange(0, 360, 10.0)
    rng = np.random.default_rng(5)
    frames = [xr.Dataset({"u500": (("lat", "lon"), 10 + rng.normal(0, 0.5, (19, 36))),
                          "q500": (("lat", "lon"), 0.002 + rng.normal(0, 1e-4, (19, 36)))},
                         coords={"lat": lat, "lon": lon}) for _ in range(4)]
    n = 300
    sonde = pd.DataFrame({"type": np.r_[np.full(n, 220), np.full(n, 120)], "variable": ["u"] * n + ["q"] * n,
                          "lat": rng.uniform(-60, 60, 2 * n), "lon": rng.uniform(0, 350, 2 * n), "pres": 50000.0,
                          "observation": np.r_[10 + rng.normal(0, 3, n), 0.002 + rng.normal(0, 3e-4, n)]})
    sets = tool.report_sets(sonde)
    plain = tool.score(frames, sets)
    added = tool.score(frames, sets, obs_error=True)
    assert "spread_total" not in plain["sonde_u"] and "spread_total" not in added["sonde_q"]
    sigma = ObsErrTable.load().errors(35, 50000.0)["u"]
    got = added["sonde_u_500"]
    assert np.isclose(got["sigma_o_rms"], sigma, atol=1e-4)
    assert np.isclose(got["spread_total"], np.hypot(got["spread"], sigma), atol=1e-3)
    assert np.isclose(got["spread_total_over_rmse"], got["spread_total"] / got["rmse_mean"], atol=1e-3)
    assert {k: v for k, v in added["sonde_u"].items() if k in plain["sonde_u"]} == plain["sonde_u"]


def test_spread_skill_member_weights_are_default_when_given_and_equal_masses_change_nothing():
    tool = _tool()
    rng = np.random.default_rng(4)
    model = rng.normal(size=(5, 300))
    observed = rng.normal(size=300)
    base = tool.spread_skill(model, observed)
    assert tool.spread_skill(model, observed, weights=[3.0] * 5) == base
    skewed = tool.spread_skill(model, observed, weights=[1, 1, 1, 1, 6.0])
    assert skewed["rmse_mean"] != base["rmse_mean"] and skewed["spread"] != base["spread"]
    n_eff = 1 / np.sum((np.array([1, 1, 1, 1, 6.0]) / 10) ** 2)
    assert skewed["spread_adjusted"] == pytest.approx(skewed["spread"] * np.sqrt(1 + 1 / n_eff), abs=1e-3)
