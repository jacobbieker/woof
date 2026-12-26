"""AIDA (WindBorne WeatherMesh-5c with AIDA) as an Earth2Studio analysis row, and WIS2 as its slots.

No optional runtime, model, download or device is used: Earth2Studio and torch are
stand-ins; numpy, pandas, pyarrow and xarray are real.
"""
from datetime import datetime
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


def _row():
    return earth2_run.resolve_model("aida")


def test_the_row_is_an_attributed_cc_by_analysis_with_a_named_metal_refusal():
    model_id, row = _row()
    assert model_id == "aida" and row["kind"] == "assimilation" and row["earth2studio_class"] == "AIDA"
    assert row["weights"]["licence"] == "CC BY 4.0" and row["licence_class"] == "permissive"
    assert "WindBorne Systems" in row["licence_note"] and "NOTICE.md" in row["licence_note"]
    assert "Triton" in row["cuda_only"] and "Metal" in row["cuda_only"]
    assert row["observations"]["slots"] == list(e2s_aida.SLOTS)
    assert row["observations"]["wis2_streams"] == list(e2s_aida.WIS2_STREAMS)
    assert len(row["channels"]) == 135 and row["channels"][:2] == ["z10", "z30"]
    from woof.earth2_licensing import attribution
    assert "windborne/weathermesh-5c" in attribution(model_id, row)


def test_the_extra_is_cu13_only_never_ncepbufr_and_keeps_the_recipe_torch():
    from woof import earth2_env
    table = earth2_env.table()
    assert "da-aida" in table["extra_substitutes"]["cu13"] and "da-aida" not in table["extra_substitutes"]["cu12"]
    packages = table["extra_substitutes"]["cu13"]["da-aida"]
    assert any("windborne/weathermesh-5c.git@b27c3151" in p for p in packages)
    assert not any("ncepbufr" in p.lower() for p in packages)
    torch_pin = next(a for c in earth2_env.runtime()["install_recipes"]["cu13"]["commands"]
                     for a in c.split() if a.startswith("torch=="))
    assert table["extra_overrides"]["cu13"]["da-aida"] == [torch_pin]
    assert f"earth2studio[data]=={earth2_env.pinned_version()}" in packages


def test_the_build_passes_the_override_file_to_the_earth2studio_install(monkeypatch, tmp_path):
    from woof import earth2_env
    monkeypatch.setenv(earth2_env.ROOT_ENV, str(tmp_path))
    monkeypatch.setenv(earth2_env.RECIPE_ENV, "cu13")
    monkeypatch.setattr(earth2_env, "_uv", lambda *a: "uv")
    monkeypatch.setattr(earth2_env, "_compiler_toolkit", lambda *a: None)
    ran = []
    monkeypatch.setattr(earth2_env, "_run", lambda argv, log, env=None: ran.append(list(map(str, argv))))
    result = earth2_env._build_python(("da-aida",), None, tmp_path / "log")
    install = next(a for a in ran if any(x.startswith("earth2studio") for x in a))
    override = install[install.index("--override") + 1]
    assert Path(override).read_text() == "torch==2.14.1\n" and result["overrides"] == ["torch==2.14.1"]
    assert not any("--override" in a for a in ran if a is not install)


@pytest.mark.parametrize("hour,steps,lead,window", [(0, 2, -6, [-5, 2]), (12, 2, -6, [-5, 2]),
                                                    (3, 3, -9, [-8, 2]), (21, 3, -9, [-8, 2])])
def test_the_update_count_puts_the_background_on_an_ifs_ens_cycle(hour, steps, lead, window):
    model_id, row = _row()
    obs = earth2_run.analysis_observations(model_id, row, datetime(2026, 11, 5, hour))
    assert (obs["assimilation_steps"], obs["background_lead_hours"], obs["window_hours"]) == (steps, lead, window)
    assert (datetime(2026, 11, 5, hour).hour + lead) % 6 == 0


def test_an_analysis_off_the_three_hour_clock_takes_two_updates_from_a_planned_background():
    model_id, row = _row()
    obs = earth2_run.analysis_observations(model_id, row, datetime(2026, 11, 5, 1))
    plan = obs["background_plan"]
    assert obs["assimilation_steps"] == 2 and (plan["init"], plan["leads_hours"]) == ("2026-11-04T18:00:00", [0, 3])


def test_a_zoned_cycle_is_ruled_on_its_utc_hour():
    from datetime import timedelta, timezone
    model_id, row = _row()
    cycle = datetime(2026, 11, 5, 1, tzinfo=timezone(timedelta(hours=1)))
    assert earth2_run.analysis_observations(model_id, row, cycle)["assimilation_steps"] == 2


def test_healda_observations_are_unchanged_by_the_step_rule():
    model_id, row = earth2_run.resolve_model("healda-v2")
    assert earth2_run.analysis_observations(model_id, row, datetime(2026, 11, 5)) == dict(
        row["observations"], time_of_day_out_of_training=False)


def test_metal_is_refused_by_name_before_anything_is_fetched(monkeypatch, tmp_path):
    monkeypatch.setattr(earth2_run.sys, "platform", "darwin")
    monkeypatch.setattr(earth2_run, "earth2_python", lambda *a: pytest.fail("probed the runtime"))
    monkeypatch.setattr(earth2_run, "wis2_observations", lambda *a: pytest.fail("read WIS2"))
    with pytest.raises(ValueError, match="AIDA runs only on CUDA.*Triton.*Metal"):
        earth2_run.run_model(model="earth2-aida", cycle=datetime(2026, 11, 5), hours=0, area=None,
                             out=tmp_path, obs_source="wis2")


@pytest.mark.parametrize("value,carried", [(None, None), ("upstream", None), ("fast", "fast"), ("quick", "refused")])
def test_woof_aida_host_reaches_the_request_only_when_fast(monkeypatch, tmp_path, value, carried):
    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    monkeypatch.setenv("WOOF_EARTH2_CACHE", str(tmp_path / "weights"))
    monkeypatch.setattr(earth2_run.sys, "platform", "linux")
    if value is None:
        monkeypatch.delenv("WOOF_AIDA_HOST", raising=False)
    else:
        monkeypatch.setenv("WOOF_AIDA_HOST", value)
    from woof import hf_fetch
    monkeypatch.setattr(hf_fetch, "fetch", lambda *_: {"package_root": str(tmp_path / "package")})
    monkeypatch.setattr(earth2_run, "_donor", lambda **kwargs: {"parallelism": "1 thread"})
    monkeypatch.setattr(earth2_run, "earth2_python", lambda extras=(): sys.executable)
    seen = {}

    def run(command, **kwargs):
        seen.update(json.loads(Path(command[-1]).read_text()))
        kwargs["stdout"].write(json.dumps({"schema": "gpuwm-earth2-loader-preparation-v2", "stages": [],
                                          "model_constructed": False, "gpu_used": False}) + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(earth2_run.subprocess, "run", run)
    prepare = lambda: earth2_run.run_model(model="earth2-aida", cycle=datetime(2026, 11, 5), hours=0,  # noqa: E731
                                           area=None, out=tmp_path, prepare_only=True)
    if carried == "refused":
        with pytest.raises(ValueError, match="WOOF_AIDA_HOST='quick': use upstream or fast"):
            prepare()
        assert not seen
        return
    prepare()
    assert seen.get("aida_host") == carried and ("aida_host" in seen) == (carried is not None)


def test_the_request_carries_the_update_count_and_the_wis2_streams(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    monkeypatch.setenv("WOOF_EARTH2_CACHE", str(tmp_path / "weights"))
    monkeypatch.setattr(earth2_run.sys, "platform", "linux")
    from woof import hf_fetch
    monkeypatch.setattr(hf_fetch, "fetch", lambda *_: {"package_root": str(tmp_path / "package")})
    monkeypatch.setattr(earth2_run, "_donor", lambda **kwargs: {"parallelism": "1 thread"})
    monkeypatch.setattr(earth2_run, "earth2_python", lambda extras=(): sys.executable)
    built = {}

    def wis2(out, cycle, observations, mode):
        built.update(streams=observations["wis2_streams"], window=observations["window_hours"], mode=mode)
        return {"mode": mode, "directory": str(tmp_path), "frames": {}, "channels": {}, "receipt": {}}

    monkeypatch.setattr(earth2_run, "wis2_observations", wis2)
    seen = {}

    def run(command, **kwargs):
        seen.update(json.loads(Path(command[-1]).read_text()))
        kwargs["stdout"].write(json.dumps({"schema": "gpuwm-earth2-loader-preparation-v2", "stages": [],
                                          "model_constructed": False, "gpu_used": False}) + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(earth2_run.subprocess, "run", run)
    earth2_run.run_model(model="earth2-aida", cycle=datetime(2026, 11, 5), hours=0, area=None,
                         out=tmp_path, prepare_only=True, obs_source="nnja+wis2")
    assert seen["model_class"] == "AIDA" and seen["loader_kwargs"]["assimilation_steps"] == 2
    assert seen["observations"]["background_lead_hours"] == -6 and "Triton" in seen["cuda_only"]
    assert built == {"streams": list(e2s_aida.WIS2_STREAMS), "window": [-5, 2], "mode": "nnja+wis2"}


# --------------------------------------------------------------------------- WIS2 -> AIDA slots
T0 = np.datetime64("2026-11-05T00:00", "ns")


def _surface():
    rows = []
    for station, lat, lon, klass, values in (("03772", 51.48, -0.45, "ADPSFC", {"t2m": 280.0, "d2m": 275.0,
                                                                                "u10m": 2.0, "v10m": -1.0,
                                                                                "msl": 101200.0}),
                                             ("SHIP1", 50.0, 350.0, "SFCSHP", {"t2m": 285.0, "msl": 100900.0})):
        for variable, value in values.items():
            rows.append(dict(time=T0, lat=lat, lon=lon % 360, variable=variable, observation=value,
                             station=station, elev=25.0 if klass == "ADPSFC" else np.nan, **{"class": klass},
                             error=1.0))
    return pd.DataFrame(rows)


def test_surface_reports_become_one_adpsfc_row_each():
    frame = e2s_aida.adpsfc(_surface())
    assert len(frame) == 2
    land = frame[frame["class"] == "ADPSFC"].iloc[0]
    assert land["observation_t"] == 280.0 and land["observation_td"] == 275.0 and land["observation_msl"] == 101200.0
    assert land["lon_native"] == pytest.approx(-0.45) and land["station_elev"] == 25.0 and land["subset"] == 1
    assert np.isnan(land["observation_visibility"]) and np.isnan(land["observation_tp:sum:3h"])
    ship = frame[frame["class"] == "SFCSHP"].iloc[0]
    assert np.isnan(ship["station_elev"]) and np.isnan(ship["observation_u"]) and ship["lon_native"] == -10.0


def test_sounding_mass_and_wind_rows_join_per_level_with_dew_point_from_q():
    base = dict(time=T0, lat=51.0, lon=359.0, station="03743", pres=85000.0, **{"class": "ADPUPA"})
    frame = pd.DataFrame([dict(base, type=120, observation_t=275.0, observation_q=0.004, observation_u=np.nan,
                               observation_v=np.nan),
                          dict(base, type=220, observation_t=np.nan, observation_q=np.nan, observation_u=5.0,
                               observation_v=3.0),
                          dict(base, type=181, observation_t=280.0, observation_q=0.005, observation_u=np.nan,
                               observation_v=np.nan, **{"class": "ADPSFC"})])
    out = e2s_aida.adpupa(frame)
    assert len(out) == 1
    row = out.iloc[0]
    assert (row["observation_t"], row["observation_u"], row["observation_v"]) == (275.0, 5.0, 3.0)
    assert row["observation_td"] == pytest.approx(e2s_aida.dew_point_k(0.004, 85000.0))
    assert 265.0 < row["observation_td"] < 275.0 and row["lon_native"] == -1.0


def _gpsro(time=T0, lat0=10.0):
    rows = [dict(time=time, elev=float(e), lat=lat0 + 0.1 * k, lon=20.0, station="00030020",
                 observation_gps=0.01 / (k + 1), observation_gps_refractivity=np.nan)
            for k, e in enumerate((1000, 2000, 3000))]
    rows += [dict(time=time, elev=float(e), lat=lat0, lon=20.0, station="00030020", observation_gps=np.nan,
                  observation_gps_refractivity=300.0 - k) for k, e in enumerate((900, 1900))]
    return pd.DataFrame(rows)


def test_occultations_are_numbered_and_levels_paired_in_profile_order():
    out = e2s_aida.gpsro(_gpsro())
    assert set(out["report"]) == {0} and out["confidence"].eq(100.0).all() and out["ionosphere_corrected"].all()
    bending = out[out["observation_gps"].notna()]
    refractivity = out[out["observation_gps_refractivity"].notna()]
    assert bending["profile_level"].tolist() == [1, 2, 3] and refractivity["profile_level"].tolist() == [1, 2]
    pairs = bending.merge(refractivity, on=["time", "report", "profile_level"], validate="one_to_one")
    assert len(pairs) == 2


def test_modes_take_each_slot_from_the_archive_or_wis2():
    assert e2s_aida.archive_slots("nnja") == [s for s in e2s_aida.SLOTS if s != "windborne"]
    assert e2s_aida.archive_slots("wis2") == ["1bmhs", "atms", "mtiasi"]
    assert e2s_aida.archive_slots("wis2-only") == []
    with pytest.raises(ValueError, match="unknown observation mode"):
        e2s_aida.archive_slots("gts")
    for slot, entry in e2s_aida.GAP_MATRIX.items():
        assert entry["wis2"] == e2s_aida.WIS2_FOR_SLOT.get(slot)


def _amsua(channels=(1, 2, 3), lat=10.0, second=0):
    frame = pd.DataFrame({"time": [T0 + np.timedelta64(second, "s")], "lat": [lat], "lon": [20.0],
                          "satellite": ["metop-b"], "satellite_za": [10.0], "solza": [30.0],
                          "observation_amsua": [[200.0] * len(channels)]})
    frame.attrs["channels"] = {"amsua": list(channels)}
    return frame


def test_wis2_mode_fills_the_wis2_slots_and_keeps_the_archive_for_the_rest():
    archive = {"1bmhs": pd.DataFrame({"x": [1, 2]}), "1bamua": _amsua()}
    wis2 = e2s_aida.adapt({"surface": _surface(), "amsua": _amsua(lat=11.0), "gpsro": _gpsro()})
    frames, sources = e2s_aida.combine("wis2", archive, wis2, T0)
    by_slot = dict(zip(e2s_aida.SLOTS, frames))
    assert len(by_slot["1bmhs"]) == 2 and by_slot["windborne"] is None
    assert len(by_slot["adpsfc"]) == 2 and by_slot["1bamua"]["lat"].tolist() == [11.0]
    assert by_slot["1bamua"].attrs["channels"] == {"amsua": [1, 2, 3]}
    assert sources["adpsfc"] == {"wis2": 2} and sources["1bmhs"] == {"nnja": 2}
    assert all(f.attrs["request_time"][0] == T0 for f in frames if f is not None)


def test_union_adds_only_the_reports_the_archive_lacks():
    archive = {"1bamua": _amsua(), "gpsro": e2s_aida.gpsro(_gpsro())}
    wis2 = {"1bamua": pd.concat([_amsua(), _amsua(lat=12.0)], ignore_index=True),
            "gpsro": e2s_aida.gpsro(pd.concat([_gpsro(), _gpsro(time=T0 + np.timedelta64(5, "m"), lat0=-40.0)],
                                              ignore_index=True))}
    wis2["1bamua"].attrs["channels"] = {"amsua": [1, 2, 3]}
    frames, sources = e2s_aida.combine("nnja+wis2", archive, wis2, T0)
    by_slot = dict(zip(e2s_aida.SLOTS, frames))
    assert sources["1bamua"] == {"nnja": 1, "wis2": 1} and sorted(by_slot["1bamua"]["lat"]) == [10.0, 12.0]
    assert sources["gpsro"] == {"nnja": 5, "wis2": 5}
    # the WIS2 occultation is numbered after the archive's
    assert sorted(set(by_slot["gpsro"]["report"].astype(int))) == [0, 2]


def test_a_wis2_channel_axis_unlike_the_archive_is_left_out():
    frames, sources = e2s_aida.combine("nnja+wis2", {"1bamua": _amsua()}, {"1bamua": _amsua((1, 2), lat=40.0)},
                                       T0)
    assert sources["1bamua"] == {"wis2_channels_differ": True, "nnja": 1, "wis2": 0}
    assert len(frames[e2s_aida.SLOTS.index("1bamua")]) == 1


# --------------------------------------------------------------------------- runner
@pytest.fixture
def fake_runtime(monkeypatch):
    calls = {}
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

    class Model:
        assimilation_steps = 2

        @classmethod
        def load_model(cls, package, **kwargs):
            calls["loader"] = kwargs
            return cls()

        @classmethod
        def load_default_package(cls):
            return "default"

        def to(self, device):
            calls["device"] = device
            return self

        def input_coords(self):
            return (signature(["z500", "t2m"]), signature(["sst"]),
                    *({"variable": [slot]} for slot in e2s_aida.SLOTS))

        def default_sources(self):
            return ("ifs", "oisst", *(None if slot == "windborne" else f"nnja-{slot}" for slot in e2s_aida.SLOTS))

        def __call__(self, background, sst, *frames):
            calls["frames"] = frames
            return xr.DataArray(np.ones((1, 1, 2, 2, 2)), dims=("time", "lead_time", "variable", "lat", "lon"),
                                coords={"time": [T0], "lead_time": [np.timedelta64(0, "h")],
                                        "variable": ["z500", "t2m"], "lat": [10.0, 0.0], "lon": [0.0, 90.0]})

    modules["earth2studio.models.da"].AIDA = Model

    def fetch_data(source, time, variable, lead_time, target_grid):
        calls.setdefault("fields", []).append((source, list(variable), lead_time.tolist(), target_grid))
        return source

    def fetch_dataframes(requests, time):
        calls["requests"] = [source for source, _ in requests]
        return [pd.DataFrame({"x": range(3)}) for _ in requests]

    modules["earth2studio.data"].fetch_data = fetch_data
    modules["earth2studio.data"].fetch_dataframes = fetch_dataframes

    class Writer:
        def __init__(self, *args):
            pass

        def add_array(self, array):
            calls["array"] = array

        def write(self, array):
            pass

        def close(self):
            return ["frame.nc"]

    monkeypatch.setattr(earth2_runner, "ParallelFrames", Writer)
    return calls


def _request(tmp_path, wis2=None):
    _, row = _row()
    obs = earth2_run.analysis_observations("aida", row, datetime(2026, 11, 5))
    if wis2:
        obs["wis2"] = wis2
    return {"model_class": "AIDA", "init": "2026-11-05T00:00:00", "observations": obs, "members": [0],
            "seed": 0, "output": str(tmp_path / "out.nc"), "loader_kwargs": {"assimilation_steps": 2},
            "package_root": str(tmp_path), "cuda_only": "aida: " + row["cuda_only"]}


def test_the_runner_reads_background_sst_and_the_archive_slots(fake_runtime, tmp_path):
    result = earth2_runner.assimilate(_request(tmp_path), 2, 0.0, None, lambda *_: None, "cuda")
    assert fake_runtime["loader"] == {"assimilation_steps": 2} and fake_runtime["device"] == "cuda"
    assert [f[0] for f in fake_runtime["fields"]] == ["ifs", "oisst"]
    assert fake_runtime["fields"][0][2] == [-6 * 3600 * 10**9]
    assert len(fake_runtime["requests"]) == 8 and "nnja-windborne" not in fake_runtime["requests"]
    frames = fake_runtime["frames"]
    assert len(frames) == 9 and frames[e2s_aida.SLOTS.index("windborne")] is None
    array = fake_runtime["array"]
    assert array.dims == ("ensemble", "time", "lead_time", "variable", "lat", "lon")
    observations = result["observations"]
    assert observations["assimilation_steps"] == 2 and observations["background"]["valid"] == "2026-11-04T18:00:00"
    assert observations["gap_matrix"]["windborne"]["nnja"] is None and result["kernels"] is None


def test_the_runner_refuses_metal_by_name(fake_runtime, tmp_path):
    with pytest.raises(RuntimeError, match="aida: AIDA runs only on CUDA"):
        earth2_runner.assimilate(_request(tmp_path), 2, 0.0, None, lambda *_: None, "mps")
    assert "device" not in fake_runtime


def test_the_fast_cpu_stages_are_installed_only_on_request(fake_runtime, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(earth2_runner, "_aida_host_stages",
                        lambda device, request: asked.append((device, request.get("aida_host"))) or {"x": 1})
    result = earth2_runner.assimilate(dict(_request(tmp_path), aida_host="fast"), 2, 0.0, None, lambda *_: None,
                                      "cuda")
    assert asked == [("cuda", "fast")] and result["kernels"] == {"x": 1}
    monkeypatch.undo()
    assert earth2_runner._aida_host_stages("cuda", _request(tmp_path)) is None


def test_the_fast_cpu_stages_do_not_lift_the_metal_refusal(fake_runtime, monkeypatch, tmp_path):
    monkeypatch.setattr(earth2_runner, "_aida_host_stages", lambda *_: pytest.fail("installed off CUDA"))
    with pytest.raises(RuntimeError, match="aida: AIDA runs only on CUDA"):
        earth2_runner.assimilate(dict(_request(tmp_path), aida_host="fast"), 2, 0.0, None, lambda *_: None, "mps")


def test_the_runner_takes_wis2_slots_from_the_frames(fake_runtime, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pandas(_surface(), preserve_index=False), tmp_path / "surface.parquet")
    wis2 = {"mode": "wis2", "directory": str(tmp_path), "frames": {"surface": "surface.parquet"},
            "channels": {}, "receipt": {"schema": "woof.obs.wis2-e2s/v2"}}
    result = earth2_runner.assimilate(_request(tmp_path, wis2), 2, 0.0, None, lambda *_: None, "cuda")
    assert fake_runtime["requests"] == ["nnja-1bmhs", "nnja-atms", "nnja-mtiasi"]
    frames = dict(zip(e2s_aida.SLOTS, fake_runtime["frames"]))
    assert len(frames["adpsfc"]) == 2 and len(frames["adpupa"]) == 0
    assert result["observations"]["by_source"]["adpsfc"] == {"wis2": 2}
    assert result["observations"]["source"] == "wis2"


def test_the_receipt_credits_windborne():
    from woof import earth2_licensing
    model_id, row = _row()
    credit = earth2_licensing.attribution(model_id, row)
    assert "by WindBorne Systems, Inc., CC BY 4.0" in credit
