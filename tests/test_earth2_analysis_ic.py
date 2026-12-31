"""Earth-2 forecast rows started from an Earth-2 analysis (HealDA v2, AIDA) at any minute.

CPU only: no earth2studio, model, download or device. The runner subprocess is a stand-in that writes the
frames and report a real run would; WoofAnalysisSource reads real (tiny) NetCDF frames with xarray.
"""
from datetime import datetime
import hashlib
import json
import re
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from woof import earth2_door, earth2_job, earth2_run, earth2_runner, fetch

HEALDA = "earth2-healda-v2"
AIDA = "earth2-aida"


# ---------------------------------------------------------------- coverage, from the table


@pytest.mark.parametrize("model", ["fcn3", "sfno", "pangu", "fengwu", "dlwp", "gencast-mini", "ucast",
                                   "weathernext2", "weathernext2-mini", "graphcast-operational",
                                   "aurora15", "aurora15-6h", "aurora15-ensemble", "aurora15-ensemble-6h",
                                   "interpmodafno"])
def test_healda_starts_these_rows(model):
    assert earth2_run.analysis_ic_refusal(model, earth2_run.model_table()["models"][model], HEALDA) is None


@pytest.mark.parametrize("model,ic,reason", [
    ("stormcast", HEALDA, "needs HRRR"),
    ("stormcast-conus", AIDA, "needs HRRR"),
    ("ace2", HEALDA, "needs forcing"),
    ("aifs", HEALDA, "IFS-only inputs"),
    ("aifs-ens", HEALDA, "IFS-only inputs"),
    ("aifs2", HEALDA, "IFS-only inputs"),
    ("aifs2-ens", HEALDA, "IFS-only inputs"),
    ("dlesym", HEALDA, "HEALPix"),
    ("fuxi-s2s", HEALDA, "daily-mean"),
    ("fuxi", HEALDA, "missing variables: the analysis has no r50"),
    ("graphcast-small", HEALDA, "no tp06"),
    ("atlas", HEALDA, "no tp06"),
    ("atlas-si", HEALDA, "no tp06"),
    ("fcn", HEALDA, "no r500, r850"),
    ("fcn3", AIDA, "grid: the row reads 721x1440"),
    ("pangu", AIDA, "not regridded"),
    ("gencast-mini", AIDA, "grid: the row reads 181x360"),
    ("aurora15", AIDA, "missing variables: the analysis has no tcwv"),
    ("sfno", AIDA, "720x1440"),
])
def test_rows_that_cannot_start_are_refused_by_name_with_the_reason(model, ic, reason):
    refusal = earth2_run.analysis_ic_refusal(model, earth2_run.model_table()["models"][model], ic)
    assert refusal is not None and refusal.startswith(f"{model} cannot start from the")
    assert reason in refusal


def test_aida_feeds_a_720_row_model_and_healda_a_720_row_model_too():
    models = earth2_run.model_table()["models"]
    # aurora (720 rows): AIDA's own grid; HealDA's 721 rows hold it exactly (the -90 row is dropped).
    assert earth2_run.analysis_ic_refusal("aurora", models["aurora"], AIDA) is None
    assert earth2_run.analysis_ic_refusal("aurora", models["aurora"], HEALDA) is None


def test_graphcast_operational_takes_no_tp06_and_its_coverage_says_so():
    table = earth2_run.model_table()
    row = table["models"]["graphcast-operational"]
    assert "tp06" in row["channels"]
    assert "tp06" not in earth2_run._input_channels("graphcast-operational", row)


def test_the_analysis_ics_are_table_rows_with_aliases():
    assert earth2_run.analysis_ic_names() == [AIDA, HEALDA]
    assert earth2_run.resolve_ic_source("healda-v2") == HEALDA
    assert earth2_run.analysis_ic("aida")[0] == "aida"
    for hourly in ("era5", "ifs", "gfs", "hrrr", "nnja"):
        assert earth2_run.analysis_ic(hourly) is None


# ---------------------------------------------------------------- cycles


def test_a_minute_cycle_parses_for_a_forecast_row_from_an_analysis():
    assert fetch.parse_cycle("2026-11-05T07:40", "earth2-fcn3", ic_source=HEALDA) == datetime(2026, 11, 5, 7, 40)
    assert fetch.parse_cycle("2026-11-05T07:40", "earth2-fcn3", ic_source="healda-v2") == datetime(2026, 11, 5, 7, 40)


@pytest.mark.parametrize("ic", ["era5", "ifs", "gfs", "hrrr", None])
def test_hourly_ic_sources_refuse_a_minute_cycle_naming_the_analysis_route(ic):
    with pytest.raises(ValueError) as error:
        fetch.parse_cycle("2026-11-05T07:40", "earth2-fcn3", ic_source=ic)
    message = str(error.value)
    assert HEALDA in message and AIDA in message and "--earth2-ic-analysis" in message
    if ic:
        assert f"initial-condition source {ic} is an hourly analysis" in message


def test_whole_hours_parse_as_before():
    assert fetch.parse_cycle("2026-11-05T06", "earth2-fcn3") == datetime(2026, 11, 5, 6)
    assert fetch.parse_cycle("2026-11-05T06", "earth2-fcn3", ic_source=HEALDA) == datetime(2026, 11, 5, 6)
    assert fetch.parse_cycle("2026-11-05T07:40", "earth2-healda-v2") == datetime(2026, 11, 5, 7, 40)
    with pytest.raises(ValueError, match="only the Earth-2 analysis sources"):
        fetch.parse_cycle("2026-11-05T07:40", "gfs")


def test_the_door_takes_a_minute_only_from_an_analysis_ic():
    spec = earth2_door.build_spec(model="fcn3", cycle="2026-11-05T07:40", ic_source=HEALDA, area=[10, -80, 30, -60])
    assert spec["cycle"] == "2026-11-05T07:40:00Z" and spec["ic_source"] == HEALDA
    import jsonschema
    jsonschema.Draft202012Validator(json.loads(earth2_door.SCHEMA_FILE.read_text())).validate(spec)
    assert earth2_door.build_spec(model="fcn3", cycle="2026-11-05T07:40", ic_source="healda-v2")["ic_source"] == HEALDA
    for ic in ("era5", "ifs", "gfs", None):
        with pytest.raises(ValueError, match="whole UTC hour.*earth2-healda-v2.*--ic-analysis"):
            earth2_door.build_spec(model="fcn3", cycle="2026-11-05T07:40", ic_source=ic)
    with pytest.raises(ValueError, match="sfno cannot start from the aida analysis"):
        earth2_door.build_spec(model="sfno", cycle="2026-11-05T07:40", ic_source=AIDA)
    # A whole hour from an analysis IC works too, and the hourly spec is unchanged.
    assert earth2_door.build_spec(model="fcn3", cycle="2026-11-05T06", ic_source=HEALDA)["cycle"] == "2026-11-05T06:00:00Z"
    assert earth2_door.build_spec(model="fcn3", cycle="2026-11-05T06")["ic_source"] == "era5"


def test_the_job_passes_the_minute_to_its_setup_commands(monkeypatch, tmp_path):
    spec = earth2_door.build_spec(model="fcn3", cycle="2026-11-05T07:40", ic_source=HEALDA, area=[10, -80, 30, -60])
    seen = []

    def command(stage, argv, root, receipt):
        seen.append([str(item) for item in argv])
        raise RuntimeError("stop after the first stage")

    monkeypatch.setattr(earth2_job, "_command", command)
    with pytest.raises(RuntimeError, match="stop after the first stage"):
        earth2_job.run_job(spec, tmp_path / "job")
    argv = seen[0]
    assert argv[argv.index("--cycle") + 1] == "2026-11-05T07:40"


def test_the_job_keeps_the_whole_hour_token(monkeypatch, tmp_path):
    spec = earth2_door.build_spec(model="fcn3", cycle="2026-11-05T06", area=[10, -80, 30, -60])
    seen = []

    def command(stage, argv, root, receipt):
        seen.append([str(item) for item in argv])
        raise RuntimeError("stop")

    monkeypatch.setattr(earth2_job, "_command", command)
    with pytest.raises(RuntimeError):
        earth2_job.run_job(spec, tmp_path / "job")
    assert seen[0][seen[0].index("--cycle") + 1] == "2026-11-05T06"


# ---------------------------------------------------------------- the runner's data source


def _frame(path, variables, *, lat, lon, value=0.0, ascending=False):
    """One analysis frame in the writer's layout: (ensemble, time, lead_time, lat, lon) per variable."""
    lat = np.asarray(lat, dtype=float)
    if ascending:
        lat = lat[::-1]
    shape = (1, 1, 1, lat.size, len(lon))
    data = {name: (("ensemble", "time", "lead_time", "lat", "lon"),
                   (value + index + np.add.outer(lat, np.zeros(len(lon))))[None, None, None].astype(np.float32)
                   .reshape(shape))
            for index, name in enumerate(variables)}
    xr.Dataset(data, coords={"ensemble": [0], "time": [0.0], "lead_time": [0], "lat": lat,
                             "lon": np.asarray(lon, dtype=float)}).to_netcdf(path)
    return str(path)


ANALYSIS_CHANNELS = {row["earth2studio_class"]: row["channels"]
                     for row in earth2_run.model_table()["models"].values() if row.get("kind") == "assimilation"}
POLES = np.linspace(90, -90, 5)          # a pole-inclusive grid (HealDA-like)
NO_SOUTH_POLE = np.linspace(90, -54, 4)  # an even grid a step short of -90 (AIDA-like)
LON = np.arange(8) * 45.0


def test_the_source_gives_arcos_layout_for_each_time(tmp_path):
    frames = {"2026-11-05T01:40:00": _frame(tmp_path / "a.nc", ["t2m", "u10m"], lat=POLES, lon=LON, value=0),
              "2026-11-05T07:40:00": _frame(tmp_path / "b.nc", ["t2m", "u10m"], lat=POLES, lon=LON, value=100,
                                            ascending=True)}
    source = earth2_runner._ic_source({"ic_class": "WoofAnalysis", "ic_kwargs": {"frames": frames,
                                                                                  "analysis": "healda-v2"}})
    assert isinstance(source, earth2_runner.WoofAnalysisSource)
    times = np.array(["2026-11-05T07:40", "2026-11-05T01:40"], dtype="datetime64[ns]")
    x = source(times, np.array(["u10m", "t2m"]))
    assert x.dims == ("time", "variable", "lat", "lon")
    assert list(x.coords["variable"].values) == ["u10m", "t2m"]
    assert np.array_equal(x.coords["time"].values, times)
    assert np.array_equal(x.coords["lat"].values, POLES)       # north to south, as ARCO
    assert np.array_equal(x.coords["lon"].values, LON)
    # The ascending frame was flipped to north-first: row 0 is +90.
    assert float(x.sel(time=times[0], variable="t2m").values[0, 0]) == pytest.approx(100 + 0 + 90)
    assert float(x.sel(time=times[1], variable="u10m").values[-1, 0]) == pytest.approx(0 + 1 - 90)


def test_the_source_refuses_a_missing_variable_or_time(tmp_path):
    frames = {"2026-11-05T07:40:00": _frame(tmp_path / "a.nc", ["t2m"], lat=POLES, lon=LON)}
    source = earth2_runner.WoofAnalysisSource(frames, analysis="healda-v2")
    with pytest.raises(ValueError, match="has no tcwv"):
        source(np.array(["2026-11-05T07:40"], dtype="datetime64[ns]"), ["t2m", "tcwv"])
    with pytest.raises(ValueError, match="no healda-v2 analysis at 2026-11-05T01:40"):
        source(np.array(["2026-11-05T01:40"], dtype="datetime64[ns]"), ["t2m"])
    with pytest.raises(ValueError, match="has no tcwv, which the model takes as input"):
        source.require(["t2m", "tcwv"])


def test_a_pole_inclusive_analysis_holds_a_720_style_grid_but_not_the_reverse(tmp_path):
    healda_like = earth2_runner.WoofAnalysisSource(
        {"2026-11-05T07:40:00": _frame(tmp_path / "h.nc", ["t2m"], lat=np.linspace(90, -90, 9), lon=LON)})
    model_720 = {"variable": np.array(["t2m"]), "lat": np.linspace(90, -67.5, 8), "lon": LON}
    healda_like.require(["t2m"], model_720)
    aida_like = earth2_runner.WoofAnalysisSource(
        {"2026-11-05T07:40:00": _frame(tmp_path / "a.nc", ["t2m"], lat=NO_SOUTH_POLE, lon=LON)})
    model_721 = {"variable": np.array(["t2m"]), "lat": POLES, "lon": LON}
    with pytest.raises(ValueError, match="does not hold; it is not regridded"):
        aida_like.require(["t2m"], model_721)


def test_the_cpu_stage_defers_the_initial_state_until_the_analyses_exist(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, "earth2studio", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "earth2studio.data", SimpleNamespace(fetch_data=lambda **k: pytest.fail("fetched")))
    report = earth2_runner.prefetch_initial_conditions(
        {"ic_class": "WoofAnalysis", "ic_kwargs": {"frames": {}}, "init": "2026-11-05T07:40:00",
         "data_cache": "x"}, {"variable": ["t2m"], "lead_time_ns": [0]}, 1)
    assert report["deferred"]


# ---------------------------------------------------------------- run_model with a stand-in runner


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    """run_model's runtime: no GPU, weights, donor or earth2studio; records every runner request."""
    monkeypatch.setenv("WOOF_EARTH2_CACHE", str(tmp_path / "weights"))
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    from woof import hf_fetch
    monkeypatch.setattr(hf_fetch, "fetch", lambda *_: {"package_root": str(tmp_path / "package")})
    monkeypatch.setattr(earth2_run, "earth2_python", lambda extras=(): sys.executable)
    # A transformers row (weathernext2) asks the managed environment for its own extra.
    from woof import earth2_env
    monkeypatch.setattr(earth2_env, "earth2_python", lambda *a, **k: sys.executable)
    monkeypatch.setattr(earth2_run, "require_inference_vram", lambda *a: None)
    monkeypatch.setattr(sys, "platform", "linux")
    donor_file = tmp_path / "donor.grib2"
    donor_file.write_bytes(b"donor")
    digest = hashlib.sha256(b"donor").hexdigest()
    monkeypatch.setattr(earth2_run, "_donor", lambda **kwargs: {
        "id": "era5-arco", "profile": "earth2-pl13-q-netcdf-v1", "analysis": str(donor_file), "sha256": digest,
        "supplements": {"physical_analysis_surface_data": str(donor_file)}, "parallelism": "1 thread"})
    requests = []

    def run(command, **kwargs):
        request = json.loads(Path(command[-1]).read_text())
        request["_python"] = command[0]
        requests.append(request)
        stem = Path(request["output"])
        files = []
        leads = [0] if request.get("kind") == "assimilation" else range(0, 6 * request["steps"] + 1, 6)
        for lead in leads:
            path = stem.with_name(f"{stem.stem}-m0000-f{lead:04d}.nc")
            if request.get("kind") == "assimilation":
                # A real (tiny) whole-globe frame: adoption opens it and checks its grid and variables.
                _frame(path, ANALYSIS_CHANNELS[request["model_class"]], lat=POLES, lon=LON)
            else:
                # A tiny frame with the attributes reuse checks (member, seed); its bytes name the run.
                xr.Dataset({"x": ("n", np.zeros(1, np.float32))},
                           attrs={"earth2_member": 0, "earth2_generation_seed": request["seed"],
                                  "made": f"{request['model_class']} {request['init']} {lead}"}).to_netcdf(path)
            files.append({"path": str(path), "member": 0, "lead_hours": lead, "seed": request["seed"],
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        report = {"schema": "gpuwm-earth2-run-v2", "stages": [], "files": files, "seed": request["seed"],
                  "output": request["output"]}
        if request.get("kind") == "assimilation":
            report["observations"] = {"model_time": "2026-11-05T06:00:00", "shift_minutes": -100,
                                      "observation_binning": "moved"} if request["init"].endswith("07:40:00") else {}
        kwargs["stdout"].write(json.dumps(report) + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(earth2_run.subprocess, "run", run)
    return requests


def test_a_history_row_runs_one_analysis_per_input_time_then_steps_from_them(stand_in, tmp_path):
    out = tmp_path / "forecast"
    receipt = earth2_run.run_model(model="graphcast-operational", cycle=datetime(2026, 11, 5, 7, 40), hours=12,
                                   area=None, out=out, ic_source=HEALDA)
    analyses, forecast = stand_in[:-1], stand_in[-1]
    assert [item["model_class"] for item in analyses] == ["HealDAv2", "HealDAv2"]
    assert [item["init"] for item in analyses] == ["2026-11-05T01:40:00", "2026-11-05T07:40:00"]
    assert all(item["area"] is None for item in analyses)   # whole-globe analyses
    assert forecast["ic_class"] == "WoofAnalysis" and forecast["init"] == "2026-11-05T07:40:00"
    frames = forecast["ic_kwargs"]["frames"]
    assert sorted(frames) == ["2026-11-05T01:40:00", "2026-11-05T07:40:00"]
    assert Path(frames["2026-11-05T01:40:00"]).parent == out / "ic-analysis" / "20261105T0140"
    assert Path(forecast["output"]).name == "earth2-graphcast-operational-20261105T0740.nc"
    block = receipt["ic_analysis"]
    assert block["model"] == "healda-v2" and block["source"] == HEALDA
    assert block["history_hours"] == [-6, 0]
    assert block["folders"] == [str(out / "ic-analysis" / "20261105T0140"), str(out / "ic-analysis" / "20261105T0740")]
    assert block["time_of_day_out_of_training"] is True
    assert block["model_time"] == {"2026-11-05T07:40:00": "2026-11-05T06:00:00"}
    # Every analysis has its shift (0 unshifted); the training flag is that of the time HealDA ran at
    # (its 06:00 model_time, in training), with the valid time's flag kept beside it.
    assert block["shift_minutes"] == {"2026-11-05T01:40:00": 0, "2026-11-05T07:40:00": -100}
    early, late = block["analyses"]
    assert early["time_of_day_out_of_training"] is True and "model_time" not in early
    assert late["time_of_day_out_of_training"] is False and late["valid_time_of_day_out_of_training"] is True
    assert block["observation_source"] == "nnja" and block["da_options"] == {}
    assert early["grid"] == {"rows": 5, "columns": 8}
    assert block["interpreter"]["python"] == sys.executable and block["interpreter"]["override"] is None
    assert [item["lead_hours"] for item in block["analyses"]] == [-6, 0]
    assert json.loads((out / "earth2-run.json").read_text())["ic_analysis"] == block


def test_a_whole_hour_analysis_start_works_and_is_in_training(stand_in, tmp_path):
    receipt = earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 6), hours=6, area=None,
                                   out=tmp_path / "f", ic_source=HEALDA)
    assert [item["init"] for item in stand_in] == ["2026-11-05T06:00:00", "2026-11-05T06:00:00"]
    assert receipt["ic_analysis"]["time_of_day_out_of_training"] is False
    assert Path(stand_in[-1]["output"]).name == "earth2-fcn3-20261105T06.nc"


def test_an_existing_analysis_folder_is_adopted_after_its_model_and_cycle_are_checked(stand_in, tmp_path):
    made = tmp_path / "made"
    earth2_run.run_model(model="healda-v2", cycle=datetime(2026, 11, 5, 7, 40), hours=0, area=None, out=made)
    stand_in.clear()
    receipt = earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                                   out=tmp_path / "f", ic_analysis=[made])
    assert len(stand_in) == 1 and stand_in[0]["ic_class"] == "WoofAnalysis"   # no analysis re-run
    entry, = receipt["ic_analysis"]["analyses"]
    assert entry["adopted"] is True and entry["folder"] == str(made.resolve())
    assert receipt["initial_condition_source"] == HEALDA
    with pytest.raises(ValueError, match="is the analysis at 2026-11-05T07:40; fcn3 at 2026-11-05T08:40 reads"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 8, 40), hours=6, area=None,
                             out=tmp_path / "g", ic_analysis=[made])
    other = tmp_path / "other"
    other.mkdir()
    saved = json.loads((made / "earth2-run.json").read_text())
    (other / "earth2-run.json").write_text(json.dumps(dict(saved, model="aida")))
    with pytest.raises(ValueError, match="is a 'aida' run, not a healda-v2 analysis"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                             out=tmp_path / "h", ic_source=HEALDA, ic_analysis=[other])
    with pytest.raises(ValueError, match="the initial-condition source era5 is not one"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                             out=tmp_path / "h", ic_source="era5", ic_analysis=[made])
    forecast = tmp_path / "f"
    with pytest.raises(ValueError, match="is a 'fcn3' run, not a healda-v2 analysis"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                             out=tmp_path / "i", ic_source=HEALDA, ic_analysis=[forecast])


def test_a_history_row_adopts_one_folder_and_runs_the_other_time(stand_in, tmp_path):
    made = tmp_path / "made"
    earth2_run.run_model(model="healda-v2", cycle=datetime(2026, 11, 5, 7, 40), hours=0, area=None, out=made)
    stand_in.clear()
    receipt = earth2_run.run_model(model="weathernext2", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                                   out=tmp_path / "f", ic_analysis=[made])
    assert [item["init"] for item in stand_in] == ["2026-11-05T01:40:00", "2026-11-05T07:40:00"]
    assert [item["adopted"] for item in receipt["ic_analysis"]["analyses"]] == [False, True]


def test_a_refused_row_runs_no_analysis(stand_in, tmp_path):
    with pytest.raises(ValueError, match="graphcast-small cannot start from the healda-v2 analysis.*tp06"):
        earth2_run.run_model(model="graphcast-small", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                             out=tmp_path / "f", ic_source=HEALDA)
    with pytest.raises(ValueError, match="fcn3 at 2026-11-05T07:40: the initial-condition source era5 is an hourly analysis"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                             out=tmp_path / "g", ic_source="era5")
    assert stand_in == []


def test_whole_hour_hourly_ic_requests_are_unchanged(stand_in, tmp_path):
    receipt = earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 6), hours=6, area=None,
                                   out=tmp_path / "f")
    request, = stand_in
    assert request["ic_class"] == "ARCO" and request["ic_kwargs"] == {}
    assert "ic_analysis" not in receipt and receipt["initial_condition_source"] == "era5"
    assert Path(request["output"]).name == "earth2-fcn3-20261105T06.nc"


def test_fetch_takes_the_minute_with_an_analysis_ic(monkeypatch, tmp_path):
    # The generating path: the hosted CPU legs' no-local-GPU switch would make this a CPU-only preparation.
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    seen = {}
    monkeypatch.setattr(earth2_run, "run_model", lambda **kwargs: seen.update(kwargs) or {})
    args = SimpleNamespace(source="earth2-fcn3", model=None, cycle="2026-11-05T07:40", hours=24, out=tmp_path,
                           force_refetch=False, earth2_ic_source=HEALDA, area=None, point=None, prepare_only=False)
    monkeypatch.setattr(earth2_run, "_resolve_area", lambda args: None, raising=False)
    import woof.fetch as fetch_module
    monkeypatch.setattr(fetch_module, "_resolve_area", lambda args: None)
    assert earth2_run.fetch(args) == 0
    assert seen["cycle"] == datetime(2026, 11, 5, 7, 40) and seen["ic_source"] == HEALDA
    args.earth2_ic_source = "era5"
    with pytest.raises(ValueError, match="earth2-fcn3 at a minute: the initial-condition source era5"):
        earth2_run.fetch(args)


# ---------------------------------------------------------------- review fixes


def test_the_model_reads_its_lat_lon_labels_exactly_721_to_720(tmp_path):
    lat721, lon = np.linspace(90, -90, 721), np.arange(1440) * 0.25
    frames = {"2026-11-05T07:40:00": _frame(tmp_path / "h.nc", ["t2m"], lat=lat721, lon=lon)}
    source = earth2_runner.WoofAnalysisSource(frames, analysis="healda-v2", model="aurora")
    lat720 = np.linspace(90, -89.75, 720)
    source.require(["t2m"], {"variable": np.array(["t2m"]), "lat": lat720, "lon": lon})
    x = source(np.array(["2026-11-05T07:40"], dtype="datetime64[ns]"), ["t2m"])
    assert x.shape == (1, 1, 720, 1440)
    assert np.array_equal(x.coords["lat"].values, lat720)
    assert float(x.values[0, 0, -1, 0]) == pytest.approx(-89.75)      # the -90 row is dropped, not blended


def test_the_model_reads_a_one_degree_subset_of_a_quarter_degree_analysis(tmp_path):
    frames = {"2026-11-05T07:40:00": _frame(tmp_path / "h.nc", ["t2m"], lat=np.linspace(90, -90, 721),
                                            lon=np.arange(1440) * 0.25)}
    source = earth2_runner.WoofAnalysisSource(frames, analysis="healda-v2", model="gencast-mini")
    lat, lon = np.linspace(90, -90, 181), np.arange(360) * 1.0
    source.require(["t2m"], {"variable": np.array(["t2m"]), "lat": lat, "lon": lon})
    x = source(np.array(["2026-11-05T07:40"], dtype="datetime64[ns]"), np.array(["t2m"]))
    assert x.shape == (1, 1, 181, 360)
    assert np.allclose(x.values[0, 0, :, 0], lat)
    # A grid the analysis does not hold is refused, by the model's name.
    with pytest.raises(ValueError, match="ucast reads a 121x240 grid.*not regridded"):
        earth2_runner.WoofAnalysisSource(frames, model="ucast").require(
            ["t2m"], {"lat": np.linspace(90, -90, 121), "lon": np.arange(240) * 1.5 + 0.1})


def test_the_runner_refuses_a_model_whose_history_disagrees_with_the_table(tmp_path):
    frames = {"2026-11-05T07:40:00": _frame(tmp_path / "h.nc", ["t2m"], lat=POLES, lon=LON)}
    source = earth2_runner.WoofAnalysisSource(frames, analysis="healda-v2", model="fcn3")
    # A stand-in model whose input_coords read T-6 h too, which the table (history [0]) did not ask for.
    model = xr.DataArray(np.zeros((2, 1, 5, 8)), dims=("lead_time", "variable", "lat", "lon"), coords={
        "lead_time": np.array([-6, 0], dtype="timedelta64[h]"), "variable": ["t2m"], "lat": POLES, "lon": LON})
    with pytest.raises(ValueError, match="fcn3 reads its input at 2026-11-05T01:40, 2026-11-05T07:40.*"
                                         "no 2026-11-05T01:40.*input_history_hours"):
        source.require(["t2m"], model, init="2026-11-05T07:40:00")
    source.require(["t2m"], model.isel(lead_time=[1]), init="2026-11-05T07:40:00")


def test_the_cpu_prefetch_checks_the_leads_too(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, "earth2studio", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "earth2studio.data", SimpleNamespace(fetch_data=lambda **k: pytest.fail("fetched")))
    frames = {"2026-11-05T07:40:00": _frame(tmp_path / "h.nc", ["t2m"], lat=POLES, lon=LON)}
    with pytest.raises(ValueError, match="weathernext2 reads its input at"):
        earth2_runner.prefetch_initial_conditions(
            {"ic_class": "WoofAnalysis", "ic_kwargs": {"frames": frames, "model": "weathernext2"},
             "init": "2026-11-05T07:40:00", "data_cache": "x"},
            {"variable": ["t2m"], "lead_time_ns": [-6 * 3600 * 10**9, 0]}, 1)


def test_adoption_opens_the_frame_whole_globe_and_every_input(stand_in, tmp_path):
    made = tmp_path / "made"
    earth2_run.run_model(model="healda-v2", cycle=datetime(2026, 11, 5, 7, 40), hours=0, area=None, out=made)
    saved = json.loads((made / "earth2-run.json").read_text())
    frame = Path(saved["runner"]["files"][0]["path"])

    def rewrite(**kwargs):
        _frame(frame, **kwargs)
        saved["runner"]["files"][0]["sha256"] = hashlib.sha256(frame.read_bytes()).hexdigest()
        (made / "earth2-run.json").write_text(json.dumps(saved))

    rewrite(variables=ANALYSIS_CHANNELS["HealDAv2"], lat=np.linspace(60, -60, 5), lon=LON)
    with pytest.raises(ValueError, match="covers latitude -60..60.*whole globe"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                             out=tmp_path / "f", ic_analysis=[made])
    rewrite(variables=[name for name in ANALYSIS_CHANNELS["HealDAv2"] if name != "tcwv"], lat=POLES, lon=LON)
    with pytest.raises(ValueError, match="has no tcwv, which the forecast row takes as input"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                             out=tmp_path / "f", ic_analysis=[made])


def test_an_undeclared_grid_is_refused_as_not_declared():
    row = dict(earth2_run.model_table()["models"]["fcn3"], grid="0.25-degree global")
    assert "grid: grid not declared" in earth2_run.analysis_ic_refusal("fcn3", row, HEALDA)
    row = dict(row, grid="HEALPix nside 64")
    assert "is not a global latitude-longitude grid" in earth2_run.analysis_ic_refusal("fcn3", row, HEALDA)


def test_the_analysis_runs_use_their_own_interpreter_when_named(stand_in, monkeypatch, tmp_path):
    import os
    monkeypatch.setattr(earth2_run, "earth2_python",
                        lambda extras=(): os.environ.get("WOOF_EARTH2_PYTHON", sys.executable))
    monkeypatch.setenv("WOOF_EARTH2_PYTHON", "/forecast/bin/python")
    monkeypatch.setenv("WOOF_EARTH2_ANALYSIS_PYTHON", "/healda/bin/python")
    receipt = earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                                   out=tmp_path / "f", ic_source=HEALDA)
    assert [item["_python"] for item in stand_in] == ["/healda/bin/python", "/forecast/bin/python"]
    assert receipt["ic_analysis"]["interpreter"] == {
        "python": "/healda/bin/python",
        "override": {"env": "WOOF_EARTH2_ANALYSIS_PYTHON", "python": "/healda/bin/python"}}
    assert os.environ["WOOF_EARTH2_PYTHON"] == "/forecast/bin/python"   # restored
    # WOOF_EARTH2_ANALYSIS_ENV names a managed root instead, as WOOF_EARTH2_ENV does.
    monkeypatch.delenv("WOOF_EARTH2_ANALYSIS_PYTHON")
    monkeypatch.setenv("WOOF_EARTH2_ANALYSIS_ENV", str(tmp_path / "healda-env"))
    seen = []
    monkeypatch.setattr(earth2_run, "earth2_python", lambda extras=(): seen.append(
        (os.environ.get("WOOF_EARTH2_PYTHON"), os.environ.get("WOOF_EARTH2_ENV"))) or sys.executable)
    receipt = earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                                   out=tmp_path / "g", ic_source=HEALDA)
    assert seen[0] == (None, str(tmp_path / "healda-env")) and seen[1][0] == "/forecast/bin/python"
    assert receipt["ic_analysis"]["interpreter"]["override"]["env"] == "WOOF_EARTH2_ANALYSIS_ENV"


def test_the_cpu_stage_records_the_deferred_initial_state(stand_in, tmp_path):
    report = earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                                  out=tmp_path / "f", ic_source=HEALDA, prepare_only=True)
    block = report["ic_analysis"]
    assert block["initial_conditions"]["deferred"]
    assert all(item.get("staged") for item in block["analyses"])


def test_a_forecast_is_reused_only_with_the_same_adopted_analyses(stand_in, tmp_path):
    made = tmp_path / "made"
    earth2_run.run_model(model="healda-v2", cycle=datetime(2026, 11, 5, 7, 40), hours=0, area=None, out=made)
    out = tmp_path / "f"
    earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None, out=out,
                         ic_analysis=[made])
    stand_in.clear()
    earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None, out=out,
                         ic_analysis=[made])
    assert stand_in == []                                   # same adopted folder, same receipt: reused
    receipt = json.loads((made / "earth2-run.json").read_text())
    (made / "earth2-run.json").write_text(json.dumps(dict(receipt, note="changed")))
    with pytest.raises(ValueError, match="already holds forecast frames"):   # changed receipt: not reused
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None, out=out,
                             ic_analysis=[made])
    other = tmp_path / "other"
    earth2_run.run_model(model="healda-v2", cycle=datetime(2026, 11, 5, 7, 40), hours=0, area=None, out=other)
    with pytest.raises(ValueError, match="already holds forecast frames"):   # another folder: not reused
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None, out=out,
                             ic_analysis=[other])


def test_whole_hour_reuse_is_unchanged(stand_in, tmp_path):
    out = tmp_path / "f"
    earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 6), hours=6, area=None, out=out)
    stand_in.clear()
    calls = []
    real = earth2_run.reuse_completed
    earth2_run_reuse = lambda **kwargs: calls.append(sorted(kwargs)) or real(**kwargs)
    import pytest as _pytest
    with _pytest.MonkeyPatch.context() as patch:
        patch.setattr(earth2_run, "reuse_completed", earth2_run_reuse)
        receipt = earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 6), hours=6, area=None, out=out)
    assert stand_in == [] and receipt["reuse"]["verified_files"] == 2
    # The whole-hour call passes exactly the arguments it did before analysis ICs existed.
    assert calls == [sorted(["root", "out", "model_id", "row", "cycle", "hours", "crop", "ic_source", "members",
                             "forecast_start_hour", "obs_source", "analysis_options", "amv_direct"])]


def WHOLE_HOUR_SETUP_ARGV(tmp_path):
    """The setup argv base 787142cd5 gives for this whole-hour spec (checked against that commit)."""
    root = (tmp_path / "job").resolve()
    return [sys.executable, "-m", "woof", "domain", "--source", "earth2-fcn3", "--cycle", "2026-11-05T06",
            "--hours", "24", "--polygon", str(root / "area.geojson"), "--root-dx", "3", "--nz", "49",
            "--history-interval", "3600", "--out", str(root / "regional.toml")]


def test_whole_hour_cache_identity_and_job_argv_are_unchanged(monkeypatch, tmp_path):
    from woof import earth2_fetch_cache
    spec = earth2_door.build_spec(model="fcn3", cycle="2026-11-05T06", area=[10, -80, 30, -60])
    identity = earth2_fetch_cache._identity(spec)
    assert sorted(identity) == ["area", "cycle", "hours", "ic_source", "model", "search_region", "table"]
    adopted = dict(spec, ic_source=HEALDA,
                   ic_analysis=earth2_fetch_cache.adopted_analyses([tmp_path / "b", tmp_path / "a"]))
    keyed = earth2_fetch_cache._identity(adopted)
    assert [entry["folder"] for entry in keyed["ic_analysis"]] == [str((tmp_path / name).resolve())
                                                                    for name in ("a", "b")]
    assert earth2_fetch_cache._index(adopted) != earth2_fetch_cache._index(dict(spec, ic_source=HEALDA))
    seen = []

    def command(stage, argv, root, receipt):
        seen.append([str(item) for item in argv])
        raise RuntimeError("stop")

    monkeypatch.setattr(earth2_job, "_command", command)
    with pytest.raises(RuntimeError):
        earth2_job.run_job(spec, tmp_path / "job")
    argv = seen[0]
    tail = argv[argv.index("--cycle"):]
    assert "--ic-analysis" not in argv and tail[:2] == ["--cycle", "2026-11-05T06"]
    assert argv == WHOLE_HOUR_SETUP_ARGV(tmp_path)


def test_the_job_keys_its_fetch_cache_by_the_adopted_folders(monkeypatch, tmp_path):
    from woof import earth2_fetch_cache
    seen = {}
    monkeypatch.setattr(earth2_fetch_cache, "reuse", lambda spec, out, *a: seen.setdefault("spec", spec) and None)
    monkeypatch.setattr(earth2_fetch_cache, "remember", lambda spec, path: None)
    monkeypatch.setattr(earth2_run, "run_model", lambda **kwargs: seen.setdefault("kwargs", kwargs))
    spec = earth2_door.build_spec(model="fcn3", cycle="2026-11-05T07:40", ic_source=HEALDA)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "earth2-run.json").write_text("{}")
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    earth2_job._fetch(tmp_path / "spec.json", tmp_path / "out", ic_analysis=[tmp_path / "a"])
    assert seen["spec"]["ic_analysis"] == [{"folder": str((tmp_path / "a").resolve()),
                                           "receipt_sha256": hashlib.sha256(b"{}").hexdigest()}]
    assert seen["kwargs"]["ic_analysis"] == [tmp_path / "a"]


# ---------------------------------------------------------------- minute times on the f8 hour clock


def _written(tmp_path, moment):
    """A runner frame at ``moment``, written by the runner's own writer (f8 hours since 0001-01-01)."""
    path = tmp_path / f"frame-{moment.replace(':', '')}.nc"
    coords = {"ensemble": np.array([0]), "time": np.array([moment], dtype="datetime64[ns]"),
              "lead_time": np.array([0], dtype="timedelta64[h]"),
              "lat": np.array([90.0, -90.0]), "lon": np.array([0.0, 180.0])}
    earth2_runner._write_frame(path, [np.zeros((1, 1, 1, 2, 2), np.float32)], coords, ["t2m"], 0, 7)
    return path


def test_whole_hour_frames_keep_their_time_bytes(tmp_path):
    from netCDF4 import Dataset
    with Dataset(_written(tmp_path, "2026-11-05T06:00")) as frame:
        time = frame.variables["time"]
        assert time.units == "hours since 0001-01-01 00:00:00.0" and time.calendar == "proleptic_gregorian"
        assert time.dtype == np.float64 and float(time[0]) == 17758182.0      # exact, as before


def test_a_minute_frame_round_trips_to_the_exact_second(tmp_path):
    from cftime import num2date
    from netCDF4 import Dataset
    path = _written(tmp_path, "2026-11-05T07:40")
    with Dataset(path) as frame:
        time = frame.variables["time"]
        # The prep mappings declare these units, so they stay; the double cannot hold 07:40 exactly ...
        assert time.units == "hours since 0001-01-01 00:00:00.0"
        raw = num2date(time[:], time.units, time.calendar, only_use_cftime_datetimes=False,
                       only_use_python_datetimes=True)[0]
    decoded = np.datetime64(raw, "ns")
    # ... and every reader takes it on the whole second.
    assert earth2_runner.whole_seconds(decoded)[0] == np.datetime64("2026-11-05T07:40:00", "ns")
    assert earth2_runner.whole_seconds(np.datetime64("2026-11-05T07:40:00.25"))[0] == \
        np.datetime64("2026-11-05T07:40:00.25")                              # a real fraction is kept
    frames = {"2026-11-05T07:40:00": _frame(tmp_path / "a.nc", ["t2m"], lat=POLES, lon=LON)}
    source = earth2_runner.WoofAnalysisSource(frames, analysis="healda-v2")
    x = source(decoded, ["t2m"])
    assert x.coords["time"].values[0] == np.datetime64("2026-11-05T07:40:00", "ns")


def test_the_rust_decoder_reads_a_minute_frame_exactly(tmp_path):
    from woof import netcdf_bridge
    try:
        binary = netcdf_bridge.find_netcdf_bin()
    except (FileNotFoundError, OSError):
        binary = None
    if binary is None:
        pytest.skip("rw_netcdf is not built here")
    with netcdf_bridge.Dataset(_written(tmp_path, "2026-11-05T07:40"), executable=binary) as frame:
        assert [str(value) for value in frame.variables["time"].times()] == ["2026-11-05 07:40:00"]
    with netcdf_bridge.Dataset(_written(tmp_path, "2026-11-05T06:00"), executable=binary) as frame:
        assert [str(value) for value in frame.variables["time"].times()] == ["2026-11-05 06:00:00"]


# The cases the Rust decoders test (mapped engine ncdf.rs and rw_netcdf main.rs, snap_cases): keep in step.
SNAP_CASES = [
    ("hours since 0001-01-01 00:00:00.0", 17_758_183.0 + 40.0 / 60.0, 1_793_864_400, 0),
    ("hours since 0001-01-01 00:00:00.0", float(np.nextafter(17_758_183.0 + 40.0 / 60.0, np.inf)), 1_793_864_400, 0),
    ("hours since 0001-01-01 00:00:00.0", float(np.nextafter(17_758_183.0 + 40.0 / 60.0, -np.inf)), 1_793_864_400, 0),
    ("minutes since 0001-01-01 00:00:00", 1_065_491_020.0 + 1.0 / 3.0, 1_793_864_420, 0),
    ("days since 1970-01-01", 20_397.0 + 1.0 / 3.0, 1_762_329_600, 0),
    ("hours since 2100-01-01 00:00:00", -641_272.0 - 1.0 / 3.0, 1_793_864_400, 0),
    ("seconds since 1970-01-01", 1.0005, 1, 500_000),
    ("seconds since 1970-01-01", -0.25, -1, 750_000_000),
]
UNIT_SECONDS = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0, "days": 86_400.0}


@pytest.mark.parametrize("units,value,seconds,nanos", SNAP_CASES)
def test_the_python_snap_follows_the_rust_rule(units, value, seconds, nanos):
    import math
    unit, epoch = units.split(" since ")
    # Decode as the Rust decoders do: whole seconds and the rounded nanosecond remainder.
    offset = value * UNIT_SECONDS[unit]
    epoch_seconds = int((np.datetime64(epoch.split(" ")[0], "s") - np.datetime64("1970-01-01", "s")).astype(int))
    raw_nanos = (epoch_seconds + math.trunc(offset)) * 10**9 + round(math.modf(offset)[0] * 1e9)
    decoded = np.array([raw_nanos], dtype="int64").astype("datetime64[ns]")
    snapped = earth2_runner.whole_seconds(decoded, raw=value, unit_seconds=UNIT_SECONDS[unit])[0]
    assert int(snapped.astype("int64")) == seconds * 10**9 + nanos
    from woof import earth2_diagnostic_runner
    assert earth2_diagnostic_runner._whole_seconds(decoded, raw=value, unit_seconds=UNIT_SECONDS[unit])[0] == snapped


def test_without_the_raw_value_the_bound_is_earth2studios_clock():
    snap = earth2_runner.whole_seconds
    assert snap(np.datetime64("2026-11-05T07:40:00.000004"))[0] == np.datetime64("2026-11-05T07:40:00")
    for kept in ("2026-11-05T07:40:00.0005", "2026-11-05T07:40:00.0001"):
        assert snap(np.datetime64(kept))[0] == np.datetime64(kept)


def test_an_adopted_analysis_must_match_the_requested_settings(stand_in, tmp_path):
    made = tmp_path / "made"
    earth2_run.run_model(model="healda-v2", cycle=datetime(2026, 11, 5, 7, 40), hours=0, area=None, out=made)
    saved = json.loads((made / "earth2-run.json").read_text())
    for change, needle in ((dict(observation_source="wis2"), "observation_source 'wis2', this request 'nnja'"),
                           (dict(amv_direct=["goes"]), "amv_direct ['goes'], this request []"),
                           (dict(analysis_options={"half_width": 1.5}), "da_options")):
        (made / "earth2-run.json").write_text(json.dumps(dict(saved, **change)))
        with pytest.raises(ValueError, match="was run with other analysis settings.*" + re.escape(needle)):
            earth2_run.run_model(model="fcn3", cycle=datetime(2026, 11, 5, 7, 40), hours=6, area=None,
                                 out=tmp_path / "f", ic_analysis=[made])
    # Reuse checks the request's settings against the block too.
    block = {"observation_source": "nnja", "da_options": {}, "analyses": []}
    assert earth2_run._same_adopted_analyses(block, [], earth2_run._requested_settings())
    assert not earth2_run._same_adopted_analyses(block, [], earth2_run._requested_settings("wis2"))
    assert not earth2_run._same_adopted_analyses(block, [], earth2_run._requested_settings(amv_direct=("goes",)))


def test_the_interpreter_override_is_restored_when_the_analysis_fails(monkeypatch, tmp_path):
    import os
    monkeypatch.setenv("WOOF_EARTH2_PYTHON", "/forecast/bin/python")
    monkeypatch.setenv("WOOF_EARTH2_ENV", "/forecast-env")
    monkeypatch.setenv("WOOF_EARTH2_ANALYSIS_PYTHON", "/healda/bin/python")
    seen = []

    def failing(**kwargs):
        seen.append((os.environ.get("WOOF_EARTH2_PYTHON"), os.environ.get("WOOF_EARTH2_ENV")))
        raise RuntimeError("the analysis failed")

    monkeypatch.setattr(earth2_run, "run_model", failing)
    row = earth2_run.model_table()["models"]["fcn3"]
    with pytest.raises(RuntimeError, match="the analysis failed"):
        earth2_run.analysis_initial_conditions(model_id="fcn3", row=row, ic_source=HEALDA,
                                               cycle=datetime(2026, 11, 5, 7, 40), out=tmp_path)
    # The python override wins; a pre-set WOOF_EARTH2_ENV is left as it was (the named python is used as named).
    assert seen == [("/healda/bin/python", "/forecast-env")]
    assert os.environ["WOOF_EARTH2_PYTHON"] == "/forecast/bin/python"
    assert os.environ["WOOF_EARTH2_ENV"] == "/forecast-env"
    # The environment override sets WOOF_EARTH2_PYTHON aside and both come back after a failure.
    monkeypatch.delenv("WOOF_EARTH2_ANALYSIS_PYTHON")
    monkeypatch.setenv("WOOF_EARTH2_ANALYSIS_ENV", "/healda-env")
    seen.clear()
    with pytest.raises(RuntimeError):
        earth2_run.analysis_initial_conditions(model_id="fcn3", row=row, ic_source=HEALDA,
                                               cycle=datetime(2026, 11, 5, 7, 40), out=tmp_path)
    assert seen == [(None, "/healda-env")]
    assert os.environ["WOOF_EARTH2_PYTHON"] == "/forecast/bin/python"
    assert os.environ["WOOF_EARTH2_ENV"] == "/forecast-env"
