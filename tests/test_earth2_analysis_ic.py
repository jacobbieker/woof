"""Earth-2 forecast rows started from an Earth-2 analysis (HealDA v2, AIDA) at any minute.

CPU only: no earth2studio, model, download or device. The runner subprocess is a stand-in that writes the
frames and report a real run would; WoofAnalysisSource reads real (tiny) NetCDF frames with xarray.
"""
from datetime import datetime
import hashlib
import json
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
    monkeypatch.setattr(earth2_run, "require_inference_vram", lambda *a: None)
    monkeypatch.setattr(sys, "platform", "linux")
    donor_file = tmp_path / "donor.grib2"
    donor_file.write_bytes(b"donor")
    digest = hashlib.sha256(b"donor").hexdigest()
    monkeypatch.setattr(earth2_run, "_donor", lambda **kwargs: {
        "id": "era5", "profile": "earth2-pl13-q-netcdf-v1", "analysis": str(donor_file), "sha256": digest,
        "supplements": {"physical_analysis_surface_data": str(donor_file)}, "parallelism": "1 thread"})
    requests = []

    def run(command, **kwargs):
        request = json.loads(Path(command[-1]).read_text())
        requests.append(request)
        stem = Path(request["output"])
        files = []
        leads = [0] if request.get("kind") == "assimilation" else range(0, 6 * request["steps"] + 1, 6)
        for lead in leads:
            path = stem.with_name(f"{stem.stem}-m0000-f{lead:04d}.nc")
            path.write_bytes(f"{request['model_class']} {request['init']} {lead}".encode())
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
    assert block["shift_minutes"] == {"2026-11-05T07:40:00": -100}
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
