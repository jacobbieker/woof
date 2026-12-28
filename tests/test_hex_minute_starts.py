"""Minute-resolution starts on the hex regional door and the ``woof go`` hex route.

An Earth-2 analysis row (earth2-aida, earth2-healda-v2) makes its analysis at the minute asked, so a region may
start at 07:40.  Its boundaries come from another row on that row's own clock: from its last boundary time at or
before the start (07:00 on GFS's hourly leads, 06:00 on IFS's 3-hourly) through the first at or past the end.  The
boundary stage starts the series there; the init and the forecast start at 07:40, inside its first interval, where
the boundary pool interpolates in time as between any two boundary times.  Host-only: plans, argv and a fake pool.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import regional_door as door
from woof.hex.cli import build_parser

MINUTE = "2026-11-05T07:40"


def _plan(tmp_path, *flags):
    args = build_parser().parse_args([
        "regional", "--point=37,-96.5", "--radius-km", "300", "--fine-dx-m", "3000", "--background-km", "96",
        "--work-dir", str(tmp_path), *flags])
    return args, door.plan(args)


# ---------------------------------------------------------------------------
# the plan (no I/O)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("source", ["earth2-healda-v2", "earth2-aida"])
def test_minute_start_from_gfs_reads_boundaries_from_the_hour_before(tmp_path, source):
    _, value = _plan(tmp_path, "--source", source, "--cycle", MINUTE, "--boundary-source", "gfs", "--hours", "12")
    assert value["cycle"] == MINUTE
    assert value["boundary_cycle"] == "2026-11-05T06"  # GFS's latest cycle at or before 07:40
    assert value["boundary_lead_hours"] == 1
    assert value["boundary_interval_hours"] == 1
    assert value["start_time"] == "2026-11-05_07:40:00"
    assert value["stop_time"] == "2026-11-05_19:40:00"
    assert value["boundary_start_time"] == "2026-11-05_07:00:00"
    assert value["boundary_hours"] == 13
    assert value["boundary_stop_time"] == "2026-11-05_20:00:00"
    assert value["split_boundary"] is True
    assert not list(tmp_path.iterdir())  # nothing written by the plan
    start, boundary = door._met_series(value)
    assert (start["cycle"], start["hours"], start["lead_hours"]) == (MINUTE, 0, 0)
    assert (boundary["cycle"], boundary["lead_hours"], boundary["hours"]) == ("2026-11-05T06", 1, 13)
    assert door._series_hours(boundary) == (1, 14)


def test_minute_start_on_a_three_hourly_source_floors_to_its_boundary_step(tmp_path):
    _, value = _plan(tmp_path, "--source", "earth2-aida", "--cycle", MINUTE, "--boundary-source", "ifs",
                     "--hours", "12")
    assert value["boundary_cycle"] == "2026-11-05T06"
    assert value["boundary_lead_hours"] == 0
    assert value["boundary_interval_hours"] == 3
    assert value["boundary_start_time"] == "2026-11-05_06:00:00"
    assert value["boundary_stop_time"] == "2026-11-05_21:00:00"  # first 3-hourly time at or past 19:40


def test_an_explicit_boundary_cycle_is_kept(tmp_path):
    _, value = _plan(tmp_path, "--source", "earth2-aida", "--cycle", MINUTE, "--boundary-source", "gfs",
                     "--boundary-cycle", "2026-11-05T00", "--hours", "6")
    assert value["boundary_cycle"] == "2026-11-05T00" and value["boundary_lead_hours"] == 7
    assert value["boundary_start_time"] == "2026-11-05_07:00:00"
    assert value["boundary_stop_time"] == "2026-11-05_14:00:00"


def test_a_whole_hour_start_plan_is_unchanged(tmp_path):
    _, value = _plan(tmp_path, "--source", "earth2-healda-v2", "--cycle", "2026-11-05T07",
                     "--boundary-source", "gfs", "--boundary-cycle", "2026-11-05T06", "--hours", "12")
    assert "boundary_start_time" not in value
    assert value["cycle"] == "2026-11-05T07"
    assert value["boundary_hours"] == 12
    assert value["boundary_stop_time"] == "2026-11-05_19:00:00"
    assert door._met_series(value)[1]["hours"] == 12


@pytest.mark.parametrize("flags,words", [
    (["--source", "earth2-healda-v2"], "own rows cannot drive the boundaries.*--boundary-source"),
    (["--source", "earth2-aida", "--boundary-source", "earth2-aida"], "own rows cannot drive"),
    (["--source", "gfs"], "carries minutes, but gfs is posted at whole-hour cycles"),
    (["--source", "earth2-fcn3", "--boundary-source", "gfs"], "carries minutes, but earth2-fcn3"),
    (["--source", "earth2-aida", "--boundary-source", "gfs", "--forecast-arg=--adaptive-timestep=on"],
     "--adaptive-timestep on with a minute start"),
    (["--source", "earth2-aida", "--boundary-source", "gfs", "--forecast-arg=--adaptive-timestep",
      "--forecast-arg=tropical"], "--adaptive-timestep tropical with a minute start"),
    (["--source", "earth2-aida", "--boundary-source", "gfs", "--lead-hours", "1"], "--lead-hours 1 with a minute"),
    (["--source", "earth2-aida", "--boundary-source", "gfs", "--boundary-cycle", "2026-11-05T12"],
     "later than the run's start 2026-11-05T07:40"),
])
def test_a_minute_start_that_would_be_mistimed_is_refused(tmp_path, flags, words):
    with pytest.raises(door.RegionalRefusal, match=words):
        _plan(tmp_path, "--cycle", MINUTE, "--hours", "12", *flags)
    assert not list(tmp_path.iterdir())


def test_adaptive_timestep_off_is_admitted(tmp_path):
    _, value = _plan(tmp_path, "--source", "earth2-aida", "--cycle", MINUTE, "--boundary-source", "gfs",
                     "--hours", "3", "--forecast-arg=--adaptive-timestep=off")
    assert value["start_time"] == "2026-11-05_07:40:00"


def test_the_aida_row_is_an_analysis_with_its_model_channels():
    from woof import earth2_run
    from woof.hex import init_sources
    row = init_sources.resolve_source(init_sources.load_table(), "earth2-aida")
    _, model = earth2_run.resolve_model("aida")
    generation = row["generation"]
    assert generation["analysis"] is True and generation["spinup_hours"] == 0
    assert generation["channels"] == model["channels"]
    assert generation["weights_revision"] == model["weights"]["revision"]
    assert row["license"]["weights"]["name"] == model["weights"]["licence"]
    assert row["forecast"]["max_hours"] == 0
    assert row["members"] == {"control": {"number": 0, "tag": "m{member:04d}"}, "perturbed": {"first": 1, "last": 999, "tag": "m{member:04d}"}}


# ---------------------------------------------------------------------------
# the stages' argv
# ---------------------------------------------------------------------------
def _status():
    return SimpleNamespace(note=lambda text: None)


def test_the_start_series_asks_init_source_for_the_minute(tmp_path, monkeypatch):
    args, value = _plan(tmp_path, "--source", "earth2-healda-v2", "--cycle", MINUTE, "--boundary-source", "gfs",
                        "--hours", "12")
    start, _ = door._met_series(value)
    calls = []

    def run(argv, stdout=None, stderr=None):
        calls.append(argv)
        out = Path(argv[argv.index("--out-dir") + 1])
        (out / "MET:2026-11-05_07:40").write_bytes(b"wps")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(door.subprocess, "run", run)
    result = door._stage_intermediate_from_table(SimpleNamespace(workers=1), start, _status())
    assert result["files"] == 1
    # The healda-v2 source is two stages: the forecast generation is acquired at the hour, and the decode stage asks
    # for the minute.
    acquire, decode = calls
    assert acquire[acquire.index("--stop-after") + 1] == "acquire"
    assert acquire[acquire.index("--cycle") + 1] == MINUTE.split(":")[0]
    assert decode[decode.index("--stop-after") + 1] == "decode"
    assert decode[decode.index("--cycle") + 1] == MINUTE
    assert decode[decode.index("--lead-hours") + 1] == "0"
    receipt = json.loads((Path(start["paths"]["met"]) / "intermediate-receipt.json").read_text())
    assert receipt["cycle"] == MINUTE
    assert door._met_file(value).name == "MET:2026-11-05_07:40"


def test_met_file_matches_the_minute_not_the_hour(tmp_path):
    met = tmp_path / "met"
    met.mkdir()
    names = ["MET:2026-11-05_07", "MET:2026-11-05_07:40"]
    (met / "intermediate-receipt.json").write_text(json.dumps({"files": [{"path": str(met / n)} for n in names]}))
    value = {"paths": {"met": str(met)}}
    assert door._met_file(dict(value, start_time="2026-11-05_07:40:00")).name == "MET:2026-11-05_07:40"
    (met / "intermediate-receipt.json").write_text(json.dumps({"files": [{"path": str(met / names[0])}]}))
    assert door._met_file(dict(value, start_time="2026-11-05_07:00:00")).name == "MET:2026-11-05_07"


def test_generated_intermediate_names_carry_the_minute_only_off_the_hour():
    from woof.hex.init_sources import Cycle, _met_name
    assert _met_name(Cycle.parse("2026-11-05T07")) == "MET:2026-11-05_07"
    assert _met_name(Cycle.parse(MINUTE)) == "MET:2026-11-05_07:40"


def _stage_fakes(monkeypatch, tmp_path):
    calls = []
    lbc_dir = tmp_path / "lbc"
    generated = {"_path": "plan.json", "cull": {"lbc_dir": str(lbc_dir), "row": "row.json", "grid": "grid.nc",
                                                "static": "static.nc"},
                 "vertical": {"cull_artifact": "vertical.nc"}, "parent": {"dt_seconds": 18.0}}
    monkeypatch.setattr(door, "_generated", lambda value: generated)
    monkeypatch.setattr(door, "_first_guess", lambda value, boundary=False: {
        "nfglevels": 14, "nfgsoillevels": 4, "use_spechumd": "yes"})
    monkeypatch.setattr(door, "_cli", lambda argv, status: calls.append(list(argv)) or 0)
    return calls


def test_lbc_starts_at_the_boundary_floor_and_forecast_at_the_minute(tmp_path, monkeypatch):
    args, value = _plan(tmp_path, "--source", "earth2-aida", "--cycle", MINUTE, "--boundary-source", "gfs",
                        "--hours", "12")
    calls = _stage_fakes(monkeypatch, tmp_path)
    assert door._stage_lbc(args, value, _status())["returncode"] == 0
    lbc = calls[-1]
    assert lbc[0] == "lbc"
    assert lbc[lbc.index("--start-time") + 1] == "2026-11-05_07:00:00"
    assert lbc[lbc.index("--stop-time") + 1] == "2026-11-05_20:00:00"
    assert lbc[lbc.index("--met-dir") + 1] == value["paths"]["lbc_met"]
    monkeypatch.setattr(door, "_orographic_statistics", lambda *a: None)
    monkeypatch.setattr("woof.hex.mesh_rows._dimensions", lambda path: {"nCells": 1000})
    monkeypatch.setattr(door, "region_cards", lambda *a: None)
    assert door._stage_forecast(args, value, _status())["returncode"] == 0
    forecast = calls[-1]
    assert forecast[forecast.index("--start-time") + 1] == "2026-11-05_07:40:00"
    assert forecast[forecast.index("--hours") + 1] == "12"


def test_init_starts_at_the_minute(tmp_path, monkeypatch):
    args, value = _plan(tmp_path, "--source", "earth2-aida", "--cycle", MINUTE, "--boundary-source", "gfs",
                        "--hours", "12")
    calls = _stage_fakes(monkeypatch, tmp_path)
    monkeypatch.setattr(door, "_met_file", lambda value: Path("MET:2026-11-05_07:40"))
    try:
        door._stage_init_state(args, value, _status())
    except Exception:  # noqa: BLE001 - only the init argv is asserted; later steps read real files
        pass
    init = next(argv for argv in calls if argv[0] == "init")
    assert init[init.index("--start-time") + 1] == "2026-11-05_07:40:00"
    assert init[init.index("--met") + 1] == "MET:2026-11-05_07:40"


def test_whole_hour_lbc_argv_is_unchanged(tmp_path, monkeypatch):
    args, value = _plan(tmp_path, "--source", "earth2-healda-v2", "--cycle", "2026-11-05T07",
                        "--boundary-source", "gfs", "--boundary-cycle", "2026-11-05T06", "--hours", "12")
    calls = _stage_fakes(monkeypatch, tmp_path)
    door._stage_lbc(args, value, _status())
    lbc = calls[-1]
    assert lbc[lbc.index("--start-time") + 1] == "2026-11-05_07:00:00"
    assert lbc[lbc.index("--stop-time") + 1] == "2026-11-05_19:00:00"


# ---------------------------------------------------------------------------
# the boundary pool between two hourly files
# ---------------------------------------------------------------------------
def test_the_pool_at_a_minute_start_is_the_linear_blend_of_its_hours():
    from woof.hex.lbc import LbcFile, LbcPool
    t0, t1 = datetime(2026, 11, 5, 7), datetime(2026, 11, 5, 8)
    rng = np.random.default_rng(3)
    fields = {t: {name: rng.normal(size=(5, 4)).astype(np.float32) for name in ("lbc_qv", "lbc_theta", "lbc_u")}
              for t in (t0, t1)}
    paths = {Path("lbc.07.nc"): t0, Path("lbc.08.nc"): t1}

    def reader(path, *, extra_scalars=()):
        return LbcFile(Path(path), paths[Path(path)], dict(fields[paths[Path(path)]]))

    inventory = SimpleNamespace(
        latest_before=lambda when: max((p for p, t in paths.items() if t <= when), key=paths.get),
        earliest_strictly_after=lambda when: min((p for p, t in paths.items() if t > when), key=paths.get))
    pool = LbcPool(inventory, scalar_names=("lbc_qv",), reader=reader)
    start = datetime(2026, 11, 5, 7, 40)
    # the forecast's first step (ensure_interval): admit the file at or before the start, then its far end
    assert pool.start(start).valid_time == t0
    assert pool.advance(start).valid_time == t1
    assert (pool.interval_start, pool.interval_end) == (t0, t1)
    for name in ("lbc_qv", "lbc_theta", "lbc_u"):
        blend = fields[t0][name] / 3.0 + fields[t1][name] * 2.0 / 3.0
        np.testing.assert_allclose(pool.state_at(name, start), blend, rtol=0, atol=1e-5)
        np.testing.assert_allclose(pool.state_at(name, t1), fields[t1][name], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# woof go on hex
# ---------------------------------------------------------------------------
GO_TOML = """\
[model]
engine = "hex"

[experiment]
name = "hexgo"
start_time = {start}
run_seconds = 43200.0

[projection]
map_proj = "lambert"
ref_lat = 39.5
ref_lon = -98.5
truelat1 = 30.0
truelat2 = 60.0
stand_lon = -98.5

[[domain]]
nx = 40
ny = 30
dx = 12000.0
history_interval_s = 1800.0

[fetch]
source = "gfs"
cycle = "2026-11-05T06"
forecast_start_hour = {lead}
{initial}
"""


def _go(tmp_path, *, start="2026-11-05T07:40:00", lead=1, initial='initial_source = "earth2-aida"', argv=()):
    from woof import cli, go_hex
    config = tmp_path / "hexgo.toml"
    config.write_text(GO_TOML.format(start=start, lead=lead, initial=initial))
    return go_hex.plan(cli.build_parser().parse_args(["go", str(config), "--dry-run", *argv]))


def _word(argv, flag):
    return argv[argv.index(flag) + 1]


@pytest.mark.parametrize("initial,row", [("earth2-aida", "earth2-aida"), ("aida", "earth2-aida"),
                                         ("earth2-healda-v2", "earth2-healda-v2")])
def test_go_hex_starts_an_initial_source_at_the_minute(tmp_path, initial, row):
    argv = _go(tmp_path, initial=f'initial_source = "{initial}"')["regional_argv"]
    assert _word(argv, "--cycle") == MINUTE
    assert _word(argv, "--source") == row
    assert _word(argv, "--boundary-source") == "gfs"
    assert _word(argv, "--boundary-cycle") == "2026-11-05T06"
    assert "--lead-hours" not in argv
    # the argv the door is handed plans the minute start
    parsed = build_parser().parse_args(argv)
    parsed.point, parsed.radius_km = "37,-96.5", 300.0
    parsed.shape = None
    value = door.plan(parsed)
    assert value["start_time"] == "2026-11-05_07:40:00" and value["boundary_start_time"] == "2026-11-05_07:00:00"


def test_go_hex_whole_hour_initial_source(tmp_path):
    argv = _go(tmp_path, start="2026-11-05T07:00:00")["regional_argv"]
    assert _word(argv, "--cycle") == "2026-11-05T07" and _word(argv, "--boundary-cycle") == "2026-11-05T06"


def test_go_hex_without_initial_source_keeps_its_argv(tmp_path):
    argv = _go(tmp_path, start="2026-11-05T07:00:00", initial="")["regional_argv"]
    assert argv[3:8] == ["--cycle", "2026-11-05T06", "--source", "gfs", "--hours"]
    assert "--boundary-source" not in argv and _word(argv, "--lead-hours") == "1"


@pytest.mark.parametrize("edit,words", [
    (dict(initial='initial_source = "gfs-pressure"'), "Earth-2 analysis row"),
    (dict(start="2026-11-05T08:40:00"), "starts at 2026-11-05T07:00:00 UTC"),
    (dict(start="2026-11-05T06:40:00"), "starts at 2026-11-05T07:00:00 UTC"),
    (dict(start="2026-11-05T07:40:00", initial=""), "starts at 2026-11-05T07:00:00 UTC"),
])
def test_go_hex_refuses_an_initial_source_off_its_window(tmp_path, edit, words):
    from woof.go_hex import HexGoRefusal
    with pytest.raises(HexGoRefusal, match=words):
        _go(tmp_path, **edit)


def test_checked_config_fetch_cycle_window():
    from woof.go_cli import GoRefusal, checked_config_fetch_cycle
    fetch = {"source": "gfs", "cycle": "2026-11-05T06", "forecast_start_hour": 1, "initial_source": "earth2-aida"}
    start = datetime(2026, 11, 5, 7, 40)
    assert checked_config_fetch_cycle(fetch, start_time=start, analysis_start=True) == datetime(2026, 11, 5, 6)
    assert checked_config_fetch_cycle(fetch, start_time=datetime(2026, 11, 5, 7),
                                      analysis_start=True) == datetime(2026, 11, 5, 6)
    for late in (datetime(2026, 11, 5, 8), datetime(2026, 11, 5, 8, 5), datetime(2026, 11, 5, 6, 59)):
        with pytest.raises(GoRefusal, match="forecast_start_hour starts at"):
            checked_config_fetch_cycle(fetch, start_time=late, analysis_start=True)
    with pytest.raises(GoRefusal, match="forecast_start_hour starts at"):
        checked_config_fetch_cycle({k: v for k, v in fetch.items() if k != "initial_source"},
                                   start_time=start, analysis_start=True)


def test_wrf_route_admits_a_minute_start_from_a_minute_analysis():
    from woof.go_cli import GoRefusal, checked_config_fetch_cycle
    # the WRF route's staged chain fetches the analysis at the start and retimes the boundary series onto it
    # (tests/test_wrf_minute_starts.py), so any whole-minute start after cycle + lead
    fetch = {"source": "gfs-pressure", "cycle": "2026-11-05T06", "forecast_start_hour": 1,
             "initial_source": "earth2-aida"}
    for start in (datetime(2026, 11, 5, 7, 40), datetime(2026, 11, 5, 8, 40)):
        assert checked_config_fetch_cycle(fetch, start_time=start) == datetime(2026, 11, 5, 6)
    for wrong in (datetime(2026, 11, 5, 6, 40), datetime(2026, 11, 5, 7, 40, 30), datetime(2026, 11, 5, 8)):
        with pytest.raises(GoRefusal, match="forecast_start_hour starts at"):
            checked_config_fetch_cycle(fetch, start_time=wrong)
    assert checked_config_fetch_cycle(fetch, start_time=datetime(2026, 11, 5, 7)) == datetime(2026, 11, 5, 6)
    # a source the staged chain does not run is refused first, as before
    with pytest.raises(GoRefusal, match="read only by the staged"):
        checked_config_fetch_cycle(dict(fetch, source="gfs"), start_time=datetime(2026, 11, 5, 7, 40))
    # a source that is not a minute analysis keeps the plain mismatch
    with pytest.raises(GoRefusal, match="forecast_start_hour starts at"):
        checked_config_fetch_cycle(dict(fetch, initial_source="gfs-pressure"),
                                   start_time=datetime(2026, 11, 5, 7, 40))


# ---------------------------------------------------------------------------
# review follow-ups: edge clocks, other doors' names, normalisation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("flags,expect", [
    # exactly past a 3-hourly boundary time: the floor is that time
    (["--boundary-source", "ifs", "--cycle", "2026-11-05T06:20", "--hours", "6"],
     ("2026-11-05T06", 0, 3, "2026-11-05_06:00:00", "2026-11-05_15:00:00")),
    # crossing midnight from the 18Z cycle
    (["--boundary-source", "gfs", "--cycle", "2026-11-05T23:40", "--hours", "3"],
     ("2026-11-05T18", 5, 1, "2026-11-05_23:00:00", "2026-11-06_03:00:00")),
    # just after midnight, on the 00Z cycle
    (["--boundary-source", "gfs", "--cycle", "2026-11-06T00:20", "--hours", "3"],
     ("2026-11-06T00", 0, 1, "2026-11-06_00:00:00", "2026-11-06_04:00:00")),
    # an explicit boundary step keeps the floor on that step
    (["--boundary-source", "gfs", "--cycle", MINUTE, "--hours", "12", "--boundary-interval-hours", "3"],
     ("2026-11-05T06", 1, 3, "2026-11-05_07:00:00", "2026-11-05_22:00:00")),
])
def test_minute_start_edge_clocks(tmp_path, flags, expect):
    _, value = _plan(tmp_path, "--source", "earth2-aida", *flags)
    assert (value["boundary_cycle"], value["boundary_lead_hours"], value["boundary_interval_hours"],
            value["boundary_start_time"], value["boundary_stop_time"]) == expect
    assert value["boundary_start_time"] <= value["start_time"] < value["boundary_stop_time"]
    assert value["stop_time"] <= value["boundary_stop_time"]


def test_a_minute_written_on_the_hour_is_the_whole_hour(tmp_path):
    _, written = _plan(tmp_path / "a", "--source", "earth2-aida", "--cycle", "2026-11-05T06:00",
                       "--boundary-source", "gfs", "--hours", "3")
    _, hour = _plan(tmp_path / "b", "--source", "earth2-aida", "--cycle", "2026-11-05T06",
                    "--boundary-source", "gfs", "--hours", "3")
    assert written["cycle"] == hour["cycle"] == "2026-11-05T06"
    assert "boundary_start_time" not in written
    assert {k: v for k, v in written.items() if k != "paths"} == {k: v for k, v in hour.items() if k != "paths"}


def test_adaptive_timestep_in_one_token_is_read():
    assert door._adaptive_timestep_asked(["--adaptive-timestep on"]) == "on"
    assert door._adaptive_timestep_asked(["--adaptive-timestep off", "--adaptive-timestep=off"]) is None


def test_the_aida_row_names_its_model_rows_contract_and_weights():
    from woof import earth2_run
    from woof.hex import init_sources
    row = init_sources.resolve_source(init_sources.load_table(), "earth2-aida")
    _, model = earth2_run.resolve_model("aida")
    # the runtime code commit (weathermesh-5c on GitHub) and the weights revision (Hugging Face) are two repositories
    assert row["generation"]["contract_source"] == model["contract_source"]
    assert row["license"]["weights"]["source"].endswith(f"/{model['weights']['revision']}/LICENSE.md")


@pytest.mark.parametrize("source", ["gfs", "ifs", "earth2-fcn3"])
def test_init_source_refuses_minutes_on_a_whole_hour_row(source):
    from woof.hex import init_sources
    row = init_sources.resolve_source(init_sources.load_table(), source)
    with pytest.raises(init_sources.InitSourceRefusal, match="carries minutes"):
        init_sources.admit_cycle(row, init_sources.Cycle.parse(MINUTE))
    init_sources.admit_cycle(row, init_sources.Cycle.parse("2026-11-05T06"))


def test_init_source_takes_minutes_on_an_analysis_row():
    from woof.hex import init_sources
    for source in ("earth2-aida", "earth2-healda-v2"):
        row = init_sources.resolve_source(init_sources.load_table(), source)
        init_sources.admit_cycle(row, init_sources.Cycle.parse(MINUTE))


def test_tc_and_surface_names_follow_the_cycle():
    """The TC composition and surface-input intermediates share _met_name: hour names unchanged; a minute cycle (which
    admit_cycle refuses on their rows before they run) could not take the hour's name."""
    import inspect
    from woof.hex import init_sources, tc_vortex
    assert init_sources._met_name(init_sources.Cycle.parse("2026-11-05T06"), "SFC") == "SFC:2026-11-05_06"
    assert init_sources._met_name(init_sources.Cycle.parse(MINUTE), "SFC") == "SFC:2026-11-05_07:40"
    assert "_met_name(cycle)" in inspect.getsource(tc_vortex)
    assert '_met_name(analysis, "SFC")' in inspect.getsource(init_sources.decode_surface_input)


def test_country_door_refuses_a_minute_cycle(tmp_path):
    from woof.hex.country_door import plan
    from woof.hex.errors import MpasPortError
    args = build_parser().parse_args(['country', '--point=37,-96.5', '--radius-km', '300', '--fine-dx-m', '3000',
                                      '--background-km', '96', '--source', 'gfs', '--cycle', MINUTE,
                                      '--work-dir', str(tmp_path)])
    with pytest.raises(MpasPortError, match="YYYY-MM-DDTHH"):
        plan(args)


def test_energy_hex_plan_refuses_a_minute_start():
    from woof.energy.plan_hex import HexPlanRefusal, _check_start
    with pytest.raises(HexPlanRefusal, match="YYYY-MM-DDTHH"):
        _check_start(MINUTE)
    assert _check_start("2026-11-05T07") == "2026-11-05T07"


def test_go_hex_refuses_seconds(tmp_path):
    from woof.go_hex import HexGoRefusal
    with pytest.raises(HexGoRefusal, match="whole minute"):
        _go(tmp_path, start="2026-11-05T07:40:30")


def test_analysis_start_requires_a_minute_analysis_initial_source():
    from woof.go_cli import GoRefusal, checked_config_fetch_cycle
    fetch = {"source": "gfs", "cycle": "2026-11-05T06", "forecast_start_hour": 1, "initial_source": "rap"}
    with pytest.raises(GoRefusal, match="Earth-2 analysis row"):
        checked_config_fetch_cycle(fetch, start_time=datetime(2026, 11, 5, 7), analysis_start=True)


def test_wrf_route_refuses_a_non_minute_initial_source_inside_the_hour():
    from woof.go_cli import GoRefusal, checked_config_fetch_cycle
    fetch = {"source": "gfs-pressure", "cycle": "2026-11-05T06", "forecast_start_hour": 1,
             "initial_source": "rap"}
    with pytest.raises(GoRefusal, match="forecast_start_hour starts at 2026-11-05T07:00:00"):
        checked_config_fetch_cycle(fetch, start_time=datetime(2026, 11, 5, 7, 40))
