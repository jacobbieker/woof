"""`woof earth2` regional and nest jobs at a minute: domain setup, handoff checks and `woof go --dry-run`.

An Earth-2 forecast row started from an Earth-2 analysis IC (``--earth2-ic-source earth2-healda-v2``) runs at the
analysis's minute, so its frames are at 07:40 + k x step and the WRF start is the cycle itself (lead 0). These tests
use fakes only: no model, download or device.
"""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tomllib

import pytest

from woof import cli, domain_wizard, earth2_door, earth2_job, earth2_run, fetch

HEALDA = "earth2-healda-v2"
MINUTE = "2026-11-05T07:40"
POLYGON = {"type": "Polygon", "coordinates": [[[-5, 50], [2, 50], [2, 55], [-5, 55], [-5, 50]]]}


def _domain(tmp_path, cycle=MINUTE, extra=(), name="regional"):
    polygon = tmp_path / "area.geojson"
    polygon.write_text(json.dumps(POLYGON))
    out = tmp_path / name / "regional.toml"
    code = cli.main(["domain", "--source", "earth2-fcn3", "--cycle", cycle, *extra, "--hours", "12",
                     "--polygon", str(polygon), "--root-dx", "3", "--nz", "49", "--history-interval", "21600",
                     "--vram-gib", "32", "--out", str(out)])
    return code, out


# ---------------------------------------------------------------- woof domain


def test_domain_admits_a_minute_from_an_analysis_ic(tmp_path, capsys):
    code, out = _domain(tmp_path, extra=["--earth2-ic-source", HEALDA])
    assert code == 0, capsys.readouterr()
    raw = tomllib.loads(out.read_text())
    assert raw["fetch"]["cycle"] == MINUTE and raw["fetch"]["earth2_ic_source"] == HEALDA
    assert raw["fetch"].get("forecast_start_hour", 0) == 0
    assert raw["experiment"]["start_time"] == datetime(2026, 11, 5, 7, 40)
    fetch.validate_fetch_hints(raw["fetch"], source=str(out))
    domain_wizard.experiment_from_text(out.read_text(), source=str(out))


@pytest.mark.parametrize("extra", [(), ("--earth2-ic-source", "era5")])
def test_domain_refuses_a_minute_without_an_analysis_ic(tmp_path, capsys, extra):
    code, out = _domain(tmp_path, extra=list(extra))
    assert code != 0 and not out.exists()
    said = capsys.readouterr()
    message = said.out + said.err
    assert "earth2-fcn3 at a minute" in message and HEALDA in message and "--earth2-ic-analysis" in message


def test_domain_whole_hour_writes_no_ic_key(tmp_path, capsys):
    code, out = _domain(tmp_path, cycle="2026-11-05T06")
    assert code == 0, capsys.readouterr()
    raw = tomllib.loads(out.read_text())
    assert raw["fetch"]["cycle"] == "2026-11-05T06" and "earth2_ic_source" not in raw["fetch"]


def test_the_ic_hint_is_refused_off_an_earth2_forecast_source_and_by_unknown_name():
    with pytest.raises(ValueError, match="applies to an Earth-2 forecast source"):
        fetch.validate_fetch_hints({"source": "gfs", "cycle": "2026-11-05T06", "hours": 6,
                                    "earth2_ic_source": HEALDA}, source="t")
    with pytest.raises(ValueError, match="not an initial-condition source"):
        fetch.validate_fetch_hints({"source": "earth2-fcn3", "cycle": "2026-11-05T06", "hours": 6,
                                    "earth2_ic_source": "nope"}, source="t")
    # An alias resolves; the hourly sources still refuse a minute.
    fetch.validate_fetch_hints({"source": "earth2-fcn3", "cycle": MINUTE, "hours": 6,
                                "earth2_ic_source": "healda-v2"}, source="t")
    with pytest.raises(ValueError, match="earth2-fcn3 at a minute"):
        fetch.validate_fetch_hints({"source": "earth2-fcn3", "cycle": MINUTE, "hours": 6,
                                    "earth2_ic_source": "era5"}, source="t")


# ---------------------------------------------------------------- woof go


def test_go_checks_the_minute_cycle_against_the_start():
    from woof.go_cli import checked_config_fetch_cycle
    table = {"source": "earth2-fcn3", "cycle": MINUTE, "hours": 12, "earth2_ic_source": HEALDA}
    assert checked_config_fetch_cycle(table, start_time=datetime(2026, 11, 5, 7, 40)) == datetime(2026, 11, 5, 7, 40)
    with pytest.raises(ValueError, match="starts at 2026-11-05T07:40:00 UTC"):
        checked_config_fetch_cycle(table, start_time=datetime(2026, 11, 5, 8))
    with pytest.raises(ValueError, match="earth2-fcn3 at a minute"):
        checked_config_fetch_cycle({k: v for k, v in table.items() if k != "earth2_ic_source"},
                                   start_time=datetime(2026, 11, 5, 7, 40))


def _geog(tmp_path):
    from _staged_geog import staged_geog_tree
    return staged_geog_tree(tmp_path / "WPS_GEOG")


def test_go_dry_run_takes_the_minute_config(tmp_path, capsys):
    code, out = _domain(tmp_path, extra=["--earth2-ic-source", HEALDA])
    assert code == 0
    capsys.readouterr()
    assert cli.main(["go", str(out), "--dry-run", "--geog-root", str(_geog(tmp_path))]) == 0
    said = capsys.readouterr()
    assert "_i202611050740Z" in said.out + said.err


def test_the_go_fetch_argv_names_the_ic_source_and_the_minute():
    from woof.runplan import _fetch_arguments_from_hints, _parse_fetch_arguments
    hints = {"source": "earth2-fcn3", "cycle": MINUTE, "hours": 12, "area": "47,-7,57,4",
             "earth2_ic_source": HEALDA}
    argv = _fetch_arguments_from_hints(hints, out=Path("data"))
    assert argv[argv.index("--earth2-ic-source") + 1] == HEALDA
    parsed = _parse_fetch_arguments(argv)
    assert parsed.cycle == MINUTE and parsed.earth2_ic_source == HEALDA


def test_boundary_offsets_refuse_a_minute_cycle_by_name():
    from woof.initial_source import boundary_fetch_request
    with pytest.raises(ValueError, match="starts at a minute from an Earth-2 analysis"):
        boundary_fetch_request({"source": "earth2-fcn3", "cycle": MINUTE, "earth2_ic_source": HEALDA,
                                "boundary_cycle_offset_hours": -6, "boundary_lead_offset_hours": 6})


def test_download_budget_reads_the_minute_not_the_hour_before():
    from woof import download_budget
    assert download_budget._cycle({"cycle": MINUTE, "earth2_ic_source": HEALDA},
                                  "earth2-fcn3") == datetime(2026, 11, 5, 7, 40)
    assert download_budget._cycle({"cycle": "2026-11-05T07:40:00Z"}, "earth2-aida") == datetime(2026, 11, 5, 7, 40)
    assert download_budget._cycle({"cycle": "2026-11-05T06:00:00Z"}, "gfs") == datetime(2026, 11, 5, 6)


# ---------------------------------------------------------------- verify_handoff / prep_handoff


def _generated(tmp_path, *, cycle, ic_block=True):
    """A finished fcn3 fetch at ``cycle`` as publish_handoffs leaves it: frames, receipt and handoff."""
    netcdf = pytest.importorskip("netCDF4")
    out = tmp_path / "source"
    out.mkdir()
    files = []
    for lead in (0, 6, 12):
        path = out / f"fcn3-{lead:03d}.nc"
        with netcdf.Dataset(path, "w") as data:
            data.setncattr("earth2_member", 0)
            data.setncattr("earth2_generation_seed", 7)
        files.append({"path": str(path), "member": 0, "lead_hours": lead,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    receipt = {"schema": "gpuwm-earth2-fetch-v2", "source": "earth2-fcn3", "model": "fcn3",
               "model_table_sha256": "t", "cycle": cycle.isoformat(), "forecast_start_hour": 0,
               "members": [0], "runner": {"files": files, "weights": "w", "seed": 7},
               "donor": {"analysis": str(out / "donor.nc"), "supplements": {}}}
    if ic_block:
        receipt["ic_analysis"] = {"model": "healda-v2", "source": HEALDA, "cycle": cycle.isoformat()}
    (out / earth2_run.RECEIPT).write_text(json.dumps(receipt))
    earth2_run.publish_handoffs(receipt, out)
    from woof import fetch_routes
    return json.loads((out / fetch_routes.PREP_ARGUMENTS_NAME).read_text())


def test_verify_handoff_takes_a_minute_forecast_from_an_analysis(tmp_path):
    handoff = _generated(tmp_path, cycle=datetime(2026, 11, 5, 7, 40))
    assert handoff["cycle"] == MINUTE
    hints = {"source": "earth2-fcn3", "cycle": MINUTE, "earth2_ic_source": HEALDA}
    receipt = earth2_run.verify_handoff(hints, handoff, out=tmp_path / "verified")
    assert receipt["cycle"] == MINUTE and len(receipt["files"]) == 3


def test_verify_handoff_refuses_a_minute_without_the_analysis(tmp_path):
    from woof.member_grammar import MemberIdentityRefusal
    handoff = _generated(tmp_path, cycle=datetime(2026, 11, 5, 7, 40), ic_block=False)
    with pytest.raises(ValueError, match="earth2-fcn3 at a minute"):
        earth2_run.verify_handoff({"source": "earth2-fcn3", "cycle": MINUTE}, handoff, out=tmp_path / "v")
    with pytest.raises(MemberIdentityRefusal, match="names no Earth-2 analysis IC"):
        earth2_run.verify_handoff({"source": "earth2-fcn3", "cycle": MINUTE, "earth2_ic_source": HEALDA},
                                  handoff, out=tmp_path / "v")


def test_verify_handoff_refuses_another_analysis_than_named(tmp_path):
    from woof.member_grammar import MemberIdentityRefusal
    handoff = _generated(tmp_path, cycle=datetime(2026, 11, 5, 7, 40))
    with pytest.raises(MemberIdentityRefusal, match="not \\[fetch\\].earth2_ic_source = earth2-aida"):
        earth2_run.verify_handoff({"source": "earth2-fcn3", "cycle": MINUTE, "earth2_ic_source": "earth2-aida"},
                                  handoff, out=tmp_path / "v")


def test_verify_handoff_whole_hour_from_era5_is_unchanged(tmp_path):
    handoff = _generated(tmp_path, cycle=datetime(2026, 11, 5, 6), ic_block=False)
    assert handoff["cycle"] == "2026-11-05T06"
    receipt = earth2_run.verify_handoff({"source": "earth2-fcn3", "cycle": "2026-11-05T06"}, handoff,
                                        out=tmp_path / "v")
    assert receipt["cycle"] == "2026-11-05T06"


def test_prep_handoff_passes_a_minute_handoff_and_reads_a_minute_member_cycle(tmp_path):
    from woof import prep_handoff
    handoff = _generated(tmp_path, cycle=datetime(2026, 11, 5, 7, 40))
    assert prep_handoff.preparation_arguments(handoff) == handoff["argv"]
    staged = dict(handoff, member_set="gefs", member="c00",
                  member_prep={"set": "gefs", "member": "c00", "cycle": MINUTE, "steps": [0],
                               "inputs": str(tmp_path), "output": str(tmp_path), "input_list_after": "x"})
    staged["cycle"] = MINUTE
    # A minute member-preparation cycle is read (analysis ensembles start at a minute): the refusal is now the
    # member's missing inputs, not its cycle; a cycle in neither form is refused by name.
    with pytest.raises(Exception) as caught:
        prep_handoff.preparation_arguments(staged)
    assert "YYYY-MM-DDTHH" not in str(caught.value)
    bad = dict(staged, cycle="2026-11-05 07", member_prep=dict(staged["member_prep"], cycle="2026-11-05 07"))
    with pytest.raises(ValueError, match="neither YYYY-MM-DDTHH nor YYYY-MM-DDTHH:MM"):
        prep_handoff.preparation_arguments(bad)


# ---------------------------------------------------------------- the woof earth2 job


def _fake_fetch(root, cycle):
    """What the fetch-model stage leaves: earth2-run.json and its prep handoff, at the minute."""
    source = root / "source"
    source.mkdir(parents=True, exist_ok=True)
    forecast = source / "fcn3.nc"
    forecast.write_bytes(b"")
    receipt = {"schema": "gpuwm-earth2-fetch-v2", "source": "earth2-fcn3", "model": "fcn3",
               "cycle": cycle.isoformat(), "forecast_start_hour": 0, "members": [0],
               "runner": {"files": [{"path": str(forecast), "member": 0, "lead_hours": 0}],
                          "load_seconds": 1, "inference_seconds": 2},
               "donor": {"analysis": str(source / "donor.nc"), "supplements": {}}, "forecast": str(forecast), "wall_seconds": 5,
               "ic_analysis": {"model": "healda-v2", "source": HEALDA, "cycle": cycle.isoformat()}}
    (source / "earth2-run.json").write_text(json.dumps(receipt))
    earth2_run.publish_handoffs(receipt, source)


def test_the_regional_job_runs_domain_fetch_prep_and_sim_at_the_minute(monkeypatch, tmp_path, capsys):
    spec = earth2_door.build_spec(model="fcn3", cycle=MINUTE, ic_source=HEALDA, hours=12, area=[50, -5, 55, 2])
    seen = {}

    def command(stage, argv, root, receipt):
        argv = [str(item) for item in argv]
        seen.setdefault(stage, argv)
        if stage == "setup":
            # The real wizard, in process, at the argv the job gives it.
            assert cli.main([*argv[3:], "--vram-gib", "32"]) == 0
        elif stage == "fetch-model":
            _fake_fetch(root, datetime(2026, 11, 5, 7, 40))
        elif stage == "sim":
            raise RuntimeError("stop after sim")

    monkeypatch.setattr(earth2_job, "_command", command)
    with pytest.raises(RuntimeError, match="stop after sim"):
        earth2_job.run_job(spec, tmp_path / "job")
    setup = seen["setup"]
    assert setup[3] == "domain" and setup[setup.index("--cycle") + 1] == MINUTE
    assert setup[setup.index("--earth2-ic-source") + 1] == HEALDA
    config = tmp_path / "job" / "regional.toml"
    raw = tomllib.loads(config.read_text())
    assert raw["fetch"]["cycle"] == MINUTE and raw["fetch"]["earth2_ic_source"] == HEALDA
    assert raw["experiment"]["start_time"] == datetime(2026, 11, 5, 7, 40)
    handoff = json.loads((tmp_path / "job" / "source" / "prep-arguments.json").read_text())
    assert handoff["cycle"] == MINUTE
    prep = seen["prep"]
    assert prep[3] == "prep" and prep[prep.index("--experiment-config") + 1] == str(config.resolve())
    assert seen["sim"][3] == "sim"
    # The config the job wrote is one `woof go` plans too.
    capsys.readouterr()
    assert cli.main(["go", str(config), "--dry-run", "--geog-root", str(_geog(tmp_path))]) == 0, capsys.readouterr()


def test_the_nest_job_names_the_analysis_ic_to_cyclone_setup(monkeypatch, tmp_path):
    spec = earth2_door.build_spec(model="fcn3", cycle=MINUTE, ic_source=HEALDA, hours=12, area=[10, -80, 30, -60],
                                  storm="auto", nest=3)
    seen = {}

    def command(stage, argv, root, receipt):
        argv = [str(item) for item in argv]
        seen.setdefault(stage, argv)
        if stage == "fetch-model":
            _fake_fetch(root, datetime(2026, 11, 5, 7, 40))
        elif stage == "setup":
            raise RuntimeError("stop at setup")

    monkeypatch.setattr(earth2_job, "_command", command)
    monkeypatch.setattr(earth2_job, "_preflight", lambda spec: None)  # the tc binaries are not built here
    with pytest.raises(RuntimeError, match="stop at setup"):
        earth2_job.run_job(spec, tmp_path / "job")
    setup = seen["setup"]
    assert setup[3] == "cyclone-setup" and setup[setup.index("--cycle") + 1] == MINUTE
    assert setup[setup.index("--earth2-ic-source") + 1] == HEALDA


def test_cyclone_setup_reads_a_minute_cycle_only_with_the_analysis_ic():
    from woof import cyclone_sources
    with pytest.raises(ValueError, match="earth2-fcn3 at a minute"):
        cyclone_sources.resolve_cycle(MINUTE, source="earth2-fcn3")
    token = cyclone_sources.EARTH2_IC_SOURCE.set(HEALDA)
    try:
        assert cyclone_sources.resolve_cycle(MINUTE, source="earth2-fcn3") == datetime(2026, 11, 5, 7, 40)
    finally:
        cyclone_sources.EARTH2_IC_SOURCE.reset(token)
    assert cyclone_sources.cycle_stamp(datetime(2026, 11, 5, 7, 40)) == "202611050740"
    assert cyclone_sources.cycle_stamp(datetime(2026, 11, 5, 6)) == "2026110506"


# ---------------------------------------------------------------- review follow-ups


def test_a_whole_hour_analysis_ic_job_keeps_main_s_setup_argv_and_config(monkeypatch, tmp_path, capsys):
    """A whole-hour job from healda-v2 names no IC to setup: its config, fetch argv and handoff checks are main's."""
    spec = earth2_door.build_spec(model="fcn3", cycle="2026-11-05T06", ic_source=HEALDA, hours=12,
                                  area=[50, -5, 55, 2])
    seen = {}

    def command(stage, argv, root, receipt):
        argv = [str(item) for item in argv]
        seen.setdefault(stage, argv)
        if stage == "setup":
            assert cli.main([*argv[3:], "--vram-gib", "32"]) == 0
        raise RuntimeError("stop after setup")

    monkeypatch.setattr(earth2_job, "_command", command)
    with pytest.raises(RuntimeError, match="stop after setup"):
        earth2_job.run_job(spec, tmp_path / "job")
    setup = seen["setup"]
    assert "--earth2-ic-source" not in setup and setup[setup.index("--cycle") + 1] == "2026-11-05T06"
    raw = tomllib.loads((tmp_path / "job" / "regional.toml").read_text())
    assert raw["fetch"]["cycle"] == "2026-11-05T06" and "earth2_ic_source" not in raw["fetch"]
    from woof.runplan import _fetch_arguments_from_hints
    assert "--earth2-ic-source" not in _fetch_arguments_from_hints(raw["fetch"], out=Path("data"))
    from woof import download_budget
    assert "earth2_ic_source" not in (download_budget.request_from_arguments(
        _fetch_arguments_from_hints(raw["fetch"], out=Path("data"))) or {})


def test_a_whole_hour_cyclone_table_names_no_ic(monkeypatch):
    from woof import cyclone_sources
    token = cyclone_sources.EARTH2_IC_SOURCE.set(HEALDA)
    try:
        assert cyclone_sources.resolve_cycle("2026-11-05T06", source="earth2-fcn3") == datetime(2026, 11, 5, 6)
    finally:
        cyclone_sources.EARTH2_IC_SOURCE.reset(token)


def test_the_ic_hint_and_initial_source_together_are_refused_by_name():
    with pytest.raises(ValueError, match="earth2_ic_source and initial_source .* keep one"):
        fetch.validate_fetch_hints({"source": "earth2-fcn3", "cycle": MINUTE, "hours": 6,
                                    "earth2_ic_source": HEALDA, "initial_source": "earth2-aida"}, source="t")


def test_the_0740_config_renders_start_minute_40_and_its_frames_are_not_retimed(tmp_path, capsys):
    """The WRF namelist for the job's config starts at 07:40, and the forecast's own frames (07:40 + k x 6 h)
    are the forcing times as they are: this route writes no met_em files; its forcing frames carry these times."""
    import re
    from woof import mapped_direct
    from woof.hrrr_route_inputs import render_namelist_input
    from tests.test_wrf_minute_starts import _series_at
    code, out = _domain(tmp_path, extra=["--earth2-ic-source", HEALDA])
    assert code == 0
    exp = domain_wizard.experiment_from_text(out.read_text(), source=str(out))
    text = render_namelist_input(exp)

    def value(key):
        return re.search(rf"^\s*{key}\s*=\s*([^,\n]+)", text, re.M).group(1).strip()

    assert (value("start_year"), value("start_month"), value("start_day"), value("start_hour"),
            value("start_minute"), value("start_second")) == ("2026", "11", "05", "07", "40", "00")
    # The boundary interval the preparation and WRF read is namelist.wps's (the forecast's 6 h step).
    assert "interval_seconds = 21600" in out.with_suffix(".namelist.wps").read_text()
    frames = _series_at(datetime(2026, 11, 5, 7, 40), 3, step_hours=6)
    assert mapped_direct._retimed_to_start(frames, exp.start_time, exp.run_seconds,
                                           separate_initial=False) is frames
    kept = mapped_direct._within_run_window(frames, exp.start_time, exp.run_seconds)
    assert [f"met_em.d01.{s.valid_time:%Y-%m-%d_%H:%M:%S}.nc" for s in kept] == [
        "met_em.d01.2026-11-05_07:40:00.nc", "met_em.d01.2026-11-05_13:40:00.nc",
        "met_em.d01.2026-11-05_19:40:00.nc"]


def test_schedule_matching_keeps_the_minute():
    assert fetch.cycle_key("2026-11-05T07:40") == fetch.cycle_key("2026-11-05T07:40:00Z") == MINUTE
    assert fetch.cycle_key("2026-11-05T06") == fetch.cycle_key("2026-11-05T06:00:00Z") == "2026-11-05T06"
    assert fetch.cycle_key("2026-11-05T07:40") != fetch.cycle_key("2026-11-05T07:20")
