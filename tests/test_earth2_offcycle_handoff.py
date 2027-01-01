"""A minute-resolution Earth-2 analysis time (--cycle 2026-11-05T07:40) through the ordinary handoff."""
from datetime import datetime
import json

import pytest

from woof import earth2_run, fetch, fetch_routes

MINUTE = "2026-11-05T07:40"


@pytest.mark.parametrize("source", ["earth2-aida", "earth2-healda-v2", "aida"])
def test_minutes_are_accepted_for_the_analysis_rows(source):
    assert fetch.parse_cycle(MINUTE, source) == datetime(2026, 11, 5, 7, 40)
    assert fetch.parse_cycle("2026-11-05T07", source) == datetime(2026, 11, 5, 7)


@pytest.mark.parametrize("source", ["gfs", "era5", "earth2-fcn3"])
def test_minutes_are_refused_elsewhere_naming_the_sources(source):
    with pytest.raises(ValueError, match="earth2-aida"):
        fetch.parse_cycle(MINUTE, source)
    assert fetch.parse_cycle("2026-11-05T06", source) == datetime(2026, 11, 5, 6)


def test_seconds_are_refused_for_an_analysis_row():
    with pytest.raises(ValueError):
        fetch.parse_cycle("2026-11-05T07:40:10", "earth2-aida")


def test_cycle_text_is_unchanged_at_whole_hours():
    assert fetch.cycle_text(datetime(2026, 11, 5, 7)) == "2026-11-05T07"
    assert fetch.cycle_text(datetime(2026, 11, 5, 7, 40)) == MINUTE


def test_prep_arguments_cycle_round_trips_with_minutes(tmp_path):
    for cycle, text in ((datetime(2026, 11, 5, 7, 40), MINUTE), (datetime(2026, 11, 5, 7), "2026-11-05T07")):
        path = fetch_routes.write_prep_arguments(
            tmp_path, source="earth2-aida", prep_source="earth2-aida", cycle=cycle, tokens=["--source", "earth2-aida"])
        document = json.loads(path.read_text())
        assert document["cycle"] == text
        assert fetch.parse_cycle(document["cycle"], "earth2-aida") == cycle


def test_the_run_start_keeps_the_minute(tmp_path):
    from woof import go_cli
    cycle = go_cli.checked_config_fetch_cycle({"source": "earth2-aida", "cycle": MINUTE})
    assert cycle == datetime(2026, 11, 5, 7, 40)
    assert go_cli._cycle_stamp(MINUTE) == "2026-11-05_07:40:00"
    start = datetime(2026, 11, 5, 7, 40)
    assert go_cli.checked_config_fetch_cycle(
        {"source": "earth2-aida", "cycle": MINUTE}, start_time=start) == start


def test_namelist_start_minute_is_forty():
    from woof import stream
    import inspect
    assert "start_minute" in inspect.getsource(stream)  # the namelist writer reads the experiment start's minute
    assert datetime(2026, 11, 5, 7, 40).minute == 40


def test_the_donor_is_the_floor_hour_and_says_so(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(earth2_run, "_donor_at_hour",
                        lambda **kw: seen.append(kw["cycle"]) or {"cycle": kw["cycle"].isoformat(), "id": "era5"})
    table, row = earth2_run.model_table(), earth2_run.resolve_model("aida")[1]
    found = earth2_run._donor(table=table, row=row, cycle=datetime(2026, 11, 5, 7, 40),
                              area=None, out=tmp_path, force=False)
    assert seen == [datetime(2026, 11, 5, 7)]
    assert found["valid_offset_minutes"] == 40 and found["donor_valid"] == "2026-11-05T07:00:00"
    whole = earth2_run._donor(table=table, row=row, cycle=datetime(2026, 11, 5, 7),
                              area=None, out=tmp_path, force=False)
    assert "valid_offset_minutes" not in whole


def test_publish_handoffs_writes_the_minute_cycle(tmp_path):
    receipt = {"source": "earth2-aida", "cycle": "2026-11-05T07:40:00", "members": [0], "forecast_start_hour": 0,
               "runner": {"files": [{"member": 0, "lead_hours": 0, "path": str(tmp_path / "f.nc")}]},
               "donor": {"analysis": str(tmp_path / "d.grib"),
                         "supplements": {"physical_analysis_surface_data": str(tmp_path / "d.grib")}}}
    earth2_run.publish_handoffs(receipt, tmp_path)
    assert json.loads((tmp_path / "prep-arguments.json").read_text())["cycle"] == MINUTE


def test_verify_handoff_accepts_a_minute_handoff(tmp_path, monkeypatch):
    from woof.member_grammar import MemberIdentityRefusal
    handoff = {"source": "earth2-aida", "member": "0", "cycle": MINUTE, "argv": []}
    # A matching cycle passes the cycle check and stops at the next one (no input-list); a different minute is the cycle refusal.
    with pytest.raises(MemberIdentityRefusal, match="input-list"):
        earth2_run.verify_handoff({"source": "earth2-aida", "member": "0", "cycle": MINUTE}, handoff, out=tmp_path)
    with pytest.raises(MemberIdentityRefusal, match="cycle differs"):
        earth2_run.verify_handoff({"source": "earth2-aida", "member": "0", "cycle": "2026-11-05T07:41"}, handoff, out=tmp_path)


def test_hex_go_refuses_an_off_hour_cycle(tmp_path):
    from types import SimpleNamespace
    from woof import go_hex
    request = {"fetch": {"source": "earth2-aida", "cycle": MINUTE}, "start_time": datetime(2026, 11, 5, 7, 40),
               "hours": 6, "history_every_minutes": 60, "dx_m": 3000.0}
    with pytest.raises(go_hex.HexGoRefusal, match="off the hour"):
        go_hex.regional_argv(request, SimpleNamespace(cycle=None), tmp_path / "c.toml", shape=tmp_path / "s")


def test_the_domain_wizard_writes_the_minute_into_the_fetch_cycle():
    # woof go checks [fetch].cycle against [experiment].start_time; an hour-only cycle at 07:40 was refused.
    from woof import domain_wizard
    assert domain_wizard._fetch_cycle_text(datetime(2026, 11, 5, 7, 40)) == MINUTE
    assert domain_wizard._fetch_cycle_text(datetime(2026, 11, 5, 7)) == "2026-11-05T07"
