"""Background by date (fork; "RDA anywhere" item A6): ``--background auto`` picks the best source row valid on the
run's date (ifs-0p1 > ifs-gfs-top > gfs > era5) among the recipe's backgrounds, refuses by name when none is, and
runs only on a mesh receipt built from the row it chose; ``era5`` is a fork background; ``woof rda coverage
--start`` says which background and which conventional observations serve the date.  No data is read."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from unittest import mock

import pytest

from woof_rda import area as rda_area
from woof_rda import backgrounds, cli, coverage
from woof_rda.config import load_and_validate_config
from woof_rda.configs import CONFIGS_DIR, FORK_RECIPES
from woof_rda.engines.fourdvar import runner
from woof_rda.errors import RefusedInputError

UTC = dt.timezone.utc
NOW = dt.datetime(2026, 12, 15, 12, tzinfo=UTC)
ANY = ("ifs", "ifs-0p1", "gfs", "era5")
AREA_RECIPE = CONFIGS_DIR / FORK_RECIPES[("4dvar", "area")]


def _t(*a):
    return dt.datetime(*a, tzinfo=UTC)


def _pick(t0, admitted=ANY, spin=12.0, fc=3.0, now=NOW):
    return backgrounds.choose_auto(t0, admitted=admitted, window_minutes=15, spinup_hours=spin, forecast_hours=fc,
                                   now=now)


def test_the_ranking_and_windows():
    assert backgrounds.AUTO_RANKING == ("ifs-0p1", "ifs-gfs-top", "gfs", "era5")
    assert "ifs" not in backgrounds.AUTO_RANKING          # the 13-level row stops at 50 hPa
    for row in backgrounds.AUTO_RANKING:
        w = backgrounds.SOURCE_WINDOWS[row]
        assert row in backgrounds.SOURCE_ROWS[w.background] and w.basis
    assert backgrounds.SOURCE_ROWS["era5"] == ("era5", "era5-cds") and "era5" in backgrounds.FORK_BACKGROUNDS
    assert backgrounds.AUTO not in backgrounds.BACKGROUNDS


def test_the_windows_agree_with_the_regional_doors_table():
    init_sources = pytest.importorskip("woof.hex.init_sources")
    rows = {r["id"]: r for r in init_sources.load_table()["sources"]}
    for row in backgrounds.SOURCE_WINDOWS:
        assert row in rows and rows[row].get("coverage", "global") == "global"
    for row in ("ifs-0p1", "ifs-gfs-top", "gfs"):
        assert backgrounds.SOURCE_WINDOWS[row].lag_hours == rows[row]["posting"]["lag_minutes"] / 60.0
    # ifs-0p1's first usable cycle is the first one its cycles block does not refuse
    w = backgrounds.SOURCE_WINDOWS["ifs-0p1"]
    init_sources.admit_cycle(rows["ifs-0p1"], w.first)
    with pytest.raises(Exception, match="no soil"):
        init_sources.admit_cycle(rows["ifs-0p1"], w.first - dt.timedelta(hours=6))
    # ifs-gfs-top reads only the ifs/0p25/oper layout (first object 2024-02-28 12Z); before the 2024-12-02 18Z run
    # it takes terrain from the 2024-12-03 00Z step-0 z, as the ifs row, and before 2024-11-12 its soil is st/swvl
    donor = [p for p in rows["ifs-gfs-top"]["products"] if p["role"] == "terrain_donor"]
    assert donor and any("/20241203/00z/" in u for u in donor[0]["url"])
    fdonor = [p for p in rows["ifs-gfs-top"]["forecast"]["products"] if p["role"] == "terrain_donor"]
    assert fdonor and any("/20241203/00z/" in u for u in fdonor[0]["url"])
    assert all("/ifs/0p25/oper/" in u or "noaa-gfs" in u
               for p in rows["ifs-gfs-top"]["products"] for u in p["url"])
    assert rows["era5"]["boundaries"]["analysis_every_hours"] == 1   # analyses only


@pytest.mark.parametrize("t0, row", [
    (_t(2026, 12, 10, 12), "ifs-0p1"),
    (_t(2024, 12, 10, 12), "ifs-gfs-top"),
    (_t(2024, 6, 10, 12), "ifs-gfs-top"),   # terrain from the 2024-12-03 00Z step-0 z
    (_t(2024, 2, 29, 12), "ifs-gfs-top"),
    (_t(2024, 2, 28, 12), "gfs"),           # its 12 h spin-up starts before the 2024-02-28 12Z run
    (_t(2019, 6, 10, 12), "gfs"),           # GFS through NSF NCAR GDEX
    (_t(2010, 6, 10, 12), "era5"),
    (_t(1941, 1, 1, 12), "era5"),
])
def test_auto_picks_by_date(t0, row):
    c = _pick(t0)
    assert c.source_row == row and c.background == backgrounds.SOURCE_WINDOWS[row].background
    rec = c.as_record()
    assert rec["requested"] == "auto" and rec["source_row"] == row
    assert [p["source_row"] for p in rec["passed_over"]] == list(
        backgrounds.AUTO_RANKING[:backgrounds.AUTO_RANKING.index(row)])


def test_auto_at_a_sources_first_cycle():
    # a 12 h spin-up before 2026-10-21 00Z starts at 2026-10-20 11:45, before ifs-0p1's first usable cycle (12Z)
    t0 = _t(2026, 10, 21, 0)
    assert _pick(t0).source_row == "ifs-gfs-top"
    assert _pick(t0, spin=0.0).source_row == "ifs-0p1"


def test_auto_init_time_and_cycle():
    c = _pick(_t(2024, 12, 10, 12))
    assert c.init_valid == _t(2024, 12, 9, 23, 45) and c.source_cycle == _t(2024, 12, 9, 12)
    assert c.run_end == _t(2024, 12, 10, 15)
    c = _pick(_t(2024, 12, 10, 12), spin=0.0)
    assert c.init_valid == _t(2024, 12, 10, 12) and c.source_cycle == _t(2024, 12, 10, 12)
    assert _pick(_t(2010, 6, 10, 12)).source_cycle is None       # ERA5: hourly analyses
    # GFS before 2021 comes from GDEX, which keeps 3-hourly leads only
    assert _pick(_t(2019, 6, 10, 12)).as_record()["regional_args"] == ["--boundary-interval-hours", "3"]
    assert _pick(_t(2022, 6, 10, 12), admitted=("gfs",)).as_record()["regional_args"] == []


def test_auto_near_real_time():
    # an hour ago: no IFS run that old is posted, so the newest posted cycle is a forecast from before the init
    c = _pick(NOW - dt.timedelta(hours=1), spin=0.0)
    assert c.source_row == "ifs-0p1" and c.source_cycle <= NOW - dt.timedelta(minutes=575)
    # ERA5 is days behind: a run ending three days ago cannot take it; one ending ten days ago can
    era5_only = ("era5",)
    with pytest.raises(RefusedInputError, match="days behind real time"):
        _pick(NOW - dt.timedelta(days=3), admitted=era5_only)
    assert _pick(NOW - dt.timedelta(days=10), admitted=era5_only).source_row == "era5"


def test_auto_takes_utc_and_refuses_the_future():
    plus2 = dt.timezone(dt.timedelta(hours=2))
    c = _pick(dt.datetime(2024, 12, 10, 14, tzinfo=plus2), spin=0.0)
    assert c.init_valid == _t(2024, 12, 10, 12) and c.source_cycle == _t(2024, 12, 10, 12)
    with pytest.raises(RefusedInputError, match="in the future"):
        _pick(NOW + dt.timedelta(hours=1))


def test_auto_refuses_a_lead_the_row_does_not_post():
    # a 150 h forecast from the 12Z cycle: ifs-gfs-top posts 144 h, GFS 384 h
    with pytest.raises(RefusedInputError, match="it posts 144 h"):
        _pick(_t(2024, 12, 10, 12), admitted=("ifs",), spin=0.0, fc=150.0)
    assert _pick(_t(2024, 12, 10, 12), admitted=("ifs", "gfs"), spin=0.0, fc=150.0).source_row == "gfs"


def test_auto_refuses_by_name():
    with pytest.raises(RefusedInputError) as e:
        _pick(_t(1939, 6, 1, 12))
    msg = str(e.value)
    assert msg.startswith("NO BACKGROUND for --background auto at 1939-06-01T12:00Z")
    for row in backgrounds.AUTO_RANKING:
        assert f"{row}: its archive starts" in msg
    # the recipe's admitted backgrounds bound the choice (a region recipe without era5)
    with pytest.raises(RefusedInputError, match="era5: the recipe does not admit --background era5"):
        _pick(_t(2010, 6, 10, 12), admitted=("ifs", "ifs-0p1", "gfs"))


def test_check_auto_receipt(tmp_path):
    c = _pick(_t(2024, 12, 10, 12))
    rec = tmp_path / "mesh_receipt.json"
    rec.write_text(json.dumps({"background_source": "ifs-gfs-top", "lbc_source": "ifs-gfs-top"}))
    backgrounds.check_auto_receipt(c, rec)
    rec.write_text(json.dumps({"background_source": "ifs", "lbc_source": "ifs"}))
    with pytest.raises(RefusedInputError, match=r"auto chose ifs-gfs-top .* built from 'ifs'.*--background ifs"):
        backgrounds.check_auto_receipt(c, rec)
    backgrounds.check_auto_receipt(c, tmp_path / "missing.json")     # the runner refuses a missing receipt
    # a row holding the chosen row's data is accepted (GDEX's GFS, ERA5 through the CDS); another background's not
    old = _pick(_t(2019, 6, 10, 12))
    for row in ("gfs", "gfs-gdex", "gfs-rrfs"):
        rec.write_text(json.dumps({"background_source": row}))
        backgrounds.check_auto_receipt(old, rec)
    rec.write_text(json.dumps({"background_source": "era5-cds"}))
    backgrounds.check_auto_receipt(_pick(_t(2010, 6, 10, 12)), rec)
    with pytest.raises(RefusedInputError, match="--background era5 to run on it"):
        backgrounds.check_auto_receipt(old, rec)


def test_era5_is_admitted_by_the_any_area_recipes_only():
    for key in ("area", "area_spherical"):
        cfg, _, _ = load_and_validate_config("4dvar", background="era5", config_arg=FORK_RECIPES[("4dvar", key)])
        assert "era5" in cfg["backgrounds"]
    with pytest.raises(RefusedInputError, match="BACKGROUND MISMATCH"):
        load_and_validate_config("4dvar", background="era5", config_arg=FORK_RECIPES[("4dvar", "europe")])
    assert backgrounds.check_mesh_receipt("era5", {"background_source": "era5-cds"}, Path("m.json")) == {
        "background_source": "era5-cds"}
    with pytest.raises(RefusedInputError, match="BACKGROUND MISMATCH"):
        backgrounds.check_mesh_receipt("era5", {"background_source": "gfs"}, Path("m.json"))
    assert backgrounds.default_spinup_hours("era5", "correct") == backgrounds.DEFAULT_SPINUP_HOURS


def _run_args(tmp_path, t0):
    rec = tmp_path / "m.json"
    return ["run", "--engine", "4dvar", "--start", t0, "--mesh-receipt", str(rec), "--obs-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "o")]


def test_cli_background_auto(tmp_path, capsys):
    seen = {}
    rec = tmp_path / "m.json"
    with mock.patch.object(runner, "run_full_cycle", side_effect=lambda **k: seen.update(k) or {}), \
         mock.patch.object(cli, "_fourdvar_publish"), mock.patch.object(cli, "_refuse_empty_window"), \
         mock.patch.object(backgrounds, "choose_auto", wraps=backgrounds.choose_auto) as chooser:
        rec.write_text(json.dumps({"background_source": "gfs", "lbc_source": "gfs"}))
        args = [*_run_args(tmp_path, "2019-06-10T12:00:00Z"), "--area", "circle:-34.6,-58.4,250"]
        assert cli.main([*args, "--background", "auto"]) == 0
        assert seen["background"] == "gfs" and seen["config_path"] == AREA_RECIPE.resolve()
        kw = chooser.call_args.kwargs
        assert kw["spinup_hours"] == 12.0 and kw["window_minutes"] == 15 and kw["forecast_hours"] == 3.0
        assert "era5" in kw["admitted"]
        done = json.loads((tmp_path / "o" / "background_auto.json").read_text())
        assert done["source_row"] == "gfs" and [p["source_row"] for p in done["passed_over"]] == [
            "ifs-0p1", "ifs-gfs-top"]
        assert cli.main([*args, "--background", "auto", "--spinup-hours", "0", "--skip-forecast"]) == 0
        assert chooser.call_args.kwargs["spinup_hours"] == 0.0 and chooser.call_args.kwargs["forecast_hours"] == 0.0
        # the receipt must come from the chosen row
        rec.write_text(json.dumps({"background_source": "era5", "lbc_source": "era5"}))
        assert cli.main([*args, "--background", "auto"]) == 3
        assert "--background auto chose gfs" in capsys.readouterr().err
        assert cli.main([*args, "--background", "era5"]) == 0 and seen["background"] == "era5"
        # a date nothing reaches is refused by name before the GPU
        assert cli.main([*_run_args(tmp_path, "1939-06-10T12:00:00Z"), "--area", "box:3,7,50,54",
                         "--background", "auto"]) == 3
        assert "NO BACKGROUND for --background auto" in capsys.readouterr().err
    # without --area or --config there is no recipe to choose for; the fast engine takes HRRR only
    assert cli.main([*_run_args(tmp_path, "2024-12-10T12:00:00Z"), "--background", "auto"]) == 3
    assert "--background auto needs --area" in capsys.readouterr().err
    assert cli.main(["run", "--engine", "fast", "--background", "auto", "--out-dir", str(tmp_path)]) == 3
    assert "UNSUPPORTED --background auto FOR --engine fast" in capsys.readouterr().err


def test_cli_default_background_is_unchanged(tmp_path):
    seen = {}
    with mock.patch.object(runner, "run_full_cycle", side_effect=lambda **k: seen.update(k) or {}), \
         mock.patch.object(cli, "_fourdvar_publish"), mock.patch.object(cli, "_refuse_empty_window"), \
         mock.patch.object(backgrounds, "choose_auto") as chooser:
        assert cli.main([*_run_args(tmp_path, "2019-06-10T12:00:00Z"), "--area", "box:3,7,50,54"]) == 0
    assert seen["background"] == "ifs" and not chooser.called
    assert not (tmp_path / "o" / "background_auto.json").exists()


def test_coverage_by_date():
    area = rda_area.parse("circle:-34.6,-58.4,250")
    assert "by_date" not in coverage.report(area)
    old = coverage.report(area, _t(2019, 6, 10, 12), now=NOW)["by_date"]
    assert old["background"]["auto"]["source_row"] == "gfs"
    assert "woof hex regional --source gfs --boundary-interval-hours 3" in old["background"]["auto"]["build"]
    assert old["conventional_obs"]["wis2"].startswith("not archived")
    new = coverage.report(area, _t(2026, 12, 1, 12), spinup_hours=0.0, now=NOW)["by_date"]
    assert new["background"]["auto"]["source_row"] == "ifs-0p1" and new["spinup_hours"] == 0.0
    assert new["conventional_obs"]["use"] == "wis2"
    pre = coverage.report(area, _t(1939, 6, 1, 12), now=NOW)["by_date"]
    assert pre["background"]["auto"] is None and "NO BACKGROUND" in pre["background"]["refusal"]
    text = coverage._text(coverage.report(area, _t(2019, 6, 10, 12), now=NOW))
    assert "--background auto takes gfs" in text and "not ifs-gfs-top: its archive starts" in text
    assert cli.main(["coverage", "--area", "box:35,38,-3,0", "--start", "2019-06-10T12:00Z",
                     "--spinup-hours", "0"]) == 0


def test_conventional_obs_by_date():
    f = coverage.conventional_obs_by_date
    assert f(_t(2026, 12, 1, 12), NOW, prepbufr_builder=False)["use"] == "wis2"
    old = f(_t(2019, 6, 10, 12), NOW, prepbufr_builder=True)
    assert old["use"] == "prepbufr" and old["wis2"].startswith("not archived")
    missing = f(_t(2019, 6, 10, 12), NOW, prepbufr_builder=False)
    assert missing["use"] is None and "build-prepbufr" in missing["gdas_prepbufr"]
    recent = f(NOW - dt.timedelta(hours=3), NOW, prepbufr_builder=True)
    assert recent["use"] == "prepbufr" and recent["wis2"].startswith("maybe not archived yet")
    assert f(_t(1990, 1, 1), NOW, prepbufr_builder=True)["use"] is None
