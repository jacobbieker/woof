"""Any-area runs (fork; "RDA anywhere", item A1): --area parsing, the ``region: area`` recipe, the empty-window
refusal and ``woof rda coverage``."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import yaml

from woof_rda import area as rda_area
from woof_rda import cli, coverage, regions
from woof_rda.config import load_and_validate_config
from woof_rda.configs import CONFIGS_DIR, FORK_RECIPES
from woof_rda.engines.fourdvar import runner
from woof_rda.errors import MissingDataError, RefusedInputError

AREA_RECIPE = CONFIGS_DIR / FORK_RECIPES[("4dvar", "area")]


def test_box_and_dateline_box():
    a = rda_area.parse("box:3,7,50,54")
    assert (a.kind, a.bounds_wesn(), a.center_lat, a.center_lon) == ("box", (3.0, 7.0, 50.0, 54.0), 52.0, 5.0)
    assert not a.crosses_dateline and a.regional_refusal() is None
    d = rda_area.parse("box:170,-170,-10,10")
    assert d.crosses_dateline and d.center_lon == -180.0
    assert d.in_bbox(0.0, 175.0) and d.in_bbox(0.0, -175.0) and d.in_bbox(0.0, 180.0)
    assert not d.in_bbox(0.0, 0.0) and not d.in_bbox(11.0, 175.0)
    assert "180th meridian" in d.regional_refusal()
    ring = rda_area.parse("box:-180,180,-10,10")
    assert ring.full_longitude and "every longitude" in ring.regional_refusal()


def test_circle_bounding_box():
    r = rda_area.EARTH_RADIUS_KM * np.radians(1.0)          # one degree of great circle
    c = rda_area.parse(f"circle:0,20,{r}")
    w, e, s, n = c.bounds_wesn()
    assert (w, e, s, n) == pytest.approx((19.0, 21.0, -1.0, 1.0))
    assert c.contains(0.0, 20.9) and not c.contains(0.9, 20.9)
    hi = rda_area.parse(f"circle:60,0,{r}")                 # longitude half-width asin(sin d / cos lat)
    assert hi.east == pytest.approx(np.degrees(np.arcsin(np.sin(np.radians(1.0)) / np.cos(np.radians(60.0)))))
    wrap = rda_area.parse("circle:0,179.5,250")
    assert wrap.crosses_dateline and wrap.west > 0 > wrap.east
    pole = rda_area.parse("circle:89,0,500")
    assert pole.full_longitude and pole.north == 90.0
    assert "latitude" in pole.regional_refusal()


def test_cap_and_global():
    n = rda_area.parse("cap:N,70")
    assert (n.south, n.north, n.full_longitude) == (70.0, 90.0, True)
    assert rda_area.parse("cap:S,60").bounds_wesn() == rda_area.parse("cap:s,-60").bounds_wesn() == (-180, 180, -90, -60)
    g = rda_area.parse("GLOBAL")
    assert g.kind == "global" and "global 4D-Var" in g.regional_refusal()


@pytest.mark.parametrize("spec", ["", "3,7,50,54", "box:3,7,54,50", "box:3,3,50,54", "box:3,7,50", "box:a,7,50,54",
                                  "circle:0,0,0", "circle:95,0,100", "circle:0,0,20000", "cap:E,70", "cap:N,90",
                                  "box:3,7,50,nan", "disc:0,0,10"])
def test_bad_areas_are_refused(spec):
    with pytest.raises(RefusedInputError, match="INVALID --area"):
        rda_area.parse(spec)


def test_builder_bounds():
    assert rda_area.builder_bounds(None, "box:3,7,50,54") == (3.0, 7.0, 50.0, 54.0)
    assert rda_area.builder_bounds("3,7,50,54", None) == (3.0, 7.0, 50.0, 54.0)
    for b, a in ((None, None), ("3,7,50,54", "box:3,7,50,54")):
        with pytest.raises(RefusedInputError, match="exactly one"):
            rda_area.builder_bounds(b, a)
    with pytest.raises(RefusedInputError, match="AREA NOT SUPPORTED"):
        rda_area.builder_bounds(None, "box:170,-170,-10,10")


def test_the_area_recipe_is_the_southern_africa_recipe_but_for_its_region():
    za = yaml.safe_load((CONFIGS_DIR / "4dvar_southern_africa_ifs_2026-12-13.yaml").read_text(encoding="utf-8"))
    anywhere = yaml.safe_load(AREA_RECIPE.read_text(encoding="utf-8"))
    assert anywhere.pop("region") == "area" and za.pop("region") == "southern_africa"
    anywhere.pop("recipe_version"), za.pop("recipe_version")
    # item A6: the any-area recipes also admit era5
    assert anywhere.pop("backgrounds") == za.pop("backgrounds") + ["era5"]
    # item A6: and a VRAM floor measured on a 48 GB card
    assert anywhere["hardware_gates"].pop("min_vram_gib") < za["hardware_gates"].pop("min_vram_gib") == 80.0
    assert anywhere == za
    load_and_validate_config("4dvar", background="ifs", config_arg=AREA_RECIPE, verify_lock=True)


def test_the_a4_area_recipes_are_the_first_ones_but_for_radio_occultation_and_sources():
    for key in ("area", "area_spherical"):
        new = yaml.safe_load((CONFIGS_DIR / FORK_RECIPES[("4dvar", f"{key}_ro")]).read_text(encoding="utf-8"))
        old = yaml.safe_load((CONFIGS_DIR / FORK_RECIPES[("4dvar", key)]).read_text(encoding="utf-8"))
        assert FORK_RECIPES[("4dvar", key)].endswith("_2026-12-13.yaml")   # the defaults stay (no result change)
        load_and_validate_config("4dvar", background="ifs", config_arg=CONFIGS_DIR / FORK_RECIPES[("4dvar", f"{key}_ro")],
                                 verify_lock=True)
        assert new.pop("recipe_version").endswith("2026-12-14") and old.pop("recipe_version").endswith("2026-12-13")
        o = new["observations"]
        assert o.pop("gnss_ro") is True and o.pop("ro_heights_m") == [1000.0, 30000.0]
        assert o.pop("ro_thin_m") == 300.0 and o.pop("ro_window_min") == 180
        assert o.pop("sources") == {"surface": ["wis2", "prepbufr"], "upper": ["wis2", "prepbufr"],
                                    "ro": ["wis2", "gdas"]}
        assert new["stage1_synoptic"]["weights"].pop("w_ro") == 137.0
        assert new["stage2_storm"]["weights"].pop("w_ro") == 15.0
        assert new == old


def test_region_area_resolves_from_the_command_line():
    cfg = {"region": "area"}
    with pytest.raises(RefusedInputError, match="RECIPE NEEDS AN AREA"):
        regions.resolve(cfg, "4dvar")
    a = rda_area.parse("circle:-34.6,-58.4,250")
    prof = regions.resolve(cfg, "4dvar", area=a)
    assert prof.name == "area" and prof.radar_network is None and prof.area is a
    assert prof.as_receipt()["area"]["kind"] == "circle"
    assert regions.assert_domain_and_radars(a.center_lat, a.center_lon, a.bounds_wesn(), prof) == []
    with pytest.raises(RefusedInputError, match="DOES NOT ADMIT --engine fast"):
        regions.resolve(cfg, "fast", area=a)
    with pytest.raises(RefusedInputError, match="AREA NOT SUPPORTED"):
        regions.resolve(cfg, "4dvar", area=rda_area.parse("cap:S,70"))
    # a recipe with a fixed region takes an area inside it, and refuses one outside
    assert regions.resolve({"region": "europe"}, "4dvar", area=rda_area.parse("box:3,7,50,54")).name == "europe"
    with pytest.raises(RefusedInputError, match="outside region europe"):
        regions.resolve({"region": "europe"}, "4dvar", area=a)
    with pytest.raises(RefusedInputError, match="built-in region"):
        regions.from_mapping({"name": "area"} | {k: None for k in regions._FIELDS})
    # CONUS profiles (and their receipts) are untouched
    assert "area" not in regions.CONUS.as_receipt() and regions.resolve({}, "4dvar").area is None


def _run_args(tmp_path):
    return ["run", "--engine", "4dvar", "--start", "2025-03-15T18:00:00Z", "--mesh-receipt", "m.json",
            "--obs-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")]


def test_cli_area_takes_the_area_recipe(tmp_path, capsys):
    seen = {}
    with mock.patch.object(runner, "run_full_cycle", side_effect=lambda **k: seen.update(k) or {}), \
         mock.patch.object(cli, "_fourdvar_publish") as publish, mock.patch.object(cli, "_refuse_empty_window"):
        assert cli.main([*_run_args(tmp_path), "--area", "circle:-34.6,-58.4,250"]) == 0
        assert seen["config_path"] == AREA_RECIPE.resolve() and seen["background"] == "ifs"
        assert seen["area"].kind == "circle"
        assert publish.call_args.args[4] == seen["area"].bounds_text()
        assert cli.main([*_run_args(tmp_path), "--area", "box:100,120,0,20", "--background", "gfs"]) == 0
        assert seen["background"] == "gfs" and seen["config_path"] == AREA_RECIPE.resolve()
        # item A4: radio occultation is opt-in (the defaults stay the 2026-12-13 recipes)
        assert cli.main([*_run_args(tmp_path), "--area", "box:100,120,0,20", "--radio-occultation"]) == 0
        assert seen["config_path"] == (CONFIGS_DIR / FORK_RECIPES[("4dvar", "area_ro")]).resolve()
        assert cli.main([*_run_args(tmp_path), "--area", "cap:N,80", "--radio-occultation"]) == 0
        assert seen["config_path"] == (CONFIGS_DIR / FORK_RECIPES[("4dvar", "area_spherical_ro")]).resolve()
    assert cli.main([*_run_args(tmp_path), "--area", "box:3,7,50,54", "--background", "rrfs",
                     "--radio-occultation"]) == 3
    assert "--radio-occultation picks" in capsys.readouterr().err
    assert cli.main([*_run_args(tmp_path), "--area", "box:3,7,50,54", "--center=52,5"]) == 3
    assert "--area replaces" in capsys.readouterr().err
    # item A2: an area across the 180th meridian takes the spherical any-area recipe (tests/test_locator.py)
    # item A5: a global area runs the global 4D-Var front door (tests/test_global_run.py), which refuses the
    # regional engine's --mesh-receipt by name
    assert cli.main([*_run_args(tmp_path), "--area", "global"]) == 3
    assert "UNSUPPORTED FLAG FOR --area global: --mesh-receipt" in capsys.readouterr().err
    # upstream's CONUS recipe with an area outside CONUS keeps upstream's refusal
    assert cli.main([*_run_args(tmp_path), "--area", "box:3,7,50,54", "--background", "rrfs"]) == 3
    assert "outside region conus" in capsys.readouterr().err
    assert cli.main(["run", "--engine", "fast", "--area", "box:3,7,50,54", "--out-dir", str(tmp_path)]) == 3
    assert "outside region conus" in capsys.readouterr().err


def test_an_empty_window_is_refused_by_name(tmp_path):
    prof = regions.from_area(rda_area.parse("box:3,7,50,54"))
    aux = tmp_path / "aux"
    aux.mkdir()
    t0 = cli._parse_iso_utc("2025-03-15T18:00:00Z")
    with pytest.raises(MissingDataError, match="NO OBSERVATIONS"):
        cli._refuse_empty_window(tmp_path, aux, t0, prof)
    ep = t0.timestamp()
    # withheld stations, a verification file, and observations from another day do not count
    np.savez(aux / "surface_dense_wis2_x.npz", lat=np.zeros(3), split_withheld=np.ones(3, dtype=np.int8),
             epoch=np.full(3, ep))
    np.savez(aux / "raob_wis2_verif_x.npz", lat=np.zeros(3), epoch=np.full(3, ep))
    np.savez(aux / "acars_wis2_x.npz", lat=np.zeros(3), epoch=np.full(3, ep - 86400.0))
    np.savez(aux / "mtg_li_fed_x.npz", fed_5min_10km=np.zeros((2, 4, 4)), bin_start_epoch=np.full(2, ep - 86400.0))
    with pytest.raises(MissingDataError, match="NO OBSERVATIONS"):
        cli._refuse_empty_window(tmp_path, aux, t0, prof)
    assert cli._npz_rows(aux / "raob_wis2_verif_x.npz", ep) == 3      # skipped by name, not by count
    # item A4: an occultation file counts only for a recipe that reads it
    np.savez(aux / "ro_wis2_x.npz", lat=np.zeros(4), epoch=np.full(4, ep - 3600.0), split_withheld=np.zeros(4))
    with pytest.raises(MissingDataError, match="NO OBSERVATIONS"):
        cli._refuse_empty_window(tmp_path, aux, t0, prof)
    cli._refuse_empty_window(tmp_path, aux, t0, prof, gnss_ro=True)
    np.savez(aux / "raob_wis2_x.npz", lat=np.zeros(2), epoch=np.array([ep - 3600.0, ep - 86400.0]))
    cli._refuse_empty_window(tmp_path, aux, t0, prof)
    assert cli._npz_rows(aux / "raob_wis2_x.npz", ep) == 1 and cli._npz_rows(aux / "raob_wis2_x.npz") == 2


def _status(rep, name):
    return next(r["status"] for r in rep["satellite"] if r["sensor"] == name)


def test_coverage_report():
    tokyo = coverage.report(rda_area.parse("circle:35.7,139.7,300"))
    assert tokyo["engines"]["4dvar"]["runs"] and not tokyo["engines"]["fast"]["runs"]
    assert _status(tokyo, "Himawari AHI water vapour") == "available"
    assert _status(tokyo, "MTG LI lightning") == "not seen"
    assert tokyo["missing"] == ["no geostationary lightning sensor sees this area"]
    nairobi = coverage.report(rda_area.parse("box:35,38,-3,0"))
    assert _status(nairobi, "MTG LI lightning") == "available"
    assert _status(nairobi, "GOES-West ABI water vapour") == "not seen"
    arctic = coverage.report(rda_area.parse("cap:N,80"))
    assert arctic["engines"]["4dvar"]["runs"] and len(arctic["missing"]) == 2  # item A2: the spherical recipe
    assert arctic["engines"]["4dvar"]["recipe"] == FORK_RECIPES[("4dvar", "area_spherical")]
    assert tokyo["engines"]["4dvar"]["recipe"] == FORK_RECIPES[("4dvar", "area")]
    assert tokyo["engines"]["4dvar"]["recipe_radio_occultation"] == FORK_RECIPES[("4dvar", "area_ro")]
    alabama = coverage.report(rda_area.parse("box:-88,-85,32,35"))
    assert alabama["engines"]["fast"]["runs"] and alabama["engines"]["fast"]["radars"]
    assert coverage.satellite_zenith_deg(0.0, 0.0, 0.0) == pytest.approx(0.0)
    assert coverage.satellite_zenith_deg(0.0, 90.0, 0.0) > 90.0
    assert cli.main(["coverage", "--area", "box:35,38,-3,0", "--json"]) == 0
    assert cli.main(["coverage", "--area", "box:35,38,-3,0", "--start", "soon"]) == 3
    ring = coverage.report(rda_area.parse("box:-180,180,-10,10"))
    assert ring["engines"]["4dvar"]["runs"] and not ring["engines"]["fast"]["runs"]
    assert coverage.report(rda_area.parse("global"))["engines"]["4dvar"]["runs"]   # item A5 (test_global_run.py)
    # the edge midpoints are probed: IODC's nearest point of this box is the middle of its south edge
    iodc = next(r for r in coverage.report(rda_area.parse("box:30,60,10,30"))["satellite"]
                if r["sensor"].startswith("Meteosat IODC"))
    assert iodc["min_zenith_deg"] == pytest.approx(coverage.satellite_zenith_deg(10.0, 45.0, 45.5), abs=0.05)
