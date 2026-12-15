"""Region profiles (fork; plan item R1): the domain guard comes from the recipe's region, CONUS keeps upstream's
guard word for word, and a region without radar runs the 4dvar engine only."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
import yaml

from woof_rda import cli, regions
from woof_rda.config import load_and_validate_config
from woof_rda.configs import CONFIGS_DIR
from woof_rda.engines.fourdvar import runner
from woof_rda.errors import MissingDataError, RefusedInputError

# Upstream 1.2.4's 4dvar command-line guard (woof_rda/cli.py), as it was before regions existed.
UPSTREAM_4DVAR_GUARD = {
    "conus_only": True,
    "lat_bounds_deg": [24.0, 50.0],
    "lon_bounds_deg": [-126.0, -66.0],
    "min_covering_radars": 1,
    "radar_max_range_km": 230.0,
    "refusal_reason": "Weather radar coverage and regional analysis cover the contiguous United States only.",
}


def test_conus_is_upstreams_guard():
    assert regions.CONUS.domain_guard() == UPSTREAM_4DVAR_GUARD
    fast, _, _ = load_and_validate_config("fast", background="hrrr", verify_lock=True)
    dg = fast["start_analysis"]["domain_guard"]
    for key in ("lat_bounds_deg", "lon_bounds_deg", "min_covering_radars", "radar_max_range_km"):
        assert dg[key] == UPSTREAM_4DVAR_GUARD[key]


@pytest.mark.parametrize("engine,background", [("4dvar", "rrfs"), ("4dvar", "hrrr"), ("fast", "hrrr")])
def test_upstream_recipes_are_conus(engine, background):
    cfg, _, _ = load_and_validate_config(engine, background=background, verify_lock=True)
    assert "region" not in cfg
    assert regions.resolve(cfg, engine) is regions.CONUS


def test_resolve():
    assert regions.resolve({"region": "europe"}, "4dvar").name == "europe"
    with pytest.raises(RefusedInputError, match="DOES NOT ADMIT --engine fast"):
        regions.resolve({"region": "southern_africa"}, "fast")
    with pytest.raises(RefusedInputError, match="UNKNOWN REGION"):
        regions.resolve({"region": "atlantis"}, "4dvar")
    doc = {"name": "andes", "lat_bounds_deg": [-40, -10], "lon_bounds_deg": [-80, -60], "radar_network": None,
           "min_covering_radars": 0, "radar_max_range_km": 0, "refusal_reason": "Andes only.", "engines": ["4dvar"],
           "public_forbidden": [r"\bSENAMHI\b"]}
    p = regions.resolve({"region": doc}, "4dvar")
    assert p.name == "andes" and p.lat_bounds_deg == (-40.0, -10.0) and r"\bSENAMHI\b" in p.public_forbidden
    for bad, match in (({"engines": ["4dvar", "fast"]}, "assimilates radar first"),
                       ({"min_covering_radars": 1}, "must be 0"),
                       ({"lat_bounds_deg": [10, -10]}, "increasing"),
                       ({"radar_network": "opera"}, "radar_network"),
                       ({"name": "conus"}, "built-in"),
                       ({"colour": "red"}, "unknown keys"),
                       ({"radar_network": "nexrad", "min_covering_radars": 1, "engines": ["4dvar", "fast"]},
                        "built-in conus and nexrad regions only"),
                       ({"engines": "4dvar"}, "expected a list"),
                       ({"min_covering_radars": "two"}, "radar numbers"),
                       ({"radar_max_range_km": float("nan")}, ">= 0"),
                       ({"public_forbidden": "SENAMHI"}, "list of patterns"),
                       ({"public_forbidden": ["("]}, "pattern"),
                       ({"name": " "}, "non-empty")):
        with pytest.raises(RefusedInputError, match=match):
            regions.from_mapping({**doc, **bad})


def test_conus_refusal_is_upstreams():
    with pytest.raises(RefusedInputError, match=r"outside lower-48 CONUS .* contiguous United States only"):
        regions.assert_domain_and_radars(52.0, 5.0, (3.0, 7.0, 50.0, 54.0), regions.CONUS)
    covering = regions.assert_domain_and_radars(35.8, -88.5, (-94.12, -82.88, 32.10, 39.50), regions.CONUS)
    assert len(covering) >= 1


def test_a_region_without_radar():
    eu = regions.BUILTIN["europe"]
    assert regions.assert_domain_and_radars(52.0, 5.0, (3.0, 7.0, 50.0, 54.0), eu) == []
    with pytest.raises(RefusedInputError, match="outside region europe"):
        regions.assert_domain_and_radars(35.8, -88.5, (-94.12, -82.88, 32.10, 39.50), eu)
    za = regions.BUILTIN["southern_africa"]
    assert regions.assert_domain_and_radars(-30.0, 22.0, (20.0, 24.0, -32.0, -28.0), za) == []


def test_a_nexrad_region_without_cover_is_missing_data():
    doc = {"name": "gulf", "lat_bounds_deg": [10, 30], "lon_bounds_deg": [-100, -80], "radar_network": "nexrad",
           "min_covering_radars": 1, "radar_max_range_km": 230, "refusal_reason": "Gulf only.",
           "engines": ["4dvar"]}
    with pytest.raises(MissingDataError, match="NO RADAR IN RANGE"):
        regions.assert_domain_and_radars(15.0, -90.0, (-92.0, -88.0, 14.0, 16.0), regions.from_mapping(doc))


def test_failure_reasons_outside_conus():
    eu = regions.BUILTIN["europe"]
    assert regions.scrub_failure_reason("IFS init missing", regions.CONUS) == "IFS init missing"
    assert regions.scrub_failure_reason("IFS init missing", eu) == "[internal] init missing"


def test_public_words():
    regions.check_public_words('{"product": "Rapid-Update Forecast"}', "t", regions.BUILTIN["europe"])
    regions.check_public_words("from ECMWF", "t", regions.CONUS)       # CONUS keeps upstream's list
    with pytest.raises(RefusedInputError, match="ECMWF"):
        regions.check_public_words("from ECMWF", "t", regions.BUILTIN["europe"])
    with pytest.raises(RefusedInputError, match="HRRR"):
        regions.check_public_words("HRRR start", "t", regions.BUILTIN["europe"])


def _recipe(tmp_path: Path, region, name: str = "4dvar_rrfs_2026-12-07.yaml") -> Path:
    src = CONFIGS_DIR / name
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    cfg["region"] = region
    p = tmp_path / f"region_{name}"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def test_the_cli_guards_the_recipes_region(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    eu = _recipe(tmp_path, "europe")
    seen = {}
    with mock.patch.object(runner, "run_full_cycle", side_effect=lambda **k: seen.update(k) or {}), \
         mock.patch.object(cli, "_fourdvar_publish"), mock.patch.object(cli, "_refuse_empty_window"):
        args = ["run", "--engine", "4dvar", "--start", "2025-03-15T18:00:00Z", "--mesh-receipt", "m.json",
                "--obs-dir", ".", "--out-dir", "o"]
        assert cli.main([*args, "--config", str(eu), "--center=52.0,5.0", "--bounds=3,7,50,54"]) == 0
        assert seen["config_path"] == eu.resolve()
        assert cli.main([*args, "--center=52.0,5.0", "--bounds=3,7,50,54"]) == 3
        assert "outside lower-48 CONUS" in capsys.readouterr().err
        assert cli.main([*args, "--config", str(eu), "--center=35.8,-88.5", "--bounds=-94.12,-82.88,32.10,39.50"]) == 3
        assert "outside region europe" in capsys.readouterr().err
        # a failed cycle outside CONUS: the public status is the region's, with its words blanked
        with mock.patch.object(runner, "run_full_cycle", side_effect=RuntimeError("ECMWF IFS start missing")):
            assert cli.main([*args, "--config", str(eu), "--center=52.0,5.0", "--bounds=3,7,50,54"]) == 1
        status = (tmp_path / "o" / "status.json").read_text(encoding="utf-8")
        assert "ECMWF" not in status and "IFS" not in status and "National" not in status
    fast_eu = _recipe(tmp_path, "europe", "fast_2026-12-07.yaml")
    assert cli.main(["run", "--engine", "fast", "--config", str(fast_eu), "--out-dir", "o"]) == 3
    assert "DOES NOT ADMIT --engine fast" in capsys.readouterr().err


def test_an_empty_region_key_is_conus():
    assert regions.resolve({"region": None}, "fast") is regions.BUILTIN["conus"]
    assert regions.resolve({}, "4dvar") is regions.BUILTIN["conus"]


def test_the_fast_driver_refuses_a_region_it_does_not_run():
    """``python -m woof_rda.engines.fast.cycle_driver`` (not only ``woof rda run``) refuses a non-NEXRAD region
    before it parses the domain."""
    from woof_rda.engines.fast import cycle_driver
    src = Path(cycle_driver.__file__).read_text(encoding="utf-8")
    call = src.index('regions.resolve(cfg, "fast")')
    assert call < src.index("covering_radars = assert_conus_domain_and_radars(c_lat, c_lon, bounds_tuple, cfg)")
