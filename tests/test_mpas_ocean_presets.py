"""Scale-aware settings per mesh (plan S2): E3SM v3.2.0's per-mesh rows and WOOF's fit to a mesh.

CPU only: the table, its namelist form read back by the run door's namelist reader, and the fit on the
v8.4.2-written var-res channel init.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from woof.hex.mpas_ocean import presets, stream_io_v842

ROOT = Path(__file__).resolve().parents[1]
VARRES = ROOT / "tests/data/oracles/mpas_ocean_native/varres/r8/init.nc"


def test_the_table_is_e3sms_pinned_file():
    t = presets.table()
    assert t["source"]["commit"] == "648b167b7f95267a159a9fdee25faf604c2bfc4f"
    assert t["source"]["sha256"] == "1b94f3c57190dfd3ffa597b92d83c5af7ba762f529effe09a56d53fba0b0f91f"
    assert len(presets.names()) == 28
    rrs = t["grids"]["oRRS18to6v3"]
    assert rrs["config_mom_del4"] == 3.2e9 and rrs["config_hmix_scaleWithMesh"] is True
    assert rrs["config_dt"] == "00:06:00"
    # rows that also depend on the forcing mode are kept apart, not applied
    assert all(c["when"] == {"ocn_forcing": "datm_forced_restoring"} for rows in t["conditional"].values()
               for c in rows)


@pytest.mark.parametrize("grid, dx_km", [("oRRS30to10v3", 10.0), ("oRRS18to6v3", 6.0), ("oRRS15to5", 5.0),
                                         ("oQU120", 120.0), ("oQU240", 240.0)])
def test_the_del4_rule_lies_on_e3sms_rows(grid, dx_km):
    """WOOF's fit rule (del4 at the finest cells ~ dx^3, 1.5e10 at 10 km) is read off E3SM's RRS and QU rows."""
    rule = presets.DEL4_AT_10KM * (dx_km / presets.DEL4_REFERENCE_KM) ** 3
    assert abs(presets.table()["grids"][grid]["config_mom_del4"] / rule - 1.0) < 0.04


def test_a_v842_preset_is_a_namelist_the_run_door_reads(tmp_path):
    result = presets.preset("oRRS18to6v3", "v842")
    # options v8.4.2 does not have (E3SM's GM/Redi switches, its MOC member) are dropped and named
    assert {"config_use_GM", "config_use_Redi", "config_AM_mocStreamfunction_enable"} <= set(result["dropped"])
    path = tmp_path / "namelist.ocean"
    path.write_text(presets.namelist_text(result))
    config = stream_io_v842.read_namelist(path)
    for key, value in result["options"].items():
        assert config[key] == value, key
    assert config["config_mom_del4"] == 3.2e9 and config["config_hmix_scaleWithMesh"] is True
    # E3SM's default stands where its row is silent, not v8.4.2's (1e-5)
    assert config["config_cvmix_background_diffusion"] == 0.0


def test_an_e3sm_preset_keeps_the_closures_and_names_the_conditional_rows():
    result = presets.preset("EC30to60E2r2", "e3sm")
    assert result["options"]["config_GM_closure"] == "constant"
    assert result["options"]["config_use_mom_del2"] is True and result["options"]["config_mom_del2"] == 1000.0
    assert [c["option"] for c in result["conditional"]] == ["config_GM_constant_kappa"]
    # the E3SM lane's inventory is the core's options, not its analysis members'
    assert "config_AM_mocStreamfunction_enable" in result["dropped"]
    assert all(k.startswith("config_AM_") for k in result["dropped"])


def test_unknown_names_and_lanes_are_refused():
    with pytest.raises(presets.PresetRefusal, match="no E3SM row"):
        presets.preset("oQU7")
    with pytest.raises(presets.PresetRefusal, match="lane"):
        presets.preset("oQU240", "fesom")
    with pytest.raises(presets.PresetRefusal, match="namelist"):
        presets.namelist_text(presets.preset("oQU240", "e3sm"))


def test_a_fit_on_the_var_res_channel(tmp_path):
    result = presets.fit(VARRES, "v842")
    report = result["cfl"]
    dx = report["dx_min_km"]
    o = result["options"]
    assert o["config_hmix_scaleWithMesh"] is True and o["config_use_mom_del4"] is True
    assert abs(o["config_mom_del4"] / (1.5e10 * (dx / 10.0) ** 3) - 1.0) < 5e-3
    assert int(o["config_dt"][-2:]) + 60 * int(o["config_dt"][-5:-3]) + 3600 * int(o["config_dt"][5:7]) == \
        int(report["suggest"]["config_dt_s"])
    path = tmp_path / "namelist.ocean"
    path.write_text(presets.namelist_text(result))
    assert stream_io_v842.read_namelist(path)["config_mom_del4"] == o["config_mom_del4"]


def test_the_door(capsys):
    from woof.hex.mpas_ocean import cli
    base = {"name": None, "list": False, "fit": None, "lane": "v842", "depth_m": None}
    cli._preset(argparse.Namespace(**{**base, "list": True}))
    assert "oRRS18to6v3" in capsys.readouterr().out.split()
    cli._preset(argparse.Namespace(**{**base, "name": "oQU240", "lane": "e3sm"}))
    assert json.loads(capsys.readouterr().out)["options"]["config_mom_del4"] == 2.0e14
    with pytest.raises(SystemExit, match="no E3SM row"):
        cli._preset(argparse.Namespace(**{**base, "name": "nope"}))


@pytest.mark.skipif(not os.environ.get("WOOF_E3SM_SOURCE"), reason="WOOF_E3SM_SOURCE names no E3SM v3.2.0 checkout")
def test_the_extractor_reproduces_the_table():
    import importlib.util
    spec = importlib.util.spec_from_file_location("extract", ROOT / "tools/mpas_ocean_presets/extract_e3sm_presets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.extract(Path(os.environ["WOOF_E3SM_SOURCE"])) == presets.table()
