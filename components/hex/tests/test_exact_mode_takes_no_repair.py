"""Exact physics mode leaves every repair of the start, the edges and the kernels out, under fast numerics too.

A repair changes what is calculated, so it follows the physics mode (woof.hex.numerics.keeps_original); a faster form of the
same formula follows the numerics alone.  Host only."""
import pytest

from woof.hex import numerics
from woof.physics_repairs import ENV, environment

SWITCHES = ("WOOF_HEX_START_REPAIRS", "WOOF_HEX_MPAS_LT1", "WOOF_HEX_SCALAR_SUBSTEP", "WOOF_HEX_SNOW_DEPTH",
            "WOOF_HEX_RIDGE_TEMPERATURE", "WOOF_HEX_PUBLISHED_STATIC", "WOOF_HEX_FROZEN_SOIL", "WOOF_HEX_RUC_SNOW",
            "WOOF_HEX_RUC_SOIL_STEP", "WOOF_HEX_GFS_V17_WATER_TABLE_BALANCE", "GPUWM_HEX_GFS_V17_UFS_WATER_TABLE",
            ENV, "GPUWM_WRF_EXACT")


@pytest.fixture(params=["correct", "exact"])
def exact(request, monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "fast")
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    for name, value in environment(request.param).items():
        monkeypatch.setenv(name, value)
    return request.param == "exact"


def test_the_one_question(exact, monkeypatch):
    assert numerics.keeps_original() == ("exact mode" if exact else None)
    assert numerics.repair_words() == ("strict" if exact else "fast") and numerics.mode() == "fast"
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert numerics.keeps_original() == "strict numerics"


def test_the_start_and_the_edges(exact):
    from woof.hex import (gfs_v17_water_table, hrrr_intermediate, init_balance, published_static, ridge_temperature, ruc_soil,
                          snow_depth, start_corrections)
    from woof.hex.mpasphys.rrfs import cold_start_rrfs
    assert bool(start_corrections.wanted(producer=True)) is not exact
    assert init_balance.balance_choice(None)[0] is not exact
    assert init_balance.balance_choice("yes")[0]
    assert snow_depth.choice()[0] == ("mpas" if exact else "source")
    assert ridge_temperature.choice()[0] == ("fixed" if exact else "air")
    assert published_static.choice()[0] == ("stored" if exact else "repaired")
    assert gfs_v17_water_table.ufs_water_table() is exact
    assert ruc_soil.step_choice({"soil": {"four_layer_step": "corrected"}})[0] == ("pull-332" if exact else "corrected")
    assert cold_start_rrfs.init_physics_mode(None) == ("exact" if exact else "correct")
    row = type("Row", (), {"nonnegative": ("QC",)})
    assert hrrr_intermediate._atmosphere_method("QC", row) == ("parabolic" if exact else "bilinear")


def test_the_dynamics(exact):
    from woof.hex import limited_rings, scalar_substep
    assert limited_rings.corrected() is not exact and scalar_substep.enabled() is not exact


def test_the_land_and_smoke_text(exact):
    from woof.hex.mpasphys import noah_v842
    from woof.hex.mpasphys.rrfs import ruc_lsm_8c9f1a8 as ruc, smoke_9652bbf as smoke
    assert (noah_v842.cuda_source() == noah_v842.cuda_source(numerics="strict")) is exact
    assert (ruc.forecast_source() == ruc.CUDA_SOURCE) is exact
    assert (smoke.cuda_source("") == smoke.cuda_source("", numerics="strict")) is exact


def test_the_init_door_holds_the_mode_it_was_given(monkeypatch):
    from woof.physics_repairs import process_mode
    monkeypatch.delenv(ENV, raising=False)
    held = numerics.in_the_named_mode(lambda arguments: process_mode())
    assert held(type("A", (), {"physics_mode": "exact"})) == "exact"
    assert held(type("A", (), {"physics_mode": None})) == "correct" and process_mode() == "correct"
