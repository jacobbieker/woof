"""Shin-Hong under BEP/BEP+BEM (sf_urban_physics 2/3) against WRF 4.8.1.

WRF 4.8.0 moved Shin-Hong into physics_mmm with a flag_bep arm
(bl_shinhong.F90:596-648, 1276-1335, 1383-1432, 1560-1627; the same lines in
4.8.1), so module_pbl_driver.F hands it the BEP terms as it hands YSU.
tests/data/oracles/shinhong480_columns/corpus-bep.bin.gz is
tools/shinhong480_oracle/bep_columns.py's 144 columns: the 24 YSU BEP oracle
columns (the BEP couple's forcing, rural columns included) x shinhong
nonlocal flux on, off, and scu mixing with KE dissipation x 500 m and 3 km.

* corpus-bep.wrf481-out.bin.gz: the native WRF 4.8.1 objects (pb's strict
  serial build, bl_shinhong.o sha256 6da76783..., module_bl_shinhong.o
  a37eafe6..., GNU 13.3 -O2 -fno-fast-math -ffp-contract=off
  -fno-tree-vectorize), driven by run_shinhong_bep_columns.F90 with
  flag_bep = .true. (build_bep.sh, receipt-bep.txt);
* corpus-bep.wrf481-fix-out.bin.gz: the same objects with bl_shinhong.o
  recompiled by the tree's own command after one token at :1560 (the
  ``frc_urb1d(i)*`` factor of the first-level drag dropped), correct-mode
  FQ44's arithmetic.  The unpatched recompile is the tree's object byte for
  byte.

Graded under strict arithmetic (GPUWM_WRF_EXACT=1), as
test_shinhong480_replay_gpu.py.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

DATA = (Path(__file__).resolve().parent / "data" / "oracles"
        / "shinhong480_columns")
#: 10 level outputs x 40 levels, 5 surface outputs and kpbl, per column.
WORDS = 144 * (10 * 40 + 5 + 1)

strict = pytest.mark.skipif(
    os.environ.get("GPUWM_WRF_EXACT") != "1",
    reason="graded under strict arithmetic (GPUWM_WRF_EXACT=1) only")


@pytest.fixture(scope="module")
def recs():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    from tools.shinhong480_oracle.bep_columns import read_bep
    return read_bep(DATA / "corpus-bep.bin.gz")


def _compare(recs, name, rural_drag):
    from tools.shinhong480_oracle.bep_columns import run_port
    from tools.shinhong480_oracle.columns import compare, read_wrf_out
    port = run_port(recs, rural_drag=rural_drag)
    return compare(recs, read_wrf_out(DATA / name, recs), port)


@strict
def test_every_word_matches_the_native_481_objects_under_bep(recs):
    rep = _compare(recs, "corpus-bep.wrf481-out.bin.gz", False)
    assert rep["words"] == WORDS
    assert rep["different"] == 0, {k: v for k, v in rep["fields"].items()
                                   if v["different"]}


@strict
def test_fq44_matches_the_one_token_rural_drag_fix(recs):
    rep = _compare(recs, "corpus-bep.wrf481-fix-out.bin.gz", True)
    assert rep["different"] == 0, {k: v for k, v in rep["fields"].items()
                                   if v["different"]}


@strict
def test_the_two_referees_discriminate(recs):
    # FQ44 moves the momentum of every column that is not wholly urban;
    # the stock arm cannot pass the fixed file nor the reverse.
    rep = _compare(recs, "corpus-bep.wrf481-fix-out.bin.gz", False)
    assert rep["fields"]["du"]["different"] > 0
    rep = _compare(recs, "corpus-bep.wrf481-out.bin.gz", True)
    assert rep["fields"]["du"]["different"] > 0


@pytest.mark.skipif(os.environ.get("GPUWM_WRF_EXACT") == "1",
                    reason="resolves correct mode, which a strict process refuses")
def test_fq44_is_a_correct_mode_key_read_only_under_bep():
    from woof import correct_mode
    from woof.config import RunConfig
    assert correct_mode.FINDING_BY_KEY["shinhong_bep_rural_drag"] == "FQ44"
    assert correct_mode.resolve("exact").settings[
        "shinhong_bep_rural_drag"] is False
    assert correct_mode.resolve("correct").settings[
        "shinhong_bep_rural_drag"] is True
    assert RunConfig.__dataclass_fields__[
        "shinhong_bep_rural_drag"].default is correct_mode.CORRECT_KEYS_DEFAULT
    for urban, read in ((0, False), (1, False), (2, True), (3, True)):
        assert correct_mode.key_in_scope(
            "shinhong_bep_rural_drag",
            {"bl_pbl_physics": 11, "sf_urban_physics": urban}) is read
    assert not correct_mode.key_in_scope(
        "shinhong_bep_rural_drag", {"bl_pbl_physics": 1,
                                    "sf_urban_physics": 2})


def test_bep_admits_shinhong_at_the_48_generations_only():
    from woof.config import URBAN_BEP_PBL_SCHEMES
    assert 11 in URBAN_BEP_PBL_SCHEMES
    assert 5 not in URBAN_BEP_PBL_SCHEMES   # WRF 4.8.1's MYNN takes no BEP terms


@pytest.mark.parametrize("generation,admitted", [
    ("wrf_481", True), ("wrf_480", True), ("wrf_461", False)])
def test_the_urban_law_takes_shinhong_under_bep(generation, admitted):
    from woof.config import (ConfigurationRefused, RunConfig,
                             validate_urban_config)
    for option in (2, 3):
        cfg = RunConfig(nx=8, ny=8, nz=10, dx=3000.0, dy=3000.0,
                        ztop=20000.0, dt=10.0, run_seconds=60.0,
                        sf_sfclay_physics=1, sf_surface_physics=2,
                        bl_pbl_physics=11, sf_urban_physics=option,
                        shinhong_version=generation)
        if admitted:
            validate_urban_config(cfg)
        else:
            with pytest.raises(ConfigurationRefused, match="no BEP arm"):
                validate_urban_config(cfg)
