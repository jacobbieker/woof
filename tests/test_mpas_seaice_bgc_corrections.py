"""The sea-ice biogeochemistry's quirk corrections: on, off and exact mode.

Three corrections of ``column_v842.CORRECTIONS`` (each a row of the
``woof_quirk_corrections`` ledger, route ``mpas_seaice``):

- ``total_chlorophyll``: merge_bgc_fluxes adds the cell's running
  ``totalVerticalBiologyIce`` to ``totalChlorophyll`` once per category, so
  an earlier category's algae are counted again with every later one. The
  correction adds what this call's categories added to
  ``totalVerticalBiologyIce`` once, so ``totalChlorophyll`` gains exactly the
  sum over the algae of that increment times ``R_chl2N``.
- ``shortwave_category_stop``: colpkg_step_radiation never resets its
  ``l_stop``, so after one category's remap stop every later category of
  the cell keeps all-zero z-aerosol shortwave tracers. The correction
  checks each category on its own.
- ``algae_without_nitrate``: algal_dyn reads and writes the nitrate tracer
  whether or not it exists, and check_column_package_configs stops the
  vertical biochemistry without it. The correction runs algal_dyn without
  nitrate (none read, no reaction term, no nitrification) and lifts the
  stop.

Each is on in correct mode (the default) and under ``woof_quirk_corrections
= 'all'``, off under ``'none'`` and in exact mode (this module's default, as
for the parity modules), where the port is v8.4.2's word for word (the
parity modules' oracle comparisons).
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from woof import quirk_corrections as qc
from woof.hex.mpas_seaice import column_bgc_v842 as cbgc
from woof.hex.mpas_seaice import column_radiation_v842 as crad
from woof.hex.mpas_seaice import column_v842 as cv
from woof.verify import mpas_seaice_column_oracle as co

NEW = ("total_chlorophyll", "shortwave_category_stop", "algae_without_nitrate")
BGC = "biogeochemistry/"
CHL = BGC + "totalChlorophyll"
BIO_NET = BGC + "totalVerticalBiologyIce"
THREE = "bgc_algae_nutrients_zaero_nonreactive_four_layers_three_categories"
NUTRIENTS = "bgc_algae_nutrients_c2n"
SW_BIO = "biogeochemistry/bioTracerShortwave"
SW_RADIATION = ("rad_zaero_bioabsorption_level_ponds", "rad_zaero_nonreactive_modal_cesm_ponds_noon",
                "rad_zaero_modal_topo_ponds_nine_layers")
#: the modes: correct (each on), the umbrella 'all' in exact mode (on), 'none' in correct mode and
#: exact mode (off)
MODES = {"correct": ({"config_physics_mode": "correct"}, True),
         "all": ({"config_physics_mode": "exact", "woof_quirk_corrections": "all"}, True),
         "none": ({"config_physics_mode": "correct", "woof_quirk_corrections": "none"}, False),
         "exact": ({"config_physics_mode": "exact"}, False)}


def _row(rows, name):
    return next(row for row in rows if row[0] == name)


def _case(rows, name, mode=None, **overrides):
    row = _row(rows, name)
    case = co.make_case(row[0], row[1], row[2], {**row[3], **overrides})
    if mode is not None:
        case["config"].update(MODES[mode][0])
    return case


def _alone(case, name, mode):
    """The mode's setting of ``name`` alone: on or off as the mode has it, every other
    correction off, so the comparison with the exact run sees this one only."""
    on = name in cv.corrections(case["config"])
    assert on is MODES[mode][1]
    case["config"]["woof_v842_corrections"] = (name,) if on else ()
    case["config"]["woof_quirk_corrections"] = "none"
    assert cv.corrections(case["config"]) == ({name} if on else set())
    return on


def _dims(case):
    return {**case["dims"], "nSnowLayers": 1}


@pytest.mark.parametrize("name", NEW)
def test_each_is_a_ledger_row_on_the_seaice_route(name):
    row = next(r for r in qc.CORRECTIONS if r.key == name)
    assert (row.route, row.exact, row.corrected) == ("mpas_seaice", False, True)
    assert name in cv.CORRECTIONS


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", NEW)
def test_each_is_on_in_correct_mode_and_off_in_exact_mode(name, mode):
    configs, on = MODES[mode]
    assert (name in cv.corrections(configs)) is on


# ---- algae_without_nitrate -------------------------------------------------------------------

def _no_nitrate(mode):
    case = _case(co.BGC_ALGAE_CASES, NUTRIENTS, mode, config_use_nitrate=False)
    return case


@pytest.mark.parametrize("mode", ["exact", "none"])
def test_without_the_correction_the_algae_without_nitrate_stop(mode):
    case = _no_nitrate(mode)
    with pytest.raises(ValueError, match="biochemistry needs at the very least config_use_nitrate"):
        cv.check_column_package_configs(case["config"], case["dims"]["nCategories"])


@pytest.mark.parametrize("mode", ["correct", "all"])
def test_with_the_correction_the_algae_run_without_nitrate(mode):
    case = _no_nitrate(mode)
    cv.check_column_package_configs(case["config"], case["dims"]["nCategories"])
    # the skeletal biochemistry still stops: the correction is algal_dyn's
    skeletal = {**case["config"], "config_use_skeletal_biochemistry": True, "config_use_vertical_tracers": False,
                "config_use_vertical_biochemistry": False}
    with pytest.raises(ValueError, match="config_use_nitrate"):
        cv.check_column_package_configs(skeletal, case["dims"]["nCategories"])


def test_named_algae_without_nitrate_is_refused_where_algal_dyn_does_not_run():
    assert "algae_without_nitrate" in cv.CORRECTIONS_BY_STAGE["biogeochemistry"]
    assert "algae_without_nitrate" not in cv.CORRECTIONS_BY_STAGE["radiation"]


@requires_gpu
def test_algae_without_nitrate_grow_on_ammonium_and_take_up_no_nitrate():
    case = _no_nitrate("correct")
    places = [name for name, _, _ in cv.tracer_object(case["config"], _dims(case)).bio_fields]
    assert "verticalNitrateConc" not in places and "verticalAmmoniumConc" in places
    out, _ = co.run_gpu(case)
    n = case["dims"]["nCellsSolve"]
    before = case["pools"]["biogeochemistry"]
    # nothing takes up nitrate: v8.4.2 never resets netNitrateUptake, and nothing adds to it
    assert np.array_equal(out[BGC + "netNitrateUptake"][:n], before["netNitrateUptake"][:n])
    for key in ("tracers/verticalAlgaeConc", "tracers/verticalAmmoniumConc", BGC + "netAmmoniumUptake",
                BGC + "primaryProduction"):
        assert np.isfinite(out[key][:n]).all(), key
    assert not np.array_equal(out["tracers/verticalAlgaeConc"][:n],
                              case["pools"]["tracers"]["verticalAlgaeConc"][:n])
    assert (out[BGC + "netAmmoniumUptake"][:n] != before["netAmmoniumUptake"][:n]).any()


@requires_gpu
def test_with_nitrate_the_correction_changes_nothing():
    plain, _ = co.run_gpu(_case(co.BGC_ALGAE_CASES, NUTRIENTS, "exact"))
    case = _case(co.BGC_ALGAE_CASES, NUTRIENTS, "exact")
    case["config"]["woof_v842_corrections"] = ("algae_without_nitrate",)
    fixed, _ = co.run_gpu(case)
    assert all(np.array_equal(plain[k], fixed[k], equal_nan=True) for k in plain)


# ---- total_chlorophyll -----------------------------------------------------------------------

def _chlorophyll_sum(case, out):
    """totalChlorophyll on entry plus, per alga in order, its totalVerticalBiologyIce increment
    times R_chl2N, each operation rounded once as the kernel does."""
    alg, ap = cbgc.algae_constants(case["config"], cv.tracer_object(case["config"], _dims(case)))
    n = case["dims"]["nCellsSolve"]
    entry = case["pools"]["biogeochemistry"]["totalVerticalBiologyIce"]
    total = case["pools"]["biogeochemistry"]["totalChlorophyll"][:n].copy()
    r_chl2n = ap[3 * 3:3 * 3 + alg[0]]          # _PER_ALGA's fourth row (AP_R_CHL2N)
    for mm in range(alg[0]):
        m = alg[1 + mm]
        total = total + (out[BIO_NET][:n, m] - entry[:n, m]) * r_chl2n[mm]
    return total


@requires_gpu
@pytest.mark.parametrize("mode", MODES)
def test_total_chlorophyll_on_and_off(mode):
    case = _case(co.BGC_ALGAE_CASES, THREE, mode)
    on = _alone(case, cbgc.TOTAL_CHLOROPHYLL, mode)
    out, _ = co.run_gpu(case)
    exact, _ = co.run_gpu(_case(co.BGC_ALGAE_CASES, THREE, "exact"))
    changed = {k for k in out if not np.array_equal(out[k], exact[k], equal_nan=True)}
    n = case["dims"]["nCellsSolve"]
    corrected = _chlorophyll_sum(case, out)
    if on:
        assert changed == {CHL}
        assert np.array_equal(out[CHL][:n], corrected)
        # v8.4.2 re-adds the earlier categories: the corrected sum is smaller where a cell has
        # more than one ice category
        before = case["pools"]["biogeochemistry"]["totalChlorophyll"][:n]
        assert ((out[CHL][:n] - before) <= (exact[CHL][:n] - before)).all()
        assert ((out[CHL][:n] - before) < (exact[CHL][:n] - before)).any()
    else:
        assert CHL not in changed and not np.array_equal(out[CHL][:n], corrected)


@requires_gpu
def test_after_the_step_s_reset_total_chlorophyll_is_the_algae_s_total_times_r_chl2n():
    case = _case(co.BGC_ALGAE_CASES, THREE, "exact")
    case["config"]["woof_v842_corrections"] = ("total_chlorophyll",)
    pools = case["pools"]["biogeochemistry"]
    pools["totalChlorophyll"][:] = 0.0
    pools["totalVerticalBiologyIce"][:] = 0.0
    out, _ = co.run_gpu(case)
    alg, ap = cbgc.algae_constants(case["config"], cv.tracer_object(case["config"], _dims(case)))
    n = case["dims"]["nCellsSolve"]
    expected = np.zeros(n)
    for mm in range(alg[0]):
        expected = expected + out[BIO_NET][:n, alg[1 + mm]] * ap[9 + mm]
    assert np.array_equal(out[CHL][:n], expected) and expected.any()


# ---- shortwave_category_stop -----------------------------------------------------------------

@pytest.fixture
def glibc239(monkeypatch):
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")


def _stopped(case):
    """(cell, category) pairs v8.4.2 skips after an earlier category's stop, and the stops."""
    d, tr = case["dims"], case["pools"]["tracers"]
    area, fbri = tr["iceAreaCategory"], tr["brineFraction"]
    after, stops = [], []
    for c in range(d["nCellsSolve"]):
        stopped = False
        for k in range(d["nCategories"]):
            iced = area[c, k, 0] > 1.0e-11
            if stopped and iced and fbri[c, k, 0] >= 0.0:
                after.append((c, k))
            if iced and fbri[c, k, 0] < 0.0:
                stops.append((c, k))
                stopped = True
    return after, stops


@requires_gpu
@pytest.mark.parametrize("name", SW_RADIATION)
@pytest.mark.parametrize("mode", MODES)
def test_shortwave_category_stop_on_and_off(glibc239, name, mode):
    case = _case(co.BGC_ZAERO_SW_CASES, name, mode)
    on = _alone(case, crad.CATEGORY_STOP, mode)
    out, _ = co.run_gpu(case)
    exact, _ = co.run_gpu(_case(co.BGC_ZAERO_SW_CASES, name, "exact"))
    after, stops = _stopped(case)
    assert stops, name
    d = case["dims"]
    nbl, L = d["nBioLayers"], d["nIceLayers"] + d["nSnowLayers"] + 2
    conc = case["pools"]["tracers"]["verticalAerosolsConc"]
    for c, k in stops:
        assert not np.any(out[SW_BIO][c, k]) and not np.any(exact[SW_BIO][c, k])
    for c, k in after:
        assert not np.any(exact[SW_BIO][c, k])
        if on:
            # the category takes its aerosols' snow words, as a cell without a stop does
            for m in range(3):
                assert out[SW_BIO][c, k, m * L] == conc[c, k, m * (nbl + 3) + nbl + 1]
                assert out[SW_BIO][c, k, m * L + 1] == conc[c, k, m * (nbl + 3) + nbl + 2]
            assert np.any(out[SW_BIO][c, k])
    moved = {key for key in out if not np.array_equal(out[key], exact[key], equal_nan=True)}
    if on and after:
        assert SW_BIO in moved and moved <= {key for key in out if key.startswith("shortwave/")} | {SW_BIO}
        # only the cells with a stop move
        cells = sorted({c for c, _ in after})
        rest = np.setdiff1d(np.arange(d["nCellsSolve"]), cells)
        assert np.array_equal(out[SW_BIO][rest], exact[SW_BIO][rest])
    else:
        assert not moved


def test_a_radiation_case_has_a_category_after_a_stop():
    assert any(_stopped(_case(co.BGC_ZAERO_SW_CASES, name))[0] for name in SW_RADIATION)


def test_named_shortwave_category_stop_without_the_bioabsorption_is_refused(glibc239):
    case = co.make_case(*co.DEDD_CASES[0])
    case["config"]["woof_v842_corrections"] = (crad.CATEGORY_STOP,)
    with pytest.raises(Exception, match=crad.CATEGORY_STOP):
        crad.refuse_unported(case["config"], case["dims"])
