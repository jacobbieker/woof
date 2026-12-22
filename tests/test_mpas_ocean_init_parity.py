"""MPAS-Ocean's init mode, word for word against v8.4.2, at RKIND 4 and 8.

The reference is MPAS-Model v8.4.2's own init mode (``src/core_ocean/mode_init``:
the vertical grids, the cell markers, the baroclinic_channel, lock_exchange,
overflow, internal_waves, sea_mount, soma, ziso and isomip_plus setups (with
``ocn_init_ssh_and_landIcePressure`` and the interpolation module), the
Haney-number constrained vertical grid (``ocn_init_vertical_grid_with_max_rx1``) and
``ocn_compute_Haney_number``, compiled verbatim, and ``ocn_init_routines_compute_mesh_scaling``
cut verbatim) with gfortran -O0 -ffp-contract=off at MPAS's default single
precision and at its double precision, driven by
``tools/mpas_ocean_oracle/run_init.F90``. The outputs are committed
(tests/data/oracles/mpas_ocean_init, PROVENANCE.md). When ``GFORTRAN`` (or
gfortran on PATH) and ``WOOF_MPAS_V842_SOURCE`` are set, the fixture itself is
rebuilt and compared.

At RKIND 8 baroclinic_channel, internal_waves, soma and ziso call glibc's
binary64 ``sin``/``cos``: their word-exact gate runs in exact mode with the
opt-in (``WOOF_GLIBC239_LIBM64=1``); in correct mode (the default) their words
are held to the correctly rounded sine and cosine.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with MPAS only to a tolerance, in either precision, or
   only under strict numerics: the word-exact gate also runs in fast and
   strict child processes.
2. A case generator whose bytes drift. The input digests are pinned.
3. A fixture that misses a branch: every vertical grid; partial and full
   bottom cells, a level dropped and a depth raised; single-level and dry
   columns; thicknesses with and without restingThickness and ssh; every
   marker culling; the mesh scaling on and off, with the maximum density
   computed and given; each case's layer types, directions and
   stratifications; sea_mount's and soma's dry and partial columns; soma's
   wrapped longitudes and surface restoring; ziso's slope, both wind stress
   forms, both sponges, the frazil block and the cull mask off; halo columns
   left alone (soma sets every column, as the source does); the rx1 grid's
   mask from land ice (a fraction under its threshold left out) grown into
   open ocean, culled and dry columns, the interface moved to the bottom and
   held at the minimum thickness, the constraint lowering interfaces, single
   and many iterations, both bottom-cell alterations and none; isomip_plus on
   a synthetic geometry (never the ISOMIP+ file, whose licence is CC BY-SA)
   with the interpolation clamped at all four ends, fractional coasts under
   and over the ocean-fraction threshold, the minimum column thickness, the
   bottom below the grid (the sea surface held above it), the minimum level
   count, land ice fractions cut under one half, all three iterative
   variables, the rx1 grid on and off, coupled and standalone land ice,
   linear and Jackett-McDougall densities, the restoring and the
   evaporation inside and outside their band, and allocations missing.
4. A gate that cannot fail: mutated kernels must produce mismatches.
5. A configuration the port does not carry run anyway: refused by name.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _numerics_child import MODES, run as run_child
from conftest import requires_gpu
import _oracle_toolchains
from woof.hex.errors import ConfigurationRefusal
from woof.verify import mpas_ocean_init_oracle as oo

ROOT = Path(__file__).resolve().parents[1]
BOTH = ("r4", "r8")
T = "tracers/activeTracers"


def _cases(precision):
    return {case["name"]: case for case in oo.cases(precision)}


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": oo.input_digest(case) for p in BOTH for case in oo.cases(p)}


@pytest.mark.parametrize("precision", BOTH)
def test_fixture_covers_the_branches(precision):
    fixture = oo.load_fixture(precision)
    cases = _cases(precision)
    assert set(fixture) == set(cases)
    dropped = raised = full = scaled = unscaled = 0
    culled = set()
    for name, case in cases.items():
        out, given = fixture[name], case["pools"]
        cfg = case["config"]
        if cfg["oracle_init_piece"] in ("rx1", "haney", "isomip_plus"):
            continue  # test_the_rx1_cases_reach_their_branches, test_the_isomip_plus_cases_reach_their_branches
        if cfg["oracle_init_piece"] == "shared":
            mesh = given["mesh"]
            mlc0, mlc1 = mesh["pbcMaxLevelCell"], out["mesh/pbcMaxLevelCell"]
            bd0, bd1 = mesh["pbcBottomDepth"], out["mesh/pbcBottomDepth"]
            if cfg["config_alter_ICs_for_pbcs"]:
                if cfg["config_pbc_alteration_type"] == "partial_cell":
                    dropped += int((mlc1 < mlc0).sum())
                    raised += int(((mlc1 == mlc0) & (bd1 > bd0)).sum())
                else:
                    full += int((bd1 != bd0).sum())
            else:
                assert (mlc1 == mlc0).all() and (bd1 == bd0).all()
            assert (out["mesh/pbcErr"][:-1] == 0).all() and (out["mesh/zErr"][:-1] == 0).all()
            for grid in ("uniform", "1dCVTgenerator", *oo.FIXED_GRIDS):
                il = out[f"verticalMesh/interfaceLocations_{grid}"]
                assert il[0] == 0 and np.all(np.diff(il) > 0), (name, grid)
            new = (out["mesh/cullCell"] == 1) & (mesh["cullCell"] == 0)
            x, y = mesh["xCell"], mesh["yCell"]
            for side, hit in (("north", y == y[:-1].max()), ("south", y == y[:-1].min()),
                              ("east", x == x[:-1].max()), ("west", x == x[:-1].min()),
                              ("dry", mesh["maxLevelCell"] <= 0)):
                if (new & hit).any():
                    culled.add(side)
            if cfg["config_hmix_scaleWithMesh"]:
                scaled += int((out["mesh/meshScaling"] != 1).sum())
            else:
                unscaled += int((out["mesh/meshScaling"] == 1).all())
        else:
            mesh = case["pools"]["mesh"]
            solved = int(case["pools"]["mesh"]["nCellsSolve"])
            nc = mesh["xCell"].size - 1
            # the halo columns are not set by the cell loops (overflow's isopycnal
            # temperature is set over the whole block; soma sets every column; ziso
            # zeroes every bottom depth first)
            if cfg["config_init_configuration"] == "soma":
                assert (out["state/layerThickness"] != given["state"]["layerThickness"]).all()
            else:
                assert (out["state/layerThickness"][solved:] == given["state"]["layerThickness"][solved:]).all()
                halo = 0 if cfg["config_init_configuration"] == "ziso" else mesh["bottomDepth"][solved:nc]
                assert (out["mesh/bottomDepth"][solved:nc] == halo).all()
            assert np.isfinite(out["state/layerThickness"][:solved]).all()
            if (out["mesh/cullCell"][:nc] != mesh["cullCell"][:nc]).any():
                culled.add("case")
    assert dropped and raised and full and scaled and unscaled
    assert culled >= {"north", "south", "east", "west", "dry", "case"}


def test_the_cases_set_their_fronts():
    """Each case's temperature takes both its values (r4, evaluated here)."""
    fixture = oo.load_fixture("r4")
    for name, case in _cases("r4").items():
        if case["config"]["oracle_init_piece"] != "case":
            continue
        solved = int(case["pools"]["mesh"]["nCellsSolve"])
        temperature = fixture[name][T][:solved, :, 0]
        assert len(np.unique(temperature)) >= 2, name
    mlc = fixture["overflow_z_level"]["mesh/maxLevelCell"]
    assert (mlc[:int(_cases("r4")["overflow_z_level"]["pools"]["mesh"]["nCellsSolve"])] >= 1).all()


def test_the_p1b_cases_reach_their_branches():
    """internal_waves, sea_mount, soma and ziso: each branch the fixture is meant to hold (r4)."""
    fixture, cases = oo.load_fixture("r4"), _cases("r4")

    def solved(name):
        return int(cases[name]["pools"]["mesh"]["nCellsSolve"])

    # internal_waves: the perturbation reaches some columns and not others
    t = fixture["internal_waves_z_level"][T][:solved("internal_waves_z_level"), :, 0]
    assert len({tuple(row) for row in t}) >= 3
    lt = fixture["internal_waves_isopycnal_distances"]["state/layerThickness"]
    assert len({tuple(row) for row in lt[:solved("internal_waves_isopycnal_distances")]}) >= 3
    # sea_mount: sigma columns follow the mount; z-level columns stop at different levels
    mlc = fixture["sea_mount_z_level_linear"]["mesh/maxLevelCell"][:solved("sea_mount_z_level_linear")]
    assert len(set(mlc)) >= 3
    # soma: dry (culled) and wet columns, every level reached somewhere, the restoring set
    for name in ("soma_100layer", "soma_restoring_wrapped"):
        out, mesh = fixture[name], cases[name]["pools"]["mesh"]
        mlc = out["mesh/maxLevelCell"][:-1]
        assert (mlc == -1).any() and (mlc > 1).any() and (out["mesh/cullCell"][:-1] == 1).any(), name
    restoring = fixture["soma_restoring_wrapped"]["tracersSurfaceRestoringFields/activeTracersSurfaceRestoringValue"]
    assert (restoring[:-1, 1] == 34).all()
    # ziso: the slope's columns, both wind forms, both sponges, the frazil mix
    out = fixture["ziso_slope_asf_frazil_debug"]
    n = solved("ziso_slope_asf_frazil_debug")
    assert len(set(out["mesh/maxLevelCell"][:n])) >= 3
    y = cases["ziso_slope_asf_frazil_debug"]["pools"]["mesh"]["yCell"][:n]
    wind, given = out["forcing/windStressZonal"][:n], cases["ziso_slope_asf_frazil_debug"]["pools"]["forcing"]
    north, front, south = y >= 1.2e5, (y >= 6.0e4) & (y < 1.2e5), y < 6.0e4  # the easterly form's three bands
    assert north.any() and front.any() and south.any()
    assert (wind[north] > 0).all() and (wind[front] < 0).all()
    assert (wind[south] == given["windStressZonal"][:n][south]).all()  # the source leaves them
    rate = out["tracersInteriorRestoringFields/activeTracersInteriorRestoringRate"][:n, 0, 0]
    assert (rate[y < 4.0e4] > 0).all() and (rate[y > 1.9e5] > 0).all() and (rate[(y > 4.1e4) & (y < 1.89e5)] == 0).all()
    assert len(set(out[T][:n, 0, 0])) > 1  # the frazil mix varies with the distance from its centre
    assert len(set(fixture["ziso_flat"][T][:solved("ziso_flat"), 0, 0])) == 1
    cull = cases["ziso_no_cull_mask"]["pools"]["mesh"]["cullCell"]
    assert (fixture["ziso_no_cull_mask"]["mesh/cullCell"] == cull).all()


@pytest.mark.parametrize("precision", BOTH)
def test_the_rx1_cases_reach_their_branches(precision):
    fixture = oo.load_fixture(precision)
    grown = thickened = lowered = moved = 0
    for name, case in _cases(precision).items():
        cfg, given = case["config"], case["pools"]
        if cfg["oracle_init_piece"] == "haney":
            out = fixture[name]
            n = case["dims"]["nCells"]
            assert (out["diagnostics/rx1MaxCell"][:n] > 0).any()
            assert out["diagnostics/globalRx1Max"].max() == out["diagnostics/rx1MaxEdge"].max()
            continue
        if cfg["oracle_init_piece"] != "rx1":
            continue
        out = fixture[name]
        n, nl = case["dims"]["nCells"], case["dims"]["nVertLevels"]
        mesh = given["mesh"]
        ice = (given["forcing"]["landIceFraction"][:n] > 1e-6) & (mesh["maxLevelCell"][:n] > 0) \
            & (mesh["cullCell"][:n] != 1)
        mask = out["diagnostics/rx1InitSmoothingMask"][:n] == 1
        assert mask[ice].all()
        if cfg["config_rx1_horiz_smooth_open_ocean_cells"] == 0:  # a fraction under the threshold left out
            assert (mask == ice).all() and ((given["forcing"]["landIceFraction"][:n] > 0) & ~ice).any()
        grown += int(mask.sum() > ice.sum())
        culled = mesh["cullCell"][:n] == 1
        assert culled.any() and (out["mesh/maxLevelCell"][:n][culled] == -1).all()
        assert (out["mesh/bottomDepth"][:n][culled] == 0).all()
        assert (out["mesh/maxLevelCell"][:n][(mesh["maxLevelCell"][:n] == 0) & ~culled] == 0).all()
        mlc = out["mesh/maxLevelCell"][:n]
        moved += int((mlc[mask] != mesh["maxLevelCell"][:n][mask]).any())
        lt = out["state/layerThickness"][:n]
        live = np.arange(nl)[None, :] < mlc[:, None]
        thickened += int(np.isclose(lt[mask][live[mask]], cfg["config_rx1_min_layer_thickness"]).any())
        stretch = out["diagnostics/verticalStretch"][:n]
        lowered += int((stretch[mask][live[mask]] != 1).any())
        if cfg["config_rx1_outer_iter_count"] > 1:
            assert out["diagnostics/globalRx1Max"].max() <= cfg["config_rx1_max"] * 1.001, name
    assert grown and thickened and lowered and moved


@pytest.mark.parametrize("precision", BOTH)
def test_the_isomip_plus_cases_reach_their_branches(precision):
    fixture = oo.load_fixture(precision)
    reached = set()
    for name, case in _cases(precision).items():
        cfg, given = case["config"], case["pools"]
        if cfg["oracle_init_piece"] != "isomip_plus":
            continue
        out, n, nl = fixture[name], case["dims"]["nCells"], case["dims"]["nVertLevels"]
        real = given["mesh"]["xCell"].dtype.type
        topo, mesh = given["topography"], given["mesh"]
        x, y = mesh["xCell"][:n], mesh["yCell"][:n]
        reached |= {f"clamp {side}" for side, hit in (("west", x < topo["x"][0]), ("east", x > topo["x"][-1]),
                                                       ("south", y < topo["y"][0]), ("north", y > topo["y"][-1]))
                    if hit.any()}
        # the topography is read, not written
        for field, value in topo.items():
            assert oo.word_mismatches(out[f"topography/{field}"], value) == 0
        ofo, bdo = out["mesh/oceanFracObserved"][:n], out["mesh/bottomDepthObserved"][:n]
        mlc, mask = out["mesh/maxLevelCell"][:n], out["diagnostics/modifySSHMask"][:n]
        ssh, lif = out["state/ssh"][:n], out["forcing/landIceFraction"][:n]
        ref = out["mesh/refBottomDepth"]
        mct, min_levels = real(cfg["config_isomip_plus_min_column_thickness"]), cfg["config_isomip_plus_minimum_levels"]
        dry = (ofo <= cfg["config_isomip_plus_min_ocean_fraction"]) | (bdo <= 0)
        assert (mlc[dry] == -1).all() and (out["mesh/bottomDepth"][:n][dry] == 0).all() and (mask[dry] == 0).all()
        assert (out["mesh/cullCell"][:n][dry] == 1).all()
        culled = mesh["cullCell"][:n] == 1
        if cfg["config_use_rx1_constraint"]:  # the rx1 grid drops culled columns and moves bottoms
            assert (mlc[culled] == -1).all()
        else:
            assert (mlc[~dry] >= max(min_levels, 1)).all()
        if ((ofo > 0) & (ofo <= cfg["config_isomip_plus_min_ocean_fraction"])).any():
            reached.add("coast under the threshold")
        if ((ofo > cfg["config_isomip_plus_min_ocean_fraction"]) & (ofo < 1) & ~dry).any():
            reached.add("coast over the threshold")
        if (bdo > ref[-1]).any():
            reached.add("below the grid")
        if ((mask == 1) & (lif == 0) & ~dry).any():
            reached.add("land ice fraction cut")
        if (~dry & (bdo < ref[max(min_levels, 1) - 1])).any():
            reached.add("minimum levels")
        if cfg["config_iterative_init_variable"] == "landIcePressure_from_top_density":
            # the sea surface is the interpolated draft: the column thickness and the grid's bottom show in it
            if ((mask == 1) & (bdo < -ssh + mct)).any():
                reached.add("minimum column thickness")
            if ((mask == 1) & (ssh == -ref[-1] + mct)).any():
                reached.add("sea surface held above the grid's bottom")
            gravity = real(9.80616)
            lip = out["forcing/landIcePressure"][:n]
            assert (lip[mask == 0] == 0).all() and (lip[mask == 1] >= 0).all()
            assert (np.abs(lip - np.maximum(0, -out["diagnostics/density"][:n, 0] * gravity * ssh))
                    <= 1e-5 * np.abs(lip) + 1e-30)[mask == 1].all()
        else:
            if (out[T][:n] == real(-9.969209968386869e+36)).any():
                reached.add("tracers filled below the new bottom")
            if (out["scratch/scratchMaxLevelCell"][:n] != mlc).any():
                reached.add("tracers onto moved levels")
        assert (out["forcing/landIceDraft"] == out["state/ssh"]).all()  # every cell, the garbage one too
        reached.add(f"iterate {cfg['config_iterative_init_variable']}")
        reached.add(f"rx1 {cfg['config_use_rx1_constraint']}")
        reached.add(f"iterate {cfg['config_iterative_init_variable']} rx1 {cfg['config_use_rx1_constraint']}")
        reached.add(f"flux {cfg['config_land_ice_flux_mode']}")
        reached.add(f"eos {cfg['config_eos_type']}")
        x_min, x_max = cfg["config_isomip_plus_restore_xMin"], cfg["config_isomip_plus_restore_xMax"]
        rate = out.get("tracersInteriorRestoringFields/activeTracersInteriorRestoringRate")
        if given["tracersInteriorRestoringFields"]["activeTracersInteriorRestoringRate"] is not None:
            assert (rate[:n][x <= x_min] == 0).all() and (rate[:n][x > x_min] > 0).all()
            reached.add("restoring")
        evap = out["forcing/evaporationFlux"][:n]
        if given["forcing"]["seaIceHeatFlux"] is not None:
            inside = (x >= x_min) & (x <= x_max)
            assert inside.any() and (~inside).any() and (evap[inside] < 0).all() and (evap[~inside] == 0).all()
            reached.add("evaporation")
        else:
            assert (evap == given["forcing"]["evaporationFlux"][:n]).all()  # not all three allocated
        if cfg["config_land_ice_flux_mode"] == "coupled":
            assert (out["state/effectiveDensityInLandIce"] == real(cfg["config_isomip_plus_effective_density"])).all()
        if given["tracers"]["debugTracers"] is not None:
            assert (out["tracers/debugTracers"][..., 0] == 1).all()
        assert (out["mesh/fVertex"] == real(cfg["config_isomip_plus_coriolis_parameter"])).all()
    assert reached >= {"clamp west", "clamp east", "clamp south", "clamp north", "coast under the threshold",
                       "coast over the threshold", "below the grid", "land ice fraction cut", "minimum levels",
                       "minimum column thickness", "sea surface held above the grid's bottom",
                       "tracers filled below the new bottom", "tracers onto moved levels",
                       "iterate landIcePressure_from_top_density", "iterate ssh", "iterate landIcePressure",
                       "rx1 True", "rx1 False", "flux standalone", "flux coupled", "eos linear", "eos jm",
                       "restoring", "evaporation", "iterate ssh rx1 True", "iterate ssh rx1 False",
                       "iterate landIcePressure rx1 True", "iterate landIcePressure rx1 False",
                       "iterate landIcePressure_from_top_density rx1 True",
                       "iterate landIcePressure_from_top_density rx1 False"}, reached


@requires_gpu
@pytest.mark.parametrize("want_max", (True, False))
def test_the_ordered_extrema_pass_over_nan_as_the_scan_does(want_max):
    """gfortran's MAX/MIN keep the running value against a NaN word: the chunked
    extremum is the sequential scan's even when a chunk starts with NaN."""
    import cupy as cp
    from woof.hex.mpas_ocean import init_v842
    rs = np.random.RandomState(7)
    a = rs.standard_normal(1000)
    chunk = -(-a.size // init_v842._CHUNKS)
    a[::chunk] = np.nan  # every chunk's first word
    a[np.argmax(np.nan_to_num(a, nan=-9.0) if want_max else -np.nan_to_num(a, nan=9.0)) + 1] = np.nan
    start = -1e30 if want_max else 1e30
    want = start
    for v in a:
        if (v > want) if want_max else (v < want):
            want = v
    out = cp.zeros(1, np.float64)
    init_v842._extreme(out, cp.asarray(a), a.size, start, want_max)
    assert float(out[0]) == want


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
def test_gpu_matches_the_v842_oracle_word_for_word(precision):
    report = oo.measure(precision)
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize(*MODES)
def test_word_exact_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, ["test_gpu_matches_the_v842_oracle_word_for_word"], numerics, exact)


@requires_gpu
def test_correct_mode_double_sine_is_the_correctly_rounded_one():
    """Correct mode at RKIND 8 (the default): baroclinic_channel,
    internal_waves, soma and ziso call the correctly rounded sine and cosine,
    whose words differ from glibc's by at most one unit in the last place on a
    small share of arguments. The integer fields are word for word; the real
    fields are within a few units in the last place of the oracle's (no
    comparison against a sine or cosine flips here)."""
    want = oo.load_fixture("r8")
    for case in oo.cases("r8"):
        if not oo.calls_double_trig(case):
            continue
        got = oo.run_gpu(case, configs={"config_physics_mode": "correct"})
        ref = want[case["name"]]
        for key, value in ref.items():
            if value.dtype == np.float64:
                ulps = np.abs(got[key].view(np.int64) - value.view(np.int64))
                assert ulps.max() <= 8, (case["name"], key, int(ulps.max()))
            else:
                assert oo.word_mismatches(got[key], value) == 0, (case["name"], key)


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
@pytest.mark.parametrize("original, mutated, field, names", [
    # the uniform grid spaced over one interface too many
    ("D(C(1.0), (rk)(nInterfaces - 1))", "D(C(1.0), (rk)(nInterfaces))",
     "verticalMesh/interfaceLocations_uniform", ("shared",)),
    # a partial bottom cell's minimum depth without the fraction
    ("M(S(C(1.0), minPbcFraction),", "M(minPbcFraction,", "mesh/pbcBottomDepth", ("shared",)),
    # the thickness stretched to the bottom depth, not ssh + bottom depth
    ("D(A(ssh[iCell], bd), bd)", "D(bd, bd)", "diagnostics/ltSsh", ("shared",)),
    # the north marker without its margin
    ("cull = coord[iCell] > S(bound, M(C(0.8), edgeMin));\n    else if (side == 1)",
     "cull = coord[iCell] > bound;\n    else if (side == 1)", "mesh/cullCell", ("shared", "case")),
    # del4 scaled as del2
    ("POW(ratio, D(C(3.0), C(4.0)))", "POW(ratio, D(C(1.0), C(4.0)))", "mesh/meshScalingDel4", ("shared",)),
    # the channel's perturbation without its amplitude
    ("M(C(0.3), S(C(1.0)", "M(C(0.2), S(C(1.0)", T, ("baroclinic_channel",)),
    # the lock's z direction split one layer lower
    ("k < nl / 2 ? warm : cold", "k <= nl / 2 ? warm : cold", T, ("lock_exchange_z_odd",)),
    # overflow's slope without its half
    ("M(M(C(0.5), S(depth, ridge))", "M(S(depth, ridge)", "mesh/bottomDepth", ("overflow",)),
    # internal_waves' isopycnal displacement over one interface too few
    ("(rk)(nl + 4)", "(rk)(nl + 3)", "state/layerThickness", ("internal_waves_isopycnal",)),
    # sea_mount's z-level depth not snapped to its level
    ("bd = refBottomDepth[k];", "bd = bd;", "mesh/bottomDepth", ("sea_mount_z_level",)),
    # soma's salinity gradient halved
    ("A(surfaceS, M(C(2.0), factor))", "A(surfaceS, factor)", T, ("soma",)),
    # ziso's northern sponge narrowed
    ("M(C(1.5), sponge)", "M(C(1.0), sponge)",
     "tracersInteriorRestoringFields/activeTracersInteriorRestoringRate", ("ziso",)),
    # the Haney number's top level from the sea surface reversed
    ("dzEdgeK = S(ssh[i2], ssh[i1]);", "dzEdgeK = S(ssh[i1], ssh[i2]);", "diagnostics/rx1Edge", ("haney",)),
    # land ice of any fraction smoothed
    ("landIceFraction[iCell] > C(1e-6)", "landIceFraction[iCell] > C(0.0)", "diagnostics/rx1InitSmoothingMask",
     ("rx1_",)),
    # the slope term without the interface fraction
    ("M(M(wSlope, frac), vs[kk])", "M(wSlope, vs[kk])", "diagnostics/verticalStretch", ("rx1_",)),
    # the constraint's goal ignored
    ("D(dzEdgeMean, rx1Goal)", "dzEdgeMean", "diagnostics/zMid", ("rx1_",)),
    # the constraint against the cell's own zBot, not its neighbour's
    ("zBot[side == 0 ? i2 : i1]", "zBot[side == 0 ? i1 : i2]", "diagnostics/zMid", ("rx1_",)),
    # the relaxation without its weight
    ("zBot[iCell] = A(M(S(C(1.0), weight), zBot[iCell]), M(weight, zBotNew[iCell]));",
     "zBot[iCell] = zBotNew[iCell];", "diagnostics/zMid", ("rx1_",)),
    # isomip_plus: the reference column one level short
    ("const rk frac = D(C(1.0), (rk)nl);", "const rk frac = D(C(1.0), (rk)(nl + 1));", "mesh/refBottomDepth",
     ("isomip_plus",)),
    # the interpolation's fraction unclamped above
    ("xf = OI_MIN(C(1.0), OI_MAX(C(0.0), xf));", "xf = OI_MAX(C(0.0), xf);", "mesh/bottomDepthObserved",
     ("isomip_plus",)),
    # the bilinear sum's corners crossed
    ("v = A(v, M(M(xf, S(C(1.0), yf)), f[y1 * nx + x2]));", "v = A(v, M(M(xf, S(C(1.0), yf)), f[y2 * nx + x1]));",
     "mesh/oceanFracObserved", ("isomip_plus",)),
    # the minimum column thickness ignored
    ("bd = OI_MAX(bdo, A(-s, minColumnThickness));", "bd = bdo;", "mesh/bottomDepth", ("isomip_plus",)),
    # a column below the grid keeps its sea surface
    ("s = OI_MAX(s, A(-bd, minColumnThickness));", "s = s;", "state/ssh", ("isomip_plus_ocean0",)),
    # the land ice fraction kept under one half
    ("if (lif < C(0.5)) lif = C(0.0);", "if (lif < C(0.0)) lif = C(0.0);", "forcing/landIceFraction",
     ("isomip_plus",)),
    # the land ice pressure from the second level's density
    ("const rk d1 = density[(long)iCell * nl];", "const rk d1 = density[(long)iCell * nl + 1];",
     "forcing/landIcePressure", ("isomip_plus_ocean0", "isomip_plus_coupled")),
    # the sea surface from the pressure without the partial layer
    ("return S(z, M(D(S(pressure, pressureTop), S(pressureBot, pressureTop)), h[k]));", "return z;", "state/ssh",
     ("isomip_plus_ssh",)),
    # the pressure at the sea surface over the whole layer
    ("if (z > zBot) return A(pressure, M(M(density[k], OI_GRAVITY), S(zTop, z)));",
     "if (z > zBot) return A(pressure, M(M(density[k], OI_GRAVITY), h[k]));", "forcing/landIcePressure",
     ("isomip_plus_pressure",)),
    # the tracers not extrapolated above the old top
    ("if (z >= inZ[0]) k = 1;", "if (z >= inZ[0]) k = 2;", T, ("isomip_plus_ssh", "isomip_plus_pressure")),
    # the restoring rate per hour
    ("const rk r = D(M(frac, restoreRate), C(86400.0));", "const rk r = D(M(frac, restoreRate), C(3600.0));",
     "tracersInteriorRestoringFields/activeTracersInteriorRestoringRate", ("isomip_plus_ocean0", "isomip_plus_ssh", "isomip_plus_pressure")),
    # the heat flux without the heat capacity
    ("const rk hfluxFactor = D(C(1.0), M(rhoSw, C(3.996e3)));", "const rk hfluxFactor = D(C(1.0), rhoSw);",
     "forcing/seaIceHeatFlux", ("isomip_plus_ocean0", "isomip_plus_ssh", "isomip_plus_pressure")),
])
def test_a_mutated_kernel_is_caught(monkeypatch, precision, original, mutated, field, names):
    from woof.hex.mpas_ocean import init_v842
    real = init_v842.module_source
    assert real(precision).count(original) == 1
    monkeypatch.setattr(init_v842, "module_source",
                        lambda p="r4", trig="cr": real(p, trig).replace(original, mutated))
    init_v842._module_on.cache_clear()
    try:
        want = oo.load_fixture(precision)
        chosen = [case for case in oo.cases(precision) if oo.runs(case)
                  and any(case["name"].startswith(n) for n in names)]
        if not chosen:
            pytest.skip("RKIND 8 double sine: exact mode needs WOOF_GLIBC239_LIBM64=1")
        assert sum(oo.word_mismatches(oo.run_gpu(case)[field], want[case["name"]][field]) for case in chosen) > 0
    finally:
        init_v842._module_on.cache_clear()


def _case(name, precision="r4"):
    return _cases(precision)[name]


@requires_gpu
@pytest.mark.parametrize("name, override, knob", [
    ("lock_exchange_y", {"config_init_configuration": "global_ocean"}, "config_init_configuration"),
    ("lock_exchange_y", {"config_vertical_grid": "tanh_dz"}, "config_vertical_grid"),
    ("lock_exchange_y", {"config_vertical_grid": "60layerPHC"}, "config_vertical_grid"),  # 20 layers
    ("lock_exchange_y", {"config_vertical_grid": "1dCVTgenerator"}, "config_vertical_grid"),  # no config pool
    ("lock_exchange_y", {"config_lock_exchange_layer_type": "sigma"}, "config_lock_exchange_layer_type"),
    ("lock_exchange_y", {"config_lock_exchange_direction": "w"}, "config_lock_exchange_direction"),
    ("lock_exchange_y", {"mesh:on_a_sphere": True}, "on_a_sphere"),
    ("internal_waves_z_level", {"config_internal_waves_layer_type": "sigma"}, "config_internal_waves_layer_type"),
    ("sea_mount_sigma_exponential", {"config_sea_mount_layer_type": "isopycnal"}, "config_sea_mount_layer_type"),
    ("sea_mount_sigma_exponential", {"config_sea_mount_stratification_type": "tanh"},
     "config_sea_mount_stratification_type"),
    ("sea_mount_sigma_exponential", {"mesh:on_a_sphere": True}, "on_a_sphere"),
    ("soma_100layer", {"mesh:on_a_sphere": False}, "on_a_sphere"),
    ("soma_100layer", {"config_soma_vert_levels": 60}, "config_soma_vert_levels"),
    ("ziso_flat", {"mesh:on_a_sphere": True}, "on_a_sphere"),
    ("ziso_flat", {"config_ziso_vert_levels": 100}, "config_ziso_vert_levels"),
    ("ziso_flat", {"config_use_debugTracers": True}, "config_use_debugTracers"),  # no debugTracers
    ("rx1_defaults", {"config_alter_ICs_for_pbcs": True, "config_pbc_alteration_type": "half_cell"},
     "config_pbc_alteration_type"),
    ("isomip_plus_ocean0", {"mesh:on_a_sphere": True}, "on_a_sphere"),
    ("isomip_plus_ocean0", {"config_land_ice_flux_mode": "pressure_only"}, "config_land_ice_flux_mode"),
    ("isomip_plus_ocean0", {"config_isomip_plus_vert_levels": 36}, "config_vert_levels"),
    ("isomip_plus_ocean0", {"config_isomip_plus_vert_levels": 0}, "config_isomip_plus_vert_levels"),
    ("isomip_plus_ocean0", {"config_isomip_plus_vertical_level_distribution": "tanh"},
     "config_isomip_plus_vertical_level_distribution"),
    ("isomip_plus_ocean0", {"config_isomip_plus_topography_file": "none"}, "config_isomip_plus_topography_file"),
    ("isomip_plus_ocean0", {"config_iterative_init_variable": "bottomDepth"}, "config_iterative_init_variable"),
    ("isomip_plus_ocean0", {"config_isomip_plus_minimum_levels": 13}, "config_isomip_plus_minimum_levels"),
    ("isomip_plus_ocean0", {"config_eos_type": "wright"}, "config_eos_type"),
    ("isomip_plus_ssh_full_cell_jm", {"config_land_ice_flux_mode": "coupled"}, "config_land_ice_flux_mode"),
])
def test_unported_configurations_are_refused(name, override, knob):
    with pytest.raises(ConfigurationRefusal) as refusal:
        oo.run_gpu(_case(name), configs=override)
    assert refusal.value.knob == knob


@requires_gpu
def test_isomip_plus_without_its_topography_is_refused():
    case = _case("isomip_plus_ocean0")
    case = {**case, "pools": {**case["pools"], "topography": {name: None for name in case["pools"]["topography"]}}}
    with pytest.raises(ConfigurationRefusal) as refusal:
        oo.run_gpu(case)
    assert refusal.value.knob == "config_isomip_plus_topography_file"


@pytest.mark.parametrize("precision", BOTH)
def test_the_isomip_plus_topography_file_reads_as_mpas_reads_it(tmp_path, precision):
    """stream_io_v842's reader: the seven fields, (y, x) in the file, each in the precision's real type."""
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.mpas_ocean import stream_io_v842
    topo = _case("isomip_plus_ocean0", precision)["pools"]["topography"]
    path = tmp_path / "geometry.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("x", topo["x"].size)
        ds.createDimension("y", topo["y"].size)
        for name, value in topo.items():
            dims = (name,) if name in ("x", "y") else ("y", "x")
            ds.createVariable(name, "f8", dims)[...] = value.astype(np.float64)
    read = stream_io_v842.read_isomip_plus_topography(path, precision=precision)
    assert set(read) == set(topo)
    for name, value in topo.items():
        assert read[name].dtype == value.dtype and oo.word_mismatches(read[name], value) == 0
    with netCDF4.Dataset(path, "a") as ds:
        ds.renameVariable("Z_bed", "bedrockTopography")  # the raw ISOMIP+ name, before compass processes it
    with pytest.raises(ConfigurationRefusal) as refusal:
        stream_io_v842.read_isomip_plus_topography(path, precision=precision)
    assert refusal.value.knob == "config_isomip_plus_topography_file"


@requires_gpu
def test_exact_double_sine_without_the_opt_in_is_refused(monkeypatch):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    with pytest.raises(ConfigurationRefusal) as refusal:
        oo.run_gpu(_case("baroclinic_channel", "r8"), configs={"config_physics_mode": "exact"})
    assert refusal.value.knob == "config_physics_mode"
    oo.run_gpu(_case("baroclinic_channel", "r4"), configs={"config_physics_mode": "exact"})  # glibc's sinf


@requires_gpu
def test_the_mesh_scaling_off_sets_ones():
    """config_hmix_scaleWithMesh off (the Registry default): the three scalings are one."""
    case = _case("shared_unaltered_cvt", "r8")
    assert not case["config"]["config_hmix_scaleWithMesh"]
    got = oo.run_gpu(case)
    for key in ("mesh/meshScalingDel2", "mesh/meshScalingDel4", "mesh/meshScaling"):
        assert (got[key] == 1).all()


def _oracle_toolchain() -> tuple[str, Path] | None:
    return _oracle_toolchains.mpas_v842("core_ocean")


@pytest.mark.skipif(_oracle_toolchain() is None,
                    reason="the MPAS-Ocean oracle build needs gfortran (pixi -e mpas-oracle) and "
                           "WOOF_MPAS_V842_SOURCE naming an MPAS-Model v8.4.2 tree")
def test_the_oracle_rebuilt_here_writes_the_fixture(tmp_path):
    gfortran, source = _oracle_toolchain()
    subprocess.run(["bash", str(ROOT / "tools" / "mpas_ocean_oracle" / "build.sh"), str(source),
                    str(tmp_path / "build")], check=True, env={**os.environ, "GFORTRAN": gfortran})
    subprocess.run([sys.executable, str(ROOT / "tools" / "mpas_ocean_oracle" / "make_fixture.py"),
                    str(tmp_path / "build"), "--piece", "init", "--out", str(tmp_path / "fixture")],
                   check=True)
    for precision in BOTH:
        fresh = np.load(tmp_path / "fixture" / f"oracle-{precision}.npz")
        pinned = np.load(oo.FIXTURE_DIR / f"oracle-{precision}.npz")
        assert sorted(fresh.files) == sorted(pinned.files)
        for key in pinned.files:
            assert oo.word_mismatches(fresh[key], pinned[key]) == 0, (precision, key)


def test_a_computed_cell_with_no_levels_is_refused():
    """B197: maxLevelCell < 1 on a computed cell reads level 0 (zMid, KPP), outside the column."""
    import cupy as cp
    from woof.hex.mpas_ocean import mesh_init_v842
    ok = {"nCells": 4, "nCellsArray": [4, 4, 4, 4], "maxLevelCell": cp.asarray(np.array([3, 1, 2, 5], np.int32))}
    mesh_init_v842.check_max_level_cell(ok)
    land_halo = {**ok, "nCellsArray": [2, 2, 3, 3], "maxLevelCell": cp.asarray(np.array([3, 1, 2, 0], np.int32))}
    mesh_init_v842.check_max_level_cell(land_halo)
    bad = {**ok, "maxLevelCell": cp.asarray(np.array([0, 1, 2, 0], np.int32))}
    with pytest.raises(ConfigurationRefusal, match="maxLevelCell") as exc:
        mesh_init_v842.check_max_level_cell(bad)
    assert "2 computed cell" in str(exc.value)
