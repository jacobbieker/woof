"""The opt-in obstacle heat exchange (obstacle_heat_opt = 1, woof.core.obstacles).

Host checks: the configuration refusals and the heated cells of a street
canyon and a cube.  GPU checks, each in a child process under the default
(fast) and strict numerics (and run the file again with
``GPUWM_WRF_EXACT=1``):

* the kernel's two flux laws reproduce WRF v4.7.1 BEP+BEM's flux_wall and
  flux_flat (phys/module_sf_bep_bem.F, byte-identical in v4.8.1) word for
  word on 800 samples (tests/data/obstacle_heat_bep_oracle.json, built by
  tools/obstacle_heat_bep_oracle on gfortran -O0, glibc 2.39);
* one launch against a float64 host reference with map factors: each cell's
  coupled theta tendency is its surfaces' heat over its dry mass, so the
  heat the surfaces give up is the heat the air gains, cell by cell;
* identity: heat off, heat on with no obstacles, and heat on with every
  surface switched off (the kernel launches and must write nothing) step to
  the words of the run without heat.

The heated street canyon (energy budget over a run, flux magnitudes and the
vortex response) is ``slow`` and runs with ``WOOF_OBSTACLE_BENCHMARKS=1``.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof.config import (ConfigurationRefused, OBSTACLE_HEAT_RUN_DEFAULTS,
                         RunConfig, validate_run_config)

def _les(**overrides):
    values = dict(nx=20, ny=4, nz=20, dx=2.0, dy=2.0, ztop=40.0, dt=0.1,
                  run_seconds=0.0, km_opt=3, bl_pbl_physics=0,
                  sf_sfclay_physics=0, moist=False, mp_physics=0, isfflx=0)
    values.update(overrides)
    return RunConfig(**values)


_HEAT = dict(obstacle_opt=1, obstacle_file="b.nc", obstacle_heat_opt=1,
             obstacle_wall_temperature=305.0, obstacle_roof_temperature=315.0)


def test_defaults_are_off():
    cfg = _les()
    for name, default in OBSTACLE_HEAT_RUN_DEFAULTS.items():
        assert getattr(cfg, name) == default
    validate_run_config(cfg)


@pytest.mark.parametrize("overrides, match", [
    (dict(_HEAT, obstacle_heat_opt=2), "obstacle_heat_opt must be"),
    (dict(_HEAT, obstacle_heat_opt=True), "obstacle_heat_opt must be"),
    (dict(obstacle_wall_temperature=300.0), "silently ignored"),
    (dict(obstacle_roof_temperature=300.0), "silently ignored"),
    (dict(_HEAT, obstacle_opt=0, obstacle_file=""), "needs obstacle_opt = 1"),
    (dict(_HEAT, obstacle_wall_temperature=0.0), "obstacle_wall_temperature in"),
    (dict(_HEAT, obstacle_roof_temperature=500.0), "obstacle_roof_temperature in"),
    (dict(_HEAT, obstacle_wall_temperature=float("nan")), "must be a number"),
])
def test_refusals(overrides, match):
    with pytest.raises(ConfigurationRefused, match=match):
        validate_run_config(_les(**overrides))


def test_selected_heat_validates():
    validate_run_config(_les(**_HEAT))


def _heat_cells(blocks, **cfg_overrides):
    from woof.core.obstacles import build_heat_cells
    from woof.static.buildings import CartesianGrid, aggregate, block_raster

    cfg = _les(**dict(_HEAT, **cfg_overrides))
    morph = aggregate([block_raster(cfg.nx, cfg.ny, cfg.dx, cfg.dy, blocks)],
                      CartesianGrid(cfg.nx, cfg.ny, cfg.dx, cfg.dy))
    z_w = np.broadcast_to(np.linspace(0.0, cfg.ztop, cfg.nz + 1)[:, None, None],
                          (cfg.nz + 1, cfg.ny, cfg.nx))
    return cfg, build_heat_cells(morph, z_w, cfg, periodic_x=True,
                                 periodic_y=True)


def test_canyon_heated_cells():
    """A periodic canyon: buildings x in [20, 40) m, 20 m high, spanning y.
    The leeward wall is seen by i = 0 (its x- neighbour wraps to i = 19),
    the windward wall by i = 9, the roof by k = 10 over i = 10..19."""
    cfg, cells = _heat_cells([(20.0, 40.0, 0.0, 8.0, 20.0)])
    k, j, i = np.unravel_index(cells.cell, (cfg.nz, cfg.ny, cfg.nx))
    faces = cells.ts > 0
    lee = faces[:, 0]
    wind = faces[:, 1]
    roof = faces[:, 4]
    assert not faces[:, 2:4].any()
    assert set(i[lee]) == {0} and set(k[lee]) == set(range(10))
    assert set(i[wind]) == {9} and set(k[wind]) == set(range(10))
    assert set(k[roof]) == {10} and set(i[roof]) == set(range(10, 20))
    assert lee.sum() == wind.sum() == roof.sum() == 10 * cfg.ny
    assert faces.sum(axis=1).max() == 1
    assert np.all(cells.ts[lee | wind, :2].max(axis=1) == 305.0)
    assert np.all(cells.ts[roof, 4] == 315.0)
    assert np.allclose(cells.dz, 2.0)
    r = cells.receipt
    assert r["facade_faces"] == 80 and r["roof_faces"] == 40
    assert r["facade_area_m2"] == pytest.approx(2 * 20.0 * cfg.ny * cfg.dy)
    assert r["roof_area_m2"] == pytest.approx(20.0 * cfg.ny * cfg.dy)


def test_cube_heated_cells():
    """A 3 x 2 cell block, 6 m high (three layers): four facades and the
    roof, each cell once, nothing diagonal."""
    cfg, cells = _heat_cells([(10.0, 16.0, 2.0, 6.0, 6.0)], ny=8)
    k, j, i = np.unravel_index(cells.cell, (cfg.nz, cfg.ny, cfg.nx))
    faces = cells.ts > 0
    counts = faces.sum(axis=0)
    # x faces: 2 rows x 3 layers per side; y faces: 3 columns x 3 layers.
    assert counts.tolist() == [6, 6, 9, 9, 6]
    assert set(k[faces[:, 4]]) == {3}
    assert faces.sum(axis=1).max() == 1
    assert len(np.unique(cells.cell)) == cells.count


def test_heat_off_builds_no_cells_on_the_host():
    from woof.core.obstacles import build_heat_cells
    from woof.static.buildings import CartesianGrid, aggregate, block_raster

    cfg = _les(**_HEAT)
    morph = aggregate([block_raster(cfg.nx, cfg.ny, cfg.dx, cfg.dy, [])],
                      CartesianGrid(cfg.nx, cfg.ny, cfg.dx, cfg.dy))
    z_w = np.broadcast_to(np.linspace(0.0, cfg.ztop, cfg.nz + 1)[:, None, None],
                          (cfg.nz + 1, cfg.ny, cfg.nx))
    assert build_heat_cells(morph, z_w, cfg, periodic_x=True,
                            periodic_y=True).count == 0


# ---- GPU, each body in a child process -------------------------------------

# The child-process bodies live in tests/_obstacle_heat_gpu.py, so that
# importing cupy there leaves this module's host tests outside ``gpu``.
def _child(body, numerics, marker):
    if numerics == "fast" and os.environ.get("GPUWM_WRF_EXACT", "0") == "1":
        pytest.skip("GPUWM_WRF_EXACT=1 is strict numerics")
    here = Path(__file__).resolve().parent
    code = (f"import os, sys; sys.path.insert(0, {str(here)!r}); "
            "import _obstacle_heat_gpu as t; "
            f"os.environ['GPUWM_NUMERICS'] = {numerics!r}; "
            "from woof import numerics; "
            f"assert numerics.mode() == {numerics!r}, numerics.mode(); "
            f"t.{body}()")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, env=dict(os.environ), timeout=900)
    assert result.returncode == 0 and marker in result.stdout, (
        result.stdout[-4000:] + result.stderr[-4000:])
    return result.stdout


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_flux_laws_match_wrf_bep_bem_word_for_word(numerics):
    _child("_oracle", numerics, "ORACLE")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_kernel_matches_a_host_reference_and_conserves_heat(numerics):
    _child("_reference", numerics, "MATCHED")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_heat_switched_off_steps_the_words_of_no_heat(numerics):
    _child("_identity", numerics, "IDENTICAL")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_heated_obstacles_warm_the_air(numerics):
    _child("_heated_steps", numerics, "HEATED")


#: The heated canyon benchmarks are slow (ten simulated minutes each);
#: run them with WOOF_OBSTACLE_BENCHMARKS=1.
_benchmarks = pytest.mark.skipif(
    not os.environ.get("WOOF_OBSTACLE_BENCHMARKS"),
    reason="set WOOF_OBSTACLE_BENCHMARKS=1 for the heated canyon benchmark")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.slow
@_benchmarks
def test_heated_canyon_budget_and_vortex_response():
    from woof.verify.cases import obstacle_canyon as oc

    plain = oc.run()
    lee = oc.run(heat="leeward")
    wind = oc.run(heat="windward")
    print(json.dumps({name: {key: m[key] for key in (
        "vortex_psi", "floor_u", "roof_u", "vortex_x", "vortex_z",
        "wall_flux_w_m2", "canyon_theta_rise", "budget_closure") if key in m}
        for name, m in (("none", plain), ("leeward", lee),
                        ("windward", wind))}))
    for m in (plain, lee, wind):
        assert not m["nan"]
    for m in (lee, wind):
        assert abs(m["budget_closure"] - 1.0) < 1e-2, m
        assert 20.0 < m["wall_flux_w_m2"] < 250.0, m
        assert m["canyon_theta_rise"] > 0.0, m
    assert lee["vortex_psi"] > plain["vortex_psi"] > wind["vortex_psi"]
