"""The opt-in facet energy balance (obstacle_heat_opt = 2,
woof.core.obstacle_facets).

Host checks: the configuration refusals (exact mode and the hex mesh refuse
the option by name), the facets of a cube and their keys, and the checkpoint
records' validation and gathering.  Device checks, each in a child process
under the default (fast) and strict numerics:

* conduction against the analytic slab (four layers, flux in at the skin:
  the quasi-steady profile; forty layers: the Fourier series of the
  transient) and the slab's own budget with every surface term on;
* the heated canyon: the air gains what the facets give up, and the slabs
  store what their surfaces take;
* identity: the option with no buildings steps the words of the run
  without obstacles;
* restart: a checkpoint continues to the words of the unbroken run, and
  the records keyed by face gather from a two-rank split to the same bytes.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof import correct_mode
from woof.config import (ConfigurationRefused, OBSTACLE_FACET_RUN_DEFAULTS,
                         RunConfig, validate_run_config)


def _les(**overrides):
    values = dict(nx=20, ny=4, nz=20, dx=2.0, dy=2.0, ztop=40.0, dt=0.1,
                  run_seconds=0.0, km_opt=3, bl_pbl_physics=0,
                  sf_sfclay_physics=0, moist=False, mp_physics=0, isfflx=0)
    values.update(overrides)
    return RunConfig(**values)


_FACETS = dict(obstacle_opt=1, obstacle_file="b.nc", obstacle_heat_opt=2,
               obstacle_wall_temperature=300.0,
               obstacle_roof_temperature=305.0,
               obstacle_indoor_temperature=295.0)

_strict = os.environ.get("GPUWM_WRF_EXACT", "0") == "1"


def test_defaults_are_off():
    cfg = _les()
    for name, default in OBSTACLE_FACET_RUN_DEFAULTS.items():
        assert getattr(cfg, name) == default
    validate_run_config(cfg)


@pytest.mark.skipif(_strict, reason="a strict process is exact mode")
def test_selected_facets_validate():
    validate_run_config(_les(**_FACETS))
    validate_run_config(_les(**_FACETS, obstacle_wall_material="brick",
                             obstacle_roof_material="asphalt"))


@pytest.mark.skipif(_strict, reason="a strict process is exact mode")
@pytest.mark.parametrize("overrides, match", [
    (dict(_FACETS, obstacle_heat_opt=3), "obstacle_heat_opt must be"),
    (dict(_FACETS, obstacle_indoor_temperature=0.0),
     "obstacle_indoor_temperature in"),
    (dict(_FACETS, obstacle_indoor_temperature=float("nan")),
     "must be a number"),
    (dict(_FACETS, obstacle_wall_material="glass"), "obstacle_wall_material must"),
    (dict(_FACETS, obstacle_roof_material=3), "obstacle_roof_material must"),
    (dict(_FACETS, obstacle_heat_opt=1), "silently ignored"),
    (dict(obstacle_wall_material="brick"), "silently ignored"),
    (dict(_FACETS, obstacle_opt=0, obstacle_file=""), "needs obstacle_opt = 1"),
])
def test_refusals(overrides, match):
    with pytest.raises(ConfigurationRefused, match=match):
        validate_run_config(_les(**overrides))


def test_exact_mode_refuses_the_facets_by_name():
    exact = correct_mode.resolve("exact").settings
    with pytest.raises(ConfigurationRefused,
                       match="obstacle_heat_opt = 2 .*exact mode"):
        validate_run_config(_les(**exact, **_FACETS))


def test_the_hex_mesh_refuses_the_facets_by_name():
    from woof.hex.obstacles import ObstacleSettings
    with pytest.raises(ConfigurationRefused, match="obstacle_heat_opt = 2"):
        ObstacleSettings(obstacle_file="b.nc", obstacle_heat_opt=2,
                          obstacle_wall_temperature=300.0,
                          obstacle_roof_temperature=300.0)


def _facets(blocks, **overrides):
    from woof.core import obstacle_facets
    from woof.core.obstacles import build_heat_cells
    from woof.static.buildings import CartesianGrid, aggregate, block_raster

    cfg = _les(**dict(_FACETS, **overrides))
    morph = aggregate([block_raster(cfg.nx, cfg.ny, cfg.dx, cfg.dy, blocks)],
                      CartesianGrid(cfg.nx, cfg.ny, cfg.dx, cfg.dy))
    z_w = np.broadcast_to(np.linspace(0.0, cfg.ztop, cfg.nz + 1)[:, None, None],
                          (cfg.nz + 1, cfg.ny, cfg.nx))
    cells = build_heat_cells(morph, z_w, cfg, periodic_x=True, periodic_y=True)
    return cfg, cells, obstacle_facets.build(cells, cfg, (cfg.nz, cfg.ny, cfg.nx))


def test_cube_facets_keys_and_materials():
    """A 3 x 2 cell block three layers high: 6 + 6 + 9 + 9 facade facets
    and 6 roof facets, keyed by (cell, slot), sorted, each slot once."""
    from woof.core import obstacle_facets as of

    cfg, cells, facets = _facets([(10.0, 16.0, 2.0, 6.0, 6.0)], ny=8,
                                 obstacle_roof_material="asphalt")
    assert facets.count == 36
    assert np.bincount(facets.slot, minlength=5).tolist() == [6, 6, 9, 9, 6]
    assert np.all(np.diff(facets.key) > 0)
    n_cell, n_slot = np.nonzero(facets.slot_face >= 0)
    face = facets.slot_face[n_cell, n_slot]
    assert sorted(face.tolist()) == list(range(36))
    assert np.array_equal(facets.key[face],
                          cells.cell[n_cell].astype(np.int64) * 5 + n_slot)
    roof = facets.slot == 4
    assert np.all(facets.t_hi[roof] == 305.0) and np.all(facets.t_hi[~roof] == 300.0)
    assert np.all(facets.thickness[roof] == np.float32(of.MATERIALS["asphalt"].thickness))
    assert np.all(facets.conductivity[~roof] == np.float32(of.MATERIALS["concrete"].conductivity))
    assert np.allclose(facets.h_in[roof], 10.0) and np.allclose(facets.h_in[~roof], 1 / 0.13)
    assert facets.receipt["facets"] == 36 and facets.receipt["layers"] == of.LAYERS


def _stored(facets):
    from woof.core import obstacle_facets as of
    return {of.NAMESPACE + name: value for name, value in facets.records().items()}


def test_records_validate_and_refuse():
    from woof.core import obstacle_facets as of

    cfg, _, facets = _facets([(10.0, 16.0, 2.0, 6.0, 6.0)], ny=8)
    head = {"schema": 1, "nodes": of.NODES, "slots": of.SLOTS,
            "records": list(of.RECORDS), "count": facets.count}
    of.validate(head, _stored(facets), cfg)
    of.validate(None, {}, cfg)
    with pytest.raises(ValueError, match="does not set obstacle_heat_opt = 2"):
        of.validate(head, _stored(facets), _les())
    bad = _stored(facets)
    bad[of.NAMESPACE + "key"] = bad[of.NAMESPACE + "key"][::-1].copy()
    with pytest.raises(ValueError, match="sorted int64"):
        of.validate(head, bad, cfg)
    bad = _stored(facets)
    bad[of.NAMESPACE + "t_hi"] = bad[of.NAMESPACE + "t_hi"].astype(np.float64)
    with pytest.raises(ValueError, match="t_hi"):
        of.validate(head, bad, cfg)
    with pytest.raises(ValueError, match="malformed"):
        of.validate(dict(head, nodes=4), _stored(facets), cfg)


def test_records_gather_from_any_split():
    from woof.core import obstacle_facets as of

    cfg, _, facets = _facets([(10.0, 16.0, 2.0, 6.0, 6.0),
                              (30.0, 34.0, 0.0, 8.0, 4.0)], nx=24, ny=8)
    rng = np.random.default_rng(1)
    facets.t_hi[...] = rng.uniform(280, 320, facets.t_hi.shape).astype(np.float32)
    records = facets.records()
    i = (records["key"] // of.SLOTS) % cfg.nx
    for cut in (6, 12, 17):
        parts = [{n: v[m] for n, v in records.items()}
                 for m in (i <= cut, i >= cut)]          # column ``cut`` twice
        got = of.gather(parts[::-1])
        for name in records:
            assert np.array_equal(got[name].view(np.uint8),
                                  records[name].view(np.uint8)), name
    parts[1]["t_hi"] = parts[1]["t_hi"] + np.float32(1.0)
    with pytest.raises(ValueError, match="two ranks differs"):
        of.gather(parts)


# ---- device, each body in a child process ----------------------------------

def _child(body, numerics, marker, *args):
    if _strict:
        pytest.skip("a strict GPUWM_WRF_EXACT=1 process is exact mode, which "
                    "refuses obstacle_heat_opt = 2")
    here = Path(__file__).resolve().parent
    call = ", ".join(repr(a) for a in args)
    code = (f"import os, sys; sys.path.insert(0, {str(here)!r}); "
            "import _obstacle_facets_gpu as t; "
            f"os.environ['GPUWM_NUMERICS'] = {numerics!r}; "
            "from woof import numerics; "
            f"assert numerics.mode() == {numerics!r}, numerics.mode(); "
            f"t.{body}({call})")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, env=dict(os.environ), timeout=1800)
    assert result.returncode == 0 and marker in result.stdout, (
        result.stdout[-4000:] + result.stderr[-4000:])
    print(result.stdout[-2000:])


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_slab_conduction_matches_the_analytic_slab(numerics):
    _child("_slab", numerics, "SLAB")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_heated_canyon_budget_closes(numerics):
    _child("_canyon", numerics, "CANYON")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_no_buildings_steps_the_words_of_no_obstacles(numerics):
    _child("_identity", numerics, "IDENTICAL")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_checkpoint_continues_and_records_are_rank_independent(numerics, tmp_path):
    _child("_restart", numerics, "RESTARTED", str(tmp_path))


def test_sky_directions_are_unit_hemispheres():
    from woof.core import obstacle_facets as of
    dirs = of.sky_directions()
    assert dirs.shape == (5, of.SKY_RINGS * of.SKY_AZIMUTHS, 3)
    assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0)
    for slot, n in enumerate(of.NORMALS):
        assert np.all(dirs[slot] @ n > 0)
        if slot < 4:     # a facade's set is symmetric up and down
            assert abs(dirs[slot][:, 2].sum()) < 1e-9
            assert (dirs[slot][:, 2] > 0).sum() == (dirs[slot][:, 2] < 0).sum()


def test_sun_vector_matches_coszen_and_turns_with_the_map():
    from woof.core import obstacle_facets as of
    v = of.sun_vector(0.4, 0.5, 52.0, 0.7)
    assert abs(np.linalg.norm(v) - 1.0) < 1e-12 and v[0] < 0  # afternoon: west
    turned = of.sun_vector(0.4, 0.5, 52.0, 0.7, sina=1.0, cosa=0.0)
    assert np.allclose(turned[:2], [v[1], -v[0]])


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_view_factors_match_the_analytic_cube_and_canyon(numerics):
    _child("_views", numerics, "VIEWS")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_shadows_match_exact_ray_box_geometry(numerics):
    _child("_shadows", numerics, "SHADOWS")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_the_driver_sun_reads_the_split_once_per_period(numerics):
    _child("_driver_sun", numerics, "DRIVER")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_sunlit_canyon_budget_closes(numerics):
    _child("_canyon_sun", numerics, "SUNCANYON")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_longwave_equilibrium_and_view_factors(numerics):
    _child("_longwave", numerics, "LONGWAVE")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
def test_canyon_under_sun_and_sky_closes(numerics):
    _child("_canyon_radiation", numerics, "RADCANYON")


def test_window_facets_carry_the_domains_keys():
    """A window's facets are the domain's, keyed alike; its owned ones are
    those of its interior."""
    from woof.core import obstacle_facets as of
    from woof.core.obstacles import ObstacleWindow, build_heat_cells, window_morphology
    from woof.static.buildings import CartesianGrid, aggregate, block_raster

    cfg = _les(**dict(_FACETS, nx=24, ny=8))
    morph = aggregate([block_raster(24, 8, 2.0, 2.0, [(10.0, 16.0, 2.0, 6.0, 6.0),
                                                       (30.0, 40.0, 0.0, 16.0, 4.0)])],
                      CartesianGrid(24, 8, 2.0, 2.0))
    z_w = np.broadcast_to(np.linspace(0.0, cfg.ztop, cfg.nz + 1)[:, None, None],
                          (cfg.nz + 1, 8, 24))
    cells = build_heat_cells(morph, z_w, cfg, periodic_x=True, periodic_y=True)
    whole = of.build(cells, cfg, (cfg.nz, 8, 24))
    window = ObstacleWindow(0, 9, 8, 12, 8, 24, i0=12, i1=18, j0=0, j1=8)
    wz = z_w[:, :, 9:21]
    wcells = build_heat_cells(window_morphology(morph, window), wz, cfg,
                              periodic_x=False, periodic_y=True)
    part = of.build(wcells, cfg, (cfg.nz, 8, 12), window)
    assert np.isin(part.key, whole.key).all()
    owned_cols = (part.key // of.SLOTS) % 24
    assert np.array_equal(part.owned, (owned_cols >= 12) & (owned_cols < 18))
    inside = ((whole.key // of.SLOTS) % 24 >= 12) & ((whole.key // of.SLOTS) % 24 < 18)
    assert np.array_equal(np.sort(part.key[part.owned]), whole.key[inside])
