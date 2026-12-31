"""Sub-grid diffusion closed at resolved obstacles (obstacle_diffusion_opt = 1,
woof.core.obstacle_diffusion).

Host checks: the closed-face lists of a block (wrapped on a periodic axis,
clamped on an open one) and the configuration door.  GPU checks on whatever
backend is active: with K held fixed, the horizontal (wrf_smag_flux_s +
closed faces + wrf_smag_hd_s) and vertical (wrf_smag_vd_s_walls) operators
give open cells the same words whatever the solid cells hold, while the
operators without the closure do not; an open column's vertical words are
wrf_smag_vd_s's; a domain with no solid cell steps the words of the option
off; and the street canyon's warm-building leak test.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from conftest import requires_gpu
from woof.config import ConfigurationRefused, RunConfig, validate_run_config
from woof.core import obstacle_diffusion as od


def _block(nz=6, ny=5, nx=7):
    solid = np.zeros((nz, ny, nx), bool)
    solid[0:3, 1:4, 2:5] = True
    return solid


def test_closed_faces_are_the_faces_of_solid_cells():
    solid = _block()
    nz, ny, nx = solid.shape
    closed = od.build(solid, periodic_x=False, periodic_y=False)
    x = np.zeros((nz, ny, nx + 1), bool)
    x.ravel()[closed.x_faces] = True
    y = np.zeros((nz, ny + 1, nx), bool)
    y.ravel()[closed.y_faces] = True
    # u faces 2..5 of the block's rows and layers (its west face, two
    # inner faces and its east face), nothing else.
    expect_x = np.zeros_like(x)
    expect_x[0:3, 1:4, 2:6] = True
    assert np.array_equal(x, expect_x)
    expect_y = np.zeros_like(y)
    expect_y[0:3, 1:5, 2:5] = True
    assert np.array_equal(y, expect_y)
    assert closed.receipt == dict(solid_cells=27, closed_u_faces=36,
                                  closed_v_faces=36, roof_faces=9)
    assert closed.solid.dtype == np.uint8


def test_periodic_axes_wrap_and_open_axes_clamp():
    solid = np.zeros((2, 3, 4), bool)
    solid[0, 1, 0] = True                       # a cell on the west edge
    wrapped = od.build(solid, periodic_x=True, periodic_y=True)
    x = np.zeros((2, 3, 5), bool)
    x.ravel()[wrapped.x_faces] = True
    # faces 0 and 1 beside it, and face 4, the seam (cell 3 | cell 0)
    assert sorted(np.nonzero(x[0, 1])[0]) == [0, 1, 4]
    clamped = od.build(solid, periodic_x=False, periodic_y=False)
    x[...] = False
    x.ravel()[clamped.x_faces] = True
    assert sorted(np.nonzero(x[0, 1])[0]) == [0, 1]


def _cfg(**overrides):
    values = dict(nx=20, ny=4, nz=20, dx=2.0, dy=2.0, ztop=40.0, dt=0.1,
                  run_seconds=0.0, km_opt=3, bl_pbl_physics=0,
                  sf_sfclay_physics=0, moist=False, mp_physics=0, isfflx=0,
                  obstacle_opt=1, obstacle_file="city.nc",
                  obstacle_diffusion_opt=1)
    values.update(overrides)
    return RunConfig(**values)


def test_the_configuration_door():
    validate_run_config(_cfg())
    validate_run_config(_cfg(km_opt=2))
    assert RunConfig.__dataclass_fields__["obstacle_diffusion_opt"].default == 0
    for overrides, match in (
            (dict(obstacle_diffusion_opt=2), "0 \\(off\\) or 1"),
            (dict(obstacle_diffusion_opt=True), "0 \\(off\\) or 1"),
            (dict(obstacle_opt=0, obstacle_file=""), "needs obstacle_opt"),
            (dict(km_opt=4), "LES closure")):
        with pytest.raises(ConfigurationRefused, match=match):
            validate_run_config(_cfg(**overrides))


# ---- GPU --------------------------------------------------------------------

def _canyon(diffusion: int, *, buildings: bool = True):
    from woof.static.buildings import CartesianGrid, aggregate, block_raster
    from woof.verify.cases.obstacle_canyon import build

    cfg = _cfg(obstacle_diffusion_opt=diffusion, time_step_sound=40,
               mix_isotropic=1, c_s=0.18)
    blocks = [(20.0, 30.0, 0.0, 8.0, 10.0)] if buildings else []
    morph = aggregate([block_raster(cfg.nx, cfg.ny, cfg.dx, cfg.dy, blocks)],
                      CartesianGrid(cfg.nx, cfg.ny, cfg.dx, cfg.dy))
    return cfg, build(cfg, morph)


def _solid(state):
    import cupy as cp
    return cp.asnumpy(state._obstacle_diffusion.solid).astype(bool)


def _horizontal(state, cfg, f, xk):
    import cupy as cp

    from woof.core.dycore import launch_wrf_smag2d_hd
    tend = cp.zeros_like(f)
    launch_wrf_smag2d_hd(state, cfg, f, xk, tend, stagger="", time_t=False)
    return cp.asnumpy(tend)


def _vertical(state, cfg, f, khv, *, walls: bool):
    import cupy as cp

    from woof.core.dycore import (_TPB, _wrf_smag_grid_args,
                                  smag_boundary_flags)
    from woof.core.kernels import get_kernel
    nz, ny, nx = f.shape
    tend = cp.zeros_like(f)
    common = _wrf_smag_grid_args(state, cfg, time_t=False)
    tail = [np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(state.phb.ndim == 3), *smag_boundary_flags(cfg)]
    head = [f, state.thb, np.int32(0), np.int32(state.thb.ndim == 3), khv]
    grid = ((nx + _TPB - 1) // _TPB, ny, nz)
    if walls:
        od.vertical_kernel()(grid, (_TPB, 1, 1), tuple(
            common + head + [state._obstacle_diffusion.device[2], tend] + tail))
    else:
        get_kernel("smag2d", "wrf_smag_vd_s")(grid, (_TPB, 1, 1), tuple(
            common + head + [tend] + tail))
    return cp.asnumpy(tend)


@requires_gpu
def test_open_cells_do_not_see_the_solid_cells():
    """K held fixed: perturbing only the solid cells leaves every open cell's
    tendency word unchanged with the closure, and changes it without."""
    import cupy as cp

    cfg_on, state = _canyon(1)
    cfg_off = dataclasses.replace(cfg_on, obstacle_diffusion_opt=0)
    solid = _solid(state)
    assert solid.any() and not solid.all()
    rng = np.random.default_rng(5)
    shape = state.p.shape
    base = rng.uniform(290.0, 310.0, shape).astype(np.float32)
    hot = base.copy()
    hot[solid] += 25.0
    k = cp.asarray(rng.uniform(0.1, 2.0, shape).astype(np.float32))
    open_cell = ~solid
    for name, run in (
            ("horizontal", lambda cfg, f: _horizontal(state, cfg, f, k)),
            ("vertical", lambda cfg, f: _vertical(
                state, cfg, f, k, walls=bool(cfg.obstacle_diffusion_opt)))):
        a = run(cfg_on, cp.asarray(base))
        b = run(cfg_on, cp.asarray(hot))
        assert np.array_equal(a[open_cell].view(np.uint32),
                              b[open_cell].view(np.uint32)), name
        a = run(cfg_off, cp.asarray(base))
        b = run(cfg_off, cp.asarray(hot))
        assert not np.array_equal(a[open_cell], b[open_cell]), name


@requires_gpu
def test_away_from_walls_the_words_are_the_operators_own():
    """A cell with no solid cell in its stencil keeps the unclosed words."""
    import cupy as cp

    cfg_on, state = _canyon(1)
    cfg_off = dataclasses.replace(cfg_on, obstacle_diffusion_opt=0)
    solid = _solid(state)
    rng = np.random.default_rng(7)
    shape = state.p.shape
    f = cp.asarray(rng.uniform(290.0, 310.0, shape).astype(np.float32))
    k = cp.asarray(rng.uniform(0.1, 2.0, shape).astype(np.float32))
    near = solid.copy()
    for axis in (0, 1, 2):          # the stencil's reach, two cells each way
        for shift in (-2, -1, 1, 2):
            near |= np.roll(solid, shift, axis=axis)
    far = ~near
    assert far.sum() > 100
    for on, off in ((_horizontal(state, cfg_on, f, k),
                     _horizontal(state, cfg_off, f, k)),
                    (_vertical(state, cfg_on, f, k, walls=True),
                     _vertical(state, cfg_off, f, k, walls=False))):
        assert np.array_equal(on[far].view(np.uint32), off[far].view(np.uint32))


def _step_words(diffusion: int, *, buildings: bool, steps: int = 8):
    import cupy as cp

    from woof.core.dycore import run_steps
    cfg, state = _canyon(diffusion, buildings=buildings)
    rng = np.random.default_rng(3)
    for name in ("u", "v", "w"):
        field = getattr(state, name)
        field += cp.asarray(0.5 * rng.standard_normal(field.shape),
                            dtype=cp.float32)
    run_steps(state, cfg, n=steps)
    return {name: cp.asnumpy(getattr(state, name)).view(np.uint32)
            for name in ("u", "v", "w", "thp", "php", "mup")}


@requires_gpu
def test_no_solid_cell_steps_the_words_of_the_option_off():
    off = _step_words(0, buildings=False)
    on = _step_words(1, buildings=False)
    for name in off:
        assert np.array_equal(off[name], on[name]), name


def _open_content(state, cfg, open_cell) -> float:
    """The open cells' mass-weighted theta (K kg), float64 on the host."""
    import cupy as cp

    from woof.core import constants as c
    mut = cp.asnumpy(state.total_mu()).astype(np.float64)
    c1h = cp.asnumpy(state.c1h).astype(np.float64)
    c2h = cp.asnumpy(state.c2h).astype(np.float64)
    dnw = np.abs(cp.asnumpy(state.dnw).astype(np.float64))
    theta = cp.asnumpy(state.prognostic_theta()).astype(np.float64)
    mass = (c1h[:, None, None] * mut[None] + c2h[:, None, None]) \
        * dnw[:, None, None] * cfg.dx * cfg.dy / c.G
    return float((mass * theta)[open_cell].sum())


def _leak(diffusion: int, steps: int):
    """The open air's theta gain (K kg) after ``steps`` steps of still air
    beside a building whose cells start 1 K warmer than the air."""
    import cupy as cp

    from woof.core.dycore import run_steps
    solid = _solid(_canyon(1)[1])
    cfg, state = _canyon(diffusion)
    state.u[...] = 0
    state.thp[cp.asarray(solid)] += cp.float32(1.0)
    before = _open_content(state, cfg, ~solid)
    run_steps(state, cfg, n=steps)
    return _open_content(state, cfg, ~solid) - before


@requires_gpu
def test_a_warm_building_does_not_heat_the_air_through_its_walls():
    """The street canyon's leak test: the closure removes the sub-grid
    diffusion share of the heat the open air gains from a warm building.
    The rest is the dynamics' (the unbalanced start's pressure adjustment
    and advection through the porous faces' relaxed wind), which the
    closure does not touch."""
    off = _leak(0, 50)
    on = _leak(1, 50)
    print(f"open-air theta gain: off {off:.6g}, on {on:.6g} K kg/m")
    assert off > 0 and on > 0
    assert on < 0.95 * off
