"""SFIRE fire-nest sizing check before the run (woof.sfire_nest_sizing).

A fire that reaches the ``fire_boundary_guard`` band raises
FireBoundaryReached mid-run.  The check bounds the fire's reach by the end of
the forecast before the first step and warns (default) or refuses
(``fire_nest_check = "refuse"``) with the nest size the fire needs.
"""
import warnings

import numpy as np
import pytest

from conftest import requires_gpu


def _plane(ny, nx, value):
    return np.full((ny, nx), value, dtype=np.float32)


def _grid_inputs(n=42, *, cat=3, fmc=0.08):
    """Host fire-grid inputs, (n, n) with a one-node halo, flat ground."""
    from woof.core.sfire_core import IgnitionLine  # noqa: F401  (import check)
    from woof.fire.wrf_sfire import set_fire_params
    params = set_fire_params(np.full((n, n), cat, np.int32), np.full((n, n), fmc, np.float32))
    x = (np.arange(n, dtype=np.float32) - 1 + 0.5) * 10.0
    xx, yy = np.meshgrid(x, x)
    return dict(r_0=params.r_0, phiwc=params.phiwc, bbb=params.bbb, betafl=params.betafl,
                ischap=params.ischap, dzdxf=_plane(n, n, 0.0), dzdyf=_plane(n, n, 0.0),
                coord_xf=xx, coord_yf=yy, domain=(1, n - 2, 1, n - 2), dx=10.0, dy=10.0)


def _line(x, y, *, radius=20.0, start=0.0):
    from woof.core.sfire_core import IgnitionLine
    return IgnitionLine(x, y, x, y, start, start, radius, 1.0)


def test_head_fire_ros_is_wrf_fire_ros_along_the_wind():
    """The bound is WRF v4.7.1 fire_ros (the float32 port) for a front facing the wind and the slope."""
    from woof.fire.wrf_sfire import fire_ros_total, set_fire_params
    from woof.sfire_nest_sizing import head_fire_ros
    cats = np.array([1, 2, 3, 4, 5, 8, 10, 13], np.int32)
    p = set_fire_params(cats, np.full(cats.shape, 0.06, np.float32))
    one = np.ones(cats.shape, np.float32)
    for wind, slope in ((0.0, 0.0), (3.0, 0.0), (8.0, 0.2), (25.0, 0.0)):
        wrf = fire_ros_total(p, wind * one, 0 * one, slope * one, 0 * one, one, 0 * one)
        bound = head_fire_ros(p.r_0, p.phiwc, p.bbb, p.betafl, p.ischap, wind=wind, tan_slope=slope)
        np.testing.assert_allclose(bound, wrf, rtol=2e-5, atol=1e-7)
        assert bound.max() <= 6.0
    # Chaparral and moisture above extinction.
    assert head_fire_ros([0.0], [0.0], [1.0], [1.0], [1.0], wind=2.0, tan_slope=0.0)[0] == \
        pytest.approx(1.2974 * 2.0**1.41)
    assert head_fire_ros([0.0], [0.0], [1.0], [1.0], [1.0], wind=4.0, tan_slope=0.0)[0] == 6.0
    assert head_fire_ros([-5.0], [1.0], [1.0], [0.01], [0.0], wind=10.0, tan_slope=0.5)[0] == 0.0


def test_slope_factor_and_terrain_bound_wrf_fire_ros():
    from woof.fire.wrf_sfire import fire_ros_total, set_fire_params
    from woof.sfire_nest_sizing import head_fire_ros
    cats = np.array([1, 3, 8, 10], np.int32)
    p = set_fire_params(cats, np.full(cats.shape, 0.06, np.float32))
    one = np.ones(cats.shape, np.float32)
    for factor in (0.5, 2.0):
        wrf = fire_ros_total(p, 2.0 * one, 0 * one, 0.3 * one, 0 * one, one, 0 * one,
                             fire_slope_factor=factor)
        bound = head_fire_ros(p.r_0, p.phiwc, p.bbb, p.betafl, p.ischap, wind=2.0, tan_slope=0.3,
                              slope_factor=factor)
        assert np.all(bound >= wrf * (1 - 2e-5))


def test_geographic_units_scale_the_distance():
    """Degrees with metres-per-degree units: the same metric geometry, the same verdict."""
    from woof.sfire_nest_sizing import fire_nest_sizing
    metric = _grid_inputs()
    ux, uy = 1.0e5, 1.1e5
    geo = dict(metric, coord_xf=metric["coord_xf"] / ux, coord_yf=metric["coord_yf"] / uy)
    line = _line(330.0, 200.0, radius=10.0)
    from woof.core.sfire_core import IgnitionLine
    gline = IgnitionLine(330.0 / ux, 200.0 / uy, 330.0 / ux, 200.0 / uy, 0.0, 0.0, 10.0, 1.0)
    a = fire_nest_sizing(**metric, ignitions=(line,), guard=8, t_end=10.0, wind=0.0)
    b = fire_nest_sizing(**geo, ignitions=(gline,), unit_x=ux, unit_y=uy, guard=8, t_end=10.0, wind=0.0)
    assert (a.fits, a.extra_fine_cells) == (b.fits, b.extra_fine_cells) and not a.fits


def test_fitting_fire_passes_and_too_small_nest_names_the_size():
    from woof.sfire_nest_sizing import fire_nest_sizing
    inputs = _grid_inputs()
    centre = 200.0  # interior is 0..400 m
    fits = fire_nest_sizing(**inputs, ignitions=(_line(centre, centre),), guard=4,
                            t_end=60.0, wind=0.0)
    assert fits.fits and fits.extra_fine_cells == (0, 0, 0, 0)
    small = fire_nest_sizing(**inputs, ignitions=(_line(centre, centre),), guard=4,
                             t_end=3600.0, wind=6.0, sr=(2, 2))
    assert not small.fits
    assert small.reach_m == pytest.approx(small.ros_bound_ms * 3600.0)
    # Symmetric about a centred ignition; each side needs the reach past its edge plus the guard.
    west, east, south, north = small.extra_fine_cells
    assert west == east == south == north
    beyond = small.reach_m + 20.0 - (centre - 5.0)   # radius 20, outermost node at 5 m
    assert west == int(np.ceil(beyond / 10.0)) + 4
    nx, ny = small.required_atmosphere_cells
    assert nx == 40 // 2 + 2 * int(np.ceil(west / 2))
    text = small.describe()
    assert "fire_nest_check" in text and f"at least {nx} x {ny}" in text and "west" in text


def test_guard_band_hit_inside_the_domain_counts_the_guard_cells():
    """An ignition near the east edge: only the east side needs cells."""
    from woof.sfire_nest_sizing import fire_nest_sizing
    inputs = _grid_inputs()
    sizing = fire_nest_sizing(**inputs, ignitions=(_line(330.0, 200.0, radius=10.0),), guard=8,
                              t_end=10.0, wind=0.0)
    west, east, south, north = sizing.extra_fine_cells
    assert not sizing.fits and west == south == north == 0 and east > 0


def test_no_guard_no_ignition_and_late_ignition_fit():
    from woof.sfire_nest_sizing import fire_nest_sizing
    inputs = _grid_inputs()
    assert fire_nest_sizing(**inputs, ignitions=(_line(200.0, 200.0),), guard=-1,
                            t_end=1e6, wind=30.0).fits
    assert fire_nest_sizing(**inputs, ignitions=(), guard=8, t_end=1e6, wind=30.0).fits
    assert fire_nest_sizing(**inputs, ignitions=(_line(200.0, 200.0, start=900.0),), guard=8,
                            t_end=900.0, wind=30.0).fits


def test_const_time_stops_the_reach():
    from woof.sfire_nest_sizing import fire_nest_sizing
    inputs = _grid_inputs()
    line = (_line(200.0, 200.0),)
    assert not fire_nest_sizing(**inputs, ignitions=line, guard=4, t_end=3600.0, wind=6.0).fits
    frozen = fire_nest_sizing(**inputs, ignitions=line, guard=4, t_end=3600.0, wind=6.0,
                              const_time=10.0)
    assert frozen.spread_seconds == 10.0 and frozen.fits


def test_observed_perimeter_uses_lfn_hist():
    from woof.sfire_nest_sizing import fire_nest_sizing
    inputs = _grid_inputs()
    x, y = inputs["coord_xf"], inputs["coord_yf"]
    lfn_hist = (np.hypot(x - 200.0, y - 200.0) - 50.0).astype(np.float32)
    start = (_line(0.0, 0.0, radius=0.0),)
    kwargs = dict(ignitions=start, lfn_hist=lfn_hist, real_perimeter=True, guard=4, wind=0.0)
    assert fire_nest_sizing(**inputs, t_end=1.0, **kwargs).fits
    big = fire_nest_sizing(**inputs, t_end=1.0, **dict(kwargs, lfn_hist=lfn_hist - 150.0))
    assert not big.fits


def test_modes_refuse_warn_and_off():
    from woof.sfire_nest_sizing import (FireNestSizeWarning, FireNestTooSmall, check_fire_nest,
                                        fire_nest_sizing)
    small = fire_nest_sizing(**_grid_inputs(), ignitions=(_line(200.0, 200.0),), guard=4,
                             t_end=3600.0, wind=6.0)
    with pytest.raises(FireNestTooSmall, match="needs at least"):
        check_fire_nest(small, "refuse")
    with pytest.warns(FireNestSizeWarning, match="needs at least"):
        check_fire_nest(small, "warn")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_fire_nest(small, "off") is small
    with pytest.raises(ValueError, match="fire_nest_check"):
        check_fire_nest(small, "maybe")


def test_config_fields_validate():
    from types import SimpleNamespace
    from woof.sfire_config import FireRunFields, validate_fire_config
    from woof.checkpoint_identity import CONFIG_DIAGNOSTIC_FIELDS
    defaults = FireRunFields()
    assert defaults.fire_nest_check == "warn" and defaults.fire_nest_check_wind == 0.0
    assert {"fire_nest_check", "fire_nest_check_wind"} <= CONFIG_DIAGNOSTIC_FIELDS
    base = dict(vars(defaults), moist=True)
    validate_fire_config(SimpleNamespace(**base))
    with pytest.raises(ValueError, match="fire_nest_check must be one of"):
        validate_fire_config(SimpleNamespace(**dict(base, fire_nest_check="strict")))
    with pytest.raises(ValueError, match="fire_nest_check_wind"):
        validate_fire_config(SimpleNamespace(**dict(base, fire_nest_check_wind=-1.0)))


# ---------------------------------------------------------------------------
# Fire runs.  requires_gpu tests also run on the host backend
# (WOOF_BACKEND=host), where the device kernels run as host C++.
# ---------------------------------------------------------------------------

def _fire_state(cp, *, guard=8, n=40, x=250.0, radius=20.0):
    from dataclasses import replace
    from woof.core.sfire import FireOptions, FireState, registry_core_options
    from woof.core.sfire_phys import FuelTable
    fine = n + 2
    cat = cp.full((fine, fine), np.float32(3), cp.float32)
    zero = cp.zeros_like(cat)
    options = FireOptions(core=replace(registry_core_options(), boundary_guard=guard))
    return FireState.from_static(cat, zero, zero, zero, 10.0, 10.0, halo=1, options=options,
                                 table=FuelTable(), ignitions=(_line(x, 200.0, radius=radius),),
                                 time_start=0.0)


@requires_gpu
def test_spread_that_dies_mid_run_is_refused_up_front_and_the_bound_holds():
    """A wind-driven fire reaches the east guard band mid-run; the check says so before step 1.

    The same fire, stopped short of the time its bound reaches the band, runs clean.
    """
    import cupy as cp
    from woof.core.sfire_core import FireBoundaryReached
    from woof.sfire_nest_sizing import FireNestTooSmall, check_fire_nest, grid_nest_sizing
    wind, dt = 6.0, 0.5
    state = _fire_state(cp)
    sizing = grid_nest_sizing(state, t_end=120.0, wind=wind)
    assert not sizing.fits and sizing.extra_fine_cells[1] > 0
    with pytest.raises(FireNestTooSmall, match="east"):
        check_fire_nest(sizing, "refuse")
    vx = cp.full(state.shape, np.float32(wind), cp.float32)
    vy = cp.zeros_like(vx)
    steps = 0
    with pytest.raises(FireBoundaryReached):
        while steps * dt < 120.0:
            state.advance(np.float32(dt), vx=vx, vy=vy)
            steps += 1
    assert steps * dt < 120.0   # it died mid-run

    # The largest run length the bound admits: the run must finish without a guard hit.
    fresh = _fire_state(cp)
    gap = 325.0 - (250.0 + 20.0)       # ignition edge to the first east band node, m
    t_ok = 0.9 * gap / sizing.ros_bound_ms
    assert grid_nest_sizing(fresh, t_end=t_ok, wind=wind).fits
    for _ in range(int(t_ok / dt)):
        fresh.advance(np.float32(dt), vx=vx, vy=vy)


def _coupled(cp, **changes):
    from test_restart import _physics_state
    values = dict(nx=24, ny=20, nz=16, dx=90.0, dy=120.0, dt=0.25, run_seconds=60.0,
                  mp_physics=1, cu_physics=0, ra_physics=0, ifire=2, sr_x=2, sr_y=2,
                  fire_fuel_read=0, fire_fuel_cat=1, fire_fmc_read=0, fire_boundary_guard=2,
                  fire_num_ignitions=1, fire_ignition_start_x1=1960.0,
                  fire_ignition_start_y1=1200.0, fire_ignition_radius1=150.0,
                  fire_ignition_ros1=100.0)
    values.update(changes)
    return _physics_state(cp, **values)


@requires_gpu
def test_coupled_run_that_died_mid_run_now_refuses_before_the_first_step():
    """Ignition 200 m from the east edge of a 2.16 km fire nest, 60 s forecast.

    Without the check (``off``, the old behaviour) the run dies with
    FireBoundaryReached a few steps in.  ``refuse`` stops it while the
    physics is built, naming the nest it needs; the default warns there.
    """
    import cupy as cp
    from woof.core.dycore import step
    from woof.core.sfire_core import FireBoundaryReached
    from woof.sfire_nest_sizing import FireNestSizeWarning, FireNestTooSmall

    state, cfg, _ = _coupled(cp, fire_nest_check="off")
    steps = 0
    with pytest.raises(FireBoundaryReached):
        while steps < 40:
            step(state, cfg)
            steps += 1
    assert 0 < steps < 40

    with pytest.raises(FireNestTooSmall, match=r"needs at least \d+ x \d+ .*east"):
        _coupled(cp, fire_nest_check="refuse")
    with pytest.warns(FireNestSizeWarning, match="east"):
        _coupled(cp)


@requires_gpu
def test_coupled_run_that_fits_is_unchanged():
    """A centred fire with a short forecast passes the check, and its words equal the unchecked run."""
    import cupy as cp
    from woof.core.dycore import step
    from woof.sfire_nest_sizing import FireNestSizeWarning
    fits = dict(run_seconds=1.0, fire_ignition_start_x1=1080.0, fire_ignition_radius1=60.0,
                fire_ignition_ros1=20.0)
    runs = {}
    for mode in ("off", "refuse", "warn"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FireNestSizeWarning)
            state, cfg, driver = _coupled(cp, fire_nest_check=mode, **fits)
        assert (driver.fire.nest_sizing is None) == (mode == "off")
        for _ in range(4):
            step(state, cfg)
        runs[mode] = {name: cp.asnumpy(value).tobytes() for name, value in
                      (("u", state.u), ("w", state.w), ("qv", state.qv),
                       ("lfn", driver.fire.grid.data["lfn"]), ("tign", driver.fire.grid.data["tign"]))}
    assert runs["off"] == runs["refuse"] == runs["warn"]
