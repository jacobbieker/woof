"""MAV and WRF V3.5's legacy Fitch on unstructured columns (HEX-WRF-PARITY 6.7).

The WRF-grid kernels (mav_rotor, legacy_drag) and their cells wrappers
(mav_rotor_cells, legacy_drag_cells) share one device body; the wrappers
differ only in where the density is read (and, for legacy, the height
array).  So:

* E1 (word for word): a column whose density word is WRF's ``1/(dx*dx)``
  (``float32(1)/(float32(dx)*float32(dx))``) gets every output word of the
  WRF kernel -- du, dv, the TKE increment and POWER for MAV (every wake
  ensemble), du, dv, QKE and the TKE rate for legacy -- and with unequal
  areas each column is the WRF kernel at its own dx.
* MAV's wake graph is mesh-native: it is built from the turbines' physical
  east/north positions (WRF's own UTM per farm, ``mav_x``/``mav_y``) and the
  earth-relative hub winds, never from i/j, so the same farm on a square
  grid and on a hexagonal lattice of the same cell area has the same
  upstream graph, the same wake-reduced speeds and the same turbine powers
  in uniform flow (E2's structured-equivalent case: equal words).

Synthetic turbine layouts only.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tests.conftest import requires_gpu

F = np.float32


def _profile(nz, ncol, rng, *, uniform=False):
    dz = np.full((nz, ncol), 20.0, F) if uniform else rng.uniform(15.0, 30.0, (nz, ncol)).astype(F)
    zw = np.concatenate([np.zeros((1, ncol), F), np.cumsum(dz, axis=0, dtype=F)]).astype(F)
    if not uniform:
        zw += rng.uniform(0.0, 40.0, ncol).astype(F)
    if uniform:
        z = 0.5 * (zw[:-1] + zw[1:]) - zw[0]
        speed = (8.0 * (np.maximum(z, 1.0) / 100.0) ** 0.14).astype(F)
        u, v = (speed * F(0.94)).astype(F), (speed * F(0.34)).astype(F)
    else:
        u = rng.normal(9.0, 2.0, (nz, ncol)).astype(F)
        v = rng.normal(2.0, 2.0, (nz, ncol)).astype(F)
    dz = (zw[1:] - zw[:-1]).astype(F)
    return u, v, dz, zw


def _curves(nt):
    """Native-style MAV curves: speed, thrust coefficient, power coefficient."""
    speeds = np.arange(3.0, 26.0, 1.0, dtype=F)
    n = speeds.size
    ws = np.zeros((100, nt), F)
    tc = np.zeros((100, nt), F)
    pc = np.zeros((100, nt), F)
    ws[:n] = speeds[:, None]
    tc[:n] = np.clip(0.82 - 0.02 * (speeds - 3.0), 0.1, 0.82)[:, None]
    pc[:n] = np.clip(0.46 - 0.012 * (speeds - 3.0), 0.05, 0.46)[:, None]
    return np.full(nt, n, np.int32), ws, tc, pc


def _farm(nt=8):
    """Two rows of four turbines, 7 D apart along the flow, 4 D across."""
    d = F(126.0)
    xt = np.array([7 * d * (n % 4) for n in range(nt)], F)
    yt = np.array([4 * d * (n // 4) for n in range(nt)], F)
    return xt, yt, np.full(nt, F(110.0)), np.full(nt, d)


def _workspace(shape, col, *, density=None, dx=3000.0, model=2, overlap=4, xt=None, yt=None):
    import cupy as cp
    from woof.core.wind_mav import MavWorkspace

    nt = col.size
    fxt, fyt, hub, diameter = _farm(nt)
    xt = fxt if xt is None else xt
    yt = fyt if yt is None else yt
    nv, ws, tc, pc = _curves(nt)
    area = (F(np.pi) / F(4)) * (diameter * diameter)
    g = lambda a: cp.asarray(np.ascontiguousarray(a))  # noqa: E731
    return MavWorkspace(shape, g(col), g(xt), g(yt), g(hub), g(diameter), g(area), g(nv),
                        g(ws), g(tc), g(pc), g(np.full(nt, F(0.13))), g(np.full(nt, F(0.05))),
                        dx=dx, dt=20.0, correction=0.25, model=model, overlap=overlap,
                        density=density)


def _run_mav(w, u, v, dz, zw, shape):
    import cupy as cp

    nz, ny, nx = shape
    g = lambda a: cp.asarray(np.ascontiguousarray(a).reshape(a.shape[0], ny, nx))  # noqa: E731
    atmosphere = dict(u=g(u), v=g(v), dz=g(dz), z_interface=g(zw))
    du = cp.zeros(shape, cp.float32)
    dv = cp.zeros(shape, cp.float32)
    qke = cp.ones(shape, cp.float32)
    w.apply(atmosphere, cp.ones((ny, nx), cp.float32), cp.ones((ny, nx), cp.float32),
            cp.zeros((ny, nx), cp.float32), du, dv, qke, qke.copy())
    out = {"du": du, "dv": dv, "tke": w.tke_increment, "POWER": w.power,
           "turbine_power": w.turbine_power, "ul": w.ul}
    assert not np.any(cp.asnumpy(w.status)), cp.asnumpy(w.status)
    return {k: cp.asnumpy(val).copy() for k, val in out.items()}


def _words(a):
    return np.ascontiguousarray(a, dtype=F).view(np.uint32)


def _wrf_density(dx):
    return F(1) / (F(dx) * F(dx))


# ---------------------------------------------------------------------------
# MAV


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("model,overlap", [(1, 4), (2, 4), (3, 4), (2, 1), (7, 4)])
def test_mav_cells_is_the_wrf_rotor_word_for_word_at_dx_squared(model, overlap):
    import cupy as cp

    rng = np.random.default_rng(11 + model)
    nz, ny, nx, dx = 30, 6, 7, 3000.0
    shape = (nz, ny, nx)
    col = np.array([2 * nx + 1, 2 * nx + 2, 2 * nx + 2, 2 * nx + 3,
                    3 * nx + 1, 3 * nx + 2, 3 * nx + 4, 3 * nx + 4], np.int32)
    u, v, dz, zw = _profile(nz, ny * nx, rng)
    wrf = _run_mav(_workspace(shape, col, dx=dx, model=model, overlap=overlap), u, v, dz, zw, shape)
    density = cp.full(ny * nx, _wrf_density(dx), cp.float32)
    cells = _run_mav(_workspace(shape, col, density=density, dx=dx, model=model, overlap=overlap),
                     u, v, dz, zw, shape)
    for name in ("du", "dv", "tke", "POWER", "turbine_power", "ul"):
        assert np.array_equal(_words(wrf[name]), _words(cells[name])), name
    assert np.abs(wrf["du"]).max() > 0 and wrf["POWER"].sum() > 0


@requires_gpu
@pytest.mark.gpu
def test_mav_each_column_is_the_wrf_rotor_at_its_own_dx():
    import cupy as cp

    rng = np.random.default_rng(5)
    nz, ncol = 24, 12
    shape = (nz, 1, ncol)
    col = np.array([1, 2, 2, 3, 5, 6, 8, 9], np.int32)
    dxs = rng.uniform(1500.0, 4000.0, ncol)
    u, v, dz, zw = _profile(nz, ncol, rng)
    density = np.array([_wrf_density(d) for d in dxs], F)
    cells = _run_mav(_workspace(shape, col, density=cp.asarray(density)), u, v, dz, zw, shape)
    for c in sorted(set(col.tolist())):
        wrf = _run_mav(_workspace(shape, col, dx=float(dxs[c])), u, v, dz, zw, shape)
        for name in ("du", "dv", "tke"):
            assert np.array_equal(_words(wrf[name][:, 0, c]), _words(cells[name][:, 0, c])), (name, c)
        assert _words(wrf["POWER"][0, c]) == _words(cells["POWER"][0, c])
    # the wake graph never reads the column's area: the arm speeds agree everywhere
    assert np.array_equal(_words(cells["ul"]), _words(wrf["ul"]))


def _hex_centres(n, dx, lat0=56.0, lon0=4.0):
    lats, lons = [], []
    for j in range(n):
        for i in range(n):
            y = j * dx * math.sqrt(3) / 2
            x = (i + 0.5 * (j % 2)) * dx
            lats.append(lat0 + y / 111195.0)
            lons.append(lon0 + x / (111195.0 * math.cos(math.radians(lat0))))
    return np.array(lats), np.array(lons)


@requires_gpu
@pytest.mark.gpu
def test_mav_farm_power_is_mesh_independent_in_uniform_flow():
    """E2's structured-equivalent case: the same farm on a square grid
    (dx = 2 km) and on a hexagonal lattice of the same cell area.  The wake
    graph is built from physical positions, so the upstream sets, the
    wake-reduced speeds and every turbine's power are equal words; only the
    column each POWER lands in is the mesh's."""
    import cupy as cp

    rng = np.random.default_rng(3)
    nz, dx = 28, 2000.0
    sq_shape = (nz, 5, 5)
    sq_col = np.array([6, 6, 7, 7, 11, 11, 12, 12], np.int32)
    u, v, dz, zw = _profile(nz, 25, rng, uniform=True)
    square = _run_mav(_workspace(sq_shape, sq_col, dx=dx), u, v, dz, zw, sq_shape)
    side = math.sqrt(2.0 / math.sqrt(3.0)) * dx             # same area dx*dx
    lat, lon = _hex_centres(5, side)
    from woof.windfarm.cells import CellPlacement, nearest_cells
    placement = CellPlacement(latitude_deg=lat, longitude_deg=lon,
                              area_m2=np.full(lat.size, dx * dx), interior=np.ones(lat.size, bool))
    xt, yt, _, _ = _farm(8)
    tlat = lat[12] + yt / 111195.0
    tlon = lon[12] + xt / (111195.0 * math.cos(math.radians(lat[12])))
    hex_col, _ = nearest_cells(placement, tlat, tlon)
    from woof.core.windfarm_fitch import cell_wfdensity
    hx_shape = (nz, 1, lat.size)
    u2, v2, dz2, zw2 = _profile(nz, lat.size, rng, uniform=True)
    hexagon = _run_mav(_workspace(hx_shape, hex_col.astype(np.int32),
                                  density=cp.asarray(cell_wfdensity(placement.area_m2))),
                       u2, v2, dz2, zw2, hx_shape)
    assert np.array_equal(_words(square["ul"]), _words(hexagon["ul"]))
    assert np.array_equal(_words(square["turbine_power"]), _words(hexagon["turbine_power"]))
    assert square["POWER"].sum(dtype=np.float64) == pytest.approx(
        hexagon["POWER"].sum(dtype=np.float64), rel=1e-6)
    # the wake is real: the wind blows 20 degrees north of east, so the
    # second row (4 D to the north) sits in the first row's wakes
    power = square["turbine_power"]
    assert power[0] == power[3] and power[5:].max() < power[0], power


@requires_gpu
@pytest.mark.gpu
def test_mav_cells_refuses_xy_coordinates_and_outside_turbines():
    from types import SimpleNamespace

    from woof.core.wind_mav import cell_columns
    from woof.windfarm.cells import CellPlacement, CellPlacementRefused

    lat, lon = _hex_centres(4, 3000.0)
    placement = CellPlacement(latitude_deg=lat, longitude_deg=lon, area_m2=np.full(lat.size, 9e6),
                              interior=np.ones(lat.size, bool))
    rows = [dict(id="a", latitude=float(lat[5]), longitude=float(lon[5]))]
    with pytest.raises(ValueError, match="windfarm_ij = 2"):
        cell_columns(SimpleNamespace(windfarm_ij=1), placement, rows, (10, 1, lat.size))
    col, density = cell_columns(SimpleNamespace(windfarm_ij=2), placement, rows, (10, 1, lat.size))
    assert int(col[0]) == 5 and float(density[5]) == float(F(1) / F(9e6))
    with pytest.raises(CellPlacementRefused, match="outside this mesh"):
        cell_columns(SimpleNamespace(windfarm_ij=2), placement,
                     [dict(id="far", latitude=10.0, longitude=10.0)], (10, 1, lat.size))


# ---------------------------------------------------------------------------
# legacy (WRF V3.5)


def _legacy(shape, col, u, v, dz, heights, *, dx=None, density=None, dt=20.0):
    import cupy as cp
    from woof.core.kernels import get_kernel

    nz, ny, nx = shape
    nc = ny * nx
    params = np.array([[100.0, 80.0, 0.158, 2.0, 4.0, 27.0]] * col.size, F)
    members = np.argsort(col, kind="stable").astype(np.int32)
    counts = np.bincount(col, minlength=nc)
    ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    active = np.flatnonzero(counts).astype(np.int32)
    g = lambda a: cp.asarray(np.ascontiguousarray(a))  # noqa: E731
    du, dv = cp.zeros((nz, nc), cp.float32), cp.zeros((nz, nc), cp.float32)
    qke = cp.full((nz, nc), 0.5, cp.float32)
    qadv, rate, inc = cp.zeros_like(qke), cp.zeros_like(qke), cp.zeros_like(qke)
    block = (max(32, 1 << (nz - 1).bit_length()),)
    prefix = (g(active), g(ptr), g(members), g(params), g(u), g(v), g(dz), g(heights),
              du, dv, qke, qadv, rate, inc, np.int32(nc), np.int32(nz))
    if density is None:
        get_kernel("wind_legacy", "legacy_drag")((active.size,), block,
            prefix + (F(dx), F(dt), F(1.0), np.int32(1)))
    else:
        get_kernel("wind_legacy", "legacy_drag_cells")((active.size,), block,
            prefix + (g(density), F(dt), np.int32(1)))
    return {k: cp.asnumpy(a) for k, a in dict(du=du, dv=dv, qke=qke, rate=rate, qadv=qadv).items()}


@requires_gpu
@pytest.mark.gpu
def test_legacy_cells_is_the_wrf_drag_word_for_word():
    """PHB/9.81 (WRF) and the heights the cells wrapper reads over 1 are the
    same words when the heights ARE PHB/9.81; the density at dx*dx is WRF's
    td_turbpercell/(dx*dx); then every output word agrees, and with unequal
    areas each column is the WRF kernel at its own dx."""
    rng = np.random.default_rng(9)
    nz, ncol, dx = 30, 10, 3000.0
    shape = (nz, 1, ncol)
    col = np.array([1, 1, 4, 6, 6, 6], np.int32)
    u, v, dz, zw = _profile(nz, ncol, rng)
    phb = (zw * F(9.81)).astype(F)
    heights = (phb / F(9.81)).astype(F)
    wrf = _legacy(shape, col, u, v, dz, phb, dx=dx)
    cells = _legacy(shape, col, u, v, dz, heights, density=np.full(ncol, _wrf_density(dx), F))
    for name in wrf:
        assert np.array_equal(_words(wrf[name]), _words(cells[name])), name
    assert np.abs(wrf["du"]).max() > 0
    dxs = rng.uniform(1500.0, 4500.0, ncol)
    cells = _legacy(shape, col, u, v, dz, heights,
                    density=np.array([_wrf_density(d) for d in dxs], F))
    for c in sorted(set(col.tolist())):
        wrf = _legacy(shape, col, u, v, dz, phb, dx=float(dxs[c]))
        for name in wrf:
            assert np.array_equal(_words(wrf[name][:, c]), _words(cells[name][:, c])), (name, c)


@requires_gpu
@pytest.mark.gpu
def test_legacy_cells_refuses_the_ideal_farm(tmp_path):
    from types import SimpleNamespace

    from woof.core.wind_legacy import LegacyFarm
    from woof.windfarm.cells import CellPlacement

    lat, lon = _hex_centres(3, 3000.0)
    placement = CellPlacement(latitude_deg=lat, longitude_deg=lon, area_m2=np.full(lat.size, 9e6),
                              interior=np.ones(lat.size, bool))
    cfg = SimpleNamespace(windturbines_spec="ideal", dx=3000.0, dt=20.0, bl_mynn_tkeadvect=True,
                          grid_id=1)
    with pytest.raises(ValueError, match="no i/j"):
        LegacyFarm(cfg, (20, 1, lat.size), placement=placement)


# ---------------------------------------------------------------------------
# the generic column seam (E1 end to end): MAV and the legacy scheme reach
# the MYNN rates only in the turbines' columns


def _seam_case(tmp_path, scheme):
    import shutil
    from pathlib import Path

    from tests import mpas_column_physics_cases as cases
    from tests.test_hex_windfarm import _lattice
    from woof.core import mpas_column_suite as suite

    ncol = 9
    lat, lon = _lattice(3, 3000.0)
    physics = dict(cases.selections()["pbl.mynn"])
    if scheme == "mav":
        table = Path(__file__).resolve().parents[1] / "tools/wind_mav_wrf471_oracle/wind-turbine-1.tbl"
        shutil.copyfile(table, tmp_path / "wind-turbine-1.tbl")
        path = tmp_path / "windturbines.txt"
        path.write_text("".join(f"{lat[c]:.6f} {lon[c]:.6f} 1 1\n" for c in (2, 4, 4)))
        physics.update(wind_farm_scheme="mav", wind_farm_table=str(path), windfarm_ij=2,
                       windfarm_tke_factor=0.25)
    elif scheme == "fitch_legacy":
        path = tmp_path / "windspec.txt"
        path.write_text("".join(f"1 {lat[c]:.6f} {lon[c]:.6f} 100.0 120.0 0.158 3.0 4.0 25.0\n"
                                for c in (2, 4, 4)))
        physics.update(windturbines_spec=str(path))
    plan = suite.column_physics_plan(
        physics, n_levels=cases.NZ, dt=cases.DT, radiation_seconds=120.0,
        surface_pbl_seconds=cases.DT)
    rng = np.random.default_rng(2)
    seam = suite.run_mpas_column_physics(
        physics=physics, n_levels=cases.NZ, n_columns=ncol, dt=cases.DT,
        radiation_seconds=120.0, surface_pbl_seconds=cases.DT,
        start_time=cases.START, latitude_deg=lat, longitude_deg=lon,
        terrain_height_m=rng.uniform(0.0, 50.0, ncol).astype(F),
        z_interface_nominal_m=np.linspace(0.0, cases.ZTOP, cases.NZ + 1),
        p_top_pa=cases.P_TOP, dx_m=3000.0, cell_area_m2=np.linspace(7.0e6, 8.5e6, ncol),
        surface=cases.surface(plan, ncol), statics=cases.statics(plan, ncol))
    return seam


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("scheme", ["mav", "fitch_legacy"])
def test_the_seam_drags_only_the_turbine_columns(tmp_path, scheme):
    import cupy as cp
    from tests.test_hex_windfarm import _phase1

    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()
    off = _seam_case(tmp_path / "off", None)
    on = _seam_case(tmp_path / "on", scheme)
    assert on.windfarm_placement is not None and off.windfarm_placement is None
    r_off, _ = _phase1(off)
    r_on, _ = _phase1(on)
    du = cp.asnumpy(r_on.du - r_off.du).reshape(-1, 9)
    dv = cp.asnumpy(r_on.dv - r_off.dv).reshape(-1, 9)
    touched = np.flatnonzero(np.any((du != 0) | (dv != 0), axis=0))
    assert set(touched) == {2, 4}, touched
    if scheme == "fitch_legacy":
        # WRF V3.5's windturbines_spec writes no POWER; its TKE source is
        # the turbines' own diagnostic.
        assert "power" not in on._driver.fields
        source = cp.asnumpy(on._driver.wind_farm.tke_rate).reshape(-1, 9)
        assert set(np.flatnonzero(np.any(source != 0, axis=0))) == {2, 4}
        return
    power = cp.asnumpy(on._driver.fields["power"]).reshape(-1)
    assert power[2] > 0 and power[4] > power[2] and power[[0, 1, 3, 5, 6, 7, 8]].sum() == 0


@pytest.mark.parametrize("scheme", ["mav", "fitch_legacy"])
def test_the_hex_keys_reach_the_generic_seam(tmp_path, scheme):
    """``woof hex --physics`` carries MAV's and the legacy scheme's keys to
    the engine seam, which places them on the mesh's columns."""
    import shutil
    from pathlib import Path

    from woof.hex.physics_suites import parse_override, resolve_physics
    from woof.hex.wind_farm import cell_wind_farm_physics

    if scheme == "mav":
        table = Path(__file__).resolve().parents[1] / "tools/wind_mav_wrf471_oracle/wind-turbine-1.tbl"
        shutil.copyfile(table, tmp_path / "wind-turbine-1.tbl")
        (tmp_path / "windturbines.txt").write_text("54.0 3.0 1 1\n54.01 3.0 1 1\n")
        tokens = ("wind_farm_scheme=mav", f"wind_farm_table={tmp_path / 'windturbines.txt'}",
                  "windfarm_ij=2", "windfarm_wake_model=2", "windfarm_overlap_method=4")
    else:
        (tmp_path / "windspec.txt").write_text("1 54.0 3.0 100.0 120.0 0.158 3.0 4.0 25.0\n")
        tokens = (f"windturbines_spec={tmp_path / 'windspec.txt'}",)
    resolved = resolve_physics("rrfs_v2_dev", dict(parse_override(t) for t in tokens))
    assert resolved.seam == "engine"
    engine = dict(resolved.engine_physics)
    assert engine["bl_pbl_physics"] == 5
    assert cell_wind_farm_physics(engine) == scheme


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("scheme", ["mav", "fitch_legacy"])
def test_the_seam_restart_carries_the_turbine_state(tmp_path, scheme):
    """A seam restored from another's export_state continues word for word,
    turbine diagnostics included (woof.io.restart's driver manifest carries
    the scheme's fields on the mesh as on a WRF grid)."""
    import cupy as cp
    from tests import mpas_column_physics_cases as cases

    seam = _seam_case(tmp_path, scheme)
    cases.run(cp, seam, 2, ncol=9)
    payload = seam.export_state()
    resumed = _seam_case(tmp_path, scheme)
    resumed.restore_state(payload)
    went = cases.run(cp, seam, 2, ncol=9)
    came = cases.run(cp, resumed, 2, ncol=9)
    for a, b in zip(went, came):
        for name in ("du", "dv", "dtheta", "theta"):
            assert np.array_equal(_words(a[name]), _words(b[name])), name
    for name, value in seam._driver.wind_farm.history_fields().items():
        assert np.array_equal(cp.asnumpy(value).view(np.uint32),
                              cp.asnumpy(resumed._driver.wind_farm.history_fields()[name]).view(np.uint32)), name


@requires_gpu
@pytest.mark.gpu
def test_mav_accumulate_keeps_every_level_word_on_every_launch():
    """mav_accumulate's default (fast) arm reduces the level sums and the
    column power through shared memory.  They shared one array, and warps
    1-3 wrote their column power over partials[1..3] while thread 0 was still
    reading the level sums: dv and the TKE increment lost warp 0's words on
    some launches (the hex seam restart test failed 2 of ~5 cold Metal runs).
    Exact power-of-two rotor words make every reduction order give the same
    sum, so every launch must give the same words."""
    import cupy as cp
    from woof.core.kernels import get_kernel
    from woof.wrf_exact import ENABLED

    nz, nc, nt, models = 6, 2, 3, 2
    arms = 7 * models
    cols = cp.asarray([0, 1], cp.int32)
    ptr = cp.asarray([0, 1, 3], cp.int32)
    ids = cp.asarray([0, 1, 2], cp.int32)
    rotor = np.empty((arms, nt, nz, 3), F)
    rotor[..., 0], rotor[..., 1], rotor[..., 2] = F(-0.25), F(-0.5), F(0.125)
    rotor = cp.asarray(rotor)
    powers = cp.zeros((2, arms, nt), cp.float32)
    ul = cp.ones((arms, nt), cp.float32)
    ui = cp.ones((arms, nt), cp.float32)
    weights = cp.full(arms, 1.0 / 7.0, cp.float32)
    hub = cp.zeros((nt, 10), cp.float32)
    turbine = cp.zeros(nt, cp.float32)
    power = cp.zeros(nc, cp.float32)
    qke = cp.zeros((nz, nc), cp.float32)
    block = max(32, 1 << (nz - 1).bit_length()) if ENABLED else 128
    grid = (nc,) if ENABLED else (nc, nz)
    dt = F(2.0)
    per_turbine = arms / models
    count = np.array([1, 2], F)
    want_du = np.broadcast_to(F(-0.25) * F(per_turbine) * count, (nz, nc)).astype(F)
    want_dv = np.broadcast_to(F(-0.5) * F(per_turbine) * count, (nz, nc)).astype(F)
    want_tk = np.broadcast_to(F(0.125) * F(per_turbine) * count, (nz, nc)).astype(F)
    kernel = get_kernel("wind_mav", "mav_accumulate")
    for launch in range(300):
        du = cp.zeros((nz, nc), cp.float32)
        dv = cp.zeros((nz, nc), cp.float32)
        tke = cp.zeros((nz, nc), cp.float32)
        increment = cp.zeros((nz, nc), cp.float32)
        kernel(grid, (block,),
               (cols, ptr, ids, rotor, powers, du, dv, qke, qke, tke, increment, power, turbine,
                ul, ui, weights, hub, np.int32(nc), np.int32(nz), np.int32(nt), np.int32(arms),
                np.int32(models), np.int32(0), dt))
        assert np.array_equal(cp.asnumpy(du), want_du), launch
        assert np.array_equal(cp.asnumpy(dv), want_dv), launch
        assert np.array_equal(cp.asnumpy(increment), want_tk), launch
