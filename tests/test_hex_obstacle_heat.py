"""obstacle_heat_opt = 1 on the hex mesh (woof.hex.obstacles HEAT).

Host: the settings take the WRF route's refusals, the door's flags, and the
heated faces of a solid column (facades across its edges, the roof above).
Device: ``obstacle_heat_mesh`` gives each face the word the WRF route's
oracle-graded flux laws give the same inputs (``heat_flux_probe``), the
tendency is a float32 replay of the kernel's order, the air gains what the
surfaces give up, and off / all-surfaces-cold runs step to the words of the
run without heat, in child processes under each numerics mode.  With a qv
row the kernel divides theta_m by (1 + Rv/Rd qv) and scales the tendency by
it (a moist float32 replay).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _numerics_child  # noqa: E402

WALL_K = 310.0
ROOF_K = 305.0


def _heat_settings(**kw):
    from woof.hex.obstacles import ObstacleSettings

    values = dict(obstacle_heat_opt=1, obstacle_wall_temperature=WALL_K,
                  obstacle_roof_temperature=ROOF_K)
    values.update(kw)
    return ObstacleSettings(**values)


def _host(mesh, nz=10, ztop=50.0):
    from woof.hex.obstacles import HostMesh

    a = mesh.arrays
    nc = int(np.asarray(a["areaCell"]).size)
    z_w = np.repeat(np.linspace(0.0, ztop, nz + 1)[:, None], nc, axis=1)
    return HostMesh(
        cells_on_edge=np.asarray(a["cellsOnEdge"], np.int64),
        edges_on_cell=np.asarray(a["edgesOnCell"], np.int64),
        n_edges_on_cell=np.asarray(a["nEdgesOnCell"], np.int64),
        dc_edge=np.asarray(a["dcEdge"], np.float64), dv_edge=np.asarray(a["dvEdge"], np.float64),
        area_cell=np.asarray(a["areaCell"], np.float64), angle_edge=np.asarray(a["angleEdge"], np.float64),
        z_w=z_w, valid_cell=np.ones(nc, bool))


def _column(mesh, cell, height):
    """A product with one solid column of ``height`` metres at ``cell``."""
    from woof.verify.cases import hex_obstacles as case

    morph = case.canyon_morphology(mesh, lat_extent=-1.0)
    morph.lambda_p[0, cell] = morph.lambda_b[0, cell] = 1.0
    morph.mean_height[0, cell] = height
    morph.bldg_hist[0, 0, cell] = 1.0
    morph.bldg_hbin[0, 0, cell] = height
    return morph


# --------------------------------------------------------------------------- host

def test_settings_take_the_wrf_routes_refusals():
    from woof.hex.obstacles import HEAT_KEYS, ObstacleSettings

    off = ObstacleSettings()
    assert not set(HEAT_KEYS) & set(off.as_dict())      # off: the keys it always had
    on = _heat_settings().as_dict()
    assert on["obstacle_heat_opt"] == 1 and on["obstacle_wall_temperature"] == WALL_K
    with pytest.raises(ValueError, match="obstacle_heat_opt = 0"):
        ObstacleSettings(obstacle_wall_temperature=300.0)
    with pytest.raises(ValueError, match="needs obstacle_roof_temperature"):
        _heat_settings(obstacle_roof_temperature=0.0)
    with pytest.raises(ValueError, match="needs obstacle_wall_temperature"):
        _heat_settings(obstacle_wall_temperature=500.0)
    with pytest.raises(ValueError, match="must be 0"):
        _heat_settings(obstacle_heat_opt=2)


def _args(**kw):
    values = dict(obstacle_opt=None, obstacle_file=None)
    values.update(kw)
    return SimpleNamespace(**values)


def test_the_door_carries_the_heat_flags(tmp_path):
    from woof.hex import forecast_door as door

    product = tmp_path / "buildings.nc"
    product.write_bytes(b"x")
    with pytest.raises(Exception, match="--obstacle-heat-opt"):
        door._resolve_obstacles(_args(obstacle_heat_opt=1))
    with pytest.raises(Exception, match="--obstacle-wall-temperature"):
        door._resolve_obstacles(_args(obstacle_wall_temperature=300.0))
    with pytest.raises(Exception, match="needs obstacle_wall_temperature"):
        door._resolve_obstacles(_args(obstacle_opt=1, obstacle_file=product, obstacle_heat_opt=1))
    got = door._resolve_obstacles(_args(obstacle_opt=1, obstacle_file=product, obstacle_heat_opt=1,
                                        obstacle_wall_temperature=WALL_K, obstacle_roof_temperature=ROOF_K))
    assert got["obstacle_heat_opt"] == 1 and got["obstacle_roof_temperature"] == ROOF_K
    plain = door._resolve_obstacles(_args(obstacle_opt=1, obstacle_file=product))
    assert "obstacle_heat_opt" not in plain
    parser = argparse.ArgumentParser()
    door.add_forecast_arguments(parser)
    parsed = parser.parse_args(["--obstacle-heat-opt", "1", "--obstacle-wall-temperature", "301",
                                "--obstacle-roof-temperature", "302"])
    assert (parsed.obstacle_heat_opt, parsed.obstacle_wall_temperature,
            parsed.obstacle_roof_temperature) == (1, 301.0, 302.0)


def test_a_solid_column_heats_its_neighbours_facades_and_its_roof():
    from woof.hex.obstacles import build_heat_cells
    from woof.verify.cases import hex_obstacles as case

    mesh = case.sphere_mesh(2, 1.0)
    host = _host(mesh)
    cell = 7
    heat = build_heat_cells(host, _column(mesh, cell, 20.0), _heat_settings())
    a = mesh.arrays
    nc = int(np.asarray(a["areaCell"]).size)
    neighbours = int(np.asarray(a["nEdgesOnCell"])[cell])
    k, c = np.divmod(heat.cell.astype(np.int64), nc)
    # 20 m in 5 m layers: four solid layers, each walling every neighbour; one roof above.
    assert heat.receipt["facade_faces"] == 4 * neighbours and heat.receipt["roof_faces"] == 1
    assert heat.cell.size == 4 * neighbours + 1
    roof = np.flatnonzero(heat.ts[:, -1] > 0)
    assert roof.size == 1 and k[roof[0]] == 4 and c[roof[0]] == cell
    assert heat.aov[roof[0], -1] == np.float32(1.0 / 5.0)
    walls = heat.ts[:, :-1] > 0
    assert set(np.unique(heat.ts[:, :-1][walls])) == {np.float32(WALL_K)}
    assert walls.sum(axis=1)[c != cell].tolist() == [1] * (4 * neighbours)
    # A facade's area over its cell's volume is dvEdge / areaCell.
    eoc = np.asarray(a["edgesOnCell"], np.int64)
    rows, slots = np.nonzero(walls)
    expect = (np.asarray(a["dvEdge"], np.float64)[eoc[c[rows], slots]]
              / np.asarray(a["areaCell"], np.float64)[c[rows]]).astype(np.float32)
    np.testing.assert_array_equal(heat.aov[rows, slots], expect)
    # No building: no heated cell.
    empty = build_heat_cells(host, case.canyon_morphology(mesh, lat_extent=-1.0), _heat_settings())
    assert empty.cell.size == 0


@pytest.mark.parametrize("wall,first", [("leeward", True), ("windward", False)])
def test_heat_walls_holds_the_named_wall_and_no_other(wall, first):
    """The wind blows east: the leeward wall is the street's upstream (west) one, the windward wall its
    downstream (east) one.  Every face held lies on that side, and together they present the whole wall to
    the wind (the zigzag of the mesh's edges makes their own area larger, by up to a third)."""
    from woof.hex.obstacles import build_heat_cells
    from woof.verify.cases import hex_obstacles as case

    mesh = case.sphere_mesh(4, 1.0)
    a = mesh.arrays
    host = _host(mesh)
    cells = build_heat_cells(host, case.canyon_morphology(mesh, lat_extent=88.0), _heat_settings())
    nlev, nc = host.z_w.shape[0] - 1, host.n_cells
    c = cells.cell.astype(np.int64) % nc
    max_edges = cells.ts.shape[1] - 1
    air = np.full(nlev * nc, 300.0)
    fake = SimpleNamespace(
        cp=SimpleNamespace(asnumpy=np.asarray, asarray=np.asarray, zeros=np.zeros, float32=np.float32),
        atmosphere=SimpleNamespace(saved=SimpleNamespace(theta_m=air, exner=np.ones_like(air))),
        obstacles=SimpleNamespace(heat=SimpleNamespace(cell=cells.cell, ts=cells.ts),
                                  shape=(nlev, host.n_edges, nc, max_edges), edges_on_cell=host.edges_on_cell))
    case.heat_walls(fake, mesh, wall, 10.0)
    ts = fake.obstacles.heat.ts
    assert not ts[:, -1].any()                                   # no roof
    rows, slots = np.nonzero(ts > 0)
    assert set(np.unique(ts[rows, slots])) == {np.float32(310.0)}
    radius = case.mesh_radius(mesh)
    x = np.mod(np.asarray(a["lonCell"], np.float64) * radius, 2 * case.H)[c[rows]]
    band = np.abs(np.asarray(a["latCell"], np.float64)[c[rows]]) < np.radians(20)
    assert ((x < 0.5 * case.H) if first else ((x > 0.5 * case.H) & (x < case.H)))[band].all()
    edge = np.asarray(a["edgesOnCell"], np.int64)[c[rows], slots]
    normal, east, _ = case.edge_frames(mesh)
    lat = np.asarray(a["latEdge"], np.float64)[edge]
    layer = cells.cell[rows] < nc                                # one layer's faces
    near = layer & (np.abs(lat) < np.radians(20))
    length = np.asarray(a["dvEdge"], np.float64)[edge]
    facing = length * np.abs(np.sum(normal * east, 1))[edge]
    smooth = 6 * 2 * np.radians(20) * radius                     # six bars, 40 degrees of latitude
    assert facing[near].sum() / smooth == pytest.approx(1.0, abs=0.03)
    assert 1.2 < length[near].sum() / smooth < 1.4


def test_the_canyons_neutral_start_is_neutral_and_the_isothermal_one_is_not():
    from woof.verify.cases import hex_obstacles as case

    mesh = case.sphere_mesh(2, 1.0)
    for name, rise in (("neutral", 0.0), ("isothermal", 0.98)):
        got = case._case_state(mesh, 40, 100.0, name)
        theta = got.state.rho_theta / got.state.rho
        assert np.ptp(theta, axis=1).max() < 1e-9
        assert (theta[-1, 0] - theta[0, 0]) == pytest.approx(rise * 0.975, abs=0.02)
        # the reference column is the state's own, and hydrostatic: dp/dz = -rho g
        ref, z = got.reference, np.asarray(got.vertical_grid.zgrid, np.float64)
        np.testing.assert_array_equal(ref.rho_theta_base, got.state.rho_theta)
        mid = 0.5 * (z[:-1] + z[1:])[:, 0]
        rho = (ref.rho_base * got.vertical_grid.zz)[:, 0]
        slope = np.diff(ref.pressure_base[:, 0]) / np.diff(mid)
        np.testing.assert_allclose(slope, -9.80616 * 0.5 * (rho[1:] + rho[:-1]), rtol=1e-6)
    with pytest.raises(ValueError, match="stratification"):
        case._case_state(mesh, 4, 100.0, "stable")


def test_a_vortex_centred_at_the_roof_is_reported():
    """Reverse flow at every level below the roof is one vortex centred in the roof layer, not none."""
    from woof.verify.cases.hex_obstacles import H, vortex

    z_w = np.linspace(0.0, 5 * H, 41)
    z = 0.5 * (z_w[1:] + z_w[:-1])
    section = np.where(z < H, -0.5, 5.0)[:, None] * np.array([0.2, 1.0, 0.2]) / 1.0
    section[z > H] = 5.0
    x, height, psi, ref = vortex(section, z_w, H)
    assert ref == 5.0 and x == 0.5 and height == pytest.approx(z[z < H][-1] / H)
    assert psi == pytest.approx(0.5 / 5.0)
    assert vortex(np.abs(section), z_w, H)[:3] == (None, None, None)


def test_street_circulation_counts_the_vortex_and_not_an_axial_inflow():
    """A plane vortex, up the leeward wall and down the windward one, has positive circulation and no net
    upflow; air entering along the street and rising everywhere has upflow and no circulation, though the
    streamfunction of the cross wind alone cannot tell the two apart."""
    from woof.verify.cases.obstacle_canyon import street_circulation

    z_w = np.linspace(0.0, 100.0, 41)
    z = 0.5 * (z_w[1:] + z_w[:-1])
    x = (np.arange(8) + 0.5) * 2.5
    u = np.repeat(0.1 * (z - 10.0)[:, None], 8, axis=1)
    w = np.repeat(-0.1 * (x - 10.0)[None], 41, axis=0)
    turning, up = street_circulation(u, w, z_w, 20.0, 20.0, 5.0)
    # solid-body rotation at 0.1 1/s: twice that times the loop's area, 17.5 m square
    assert turning == pytest.approx(0.2 * 17.5 ** 2 / 100.0) and up == pytest.approx(0.0, abs=1e-12)
    assert street_circulation(-u, -w, z_w, 20.0, 20.0, 5.0)[0] == pytest.approx(-turning)
    rising, up = street_circulation(np.zeros_like(u), np.full_like(w, 0.5), z_w, 20.0, 20.0, 5.0)
    assert rising == 0.0 and up == pytest.approx(0.1)


def test_the_wrf_canyon_is_four_rows_unless_asked():
    from woof.verify.cases import obstacle_canyon as case

    assert case.default_config().ny == 4
    assert case.default_config(rows=20).ny == 20


def test_the_held_street_loses_the_wind_along_it_and_keeps_the_wind_across_it():
    from woof.verify.cases import hex_obstacles as case

    mesh = case.sphere_mesh(4, 1.0)
    normal, east, north = case.edge_frames(mesh)
    a = mesh.arrays
    coe = np.asarray(a["cellsOnEdge"], np.int64)
    nc = int(np.asarray(a["areaCell"]).size)
    band = np.abs(np.degrees(np.asarray(a["latEdge"], np.float64))) < 45
    across, along = np.sum(normal * east, 1), np.sum(normal * north, 1)
    drive = object.__new__(case.Drive)
    drive.cp, drive.c0, drive.c1 = np, coe[:, 0], coe[:, 1]
    drive.enable_axial_hold(mesh, dict(normal=normal, east=east), dt=0.1)
    keep = np.exp(-0.1 / case.AXIAL_TAU_S)
    rho = np.random.default_rng(1).uniform(0.5, 1.5, (1, nc)).astype(np.float32)
    rho_edge = 0.5 * (rho[:, drive.c0] + rho[:, drive.c1])
    for start, end in ((across, across), (along, keep * along)):
        u = start[None].astype(np.float32)
        state = SimpleNamespace(rho=rho, rho_u=rho_edge * u)
        drive.stop_axial(SimpleNamespace(atmosphere=SimpleNamespace(
            saved=SimpleNamespace(normal_velocity=u), state=state)))
        np.testing.assert_allclose(u[0][band], end[band], atol=2e-3)
        np.testing.assert_allclose(state.rho_u, rho_edge * u, atol=1e-6)


def test_the_qv_row_follows_moist_physics_on_a_dycore_only_config():
    """A moist dycore-only run (the regional runtime's one-species block) divides theta_m by its qv, row 0."""
    from woof.hex.obstacles import _qv_index

    assert _qv_index(SimpleNamespace(config=SimpleNamespace(config_moist_physics=True))) == 0
    assert _qv_index(SimpleNamespace(config=SimpleNamespace(config_moist_physics=False))) == -1
    assert _qv_index(SimpleNamespace(config=SimpleNamespace())) == -1

# --------------------------------------------------------------------------- device

def _cp():
    return pytest.importorskip("cupy")


def _driver(heat=True, morph="column"):
    from woof.hex import obstacles
    from woof.verify.cases import hex_obstacles as case

    mesh, driver, _ = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)
    product = (case.canyon_morphology(mesh, lat_extent=-1.0) if morph == "empty"
               else _column(mesh, 7, 20.0))
    settings = _heat_settings() if heat else obstacles.ObstacleSettings()
    receipt = obstacles.attach(driver, settings, product)
    return mesh, driver, receipt


def test_the_mesh_kernel_matches_the_flux_laws_and_a_float32_replay():
    cp = _cp()
    from woof.core.obstacles import heat_flux_probe

    f32 = np.float32
    mesh, driver, receipt = _driver()
    obs = driver.obstacles
    heat = obs.heat
    assert heat is not None and heat.qv_index == -1 and receipt["heat"]["heated_cells"] == heat.count
    # A non-trivial wind: a few steps of the case's flow past the column.
    for _ in range(3):
        driver.atmosphere = driver.step_device().atmosphere
    atm = driver.atmosphere
    state, diag, zz = atm.state, atm.saved, atm.vertical.zz
    heat.flux_out = cp.zeros((heat.count, heat.nslot), cp.float32)
    tend = cp.zeros_like(state.rho_theta)
    dt = 0.2
    obs.apply_heat(tend, state, diag, zz, dt=dt)
    nlev, ne, nc, max_edges = obs.shape
    get = lambda x: cp.asnumpy(x)
    cell = get(heat.cell).astype(np.int64)
    k, c = np.divmod(cell, nc)
    ts, aov, dz = get(heat.ts), get(heat.aov), get(heat.dz)
    u = get(diag.normal_velocity).reshape(nlev, ne)
    eoc, neoc, wt = get(obs.edges_on_cell), get(obs.n_edges_on_cell), get(obs.ke_weight)
    vsq = np.zeros(cell.size, f32)
    for s in range(max_edges):
        live = s < neoc[c]
        ue = u[k, eoc[c, s]]
        vsq = np.where(live, (vsq + (wt[c, s] * (ue * ue).astype(f32)).astype(f32)).astype(f32), vsq)
    speed = np.sqrt(vsq).astype(f32)
    theta = get(diag.theta_m).ravel()[cell].astype(f32)
    da = (get(state.rho).ravel()[cell] * get(zz).ravel()[cell]).astype(f32)
    exner = get(diag.exner).ravel()[cell].astype(f32)
    rows, slots = np.nonzero(ts > 0)
    kind = (slots == max_edges).astype(np.int32)
    expect_flux = np.zeros_like(ts)
    expect_flux[rows, slots] = heat_flux_probe(
        kind, dz[rows], np.full(rows.size, heat.z0, f32), speed[rows], np.zeros(rows.size, f32),
        theta[rows], (ts[rows, slots] / exner[rows]).astype(f32), da[rows], np.full(rows.size, dt, f32))
    flux = get(heat.flux_out)
    np.testing.assert_array_equal(flux, expect_flux)
    # Facades and roof warmer than the air: heat flows into the air.
    assert (flux[rows, slots] < 0).all()
    from woof.hex.cuda_gwdo_v841 import CP_F32
    total = np.zeros(cell.size, f32)
    for s in range(heat.nslot):
        on = ts[:, s] > 0
        total = np.where(on, (total + (flux[:, s] * aov[:, s]).astype(f32)).astype(f32), total)
    zzc = get(zz).ravel()[cell].astype(f32)
    rate = (total / (zzc * CP_F32).astype(f32)).astype(f32)
    expect = np.zeros(nlev * nc, f32)
    expect[cell] = (f32(0.0) - rate).astype(f32)
    np.testing.assert_array_equal(get(tend).ravel(), expect)
    # The air gains what the surfaces give up: rho_d cp dtheta/dt V = -sum(sf A).
    area = np.asarray(mesh.arrays["areaCell"], np.float64)[c]
    volume = area * dz.astype(np.float64)
    gain = get(tend).ravel()[cell].astype(np.float64) * zzc * float(CP_F32) * volume
    given = -(flux.astype(np.float64) * aov.astype(np.float64) * volume[:, None]).sum()
    assert given > 0
    np.testing.assert_allclose(gain.sum(), given, rtol=1e-5)


def moist_heat_check(mesh, driver):
    """With qv in scalar row 0 the kernel divides theta_m by (1 + Rv/Rd qv) for the flux laws and scales the
    tendency by it: a float32 replay, and the air's theta gains what the surfaces give up."""
    cp = driver.cp
    from woof.hex.cuda_gwdo_v841 import CP_F32
    from woof.hex.cuda_physics_v841 import RV_OVER_RD_F32

    f32 = np.float32
    obs = driver.obstacles
    heat = obs.heat
    assert heat is not None and heat.qv_index == 0
    for _ in range(3):
        driver.atmosphere = driver.step_device().atmosphere
    atm = driver.atmosphere
    nlev, ne, nc, max_edges = obs.shape
    rng = np.random.default_rng(7)
    qv = rng.uniform(0.004, 0.016, (1, nlev, nc)).astype(f32)
    # A moist state: its scalar block holds qv in row 0 (the dry case's state carries none).
    state = SimpleNamespace(rho=atm.state.rho, scalars=cp.asarray(qv))
    diag, zz = atm.saved, atm.vertical.zz
    heat.flux_out = cp.zeros((heat.count, heat.nslot), cp.float32)
    tend = cp.zeros_like(atm.state.rho_theta)
    obs.apply_heat(tend, state, diag, zz, dt=0.2)
    get = cp.asnumpy
    cell = get(heat.cell).astype(np.int64)
    k, c = np.divmod(cell, nc)
    ts, aov, dz = get(heat.ts), get(heat.aov), get(heat.dz)
    moist = (f32(1.0) + (RV_OVER_RD_F32 * qv.reshape(-1)[cell]).astype(f32)).astype(f32)
    theta = (get(diag.theta_m).ravel()[cell].astype(f32) / moist).astype(f32)
    # The flux laws see the dry theta: the kernel's faces equal the probe's on the dry theta.
    from woof.core.obstacles import heat_flux_probe
    u = get(diag.normal_velocity).reshape(nlev, ne)
    eoc, neoc, wt = get(obs.edges_on_cell), get(obs.n_edges_on_cell), get(obs.ke_weight)
    vsq = np.zeros(cell.size, f32)
    for s in range(max_edges):
        live = s < neoc[c]
        ue = u[k, eoc[c, s]]
        vsq = np.where(live, (vsq + (wt[c, s] * (ue * ue).astype(f32)).astype(f32)).astype(f32), vsq)
    speed = np.sqrt(vsq).astype(f32)
    da = (get(atm.state.rho).ravel()[cell] * get(zz).ravel()[cell]).astype(f32)
    exner = get(diag.exner).ravel()[cell].astype(f32)
    rows, slots = np.nonzero(ts > 0)
    kind = (slots == max_edges).astype(np.int32)
    expect_flux = np.zeros_like(ts)
    expect_flux[rows, slots] = heat_flux_probe(
        kind, dz[rows], np.full(rows.size, heat.z0, f32), speed[rows], np.zeros(rows.size, f32),
        theta[rows], (ts[rows, slots] / exner[rows]).astype(f32), da[rows], np.full(rows.size, 0.2, f32))
    flux = get(heat.flux_out)
    np.testing.assert_array_equal(flux, expect_flux)
    total = np.zeros(cell.size, f32)
    for s in range(heat.nslot):
        on = ts[:, s] > 0
        total = np.where(on, (total + (flux[:, s] * aov[:, s]).astype(f32)).astype(f32), total)
    zzc = get(zz).ravel()[cell].astype(f32)
    rate = ((moist * total).astype(f32) / (zzc * CP_F32).astype(f32)).astype(f32)
    expect = np.zeros(nlev * nc, f32)
    expect[cell] = (f32(0.0) - rate).astype(f32)
    np.testing.assert_array_equal(get(tend).ravel(), expect)
    # rho_zz theta_m gains (1 + Rv/Rd qv) times the dry heat: the air's theta gains what the surfaces give up.
    area = np.asarray(mesh.arrays["areaCell"], np.float64)[c]
    volume = area * dz.astype(np.float64)
    gain = (get(tend).ravel()[cell].astype(np.float64) / moist.astype(np.float64)) * zzc * float(CP_F32) * volume
    given = -(flux.astype(np.float64) * aov.astype(np.float64) * volume[:, None]).sum()
    assert given > 0
    np.testing.assert_allclose(gain.sum(), given, rtol=1e-5)


def test_the_moist_heat_divides_theta_m_and_scales_the_tendency():
    _cp()
    mesh, driver, _ = _driver()
    driver.obstacles.heat.qv_index = 0      # the scalar block's qv row (the dry case carries none)
    moist_heat_check(mesh, driver)


def _run(kind, steps=6):
    from woof.verify.cases import hex_obstacles as case

    if kind is None:
        _, driver, _ = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)
    else:
        _, driver, _ = _driver(heat=kind != "momentum", morph="empty" if kind == "empty" else "column")
        if kind == "cold":
            # heat on, every surface switched off: the kernel runs and adds nothing
            driver.obstacles.heat.ts = driver.cp.zeros_like(driver.obstacles.heat.ts)
    for _ in range(steps):
        driver.atmosphere = driver.step_device().atmosphere
    return case._state_sha256(driver), driver


def test_both_canyons_report_a_heated_street():
    """A few steps of each benchmark: the metrics exist, are finite and of a street's size, and the budget closes."""
    _cp()
    from woof.verify.cases import hex_obstacles, obstacle_canyon

    short = dict(minutes=0.1, average_minutes=0.05, heat="windward")
    hexed = hex_obstacles.run_canyon(level=3, **short)
    wrf = obstacle_canyon.run(rows=6, noise=0.05, **short)
    assert len(hexed["circulation_rows"]) == hex_obstacles.LATITUDE_ROWS and len(wrf["circulation_rows"]) == 6
    assert len(set(wrf["circulation_rows"])) > 1
    for case in (hexed, wrf):
        assert not case["nan"] and case["canyon_theta_rise"] > 0
        assert 0 < case["circulation"] < 1.5 and abs(case["upflow"]) < 0.1
    assert abs(hexed["budget_closure"] - 1) < 1e-4


def test_heat_off_or_cold_is_the_momentum_run_and_heat_on_warms_the_air():
    cp = _cp()
    default, _ = _run(None)
    empty, driver = _run("empty")
    assert driver.obstacles is None and empty == default
    momentum, driver = _run("momentum")
    assert driver.obstacles.heat is None
    cold, driver = _run("cold")
    assert driver.obstacles.heat.launches > 0
    assert cold == momentum
    warm, driver = _run("warm")
    again, _ = _run("warm")
    assert warm != momentum and warm == again
    _, base = _run("momentum")
    heated = driver.obstacles.heat
    cells = cp.asnumpy(heated.cell).astype(np.int64)
    rt_warm = cp.asnumpy(driver.atmosphere.state.rho_theta).ravel()[cells]
    rt_base = cp.asnumpy(base.atmosphere.state.rho_theta).ravel()[cells]
    assert float((rt_warm - rt_base).sum()) > 0


@pytest.mark.parametrize(*_numerics_child.MODES)
def test_identity_holds_under_each_numerics(numerics, exact):
    _cp()
    _numerics_child.run(__file__, ["test_heat_off_or_cold_is_the_momentum_run_and_heat_on_warms_the_air",
                                   "test_the_mesh_kernel_matches_the_flux_laws_and_a_float32_replay"],
                        numerics, exact)
