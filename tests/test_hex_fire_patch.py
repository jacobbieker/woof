"""Hex fire patch (woof.hex.fire_patch): settings and exchange geometry, host only."""
import math

import numpy as np
import pytest


def _settings(**fire):
    from woof.hex.fire_patch import FirePatchSettings
    return FirePatchSettings(centre_lat_deg=0.0, centre_lon_deg=0.0, nx=40, ny=40, dx=10.0, dy=10.0,
                             fire=dict(fire_fuel_read=0, **fire))


@pytest.mark.parametrize("fire, message", [
    (dict(fmoist_run=True, fire_fmc_read=0), "fmoist_run"),
    (dict(fire_ignition_start_lon1=1.0, fire_ignition_radius1=5.0), "longitude"),
    (dict(ifire=2), "ifire"),
    (dict(sr_x=4), "sr_x"),
    (dict(fire_fuel_read=1), "constant fuel"),
    (dict(fs_firebrand_gen_lim=3), "spotting"),
    (dict(fire_smoke=True), "smoke"),
    (dict(fire_atm_feedback=-1.0), "feedback"),
    (dict(not_a_key=1), "unknown"),
    (dict(fire_fuel_left_method=2), "fuel_left_method"),
])
def test_phase_one_refuses_what_it_does_not_carry(fire, message):
    base = dict(fire_fuel_read=0)
    base.update(fire)
    from woof.hex.fire_patch import FirePatchSettings
    settings = FirePatchSettings(centre_lat_deg=0.0, centre_lon_deg=0.0, nx=40, ny=40, dx=10.0, dy=10.0,
                                 fire=base)
    with pytest.raises((ValueError, TypeError), match=message):
        settings.fire_fields()


def test_fire_fields_are_wrf_sfire_with_the_patch_grid():
    cfg = _settings(fire_fuel_cat=3).fire_fields()
    assert (cfg.ifire, cfg.sr_x, cfg.sr_y, cfg.fire_fuel_cat) == (2, 1, 1, 3)


@pytest.mark.parametrize("bad", [dict(nx=3), dict(dx=0.0), dict(centre_lat_deg=90.0), dict(z0=-1.0)])
def test_patch_settings_validate(bad):
    from dataclasses import replace
    with pytest.raises(ValueError):
        replace(_settings(), **bad).validate()


@pytest.fixture(scope="module")
def mesh():
    from woof.verify.cases import hex_obstacles
    return hex_obstacles.sphere_mesh(4, radius=2650.0)


@pytest.fixture(scope="module")
def geometry(mesh):
    from woof.hex.fire_patch import build_geometry
    return build_geometry(mesh, _settings())


def _plane(mesh, geometry, cells):
    from woof.hex.fire_patch import _frame
    a = mesh.arrays
    xyz = np.stack([np.asarray(a[k], np.float64) for k in ("xCell", "yCell", "zCell")], 1)
    xyz /= np.linalg.norm(xyz, axis=1)[:, None]
    centre, east, north = _frame(0.0, 0.0)
    d = xyz[cells] @ centre
    return geometry.radius * (xyz[cells] @ east) / d, geometry.radius * (xyz[cells] @ north) / d, xyz


def _fire_points(geometry):
    ny, nx = geometry.shape
    x = (np.arange(nx) + 0.5) * geometry.dx - 0.5 * nx * geometry.dx
    y = (np.arange(ny) + 0.5) * geometry.dy - 0.5 * ny * geometry.dy
    return np.meshgrid(x, y)


def test_each_fire_cell_belongs_to_the_voronoi_cell_holding_it(mesh, geometry):
    from woof.hex.fire_patch import _frame
    _, _, xyz = _plane(mesh, geometry, geometry.cells)
    X, Y = _fire_points(geometry)
    centre, east, north = _frame(0.0, 0.0)
    p = centre[None, None] + (X[..., None] * east + Y[..., None] * north) / geometry.radius
    p /= np.linalg.norm(p, axis=-1, keepdims=True)
    nearest = np.argmax(p.reshape(-1, 3) @ xyz.T, axis=1).reshape(geometry.shape)
    assert np.array_equal(geometry.cells[geometry.owner], nearest)


def test_members_partition_the_fire_grid(geometry):
    ny, nx = geometry.shape
    flat = geometry.members[geometry.members < ny * nx]
    assert np.array_equal(np.sort(flat), np.arange(ny * nx))
    owner = geometry.owner.ravel()
    for c in range(geometry.n_owner):
        row = geometry.members[c]
        assert np.all(owner[row[row < ny * nx]] == c)


def test_barycentric_winds_reproduce_linear_fields(mesh, geometry):
    px, py, _ = _plane(mesh, geometry, geometry.cells)
    X, Y = _fire_points(geometry)
    assert np.all(geometry.weight >= 0) and np.allclose(geometry.weight.sum(-1), 1.0)
    for f, exact in ((2.0 * px - 3.0 * py + 7.0, 2.0 * X - 3.0 * Y + 7.0), (px, X), (py, Y)):
        assert np.abs((geometry.weight * f[geometry.triangle]).sum(-1) - exact).max() < 1e-9


def test_cell_winds_recover_a_uniform_wind_from_edge_normals(mesh, geometry):
    """A uniform (U, V) in the patch frame: each edge carries n . (U e + V n); the fit returns it."""
    from woof.hex.fire_patch import _frame
    from woof.verify.cases.hex_obstacles import edge_frames
    _, east, north = _frame(0.0, 0.0)
    normal, _, _ = edge_frames(mesh)
    u = normal @ (4.0 * east - 1.5 * north)
    fitted = np.einsum("cjm,cm->cj", geometry.pinv, u[geometry.edges])
    assert np.abs(fitted - [4.0, -1.5]).max() < 0.02           # tangent-plane tilt across the patch cells


def test_flux_aggregation_conserves_power(geometry):
    rng = np.random.default_rng(3)
    ny, nx = geometry.shape
    flux = rng.uniform(0.0, 5.0e4, ny * nx)
    padded = np.concatenate([flux, [0.0]])
    cell = padded[geometry.members].sum(axis=1) * geometry.area_ratio
    area = geometry.dx * geometry.dy / geometry.area_ratio
    assert math.isclose((cell * area).sum(), flux.sum() * geometry.dx * geometry.dy, rel_tol=1e-12)


def test_patch_too_large_for_its_tangent_plane_is_refused(mesh):
    from dataclasses import replace
    from woof.hex.fire_patch import build_geometry
    with pytest.raises(ValueError, match="too large"):
        build_geometry(mesh, replace(_settings(), nx=200, ny=200))


def test_a_driver_with_replaced_stage_methods_is_refused():
    """The fast native dycore (or any other hook) binds its own step on the instance: the fire's
    heat would not reach that stage loop, so the patch refuses it."""
    from woof.hex.cuda_driver import CudaDryDycoreDriver
    from woof.hex.fire_patch import refuse_driver

    driver = CudaDryDycoreDriver.__new__(CudaDryDycoreDriver)
    driver.source_release = "v8.4.1"
    driver.config = object()
    driver._step_device_v841 = lambda *a, **k: None
    with pytest.raises(ValueError, match="already replaced"):
        refuse_driver(driver)
