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
    (dict(fire_smoke=True, fire_smk_scheme=2), "fire_smk_scheme"),
    (dict(fire_smoke=True, fire_tracer_smoke=-0.1), "fire_tracer_smoke"),
    (dict(fire_smoke=True, fire_smk_ext=0.0), "fire_smk_ext"),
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


def test_a_driver_with_the_scalar_substep_step_passes_the_replacement_check():
    """woof.hex.scalar_substep binds a copy of the class's own step (same code) on the instance; the
    patch wraps it.  Only the replacement check is under test (the backend check follows it)."""
    import types
    from woof.hex.cuda_driver import CudaDryDycoreDriver
    from woof.hex.fire_patch import refuse_driver

    driver = CudaDryDycoreDriver.__new__(CudaDryDycoreDriver)
    driver.source_release = "v8.4.1"
    driver.config = object()
    func = CudaDryDycoreDriver._step_device_v841
    copy = types.FunctionType(func.__code__, dict(func.__globals__), func.__name__, func.__defaults__,
                              func.__closure__)
    driver._step_device_v841 = types.MethodType(copy, driver)
    try:
        refuse_driver(driver)
    except ValueError as error:
        assert "already replaced" not in str(error)


# -- the forecast door's TOML (woof hex forecast --fire-patch) and the checkpoint identity -------------

_DOOR_TOML = """
[fire_patch]
centre_lat = 10.0
centre_lon = -140.0
nx = 40
ny = 32
dx = 30
z0 = 0.2

[fire]
ifire = 2
fire_fuel_read = 0
fire_fuel_cat = 3
fire_num_ignitions = 1
fire_ignition_start_x1 = 300.0
fire_ignition_start_y1 = 200.0
fire_ignition_end_x1 = 300.0
fire_ignition_end_y1 = 760.0
fire_ignition_radius1 = 40.0
fire_ignition_start_time1 = 60.0
fire_ignition_end_time1 = 60.0
"""


def _door(tmp_path, text=_DOOR_TOML, name="fire.toml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_door_toml_reads_the_patch_and_wrf_fire_keys(tmp_path):
    from woof.hex.fire_patch import load_door_config
    s = load_door_config(_door(tmp_path))
    assert (s.centre_lat_deg, s.centre_lon_deg, s.nx, s.ny, s.dx, s.dy, s.z0) == (10.0, -140.0, 40, 32, 30.0, 30.0, 0.2)
    cfg = s.fire_fields()
    assert (cfg.ifire, cfg.fire_fuel_cat, cfg.fire_ignition_start_time1) == (2, 3, 60.0)


@pytest.mark.parametrize("edit, message", [
    (("ifire = 2", "ifire = 0"), "ifire = 0"),
    (("ifire = 2\n", ""), "ifire = None"),
    (("ifire = 2", "ifire = 1"), "ifire = 1"),
    (("nx = 40", "nx = 40.5"), "nx must be an integer"),
    (("centre_lat = 10.0\n", ""), "needs \\['centre_lat'\\]"),
    (("z0 = 0.2", "z0 = 0.2\nwidth = 3"), "unknown \\[fire_patch\\] keys"),
    (("fire_fuel_cat = 3", "fire_fuel_cat = 3\nfmoist_run = true"), "fmoist_run"),
    (("fire_fuel_cat = 3", "fire_fuel_cat = 3\nsr_x = 4"), "sr_x"),
    (("[fire]", "[physics]\nmp = 1\n[fire]"), "unknown tables"),
])
def test_door_toml_refuses_by_name(tmp_path, edit, message):
    from woof.hex.fire_patch import load_door_config
    with pytest.raises(ValueError, match=message):
        load_door_config(_door(tmp_path, _DOOR_TOML.replace(*edit, 1)))


def test_checkpoint_identity_compares_resolved_settings(tmp_path):
    from woof.hex.fire_patch import check_carried, load_door_config
    s = load_door_config(_door(tmp_path))
    carried = dict(identity=s.identity())
    check_carried(s, carried)                                       # the same fire resumes
    # The same fire spelled with a key at its WRF default is the same fire.
    t = load_door_config(_door(tmp_path, _DOOR_TOML.replace("z0 = 0.2", "z0 = 0.2\ndy = 30.0")
                               .replace("fire_fuel_cat = 3", "fire_fuel_cat = 3\nfire_sfc_flx = 0"), "t.toml"))
    check_carried(t, carried)


@pytest.mark.parametrize("edit, named", [
    (("dx = 30", "dx = 20"), "[fire_patch] dx (checkpoint 30.0, now 20.0)"),
    (("fire_fuel_cat = 3", "fire_fuel_cat = 1"), "[fire] fire_fuel_cat (checkpoint 3, now 1)"),
    (("fire_ignition_start_time1 = 60.0", "fire_ignition_start_time1 = 90.0"), "[fire] fire_ignition_start_time1"),
    (("centre_lon = -140.0", "centre_lon = -139.0"), "[fire_patch] centre_lon_deg"),
])
def test_a_mismatched_resume_is_refused_by_name(tmp_path, edit, named):
    from woof.hex.fire_patch import check_carried, load_door_config
    carried = dict(identity=load_door_config(_door(tmp_path)).identity())
    other = load_door_config(_door(tmp_path, _DOOR_TOML.replace(*edit, 1), "other.toml"))
    with pytest.raises(ValueError, match="differs from the fire patch this checkpoint was written with") as info:
        check_carried(other, carried)
    assert named in str(info.value)


def test_a_resume_that_drops_or_adds_the_fire_patch_is_refused(tmp_path):
    from woof.hex.fire_patch import check_carried, load_door_config
    s = load_door_config(_door(tmp_path))
    check_carried(None, None)
    with pytest.raises(ValueError, match="carries a fire patch .*resume it with the same --fire-patch"):
        check_carried(None, dict(identity=s.identity()))
    with pytest.raises(ValueError, match="carries no fire patch"):
        check_carried(s, None)
    with pytest.raises(ValueError, match="not woof-hex-fire-patch-v1"):
        check_carried(s, dict(identity=dict(schema="other")))


def _forecast_arguments(*argv):
    import argparse
    from woof.hex.forecast_door import add_forecast_arguments
    parser = argparse.ArgumentParser()
    add_forecast_arguments(parser)
    return parser.parse_known_args(list(argv))[0]


def test_door_flag_resolves_and_refuses_other_step_loops(tmp_path):
    from woof.hex.forecast_door import ForecastDoorRefusal, _resolve_fire_patch
    path = _door(tmp_path)
    arguments = _forecast_arguments("--fire-patch", str(path))
    assert _resolve_fire_patch(arguments).nx == 40
    assert _resolve_fire_patch(_forecast_arguments()) is None
    for extra in (["--adaptive-timestep", "on"], ["--dfi-opt", "1"]):
        arguments = _forecast_arguments("--fire-patch", str(path), *extra)
        with pytest.raises(ForecastDoorRefusal, match="--fire-patch"):
            _resolve_fire_patch(arguments)
    with pytest.raises(ForecastDoorRefusal, match="does not exist"):
        _resolve_fire_patch(_forecast_arguments("--fire-patch", str(tmp_path / "none.toml")))


def test_door_seat_refusal_names_the_fire_patch(tmp_path):
    from types import SimpleNamespace
    from woof.hex.forecast_door import suite_route_seat_refusal
    arguments = SimpleNamespace(fire_patch_settings=object(), samehost_devices=[0, 1])
    assert "--fire-patch acts in the one-card resident dycore" in suite_route_seat_refusal(arguments, environ={})
    assert suite_route_seat_refusal(SimpleNamespace(fire_patch_settings=object()), environ={}) is None


# ------------------------------------------------------------------------------- crown fire (opt-in)

def test_door_toml_takes_the_opt_in_crown_fire(tmp_path):
    from woof.hex.fire_patch import load_door_config
    assert load_door_config(_door(tmp_path)).fire_fields().fire_crown == 0
    s = load_door_config(_door(tmp_path, _DOOR_TOML.replace(
        "fire_fuel_cat = 3", "fire_fuel_cat = 4\nfire_crown = 1\nfire_crown_cbh = 2.5", 1)))
    cfg = s.fire_fields()
    assert (cfg.fire_crown, cfg.fire_crown_cbh) == (1, 2.5)
    assert load_door_config(_door(tmp_path, _DOOR_TOML.replace(
        "fire_fuel_cat = 3", "fire_fuel_cat = 4\nfire_crown = 2", 1), "h.toml")).fire_fields().fire_crown == 2


@pytest.mark.parametrize("keys, message", [
    ("fire_crown = 3", "fire_crown must be"),
    ("fire_crown = true", "fire_crown must be"),
    ("fire_crown = 1.0\nfire_crown_cbh = 2.0", "fire_crown must be"),
    ("fire_crown = 1", "needs fire_crown_cbh > 0"),
    ("fire_crown = 2\nfire_crown_cbh = -1.0", "fire_crown_cbh must be"),
    ("fire_crown = 1\nfire_crown_cbh = nan", "fire_crown_cbh must be"),
])
def test_door_toml_refuses_a_crown_fire_it_cannot_run(tmp_path, keys, message):
    from woof.hex.fire_patch import load_door_config
    with pytest.raises(ValueError, match=message):
        load_door_config(_door(tmp_path, _DOOR_TOML.replace("fire_fuel_cat = 3", f"fire_fuel_cat = 3\n{keys}", 1)))


def test_a_resume_with_another_fire_crown_is_refused_by_name(tmp_path):
    from woof.hex.fire_patch import check_carried, load_door_config
    off = load_door_config(_door(tmp_path))
    crown = load_door_config(_door(tmp_path, _DOOR_TOML.replace("fire_fuel_cat = 3", "fire_fuel_cat = 3\nfire_crown = 2"),
                                   "c.toml"))
    check_carried(crown, dict(identity=crown.identity()))
    for written, now, named in ((off, crown, "[fire] fire_crown (checkpoint 0, now 2)"),
                                (crown, off, "[fire] fire_crown (checkpoint 2, now 0)")):
        with pytest.raises(ValueError, match="differs from the fire patch this checkpoint") as info:
            check_carried(now, dict(identity=written.identity()))
        assert named in str(info.value)
    # A checkpoint written before the crown keys existed is the crown-off fire.
    legacy = off.identity()
    legacy["fire"] = {k: v for k, v in legacy["fire"].items() if k not in ("fire_crown", "fire_crown_cbh")}
    check_carried(off, dict(identity=legacy))
    with pytest.raises(ValueError, match=r"\[fire\] fire_crown \(checkpoint 0, now 2\)"):
        check_carried(crown, dict(identity=legacy))


def test_exact_mode_refuses_the_crown_fire_on_the_patch(tmp_path):
    from woof.hex.fire_patch import load_door_config, refuse_crown_in_exact_mode
    off = load_door_config(_door(tmp_path))
    crown = load_door_config(_door(tmp_path, _DOOR_TOML.replace("fire_fuel_cat = 3", "fire_fuel_cat = 3\nfire_crown = 2"),
                                   "c.toml"))
    for mode in ("exact", "correct", None):
        refuse_crown_in_exact_mode(off, mode)
        refuse_crown_in_exact_mode(None, mode)
    refuse_crown_in_exact_mode(crown, "correct")
    for mode in ("exact", None):
        with pytest.raises(ValueError, match="fire_crown is refused in physics mode exact"):
            refuse_crown_in_exact_mode(crown, mode)


# -- smoke (opt-in, WRF's tracer_opt = 3) -------------------------------------------------------------------------


def _chemistry(tmp_path, block, name="chemistry.json"):
    import json
    path = tmp_path / name
    path.write_text(json.dumps({"schema": "gpuwm-hex.chemistry/v1", "wrf_chem": block}), encoding="utf-8")
    return path


def test_door_toml_takes_the_opt_in_smoke(tmp_path):
    from woof.hex.fire_patch import load_door_config
    s = load_door_config(_door(tmp_path, _DOOR_TOML.replace(
        "fire_fuel_cat = 3", "fire_fuel_cat = 3\nfire_smoke = true\nfire_smk_scheme = 1\nfire_tracer_smoke = 0.03")))
    cfg = s.fire_fields()
    assert (cfg.fire_smoke, cfg.fire_smk_scheme, cfg.fire_tracer_smoke) == (True, 1, 0.03)
    assert s.identity()["fire"]["fire_smoke"] is True
    # Off by default, as WRF's tracer_opt = 0.
    assert load_door_config(_door(tmp_path, name="off.toml")).fire_fields().fire_smoke is False


def test_a_resume_with_other_smoke_is_refused_by_name(tmp_path):
    from woof.hex.fire_patch import check_carried, load_door_config
    carried = dict(identity=load_door_config(_door(tmp_path)).identity())
    smoky = load_door_config(_door(tmp_path, _DOOR_TOML.replace("fire_fuel_cat = 3", "fire_fuel_cat = 3\nfire_smoke = true"),
                                   "smoky.toml"))
    with pytest.raises(ValueError, match=r"\[fire\] fire_smoke \(checkpoint False, now True\)"):
        check_carried(smoky, carried)


def test_the_sfire_smoke_sets_are_fed_by_the_fire_patch(tmp_path):
    """emission.sfire is a fire-patch-sourced process on hex: the sets load, and the patch and the row pair up."""
    from woof.hex import chem_wrf
    from woof.hex.fire_patch import load_door_config, smoke_pairing_refusal, smoke_rows
    assert "emission.sfire" in chem_wrf.FIRE_PATCH_PROCESSES and "emission.sfire" not in chem_wrf.UNPORTED_PROCESSES
    for name, processes in (("sfire_smoke", ("emission.sfire",)), ("sfire_smoke_mixed", ("emission.sfire", "mixing.vertmx"))):
        _set, table, _values = chem_wrf.load_table({"wrf_chem": {"chem_sets": name}})
        assert tuple(table.processes) == processes
        assert [row.name for row in table.transported] == ["fire_smoke"]
        assert smoke_rows(_chemistry(tmp_path, {"chem_sets": name}, f"{name}.json")) == ("fire_smoke",)
    assert smoke_rows(None) == ()
    assert smoke_rows(_chemistry(tmp_path, {"chem_sets": "dust"}, "dust.json")) == ()
    plain = load_door_config(_door(tmp_path))
    smoky = load_door_config(_door(tmp_path, _DOOR_TOML.replace("fire_fuel_cat = 3", "fire_fuel_cat = 3\nfire_smoke = true"),
                                   "smoky.toml"))
    assert smoke_pairing_refusal(None, ()) is None
    assert smoke_pairing_refusal(plain, ()) is None
    assert smoke_pairing_refusal(smoky, ("fire_smoke",)) is None
    assert "chem_sets = \"sfire_smoke\"" in smoke_pairing_refusal(smoky, ())
    assert "fire_smoke = true" in smoke_pairing_refusal(plain, ("fire_smoke",))
    assert "fire_smoke = true" in smoke_pairing_refusal(None, ("fire_smoke",))
