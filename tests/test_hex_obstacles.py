"""woof's opt-in porous immersed obstacles on the hex C-grid (obstacle_opt = 1).

Host: the face coefficients from a hex buildings product (woof.hex.obstacles),
the Voronoi aggregation (woof.static.buildings.VoronoiGrid) and the door's
flags and refusals.  Device: the two kernels against a float32 numpy replay,
and off-is-identical in child processes under each numerics mode.

Nothing here imports woof.hex.obstacles at module level: the identity test
checks that a default run never loads it.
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


def _mesh(level=2, radius=None):
    from woof.verify.cases import hex_obstacles as case

    return case.sphere_mesh(level, 1.0, **({} if radius is None else {"radius": radius}))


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


def test_settings_take_phase_ones_defaults_and_refuse_bad_values():
    from woof.hex.obstacles import DEFAULTS, ObstacleSettings

    got = ObstacleSettings().as_dict()
    assert got["obstacle_opt"] == 1
    assert {k: got[k] for k in DEFAULTS} == DEFAULTS
    assert {k: got[k] for k in DEFAULTS} == dict(
        obstacle_solid_fraction=0.5, obstacle_relax_factor=10.0,
        obstacle_drag_coefficient=0.4, obstacle_wall_z0=0.01)
    for bad in (dict(obstacle_solid_fraction=0.0), dict(obstacle_solid_fraction=1.5),
                dict(obstacle_relax_factor=-1.0), dict(obstacle_wall_z0=float("nan")),
                dict(obstacle_drag_coefficient=0.0)):
        with pytest.raises(ValueError):
            ObstacleSettings(**bad)


def test_a_solid_column_relaxes_its_own_faces_and_walls_its_neighbours():
    from woof.hex.obstacles import ObstacleSettings, build_coefficients

    mesh = _mesh()
    host = _host(mesh)
    cell, layers = 7, 4                                     # 20 m on 5 m layers
    settings = ObstacleSettings()
    edges, wfaces, receipt = build_coefficients(host, _column(mesh, cell, 20.0), settings)
    ne, nc = host.n_edges, host.n_cells
    assert receipt["solid_cells"] == layers and receipt["porous_cells"] == 0
    a = np.zeros(10 * ne)
    b = np.zeros(10 * ne)
    a[edges[0]], b[edges[0]] = edges[1], edges[2]
    a, b = a.reshape(10, ne), b.reshape(10, ne)
    own = host.edges_on_cell[cell, :host.n_edges_on_cell[cell]]
    # Every face of the column's solid layers is relaxed at phase 1's rate, and only those.
    assert np.all(a[:layers, own] == settings.obstacle_relax_factor)
    assert np.count_nonzero(a) == layers * own.size
    # Above the roof the column's faces carry the roof wall law, not the relaxation.
    assert np.all(a[layers, own] == 0) and np.all(b[layers, own] > 0)
    # Faces of the neighbours that touch the column's side walls carry a wall term.
    assert np.count_nonzero(b[:layers]) > 0
    assert np.all(b[layers + 1:] == 0)
    # w faces: the interfaces inside and on top of the column are relaxed.
    wa = np.zeros(11 * nc)
    wa[wfaces[0]] = wfaces[1]
    wa = wa.reshape(11, nc)
    assert np.flatnonzero(wa[:, cell]).tolist() == list(range(1, layers + 1))
    assert np.count_nonzero(wa[:, np.arange(nc) != cell]) == 0


def test_no_buildings_means_no_faces_and_the_ground_wall_is_case_only():
    from woof.hex.obstacles import ObstacleSettings, build_coefficients
    from woof.verify.cases import hex_obstacles as case

    mesh = _mesh()
    host = _host(mesh)
    empty = case.canyon_morphology(mesh, lat_extent=-1.0)
    edges, wfaces, receipt = build_coefficients(host, empty, ObstacleSettings())
    assert edges[0].size == 0 and wfaces[0].size == 0 and receipt["faces"] == [0, 0]
    edges, _, _ = build_coefficients(host, empty, ObstacleSettings(), ground_wall=True)
    assert edges[0].size == host.n_edges and np.all(edges[0] < host.n_edges)


def test_a_product_for_another_mesh_or_a_coarse_mesh_is_refused():
    from woof.hex.obstacles import ObstacleSettings, build_coefficients

    mesh = _mesh()
    host = _host(mesh)
    wrong = _column(_mesh(level=1), 3, 20.0)
    with pytest.raises(ValueError, match="needs a hex product"):
        build_coefficients(host, wrong, ObstacleSettings())
    coarse = _mesh(radius=6.371229e6)
    with pytest.raises(ValueError, match="urban canopy"):
        build_coefficients(_host(coarse), _column(coarse, 7, 20.0), ObstacleSettings())


def test_wall_laws_are_evaluated_only_where_a_wall_stands():
    """A padded column's zero dz, or a thin layer far from any building, is
    never put through the wall law's z0 check."""
    from woof.hex.obstacles import ObstacleSettings, build_coefficients

    mesh = _mesh()
    host = _host(mesh)
    xyz = np.stack([np.asarray(mesh.arrays[k], np.float64) for k in ("xCell", "yCell", "zCell")], 1)
    far = int(np.argmax(np.linalg.norm(xyz - xyz[7], axis=1)))
    host.z_w[:, far] = 0.0                                  # a padded column: dz = 0
    host.valid_cell[far] = False
    edges, _, _ = build_coefficients(host, _column(mesh, 7, 20.0), ObstacleSettings())
    assert edges[0].size > 0
    # z0 = 1 m is too rough for the 5 m layers, but only where a wall stands.
    with pytest.raises(ValueError, match="too rough"):
        build_coefficients(host, _column(mesh, 7, 20.0), ObstacleSettings(obstacle_wall_z0=1.0))
    empty = _column(mesh, 7, 0.0)
    edges, wfaces, _ = build_coefficients(host, empty, ObstacleSettings(obstacle_wall_z0=1.0))
    assert edges[0].size == 0 and wfaces[0].size == 0


def test_voronoi_grid_neighbours_and_outside_points():
    from woof.static.buildings import VoronoiGrid

    mesh = _mesh()
    a = mesh.arrays
    grid = VoronoiGrid.from_mesh(mesh)
    one = np.zeros((1, grid.n_cells), bool)
    one[0, 7] = True
    grown = grid.dilate(one)[0]
    coc = np.asarray(a["cellsOnCell"], np.int64)[7, :int(a["nEdgesOnCell"][7])]
    assert set(np.flatnonzero(grown).tolist()) == {7, *coc.tolist()}
    # The Delaunay fallback finds the same neighbours.
    bare = VoronoiGrid(a["latCell"], a["lonCell"], a["areaCell"], radius=grid.radius)
    assert np.array_equal(bare.dilate(one), grid.dilate(one))
    # A limited-area grid (one cell and its ring) puts far points outside.
    keep = np.flatnonzero(grown)
    patch = VoronoiGrid(np.asarray(a["latCell"])[keep], np.asarray(a["lonCell"])[keep],
                        np.asarray(a["areaCell"])[keep], radius=grid.radius)
    lat = np.asarray(a["latCell"], np.float64)
    lon = np.asarray(a["lonCell"], np.float64)
    got = patch.cells(np.degrees(lon), np.degrees(lat), "EPSG:4326")
    assert np.array_equal(got[keep], np.arange(keep.size))
    far = np.arccos(np.clip(np.sin(lat) * np.sin(lat[7])
                            + np.cos(lat) * np.cos(lat[7]) * np.cos(lon - lon[7]), -1, 1)) > 1.0
    assert far.any() and np.all(got[far] == -1)


def test_voronoi_aggregation_puts_the_cube_in_the_cells_under_it():
    from woof.verify.cases import hex_obstacles as case
    from woof.verify.cases.hex_obstacles import H, RADIUS

    mesh = _mesh(level=4)
    morph = case.cube_morphology(mesh)
    assert morph.shape == (1, mesh.dimensions["nCells"])
    a = mesh.arrays
    x = np.asarray(a["lonCell"], np.float64) * RADIUS
    y = np.asarray(a["latCell"], np.float64) * RADIUS
    phi = morph.solid_fraction(np.zeros((1, x.size)), np.full((1, x.size), 0.5 * H))[0]
    core = (np.abs(x) < 0.3 * H) & (np.abs(y) < 0.3 * H)
    far = np.hypot(x, y) > 1.5 * H
    assert core.any() and np.all(phi[core] > 0.99)
    assert np.all(phi[far] == 0)
    above = morph.solid_fraction(np.full((1, x.size), 1.05 * H), np.full((1, x.size), 2 * H))[0]
    assert np.all(above == 0)
    # The footprint area is the cube's, to the raster's resolution.
    area = float(np.sum(np.asarray(morph.lambda_p[0], np.float64) * np.asarray(a["areaCell"], np.float64)))
    assert abs(area - H * H) < 0.05 * H * H


# --------------------------------------------------------------------------- door


def _args(**kw):
    values = dict(obstacle_opt=None, obstacle_file=None, obstacle_solid_fraction=None,
                  obstacle_relax_factor=None, obstacle_drag_coefficient=None, obstacle_wall_z0=None)
    values.update(kw)
    return SimpleNamespace(**values)


def test_the_door_is_off_by_default_and_refuses_keys_without_the_switch(tmp_path):
    from woof.hex import forecast_door as door

    assert door._resolve_obstacles(_args()) is None
    assert door._resolve_obstacles(_args(obstacle_opt=0)) is None
    with pytest.raises(Exception, match="never read"):
        door._resolve_obstacles(_args(obstacle_file=tmp_path / "b.nc"))
    with pytest.raises(Exception, match="--obstacle-relax-factor"):
        door._resolve_obstacles(_args(obstacle_relax_factor=5.0))


def test_the_door_resolves_the_settings_and_refuses_what_it_cannot_honour(tmp_path):
    from woof.hex import forecast_door as door

    product = tmp_path / "buildings.nc"
    product.write_bytes(b"x")
    with pytest.raises(Exception, match="needs --obstacle-file"):
        door._resolve_obstacles(_args(obstacle_opt=1))
    with pytest.raises(Exception, match="does not exist"):
        door._resolve_obstacles(_args(obstacle_opt=1, obstacle_file=tmp_path / "missing.nc"))
    with pytest.raises(Exception, match="only 0"):
        door._resolve_obstacles(_args(obstacle_opt=2, obstacle_file=product))
    with pytest.raises(Exception, match="must lie in"):
        door._resolve_obstacles(_args(obstacle_opt=1, obstacle_file=product, obstacle_solid_fraction=2.0))
    for flag in ("local_timestep", "fullstep_local_timestep", "partial_nest"):
        with pytest.raises(Exception, match="never applied"):
            door._resolve_obstacles(_args(obstacle_opt=1, obstacle_file=product, **{flag: True}))
    got = door._resolve_obstacles(_args(obstacle_opt=1, obstacle_file=product, obstacle_relax_factor=4.0))
    assert got["obstacle_opt"] == 1 and got["obstacle_relax_factor"] == 4.0
    assert got["obstacle_file"] == str(product.resolve())
    assert got["obstacle_solid_fraction"] == 0.5


def test_the_forecast_parser_and_the_partitioned_executor():
    from woof.hex import forecast_door as door

    parser = argparse.ArgumentParser()
    door.add_forecast_arguments(parser)
    assert vars(parser.parse_args([]))["obstacle_opt"] is None
    got = parser.parse_args(["--obstacle-opt", "1", "--obstacle-file", "b.nc", "--obstacle-wall-z0", "0.1"])
    assert got.obstacle_opt == 1 and got.obstacle_file == Path("b.nc") and got.obstacle_wall_z0 == 0.1
    request = SimpleNamespace(nudging=None, obs_nudging=None, tc_climate=None, w_damping=None,
                              inflow_perturbation=None, obstacles=None,
                              undriven_species_boundary=None)
    assert door._partitioned_samehost_refusal(request) is None
    request.obstacles = {"obstacle_opt": 1}
    assert "--obstacle-opt" in door._partitioned_samehost_refusal(request)


# --------------------------------------------------------------------------- device


def _cp():
    return pytest.importorskip("cupy")


def _replay(face, a, b, dt, speed, momentum, tend):
    f32 = np.float32
    out = tend.copy().ravel()
    rate = (a / f32(dt)).astype(f32) + (b * speed).astype(f32)
    keff = (rate / (f32(1) + (rate * f32(dt)).astype(f32))).astype(f32)
    hit = rate > 0
    out[face[hit]] = (out[face[hit]] - (keff[hit] * momentum.ravel()[face[hit]]).astype(f32)).astype(f32)
    return out.reshape(tend.shape)


def test_the_kernels_match_a_float32_replay():
    cp = _cp()
    from woof.hex.cuda_backend import KernelCache
    from woof.hex.obstacles import HexObstacles

    f32 = np.float32
    rng = np.random.default_rng(1)
    mesh = _mesh(level=3)
    host = _host(mesh)
    nlev, ne, nc = 10, host.n_edges, host.n_cells
    mx = host.edges_on_cell.shape[1]
    coe = host.cells_on_edge.astype(np.int32)
    used = np.arange(mx)[None] < host.n_edges_on_cell[:, None]
    slot = np.where(used, host.edges_on_cell, 0).astype(np.int32)
    weight = np.where(used, 0.5 * host.dc_edge[slot] * host.dv_edge[slot] / host.area_cell[:, None], 0).astype(f32)
    eface = np.sort(rng.choice(nlev * ne, 900, replace=False)).astype(np.int32)
    wface = np.sort(rng.choice(np.arange(nc, nlev * nc), 300, replace=False)).astype(np.int32)
    ea, eb = (rng.uniform(0, 10, eface.size) * (rng.random(eface.size) < 0.5)).astype(f32), \
        rng.uniform(0, 0.5, eface.size).astype(f32)
    wa, wb = (rng.uniform(0, 10, wface.size) * (rng.random(wface.size) < 0.5)).astype(f32), \
        rng.uniform(0, 0.5, wface.size).astype(f32)
    u, v = (rng.normal(0, 4, (nlev, ne)).astype(f32) for _ in range(2))
    w = rng.normal(0, 1, (nlev + 1, nc)).astype(f32)
    ru, rw = (u * f32(1.2)).astype(f32), (w * f32(1.2)).astype(f32)
    tu, tw = rng.normal(0, 1, (nlev, ne)).astype(f32), rng.normal(0, 1, (nlev + 1, nc)).astype(f32)
    dt = 0.0333
    obstacles = HexObstacles(
        edges=tuple(cp.asarray(x) for x in (eface, ea, eb)),
        wfaces=tuple(cp.asarray(x) for x in (wface, wa, wb)),
        cells_on_edge=cp.asarray(coe), edges_on_cell=cp.asarray(slot),
        n_edges_on_cell=cp.asarray(host.n_edges_on_cell.astype(np.int32)),
        ke_weight=cp.asarray(weight), shape=(nlev, ne, nc, mx), cache=KernelCache())
    dtu, dtw = cp.asarray(tu), cp.asarray(tw)
    obstacles.apply_edges(dtu, cp.asarray(ru), cp.asarray(u), cp.asarray(v), cp.asarray(w), dt=dt)
    obstacles.apply_wfaces(dtw, cp.asarray(rw), cp.asarray(u), cp.asarray(w), dt=dt)
    assert obstacles.launches == 2

    k, e = eface // ne, eface % ne
    c1, c2 = coe[e, 0], coe[e, 1]
    ww = (f32(0.25) * ((w[k, c1] + w[k, c2]).astype(f32) + (w[k + 1, c1] + w[k + 1, c2]).astype(f32))).astype(f32)
    uu, vv = u.ravel()[eface], v.ravel()[eface]
    speed = np.sqrt(((uu * uu).astype(f32) + (vv * vv).astype(f32)).astype(f32) + (ww * ww).astype(f32))
    np.testing.assert_array_equal(cp.asnumpy(dtu), _replay(eface, ea, eb, dt, speed.astype(f32), ru, tu))

    k, c = wface // nc, wface % nc
    below = np.zeros(wface.size, f32)
    above = np.zeros(wface.size, f32)
    for s in range(mx):
        live = s < host.n_edges_on_cell[c]
        edge = slot[c, s]
        wt = weight[c, s]
        ul, uh = u[k - 1, edge], u[k, edge]
        below = np.where(live, (below + (wt * (ul * ul).astype(f32)).astype(f32)).astype(f32), below)
        above = np.where(live, (above + (wt * (uh * uh).astype(f32)).astype(f32)).astype(f32), above)
    horizontal = (f32(0.5) * (below + above).astype(f32)).astype(f32)
    wv = w.ravel()[wface]
    speed = np.sqrt((horizontal + (wv * wv).astype(f32)).astype(f32)).astype(f32)
    np.testing.assert_array_equal(cp.asnumpy(dtw), _replay(wface, wa, wb, dt, speed, rw, tw))


def _run(morph_kind, steps=6):
    from woof.verify.cases import hex_obstacles as case

    mesh, driver, _ = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)
    receipt = None
    if morph_kind is not None:
        from woof.hex import obstacles

        morph = (case.canyon_morphology(mesh, lat_extent=-1.0) if morph_kind == "empty"
                 else _column(mesh, 7, 20.0))
        receipt = obstacles.attach(driver, obstacles.ObstacleSettings(), morph)
    for _ in range(steps):
        driver.atmosphere = driver.step_device().atmosphere
    return case._state_sha256(driver), driver, receipt


def test_off_is_byte_identical_and_never_loads_the_module():
    """Off is the default driver: no import, no attribute, no launch.  An
    attached product with no building is the same bytes (nothing attaches),
    and a building changes them, twice the same."""
    _cp()
    sys.modules.pop("woof.hex.obstacles", None)
    default, driver, _ = _run(None)
    assert "woof.hex.obstacles" not in sys.modules
    assert driver.obstacles is None
    empty, driver, receipt = _run("empty")
    assert receipt["faces"] == [0, 0] and driver.obstacles is None
    assert empty == default
    built, driver, receipt = _run("column")
    again, _, _ = _run("column")
    assert receipt["solid_cells"] == 4 and driver.obstacles.launches > 0
    assert built != default and built == again


@pytest.mark.parametrize(*_numerics_child.MODES)
def test_identity_holds_under_each_numerics(numerics, exact):
    _cp()
    _numerics_child.run(__file__, ["test_off_is_byte_identical_and_never_loads_the_module",
                                   "test_the_kernels_match_a_float32_replay"], numerics, exact)


# --------------------------------------------------------------------------- mesh identity


def test_a_product_names_its_mesh_and_a_same_size_mesh_is_refused(tmp_path):
    from woof.hex.obstacles import ObstacleSettings, build_coefficients
    from woof.static.buildings import VoronoiGrid, mesh_identity, read_product, write_product

    mesh = _mesh()
    a = mesh.arrays
    ident = mesh_identity(a["latCell"], a["lonCell"], a["areaCell"])
    assert VoronoiGrid.from_mesh(mesh).mesh_identity == ident
    # float32 round-off of the same cells (a resident mesh) is the same mesh
    assert mesh_identity(np.asarray(a["latCell"], np.float32), np.asarray(a["lonCell"], np.float32),
                         np.asarray(a["areaCell"], np.float32)) == ident
    product = _column(mesh, 7, 20.0)
    assert product.receipt["mesh_identity"] == ident
    back = read_product(write_product(tmp_path / "p.nc", product))
    assert back.receipt["mesh_identity"] == ident
    host = _host(mesh)
    host.mesh_identity = ident
    _, _, receipt = build_coefficients(host, product, ObstacleSettings())
    assert receipt["mesh_identity_verified"] is True
    # another mesh with the same nCells: same topology, another radius or another grading
    for other in (_mesh(radius=2.0 * float(mesh.attrs["sphere_radius"])),
                  _mesh_zoomed()):
        assert other.dimensions["nCells"] == mesh.dimensions["nCells"]
        with pytest.raises(ValueError, match="built on another mesh"):
            build_coefficients(host, _column(other, 7, 20.0), ObstacleSettings())


def _mesh_zoomed():
    from woof.verify.cases import hex_obstacles as case

    return case.sphere_mesh(2, 2.0)


def test_a_product_without_an_identity_is_accepted_with_a_warning_and_marked_unverified():
    from woof.hex.obstacles import ObstacleSettings, build_coefficients

    mesh = _mesh()
    product = _column(mesh, 7, 20.0)
    del product.receipt["mesh_identity"]
    host = _host(mesh)
    host.mesh_identity = "a" * 64
    with pytest.warns(UserWarning, match="records no mesh identity"):
        _, _, receipt = build_coefficients(host, product, ObstacleSettings())
    assert receipt["mesh_identity_verified"] is False and receipt["solid_cells"] == 4
    # a host with no cell centres (hand-built) has nothing to compare
    host.mesh_identity = None
    _, _, receipt = build_coefficients(host, _column(mesh, 7, 20.0), ObstacleSettings())
    assert receipt["mesh_identity_verified"] is False


def test_projected_grid_products_carry_no_mesh_identity():
    from woof.static.buildings import CartesianGrid, aggregate, block_raster

    grid = CartesianGrid(4, 4, 10.0, 10.0)
    morph = aggregate([block_raster(4, 4, 10.0, 10.0, [(10, 20, 10, 20, 15.0)])], grid)
    assert "mesh_identity" not in morph.receipt


def test_the_preflight_refuses_a_product_for_another_mesh_before_the_device(tmp_path):
    from woof.hex.obstacles import preflight_product
    from woof.static.buildings import write_product

    mesh, other = _mesh(), _mesh_zoomed()
    path = write_product(tmp_path / "p.nc", _column(other, 7, 20.0))
    with pytest.raises(ValueError, match=r"--obstacle-file .*built on another mesh"):
        preflight_product({"obstacle_file": str(path)}, mesh)
    preflight_product({"obstacle_file": str(path)}, other)
    with pytest.raises(FileNotFoundError):
        preflight_product({"obstacle_file": str(tmp_path / "missing.nc")}, mesh)


def test_the_resident_mesh_identity_is_the_files(tmp_path):
    cp = _cp()
    from woof.hex.obstacles import host_mesh_from_driver
    from woof.static.buildings import mesh_identity
    from woof.verify.cases import hex_obstacles as case

    mesh, driver, _ = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)
    a = mesh.arrays
    assert host_mesh_from_driver(driver).mesh_identity == mesh_identity(
        a["latCell"], a["lonCell"], a["areaCell"])


# --------------------------------------------------------------------------- checkpoint identity


def _carrying(**kw):
    """A driver stand-in whose attached obstacles carry the receipt attach() writes."""
    receipt = dict(obstacle_opt=1, obstacle_file="/a/b.nc", obstacle_solid_fraction=0.5,
                   obstacle_relax_factor=10.0, obstacle_drag_coefficient=0.4,
                   obstacle_wall_z0=0.01, product_sha256="a" * 64, faces=[3, 1])
    receipt.update(kw)
    return SimpleNamespace(obstacles=SimpleNamespace(receipt=receipt))


def test_checkpoint_identity_is_settings_plus_product_bytes_and_absent_when_off():
    from woof.hex import obstacles

    assert obstacles.checkpoint_identity(SimpleNamespace(obstacles=None)) is None
    ident = obstacles.checkpoint_identity(_carrying())
    assert set(ident) == set(obstacles.IDENTITY_KEYS) and ident["product_sha256"] == "a" * 64
    # the product's path and the face counts are not identity; its bytes are
    assert obstacles.checkpoint_identity(_carrying(obstacle_file="/moved.nc", faces=[9, 9])) == ident
    assert obstacles.checkpoint_identity(_carrying(product_sha256="b" * 64)) != ident


def test_a_restart_refuses_other_obstacles_by_name_in_every_direction():
    from woof.hex import obstacles
    from woof.hex.errors import ConfigurationRefusal

    off = SimpleNamespace(obstacles=None)
    on = _carrying()
    carried = obstacles.checkpoint_identity(on)
    obstacles.check_restart_identity(off, None)            # off to off
    obstacles.check_restart_identity(on, carried)          # same obstacles
    obstacles.check_restart_identity(_carrying(obstacle_file="/moved.nc"), carried)
    for run, was, match in ((off, carried, "obstacles off"),      # on to off
                            (on, None, "obstacles off"),          # off to on
                            (_carrying(product_sha256="b" * 64), carried, "product_sha256"),
                            (_carrying(obstacle_relax_factor=4.0), carried, "obstacle_relax_factor=4.0"),
                            (_carrying(obstacle_wall_z0=0.1), carried, "obstacle_wall_z0")):
        with pytest.raises(ConfigurationRefusal, match=match) as info:
            obstacles.check_restart_identity(run, was)
        assert info.value.knob == "obstacle_opt"


def _host_snapshot(driver):
    """What a checkpoint holds of the dycore: host copies of the state and the saved diagnostics."""
    cp = driver.cp
    atmosphere = driver.atmosphere
    state = {name: cp.asnumpy(getattr(atmosphere.state, name)).copy()
             for name in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
    saved = {name: cp.asnumpy(getattr(atmosphere.saved, name)).copy()
             for name in ("theta_m", "exner", "density_perturbation", "rho_theta_perturbation",
                          "pressure_perturbation", "normal_velocity", "vertical_velocity")}
    return state, saved, float(atmosphere.state.time_seconds)


def _restore(driver, snapshot):
    cp = driver.cp
    state, saved, seconds = snapshot
    for name, value in state.items():
        setattr(driver.atmosphere.state, name, cp.asarray(value))
    for name, value in saved.items():
        setattr(driver.atmosphere.saved, name, cp.asarray(value))
    driver.atmosphere.state.time_seconds = seconds


def test_a_restart_continues_bitwise_with_the_same_obstacles_and_is_refused_otherwise():
    """Obstacles hold no state of their own: a checkpoint (state, saved diagnostics, obstacle identity) restored into a
    fresh driver with the same product attached continues word for word like the unbroken run; a restart with the
    obstacles off, on a run that had none, or under other settings is refused before a step is taken."""
    _cp()
    from woof.hex import obstacles
    from woof.hex.errors import ConfigurationRefusal
    from woof.verify.cases import hex_obstacles as case

    def make(settings=None):
        mesh, driver, _ = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)
        if settings is not None:
            obstacles.attach(driver, settings, _column(mesh, 7, 20.0))
        return driver

    def advance(driver, steps):
        for _ in range(steps):
            driver.atmosphere = driver.step_device().atmosphere

    on = obstacles.ObstacleSettings()
    unbroken = make(on)
    advance(unbroken, 6)
    first = make(on)
    advance(first, 3)
    snapshot = _host_snapshot(first)
    carried = obstacles.checkpoint_identity(first)
    assert carried is not None and carried["obstacle_relax_factor"] == 10.0
    resumed = make(on)
    obstacles.check_restart_identity(resumed, carried)
    _restore(resumed, snapshot)
    advance(resumed, 3)
    assert case._state_sha256(resumed) == case._state_sha256(unbroken)
    assert resumed.obstacles.launches == first.obstacles.launches
    # on to off, off to on, and other settings
    with pytest.raises(ConfigurationRefusal, match="obstacle_opt"):
        obstacles.check_restart_identity(make(None), carried)
    with pytest.raises(ConfigurationRefusal, match="obstacle_opt"):
        obstacles.check_restart_identity(resumed, obstacles.checkpoint_identity(make(None)))
    with pytest.raises(ConfigurationRefusal, match="obstacle_drag_coefficient=0.8"):
        obstacles.check_restart_identity(make(obstacles.ObstacleSettings(obstacle_drag_coefficient=0.8)), carried)


def test_the_forecast_checkpoint_carries_the_obstacle_identity_only_when_attached(monkeypatch):
    """download_forecast_checkpoint: the 'obstacles' key exists only on an obstacle run; an off checkpoint keeps its keys."""
    _cp()
    from types import SimpleNamespace

    from woof.hex import obstacles
    from woof.hex.drivers import run_cuda_v841_forecast as forecast
    from woof.verify.cases import hex_obstacles as case

    def checkpoint(attached):
        mesh, driver, _ = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)
        if attached:
            obstacles.attach(driver, obstacles.ObstacleSettings(), _column(mesh, 7, 20.0))
        monkeypatch.setattr(forecast, "N_CELLS", mesh.dimensions["nCells"])
        monkeypatch.setattr(forecast, "N_EDGES", mesh.dimensions["nEdges"])
        monkeypatch.setattr(forecast, "DT_SECONDS", 0.2)
        stack = {"driver": driver, "backend": SimpleNamespace(restart_state=lambda: {})}
        return forecast.download_forecast_checkpoint(stack, step=0, label="f000", valid_time="2000-01-01_00:00:00",
                                                     dynamics_tendencies=None), driver

    off, _ = checkpoint(False)
    on, driver = checkpoint(True)
    assert "obstacles" not in off
    assert set(on) == set(off) | {"obstacles"}
    assert on["obstacles"] == obstacles.checkpoint_identity(driver)
