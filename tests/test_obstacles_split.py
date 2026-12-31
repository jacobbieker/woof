"""Resolved obstacles on a split (multi-card or streamed) grid.

A split run steps each slab or tile as a window of the domain.  The window's
obstacle masks are the domain's, cropped: the buildings product and the
domain's boundary ring are cut to the window (woof.core.obstacles.
configure_window), so a building at a seam is kept and one in the domain's
ring is dropped, as in the resident run.  The window's array never wraps, so
its outermost faces clamp, as every stencil does at a seam; the halo is many
cells wide, so owned cells never see that.  These host tests hold the
cropped masks to the domain's on every face and cell but the window's
outermost ring; tests/test_ranked_obstacles_gpu.py holds the split run's
words to the resident run's.
"""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from woof.config import RunConfig
from woof.core import obstacle_diffusion, obstacle_scalars, obstacles
from woof.static.buildings import CartesianGrid, aggregate, block_raster

NX, NY, NZ = 24, 18, 10


def _cfg(**overrides):
    values = dict(nx=NX, ny=NY, nz=NZ, dx=10.0, dy=10.0, ztop=200.0, dt=0.1,
                  run_seconds=0.0, km_opt=2, bl_pbl_physics=0,
                  sf_sfclay_physics=0, moist=False, mp_physics=0, isfflx=0,
                  obstacle_opt=1, obstacle_file="unused.nc",
                  obstacle_heat_opt=1, obstacle_wall_temperature=305.0,
                  obstacle_roof_temperature=310.0)
    values.update(overrides)
    return RunConfig(**values)


def _morph(cfg):
    blocks = [(0.0, 30.0, 40.0, 70.0, 25.0),        # in the ring (specified)
              (100.0, 140.0, 60.0, 100.0, 45.0),    # across the x seam
              (170.0, 200.0, 20.0, 50.0, 18.0),
              (60.0, 90.0, 120.0, 150.0, 60.0),     # across the y seam
              (215.0, 240.0, 150.0, 180.0, 30.0)]   # corner, periodic wrap
    return aggregate([block_raster(cfg.nx, cfg.ny, cfg.dx, cfg.dy, blocks)],
                     CartesianGrid(cfg.nx, cfg.ny, cfg.dx, cfg.dy))


def _z_w(cfg):
    z = np.linspace(0.0, cfg.ztop, cfg.nz + 1) ** 1.1 / cfg.ztop ** 0.1
    return np.broadcast_to(z[:, None, None], (cfg.nz + 1, cfg.ny, cfg.nx))


def _dense(faces, shape):
    flat, a, b = faces
    out = np.zeros((2,) + shape, np.float32)
    out[0].reshape(-1)[flat] = a
    out[1].reshape(-1)[flat] = b
    return out


def _arrays(morph, z_w, cfg, periodic, ring):
    nz, ny, nx = z_w.shape[0] - 1, z_w.shape[1], z_w.shape[2]
    fu, fv, fw, _ = obstacles.build_coefficients(
        morph, z_w, cfg, periodic_x=periodic, periodic_y=periodic, ring=ring)
    _, solid, _ = obstacles._solid_cells(morph, z_w, cfg, ring)
    heat = obstacles.build_heat_cells(morph, z_w, cfg, periodic_x=periodic,
                                      periodic_y=periodic, ring=ring)
    heated = np.zeros((nz, ny, nx, 5), np.float32)
    heated.reshape(-1, 5)[heat.cell] = heat.ts
    return dict(u=_dense(fu, (nz, ny, nx + 1)), v=_dense(fv, (nz, ny + 1, nx)),
                w=_dense(fw, (nz + 1, ny, nx)), solid=solid, heat=heated)


def _windows(cfg, periodic, halo=3):
    """2 x 2 windows: interior halves grown by the halo (wrapping on a
    periodic axis, clamped into the domain on an open one)."""
    out = []
    for j0, j1 in ((0, NY // 2), (NY // 2, NY)):
        for i0, i1 in ((0, NX // 2), (NX // 2, NX)):
            if periodic:
                cj0, cny, ci0, cnx = j0 - halo, j1 - j0 + 2 * halo, i0 - halo, i1 - i0 + 2 * halo
            else:
                cj0, ci0 = max(0, j0 - halo), max(0, i0 - halo)
                cny, cnx = min(NY, j1 + halo) - cj0, min(NX, i1 + halo) - ci0
            out.append(obstacles.ObstacleWindow(cj0, ci0, cny, cnx, NY, NX))
    return out


def _crop(array, window, stagger_y=0, stagger_x=0):
    jj = np.arange(window.cj0, window.cj0 + window.cny + stagger_y)
    ii = np.arange(window.ci0, window.ci0 + window.cnx + stagger_x)
    ny, nx = array.shape[-2], array.shape[-1]
    # A face index equal to the domain extent is the closing face; on a
    # periodic axis the window's faces wrap like its cells.
    jj = jj % (ny - stagger_y) if window.cj0 < 0 or jj[-1] >= ny else jj
    ii = ii % (nx - stagger_x) if window.ci0 < 0 or ii[-1] >= nx else ii
    return array[..., jj[:, None], ii[None, :]]


@pytest.mark.parametrize("specified", [True, False])
def test_window_masks_are_the_domain_masks_inside_the_window(specified):
    lateral = dict(specified=True, spec_bdy_width=5) if specified else {}
    cfg = _cfg(**lateral)
    morph = _morph(cfg)
    z_w = _z_w(cfg)
    periodic = not specified
    ring = obstacles._boundary_ring(cfg)
    domain = _arrays(morph, z_w, cfg, periodic, ring)
    assert domain["solid"].sum() > 0
    seen_solid = 0
    for window in _windows(cfg, periodic):
        wz = np.broadcast_to(z_w[:, :1, :1], (cfg.nz + 1, window.cny, window.cnx))
        got = _arrays(obstacles.window_morphology(morph, window), wz, cfg, False,
                      obstacles.window_keep(window, ring))
        inner = (slice(None), slice(1, -1), slice(1, -1))
        for name, (sy, sx) in dict(u=(0, 1), v=(1, 0), w=(0, 0), solid=(0, 0)).items():
            want = _crop(domain[name], window, sy, sx)
            np.testing.assert_array_equal(got[name][(Ellipsis,) + inner[1:]],
                                          want[(Ellipsis,) + inner[1:]], err_msg=name)
        want_heat = _crop(np.moveaxis(domain["heat"], -1, 0), window)
        np.testing.assert_array_equal(np.moveaxis(got["heat"], -1, 0)[..., 1:-1, 1:-1],
                                      want_heat[..., 1:-1, 1:-1])
        seen_solid += got["solid"][:, 1:-1, 1:-1].sum()
    assert seen_solid >= domain["solid"].sum()


def test_ring_buildings_are_dropped_and_seam_buildings_kept():
    cfg = _cfg(specified=True, spec_bdy_width=5)
    morph = _morph(cfg)
    ring = obstacles._boundary_ring(cfg)
    west = obstacles.ObstacleWindow(0, 0, NY, NX // 2 + 3, NY, NX)
    keep = obstacles.window_keep(west, ring)
    assert not keep[:, :ring[1]].any() and keep[ring[0]:NY - ring[0], ring[1]:].all()
    z_w = np.broadcast_to(_z_w(cfg)[:, :1, :1], (cfg.nz + 1, NY, west.cnx))
    _, solid, _ = obstacles._solid_cells(obstacles.window_morphology(morph, west),
                                         z_w, cfg, keep)
    assert solid[:, :, :ring[1]].sum() == 0          # the ring building
    assert solid[:, :, NX // 2:].sum() > 0           # the seam building's east half


def test_diffusion_and_chem_lists_agree_inside_the_window():
    cfg = _cfg(specified=True, spec_bdy_width=5)
    morph = _morph(cfg)
    z_w = _z_w(cfg)
    ring = obstacles._boundary_ring(cfg)
    _, solid, _ = obstacles._solid_cells(morph, z_w, cfg, ring)
    whole = obstacle_diffusion.build(solid > 0, periodic_x=False, periodic_y=False)
    for window in _windows(cfg, False):
        wz = np.broadcast_to(z_w[:, :1, :1], (cfg.nz + 1, window.cny, window.cnx))
        _, wsolid, _ = obstacles._solid_cells(
            obstacles.window_morphology(morph, window), wz, cfg,
            obstacles.window_keep(window, ring))
        part = obstacle_diffusion.build(wsolid > 0, periodic_x=False, periodic_y=False)
        for faces, whole_faces, sy, sx in ((part.x_faces, whole.x_faces, 0, 1),
                                           (part.y_faces, whole.y_faces, 1, 0)):
            shape = (NZ, window.cny + sy, window.cnx + sx)
            got = np.zeros(shape, bool)
            got.reshape(-1)[faces] = True
            want = np.zeros((NZ, NY + sy, NX + sx), bool)
            want.reshape(-1)[whole_faces] = True
            np.testing.assert_array_equal(got[:, 1:-1, 1:-1],
                                          _crop(want, window, sy, sx)[:, 1:-1, 1:-1])
        walls = obstacle_scalars.build(wsolid > 0, periodic_x=False, periodic_y=False)
        assert walls.count == int(wsolid.sum())


def test_configure_window_keeps_each_windows_lists():
    cfg = SimpleNamespace(obstacle_opt=1)
    state = SimpleNamespace()
    spec = lambda ci0: SimpleNamespace(cj0=0, ci0=ci0, cny=8, cnx=10, ny=8, nx=16)
    obstacles.configure_window(state, spec(0), cfg)
    assert state._obstacles is False
    first = state._obstacle_window
    state._obstacles, state._obstacles_receipt = "faces-a", {"a": 1}
    state._obstacle_heat = state._obstacle_scalars = state._obstacle_diffusion = None
    obstacles.configure_window(state, spec(6), cfg)
    assert state._obstacles is False and state._obstacle_window != first
    state._obstacles = "faces-b"
    obstacles.configure_window(state, spec(0), cfg)
    assert state._obstacles == "faces-a" and state._obstacles_receipt == {"a": 1}
    obstacles.configure_window(state, spec(6), cfg)
    assert state._obstacles == "faces-b"


def test_configure_window_is_nothing_when_off():
    state = SimpleNamespace()
    obstacles.configure_window(state, SimpleNamespace(), SimpleNamespace(obstacle_opt=0))
    assert vars(state) == {}
