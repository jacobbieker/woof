"""Resolved obstacles on a split grid write the resident words.

obstacle_opt (with obstacle_diffusion_opt and obstacle_heat_opt) used to be
refused by name on [devices] and [tiles] runs: the faces were built from the
full-domain buildings product against the stepped array, and a slab or tile
steps a window of the domain.  Each window now builds its lists from the
domain's product and boundary ring cropped to it
(woof.core.obstacles.configure_window).  These gates run the split on one
card (count = 2 or 4 slabs, ids all 0; and streamed tiles through one
buffer, so a buffer swaps between its tiles' lists) and compare every
carrier word with the resident run.  Buildings sit across both seams and in
the domain's boundary ring.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")


def _product(tmp_path, cfg, monkeypatch):
    """The buildings as an in-memory product behind a stand-in file (the
    NetCDF decoder is a Rust bridge this gate does not need)."""
    from woof.static import buildings
    from woof.static.buildings import CartesianGrid, aggregate, block_raster
    w, h = cfg.nx * cfg.dx, cfg.ny * cfg.dy
    blocks = [(10.0, 40.0, 0.4 * h, 0.6 * h, 30.0),                 # domain ring
              (0.5 * w - 40, 0.5 * w + 30, 0.3 * h, 0.45 * h, 40.0),  # x seam
              (0.2 * w, 0.32 * w, 0.5 * h - 30, 0.5 * h + 40, 55.0),  # y seam
              (0.5 * w - 25, 0.5 * w + 25, 0.5 * h - 25, 0.5 * h + 25, 35.0),
              (0.7 * w, 0.8 * w, 0.65 * h, 0.75 * h, 25.0)]
    morph = aggregate([block_raster(cfg.nx, cfg.ny, cfg.dx, cfg.dy, blocks)],
                      CartesianGrid(cfg.nx, cfg.ny, cfg.dx, cfg.dy))
    path = tmp_path / "buildings.nc"
    path.write_bytes(b"woof-buildings.v1 stand-in")
    monkeypatch.setattr(buildings, "read_product", lambda _path: morph)
    return str(path)


def _obstacle_cfg(cfg, tmp_path, monkeypatch):
    # Flat ground: the gates' real terrain is drawn for 12 km cells and is
    # a cliff at 10 m.
    from tilestream import harness
    geography = harness.make_geography
    monkeypatch.setattr(harness, "make_geography",
                        lambda c, **kw: geography(c, **{**kw, "terrain": False}))
    return replace(cfg, dx=10.0, dy=10.0, dt=0.02, time_step_sound=4, ra_physics=0, terrain_opt=0,
                   ztop=1000.0, use_adaptive_time_step=False,
                   diff_opt=2, km_opt=2, bl_pbl_physics=0,
                   obstacle_opt=1, obstacle_file=_product(tmp_path, replace(cfg, dx=10.0, dy=10.0), monkeypatch),
                   obstacle_diffusion_opt=1, obstacle_heat_opt=1,
                   obstacle_wall_temperature=306.0, obstacle_roof_temperature=312.0)


def _spy(monkeypatch):
    from woof.core import obstacles
    seen = []
    attach = obstacles.attach

    def recorded(state, cfg, morph=None):
        faces = attach(state, cfg, morph)
        seen.append((getattr(state, "_obstacle_window", None),
                     0 if faces is None else faces.total))
        return faces
    monkeypatch.setattr(obstacles, "attach", recorded)
    return seen


@requires_gpu
@pytest.mark.parametrize("grid,mode", [((1, 2), "threads"), ((2, 2), "threads"),
                                       ((2, 1), "sequential")])
def test_split_obstacles_write_the_resident_words(grid, mode, tmp_path, monkeypatch):
    from tilestream.ranks_gate import config, integrate
    seen = _spy(monkeypatch)
    cfg = _obstacle_cfg(config(64, 64, 12), tmp_path, monkeypatch)
    result = integrate(cfg, grid=grid, mode=mode, nsteps=6, devices=[0], change_live=False)
    assert result["differing"] == [] and result["scalar_equal"]
    assert result["resident_digest"] == result["ranked_digest"]
    resident = [total for window, total in seen if window is None]
    windows = {window: total for window, total in seen if window is not None}
    assert resident and resident[0] > 0
    assert len(windows) == grid[0] * grid[1] and all(windows.values())


@pytest.mark.gpu
def test_streamed_obstacles_write_the_resident_words(tmp_path, monkeypatch):
    from woof.core import streaming
    from woof.core.dycore import step
    from tilestream import physics_inventory, test_join as join
    seen = _spy(monkeypatch)
    cfg = _obstacle_cfg(join.join_cfg(nx=72, ny=72, nz=12, rung="dry"), tmp_path, monkeypatch)
    first, _ = join.build_domain(cfg, warmup=0)
    last, _ = join.build_domain(cfg, seed=join.SEED + 1, warmup=0)
    edges = join.domain_boundaries(cfg, first, last, seconds=3600.0)
    whole, _ = join.build_domain(cfg, boundaries=edges, warmup=0)
    cut, _ = join.build_domain(cfg, boundaries=edges, warmup=0)
    options = streaming.StreamingOptions(mode="on", tile_nx=36, tile_ny=36, nbuffers=1,
                                         store="host", max_redundancy=False)
    node = SimpleNamespace(parent=None, cfg=SimpleNamespace(grid_id=1))
    tiles = streaming.make_stepper(cut, cfg, options, build=streaming.prepared_domain_builder(node))
    resident = streaming.make_stepper(whole, cfg, streaming.OFF)
    for _ in range(4):
        resident(whole, cfg, refl_10cm_due=False)
        tiles(cut, cfg, refl_10cm_due=False)
    cp.cuda.get_current_stream().synchronize()
    expected = physics_inventory.carrier_inventory(whole)
    assert [name for name, value in expected.items()
            if cp.asnumpy(value).tobytes() != np.asarray(tiles.store[name]).tobytes()] == []
    windows = {window for window, total in seen if window is not None and total}
    assert len(windows) == 4
    # One attach per tile: the buffer keeps each tile's lists.
    assert sum(1 for window, _ in seen if window is not None) == 4


@requires_gpu
def test_the_gate_fires_when_seam_buildings_are_dropped(tmp_path, monkeypatch):
    """Control: windows that keep each slab's own edge ring (the seam
    buildings dropped) no longer write the resident words."""
    from woof.core import obstacles
    from tilestream.ranks_gate import config, integrate
    cfg = _obstacle_cfg(config(64, 64, 12), tmp_path, monkeypatch)

    def own_ring(window, ring):
        keep = np.zeros((window.cny, window.cnx), bool)
        keep[ring[0]:window.cny - ring[0], ring[1]:window.cnx - ring[1]] = True
        return keep
    monkeypatch.setattr(obstacles, "window_keep", own_ring)
    with pytest.raises(AssertionError, match="differ from resident"):
        integrate(cfg, grid=(1, 2), mode="threads", nsteps=6, devices=[0], change_live=False)
