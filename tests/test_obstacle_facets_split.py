"""The facet energy balance (obstacle_heat_opt = 2) on a split grid writes
the resident words.

Each slab or tile builds its window's facets with the domain's keys and
marches their rays over the whole domain's solid mask and level heights
(woof.core.obstacle_facets.domain_heights, attach_geometry), so a window's
owned facets see the shadows and sky of the resident run.  The gates run
the split on one card (two or four slabs; a streamed buffer serving four
tiles) under a prescribed sun and sky, compare every carrier word with the
resident run, and gather the windows' owned facet records to the resident
records' bytes.  A split checkpoint written half way and resumed (records
gathered by face and handed back to every window) continues to the same
words.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")

_SUN = dict(direction=(-0.6, -0.3, 0.74), direct_horizontal=450.0,
            diffuse=120.0, ground_albedo=0.2)
_SKY = dict(sky=330.0, ground_temperature=300.0, ground_emissivity=0.95)


def _facet_cfg(cfg, tmp_path, monkeypatch):
    import test_ranked_obstacles_gpu as base
    cfg = base._obstacle_cfg(cfg, tmp_path, monkeypatch)
    return replace(cfg, obstacle_heat_opt=2, obstacle_indoor_temperature=297.0,
                   obstacle_wall_temperature=303.0, obstacle_roof_temperature=309.0,
                   obstacle_wall_material="brick")


def _spy(monkeypatch):
    """Every attached Facets with its window, under the prescribed sun."""
    from woof.core import obstacle_facets
    seen = []
    attach = obstacle_facets.attach

    def recorded(state, cfg, cells, **kw):
        facets = attach(state, cfg, cells, **kw)
        if facets is not None:
            facets.sun_override, facets.lw_override = _SUN, _SKY
            seen.append((kw.get("window"), facets))
        return facets
    monkeypatch.setattr(obstacle_facets, "attach", recorded)
    return seen


def _records_match(seen):
    from woof.core import obstacle_facets
    resident = [f for w, f in seen if w is None][-1]
    latest = {}
    for window, facets in seen:
        if window is not None:
            latest[window] = facets
    assert latest
    parts = []
    for facets in latest.values():
        records = facets.records()
        parts.append({n: v[facets.owned] for n, v in records.items()})
    gathered = obstacle_facets.gather(parts)
    want = resident.records()
    for name in want:
        assert np.array_equal(np.asarray(gathered[name]).view(np.uint8),
                              np.asarray(want[name]).view(np.uint8)), name
    lit = cp.asnumpy(resident.lit).astype(bool) if getattr(resident, "lit", None) is not None else None
    assert lit is not None and lit.any() and not lit.all()
    return int(want["key"].size)


@requires_gpu
@pytest.mark.parametrize("grid,mode", [((1, 2), "threads"), ((2, 2), "threads"),
                                       ((2, 1), "sequential")])
def test_split_facets_write_the_resident_words(grid, mode, tmp_path, monkeypatch):
    from tilestream.ranks_gate import config, integrate
    seen = _spy(monkeypatch)
    cfg = _facet_cfg(config(64, 64, 12), tmp_path, monkeypatch)
    result = integrate(cfg, grid=grid, mode=mode, nsteps=6, devices=[0], change_live=False)
    assert result["differing"] == [] and result["scalar_equal"]
    assert result["resident_digest"] == result["ranked_digest"]
    assert _records_match(seen) > 0


@requires_gpu
def test_split_facet_checkpoint_resumes_to_the_resident_words(tmp_path, monkeypatch):
    from tilestream.ranks_gate import config, integrate
    seen = _spy(monkeypatch)
    cfg = _facet_cfg(config(64, 64, 12), tmp_path, monkeypatch)
    result = integrate(cfg, grid=(1, 2), mode="threads", nsteps=6, devices=[0],
                       change_live=False, restart_path=tmp_path / "split.npz")
    assert result["differing"] == [] and result["scalar_equal"]
    assert result["resident_digest"] == result["ranked_digest"]
    assert _records_match(seen) > 0


@pytest.mark.gpu
def test_streamed_facets_write_the_resident_words(tmp_path, monkeypatch):
    from woof.core import streaming
    from tilestream import physics_inventory, test_join as join
    import test_ranked_obstacles_gpu as base
    seen = _spy(monkeypatch)
    cfg = _facet_cfg(join.join_cfg(nx=72, ny=72, nz=12, rung="dry"), tmp_path, monkeypatch)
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
    assert _records_match(seen) > 0
    del base
