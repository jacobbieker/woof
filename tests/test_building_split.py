"""The grey-zone per-building split (woof.static.building_split): every
building goes to exactly one of the resolved and sub-grid products, the
drag and heat budget closes, and both limits are the single products."""
from __future__ import annotations

import json

import numpy as np
import pytest

from woof.static import building_split as bs
from woof.static.buildings import (_CELL_FIELDS, CartesianGrid, aggregate,
                                   block_raster, read_product, urb_param)

SIDE = 3000.0
RES = 4.0


def _city(seed=7):
    """Detached buildings from 8 m to 250 m across on a 3 km square, each
    in its own 300 m slot, so no two touch."""
    rng = np.random.default_rng(seed)
    blocks = []
    for j in range(10):
        for i in range(10):
            size = float(rng.choice([8, 15, 25, 40, 60, 90, 130, 180, 250]))
            h = float(rng.uniform(5.0, 60.0))
            x0 = 300.0 * i + 20.0
            y0 = 300.0 * j + 20.0
            blocks.append((x0, x0 + size, y0, y0 + size * 0.8, h))
    return block_raster(1, 1, SIDE, SIDE, blocks, resolution=RES)


def _grid(dx):
    n = int(round(SIDE / dx))
    return CartesianGrid(n, n, dx, dx)


def _split(raster, grid, min_cells):
    full = aggregate([raster], grid)
    res_r, sub_r, receipt = bs.split_rasters([raster], grid,
                                             min_cells=min_cells)
    return (full, aggregate(res_r, grid), aggregate(sub_r, grid), receipt)


def test_budget_closes_and_every_building_goes_once():
    raster = _city()
    full, res, sub, receipt = _split(raster, _grid(100.0), 2.0)
    assert receipt["buildings"] == 100
    assert 0 < receipt["resolved"] < 100
    assert receipt["resolved"] + receipt["subgrid"] == 100
    report = bs.budget(full, res, sub)
    assert report["closed"], report
    for name, term in report["terms"].items():
        assert term["closure"] <= bs.BUDGET_RTOL, name
        assert 0.0 < term["resolved_share"] < 1.0, name
    np.testing.assert_array_equal(full.sampled_area, res.sampled_area)
    np.testing.assert_array_equal(full.sampled_area, sub.sampled_area)


def test_a_budget_that_double_counts_is_open():
    raster = _city()
    full, res, _, _ = _split(raster, _grid(100.0), 2.0)
    # The whole map handed to both schemes: everything resolved counts twice.
    report = bs.budget(full, res, full)
    assert not report["closed"]
    assert report["terms"]["frontal_x_m2"]["closure"] > 0.1


@pytest.mark.parametrize("min_cells, whole", [(1e9, "subgrid"),
                                              (0.0, "resolved")])
def test_limits_are_the_single_products_word_for_word(min_cells, whole):
    raster = _city()
    grid = _grid(100.0)
    full, res, sub, receipt = _split(raster, grid, min_cells)
    same, empty = (sub, res) if whole == "subgrid" else (res, sub)
    for name in _CELL_FIELDS:
        np.testing.assert_array_equal(getattr(same, name),
                                      getattr(full, name), err_msg=name)
    np.testing.assert_array_equal(urb_param(same), urb_param(full))
    assert not np.any(empty.lambda_p)
    assert not np.any(empty.frontal_x)
    assert receipt[whole] == 100


def test_buildings_sharing_a_wall_are_one_corner_neighbours_two():
    h = np.zeros((40, 40), np.float32)
    h[5:15, 5:15] = 10.0      # 10 x 10 px
    h[5:15, 15:25] = 20.0     # shares an edge: one building, 200 px
    h[15:20, 25:30] = 30.0    # touches only at a corner: its own, 25 px
    from woof.static.buildings import HeightRaster
    raster = HeightRaster(h, 0.0, 40.0, 1.0, 1.0)
    res, sub, counts = bs.split_raster(raster, min_length_m=10.0)
    assert counts == dict(buildings=2, resolved=1, subgrid=1)
    assert np.all(res.height[5:15, 5:25] > 0)
    assert not np.any(res.height[15:20, 25:30])
    assert np.all(sub.height[15:20, 25:30] == 30.0)
    # Unknown stays unknown in both halves; open ground stays open.
    h2 = h.copy()
    h2[30:, 30:] = np.nan
    res, sub, _ = bs.split_raster(HeightRaster(h2, 0.0, 40.0, 1.0, 1.0),
                                  min_length_m=10.0)
    assert np.isnan(res.height[30:, 30:]).all()
    assert np.isnan(sub.height[30:, 30:]).all()
    assert res.height[0, 0] == 0 and sub.height[0, 0] == 0


def test_drag_is_continuous_across_a_50_to_500_m_ladder():
    """Frontal area (the drag both schemes read) and the heat terms are the
    same at every spacing: only their share between the schemes moves, and
    it moves one way, towards the canopy scheme, as the grid coarsens."""
    raster = _city()
    whole, shares = None, []
    for dx in (50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 500.0):
        full, res, sub, _ = _split(raster, _grid(dx), 2.0)
        report = bs.budget(full, res, sub)
        assert report["closed"], (dx, report)
        totals = {k: v["resolved"] + v["subgrid"]
                  for k, v in report["terms"].items()}
        if whole is None:
            whole = totals
        for name, value in totals.items():
            assert value == pytest.approx(whole[name], rel=1e-5), (dx, name)
        shares.append(report["terms"]["frontal_x_m2"]["resolved_share"])
    assert all(a >= b for a, b in zip(shares, shares[1:])), shares
    assert shares[0] > 0.5 and shares[-1] == 0.0, shares


def test_the_split_writes_a_matched_pair(tmp_path):
    from woof.static.buildings_domain import _write_split
    raster = _city()
    grid = _grid(100.0)
    out, sub_out = tmp_path / "resolved.nc", tmp_path / "subgrid.nc"
    receipt = {}
    path, receipt = _write_split([raster], grid, receipt, out, sub_out,
                                 min_cells=2.0, tall_bins=False,
                                 grid_note="test")
    assert path == out
    a, b = read_product(out), read_product(sub_out)
    ra, rb = a.receipt["urban_split"], b.receipt["urban_split"]
    assert ra["pair"] == rb["pair"]
    assert (ra["role"], rb["role"]) == ("resolved", "subgrid")
    assert ra["budget"]["closed"]
    full = aggregate([raster], grid)
    np.testing.assert_allclose(a.lambda_p + b.lambda_p, full.lambda_p,
                               rtol=1e-6, atol=1e-7)
    import netCDF4
    with netCDF4.Dataset(sub_out) as ds:
        np.testing.assert_array_equal(np.asarray(ds["URB_PARAM"][:]),
                                      urb_param(b))
    json.dumps(receipt)  # the CLI prints it
    with pytest.raises(ValueError, match="must differ"):
        _write_split([raster], grid, {}, out, out, min_cells=2.0,
                     tall_bins=False, grid_note="")


def test_split_needs_both_outputs_and_a_wrf_grid():
    from woof.static.buildings_domain import _build
    common = dict(footprints=(), gem15=False, cache_root=None, offline=True,
                  resolution_m=None, storey_height_m=3.0,
                  default_height_m=None, min_area_m2=200.0, grid_note="",
                  urlopen=None, index=None, overture=None,
                  overture_filesystem=None)
    with pytest.raises(ValueError, match="needs both"):
        _build(None, None, None, {}, "x.nc", split_min_cells=2.0, **common)
    with pytest.raises(ValueError, match="hex mesh"):
        _build(None, None, None, {}, "x.nc", split_min_cells=2.0,
               subgrid_output="y.nc", post=lambda m, r: m, **common)
    with pytest.raises(ValueError, match="min_cells"):
        bs.split_rasters([_city()], _grid(100.0), min_cells=-1.0)
