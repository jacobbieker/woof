"""Latitude/longitude fields on hex cells by shared area (woof.hex.cell_overlap)."""
from __future__ import annotations

import numpy as np
import pytest

from woof.hex.cell_overlap import EARTH_RADIUS_M, Overlap, SourceGrid


def _polygons(level, turn=0.3):
    """An icosahedral mesh as mesh_polygons gives it, turned so that no vertex or edge lies on a source line."""
    from scipy.spatial import SphericalVoronoi
    from _les_mesh import _icosahedral_points
    a, b = turn, 0.7 * turn
    spin = (np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]))
    points = _icosahedral_points(level) @ spin.T
    sphere = SphericalVoronoi(points, radius=1.0)
    sphere.sort_vertices_of_regions()
    width = max(map(len, sphere.regions))
    corners = np.array([list(r) + [r[-1]] * (width - len(r)) for r in sphere.regions])
    v = sphere.vertices
    return {"latitude": np.arcsin(np.clip(v[:, 2], -1, 1)), "longitude": np.arctan2(v[:, 1], v[:, 0]) % (2 * np.pi),
            "corners": corners, "count": np.array(list(map(len, sphere.regions))),
            "area_m2": sphere.calculate_areas() * EARTH_RADIUS_M ** 2, "radius_m": EARTH_RADIUS_M}, points


def _grid(rows, columns, west=-180.0):
    return SourceGrid(np.linspace(-90, 90, rows + 1), west + np.linspace(0, 360, columns + 1))


@pytest.mark.parametrize("rows,columns,west", [(180, 360, -180.0), (12, 18, 0.0), (90, 144, -181.25)])
def test_a_global_mesh_receives_the_whole_source(rows, columns, west):
    polygons, _ = _polygons(3)
    grid = _grid(rows, columns, west)
    flux = np.random.default_rng(1).random(grid.shape) ** 4
    remap = Overlap(grid, polygons, block=100)
    totals = remap.totals(flux)
    assert totals["on_the_cells"] == pytest.approx(totals["source_whole_grid"], rel=1e-12)
    assert totals["largest_share_of_a_box"] == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(remap.covered, 1.0, rtol=1e-11)
    # Flux times the mesh's own cell area gives the amount back.
    assert np.sum(remap.flux(flux) * remap.cell_area_m2) == pytest.approx(totals["on_the_cells"], rel=1e-14)
    np.testing.assert_allclose(remap.mean(np.ones(grid.shape))[0], 1.0, rtol=1e-12)


def test_each_cells_share_matches_a_count_of_points():
    """The cells are Voronoi cells: a point belongs to the nearest centre. Counting points knows nothing of the weights."""
    from scipy.spatial import cKDTree
    polygons, centres = _polygons(2)
    grid = _grid(9, 12)
    remap = Overlap(grid, polygons)
    lat, lon = np.meshgrid(np.arcsin((np.arange(1800) + 0.5) / 900 - 1), np.radians(-180 + (np.arange(3600) + 0.5) / 10),
                           indexing="ij")
    near = cKDTree(centres).query(np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), -1)
                                  .reshape(-1, 3))[1]
    box = (np.floor((np.degrees(lat) + 90) / 20).astype(int) * 12 + np.floor((np.degrees(lon) + 180) / 30).astype(int))
    counted = np.zeros((remap.cells, 108))
    np.add.at(counted, (near, box.reshape(-1)), 4 * np.pi / lat.size)
    shared = np.zeros_like(counted)
    np.add.at(shared, (remap.cell, remap.box), remap.area)
    cell = polygons["area_m2"] / EARTH_RADIUS_M ** 2
    assert np.max(np.abs(shared - counted) / cell[:, None]) < 0.004


def test_a_regional_mesh_keeps_what_lies_under_it_and_a_regional_source_says_what_it_covers():
    polygons, centres = _polygons(4)
    region = {**polygons, **{k: polygons[k][centres[:, 0] < -0.8] for k in ("corners", "count", "area_m2")}}
    grid = _grid(180, 360)
    flux = np.random.default_rng(2).random(grid.shape)
    whole, part = Overlap(grid, polygons).integral(flux), Overlap(grid, region).integral(flux)
    np.testing.assert_allclose(part, whole[centres[:, 0] < -0.8], rtol=1e-12)
    # The region lies across the date line; a source given on 90..270 degrees covers it, one that ends early does not.
    east = SourceGrid(np.linspace(-90, 90, 181), np.linspace(90, 270, 181))
    np.testing.assert_allclose(Overlap(east, region).integral(np.roll(flux, 90, axis=1)[:, 0:180] * 0 + 2.0),
                               Overlap(grid, region).integral(np.full(grid.shape, 2.0)), rtol=1e-11)
    short = Overlap(SourceGrid(np.linspace(-90, 90, 181), np.linspace(90, 180, 91)), region).covered
    assert short.min() < 0.01 and short.max() > 0.99


def test_a_weighted_mean_reads_only_the_boxes_that_count():
    polygons, _ = _polygons(3)
    grid = _grid(180, 360)
    weight = (np.random.default_rng(3).random(grid.shape) > 0.7).astype(float)
    weight[:60] = 0.0
    field = np.where(weight > 0, 5.0, np.nan)
    value, area = Overlap(grid, polygons).mean(field, weight)
    assert np.isnan(value[area == 0]).all() and (area == 0).any()
    np.testing.assert_allclose(value[area > 0], 5.0, rtol=1e-12)


def test_a_grid_that_runs_backwards_is_refused():
    with pytest.raises(ValueError, match="latitude must be one increasing row"):
        SourceGrid.from_centres(np.linspace(90, -90, 19), np.arange(0.0, 360.0, 10.0))
    made = SourceGrid.from_centres(np.arange(-89.95, 90, 0.1), np.arange(-179.95, 180, 0.1))
    assert made.shape == (1800, 3600) and made.periodic and made.latitude_edges[0] == pytest.approx(-90.0)


def test_single_precision_centres_still_close_the_turn():
    for west in (-179.95, 0.05):
        made = SourceGrid.from_centres(np.linspace(-89.95, 89.95, 1800).astype("f4"),
                                       (west + np.arange(3600) * 0.1).astype("f4"))
        assert made.periodic and np.ptp(made.longitude_edges) == pytest.approx(360.0, abs=1e-9)


def test_a_cell_over_the_pole_under_half_a_turn_of_source():
    ring = np.radians(np.arange(6) * 60.0 + 10.0)
    cap = {"latitude": np.radians(np.full(6, 80.0)), "longitude": ring, "corners": np.arange(6)[None],
           "count": np.array([6]), "area_m2": np.array([1.0]), "radius_m": EARTH_RADIUS_M}
    half = SourceGrid(np.linspace(-90, 90, 19), np.linspace(-90, 90, 19))
    assert Overlap(half, cap).covered[0] == pytest.approx(0.5, abs=1e-9)
