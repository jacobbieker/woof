"""The graded test sphere closes at every level.

``graded_sphere_mesh`` builds its kites from the Delaunay triangles' cell
corners, edge midpoints and circumcentres.  They tile the triangles and the
Voronoi cells only while every circumcentre lies inside its own triangle.  At
levels 1 and 2 (42 and 162 points) the default factor-12 zoom bent whole
triangles until their circumcentres fell outside: areaCell summed to 1.024x
and 1.054x the sphere and kites were off by up to 30x.  At levels 6 and up
the fixed 1e-3 jitter grew to 6-13 % of the spacing and did the same.  These
tests re-derive the geometry from the stored coordinates and connectivity,
independently of the builder.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from woof.hex import graded_mesh
from woof.hex.graded_mesh import (
    CENTRING_MARGIN,
    DEFAULT_ZOOM,
    graded_sphere_mesh,
    well_centred_zoom,
)
from woof.verify.cases.hex_obstacles import edge_frames, sphere_mesh

RADIUS = 6371220.0


def _xyz(arrays, suffix):
    return np.stack([np.asarray(arrays[a + suffix], np.float64) for a in "xyz"], axis=1)


def _arc(first, second, radius):
    return radius * np.arctan2(
        np.linalg.norm(np.cross(first, second), axis=1), np.einsum("ij,ij->i", first, second)
    )


def _triangle_area(first, second, third):
    triple = np.abs(np.einsum("ij,ij->i", first, np.cross(second, third)))
    denominator = (
        1.0
        + np.einsum("ij,ij->i", first, second)
        + np.einsum("ij,ij->i", second, third)
        + np.einsum("ij,ij->i", third, first)
    )
    return 2.0 * np.arctan2(triple, denominator)


@pytest.mark.parametrize("level", [1, 2, 3, 4, 5])
def test_the_default_mesh_closes(level):
    mesh = graded_sphere_mesh(level=level, dtype=np.float64)
    a, dims = mesh.arrays, mesh.dimensions
    sphere = 4.0 * math.pi * RADIUS**2
    assert dims["nCells"] - dims["nEdges"] + dims["nVertices"] == 2

    area_cell = np.asarray(a["areaCell"], np.float64)
    area_triangle = np.asarray(a["areaTriangle"], np.float64)
    kites = np.asarray(a["kiteAreasOnVertex"], np.float64)
    cells_on_vertex = np.asarray(a["cellsOnVertex"], np.int64)
    assert np.all(kites > 0.0)
    assert abs(area_cell.sum() / sphere - 1.0) < 1.0e-12
    assert abs(area_triangle.sum() / sphere - 1.0) < 1.0e-12

    # Kites sum to their triangle and, gathered by cell, to their cell.
    np.testing.assert_allclose(kites.sum(axis=1), area_triangle, rtol=1.0e-12)
    gathered = np.zeros_like(area_cell)
    np.add.at(gathered, cells_on_vertex.ravel(), kites.ravel())
    np.testing.assert_allclose(gathered, area_cell, rtol=1.0e-12)

    # The dual triangle's area is the spherical triangle on its three cells.
    cells = _xyz(a, "Cell") / RADIUS
    direct = RADIUS**2 * _triangle_area(*(cells[cells_on_vertex[:, k]] for k in range(3)))
    np.testing.assert_allclose(area_triangle, direct, rtol=1.0e-9)

    # Each Voronoi cell's area is the polygon on its vertices (fan from the
    # cell centre, which is inside a well-centred cell).
    vertices = _xyz(a, "Vertex") / RADIUS
    vertices_on_cell = np.asarray(a["verticesOnCell"], np.int64)
    count = np.asarray(a["nEdgesOnCell"], np.int64)
    polygon = np.zeros_like(area_cell)
    for slot in range(vertices_on_cell.shape[1]):
        live = slot < count
        here = vertices_on_cell[live, slot]
        following = np.where(slot + 1 < count[live], slot + 1, 0)
        there = vertices_on_cell[np.flatnonzero(live), following]
        polygon[live] += _triangle_area(cells[live], vertices[here], vertices[there])
    np.testing.assert_allclose(RADIUS**2 * polygon, area_cell, rtol=1.0e-9)

    # Edge lengths are the arcs between the stored centres and vertices.
    cells_on_edge = np.asarray(a["cellsOnEdge"], np.int64)
    vertices_on_edge = np.asarray(a["verticesOnEdge"], np.int64)
    np.testing.assert_allclose(
        np.asarray(a["dcEdge"], np.float64),
        _arc(cells[cells_on_edge[:, 0]], cells[cells_on_edge[:, 1]], RADIUS),
        rtol=1.0e-9,
    )
    np.testing.assert_allclose(
        np.asarray(a["dvEdge"], np.float64),
        _arc(vertices[vertices_on_edge[:, 0]], vertices[vertices_on_edge[:, 1]], RADIUS),
        rtol=1.0e-9,
    )

    construction = mesh.provenance["synthetic_construction"]
    assert construction["centring_margin"] >= CENTRING_MARGIN
    if level >= 3:
        assert construction["zoom"] == DEFAULT_ZOOM
    else:
        assert 1.0 < construction["zoom"] < DEFAULT_ZOOM


@pytest.mark.parametrize("level", [1, 2])
def test_the_float32_mesh_closes_to_storage_precision(level):
    mesh = graded_sphere_mesh(level=level)
    total = np.asarray(mesh.arrays["areaCell"], np.float64).sum()
    assert abs(total / (4.0 * math.pi * RADIUS**2) - 1.0) < 1.0e-6


@pytest.mark.parametrize("level", [6, 7, 8])
@pytest.mark.parametrize("zoom", [1.0, DEFAULT_ZOOM])
def test_fine_levels_are_well_centred(level, zoom):
    points = graded_mesh._graded_points(level, zoom)
    unit, triangles, _corner, vertex_unit = points
    assert graded_mesh._centring_margin(unit, triangles, vertex_unit) >= CENTRING_MARGIN


def test_a_zoom_that_does_not_close_is_refused_by_name():
    with pytest.raises(ValueError, match="not well-centred"):
        graded_sphere_mesh(level=1, zoom=12.0)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_trisk_reconstructs_a_solid_body_wind(level):
    """Thuburn weights from the kites give the tangential component of a
    solid-body wind from its normal components.  Before the fix the worst
    edge was off by 138 % (level 1) and 34 % (level 2)."""

    mesh = sphere_mesh(level=level, zoom=well_centred_zoom(level), radius=1.0)
    a = mesh.arrays
    normal, _east, _north = edge_frames(mesh)
    position = _xyz(a, "Edge")
    position /= np.linalg.norm(position, axis=1)[:, None]
    tangent = np.cross(position, normal)
    wind = np.cross(np.array([0.3, -0.5, 0.8]), position)
    u = np.sum(wind * normal, axis=1)
    expected = np.sum(wind * tangent, axis=1)
    weights = np.asarray(a["weightsOnEdge"], np.float64)
    edges = np.asarray(a["edgesOnEdge"], np.int64)
    count = np.asarray(a["nEdgesOnEdge"], np.int64)
    live = np.arange(weights.shape[1])[None, :] < count[:, None]
    v = np.sum(np.where(live, weights * u[np.where(live, edges, 0)], 0.0), axis=1)
    error = np.abs(v - expected) / np.abs(expected).max()
    assert error.max() < 0.5
    assert np.sqrt(np.mean(error**2)) < 0.15
