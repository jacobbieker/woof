"""``woof hex mesh-export`` writes the cells of a hex mesh as SCRIP and ESMF files that describe the same polygons.

ESMF 8.9 itself read both files of a global and a limited-area mesh (28 Dec 2026): it found the areas written here to
3e-6 a cell and carried a constant field both ways to the last bit. These tests hold the files to that content without
needing ESMF."""
import math

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
spatial = pytest.importorskip("scipy.spatial")

from woof.hex import mesh_export

WIDTH = 10


def _grid(path, *, radius=6371229.0, clockwise=(), cells=None, **changes):
    """A Voronoi mesh of 300 points as an MPAS grid file; ``cells`` keeps only those (a limited area)."""
    i = np.arange(300) + 0.5
    z = 1.0 - 2.0 * i / 300
    lon = (math.pi * (1.0 + 5 ** 0.5) * i) % (2.0 * math.pi)
    xyz = np.stack((np.sqrt(1 - z * z) * np.cos(lon), np.sqrt(1 - z * z) * np.sin(lon), z), axis=-1)
    voronoi = spatial.SphericalVoronoi(xyz)
    voronoi.sort_vertices_of_regions()
    areas = voronoi.calculate_areas()
    keep = np.arange(300) if cells is None else np.asarray(cells)
    rows = np.zeros((len(keep), WIDTH), np.int32)
    count = np.zeros(len(keep), np.int32)
    for k, c in enumerate(keep):
        ring = list(voronoi.regions[c])
        p = voronoi.vertices[ring]
        if np.dot(np.cross(p[1] - p[0], p[2] - p[1]), xyz[c]) < 0:
            ring = ring[::-1]
        if k in clockwise:
            ring = ring[::-1]
        count[k] = len(ring)
        rows[k, :len(ring)] = np.asarray(ring) + 1
    v = voronoi.vertices
    fields = {"latCell": np.arcsin(z)[keep], "lonCell": lon[keep], "areaCell": areas[keep] * radius ** 2,
              "latVertex": np.arcsin(v[:, 2]), "lonVertex": np.arctan2(v[:, 1], v[:, 0]) % (2 * math.pi),
              "verticesOnCell": rows, "nEdgesOnCell": count, "landmask": (np.arange(len(keep)) % 3 == 0).astype(np.int32)}
    fields.update(changes)
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as f:
        f.on_a_sphere, f.sphere_radius = "YES", radius
        for name, size in (("nCells", len(keep)), ("nVertices", len(v)), ("maxEdges", WIDTH)):
            f.createDimension(name, size)
        for name, value in fields.items():
            dims = ("nVertices",) if name.endswith("Vertex") else ("nCells", "maxEdges")[:value.ndim]
            f.createVariable(name, value.dtype, dims)[:] = value
    return path


def _read(path):
    with netCDF4.Dataset(path) as f:
        f.set_auto_mask(False)
        return {name: f[name][:] for name in f.variables}


def _solid_angle(lat, lon):
    """Area of convex polygons from their corners alone (degrees), by the fan about the first corner."""
    p = mesh_export._unit(np.radians(lat), np.radians(lon))
    return mesh_export._triangles(p[:, 0], p).sum(axis=1)


def _centres(grid, scrip, esmf=None):
    g = _read(grid)
    lat, lon = np.degrees(g["latCell"]), np.degrees(g["lonCell"])
    np.testing.assert_array_equal(scrip["grid_center_lat"], lat)
    np.testing.assert_array_equal(scrip["grid_center_lon"], lon)
    if esmf is not None:
        np.testing.assert_array_equal(esmf["centerCoords"], np.stack((lon, lat), axis=-1))


@pytest.mark.parametrize("cells", [None, np.arange(40, 90)], ids=["global", "limited-area"])
def test_both_files_hold_the_same_counter_clockwise_polygons(tmp_path, cells):
    grid = _grid(tmp_path / "g.nc", cells=cells)
    receipt = mesh_export.export_mesh(grid, scrip=tmp_path / "s.nc", esmf=tmp_path / "e.nc")
    s, e = _read(tmp_path / "s.nc"), _read(tmp_path / "e.nc")
    assert s["grid_dims"].tolist() == [receipt["cells"]]
    np.testing.assert_allclose(_solid_angle(s["grid_corner_lat"], s["grid_corner_lon"]), s["grid_area"], rtol=1e-10)
    np.testing.assert_array_equal(s["grid_area"], e["elementArea"])
    _centres(grid, s, e)
    for k in range(receipt["cells"]):
        n = e["numElementConn"][k]
        assert (e["elementConn"][k, :n] >= 1).all() and (e["elementConn"][k, n:] == -1).all()
        nodes = e["nodeCoords"][e["elementConn"][k, :n] - 1]
        np.testing.assert_array_equal(nodes[:, 0], s["grid_corner_lon"][k, :n])
        np.testing.assert_array_equal(nodes[:, 1], s["grid_corner_lat"][k, :n])
        assert (s["grid_corner_lat"][k, n:] == s["grid_corner_lat"][k, n - 1]).all()
    assert (s["grid_imask"] == 1).all() and (e["elementMask"] == 1).all()
    if cells is None:
        assert s["grid_area"].sum() == pytest.approx(4 * math.pi, rel=1e-12)


def test_a_clockwise_row_is_turned_and_the_radius_and_block_size_do_not_matter(tmp_path):
    mesh_export.export_mesh(_grid(tmp_path / "g.nc"), scrip=tmp_path / "s.nc")
    wanted = _read(tmp_path / "s.nc")
    grid = _grid(tmp_path / "unit.nc", radius=1.0, clockwise=(3, 77))
    receipt = mesh_export.export_mesh(grid, scrip=tmp_path / "t.nc", esmf=tmp_path / "u.nc", block=37)
    _centres(grid, _read(tmp_path / "t.nc"), _read(tmp_path / "u.nc"))
    assert receipt["corners_reversed"] == 2
    got = _read(tmp_path / "t.nc")
    np.testing.assert_allclose(got["grid_area"], wanted["grid_area"], rtol=1e-13)
    assert (_solid_angle(got["grid_corner_lat"], got["grid_corner_lon"]) > 0).all()
    for k in (3, 77):   # the same corners, the ring started elsewhere
        np.testing.assert_array_equal(np.unique(got["grid_corner_lat"][k]), np.unique(wanted["grid_corner_lat"][k]))
    rest = np.setdiff1d(np.arange(300), (3, 77))
    np.testing.assert_array_equal(got["grid_corner_lon"][rest], wanted["grid_corner_lon"][rest])


def test_the_mask_follows_the_field_named(tmp_path):
    grid = _grid(tmp_path / "g.nc")
    mesh_export.export_mesh(grid, scrip=tmp_path / "s.nc", esmf=tmp_path / "e.nc", mask_field="landmask",
                            mask_file=_grid(tmp_path / "static.nc"))
    expected = (np.arange(300) % 3 == 0).astype(int)
    np.testing.assert_array_equal(_read(tmp_path / "s.nc")["grid_imask"], expected)
    np.testing.assert_array_equal(_read(tmp_path / "e.nc")["elementMask"], expected)
    with pytest.raises(mesh_export.MeshExportRefusal, match="no field lakes"):
        mesh_export.export_mesh(grid, scrip=tmp_path / "x.nc", mask_field="lakes")
    whole = _read(grid)
    other = _grid(tmp_path / "other.nc", latCell=whole["latCell"][::-1], lonCell=whole["lonCell"][::-1])
    with pytest.raises(mesh_export.MeshExportRefusal, match="another mesh"):
        mesh_export.export_mesh(grid, scrip=tmp_path / "x.nc", mask_field="landmask", mask_file=other)


def test_a_mesh_that_would_be_written_wrong_is_refused_and_leaves_no_file(tmp_path):
    out = tmp_path / "s.nc"
    wrong_area = _grid(tmp_path / "a.nc", areaCell=np.full(300, 4 * math.pi / 300))   # unit-sphere areas, metres radius
    with pytest.raises(mesh_export.MeshExportRefusal, match="same units"):
        mesh_export.export_mesh(wrong_area, scrip=out)
    assert not out.exists() and not list(tmp_path.glob("*.partial"))
    older = tmp_path / "older.nc"
    older.write_bytes(b"kept")
    with pytest.raises(mesh_export.MeshExportRefusal, match="same units"):    # found only after all cells are written
        mesh_export.export_mesh(wrong_area, scrip=older, esmf=out, clobber=True)
    assert older.read_bytes() == b"kept" and not out.exists() and not list(tmp_path.glob("*.partial"))
    grid = _grid(tmp_path / "g.nc")
    with netCDF4.Dataset(grid, "a") as f:
        f["verticesOnCell"][5, 0] = 0
    with pytest.raises(mesh_export.MeshExportRefusal, match="names no vertex"):
        mesh_export.export_mesh(grid, esmf=out)
    assert not out.exists()
    with netCDF4.Dataset(grid, "a") as f:
        f.on_a_sphere = "NO "
    with pytest.raises(mesh_export.MeshExportRefusal, match="planar"):
        mesh_export.export_mesh(grid, esmf=out)


def test_an_existing_file_and_the_grid_itself_are_not_overwritten(tmp_path):
    grid = _grid(tmp_path / "g.nc")
    before = grid.read_bytes()
    with pytest.raises(mesh_export.MeshExportRefusal, match="path of its own"):
        mesh_export.export_mesh(grid, scrip=grid, clobber=True)
    out = tmp_path / "s.nc"
    out.write_bytes(b"kept")
    with pytest.raises(mesh_export.MeshExportRefusal, match="--clobber"):
        mesh_export.export_mesh(grid, scrip=out)
    assert out.read_bytes() == b"kept" and grid.read_bytes() == before
    with pytest.raises(mesh_export.MeshExportRefusal, match="is a folder"):
        mesh_export.export_mesh(grid, scrip=out, esmf=tmp_path, clobber=True)
    assert out.read_bytes() == b"kept" and not list(tmp_path.glob("*.partial"))
    with pytest.raises(mesh_export.MeshExportRefusal, match="nothing to write"):
        mesh_export.export_mesh(grid)


def test_the_command_is_wired(tmp_path, capsys):
    from woof.hex import cli
    grid = _grid(tmp_path / "g.nc")
    assert cli.main(["mesh-export", "--grid", str(grid), "--scrip", str(tmp_path / "s.nc")]) == 0
    assert '"cells": 300' in capsys.readouterr().out
