"""``woof buildings --hex-mesh``: the (1, nCells) product of a hex mesh, global or limited-area."""
from __future__ import annotations

import json

import numpy as np
import pytest

from woof.static import buildings as b
from woof.static import buildings_domain as bd

LAT, LON = 40.0, 10.0
SPACING = 100.0
RINGS = 12
#: hex distance (in cells) from the patch centre from which a cell is a boundary ring
FIRST_BOUNDARY_RING = 9


def _patch():
    """A synthetic limited-area mesh: a hex patch of 100 m cells with 4 boundary rings."""
    from woof.hex.precision_probe import synthetic_hex_patch

    patch = synthetic_hex_patch(SPACING, rings=RINGS, lat_deg=LAT, lon_deg=LON)
    a = patch.arrays
    x, y, z = (np.asarray(a[n + "Cell"], np.float64) for n in "xyz")
    r = np.sqrt(x * x + y * y + z * z)
    a["latCell"] = np.arcsin(z / r)
    a["lonCell"] = np.mod(np.arctan2(y, x), 2.0 * np.pi)
    # the hex distance to the centre, by breadth-first search on cellsOnCell
    n = a["latCell"].size
    centre = int(np.argmin(np.hypot(a["latCell"] - np.radians(LAT), a["lonCell"] - np.radians(LON))))
    ring = np.full(n, -1)
    ring[centre] = 0
    frontier = [centre]
    while frontier:
        nxt = []
        for c in frontier:
            for nb in a["cellsOnCell"][c]:
                if nb >= 0 and ring[nb] < 0:
                    ring[nb] = ring[c] + 1
                    nxt.append(nb)
        frontier = nxt
    a["bdyMaskCell"] = np.where(ring >= FIRST_BOUNDARY_RING, ring - FIRST_BOUNDARY_RING + 1, 0).astype(np.int32)
    return patch, ring, centre


def _write_mesh(path, patch):
    import netCDF4

    a = patch.arrays
    n, m = a["cellsOnCell"].shape
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("nCells", n)
        ds.createDimension("maxEdges", m)
        ds.sphere_radius = float(patch.attrs["sphere_radius"])
        ds.on_a_sphere = "YES"
        for name in ("latCell", "lonCell", "areaCell", "bdyMaskCell"):
            ds.createVariable(name, a[name].dtype, ("nCells",))[:] = a[name]
        ds.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = a["nEdgesOnCell"]
        ds.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = a["cellsOnCell"] + 1
    return path


def _square(lat, lon, half_m, **props):
    dlat = half_m / 111_195.0
    dlon = dlat / np.cos(np.radians(lat))
    ring = [[lon - dlon, lat - dlat], [lon + dlon, lat - dlat], [lon + dlon, lat + dlat],
            [lon - dlon, lat + dlat], [lon - dlon, lat - dlat]]
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def _footprints(tmp_path, patch, ring, extra_rings=(0, 3, 8, 11)):
    """One 30 m building (a 80 m square) on a cell at each of ``extra_rings``."""
    a = patch.arrays
    feats = []
    for r in extra_rings:
        cell = int(np.flatnonzero(ring == r)[0])
        feats.append(_square(np.degrees(a["latCell"][cell]), np.degrees(a["lonCell"][cell]), 40.0, height=30.0))
    path = tmp_path / "fp.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return path


def test_the_obstacle_free_cells_are_the_rings_the_cells_beside_them_and_the_open_edge():
    patch, ring, _ = _patch()
    free = bd.hex_obstacle_free_cells(patch.arrays)
    bdy = patch.arrays["bdyMaskCell"] > 0
    assert free[bdy].all()
    # the first interior ring touches boundary cells; the one inside it is clear
    assert free[ring == FIRST_BOUNDARY_RING - 1].all() and not free[ring == FIRST_BOUNDARY_RING - 2].any()
    # a global mesh (no boundary ring) has nothing to keep free
    patch.arrays["bdyMaskCell"][:] = 0
    assert not bd.hex_obstacle_free_cells(patch.arrays).any()


def test_a_regional_mesh_builds_over_its_interior_and_keeps_the_rings_free(tmp_path):
    pytest.importorskip("rasterio")
    patch, ring, centre = _patch()
    fp = _footprints(tmp_path, patch, ring)
    out = tmp_path / "hex.nc"
    path, receipt = bd.build_hex_buildings(patch, out, footprints=[(fp, "osm")], gem15=False, allow_odbl=True)
    morph = b.read_product(path)
    n = patch.arrays["areaCell"].size
    assert morph.shape == (1, n)
    assert morph.receipt["mesh_identity"] == b.mesh_identity(
        patch.arrays["latCell"], patch.arrays["lonCell"], patch.arrays["areaCell"])
    built = morph.lambda_p[0] > 0
    free = bd.hex_obstacle_free_cells(patch.arrays)
    assert not built[free].any() and not (morph.sampled_area[0][free] > 0).any()
    assert built[ring == 0].any() and built[ring == 3].any()
    # the building on ring 8 (beside the boundary zone) was aggregated and cleared; ring 11 is outside the box
    assert receipt["grid"]["regional"] and receipt["grid"]["cells_with_buildings_cleared"] > 0
    assert set(np.round(morph.mean_height[0][built]).astype(int).tolist()) == {30}
    # only cells under the box were aggregated: far fewer than the patch has, when it is bigger
    assert receipt["grid"]["cells_in_box"] <= n


def test_a_global_mesh_needs_a_box_and_a_box_restricts_the_build(tmp_path):
    pytest.importorskip("rasterio")
    from woof.static.highres_fetch import FootprintBBox

    patch, ring, _ = _patch()
    patch.arrays["bdyMaskCell"][:] = 0
    fp = _footprints(tmp_path, patch, ring, extra_rings=(0, 3))
    with pytest.raises(ValueError, match="needs a lon/lat box"):
        bd.build_hex_buildings(patch, tmp_path / "g.nc", footprints=[(fp, "osm")], gem15=False, allow_odbl=True)
    a = patch.arrays
    cell = int(np.flatnonzero(ring == 0)[0])
    lat, lon = np.degrees(a["latCell"][cell]), np.degrees(a["lonCell"][cell])
    box = FootprintBBox(lat - 0.0008, lat + 0.0008, lon - 0.001, lon + 0.001)
    path, receipt = bd.build_hex_buildings(patch, tmp_path / "g.nc", bbox=box, footprints=[(fp, "osm")], allow_odbl=True,
                                           gem15=False)
    morph = b.read_product(path)
    assert not receipt["grid"]["regional"] and receipt["grid"]["cells_buildable"] < a["areaCell"].size
    assert (morph.lambda_p[0] > 0)[ring == 0].any() and not (morph.lambda_p[0] > 0)[ring == 3].any()


def test_the_cli_builds_a_hex_product_and_refuses_what_it_cannot(tmp_path, capsys):
    pytest.importorskip("rasterio")
    from woof.cli import main

    patch, ring, _ = _patch()
    mesh = _write_mesh(tmp_path / "mesh.nc", patch)
    fp = _footprints(tmp_path, patch, ring)
    out = tmp_path / "hex.nc"
    code = main(["buildings", "--hex-mesh", str(mesh), "--output", str(out),
                 "--footprints", f"{fp}:osm", "--no-gem15", "--allow-odbl"])
    assert code == 0
    morph = b.read_product(out)
    assert morph.shape == (1, patch.arrays["areaCell"].size) and morph.lambda_p.max() > 0
    receipt = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert receipt["grid"]["regional"] is True
    for argv, text in ((["--footprints", f"{fp}:osm"], "exactly one of"),
                       (["--hex-mesh", str(mesh), "--namelist", "n.wps"], "exactly one of"),
                       (["--hex-mesh", str(mesh), "--domain", "2"], "--namelist only"),
                       (["--namelist", "n.wps", "--bbox", "0,0,1,1"], "--hex-mesh only"),
                       (["--hex-mesh", str(mesh), "--bbox", "0,0,1"], "is not LON_MIN")):
        assert main(["buildings", "--output", str(out), "--no-gem15", *argv]) == 2
        assert text in capsys.readouterr().err
    # a unit-sphere grid carries no metres
    unit = _patch()[0]
    unit.attrs["sphere_radius"] = 1.0
    assert main(["buildings", "--hex-mesh", str(_write_mesh(tmp_path / "unit.nc", unit)),
                 "--output", str(out), "--no-gem15", "--footprints", f"{fp}:osm", "--allow-odbl"]) == 2
    assert "Earth-scaled static" in capsys.readouterr().err


def _host(patch, product_cells, *, pad):
    """The HostMesh a limited-area run builds from its resident mesh: ``pad`` garbage cells after the real ones."""
    from woof.hex.obstacles import HostMesh

    a = patch.arrays
    n = a["areaCell"].size
    nlev = 10
    z_w = np.repeat(np.linspace(0.0, 80.0, nlev + 1)[:, None], n + pad, axis=1)
    eoc = np.vstack([a["edgesOnCell"]] + [np.zeros((1, a["edgesOnCell"].shape[1]), np.int64)] * pad)
    neoc = np.concatenate([a["nEdgesOnCell"], np.zeros(pad, np.int64)])
    area = np.concatenate([a["areaCell"], np.ones(pad)])
    free = bd.hex_obstacle_free_cells(a)
    valid = np.concatenate([~free, np.zeros(pad, bool)])
    return HostMesh(cells_on_edge=a["cellsOnEdge"], edges_on_cell=eoc, n_edges_on_cell=neoc,
                    dc_edge=a["dcEdge"], dv_edge=a["dvEdge"], area_cell=area,
                    angle_edge=np.zeros(a["dcEdge"].size), z_w=z_w, valid_cell=valid,
                    n_product_cells=product_cells)


def test_a_regional_product_attaches_through_the_padded_column(tmp_path):
    pytest.importorskip("rasterio")
    from woof.hex.obstacles import ObstacleSettings, build_coefficients

    patch, ring, _ = _patch()
    n = patch.arrays["areaCell"].size
    fp = _footprints(tmp_path, patch, ring)
    path, _ = bd.build_hex_buildings(patch, tmp_path / "hex.nc", footprints=[(fp, "osm")], gem15=False, allow_odbl=True)
    morph = b.read_product(path)
    host = _host(patch, n, pad=1)
    host.mesh_identity = morph.receipt["mesh_identity"]
    edges, wfaces, receipt = build_coefficients(host, morph, ObstacleSettings())
    assert receipt["mesh_identity_verified"] and edges[0].size > 0 and wfaces[0].size > 0
    # no face on a boundary cell or on the padded column
    cells_hit = set((wfaces[0] % (n + 1)).tolist())
    assert cells_hit and max(cells_hit) < n
    assert not np.isin(list(cells_hit), np.flatnonzero(bd.hex_obstacle_free_cells(patch.arrays))).any()
    # a product of neither width is still refused
    with pytest.raises(ValueError, match=r"needs a hex product of shape \(1, %d\)" % n):
        build_coefficients(host, b.scatter_cells(morph, np.arange(n), n + 2), ObstacleSettings())


def test_overture_building_parts_follow_overture_on_the_hex_door_too(tmp_path, monkeypatch):
    """Same default as the WRF door: --overture fetches the building_part rows of the same release; opt out with
    overture_parts=False; parts without overture are refused."""
    pytest.importorskip("rasterio")
    from woof.static import overture

    patch, ring, _ = _patch()
    fp = _footprints(tmp_path, patch, ring)
    calls = []

    def fake(box, root, *, release, offline, filesystem, parts=False):
        calls.append((release, parts))
        return fp, {"release": "2026-01-01.0", "parts": parts}

    monkeypatch.setattr(overture, "fetch_overture_buildings", fake)
    kw = dict(footprints=[], gem15=False, overture="latest", allow_odbl=True, cache_root=tmp_path / "cache")
    _, receipt = bd.build_hex_buildings(patch, tmp_path / "a.nc", **kw)
    assert calls == [("latest", False), ("2026-01-01.0", True)] and "overture_parts" in receipt
    calls.clear()
    _, receipt = bd.build_hex_buildings(patch, tmp_path / "b.nc", overture_parts=False, **kw)
    assert calls == [("latest", False)] and "overture_parts" not in receipt
    with pytest.raises(ValueError, match="overture_parts needs overture"):
        bd.build_hex_buildings(patch, tmp_path / "c.nc", footprints=[(fp, "osm")], gem15=False, allow_odbl=True,
                               overture_parts=True)
