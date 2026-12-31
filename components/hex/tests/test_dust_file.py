"""``woof hex dust-file``: NOAA's dust inputs on a mesh's cells (woof.hex.dust_file)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from test_cell_overlap import _polygons
from woof.hex import dust_file


def _mesh(path: Path, level=3) -> Path:
    polygons, _ = _polygons(level)
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as d:
        d.sphere_radius = 1.0
        d.createDimension("nCells", len(polygons["count"]))
        d.createDimension("nVertices", polygons["latitude"].size)
        d.createDimension("maxEdges", polygons["corners"].shape[1])
        for name, values, dims in (("latVertex", polygons["latitude"], ("nVertices",)),
                                   ("lonVertex", polygons["longitude"], ("nVertices",)),
                                   ("areaCell", polygons["area_m2"] / 6371229.0 ** 2, ("nCells",)),
                                   ("nEdgesOnCell", polygons["count"], ("nCells",)),
                                   ("verticesOnCell", polygons["corners"] + 1, ("nCells", "maxEdges"))):
            d.createVariable(name, "f8" if values.dtype.kind == "f" else "i4", dims)[:] = values
    return path


def _source(path: Path, step=2.0, months=range(12), **change) -> Path:
    """A made-up FENGSHA file: one desert, the sea without soil, the file's own 999 m/s where no dust rises."""
    lat, lon = np.arange(-90 + step / 2, 90, step), np.arange(-180 + step / 2, 180, step)
    y, x = np.meshgrid(lat, lon, indexing="ij")
    land, desert = x > -60, (x > 0) & (x < 60) & (y > -10) & (y < 40)
    fields = {"sandfrac": np.where(land, 0.6 + x / 1000, np.nan), "clayfrac": np.where(land, 0.1 + y / 1000, np.nan),
              "uthres": np.where(desert, 0.25 + y / 1000, 999.0), "sep": np.where(desert, 0.3 + x / 200, 0.0),
              "albedo_drag": np.stack([np.where(desert, 0.5 + m / 100, 1e-6) for m in months])}
    fields.update(change)
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("time", 12), d.createDimension("lat", lat.size), d.createDimension("lon", lon.size)
        clock = d.createVariable("time", "f8", ("time",))
        clock.units = "hours since 2018-01-01"
        clock[:] = [(np.datetime64(f"2018-{m + 1:02d}-01") - np.datetime64("2018-01-01")).astype("m8[h]").astype(int)
                    for m in months]
        d.createVariable("lat", "f8", ("lat",))[:] = lat
        d.createVariable("lon", "f8", ("lon",))[:] = lon
        for name, values in fields.items():
            d.createVariable(name, "f4", ("time", "lat", "lon")[3 - values.ndim:], fill_value=np.nan)[:] = values
    return path


def test_the_file_holds_what_the_scheme_reads_and_the_sources_supply(tmp_path):
    mesh, source, output = _mesh(tmp_path / "mesh.nc"), _source(tmp_path / "soil.nc"), tmp_path / "dust.init.nc"
    receipt = dust_file.make(mesh, output, source_file=source)
    with netCDF4.Dataset(output) as d:
        assert d.data_model == "NETCDF3_64BIT_OFFSET"
        held = {name: np.asarray(d.variables[name][:]) for name in d.variables}
        assert d.variables["rdrag_m_in"].dimensions == ("nCells", "nMonths")
    assert set(held) == {"sandfrac_in", "clayfrac_in", "uthres_in", "ssm_in", "rdrag_m_in"}
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in held.values())
    totals = receipt["checks"]["supply_area_m2"]
    assert receipt["checks"]["mesh_is_global"] and totals["written"] == pytest.approx(totals["source_whole_grid"], rel=1e-6)
    gives = held["ssm_in"] > 0
    assert 0 < receipt["cells_with_supply"] == gives.sum() < gives.size
    # The mark of a box without dust never reaches a cell that has supply, however small its share of desert.
    assert 0.23 < held["uthres_in"][gives].min() and held["uthres_in"][gives].max() < 0.3
    assert (held["uthres_in"][~gives] == 999).all() and (held["rdrag_m_in"][~gives] == 0).all()
    np.testing.assert_allclose(held["rdrag_m_in"][gives], np.broadcast_to(0.5 + np.arange(12) / 100, (gives.sum(), 12)),
                               rtol=1e-5)
    assert json.loads((tmp_path / "dust.init.nc.json").read_text())["source_sha256"] == receipt["source_sha256"]


def test_the_fields_are_the_ones_the_rrfs_registry_declares():
    import xml.etree.ElementTree as ET
    root = ET.parse(Path(dust_file.__file__).parent / "data/mpasphys-framework-rrfs-44c0849/src/core_atmosphere/Registry.xml")
    stream = next(s for s in root.iter("stream") if s.get("name") == "dust_input")
    assert {v.get("name") for v in stream.iter("var")} == set(dust_file.UNITS)
    dims = {v.get("name"): v.get("dimensions") for v in root.iter("var") if v.get("name") in dust_file.UNITS and v.get("type")}
    assert dims.pop("rdrag_m_in") == "nMonths nCells" and set(dims.values()) == {"nCells"}      # first runs fastest
    options = {o.get("name") for o in root.iter("nml_option")}
    assert set(dust_file.SETTINGS) <= options


def test_an_unsuitable_source_is_refused_by_name(tmp_path):
    mesh = _mesh(tmp_path / "mesh.nc", 1)
    late = _source(tmp_path / "late.nc", months=[*range(1, 12), 0])
    with pytest.raises(ValueError, match="January first"):
        dust_file.make(mesh, tmp_path / "a.nc", source_file=late)
    with pytest.raises(ValueError, match="not a FENGSHA dust input file"):
        dust_file.make(mesh, tmp_path / "a.nc", source_file=mesh)
    with pytest.raises(ValueError, match="mesh, static or init file"):
        dust_file.make(late, tmp_path / "a.nc", source_file=_source(tmp_path / "soil.nc"))
    assert not list(tmp_path.glob("a.nc*"))


def test_an_output_is_not_replaced_unasked(tmp_path):
    mesh, source = _mesh(tmp_path / "mesh.nc", 1), _source(tmp_path / "soil.nc")
    dust_file.make(mesh, tmp_path / "a.nc", source_file=source)
    with pytest.raises(FileExistsError):
        dust_file.make(mesh, tmp_path / "a.nc", source_file=source)
    with pytest.raises(ValueError, match="is an input"):
        dust_file.make(mesh, mesh, source_file=source, overwrite=True)


def test_the_download_is_named_first_kept_and_checked(tmp_path, monkeypatch, capsys):
    import hashlib
    body = b"soil"
    row = {"file": "soil.nc", "bytes": 4, "sha256": hashlib.sha256(body).hexdigest(), "urls": ["https://a/", "https://b/"]}
    asked = []

    def copy(url, path, **_):
        asked.append(url)
        Path(path).write_bytes(b"other" if url == "https://a/" else body)

    monkeypatch.setattr("woof.hex.net_retry.copy_url", copy)
    path = dust_file.fetch(row, cache=tmp_path)
    assert path.read_bytes() == body and asked == ["https://a/", "https://b/"]
    assert dust_file.fetch(row, cache=tmp_path) == path and len(asked) == 2
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest differs"):
        dust_file.fetch(row, cache=tmp_path)
    row["urls"] = ["https://a/"]
    path.unlink()
    with pytest.raises(ValueError, match="another one now"):
        dust_file.fetch(row, cache=tmp_path)
    assert not list(tmp_path.iterdir())
    # --show prints the size and the terms and moves nothing.
    assert dust_file.main(SimpleNamespace(input=None, source=dust_file.DEFAULT, show=True)) == 0
    said = capsys.readouterr().err
    assert "59 MB" in said and "NOAA open data" in said and len(asked) == 3


def test_a_missing_drag_value_is_left_out_of_the_mean(tmp_path):
    drag = np.full((12, 90, 180), 0.5)
    drag[3, :, ::2] = np.nan
    source = _source(tmp_path / "soil.nc", albedo_drag=drag)
    receipt = dust_file.make(_mesh(tmp_path / "mesh.nc", 2), tmp_path / "a.nc", source_file=source)
    with netCDF4.Dataset(tmp_path / "a.nc") as d:
        gives = np.asarray(d["ssm_in"][:]) > 0
        values = np.asarray(d["rdrag_m_in"][:])[gives]
    assert receipt["cells_with_supply"] and set(np.unique(values)) <= {np.float32(0.5), np.float32(0.0)}
    assert (values[:, 3] == 0.5).any()


def test_conserving_the_dust_raises_what_the_source_boxes_raise_at_the_reference_wind(tmp_path):
    rough = 0.4 + 0.5 * np.random.default_rng(4).random((12, 90, 180))
    mesh, source = _mesh(tmp_path / "mesh.nc"), _source(tmp_path / "soil.nc", albedo_drag=rough)
    dust_file.make(mesh, tmp_path / "plain.nc", source_file=source)
    receipt = dust_file.make(mesh, tmp_path / "kept.nc", source_file=source, conserve="dust", reference_ustar=0.6)
    held = {}
    for name in ("plain", "kept"):
        with netCDF4.Dataset(tmp_path / f"{name}.nc") as d:
            held[name] = {v: np.asarray(d[v][:], "f8") for v in d.variables}
            assert d.conserve == ("dust" if name == "kept" else "supply")
            assert getattr(d, "reference_friction_velocity_m_s", None) == (0.6 if name == "kept" else None)
    for name in ("clayfrac_in", "sandfrac_in"):
        np.testing.assert_array_equal(held["plain"][name], held["kept"][name])
    # The whole globe's dust, summed over the made-up source itself without the remap.
    s = dust_file.read_source(source)
    land = np.nan_to_num(s["supply"].astype("f8"))
    area, cells = s["grid"].box_area(), _polygons(3)[0]["area_m2"] / 6371229.0 ** 2
    clay, uthres = np.nan_to_num(s["clay"].astype("f8")), s["uthres"].astype("f8")

    def share(file, u):
        f = held[file]
        cell = sum(np.sum(cells * dust_file.dry_flux(f["ssm_in"], f["clayfrac_in"], f["uthres_in"], f["rdrag_m_in"][:, m], u))
                   for m in range(12))
        return cell / sum(np.sum(area * dust_file.dry_flux(land, clay, uthres, s["drag"][m].astype("f8"), u)) for m in range(12))

    assert share("kept", 0.6) == pytest.approx(1.0, abs=5e-3)      # the outline's area against areaCell
    assert share("kept", 50.0) == pytest.approx(1.0, abs=6e-3)
    assert share("plain", 0.6) < 0.97
    dust = receipt["checks"]["supply_area_m2"]["dust"]
    assert dust["year_difference"] < 1e-5 and max(dust["averages_would_raise"]) < 0.97


def test_a_reference_wind_without_its_method_or_out_of_range_is_refused(tmp_path):
    with pytest.raises(ValueError, match="only with --conserve dust"):
        dust_file.make("m", tmp_path / "a.nc", source_file="s", reference_ustar=0.6)
    with pytest.raises(ValueError, match="0.2 to 3 m/s"):
        dust_file.make("m", tmp_path / "a.nc", source_file="s", conserve="dust", reference_ustar=20)


def _one_cell(shares, uthres, drag, ustar, supply=0.5):
    """The fit for one cell made of boxes with these shares, thresholds and (box, month) drags."""
    boxes = len(shares)
    shares = np.asarray(shares) / np.sum(shares)
    grid = SimpleNamespace(box_area=lambda: shares[None])
    remap = SimpleNamespace(cells=1, grid=grid, radius_m=1.0, outline_area=np.ones(1),
                            integral=lambda f: np.array([np.sum(np.asarray(f).reshape(-1) * shares)]))
    source = {"clay": np.full((1, boxes), 0.1), "uthres": np.asarray(uthres, "f8")[None], "drag": np.asarray(drag, "f8").T[:, None]}
    made = {"ssm_in": np.array([supply]), "clayfrac_in": np.array([0.1]), "uthres_in": np.array([np.dot(shares, uthres)])}
    fitted = np.array([np.dot(shares, np.asarray(drag))]).reshape(1, 12)
    told = dust_file._conserve_dust(source, np.full((1, boxes), supply), np.ones((1, boxes), bool), remap, made, fitted, ustar)
    return made, fitted, told


def test_a_cell_of_one_box_is_fitted_with_that_box():
    for drag in ([1.0] + [0.4] * 11, [0.6] * 12):
        made, fitted, told = _one_cell([1.0], [0.1], [drag], 1.0)
        assert made["uthres_in"][0] == pytest.approx(0.1, abs=1e-6) and made["ssm_in"][0] == pytest.approx(0.5, rel=1e-6)
        np.testing.assert_allclose(fitted[0], drag, rtol=1e-9)
        assert told["cells_scaled"] == 0 and told["year_difference"] < 1e-5


def test_the_supply_is_never_scaled_by_more_than_the_bound():
    made, _, _ = _one_cell([1.0, 6e-8], [0.6, 0.2], [[0.536] * 12] * 2, 0.7)      # hardly any dust at the reference wind
    assert made["ssm_in"][0] == pytest.approx(0.5, rel=1e-6)
    random = np.random.default_rng(5)
    for _ in range(200):
        made, _, told = _one_cell(random.random(4), 0.05 + 0.6 * random.random(4), random.random((4, 12)), 0.7)
        assert 0.5 * (1 - 1e-6) <= made["ssm_in"][0] <= 0.5 * 32 / 27 * (1 + 1e-3)


def test_a_wrong_option_is_refused_before_the_download(tmp_path, monkeypatch):
    monkeypatch.setattr(dust_file, "fetch", lambda *a, **k: pytest.fail("fetched"))
    given = dict(input=None, source=dust_file.DEFAULT, show=False, mesh="m", overwrite=False, cache=None)
    with pytest.raises(ValueError, match="0.2 to 3 m/s"):
        dust_file.main(SimpleNamespace(**given, output=tmp_path / "a.nc", conserve="dust", reference_ustar=20))
    (tmp_path / "b.nc").write_bytes(b"")
    with pytest.raises(FileExistsError):
        dust_file.main(SimpleNamespace(**given, output=tmp_path / "b.nc", conserve="supply", reference_ustar=None))
