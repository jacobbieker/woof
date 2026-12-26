"""CAMS-REG-ANT, the opt-in European inventory read from user-downloaded
files (woof.chem_user_inventory, woof.chem_inventory_frames).

CPU only, no network, no real CAMS-REG data: every file is a small
synthetic NetCDF written here in ECCAD's documented layout (one file per
species, a ``sum`` variable in kg m-2 s-1 on a regular 0.05 x 0.1 degree
grid inside 30-72 N, 30 W-60 E).
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from woof import chem_inventory_frames as inv
from woof import chem_table
from woof import chem_user_inventory as user

netCDF4 = pytest.importorskip("netCDF4")

WHEN = datetime(2026, 1, 14, 12, tzinfo=timezone.utc)
FIELDS = {"co": "co", "nh3": "nh3", "nmvoc": "nmvoc", "nox": "nox",
          "pm10": "pm10", "pm25": "pm2_5", "so2": "so2"}
#: A small patch of the CAMS-REG grid over the Low Countries.
LAT = 50.025 + 0.05 * np.arange(40)          # 50.025 .. 51.975 N
LON = 3.05 + 0.1 * np.arange(30)             # 3.05 .. 5.95 E


def _row():
    return chem_table.catalog().sources["cams-reg-ant"]


def _plane(field, lat, lon):
    """A per-field linear flux density in kg m-2 s-1 (bilinear is exact)."""
    k = 1.0 + sorted(FIELDS).index(field)
    return 1e-10 * k * (2.0 + 0.5 * (lat - 50.0) + 0.25 * (lon - 3.0))


def _write(path, field, *, lat=LAT, lon=LON, units="kg m-2 s-1",
           molecular_weight=None, times=1, fill=False, variable="sum",
           lon_first=False, bound_days=None):
    with netCDF4.Dataset(str(path), "w") as ds:
        ds.createDimension("time", times)
        ds.createDimension("lat", lat.size)
        ds.createDimension("lon", lon.size)
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        if bound_days is not None:
            ds.createDimension("nv", 2)
            time = ds.createVariable("time", "f8", ("time",))
            time.units = "days since 2022-01-01 00:00:00"
            time.bounds = "time_bnds"
            time[:] = [0.5 * bound_days]
            ds.createVariable("time_bnds", "f8", ("time", "nv"))[:] = [[0.0, bound_days]]
        dims = ("time", "lon", "lat") if lon_first else ("time", "lat", "lon")
        var = ds.createVariable(variable, "f4", dims,
                                fill_value=np.float32(-999.0))
        var.units = units
        if molecular_weight is not None:
            var.molecular_weight = molecular_weight
        glat, glon = np.meshgrid(lat, lon, indexing="ij")
        values = np.broadcast_to(_plane(field, glat, glon), (times,) + glat.shape).copy()
        if fill:
            values[0, 0, 0] = -999.0
        if lon_first:
            values = values.transpose(0, 2, 1)
        var[:] = values.astype(np.float32)


def _name(field, year=2022):
    return f"CAMS-REG-ANT_EUR_0.05x0.1_anthro_{FIELDS[field]}_v8.1_{year}_yearly.nc"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An emission cache holding one ECCAD-style year of every field."""
    monkeypatch.setenv("WOOF_CHEM_SOURCE_CACHE", str(tmp_path))
    directory = tmp_path / "cams-reg-ant"
    directory.mkdir()
    for field in FIELDS:
        _write(directory / _name(field), field)
    return directory


def _points():
    lat = np.array([[50.4, 50.9], [51.3, 51.7]])
    lon = np.array([[3.6, 4.2], [4.9, 5.5]])
    return lat, lon


def _f32(field, lat, lon):
    return np.float32(_plane(field, lat, lon)).astype(np.float64)


# ------------------------------------------------------------------- the row

def test_row_is_an_opt_in_anthropogenic_inventory_the_door_serves():
    row = _row()
    assert row.role == "anthropogenic_inventory"
    assert row.default_for_sets == ()
    assert row.credential is None and row.route is None
    assert inv.serves_source(row)
    assert {f for f, s in row.variables.items() if s.get("absent")} == {"bc", "oc"}
    assert row.grid["domain"] == {"lat_south": 30.0, "lat_north": 72.0,
                                  "lon_west": -30.0, "lon_east": 60.0}


def test_rows_read_it_where_edgar_is_read_except_bc_and_oc():
    cat = chem_table.catalog()
    edgar, cams = {}, {}
    for row in cat.species.values():
        for e in row.emissions:
            if e["source"] == "edgar-v81":
                edgar.setdefault(row.name, set()).add(e["field"])
            if e["source"] == "cams-reg-ant":
                cams.setdefault(row.name, set()).add(e["field"])
    expected = {name: fields - {"bc", "oc"} for name, fields in edgar.items()}
    assert cams == {k: v for k, v in expected.items() if v}
    assert "bc1" not in cams and "oc1" not in cams
    # EDGAR stays each row's first inventory (the namelist door's choice).
    for row in cat.species.values():
        sources = [e["source"] for e in row.emissions]
        if "cams-reg-ant" in sources:
            assert sources.index("edgar-v81") < sources.index("cams-reg-ant")


def test_naming_it_keeps_the_edgar_default_out():
    assert chem_table.default_sources(["anthro_pm"], ()) == ("edgar-v81",)
    assert chem_table.default_sources(["anthro_pm"], ("cams-reg-ant",)) == ("cams-reg-ant",)


@pytest.mark.parametrize("sets,sources,conflict", [
    (["anthro_pm"], ["cams-reg-ant", "edgar-v81"], True),
    (["anthro_pm"], ["cams-reg-ant"], False),
    (["radm2sorg"], ["cams-reg-ant"], False),
])
def test_two_inventories_are_still_refused(sets, sources, conflict):
    from woof.core.chem_inventory import inventory_conflict

    found = inventory_conflict(chem_table.load_sets(sets, sources))
    assert bool(found) is conflict


# ----------------------------------------------------------------- the files

def test_absent_files_are_refused_by_name_with_the_remedy(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_CHEM_SOURCE_CACHE", str(tmp_path))
    from woof.core.chem_inventory import check_user_inventories

    table = chem_table.load_sets(["anthro_pm"], ["cams-reg-ant"])
    with pytest.raises(user.UserInventoryError) as caught:
        check_user_inventories(table)
    message = str(caught.value)
    assert str(tmp_path / "cams-reg-ant") in message
    assert "eccad.sedoo.fr" in message and "edgar-v81" in message
    # A run that does not enable it never looks.
    check_user_inventories(chem_table.load_sets(["anthro_pm"], ["edgar-v81"]))


def test_a_missing_field_is_named(cache):
    (cache / _name("nmvoc")).unlink()
    with pytest.raises(user.UserInventoryError, match="no file for nmvoc"):
        user.resolve_files(_row(), cache)


def test_the_year_is_the_newest_every_field_has(cache):
    for field in FIELDS:
        _write(cache / _name(field, 2020), field)
    _write(cache / _name("co", 2023), "co")          # only co has 2023
    resolved = user.resolve_files(_row(), cache)
    assert resolved.year == 2022
    assert resolved.files["co"].name == _name("co", 2022)
    assert set(resolved.files) == set(FIELDS)


def test_no_common_year_and_two_files_of_one_year_are_refused(cache):
    (cache / _name("so2")).rename(cache / _name("so2", 2019))
    with pytest.raises(user.UserInventoryError, match="no year is present for every field"):
        user.resolve_files(_row(), cache)
    _write(cache / _name("so2"), "so2")
    _write(cache / "copy_so2_2022.nc", "so2")
    with pytest.raises(user.UserInventoryError, match="2 files for 2022"):
        user.resolve_files(_row(), cache)


def test_species_tokens_do_not_match_inside_other_words(cache):
    # 'co' must not match co2 files, nor 'nox' a noxious name.
    _write(cache / "CAMS-REG-ANT_EUR_0.05x0.1_anthro_co2_ff_v8.1_2022_yearly.nc", "co")
    resolved = user.resolve_files(_row(), cache)
    assert resolved.files["co"].name == _name("co")


# ---------------------------------------------------------------- the decode

def test_decode_reads_the_grid_from_the_file_and_flips_north_to_south(tmp_path):
    path = tmp_path / _name("pm25")
    _write(path, "pm25", lat=LAT[::-1])
    values, grid, facts = user.decode_user_file(_row(), "pm25", path)
    assert grid["lat_first"] == pytest.approx(LAT[0])
    assert grid["spacing_lat_deg"] == pytest.approx(0.05)
    assert grid["spacing_lon_deg"] == pytest.approx(0.1)
    glat, glon = np.meshgrid(LAT, LON, indexing="ij")
    np.testing.assert_allclose(values, np.float32(_plane("pm25", glat, glon)), rtol=0)
    assert facts == {"variable": "sum", "file_sha256": user.file_sha256(path),
                     "file_bytes": path.stat().st_size}


@pytest.mark.parametrize("weight,scale,how", [
    (None, 46.0055 / 30.0061, "row"),
    (30.006, 46.0055 / 30.0061, "molecular_weight"),
    (46.0, 1.0, "molecular_weight"),
])
def test_nox_is_taken_to_no2_equivalent_mass(tmp_path, weight, scale, how):
    path = tmp_path / _name("nox")
    _write(path, "nox", molecular_weight=weight)
    values, _grid, facts = user.decode_user_file(_row(), "nox", path)
    glat, glon = np.meshgrid(LAT, LON, indexing="ij")
    np.testing.assert_allclose(values, _f32("nox", glat, glon) * scale,
                               rtol=1e-15)
    assert facts["scale"] == pytest.approx(scale)
    assert how in facts["nox_basis_from"]


@pytest.mark.parametrize("kwargs,match", [
    (dict(units="kg"), "not kg m-2 s-1"),
    (dict(fill=True), "fill or missing value"),
    (dict(times=12), "yearly file"),
    (dict(variable="emis_tot"), "none of the variables"),
    (dict(lat=50.0 + 0.07 * np.arange(10)), "regular 0.05 degree"),
    (dict(lat=10.025 + 0.05 * np.arange(10)), "beyond the row's domain"),
    (dict(molecular_weight=17.0), "neither NO"),
    (dict(lat=np.array([50.0, 50.05, 50.0, 50.05])), "changes direction"),
    (dict(bound_days=31.0), "span 31.0 days"),
])
def test_unusable_files_are_refused_by_name(tmp_path, kwargs, match):
    path = tmp_path / _name("nox")
    _write(path, "nox", **kwargs)
    with pytest.raises(user.UserInventoryError, match=match):
        user.decode_user_file(_row(), "nox", path)


# --------------------------------------------------------------- the frames

def test_frames_are_the_file_remapped_with_bc_and_oc_zero(cache):
    lat, lon = _points()
    provider = inv.InventoryFrames(lat, lon)
    for field in ("co", "pm25", "pm10", "so2", "nh3", "nmvoc"):
        np.testing.assert_allclose(provider.field("cams-reg-ant", field),
                                   _f32(field, lat, lon), rtol=2e-7)
    np.testing.assert_allclose(provider.field("cams-reg-ant", "nox"),
                               _f32("nox", lat, lon) * 46.0055 / 30.0061, rtol=2e-7)
    assert not provider.field("cams-reg-ant", "bc").any()
    assert not provider.field("cams-reg-ant", "oc").any()
    # The whole PM2.5 is the GOCART unspeciated row: nothing is lost.
    np.testing.assert_allclose(
        inv.inventory_field(provider, "cams-reg-ant", "pm25_unspeciated"),
        1e9 * provider.field("cams-reg-ant", "pm25"), rtol=1e-15)
    frames = inv.radm2_emission_frames(provider, "cams-reg-ant")
    pm25 = 1e9 * provider.field("cams-reg-ant", "pm25")
    np.testing.assert_allclose(frames["e_pm25i"] + frames["e_pm25j"], pm25, rtol=1e-6)
    assert not frames["e_eci"].any() and not frames["e_orgj"].any()


def test_footprint_mean_keeps_a_plane_exact(cache):
    lat, lon = _points()
    area = np.full(lat.shape, 20_000.0 ** 2)
    provider = inv.InventoryFrames(lat, lon, cell_area_m2=area)
    np.testing.assert_allclose(provider.field("cams-reg-ant", "co"),
                               _f32("co", lat, lon), rtol=1e-6)
    receipt = provider.receipts[("cams-reg-ant", "co")]
    assert receipt["footprint_side"] > 1
    assert receipt["remap"] == "bilinear_footprint_mean"


def test_a_domain_reaching_outside_is_refused_with_the_edgar_way_out(cache):
    provider = inv.InventoryFrames(np.array([50.5, 45.0]), np.array([4.0, 4.0]))
    with pytest.raises(inv.InventoryFrameError) as caught:
        provider.field("cams-reg-ant", "co")
    message = str(caught.value)
    assert "edgar-v81" in message and "30.0..72.0 N" in message


def test_temporal_profiles_apply_and_keep_the_annual_mean_shape(cache):
    lat, lon = _points()
    flat = inv.InventoryFrames(lat, lon, temporal_profiles="none")
    timed = inv.InventoryFrames(lat, lon, temporal_profiles="edgar")
    assert timed.profiled("cams-reg-ant")
    a = flat.field("cams-reg-ant", "co", WHEN)
    b = timed.field("cams-reg-ant", "co", WHEN)
    factor = timed.temporal.factor("co", WHEN).reshape(lat.shape)
    np.testing.assert_allclose(b, a * factor, rtol=1e-15)


def test_receipt_names_the_user_file_its_bytes_and_year(cache):
    lat, lon = _points()
    provider = inv.InventoryFrames(lat, lon, cell_area_m2=np.full(lat.shape, 1e6))
    fields = {"pm25_unspeciated": inv.inventory_field(provider, "cams-reg-ant",
                                                      "pm25_unspeciated")}
    provider.field("cams-reg-ant", "nox")
    receipt = inv.inventory_receipt(provider, "cams-reg-ant", fields)
    pm = receipt["archives"]["pm25"]
    assert pm["user_file"] == _name("pm25") and pm["year"] == 2022
    assert pm["file_sha256"] == user.file_sha256(cache / _name("pm25"))
    assert receipt["archives"]["bc"] == {"absent": True,
                                         "why": _row().variables["bc"]["why"]}
    assert receipt["archives"]["nox"]["nox_mass_as"] == "NO"
    assert receipt["source_file"] == "woof/data/chem/sources/cams-reg-ant.json"


def test_edgar_rows_are_unchanged_by_the_two_axis_spacing():
    row = chem_table.catalog().sources["edgar-v81"]
    assert inv.grid_steps(row.grid) == (0.1, 0.1)
    flat = dataclasses.replace(row, grid={**row.grid, "spacing_lat_deg": 0.1,
                                          "spacing_lon_deg": 0.1})
    lat = np.array([10.0, 60.0])
    area = np.array([3e8, 3e8])
    assert inv.footprint_side(row.grid, area, lat) == inv.footprint_side(flat.grid, area, lat)


@pytest.mark.parametrize("sets", ["anthro_pm", "gocart_primary,anthro_pm"])
def test_runconfig_accepts_it_in_place_of_edgar(sets):
    from woof.config import RunConfig, validate_chem_config

    cfg = RunConfig(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0,
                    dt=18.0, run_seconds=60.0, chem_sets=sets,
                    chem_sources="cams-reg-ant", bl_pbl_physics=1,
                    sf_sfclay_physics=1, sf_surface_physics=2)
    assert cfg.chem_sources == "cams-reg-ant"
    validate_chem_config(cfg)


def test_a_lon_lat_layout_is_transposed_and_a_year_of_bounds_is_accepted(tmp_path):
    path = tmp_path / _name("co")
    _write(path, "co", lon_first=True, bound_days=365.0)
    values, _grid, facts = user.decode_user_file(_row(), "co", path)
    glat, glon = np.meshgrid(LAT, LON, indexing="ij")
    np.testing.assert_allclose(values, _f32("co", glat, glon), rtol=0)
    assert facts["file_sha256"] == user.file_sha256(path)
    assert facts["file_bytes"] == path.stat().st_size


@pytest.mark.parametrize("name", ["CAMS-REG-ANT_nox_2022_01.nc",
                                  "CAMS-REG-ANT_nox_202203.nc",
                                  "CAMS-REG-ANT_nox_monthly_2022.nc"])
def test_sub_annual_file_names_are_refused(tmp_path, name):
    path = tmp_path / name
    _write(path, "nox")
    with pytest.raises(user.UserInventoryError, match="sub-annual"):
        user.decode_user_file(_row(), "nox", path)


def test_points_beyond_the_declared_domain_are_refused_even_inside_the_file(
        tmp_path, monkeypatch):
    """ECCAD's grid reaches 72.1 N; the row's box stops at 72 N."""
    monkeypatch.setenv("WOOF_CHEM_SOURCE_CACHE", str(tmp_path))
    directory = tmp_path / "cams-reg-ant"
    directory.mkdir()
    lat = 71.025 + 0.05 * np.arange(22)          # to 72.075 N
    for field in FIELDS:
        _write(directory / _name(field), field, lat=lat)
    ok = inv.InventoryFrames(np.array([71.5]), np.array([4.0]))
    assert ok.field("cams-reg-ant", "co").shape == (1,)
    provider = inv.InventoryFrames(np.array([72.05]), np.array([4.0]))
    with pytest.raises(inv.InventoryFrameError, match="1 of this domain's points"):
        provider.field("cams-reg-ant", "co")
