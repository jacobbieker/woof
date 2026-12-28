"""The hex surface-input contract for the generic column seam (host only).

woof.hex.surface_inputs declares which per-cell inputs each WRF column scheme
reads beyond the init's dozen; the sealed constructor holds a mapping to
exactly that set, the forecast binds it from the mesh's surface statics file,
and woof.hex.surface_statics builds that file the way geogrid/real.exe would.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from generic_seam_marks import needs_generic_seam
from woof.hex import surface_inputs as si
from woof.hex.errors import ConfigurationRefusal

def _lake_physics(**extra):
    from woof.core.mpas_column_suite import MPAS_DEFAULT_PHYSICS

    return dict(MPAS_DEFAULT_PHYSICS, sf_lake_physics=1, **extra)


def _cfg(**values):
    return SimpleNamespace(**values)


def test_a_selection_without_extra_inputs_reads_none():
    assert si.required_inputs(_cfg(sf_surface_physics=4)) == ()
    assert si.seal(_cfg(sf_surface_physics=4), None, n_columns=3) == {}
    assert si.bind(None, None, latitude_rad=None, longitude_rad=None) == (
        {}, {"required": []})


def test_clm_lake_reads_its_mask_and_bathymetry_by_its_own_default():
    lake = [need.input.keyword for need in si.required_inputs(
        _cfg(sf_lake_physics=1, use_lakedepth=1))]
    assert lake == ["lakemask", "lake_mask_flag", "lake_depth", "lake_depth_flag"]
    # use_lakedepth = 0 is WRF's declared default depth: no bathymetry is read.
    assert [need.input.keyword for need in si.required_inputs(
        _cfg(sf_lake_physics=1, use_lakedepth=0))] == ["lakemask", "lake_mask_flag"]
    # RunConfig's own default (use_lakedepth = 1) decides when the run is silent.
    config = si.plan_config(_lake_physics())
    assert int(config.use_lakedepth) == 1
    assert len(si.required_inputs(config)) == 4


def test_every_scheme_that_reads_an_unstaged_input_is_refused_by_name():
    for cfg, keyword in (
            (_cfg(sf_surf_irr_scheme=2, irr_ph=1), "irr_ph_field"),
            (_cfg(lightning_option=1), "lightning_inputs"),
            (_cfg(sf_surface_physics=4, opt_crop=1), "noahmp_crop_inputs")):
        problems = si.unstaged_problems(cfg)
        assert problems and keyword in problems[0], cfg
    with pytest.raises(ConfigurationRefusal, match="lightning_inputs"):
        si.bind(dict(_lake_physics(), sf_lake_physics=0, lightning_option=1,
                     do_radar_ref=1), None, latitude_rad=[0.0], longitude_rad=[0.0])


def test_the_seal_refuses_a_missing_input_an_extra_input_and_a_wrong_array():
    cfg = _cfg(sf_lake_physics=1, use_lakedepth=1)
    good = {"lakemask": np.array([1, 0, 0], np.float32), "lake_mask_flag": 1,
            "lake_depth": np.array([12.5, 10, 10], np.float32),
            "lake_depth_flag": 1}
    sealed = si.seal(cfg, good, n_columns=3)
    assert sealed["lake_mask_flag"] == 1
    assert not sealed["lake_depth"].flags.writeable
    with pytest.raises(ValueError, match="missing \\['lake_depth'"):
        si.seal(cfg, {k: v for k, v in good.items() if k != "lake_depth"}, n_columns=3)
    with pytest.raises(ValueError, match="extra \\['frc_urb2d'\\]"):
        si.seal(cfg, dict(good, frc_urb2d=np.zeros(3, np.float32)), n_columns=3)
    with pytest.raises(ValueError, match="lake_depth must be float32\\[3\\]"):
        si.seal(cfg, dict(good, lake_depth=np.zeros(3)), n_columns=3)
    with pytest.raises(ValueError, match="missing"):
        si.seal(cfg, None, n_columns=3)
    with pytest.raises(ValueError, match="extra"):
        si.seal(_cfg(), good, n_columns=3)


def _sidecar(path, lat, lon, *, depth=True, flag=1, depth_flag=1,
             mask=(1, 0, 0), provenance="{}"):
    import netCDF4

    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("nCells", lat.size)
        dataset.createVariable("LAKEMASK", "i4", ("nCells",))[:] = list(mask)
        if depth:
            dataset.createVariable("LAKE_DEPTH", "f4", ("nCells",))[:] = [7.5, 10, 10]
            dataset.setncattr("LAKE_DEPTH_FLAG", np.int32(depth_flag))
        dataset.setncattr("LAKEFLAG", np.int32(flag))
        dataset.setncattr("schema", si.SCHEMA)
        dataset.createVariable("latCell", "f8", ("nCells",))[:] = lat
        # Stored in [0, 2 pi) as a static stores it; the mesh's are (-pi, pi].
        dataset.createVariable("lonCell", "f8", ("nCells",))[:] = np.mod(lon, 2 * np.pi)
        dataset.setncattr("provenance_json", provenance)
    return path


def test_bind_reads_the_sidecar_and_refuses_by_name(tmp_path):
    lat = np.radians([40.0, 41.0, 42.0])
    lon = np.radians([-80.0, -81.0, -82.0])
    physics = _lake_physics()
    path = _sidecar(tmp_path / "m.surface_statics.nc", lat, lon)
    inputs, receipt = si.bind(physics, path, latitude_rad=lat, longitude_rad=lon)
    assert sorted(inputs) == ["lake_depth", "lake_depth_flag", "lake_mask_flag", "lakemask"]
    assert inputs["lakemask"].dtype == np.float32
    np.testing.assert_array_equal(inputs["lake_depth"], np.float32([7.5, 10, 10]))
    assert receipt["inputs"]["lakemask"]["cells_set"] == 1
    # The seal takes exactly what bind returns.
    si.seal(si.plan_config(physics), inputs, n_columns=3)
    with pytest.raises(ConfigurationRefusal, match="no surface statics file"):
        si.bind(physics, None, latitude_rad=lat, longitude_rad=lon)
    with pytest.raises(ConfigurationRefusal, match="other cells"):
        si.bind(physics, path, latitude_rad=lat[::-1], longitude_rad=lon[::-1])
    with pytest.raises(ConfigurationRefusal, match="no LAKE_DEPTH"):
        si.bind(physics, _sidecar(tmp_path / "d.nc", lat, lon, depth=False),
                latitude_rad=lat, longitude_rad=lon)
    with pytest.raises(ConfigurationRefusal, match="LAKEFLAG is 0"):
        si.bind(physics, _sidecar(tmp_path / "f.nc", lat, lon, flag=0),
                latitude_rad=lat, longitude_rad=lon)
    # Given for a selection that reads nothing from it: accepted, never read.
    with pytest.raises(ConfigurationRefusal, match="never read"):
        si.bind(dict(_lake_physics(), sf_lake_physics=0), path, latitude_rad=lat, longitude_rad=lon)
    with pytest.raises(ConfigurationRefusal, match="never read"):
        si.bind(None, path, latitude_rad=lat, longitude_rad=lon)


def test_a_sidecar_from_a_single_precision_static_binds_to_the_double_precision_grid(tmp_path):
    # NCAR's x1.40962 static stores centres as float32, the run's grid as float64.
    lat = np.radians([40.0, 41.0, 89.9]) + 1.0e-8
    lon = np.radians([-80.0, 120.0, 179.9]) + 1.0e-8
    path = _sidecar(tmp_path / "m.surface_statics.nc",
                    lat.astype(np.float32).astype(np.float64), lon.astype(np.float32).astype(np.float64))
    assert np.abs(lat.astype(np.float32) - lat).max() > si.CELL_CENTRE_TOLERANCE_RAD
    inputs, _ = si.bind(_lake_physics(), path, latitude_rad=lat, longitude_rad=lon)
    assert sorted(inputs) == ["lake_depth", "lake_depth_flag", "lake_mask_flag", "lakemask"]
    # A neighbour cell is metres-to-kilometres away, never inside a float32 ulp.
    assert not si.same_cells(lat, lon, lat + 1.0e-5, lon)
    assert not si.same_cells(lat, lon, lat, lon + 2.0e-6)


def test_the_statics_matcher_serves_a_superset_reading_only_the_named_fields():
    static = {"file": "static", "variables": {"VAR": "var2d", "CON": "con", "OA1": "oa1"}}
    gsl = {"file": "ugwp", "variables": {"VAR": "var", "OL1": "ol1"}}
    assert si.match_statics_source(("VAR", "CON", "OA1"), [gsl, static]) is static
    cut = si.match_statics_source(("VAR", "CON"), [static, gsl])
    assert cut["variables"] == {"VAR": "var2d", "CON": "con"}
    assert static["variables"] == {"VAR": "var2d", "CON": "con", "OA1": "oa1"}
    assert si.match_statics_source(("VAR", "OL1", "CON"), [static, gsl]) is None


class _Source:
    """A WPS-index-shaped regular_ll source (1-based pixel centres)."""

    def __init__(self, values, *, x0_lon=-100.0, y0_lat=40.0, dx=0.01):
        self.values = np.asarray(values, np.float64)
        self.index = SimpleNamespace(dx=dx, dy=dx, islake=21, category_min=1, category_max=21)
        self.nx_global = self.values.shape[1]
        self.ny_global = self.values.shape[0]
        self.x0_lon, self.y0_lat, self.dx = x0_lon, y0_lat, dx
        self.path = SimpleNamespace(name="synthetic")

    def latlon_to_xy(self, lat, lon):
        return ((np.asarray(lon) - self.x0_lon) / self.dx + 1.0,
                (np.asarray(lat) - self.y0_lat) / self.dx + 1.0)

    def xy_to_latlon(self, x, y):
        return (self.y0_lat + (np.asarray(y) - 1.0) * self.dx,
                self.x0_lon + (np.asarray(x) - 1.0) * self.dx)

    def read_window(self, x0, x1, y0, y1):
        out = np.full((y1 - y0 + 1, x1 - x0 + 1), np.nan)
        for j in range(y0, y1 + 1):
            for i in range(x0, x1 + 1):
                if 1 <= i <= self.nx_global and 1 <= j <= self.ny_global:
                    out[j - y0, i - x0] = self.values[j - 1, i - 1]
        raw = np.where(np.isfinite(out), out, 0).astype(np.int64)
        return SimpleNamespace(values=lambda: out, raw=raw[None])


def _xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                     np.sin(lat)), axis=-1)


class _NearestAssigner:
    def __init__(self, centres):
        self.centres = centres
        self.cells = np.arange(len(centres))

    def assign(self, xyz):
        return np.argmax(np.asarray(xyz) @ self.centres.T, axis=1)


def test_lake_depth_is_geogrids_cell_average_then_search_then_fill():
    from woof.hex import surface_statics as ss

    # A 20 x 20 source at 0.01 degrees; three cell centres.
    values = np.full((20, 20), np.nan)
    values[0:5, 0:5] = 4.0          # a lake under cell 0
    values[2, 2] = 8.0
    values[10, 12] = 30.0           # one valid pixel 3 pixels from cell 1's centre
    lat = np.array([40.02, 40.10, 40.18])
    lon = np.array([-99.98, -99.85, -99.82])
    centres = _xyz(lat, lon)
    geometry = SimpleNamespace(n_cells=3, xyz=centres, vertex_xyz=centres)
    # Cell 1's pixels are given to cell 2 here, so cell 1 holds none and searches.
    assigner = _NearestAssigner(centres)
    assigner.assign = lambda xyz: np.where(
        np.argmax(np.asarray(xyz) @ centres.T, axis=1) == 1, 2,
        np.argmax(np.asarray(xyz) @ centres.T, axis=1))
    water = np.array([True, True, False])
    depth, receipt = ss.lake_depth_cells(geometry, assigner, water, _Source(values))
    assert depth.dtype == np.float32
    assert depth[0] == np.float32((24 * 4.0 + 8.0) / 25)
    assert depth[1] == np.float32(30.0)          # search(5) reached it
    assert depth[2] == np.float32(ss.LAKE_DEPTH_FILL_M)  # land: masked, filled
    assert receipt["cells_searched"] == 1 and receipt["cells_search_found"] == 1


def test_the_lake_mask_vote_is_the_dominant_with_lakes_category_on_water():
    from woof.hex import surface_statics as ss

    categories = np.full((20, 20), 10.0)
    categories[0:12, 0:12] = 21.0     # lake dominates around cell 0
    categories[12:14, 0:4] = 17.0
    lat = np.array([40.02, 40.15])
    lon = np.array([-99.97, -99.85])
    centres = _xyz(lat, lon)
    geometry = SimpleNamespace(n_cells=2, xyz=centres, vertex_xyz=centres)
    mask, receipt = ss.lake_mask_vote(
        geometry, _NearestAssigner(centres), np.array([True, True]),
        _Source(categories))
    assert mask.tolist() == [True, False]
    assert receipt["islake"] == 21


def test_the_forecast_door_resolves_the_sidecar_beside_the_grid(tmp_path):
    from woof.hex import forecast_door

    grid = tmp_path / "m.grid.nc"
    grid.write_bytes(b"")
    profile = {"physics": _lake_physics()}
    physics = SimpleNamespace(column_profile=profile)
    arguments = SimpleNamespace(surface_statics=None, grid=grid)
    collected: list[str] = []
    found = forecast_door.resolve_surface_statics(arguments, physics, "m", grid, collected)
    assert found == tmp_path / f"m{si.FILE_SUFFIX}"
    assert collected and "surface-statics" in collected[0]
    plain = SimpleNamespace(column_profile={"physics": dict(_lake_physics(), sf_lake_physics=0)})
    assert forecast_door.resolve_surface_statics(arguments, plain, "m", grid, None) is None
    collected = []
    forecast_door.resolve_surface_statics(
        SimpleNamespace(surface_statics=grid, grid=grid), plain, "m", grid, collected)
    assert collected and "never read" in collected[0]
    collected = []
    lightning = SimpleNamespace(column_profile={"physics": dict(
        _lake_physics(), sf_lake_physics=0, lightning_option=1, do_radar_ref=1)})
    forecast_door.resolve_surface_statics(arguments, lightning, "m", grid, collected)
    assert collected and "lightning_inputs" in collected[0]
    # The slab's only input is derived: no sidecar is looked for at all.
    slab = SimpleNamespace(column_profile={"physics": dict(
        _lake_physics(), sf_lake_physics=0, sf_surface_physics=1, num_soil_layers=5)})
    assert forecast_door.resolve_surface_statics(arguments, slab, "m", grid, None) is None


def test_the_contract_table_lists_every_scheme():
    rows = si.contract_table()
    schemes = {row["scheme"] for row in rows}
    assert {"clm_lake", "slab", "pleim_xiu_lsm", "urban", "irrigation",
            "lightning"} <= schemes
    staged = {(row["scheme"], row["keyword"]) for row in rows if row["staged"]}
    assert staged == {("clm_lake", "lakemask"), ("clm_lake", "lake_mask_flag"),
                      ("clm_lake", "lake_depth"), ("clm_lake", "lake_depth_flag"),
                      ("urban", "frc_urb2d"), ("noah_mosaic", "landusef"),
                      ("irrigation", "irrigation"), ("irrigation", "irr_ph_field"),
                      ("ruc_mosaic", "landusef"), ("ruc_mosaic", "soilctop"),
                      ("pleim_xiu_lsm", "landusef"), ("pleim_xiu_lsm", "soilcbot"),
                      ("slab", "thermal_inertia"), ("urban", "ivgtyp"),
                      ("slab", "mavail"), ("pleim_xiu_lsm", "mavail"),
                      ("user_aerosol", "aerosol_frames"),
                      ("user_aerosol", "aerosol_frame_offsets"),
                      ("slope_rad", "topo_slope"), ("slope_rad", "topo_slope_azimuth"),
                      ("slope_rad", "topo_shadow_cells"), ("slope_rad", "topo_shadow_geometry")}


@needs_generic_seam
def test_topo_wind_2_reads_var_from_the_static_by_the_superset_match():
    from woof.hex.physics_suites import resolve_physics

    resolved = resolve_physics("arwen_thompson_column", {
        "config_gwdo_scheme": "off", "topo_wind": 2})
    assert resolved.seam == "engine"
    spec = resolved.column_profile["orographic_statistics"]
    assert spec["file"] == "static" and dict(spec["variables"]) == {"VAR": "var2d"}


@needs_generic_seam
def test_a_lake_selection_resolves_to_the_generic_seam_and_names_its_inputs():
    from woof.hex.physics_suites import resolve_physics

    resolved = resolve_physics("arwen_thompson_column", {
        "config_gwdo_scheme": "off", "sf_lake_physics": 1})
    assert resolved.seam == "engine"
    physics = resolved.column_profile["physics"]
    assert si.reads_surface_statics(physics)
    assert not si.unstaged_problems(si.plan_config(physics))


def test_bind_holds_the_sidecar_to_the_runs_static_and_its_values(tmp_path):
    import hashlib
    import json

    lat = np.radians([40.0, 41.0, 42.0])
    lon = np.radians([-80.0, -81.0, -82.0])
    physics = _lake_physics()
    static = tmp_path / "m.static.nc"
    static.write_bytes(b"the run's static")
    digest = hashlib.sha256(static.read_bytes()).hexdigest()
    good = _sidecar(tmp_path / "good.nc", lat, lon, provenance=json.dumps(
        {"parent_static": static.name, "parent_static_sha256": digest}))
    si.bind(physics, good, latitude_rad=lat, longitude_rad=lon, static_path=static)
    other = tmp_path / "other.static.nc"
    other.write_bytes(b"another static, same cell centres")
    with pytest.raises(ConfigurationRefusal, match="another static file"):
        si.bind(physics, good, latitude_rad=lat, longitude_rad=lon, static_path=other)
    with pytest.raises(ConfigurationRefusal, match="admits only \\[0, 1\\]"):
        si.bind(physics, _sidecar(tmp_path / "m2.nc", lat, lon, mask=(2, 0, 0)),
                latitude_rad=lat, longitude_rad=lon)
    with pytest.raises(ConfigurationRefusal, match="LAKE_DEPTH_FLAG is 0"):
        si.bind(physics, _sidecar(tmp_path / "f0.nc", lat, lon, depth_flag=0),
                latitude_rad=lat, longitude_rad=lon)


def test_the_seal_refuses_a_non_binary_mask_and_an_unstaged_flag():
    cfg = _cfg(sf_lake_physics=1, use_lakedepth=1)
    good = {"lakemask": np.array([1, 0, 0], np.float32), "lake_mask_flag": 1,
            "lake_depth": np.array([12.5, 10, 10], np.float32),
            "lake_depth_flag": 1}
    with pytest.raises(ValueError, match="admits only"):
        si.seal(cfg, dict(good, lakemask=np.array([2, 0, 0], np.float32)), n_columns=3)
    with pytest.raises(ValueError, match="lake_depth_flag=0"):
        si.seal(cfg, dict(good, lake_depth_flag=0), n_columns=3)


def test_the_forecast_finds_the_builders_default_beside_the_static(tmp_path):
    grid_dir, static_dir = tmp_path / "grid", tmp_path / "static"
    grid_dir.mkdir()
    static_dir.mkdir()
    static = static_dir / "point-x-cull.static.nc"
    built = si.builder_default_path(static)
    assert built == static_dir / f"point-x-cull{si.FILE_SUFFIX}"
    candidates = si.default_candidates(grid_dir / "g.grid.nc", static, "mesh")
    assert candidates[0] == grid_dir / f"mesh{si.FILE_SUFFIX}"
    assert built in candidates


def test_the_builder_bands_are_bounded_by_pixel_count():
    from woof.hex import surface_statics as ss

    window = (1, 43200, 1, 21600)
    bands = list(ss._bands(window))
    assert all((x1 - x0 + 1) * (y1 - y0 + 1) <= ss._BAND_PIXELS
               for x0, x1, y0, y1 in bands)
    assert bands[0][2] == 1 and bands[-1][3] == 21600


def test_urban_reads_frc_urb2d_for_slucm_only_and_lcz_its_classes():
    assert [n.input.keyword for n in si.required_inputs(_cfg(sf_urban_physics=1))] == ["frc_urb2d"]
    for option in (2, 3):
        # BEP / BEP+BEM run on URBPARM.TBL's fractions, as the WRF path hands them.
        assert si.required_inputs(_cfg(sf_urban_physics=option)) == ()
    # use_wudapt_lcz = 1: the LCZ classes for every option, and SLUCM's
    # fraction from the LCZ table.
    lcz = si.required_inputs(_cfg(sf_urban_physics=1, use_wudapt_lcz=1))
    assert [(n.input.keyword, n.input.variable) for n in lcz] == [
        ("ivgtyp", "LU_INDEX"), ("frc_urb2d", "FRC_URB2D_LCZ")]
    for option in (2, 3):
        assert [n.input.variable for n in si.required_inputs(
            _cfg(sf_urban_physics=option, use_wudapt_lcz=1))] == ["LU_INDEX"]
    assert not si.unstaged_problems(_cfg(sf_urban_physics=1, use_wudapt_lcz=1))


def test_the_lcz_classes_type_the_urban_cells_and_weigh_the_lcz_table():
    from woof.core.urban_tables import load_urban_params
    from woof.hex import surface_statics as ss

    # Four urban cells and one grass cell (all land):
    #   0: LCZ 6 (56) 50 %, LCZ 8 (58) 30 %, grass 20 %   -> 56
    #   1: LCZ 2 (52) and LCZ 5 (55) tied at 40 %          -> 52 (lowest)
    #   2: no LCZ pixel                                     -> keeps 13
    #   3: LCZ E (61) 100 %                                 -> 61
    #   4: grass with 30 % LCZ 6: not urban, kept           -> 10
    shares = np.zeros((5, 61))
    shares[0, [55, 57, 9]] = 0.5, 0.3, 0.2
    shares[1, [51, 54, 9]] = 0.4, 0.4, 0.2
    shares[2, 9] = 1.0
    shares[3, 60] = 1.0
    shares[4, [55, 9]] = 0.3, 0.7
    ivgtyp = np.array([13, 13, 13, 13, 10])
    lu, frc, receipt = ss.lcz_index_and_fraction(shares, ivgtyp, np.ones(5))
    np.testing.assert_array_equal(lu, [56, 52, 13, 61, 10])
    table = np.asarray(load_urban_params(1, 1).FRC_URB_TBL, np.float64)
    np.testing.assert_allclose(frc, np.float32([
        0.5 * table[5] + 0.3 * table[7], 0.4 * table[1] + 0.4 * table[4],
        0.0, table[10], 0.0]), rtol=1e-6)
    assert receipt["urban_cells_given_lcz"] == 3
    assert receipt["urban_cells_kept_isurban"] == 1
    assert receipt["cells_holding_lcz_not_urban"] == 1
    assert receipt["urban_class_counts"] == {"13": 1, "52": 1, "56": 1, "61": 1}


def test_the_lcz_fraction_is_held_to_the_lcz_table(tmp_path):
    import json
    from types import SimpleNamespace

    import netCDF4

    lcz_table = si.urban_table_sha256(SimpleNamespace(use_wudapt_lcz=1))
    assert lcz_table != si.urban_table_sha256(SimpleNamespace())
    lat = np.radians([40.0, 41.0, 42.0])
    lon = np.radians([-80.0, -81.0, -82.0])
    path = tmp_path / "lcz.nc"

    def write(provenance):
        with netCDF4.Dataset(path, "w") as dataset:
            dataset.createDimension("nCells", 3)
            dataset.createVariable("LU_INDEX", "i4", ("nCells",))[:] = [56, 10, 13]
            dataset.createVariable("FRC_URB2D_LCZ", "f4", ("nCells",))[:] = [0.4, 0, 0]
            dataset.createVariable("latCell", "f8", ("nCells",))[:] = lat
            dataset.createVariable("lonCell", "f8", ("nCells",))[:] = lon
            dataset.setncattr("schema", si.SCHEMA)
            dataset.setncattr("provenance_json", json.dumps(provenance))

    write({"lcz": {"urbparm_sha256": lcz_table}})
    physics = dict(_lake_physics(), sf_lake_physics=0, sf_urban_physics=1,
                   use_wudapt_lcz=1)
    inputs, receipt = si.bind(physics, path, latitude_rad=lat, longitude_rad=lon)
    assert sorted(inputs) == ["frc_urb2d", "ivgtyp"]
    assert inputs["ivgtyp"].dtype == np.int32
    np.testing.assert_array_equal(inputs["ivgtyp"], [56, 10, 13])
    # BEP reads the classes and none of the fractions.
    inputs, _ = si.bind(dict(physics, sf_urban_physics=2), path,
                        latitude_rad=lat, longitude_rad=lon)
    assert list(inputs) == ["ivgtyp"]
    # A fraction weighed by URBPARM.TBL (the non-LCZ group) is refused.
    write({"lcz": {"urbparm_sha256": si.urban_table_sha256(SimpleNamespace())}})
    with pytest.raises(ConfigurationRefusal, match="another table"):
        si.bind(physics, path, latitude_rad=lat, longitude_rad=lon)


def test_the_urban_fraction_is_the_wrf_preparations_estimate_on_the_cells():
    from woof.core.urban_tables import load_urban_params
    from woof.hex import surface_statics as ss

    # Three cells: dominant urban with 60 % urban pixels; dominant urban, all
    # urban; dominant grass with 30 % urban (not an urban cell, so 0).
    counts = np.zeros((3, 21), np.int64)
    counts[0, 12], counts[0, 9] = 60, 40
    counts[1, 12] = 100
    counts[2, 12], counts[2, 9] = 30, 70
    ivgtyp = np.array([13, 13, 10])
    frc, receipt = ss.urban_fraction_cells(counts, 1, ivgtyp, np.ones(3))
    table = float(load_urban_params(1, 0).FRC_URB_TBL[1])  # ISURBAN -> UTYPE 2
    np.testing.assert_allclose(frc, np.float32([0.6 * table, table, 0.0]), rtol=1e-6)
    assert receipt["urban_cells"] == 2


def test_the_urban_fraction_must_be_a_fraction():
    cfg = _cfg(sf_urban_physics=1)
    with pytest.raises(ValueError, match="outside \\[0, 1\\]"):
        si.seal(cfg, {"frc_urb2d": np.float32([0.5, 1.2, 0.0])}, n_columns=3)
    si.seal(cfg, {"frc_urb2d": np.float32([0.5, 1.0, 0.0])}, n_columns=3)


def test_the_urban_fraction_is_held_to_the_runs_urban_table(tmp_path):
    import json
    from types import SimpleNamespace

    default = si.urban_table_sha256(SimpleNamespace())
    custom = tmp_path / "tables"
    custom.mkdir()
    (custom / "URBPARM.TBL").write_text("# another table\n")
    assert si.urban_table_sha256(SimpleNamespace(urban_table_dir=str(custom))) != default
    lat = np.radians([40.0, 41.0, 42.0])
    lon = np.radians([-80.0, -81.0, -82.0])
    import netCDF4

    path = tmp_path / "u.nc"
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("nCells", 3)
        dataset.createVariable("FRC_URB2D", "f4", ("nCells",))[:] = [0.5, 0, 0]
        dataset.createVariable("latCell", "f8", ("nCells",))[:] = lat
        dataset.createVariable("lonCell", "f8", ("nCells",))[:] = lon
        dataset.setncattr("schema", si.SCHEMA)
        dataset.setncattr("provenance_json", json.dumps({"urban": {"urbparm_sha256": default}}))
    physics = dict(_lake_physics(), sf_lake_physics=0, sf_urban_physics=1)
    inputs, _ = si.bind(physics, path, latitude_rad=lat, longitude_rad=lon)
    assert list(inputs) == ["frc_urb2d"]
    with pytest.raises(ConfigurationRefusal, match="another table"):
        si.bind(dict(physics, urban_table_dir=str(custom)), path,
                latitude_rad=lat, longitude_rad=lon)


def test_noah_mosaic_reads_a_landusef_plane_stack():
    cfg = _cfg(sf_surface_physics=2, sf_surface_mosaic=1)
    [need] = si.required_inputs(cfg)
    assert need.input.keyword == "landusef" and need.input.kind == "categories"
    assert need.input.staged
    stack = np.zeros((21, 3), np.float32)
    stack[9] = 1.0
    sealed = si.seal(cfg, {"landusef": stack}, n_columns=3)
    assert sealed["landusef"].shape == (21, 3)
    with pytest.raises(ValueError, match="nLandCat"):
        si.seal(cfg, {"landusef": stack[0]}, n_columns=3)
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        si.seal(cfg, {"landusef": stack * 2}, n_columns=3)
    # RUC's mosaic and Pleim-Xiu read the same staged planes.
    assert not si.unstaged_problems(_cfg(sf_surface_physics=3, mosaic_lu=1,
                                         mosaic_soil=1))
    assert not si.unstaged_problems(_cfg(sf_surface_physics=7))


def test_landusef_is_geogrids_pixel_share_per_cell():
    from woof.hex import surface_statics as ss

    counts = np.zeros((2, 21), np.int64)
    counts[0, 9], counts[0, 12] = 3, 1
    planes, receipt = ss.landuse_fractions(counts, 1)
    assert planes.shape == (21, 2) and planes.dtype == np.float32
    assert planes[9, 0] == np.float32(0.75) and planes[12, 0] == np.float32(0.25)
    assert not planes[:, 1].any() and receipt["cells_without_pixels"] == 1


def test_irrigation_reads_the_percentage_and_a_phase_it_never_reads_at_irr_ph_0():
    needs = si.required_inputs(_cfg(sf_surf_irr_scheme=2, irr_ph=0))
    assert [(n.input.keyword, n.input.kind) for n in needs] == [
        ("irrigation", "cell"), ("irr_ph_field", "derived")]
    cfg = _cfg(sf_surf_irr_scheme=3)
    sealed = si.seal(cfg, {"irrigation": np.float32([0, 37.5, 100]),
                           "irr_ph_field": np.zeros(3, np.int32)}, n_columns=3)
    assert sealed["irr_ph_field"].dtype == np.int32
    with pytest.raises(ValueError, match="outside \\[0, 100\\]"):
        si.seal(cfg, {"irrigation": np.float32([0, 120, 0]),
                      "irr_ph_field": np.zeros(3, np.int32)}, n_columns=3)
    with pytest.raises(ValueError, match="admits only \\[0\\]"):
        si.seal(cfg, {"irrigation": np.float32([0, 1, 0]),
                      "irr_ph_field": np.ones(3, np.int32)}, n_columns=3)


def test_irrigation_is_geogrids_gcell_then_4pt_with_water_masked():
    from woof.hex import surface_statics as ss

    values = np.full((20, 20), 10.0)
    values[0:5, 0:5] = 40.0
    lat = np.array([40.02, 40.10, 40.18])
    lon = np.array([-99.98, -99.85, -99.82])
    centres = _xyz(lat, lon)
    geometry = SimpleNamespace(n_cells=3, xyz=centres, vertex_xyz=centres)
    assigner = _NearestAssigner(centres)
    # cell 1 holds no pixel (all go elsewhere): it averages its 4 neighbours.
    assigner.assign = lambda xyz: np.where(
        np.argmax(np.asarray(xyz) @ centres.T, axis=1) == 1, 2,
        np.argmax(np.asarray(xyz) @ centres.T, axis=1))
    land = np.array([True, True, False])
    out, receipt = ss.irrigation_cells(geometry, assigner, land, _Source(values))
    assert out[0] > np.float32(10.0) and out[1] == np.float32(10.0)
    assert out[2] == np.float32(0.0)  # water: masked, filled 0
    assert receipt["cells_average_4pt"] == 1


def test_the_four_point_fallback_averages_the_valid_points():
    from woof.hex import surface_statics as ss

    values = np.full((20, 20), 10.0)
    values[10, 15] = np.nan          # one missing point in cell 0's patch
    values[10, 16] = 30.0
    lat = np.array([40.105, 40.0])
    lon = np.array([-99.845, -99.99])
    centres = _xyz(lat, lon)
    geometry = SimpleNamespace(n_cells=2, xyz=centres, vertex_xyz=centres)
    assigner = _NearestAssigner(centres)
    assigner.assign = lambda xyz: np.ones(len(np.asarray(xyz).reshape(-1, 3)), int)
    out, receipt = ss.irrigation_cells(geometry, assigner, np.array([True, False]),
                                       _Source(values))
    assert out[0] == np.float32((30.0 + 10.0 + 10.0) / 3)
    assert receipt["cells_average_4pt"] == 1


@needs_generic_seam
def test_the_slab_thermal_inertia_is_derived_from_the_runs_own_cells():
    import datetime

    from woof.core.landuse import load_landuse_table

    cfg = _cfg(sf_surface_physics=1)
    needs = si.required_inputs(cfg)
    assert [(need.input.keyword, need.input.kind) for need in needs] == [
        ("thermal_inertia", "derived"), ("mavail", "derived")]
    context = {"ivgtyp": np.array([10, 13, 17, 10]),
               "latitude_deg": np.array([40.0, 40.0, 40.0, -40.0]),
               "start_time": datetime.datetime(2025, 5, 31),  # julian 151: summer north
               "mminlu": "MODIFIED_IGBP_MODIS_NOAH"}
    thc = si._derive_thermal_inertia(cfg, context)
    table = load_landuse_table("MODIFIED_IGBP_MODIS_NOAH", None)
    want = [table.values[season - 1, category - 1, 4] / np.float32(100.0)
            for category, season in ((10, 1), (13, 1), (17, 1), (10, 2))]
    np.testing.assert_array_equal(thc, np.float32(want))
    mavail = si._derive_mavail(cfg, context)
    np.testing.assert_array_equal(mavail, np.float32(
        [table.values[season - 1, category - 1, 1]
         for category, season in ((10, 1), (13, 1), (17, 1), (10, 2))]))
    assert mavail[2] == 1.0 and mavail[0] < 0.5 and mavail[1] < 0.5
    # No sidecar is read for a selection whose inputs are all derived.
    physics = dict(_lake_physics(), sf_lake_physics=0, sf_surface_physics=1,
                   num_soil_layers=5)
    assert not si.reads_surface_statics(physics)
    cells = {"latitude_rad": np.radians(context["latitude_deg"]), "longitude_rad": np.zeros(4),
             "context": context}
    inputs, receipt = si.bind(physics, None, **cells)
    np.testing.assert_array_equal(inputs["thermal_inertia"], thc)
    np.testing.assert_array_equal(inputs["mavail"], mavail)
    # The table's MAVAIL is the default in both modes, as in WRF; only correct mode takes the switch back to 1.
    np.testing.assert_array_equal(si.bind(physics, None, correct=True, **cells)[0]["mavail"], mavail)
    assert "mavail" not in si.bind({**physics, "landuse_mavail": False}, None, correct=True, **cells)[0]
    with pytest.raises(ValueError, match="landuse_mavail = false in exact mode"):
        si.bind({**physics, "landuse_mavail": False}, None, **cells)
    assert receipt["path"] is None
    with pytest.raises(ConfigurationRefusal, match="never read"):
        si.bind(physics, "x.nc", latitude_rad=np.zeros(4), longitude_rad=np.zeros(4),
                context=context)



def test_the_slab_thermal_inertia_needs_the_inits_land_use_inventory():
    import datetime

    context = {"ivgtyp": np.array([10]), "latitude_deg": np.array([40.0]),
               "start_time": datetime.datetime(2025, 5, 31)}
    with pytest.raises(ValueError, match="MMINLU"):
        si._derive_thermal_inertia(_cfg(sf_surface_physics=1), context)


def test_an_mpas_suite_init_refuses_a_soil_column_other_than_four():
    from woof.hex.errors import MpasPortError
    from woof.hex.init_physics import mpas_v842_selection

    for land in ("ruc", "slab", "px"):
        with pytest.raises(MpasPortError, match=f"--land-surface {land}"):
            mpas_v842_selection("mpas_mesoscale_reference", land)
    assert mpas_v842_selection("mpas_mesoscale_reference", "noahmp")["land_surface"] == "noahmp"


def _var_sso_case(values, lat, lon):
    centres = _xyz(np.asarray(lat, float), np.asarray(lon, float))
    # The source's four corners, so the cells' footprint spans every pixel.
    corners = _xyz(np.array([40.0, 40.0, 40.2, 40.2]), np.array([-100.0, -99.8, -100.0, -99.8]))
    geometry = SimpleNamespace(n_cells=len(lat), xyz=centres, vertex_xyz=corners)
    return geometry, _NearestAssigner(centres), _Source(values)


def test_var_sso_is_the_four_point_value_where_the_cell_is_finer_than_the_gcell_ratio():
    from woof.hex import surface_statics as ss

    values = np.arange(400, dtype=np.float64).reshape(20, 20) * 3.0
    geometry, assigner, source = _var_sso_case(values, [40.105], [-99.845])
    # 4.0 * 111 * 0.01 degrees = 4.44 km: a 2 km cell takes the point rule.
    out, receipt = ss.var_sso_cells(geometry, assigner, np.array([2000.0]), source)
    x, y = (float(v[0]) for v in source.latlon_to_xy(np.array([40.105]), np.array([-99.845])))
    ix, iy = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - ix, y - iy
    a, c = values[iy - 1, ix - 1], values[iy - 1, ix]
    b, d = values[iy, ix - 1], values[iy, ix]
    want = (fy * (b * (1 - fx) + d * fx) + (1 - fy) * (a * (1 - fx) + c * fx))
    assert out.dtype == np.float32
    assert abs(float(out[0]) - want) < 1e-3 * abs(want)
    assert receipt["cells_four_pt"] == 1 and receipt["cells_gcell_average"] == 0
    assert receipt["gcell_threshold_km"] == pytest.approx(4.44, abs=1e-3)


def test_var_sso_is_the_pixel_average_where_the_cell_is_coarser_than_the_gcell_ratio():
    from woof.hex import surface_statics as ss

    values = np.full((20, 20), 7.0)
    values[0:5, 0:5] = 12.0
    geometry, assigner, source = _var_sso_case(values, [40.02], [-99.98])
    out, receipt = ss.var_sso_cells(geometry, assigner, np.array([20000.0]), source)
    assert out[0] == np.float32((12.0 * 25 + 7.0 * 375) / 400)
    assert receipt["cells_gcell_average"] == 1 and receipt["cells_four_pt"] == 0


def test_var_sso_falls_to_the_valid_point_mean_then_the_fill_and_is_never_water_masked():
    from woof.hex import surface_statics as ss

    values = np.full((20, 20), 10.0)
    values[10, 15] = np.nan
    values[10, 16] = 30.0
    values[3:6, 3:6] = np.nan
    geometry, assigner, source = _var_sso_case(
        values, [40.105, 40.04], [-99.845, -99.96])
    out, receipt = ss.var_sso_cells(geometry, assigner, np.array([2000.0, 2000.0]), source)
    assert out[0] == np.float32((30.0 + 10.0 + 10.0) / 3)
    assert out[1] == np.float32(ss.VAR_SSO_FILL)
    assert receipt["cells_average_4pt"] == 1 and receipt["cells_filled"] == 1


def test_a_mixed_mesh_averages_its_coarse_cells_and_interpolates_its_fine_ones():
    from woof.hex import surface_statics as ss

    values = np.full((20, 20), 5.0)
    geometry, assigner, source = _var_sso_case(values, [40.02, 40.15], [-99.98, -99.85])
    out, receipt = ss.var_sso_cells(
        geometry, assigner, np.array([30000.0, 1000.0]), source)
    assert out.tolist() == [5.0, 5.0]
    assert receipt["cells_gcell_average"] == 1 and receipt["cells_four_pt"] == 1


@needs_generic_seam
def test_topo_wind_1_reads_var_sso_from_the_surface_statics_file():
    from woof.hex.physics_suites import resolve_physics

    resolved = resolve_physics("arwen_thompson_column", {
        "config_gwdo_scheme": "off", "topo_wind": 1})
    assert resolved.seam == "engine"
    spec = resolved.column_profile["orographic_statistics"]
    assert spec["file"] == "surface_statics"
    assert spec["file_suffix"] == si.FILE_SUFFIX
    assert dict(spec["variables"]) == {"VAR_SSO": "VAR_SSO"}


def test_the_forecast_door_reads_var_sso_from_the_surface_statics_it_is_given(tmp_path):
    from woof.hex import forecast_door

    sidecar = tmp_path / "m.surface_statics.nc"
    sidecar.write_bytes(b"x")
    physics = SimpleNamespace(column_profile={
        "orographic_statistics": {"file": "surface_statics"}, "physics": {"topo_wind": 1, "bl_pbl_physics": 1, "sf_sfclay_physics": 1}})
    arguments = SimpleNamespace(surface_statics=sidecar, orographic_statistics=None,
                                static=None, grid=tmp_path / "m.grid.nc")
    assert forecast_door.resolve_orographic_statistics(
        arguments, physics, "m", tmp_path / "m.grid.nc", None) == sidecar
    # The file is read by the orographic resolver: the surface resolver does
    # not call it "accepted and never read".
    assert forecast_door.resolve_surface_statics(
        arguments, physics, "m", tmp_path / "m.grid.nc", None) is None


def test_verify_sidecar_holds_the_file_to_the_runs_cells(tmp_path):
    import netCDF4

    path = tmp_path / "m.surface_statics.nc"
    lat, lon = np.array([0.1, 0.2]), np.array([0.3, -0.4])
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("nCells", 2)
        d.createVariable("latCell", "f8", ("nCells",))[:] = lat
        d.createVariable("lonCell", "f8", ("nCells",))[:] = lon
        d.setncattr("schema", si.SCHEMA)
    assert si.verify_sidecar(path, latitude_rad=lat, longitude_rad=lon) == {}
    with pytest.raises(ConfigurationRefusal, match="other cells"):
        si.verify_sidecar(path, latitude_rad=lat[::-1], longitude_rad=lon[::-1])


def test_the_cumulus_probe_gives_a_shalconv_selection_cu_sas_so_validation_passes():
    """A suite that sets shalconv=0 carries no cumulus until the bind decides it; the surface-statics probe
    must judge it under CU_SAS (cu_physics=94), the only scheme that reads shalconv."""
    from woof.hex.physics_suites import probe_cumulus
    physics = {"mp_physics": 6, "bl_pbl_physics": 1, "sf_sfclay_physics": 1,
               "sf_surface_physics": 4, "shalconv": 0}
    assert probe_cumulus(physics)["cu_physics"] == 94
    assert probe_cumulus({**physics, "cu_physics": 16})["cu_physics"] == 16
    assert "cu_physics" not in probe_cumulus({**physics, "shalconv": 1})
    cfg = si.plan_config(physics)
    assert cfg.cu_physics == 94 and cfg.shalconv == 0


def test_the_cumulus_probe_leaves_a_conflicting_scoped_pair_to_validation():
    """shalconv=0 (CU_SAS) beside a Grell-Freitas-only setting is a real conflict: the probe takes the GF scheme
    and validate_shalconv_config then refuses shalconv, rather than the probe guessing one of the two."""
    from woof.hex.physics_suites import probe_cumulus
    physics = {"mp_physics": 6, "bl_pbl_physics": 1, "sf_sfclay_physics": 1, "sf_surface_physics": 4,
               "shalconv": 0, "gf_deep_rain_evaporation_booking": True}
    assert probe_cumulus(physics)["cu_physics"] == 3
    # --physics cu_physics=3 --physics ishallow=1 (and Grell 3D's own key): refused as keys without a Grell scheme.
    assert probe_cumulus({"ishallow": 1})["cu_physics"] == 3 and probe_cumulus({"cugd_avedx": 3})["cu_physics"] == 5
    assert "cu_physics" not in probe_cumulus({"ishallow": 0}) and probe_cumulus({"ishallow": 1, "cu_physics": 6})["cu_physics"] == 6
    with pytest.raises(ValueError, match="shalconv"):
        si.plan_config(physics)


@pytest.mark.parametrize("day,latitude", [(196, 40), (20, 40), (196, -40), (20, -40)])
def test_mavail_and_thc_are_wrf_481s_own_words(day, latitude):
    """Against tools/landuse_init_wrf481_oracle: every MODIS category, snow (which changes neither) and sea ice."""
    import datetime

    from woof.hex.surface_signature import ISICE_CATEGORY
    path = Path(__file__).parents[1] / "tools" / "landuse_init_wrf481_oracle" / "words.txt"
    rows = [line.split() for line in path.read_text().splitlines()]
    # fractional_seaice = 1: ice from 2 %, the threshold the hex column route runs.
    rows = [row for row in rows if row[:3] == ["1", str(day), str(latitude)]]
    assert len(rows) == 23
    category = np.array([int(row[4]) for row in rows])
    category[21:] = ISICE_CATEGORY      # the init converts them (classify_native_surface refuses any other)
    context = {"ivgtyp": category, "latitude_deg": np.full(23, float(latitude)),
               "start_time": datetime.datetime(2025, 1, 1) + datetime.timedelta(days=day - 1),
               "mminlu": "MODIFIED_IGBP_MODIS_NOAH"}
    for column, derive in ((5, si._derive_mavail), (6, si._derive_thermal_inertia)):
        want = np.array([int(row[column], 16) for row in rows], np.uint32)
        np.testing.assert_array_equal(derive(None, context).view(np.uint32), want)


@needs_generic_seam
def test_landuse_mavail_is_hexs_own_switch():
    from woof.hex.physics_suites import PhysicsSelectionRefusal, resolve_physics

    def physics(**extra):
        return resolve_physics("arwen_mpas_column", {**extra}).engine_physics

    slab = {"sf_surface_physics": "1", "num_soil_layers": 5}
    for value in (False, "false"):      # the command line hands it over as text
        assert physics(**slab, landuse_mavail=value)["landuse_mavail"] is False
    assert "landuse_mavail" not in physics(**slab)
    with pytest.raises(PhysicsSelectionRefusal, match="uses neither"):
        physics(landuse_mavail=True)
    with pytest.raises(PhysicsSelectionRefusal, match="switch"):
        physics(**slab, landuse_mavail="maybe")


def _mavail_backend(before, asked=False):
    from types import SimpleNamespace

    from woof.hex import cuda_suite_physics_v841 as suite

    class Backend:
        _with_mavail = suite.PersistentSuiteCudaPhysicsBackendV841._with_mavail
        _mavail_rule = suite.PersistentSuiteCudaPhysicsBackendV841._mavail_rule
        _refuse_other_mavail = suite.PersistentSuiteCudaPhysicsBackendV841._refuse_other_mavail
        _note_carried_mavail = suite.PersistentSuiteCudaPhysicsBackendV841._note_carried_mavail
        _adopt_mavail = suite.PersistentSuiteCudaPhysicsBackendV841._adopt_mavail
        _constructor = SimpleNamespace(identity_sha256="table" if before else "one",
                                       identity_before_mavail=before, mavail_asked=asked)

    return Backend()


def _mavail_payload(digest, rule=None):
    from woof.hex import cuda_suite_physics_v841 as suite

    identity = {"constructor_identity_sha256": digest, "other": 1}
    if rule is not None:
        identity.update({suite.MAVAIL_RULE_KEY: rule, suite.MAVAIL_WITHOUT_KEY: "one"})
    return {"identity": identity, "seam": {"identity": {"surface": ["tsk", *(["mavail"] if rule else [])]}}}


def test_a_checkpoint_keeps_the_moisture_availability_it_ran_with(capsys):
    old, table, carried = (_mavail_payload("one"), _mavail_payload("table", "LANDUSE.TBL"),
                           _mavail_payload("table", "1.0"))
    default, asked, off = _mavail_backend("one"), _mavail_backend("one", asked=True), _mavail_backend(None)
    from woof.hex import cuda_suite_physics_v841 as suite
    suite._say_mavail_kept.cache_clear()

    # An older checkpoint goes on with its 1.0 under the default, says so once, and stays marked.
    payload, rule = default._with_mavail(old)
    assert rule == "1.0" and payload["identity"] == table["identity"]
    assert payload["seam"]["identity"]["surface"] == ["mavail", "tsk"]
    assert capsys.readouterr().out == ""        # nothing is said before the checkpoint is accepted
    default._note_carried_mavail(rule)
    _mavail_backend("one")._note_carried_mavail(rule)     # another card's or class's backend
    assert capsys.readouterr().out.count("note:") == 1
    default._mavail_carried = rule
    payload, rule = default._with_mavail(carried)
    assert rule == "1.0" and payload["identity"] == carried["identity"]
    suite._say_mavail_kept.cache_clear()
    default._note_carried_mavail(rule)          # a rollback of the same run
    assert capsys.readouterr().out == ""
    # The table's checkpoint under the table.
    assert _mavail_backend("one")._with_mavail(table) == (
        {**table, "seam": {"identity": {"surface": ["mavail", "tsk"]}}}, "LANDUSE.TBL")
    # landuse_mavail = false: an older checkpoint is its own, and so is a carried 1.0.
    assert off._with_mavail(old) == (old, None)
    payload, rule = off._with_mavail(carried)
    assert rule is None and payload == old
    # What contradicts the checkpoint is refused by name.
    for payload in (old, carried):
        with pytest.raises(ValueError, match="landuse_mavail"):
            asked._with_mavail(payload)
    with pytest.raises(ValueError, match="landuse_mavail"):
        off._with_mavail(table)
    # Another run is left to the identity check.
    other = _mavail_payload("another")
    for backend in (_mavail_backend("one"), off):
        assert backend._with_mavail(other)[0] == other


def test_a_moved_mesh_keeps_the_rule_of_the_run(capsys):
    old, table = _mavail_payload("elsewhere"), _mavail_payload("elsewhere", "LANDUSE.TBL")
    carried = _mavail_payload("elsewhere", "1.0")
    assert _mavail_backend("one")._adopt_mavail(table)          # the new geography's own values
    for source in (old, carried):
        backend = _mavail_backend("one")
        assert not backend._adopt_mavail(source) and backend._mavail_rule == "1.0"
    assert not _mavail_backend(None)._adopt_mavail(old)         # another land surface, or the switch off
    with pytest.raises(ValueError, match="landuse_mavail"):
        _mavail_backend(None)._adopt_mavail(table)
    with pytest.raises(ValueError, match="landuse_mavail"):
        _mavail_backend("one", asked=True)._adopt_mavail(old)


def test_ranks_may_differ_in_the_digest_of_their_own_columns():
    from woof.hex import cuda_suite_physics_v841 as suite
    from woof.hex.drivers import samehost_checks_v841 as checks, samehost_identity_v841 as identity
    path = f"identity/{suite.MAVAIL_WITHOUT_KEY}"
    assert path in identity._EXPECTED_METADATA and path in checks.EXPECTED_METADATA_DIVERGENCE_SUBSTRINGS
    assert f"identity/{suite.MAVAIL_RULE_KEY}" not in identity._EXPECTED_METADATA   # the rule itself must agree
