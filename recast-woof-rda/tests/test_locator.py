"""The spherical observation locator and the gross-check limits as recipe keys (fork; "RDA anywhere", item A2):
areas across the 180th meridian, over every longitude and near a pole."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import netCDF4 as nc
import numpy as np
import pytest
import yaml
from scipy.spatial import cKDTree

from woof_rda import area as rda_area
from woof_rda import cli, locator, regions
from woof_rda.config import load_and_validate_config, validate_fourdvar_config
from woof_rda.configs import CONFIGS_DIR, FORK_RECIPES
from woof_rda.engines.fast import multi_radar_obs_gpu as mr
from woof_rda.engines.fourdvar import runner
from woof_rda.errors import RefusedInputError

AREA_RECIPE = CONFIGS_DIR / FORK_RECIPES[("4dvar", "area")]
SPHERICAL_RECIPE = CONFIGS_DIR / FORK_RECIPES[("4dvar", "area_spherical")]


def test_the_keys_default_to_upstream():
    assert locator.locator({}) == "planar" and locator.locator({"locator": "spherical"}) == "spherical"
    assert locator.qc_limits({}) == locator.QC_DEFAULTS
    assert locator.QC_DEFAULTS["surface_t_k"] == (230.0, 325.0) and locator.QC_DEFAULTS["upper_wind_ms"] == 90.0
    q = locator.qc_limits({"qc_limits": {"surface_t_k": [180, 325], "surface_wind_ms": 50}})
    assert q["surface_t_k"] == (180.0, 325.0) and q["surface_wind_ms"] == 50.0 and q["raob_t_k"] == (180.0, 330.0)
    with pytest.raises(RefusedInputError, match="INVALID observations.locator"):
        locator.locator({"locator": "flat"})
    for bad in ({"sfc_t": [1, 2]}, {"surface_t_k": [325, 180]}, {"surface_t_k": 230}, {"upper_wind_ms": -1}, [1]):
        with pytest.raises(RefusedInputError, match="INVALID observations.qc_limits"):
            locator.qc_limits({"qc_limits": bad})
    cfg = yaml.safe_load(AREA_RECIPE.read_text())
    cfg["observations"]["locator"] = "flat"
    with pytest.raises(RefusedInputError, match="observations.locator"):
        validate_fourdvar_config(cfg)


def test_the_spherical_recipe_is_the_area_recipe_but_two_keys():
    planar, sph = yaml.safe_load(AREA_RECIPE.read_text()), yaml.safe_load(SPHERICAL_RECIPE.read_text())
    assert sph.pop("recipe_version") == "4dvar_area_spherical_ifs_2026-12-13"
    planar.pop("recipe_version")
    assert sph["observations"].pop("locator") == "spherical"
    assert sph["observations"].pop("qc_limits") == {"surface_t_k": [180.0, 325.0]}
    assert sph == planar
    cfg, _, _ = load_and_validate_config("4dvar", background="ifs", config_arg=SPHERICAL_RECIPE.name)
    assert cfg["region"] == "area"


def _geom(lat, lon):
    return SimpleNamespace(lat_deg=np.asarray(lat, np.float64), lon_deg=np.asarray(lon, np.float64))


def test_the_planar_query_is_upstreams_word_for_word():
    rng = np.random.default_rng(0)
    g = _geom(rng.uniform(30, 40, 500), rng.uniform(-100, -90, 500))
    tree = mr.build_obs_tree(g)
    assert isinstance(tree, cKDTree)
    lat, lon, cos_ref = rng.uniform(30, 40, 64), rng.uniform(-100, -90, 64), 0.8
    d0, i0 = tree.query(np.column_stack([lat, lon * cos_ref]), k=3)
    d1, i1 = mr.query_deg(tree, lat, lon, cos_ref, k=3)
    assert np.array_equal(d0, d1) and np.array_equal(i0, i1)
    assert np.array_equal(tree.data, mr.build_mpas_kdtree(g).data)


def test_the_spherical_locator_wraps_and_reaches_the_poles():
    # cells either side of the 180th meridian: an observation on it is 0.1 degree from both
    g = _geom([0.0, 0.0, 89.9, 89.9], [179.9, -179.9, 0.0, 180.0])
    sph = mr.build_obs_tree(g, "spherical")
    d, i = mr.query_deg(sph, np.array([0.0, 90.0]), np.array([180.0, 37.0]), 1.0, k=1)
    assert d[0] == pytest.approx(0.1, abs=1e-9) and int(i[0]) in (0, 1)
    assert d[1] == pytest.approx(0.1, abs=1e-9) and int(i[1]) in (2, 3)
    # the planar tree does not wrap: an observation at 179.95 is 359.85 degrees from the cell at -179.9
    eq = _geom([0.0, 0.0], [179.0, -179.9])
    d_p, i_p = mr.query_deg(mr.build_obs_tree(eq, "planar"), np.array([0.0]), np.array([179.95]), 1.0)
    d_s, i_s = mr.query_deg(mr.build_obs_tree(eq, "spherical"), np.array([0.0]), np.array([179.95]), 1.0)
    assert (int(i_p[0]), int(i_s[0])) == (0, 1) and d_p[0] == pytest.approx(0.95) and d_s[0] == pytest.approx(0.15)
    # upstream's gates are degrees: on the sphere they are degrees of great-circle arc at any latitude
    g2 = _geom([80.0], [0.0])
    d2, _ = mr.query_deg(mr.build_obs_tree(g2, "spherical"), np.array([80.0]), np.array([0.5]), 1.0)
    assert d2[0] == pytest.approx(0.5 * np.cos(np.radians(80.0)), rel=1e-3)
    with pytest.raises(ValueError):
        mr.build_obs_tree(g2, "flat")


def test_areas_by_locator():
    for spec in ("box:170,-170,-10,10", "cap:S,70", "circle:89,0,500", "box:-180,180,-10,10", "box:0,10,70,75"):
        a = rda_area.parse(spec)
        assert a.needs_spherical and a.regional_refusal("planar") and a.regional_refusal("spherical") is None
    assert not rda_area.parse("box:3,7,50,54").needs_spherical
    g = rda_area.parse("global")
    assert not g.needs_spherical and "global 4D-Var" in g.regional_refusal("spherical")
    cfg = {"region": "area", "observations": {"locator": "spherical"}}
    d = rda_area.parse("box:170,-170,-10,10")
    prof = regions.resolve(cfg, "4dvar", area=d)
    assert prof.area is d and regions.assert_domain_and_radars(d.center_lat, d.center_lon, d.bounds_wesn(), prof) == []
    with pytest.raises(RefusedInputError, match="AREA NOT SUPPORTED"):
        regions.resolve({"region": "area"}, "4dvar", area=d)


def test_builders_across_the_dateline():
    from woof.obs.wis2 import in_box

    assert rda_area.builder_bounds(None, "box:170,-170,-10,10", wraps=True) == (170.0, 190.0, -10.0, 10.0)
    assert rda_area.builder_bounds(None, "cap:N,70", wraps=True) == (-180.0, 180.0, 70.0, 90.0)
    assert rda_area.builder_bounds(None, "box:3,7,50,54", wraps=True) == (3.0, 7.0, 50.0, 54.0)
    w, e, s, n = rda_area.builder_bounds(None, "box:170,-170,-10,10", wraps=True)
    assert in_box([0, 0, 0], [175.0, -175.0, 0.0], (s, n, w, e)).tolist() == [True, True, False]
    for spec in ("box:170,-170,-10,10", "cap:N,70", "box:0,10,70,75"):
        with pytest.raises(RefusedInputError, match="by this builder"):
            rda_area.builder_bounds(None, spec)
    with pytest.raises(RefusedInputError, match="AREA NOT SUPPORTED"):
        rda_area.builder_bounds(None, "global", wraps=True)


def _run_args(tmp_path):
    return ["run", "--engine", "4dvar", "--start", "2025-03-15T18:00:00Z", "--mesh-receipt", "m.json",
            "--obs-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")]


def test_the_cli_takes_the_spherical_recipe_where_the_area_needs_it(tmp_path, capsys):
    seen = {}
    with mock.patch.object(runner, "run_full_cycle", side_effect=lambda **k: seen.update(k) or {}), \
         mock.patch.object(cli, "_fourdvar_publish"), mock.patch.object(cli, "_refuse_empty_window"):
        for spec in ("box:170,-170,-10,10", "cap:S,70", "circle:-75,170,400"):
            assert cli.main([*_run_args(tmp_path), "--area", spec]) == 0
            assert seen["config_path"] == SPHERICAL_RECIPE.resolve() and seen["area"].spec == spec
        assert cli.main([*_run_args(tmp_path), "--area", "box:3,7,50,54"]) == 0
        assert seen["config_path"] == AREA_RECIPE.resolve()
    # the planar recipe named on the command line refuses such an area by name
    assert cli.main([*_run_args(tmp_path), "--area", "box:170,-170,-10,10", "--background", "ifs",
                     "--config", AREA_RECIPE.name]) == 3
    assert "180th meridian" in capsys.readouterr().err


def _mesh_nc(path: Path, lat, lon, nz=2, **fields):
    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("nCells", len(lat))
        ds.createDimension("nEdges", len(lat))
        ds.createDimension("nVertLevels", nz)
        for name, val in (("latCell", lat), ("lonCell", lon), ("latEdge", lat), ("lonEdge", lon)):
            ds.createVariable(name, "f8", ("nCells" if "Cell" in name else "nEdges",))[:] = np.radians(val)
        ds.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = 0
        ds.createVariable("bdyMaskEdge", "i4", ("nEdges",))[:] = 0
        for name, val in fields.items():
            dim = "nEdges" if name == "u" else "nCells"
            ds.createVariable(name, "f4", ("Time", dim, "nVertLevels"))[:] = val


def test_the_anchor_unwraps_the_dateline_and_refuses_a_pole(tmp_path):
    lon = np.array([178.0, 179.0, 179.5, -179.5, -179.0, -178.0])  # stored 0..360 like MPAS
    lat = np.zeros_like(lon)
    n = len(lon)
    _mesh_nc(tmp_path / "init.nc", lat, np.mod(lon, 360.0))
    _mesh_nc(tmp_path / "bg.nc", lat, lon, theta=np.full((1, n, 2), 300.0), qv=np.full((1, n, 2), 0.01),
             u=np.zeros((1, n, 2)))
    _mesh_nc(tmp_path / "hr.nc", lat, lon, theta=np.full((1, n, 2), 301.0), qv=np.full((1, n, 2), 0.01),
             u=np.zeros((1, n, 2)))
    info = runner.apply_scale_selective_synoptic_anchor(tmp_path / "init.nc", tmp_path / "bg.nc", tmp_path / "hr.nc",
                                                        tmp_path / "out.nc")
    assert info["applied"]
    with nc.Dataset(str(tmp_path / "out.nc")) as ds:  # a uniform +1 K difference blends to +0.25 K everywhere
        assert np.allclose(np.asarray(ds["theta"][0]), 300.25, atol=1e-4)
    # a domain spanning 180 degrees or less is untouched by the unwrap: the same words as before
    wlon = np.array([-100.0, -40.0, 20.0, 79.0])
    _mesh_nc(tmp_path / "winit.nc", np.zeros(4), np.mod(wlon, 360.0))
    _mesh_nc(tmp_path / "wbg.nc", np.zeros(4), wlon, theta=np.full((1, 4, 2), 300.0))
    _mesh_nc(tmp_path / "whr.nc", np.zeros(4), wlon, theta=np.full((1, 4, 2), 301.0))
    assert runner.apply_scale_selective_synoptic_anchor(tmp_path / "winit.nc", tmp_path / "wbg.nc",
                                                        tmp_path / "whr.nc", tmp_path / "wout.nc")["applied"]
    plon = np.arange(5.0, 360.0, 10.0)  # a ring round the pole
    plat = np.full_like(plon, 88.0)
    _mesh_nc(tmp_path / "pinit.nc", plat, plon)
    with pytest.raises(RefusedInputError, match="HOURLY ANCHOR REFUSED"):
        runner.apply_scale_selective_synoptic_anchor(tmp_path / "pinit.nc", tmp_path / "bg.nc", tmp_path / "hr.nc",
                                                     tmp_path / "pout.nc")
