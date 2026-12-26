"""Plateau-safe column layers and the free forecast's physics ("RDA anywhere" item A8): ``column_levels:
pressure_agl`` puts the water-vapour and lightning layers relative to the ground, and ``woof rda run
--forecast-suite`` picks an allowlisted cumulus row for coarse meshes.  Both are opt-in: every recipe's default
result is unchanged."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import netCDF4 as nc
import numpy as np
import pytest
import yaml

from woof_rda import cli, forecast_suite, levels, physics_mode
from woof_rda.config import is_upstream_recipe
from woof_rda.configs import CONFIGS_DIR, DEFAULT_CONFIGS, FORK_RECIPES
from woof_rda.engines.fourdvar import runner
from woof_rda.errors import RefusedInputError

from test_backgrounds import CONUS_MEDIAN_HPA

AREA_RECIPE = CONFIGS_DIR / FORK_RECIPES[("4dvar", "area")]


def _write_column(path: Path, columns_hpa) -> Path:
    cols = np.asarray(columns_hpa, np.float64)
    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("nCells", cols.shape[0])
        ds.createDimension("nVertLevels", cols.shape[1])
        v = ds.createVariable("pressure", "f8", ("Time", "nCells", "nVertLevels"))
        v[0] = cols * 100.0
    return path


def _plateau(scale: float) -> np.ndarray:
    # a terrain-following column over ground ``scale`` times the CONUS case's pressure (0.59: about 4.5 km, Tibet)
    return np.asarray(CONUS_MEDIAN_HPA) * scale


def test_pressure_agl_gives_upstreams_indices_on_the_conus_case(tmp_path):
    bg = _write_column(tmp_path / "conus.nc", np.tile(CONUS_MEDIAN_HPA, (3, 1)))
    lv = levels.column_levels({"column_levels": "pressure_agl"}, bg)
    assert lv == {"mode": "pressure_agl", "wv": levels.UPSTREAM_WV_LEVELS}
    assert levels.AGL_REFERENCE_HPA == CONUS_MEDIAN_HPA[0]
    rec = levels.as_receipt(lv)
    assert rec["mode"] == "pressure_agl" and rec["agl_reference_hpa"] == levels.AGL_REFERENCE_HPA
    assert "agl_reference_hpa" not in levels.as_receipt(levels.column_levels({"column_levels": "pressure"}, bg))


def test_pressure_refuses_on_a_plateau_and_pressure_agl_does_not(tmp_path):
    bg = _write_column(tmp_path / "tibet.nc", np.tile(_plateau(0.59), (4, 1)))
    with pytest.raises(RefusedInputError, match="no model level lies in the 795.6-590.7 hPa layer"):
        levels.column_levels({"column_levels": "pressure"}, bg)
    lv = levels.column_levels({"column_levels": "pressure_agl"}, bg)
    # a terrain-following column keeps its level-to-ground ratios: the layers are upstream's levels
    assert lv["wv"] == levels.UPSTREAM_WV_LEVELS


def test_pressure_agl_on_a_mixed_domain_follows_the_median_ratio(tmp_path):
    # three plateau columns and two lowland ones whose upper levels flatten (hybrid coordinate): the median ratio
    conus = np.asarray(CONUS_MEDIAN_HPA)
    lowland = conus * 1.03
    # terrain-following up to level 20, then the plateau's levels flatten towards the lowland pressures by level 40
    plateau = conus * np.interp(np.arange(conus.size), [20, 40], [0.59, 0.85])
    bg = _write_column(tmp_path / "mixed.nc", [plateau, plateau, plateau, lowland, lowland])
    p = levels.median_pressure_agl_hpa(bg)
    assert p[0] == pytest.approx(levels.AGL_REFERENCE_HPA)
    assert np.all(np.diff(p) < 0.0)
    lv = levels.column_levels({"column_levels": "pressure_agl"}, bg)
    # the plateau columns are the median: terrain-following below level 20 (the lowest layers start where
    # upstream's do), stretched above it, so the upper layers lie at higher levels
    assert lv == {"mode": "pressure_agl", "wv": ((34, 42), (25, 34), (15, 25))}
    # deterministic: the same file gives the same levels
    assert levels.column_levels({"column_levels": "pressure_agl"}, bg) == lv


def test_pressure_agl_over_sea_level_terrain(tmp_path):
    # ground about 3 % above the CONUS case's: the same depth above ground sits about 3 % higher in pressure
    bg = _write_column(tmp_path / "sea.nc", np.tile(_plateau(1.03), (2, 1)))
    agl = levels.column_levels({"column_levels": "pressure_agl"}, bg)
    prs = levels.column_levels({"column_levels": "pressure"}, bg)
    assert agl["wv"] == levels.UPSTREAM_WV_LEVELS
    assert all(abs(a[0] - b[0]) <= 2 and abs(a[1] - b[1]) <= 2 for a, b in zip(agl["wv"], prs["wv"]))


def test_pressure_agl_refusals(tmp_path):
    cols = np.tile(CONUS_MEDIAN_HPA, (2, 1))
    cols[1, 0] = 0.0
    with pytest.raises(RefusedInputError, match="positive lowest-level pressure"):
        levels.column_levels({"column_levels": "pressure_agl"}, _write_column(tmp_path / "zero.nc", cols))
    bare = tmp_path / "bare.nc"
    with nc.Dataset(str(bare), "w") as ds:
        ds.createDimension("Time", 1)
    with pytest.raises(RefusedInputError, match="pressure_agl needs pressure"):
        levels.column_levels({"column_levels": "pressure_agl"}, bare)
    with pytest.raises(RefusedInputError, match="expected one of"):
        levels.mode({"column_levels": "agl"})


def test_the_fci_proxy_reads_its_layers_in_the_runs_frame(tmp_path):
    bg = _write_column(tmp_path / "tibet.nc", np.tile(_plateau(0.59), (2, 1)))
    lv = levels.column_levels({"column_levels": "pressure_agl"}, bg)
    fci = levels.fci_proxy({}, lv, bg)
    assert fci["k_ranges"] == [list(levels.UPSTREAM_WV_LEVELS[0]), list(levels.UPSTREAM_WV_LEVELS[2])]
    assert fci["layers_hpa"] == [list(x) for x in levels.FCI_WV_LAYERS_HPA]
    o = {"column_levels": "pressure_agl", "fci_wv_proxy": {"layers_hpa": [[901.7, 795.6], [590.7, 346.2]]}}
    assert levels.fci_proxy(o, lv, bg)["k_ranges"] == [list(levels.UPSTREAM_WV_LEVELS[2]),
                                                       list(levels.UPSTREAM_WV_LEVELS[0])]
    # the same recipe layers in absolute pressure are under the plateau's ground
    with pytest.raises(RefusedInputError, match="no model level"):
        levels.fci_proxy(o, {**lv, "mode": "pressure"}, bg)


def test_the_multi_card_driver_names_pressure_agl(tmp_path, monkeypatch):
    D = pytest.importorskip("woof_rda.engines.fourdvar.distributed_4dvar")
    monkeypatch.setattr(D, "refuse_on_metal", lambda *a, **k: None)     # Metal refuses every multi-card run before this
    with pytest.raises(RefusedInputError, match="pressure_agl runs on one card"):
        D.run_distributed_phase_da(routing={}, obs_win_dir=tmp_path, aux_obs_root=None, gpu_ids=[0, 1],
                                   cfg={"observations": {"column_levels": "pressure_agl"}}, run_dir=tmp_path / "r")


def test_forecast_suite_allowlist():
    assert forecast_suite.resolve(None) == "hrrrv5" and forecast_suite.resolve("cumulus") == "hrrrv5-gf"
    with pytest.raises(RefusedInputError, match="UNSUPPORTED --forecast-suite 'convection_permitting'"):
        forecast_suite.resolve("convection_permitting")
    cfg = {"model": {"free_forecast_suite": "hrrrv5", "window_minutes": 15}}
    gf = forecast_suite.apply(cfg, "cumulus")
    assert gf["model"]["free_forecast_convection"] == "cu_grell_freitas" and "free_forecast_convection" not in cfg["model"]
    assert forecast_suite.physics_argv(gf["model"]) == ["config_convection_scheme=cu_grell_freitas"]
    nt = forecast_suite.apply(gf, "hrrrv5-ntiedtke")
    assert forecast_suite.physics_argv(nt["model"]) == ["config_convection_scheme=cu_ntiedtke"]
    assert forecast_suite.receipt_record(nt["model"], "command line") == {
        "name": "hrrrv5-ntiedtke", "physics_suite": "hrrrv5", "physics": ["config_convection_scheme=cu_ntiedtke"],
        "source": "command line"}
    back = forecast_suite.apply(nt, "hrrrv5")
    assert forecast_suite.physics_argv(back["model"]) == [] and forecast_suite.name_of(back["model"]) == "hrrrv5"
    with pytest.raises(RefusedInputError, match="UNSUPPORTED model.free_forecast_convection 'cu_kain_fritsch'"):
        forecast_suite.convection({"free_forecast_convection": "cu_kain_fritsch"})
    with pytest.raises(RefusedInputError, match="runs 'tempo_edmf'"):
        forecast_suite.apply({"model": {"free_forecast_suite": "tempo_edmf"}}, "hrrrv5-gf")
    with pytest.raises(RefusedInputError, match="hrrrv5 suite only"):
        forecast_suite.convection({"free_forecast_suite": "tempo_edmf", "free_forecast_convection": "cu_ntiedtke"})


def test_no_shipped_recipe_names_a_convection_scheme():
    for path in sorted(CONFIGS_DIR.glob("*.yaml")):
        m = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("model") or {}
        assert "free_forecast_convection" not in m and forecast_suite.physics_argv(m) == [], path.name
        if "free_forecast_suite" in m:
            assert m["free_forecast_suite"] == "hrrrv5", path.name


def _cmd(**kw):
    base = dict(mesh_row="r", grid_nc=Path("/g.nc"), static_nc=Path("/s.nc"), init_nc=Path("/i.nc"),
                lbc_dir=Path("/lbc"), start_time_mpas="2026-12-10_12:00:00", hours=1.0, out_dir=Path("/o"),
                scratch_dir=Path("/o/_s"), python_exe="python")
    return runner.build_gpuwm_hex_forecast_cmd(**base, **kw)


def test_the_forecast_command_carries_the_cumulus_override_only_when_asked():
    plain = _cmd()
    assert "--physics" not in plain
    gf = _cmd(physics_overrides=forecast_suite.physics_argv({"free_forecast_convection": "cu_grell_freitas"}))
    i = gf.index("--physics-suite")
    assert gf[i:i + 4] == ["--physics-suite", "hrrrv5", "--physics", "config_convection_scheme=cu_grell_freitas"]
    assert [a for a in gf if a not in ("--physics", "config_convection_scheme=cu_grell_freitas")] == plain


def test_the_spinup_and_the_free_forecast_take_the_same_overrides(tmp_path):
    import datetime as dt

    seen = []
    plan = {"mesh_row": "r", "grid_nc": tmp_path / "g.nc", "static_nc": tmp_path / "s.nc", "init_nc": tmp_path / "i.nc",
            "lbc_dir": tmp_path, "start_dt": dt.datetime(2026, 12, 10), "hours": 12.25, "history_every_minutes": 15,
            "mesh_rows_json": None, "init_xtime": None, "spinup_hours": 12.0, "background": "ifs"}
    m = {"free_forecast_dt_s": 20, "free_forecast_radiation_seconds": 180, "free_forecast_suite": "hrrrv5"}
    with mock.patch.object(runner, "run_gpuwm_hex_forecast", side_effect=lambda **k: seen.append(k) or 1.0):
        plain = runner.run_spinup_leg(plan, cfg={"model": m}, gpu_id=0, out_dir=tmp_path, t0_dt=plan["start_dt"],
                                      physics_mode="correct")
        gf = forecast_suite.apply({"model": m}, "cumulus")
        rec = runner.run_spinup_leg(plan, cfg=gf, gpu_id=0, out_dir=tmp_path, t0_dt=plan["start_dt"],
                                    physics_mode="correct")
    assert seen[0]["physics_overrides"] == [] and "physics" not in plain
    assert seen[1]["physics_overrides"] == forecast_suite.physics_argv(gf["model"]) == rec["physics"]
    # the free forecast's call site reads the same model block
    src = Path(runner.__file__).read_text(encoding="utf-8")
    assert src.count("physics_overrides=rda_forecast_suite.physics_argv(m_cfg)") == 1
    assert src.count("physics_overrides=overrides,") == 1


def test_exact_mode_refuses_a_cumulus_row():
    with pytest.raises(RefusedInputError, match="ran no physics overrides"):
        physics_mode.receipt_record("exact", "hrrrv5", ["config_convection_scheme=cu_grell_freitas"])


def test_the_cumulus_rows_resolve_on_the_hrrrv5_route():
    pytest.importorskip("woof.hex.mpasphys.forecast_v842")
    for conv in forecast_suite.CONVECTION_SCHEMES:
        rec = physics_mode.receipt_record("correct", "hrrrv5", [f"config_convection_scheme={conv}"])
        assert rec["forecast_physics"] == [f"config_convection_scheme={conv}"]
        assert rec["forecast_corrections"] == sorted(physics_mode.UPSTREAM_1_2_4_CORRECTIONS["hrrrv5"])
    assert "forecast_physics" not in physics_mode.receipt_record("correct", "hrrrv5")


def test_run_selections_refuse_upstreams_recipes(tmp_path):
    cfg = yaml.safe_load(AREA_RECIPE.read_text(encoding="utf-8"))
    same, sel = runner.apply_run_selections(cfg, AREA_RECIPE)
    assert same is cfg and sel == {}
    out, sel = runner.apply_run_selections(cfg, AREA_RECIPE, column_levels="pressure_agl", forecast_suite="cumulus")
    assert sel == {"column_levels": "pressure_agl", "forecast_suite": "hrrrv5-gf"}
    assert out["observations"]["column_levels"] == "pressure_agl"
    assert out["model"]["free_forecast_convection"] == "cu_grell_freitas"
    assert cfg["observations"]["column_levels"] == "pressure" and "free_forecast_convection" not in cfg["model"]
    assert runner.apply_run_selections({**cfg, "observations": None}, AREA_RECIPE,
                                       column_levels="pressure_agl")[0]["observations"] == {"column_levels": "pressure_agl"}
    upstream = DEFAULT_CONFIGS[("4dvar", "rrfs")]
    assert is_upstream_recipe(upstream) and not is_upstream_recipe(AREA_RECIPE)
    own = tmp_path / AREA_RECIPE.name                     # a copy of one's own (e.g. a gate's) takes them
    own.write_text(AREA_RECIPE.read_text(encoding="utf-8"), encoding="utf-8")
    assert not is_upstream_recipe(own) and runner.apply_run_selections(cfg, own, column_levels="pressure_agl")[1]
    with pytest.raises(RefusedInputError, match="upstream's recipe"):
        runner.apply_run_selections(yaml.safe_load(upstream.read_text(encoding="utf-8")), upstream,
                                    column_levels="pressure_agl")
    with pytest.raises(RefusedInputError, match="expected one of"):
        runner.apply_run_selections(cfg, AREA_RECIPE, column_levels="sigma")


def _run_args(tmp_path):
    return ["run", "--engine", "4dvar", "--start", "2025-03-15T18:00:00Z", "--mesh-receipt", "m.json",
            "--obs-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")]


def test_the_cli_flags(tmp_path, capsys):
    seen = {}
    with mock.patch.object(runner, "run_full_cycle", side_effect=lambda **k: seen.update(k) or {}), \
         mock.patch.object(cli, "_fourdvar_publish"), mock.patch.object(cli, "_refuse_empty_window"):
        assert cli.main([*_run_args(tmp_path), "--area", "box:80,100,28,38"]) == 0
        assert seen["column_levels"] is None and seen["forecast_suite"] is None
        assert cli.main([*_run_args(tmp_path), "--area", "box:80,100,28,38", "--column-levels", "pressure_agl",
                         "--forecast-suite", "hrrrv5-ntiedtke"]) == 0
        assert seen["column_levels"] == "pressure_agl" and seen["forecast_suite"] == "hrrrv5-ntiedtke"
        assert seen["config_path"] == AREA_RECIPE.resolve()
    assert cli.main([*_run_args(tmp_path), "--area", "box:80,100,28,38", "--forecast-suite", "gfs_v17"]) == 3
    assert "UNSUPPORTED --forecast-suite 'gfs_v17'" in capsys.readouterr().err
    assert cli.main([*_run_args(tmp_path), "--area", "box:80,100,28,38", "--column-levels", "agl"]) == 3
    assert "INVALID observations.column_levels 'agl'" in capsys.readouterr().err
    assert cli.main([*_run_args(tmp_path), "--column-levels", "pressure_agl"]) == 3          # upstream's CONUS recipe
    assert "upstream's recipe" in capsys.readouterr().err
    assert cli.main(["run", "--engine", "fast", "--forecast-suite", "cumulus", "--out-dir", str(tmp_path)]) == 3
    assert "UNSUPPORTED FLAG --forecast-suite" in capsys.readouterr().err


# ---- automatic coarse-tropics choice (user decision 2026-12-13: Grell-Freitas default for coarse tropics) ----


def _grid(path: Path, dx_km: float) -> Path:
    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("nEdges", 4)
        ds.createVariable("dcEdge", "f8", ("nEdges",))[:] = np.full(4, dx_km * 1000.0)
    return path


def _area(lat: float):
    from woof_rda.area import Area
    return Area(kind="circle", spec=f"circle:{lat},0,300", west=-3, east=3, south=lat - 3, north=lat + 3,
                center_lat=lat, center_lon=0.0, radius_km=300.0)


_CFG = {"model": {"free_forecast_suite": "hrrrv5", "window_minutes": 15}}


@pytest.mark.parametrize("dx,lat,expect", [
    (12.0, 15.0, True), (9.0, 23.5, True), (12.0, -10.0, True),      # coarse and tropical, both hemispheres, at the limits
    (8.9, 15.0, False), (3.0, 15.0, False), (12.0, 23.6, False), (12.0, 45.0, False),
])
def test_auto_choice_thresholds(tmp_path, dx, lat, expect):
    got = forecast_suite.auto_choice(_CFG, _area(lat), _grid(tmp_path / "g.nc", dx))
    assert (got is not None) == expect
    if expect:
        assert got["name"] == "hrrrv5-gf" and got["dx_km"] == pytest.approx(dx) and got["center_lat"] == lat
        assert "Grell-Freitas" in got["reason"]


def test_auto_choice_never_applies_to_conus_or_a_recipe_with_its_own_choice(tmp_path):
    g = _grid(tmp_path / "g.nc", 12.0)
    assert forecast_suite.auto_choice(_CFG, None, g) is None
    own = {"model": {**_CFG["model"], "free_forecast_convection": "cu_ntiedtke"}}
    assert forecast_suite.auto_choice(own, _area(10.0), g) is None
    other = {"model": {**_CFG["model"], "free_forecast_suite": "tempo_edmf"}}
    assert forecast_suite.auto_choice(other, _area(10.0), g) is None


def test_auto_choice_falls_back_to_the_hexagon_spacing_of_areaCell(tmp_path):
    p = tmp_path / "g.nc"
    dx = 12000.0
    with nc.Dataset(str(p), "w") as ds:
        ds.createDimension("nCells", 3)
        ds.createVariable("areaCell", "f8", ("nCells",))[:] = np.full(3, dx * dx * 3 ** 0.5 / 2)
    assert forecast_suite.mean_cell_spacing_km(p) == pytest.approx(12.0)


def test_a_refined_core_in_a_coarse_ring_vetoes_the_automatic_choice(tmp_path):
    p = tmp_path / "g.nc"
    with nc.Dataset(str(p), "w") as ds:
        ds.createDimension("nEdges", 100)
        ds.createVariable("dcEdge", "f8", ("nEdges",))[:] = np.r_[np.full(10, 3000.0), np.full(90, 24000.0)]
    assert forecast_suite.auto_choice(_CFG, _area(10.0), p) is None
