"""Non-HRRR backgrounds and pressure-based column levels (fork; plan item R3): the 4dvar engine starts from ifs,
ifs-0p1 or gfs with a recipe that admits them, the mesh receipt records the source, a cold start or anchor must be
valid at the window, and the column operators' levels follow pressure where the recipe asks.  Upstream's
backgrounds and recipes keep upstream's checks and indices."""
from __future__ import annotations

import datetime as dt
import json
import sys
import types
from pathlib import Path
from unittest import mock

import netCDF4 as nc
import numpy as np
import pytest
import yaml

from woof_rda import backgrounds, cli, levels, regions
from woof_rda.config import load_and_validate_config, load_config_lock_table, resolve_config_path
from woof_rda.configs import CONFIG_LOCK_FILE, CONFIGS_DIR, FORK_RECIPES
from woof_rda.engines.fourdvar import runner as R
from woof_rda.errors import RefusedInputError

UTC = dt.timezone.utc

# Domain-median pressure (hPa) of each level of the README CONUS case's init (2025-03-15, 94,592 cells, 59 levels).
CONUS_MEDIAN_HPA = [979.7, 977.5, 975.0, 972.3, 969.1, 965.6, 961.7, 957.2, 952.2, 946.6, 940.3, 933.3, 925.5,
                    916.8, 907.1, 896.3, 884.5, 871.4, 857.0, 841.3, 824.2, 805.6, 785.6, 764.0, 741.0, 716.5,
                    690.6, 663.5, 635.2, 605.8, 575.7, 545.0, 513.9, 482.6, 451.4, 420.5, 390.2, 360.5, 331.8,
                    304.1, 277.5, 252.3, 228.3, 205.7, 184.4, 164.9, 146.9, 130.4, 115.1, 101.1, 88.3, 76.6, 66.0,
                    56.5, 48.1, 40.5, 33.9, 28.0, 22.8]


def test_the_upstream_lock_table_is_upstreams():
    up = json.loads(CONFIG_LOCK_FILE.read_text(encoding="utf-8"))["configs"]
    assert sorted(up) == ["4dvar_hrrr_2026-12-07.yaml", "4dvar_rrfs_2026-12-07.yaml", "fast_2026-12-07.yaml"]
    merged = load_config_lock_table()
    assert {k: merged[k] for k in up} == up
    assert set(merged) - set(up) == set(FORK_RECIPES.values())


@pytest.mark.parametrize("region", ["europe", "southern_africa"])
@pytest.mark.parametrize("background", ["ifs", "ifs-0p1", "gfs"])
def test_the_fork_recipes(region, background):
    name = FORK_RECIPES[("4dvar", region)]
    cfg, path, _ = load_and_validate_config("4dvar", background=background, config_arg=name, verify_lock=True)
    assert path.name == name and cfg["background"] == "ifs"
    assert regions.resolve(cfg, "4dvar").name == region
    o = cfg["observations"]
    assert levels.mode(o) == "pressure"
    assert not any(o[k] for k in ("nexrad_3d_z", "nexrad_3d_vr", "vad_wind_profiles", "goes_abi_clear_wv",
                                  "goes_glm_lightning"))
    # everything else is upstream's rrfs recipe
    up = yaml.safe_load((CONFIGS_DIR / "4dvar_rrfs_2026-12-07.yaml").read_text(encoding="utf-8"))
    for key in ("guardrails", "hardware_gates"):
        assert cfg[key] == up[key]
    # but the free forecast's history codec (the MPAS physics route has no deflate-fast writer)
    assert cfg["model"].pop("free_forecast_history_codec") == "deflate" and cfg["model"] == up["model"]
    for key in ("stage1_synoptic", "stage2_storm"):     # and WIS2's upper-air temperature and humidity (w_upper_tq)
        mine = {**cfg[key], "weights": {k: v for k, v in cfg[key]["weights"].items() if k != "w_upper_tq"}}
        ups = {**up[key], "weights": {k: v for k, v in up[key]["weights"].items() if k != "w_upper_tq"}}
        assert mine == ups


def test_background_refusals(tmp_path):
    with pytest.raises(RefusedInputError, match="NO DEFAULT RECIPE.*4dvar_europe_ifs"):
        resolve_config_path("4dvar", background="ifs")
    with pytest.raises(RefusedInputError, match="INVALID BACKGROUND"):
        resolve_config_path("4dvar", background="aifs")
    with pytest.raises(RefusedInputError, match="BACKGROUND MISMATCH"):
        load_and_validate_config("4dvar", background="hrrr", config_arg=FORK_RECIPES[("4dvar", "europe")])
    with pytest.raises(RefusedInputError, match="BACKGROUND MISMATCH"):
        load_and_validate_config("4dvar", background="gfs", config_arg="4dvar_rrfs_2026-12-07.yaml")
    up = yaml.safe_load((CONFIGS_DIR / "4dvar_rrfs_2026-12-07.yaml").read_text(encoding="utf-8"))
    p = tmp_path / "r.yaml"
    p.write_text(yaml.safe_dump({**up, "backgrounds": ["gfs"]}), encoding="utf-8")
    with pytest.raises(RefusedInputError, match="'backgrounds' is for recipes"):
        load_and_validate_config("4dvar", background="rrfs", config_arg=p)
    p.write_text(yaml.safe_dump({**up, "background": "gfs", "backgrounds": ["aifs"]}), encoding="utf-8")
    with pytest.raises(RefusedInputError, match="INVALID backgrounds entry"):
        load_and_validate_config("4dvar", background="gfs", config_arg=p)


def test_the_cli_refuses_a_global_background_on_upstreams_fast_recipe(capsys):
    # fork (A9): a global background takes the fork's any-WSR-88D fast recipe; upstream's fast recipe refuses it
    assert cli.main(["run", "--engine", "fast", "--background", "ifs", "--config", "fast_2026-12-07.yaml",
                     "--out-dir", "o"]) == 3
    assert "BACKGROUND MISMATCH" in capsys.readouterr().err
    assert cli.main(["run", "--engine", "fast", "--background", "era5", "--out-dir", "o"]) == 3
    capsys.readouterr()
    assert cli.main(["run", "--engine", "4dvar", "--background", "gfs", "--out-dir", "o"]) == 3
    assert "NO DEFAULT RECIPE" in capsys.readouterr().err


def test_work_dir_sources(tmp_path):
    assert backgrounds.work_dir_sources(tmp_path) == {}
    (tmp_path / "regional-plan.json").write_text(json.dumps({"source": {"id": "ifs"}, "boundary_source": None}))
    assert backgrounds.work_dir_sources(tmp_path) == {"background_source": "ifs", "lbc_source": "ifs"}
    (tmp_path / "regional-plan.json").write_text(json.dumps({"source": {"id": "ifs-0p1"},
                                                            "boundary_source": {"id": "gfs"}}))
    assert backgrounds.work_dir_sources(tmp_path) == {"background_source": "ifs-0p1", "lbc_source": "gfs"}


def test_check_mesh_receipt():
    p = Path("mesh_receipt.json")
    assert backgrounds.check_mesh_receipt("hrrr", {}, p) == {}                       # upstream: no new check
    assert backgrounds.check_mesh_receipt("rrfs", {"background_source": "hrrr"}, p) == {"background_source": "hrrr"}
    with pytest.raises(RefusedInputError, match="records its source"):
        backgrounds.check_mesh_receipt("ifs", {}, p)
    with pytest.raises(RefusedInputError, match="background_source is 'hrrr'"):
        backgrounds.check_mesh_receipt("ifs", {"background_source": "hrrr"}, p)
    with pytest.raises(RefusedInputError, match="lbc_source is 'ifs'"):
        backgrounds.check_mesh_receipt("gfs", {"background_source": "gfs-gdex", "lbc_source": "ifs"}, p)
    assert backgrounds.check_mesh_receipt("gfs", {"background_source": "gfs-gdex", "lbc_source": "gfs"}, p)


def _write_xtime(p: Path, xt: str) -> None:
    with nc.Dataset(str(p), "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("StrLen", 64)
        v = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        v[0, :] = np.array(list(xt.ljust(64)), dtype="S1")


def _receipt(tmp_path: Path, init_xtime: str, **extra) -> Path:
    for n in ("g.nc", "s.nc"):
        (tmp_path / n).write_bytes(b"x")
    lbc = tmp_path / "lbc"
    lbc.mkdir(exist_ok=True)
    _write_xtime(tmp_path / "init.nc", init_xtime)
    rec = tmp_path / "mesh_receipt.json"
    rec.write_text(json.dumps({"mesh_row": "q3.test", "grid_nc": str(tmp_path / "g.nc"),
                               "static_nc": str(tmp_path / "s.nc"), "init_nc": str(tmp_path / "init.nc"),
                               "lbc_dir": str(lbc), **extra}), encoding="utf-8")
    return rec


def test_fork_routing_cold_start(tmp_path):
    t0 = dt.datetime(2026, 2, 9, 12, 0, tzinfo=UTC)
    rec = _receipt(tmp_path, "2026-02-09_11:45:00", background_source="ifs", lbc_source="ifs")
    rt = R.resolve_init_routing(background="ifs", mesh_receipt_path=rec, t0_dt=t0, window_minutes=15)
    assert rt["background"] == "ifs" and rt["background_source"] == "ifs" and rt["lbc_source"] == "ifs"
    assert rt["bg_beg_nc"] == rt["init_nc"]
    # an init from the 06Z cycle's analysis is not valid in the 11:45-12:00 window
    rec = _receipt(tmp_path, "2026-02-09_06:00:00", background_source="ifs", lbc_source="ifs")
    with pytest.raises(RefusedInputError, match="XTIME MISMATCH on cold start"):
        R.resolve_init_routing(background="ifs", mesh_receipt_path=rec, t0_dt=t0, window_minutes=15)
    # upstream's backgrounds keep upstream's routing (no cold-start check, receipt without sources)
    rec = _receipt(tmp_path, "2026-02-09_06:00:00")
    rt = R.resolve_init_routing(background="rrfs", mesh_receipt_path=rec, t0_dt=t0, window_minutes=15)
    assert rt["lbc_source"] == "rrfs" and "background_source" not in rt


def test_check_anchor():
    t0 = dt.datetime(2026, 2, 9, 12, 0, tzinfo=UTC)
    backgrounds.check_anchor("hrrr", None, t0, Path("a.nc"))
    backgrounds.check_anchor("ifs", t0, t0, Path("a.nc"))
    with pytest.raises(RefusedInputError, match="hourly-anchor-nc"):
        backgrounds.check_anchor("ifs", t0 - dt.timedelta(hours=6), t0, Path("a.nc"))


def test_pressure_layers_give_upstreams_indices_on_the_conus_case():
    p = CONUS_MEDIAN_HPA
    assert tuple(levels.layer_levels(p, b, t) for b, t in levels.WV_LAYERS_HPA) == levels.UPSTREAM_WV_LEVELS
    assert levels.layer_levels(p, *levels.GLM_LAYER_HPA) == levels.UPSTREAM_GLM_LEVELS


def test_pressure_layers_move_over_a_plateau():
    # the same mesh over a 1.3 km plateau: every level sits about 150 hPa lower in pressure
    p = [x * 0.85 for x in CONUS_MEDIAN_HPA]
    wv = tuple(levels.layer_levels(p, b, t) for b, t in levels.WV_LAYERS_HPA)
    assert wv != levels.UPSTREAM_WV_LEVELS and all(k0 < k1 for k0, k1 in wv)
    assert wv[0][0] < 30 and wv[2][0] < 15
    with pytest.raises(RefusedInputError, match="no model level"):
        levels.layer_levels(p[:3], 590.7, 346.2)


def test_column_levels(tmp_path):
    lv = levels.column_levels({}, tmp_path / "unread.nc")         # indices mode never opens the file
    assert lv == {"mode": "indices", "wv": levels.UPSTREAM_WV_LEVELS, "glm": levels.UPSTREAM_GLM_LEVELS}
    bg = tmp_path / "bg.nc"
    with nc.Dataset(str(bg), "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("nCells", 3)
        ds.createDimension("nVertLevels", len(CONUS_MEDIAN_HPA))
        v = ds.createVariable("pressure", "f4", ("Time", "nCells", "nVertLevels"))
        v[0] = np.tile(np.asarray(CONUS_MEDIAN_HPA, np.float32) * 100.0, (3, 1))
    lv = levels.column_levels({"column_levels": "pressure"}, bg)
    assert lv["mode"] == "pressure" and lv["wv"] == levels.UPSTREAM_WV_LEVELS and lv["glm"] == levels.UPSTREAM_GLM_LEVELS
    assert levels.as_receipt(lv)["wv"] == [[30, 38], [22, 30], [15, 22]]
    with pytest.raises(RefusedInputError, match="column_levels"):
        levels.mode({"column_levels": "sigma"})
    bare = tmp_path / "bare.nc"
    with nc.Dataset(str(bare), "w") as ds:
        ds.createDimension("Time", 1)
    with pytest.raises(RefusedInputError, match="pressure_base and pressure_p"):
        levels.column_levels({"column_levels": "pressure"}, bare)


def test_the_operators_default_to_upstreams_indices():
    src = (Path(R.__file__).parent / "all7_obs_operators_gpu.py").read_text(encoding="utf-8")
    assert "k_ranges: Tuple[Tuple[int, int], ...] = ((30, 38), (22, 30), (15, 22))" in src
    assert "k_range: Tuple[int, int] = (16, 30)" in src
    assert levels.UPSTREAM_WV_LEVELS == ((30, 38), (22, 30), (15, 22)) and levels.UPSTREAM_GLM_LEVELS == (16, 30)


def test_the_abi_bias_follows_the_levels(tmp_path):
    """The WV proxy's background bias reads the levels it is given (upstream's by default)."""
    from test_fourdvar import _make_numpy_cupy_shim

    ny = nx = 2
    np.savez(tmp_path / "goes19_abi_x.npz", slots=np.array(["12:00Z"]), lat=np.zeros((ny, nx)), lon=np.zeros((ny, nx)),
             clear_sky_mask=np.ones((1, ny, nx)), box_mask=np.ones((ny, nx)),
             tb_C08=np.full((1, ny, nx), 235.0, np.float32), tb_C09=np.full((1, ny, nx), 245.0, np.float32),
             tb_C10=np.full((1, ny, nx), 255.0, np.float32))
    fake_cp, wrap = _make_numpy_cupy_shim()
    fake_cp.log = lambda a: wrap(np.log(np.asarray(a)))
    fake_all7 = types.ModuleType("woof_rda.engines.fourdvar.all7_obs_operators_gpu")
    fake_all7.GoesAbiClearWvObs = lambda **kw: types.SimpleNamespace(**kw)
    fake_ob = types.ModuleType("woof_rda.engines.fourdvar.obs_and_b_gpu")
    fake_ob.compute_qvs_gpu = lambda t, p: wrap(np.full_like(np.asarray(t), 0.01))

    class _Tree:
        def query(self, pts, k=1):
            return np.zeros(len(pts)), np.zeros(len(pts), dtype=np.int32)

    geom = types.SimpleNamespace(bdyWeight=wrap(np.ones(4, dtype=np.float32)))
    temp = wrap(np.repeat(np.arange(40, dtype=np.float32)[:, None] + 200.0, 4, axis=1))
    args = (tmp_path, geom, _Tree(), dt.datetime(2026, 2, 9, 12, 0, tzinfo=UTC), 35.0, temp,
            wrap(np.full((40, 4), 0.005, np.float32)), wrap(np.full((40, 4), 50000.0, np.float32)))
    with mock.patch.dict(sys.modules, {"cupy": fake_cp, "woof_rda.engines.fourdvar.all7_obs_operators_gpu": fake_all7,
                                       "woof_rda.engines.fourdvar.obs_and_b_gpu": fake_ob}):
        up = R._load_goes_abi_closest(*args, stride=1)
        moved = R._load_goes_abi_closest(*args, stride=1, k_ranges=((20, 28), (12, 20), (5, 12)))
    assert up.k_ranges == levels.UPSTREAM_WV_LEVELS
    log_rh = 9.0 * np.log(0.5)
    assert up.bias_c08 == pytest.approx(235.0 - (200.0 + 33.5 - log_rh), abs=1e-3)   # levels 30..37
    assert moved.bias_c08 == pytest.approx(235.0 - (200.0 + 23.5 - log_rh), abs=1e-3)  # levels 20..27


def test_the_multi_card_driver_refuses_pressure_levels(tmp_path):
    D = pytest.importorskip("woof_rda.engines.fourdvar.distributed_4dvar")
    with pytest.raises(RefusedInputError, match="runs on one card"):
        D.run_distributed_phase_da(routing={}, obs_win_dir=tmp_path, aux_obs_root=None, gpu_ids=[0, 1],
                                   cfg={"observations": {"column_levels": "pressure"}}, run_dir=tmp_path / "r")
