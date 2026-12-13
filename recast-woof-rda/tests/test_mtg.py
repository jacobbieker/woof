"""MTG LI and FCI water vapour for the 4dvar engine (fork; reconciliation plan item R5)."""
from __future__ import annotations

import datetime as dt
import math
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import yaml

from woof_rda import cli, levels
from woof_rda.config import load_and_validate_config
from woof_rda.configs import CONFIGS_DIR, FORK_RECIPES
from woof_rda.engines.fourdvar import runner as R
from woof_rda.errors import RefusedInputError
from woof_rda.obs import mtg

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 7, 1, 15, 0, tzinfo=UTC)


class _Arr:
    """A zarr-like 1-D array: shape, chunks, attrs, slicing."""

    def __init__(self, a, chunk=4, **attrs):
        self.a = np.asarray(a)
        self.shape = self.a.shape
        self.chunks = (chunk,)
        self.attrs = attrs

    def __getitem__(self, k):
        return self.a[k]


def _lfl_group():
    """Three LI files of 10 minutes from 14:00Z; flashes in the second and third, one outside the box."""
    base = dt.datetime(2026, 7, 1, 14, 0, tzinfo=UTC)
    starts = [base + dt.timedelta(minutes=10 * i) for i in range(3)]
    iso = lambda t: t.strftime("%Y%m%d%H%M%S")  # noqa: E731  (the store's compact form)
    ep = lambda t: t.timestamp() - mtg.LI_EPOCH_UNIX  # noqa: E731
    rows = [  # file, time, lat, lon, footprint (LI pixels), confidence
        (1, starts[1] + dt.timedelta(minutes=2), 45.0, 10.0, 20, 0.9),
        (1, starts[1] + dt.timedelta(minutes=7), 45.0, 10.0, 2, 0.2),
        (2, starts[2] + dt.timedelta(minutes=1), 60.0, 10.0, 2, 0.9),     # outside the box
        (2, starts[2] + dt.timedelta(minutes=3), 46.0, 11.0, 2, 0.9),
    ]
    s = 0.0027
    return {
        "time_coverage_start": _Arr([iso(t) for t in starts]),
        "time_coverage_end": _Arr([iso(t + dt.timedelta(minutes=10)) for t in starts]),
        "flash_file_index": _Arr([r[0] for r in rows], chunk=2),
        "flash_time": _Arr([ep(r[1]) for r in rows]),
        "latitude": _Arr(np.round(np.array([r[2] for r in rows]) / s).astype(np.int16), scale_factor=s,
                         _FillValue=-32767),
        "longitude": _Arr(np.round(np.array([r[3] for r in rows]) / s).astype(np.int16), scale_factor=s,
                          _FillValue=-32767),
        "flash_footprint": _Arr(np.array([r[4] for r in rows], np.uint16)),
        "flash_filter_confidence": _Arr(np.round(np.array([r[5] for r in rows]) / 0.004).astype(np.uint8),
                                        scale_factor=0.004, _FillValue=255),
    }


BOX = (5.0, 15.0, 40.0, 50.0)


def test_read_li_flashes_selects_time_box_and_confidence():
    g = _lfl_group()
    f = mtg.read_li_flashes(dt.datetime(2026, 7, 1, 14, 0, tzinfo=UTC), dt.datetime(2026, 7, 1, 15, 0, tzinfo=UTC),
                            BOX, group=g)
    assert len(f["time"]) == 3 and f["lat"].max() < 50.0
    assert f["time"][0] == pytest.approx(dt.datetime(2026, 7, 1, 14, 12, tzinfo=UTC).timestamp())
    f = mtg.read_li_flashes(dt.datetime(2026, 7, 1, 14, 0, tzinfo=UTC), dt.datetime(2026, 7, 1, 15, 0, tzinfo=UTC),
                            BOX, min_confidence=0.5, group=g)
    assert len(f["time"]) == 2
    f = mtg.read_li_flashes(dt.datetime(2026, 7, 1, 14, 18, tzinfo=UTC), dt.datetime(2026, 7, 1, 15, 0, tzinfo=UTC),
                            BOX, group=g)
    assert len(f["time"]) == 1


def test_footprint_pixels_to_km2():
    a = mtg.footprint_km2(np.array([1, 1, 10]), np.array([0.0, 45.0, 45.0]), np.array([0.0, 10.0, 10.0]))
    assert a[0] == pytest.approx(4.5 ** 2) and 1.5 * 4.5 ** 2 < a[1] < 1.8 * 4.5 ** 2 and a[2] == pytest.approx(10 * a[1])


def test_flash_extent_density_spreads_a_flash_over_its_footprint():
    lat_c, lon_c = mtg.fed_grid(BOX)
    bins = np.array([0.0, 300.0])
    fl = {"time": np.array([10.0, 20.0, 400.0, 900.0]), "lat": np.array([45.0, 45.0, 45.0, 45.0]),
          "lon": np.array([10.0, 10.0, 10.0, 10.0]), "footprint_km2": np.array([1.0, math.pi * 25.0 ** 2, 1.0, 1.0])}
    fed = mtg.flash_extent_density(fl, bins, lat_c, lon_c)
    assert fed.shape == (2, len(lat_c), len(lon_c))
    iy, ix = np.unravel_index(np.argmax(fed[0]), fed[0].shape)
    assert fed[0, iy, ix] == 2.0                  # both flashes light the centroid's cell once each
    assert 5 <= int((fed[0] > 0).sum()) <= 25     # a 25 km radius disc on 10 km cells
    assert int((fed[1] > 0).sum()) == 1 and fed[1].sum() == 1.0   # the 900 s flash is past the last bin


def test_build_li_writes_the_glm_format_and_the_engine_reads_it(tmp_path):
    out = mtg.build_li(T0, BOX, 60, tmp_path, group=_lfl_group())
    assert out.name == "mtg_li_fed_20260701T1500Z.npz"
    d = np.load(out)
    for key in ("bin_start_epoch", "fed_5min_10km", "lat_centers", "lon_centers"):
        assert key in d
    assert d["fed_5min_10km"].shape == (len(d["bin_start_epoch"]), len(d["lat_centers"]), len(d["lon_centers"]))
    assert d["bin_start_epoch"][0] == (T0 - dt.timedelta(hours=1)).timestamp()
    assert int(d["n_flashes"]) == 3
    # the 4dvar loader's patterns: GOES GLM unless the recipe asks for MTG LI
    assert R._find_first(tmp_path, ("goes*_glm_*.npz",)) is None
    assert R._find_first(tmp_path, ("mtg_li_fed_*.npz",)) == out


def test_build_fci_wv_writes_slots_and_masks(tmp_path):
    ny, nx = 3, 4
    lat, lon = np.meshgrid(np.linspace(44, 46, ny), np.linspace(9, 11, nx), indexing="ij")

    def scene(when, bbox):
        if when.minute == 20:
            raise RuntimeError("no scan")
        ir = np.full((ny, nx), 280.0, np.float32)
        ir[0, 0] = 230.0                  # cold cloud
        return types.SimpleNamespace(time=when.replace(tzinfo=None), lat=lat, lon=lon,
                                     values={6200: np.full((ny, nx), 240.0), 7330: np.full((ny, nx), 255.0), 10400: ir})

    out = mtg.build_fci_wv(T0, BOX, 60, tmp_path, read_scene=scene)
    d = np.load(out)
    assert [str(s) for s in d["slots"]] == ["14:00Z", "14:10Z", "14:30Z", "14:40Z", "14:50Z", "15:00Z"]
    assert d["slot_epoch"][-1] == T0.timestamp()
    assert d["tb_wv63"].shape == (6, ny, nx) and d["clear_sky_mask"][:, 0, 0].sum() == 0
    assert d["clear_sky_mask"].sum() == 6 * (ny * nx - 1)


def test_satellite_terms():
    assert levels.satellite_terms({}) == {"wv": "goes_abi", "lightning": "goes_glm"}
    off = {"goes_abi_clear_wv": False, "goes_glm_lightning": False}
    assert levels.satellite_terms(off) == {"wv": None, "lightning": None}
    assert levels.satellite_terms({**off, "mtg_fci_clear_wv": True, "mtg_li_lightning": True}) == {
        "wv": "mtg_fci", "lightning": "mtg_li"}
    with pytest.raises(RefusedInputError, match="goes_glm_lightning: false"):
        levels.satellite_terms({"mtg_li_lightning": True})


def test_fci_proxy_defaults_and_overrides(tmp_path):
    lv = {"mode": "indices", "wv": levels.UPSTREAM_WV_LEVELS, "glm": levels.UPSTREAM_GLM_LEVELS}
    px = levels.fci_proxy({}, lv, tmp_path / "unused.nc")
    assert px == {"a": [9.0, 11.5], "k_ranges": [[30, 38], [15, 22]], "layers_hpa": None}
    with pytest.raises(RefusedInputError, match="fci_wv_proxy.a"):
        levels.fci_proxy({"fci_wv_proxy": {"a": [9.0]}}, lv, tmp_path / "unused.nc")
    with pytest.raises(RefusedInputError, match="layers_hpa"):
        levels.fci_proxy({"fci_wv_proxy": {"layers_hpa": [[300, 500], [800, 700]]}}, lv, tmp_path / "unused.nc")
    from test_backgrounds import CONUS_MEDIAN_HPA

    with mock.patch.object(levels, "median_pressure_hpa", return_value=np.array(CONUS_MEDIAN_HPA)):
        px = levels.fci_proxy({"fci_wv_proxy": {"a": [8.0, 12.0], "layers_hpa": [[590.7, 346.2], [901.7, 795.6]]}},
                              lv, tmp_path / "bg.nc")
    assert px["a"] == [8.0, 12.0] and px["k_ranges"] == [[30, 38], [15, 22]]


def test_fit_proxy_recovers_a_and_the_layer():
    from test_backgrounds import CONUS_MEDIAN_HPA

    rng = np.random.default_rng(0)
    nz, n = len(CONUS_MEDIAN_HPA), 400
    temp = 300.0 - 1.2 * np.arange(nz)[:, None] + rng.normal(0, 2.0, (nz, n))
    ln_rh = np.log(rng.uniform(0.05, 1.0, (nz, n)))
    k0, k1 = levels.layer_levels(CONUS_MEDIAN_HPA, 750.0, 600.0)
    tb = (temp[k0:k1] - 10.0 * ln_rh[k0:k1]).mean(axis=0) + 3.0
    fit = mtg.fit_proxy(tb, temp, ln_rh, np.array(CONUS_MEDIAN_HPA),
                        layers=((900.0, 750.0), (750.0, 600.0), (600.0, 450.0)))
    assert fit["layer_hpa"] == [750.0, 600.0] and fit["k_range"] == [k0, k1]
    assert fit["a"] == pytest.approx(10.0, abs=1e-6) and fit["bias_K"] == pytest.approx(3.0, abs=1e-6)


def test_the_fci_loader_fills_two_bands(tmp_path):
    from test_fourdvar import _make_numpy_cupy_shim

    ny = nx = 2
    ir = np.full((1, ny, nx), 280.0, np.float32)
    ir[0, 1, 1] = 260.0                    # colder than the background's lowest level by more than 8 K
    np.savez(tmp_path / "mtg_fci_wv_x.npz", slots=np.array(["15:00Z"]), slot_epoch=np.array([T0.timestamp()]),
             lat=np.zeros((ny, nx)), lon=np.zeros((ny, nx)), clear_sky_mask=np.ones((1, ny, nx)),
             box_mask=np.ones((ny, nx)), tb_wv63=np.full((1, ny, nx), 235.0, np.float32),
             tb_wv73=np.full((1, ny, nx), 255.0, np.float32), tb_ir105=ir)
    fake_cp, wrap = _make_numpy_cupy_shim()
    fake_cp.log = lambda a: wrap(np.log(np.asarray(a)))
    fake_all7 = types.ModuleType("woof_rda.engines.fourdvar.all7_obs_operators_gpu")
    fake_all7.GoesAbiClearWvObs = lambda **kw: types.SimpleNamespace(**kw)
    fake_ob = types.ModuleType("woof_rda.engines.fourdvar.obs_and_b_gpu")
    fake_ob.compute_qvs_gpu = lambda t, p: wrap(np.full_like(np.asarray(t), 0.01))

    class _Tree:
        def query(self, pts, k=1):
            return np.zeros(len(pts)), np.arange(len(pts), dtype=np.int32)

    geom = types.SimpleNamespace(bdyWeight=wrap(np.ones(4, dtype=np.float32)))
    temp = wrap(np.repeat(np.arange(40, dtype=np.float32)[:, None] + 275.0, 4, axis=1))
    proxy = {"a": [9.0, 11.5], "k_ranges": [[30, 38], [15, 22]]}
    with mock.patch.dict(sys.modules, {"cupy": fake_cp, "woof_rda.engines.fourdvar.all7_obs_operators_gpu": fake_all7,
                                       "woof_rda.engines.fourdvar.obs_and_b_gpu": fake_ob}):
        ob = R._load_fci_wv_closest(tmp_path, geom, _Tree(), T0, 45.0, temp, wrap(np.full((40, 4), 0.005, np.float32)),
                                    wrap(np.full((40, 4), 50000.0, np.float32)), proxy, stride=1)
        late = R._load_fci_wv_closest(tmp_path, geom, _Tree(), T0 + dt.timedelta(minutes=30), 45.0, temp,
                                      wrap(np.full((40, 4), 0.005, np.float32)),
                                      wrap(np.full((40, 4), 50000.0, np.float32)), proxy, stride=1)
    assert late is None
    assert ob.n_obs == 3 and ob.tb_c09 is None and ob.coeffs == (9.0, 0.0, 11.5)
    assert ob.k_ranges == ((30, 38), (30, 38), (15, 22))
    assert ob.bias_c08 == pytest.approx(235.0 - (275.0 + 33.5 - 9.0 * np.log(0.5)), abs=1e-3)
    assert ob.bias_c10 == pytest.approx(255.0 - (275.0 + 18.0 - 11.5 * np.log(0.5)), abs=1e-3)


def test_the_operator_keeps_upstreams_coefficients_and_skips_a_missing_band():
    src = (Path(R.__file__).parent / "all7_obs_operators_gpu.py").read_text(encoding="utf-8")
    assert "coeffs: Tuple[float, float, float] = (9.0, 10.5, 11.5)" in src
    assert "if tb_obs is None:\n                continue" in src


@pytest.mark.parametrize("region", ["europe", "southern_africa"])
def test_the_fork_recipes_read_mtg(region):
    path = CONFIGS_DIR / FORK_RECIPES[("4dvar", region)]
    cfg, _, _ = load_and_validate_config("4dvar", background="ifs", config_arg=path, verify_lock=True)
    assert levels.satellite_terms(cfg["observations"]) == {"wv": "mtg_fci", "lightning": "mtg_li"}
    assert yaml.safe_load(path.read_text())["observations"]["column_levels"] == "pressure"


def test_upstream_recipes_keep_goes():
    for bg in ("rrfs", "hrrr"):
        cfg, _, _ = load_and_validate_config("4dvar", background=bg, verify_lock=True)
        assert levels.satellite_terms(cfg["observations"]) == {"wv": "goes_abi", "lightning": "goes_glm"}


def test_the_multi_card_driver_refuses_mtg(tmp_path):
    D = pytest.importorskip("woof_rda.engines.fourdvar.distributed_4dvar")
    with pytest.raises(RefusedInputError, match="run on one card"):
        D.run_distributed_phase_da(routing={}, obs_win_dir=tmp_path, aux_obs_root=None, gpu_ids=[0, 1],
                                   cfg={"observations": {"goes_glm_lightning": False, "mtg_li_lightning": True}},
                                   run_dir=tmp_path / "r")


def test_the_cli_door(capsys):
    assert cli.main(["--help"]) == 0
    assert "build-mtg" in capsys.readouterr().out
    assert cli.main(["build-mtg", "li", "--t0", "2026-07-01T15:00Z", "--bounds", "5,4,40,50", "--out-dir", "x"]) == 3
    assert "INVALID --bounds" in capsys.readouterr().err



def test_the_fit_uses_the_engines_saturation():
    t = np.array([300.0, 263.15, 240.0])
    p = np.array([100000.0, 60000.0, 40000.0])
    tc = t - 273.15
    es_w = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
    es_i = 611.2 * np.exp(21.875 * tc / (tc + 265.5))
    w = np.clip((t - 253.15) / 20.0, 0.0, 1.0)
    es = w * es_w + (1 - w) * es_i
    np.testing.assert_allclose(mtg.qvs_engine(t, p), 0.622 * es / (p - es))
