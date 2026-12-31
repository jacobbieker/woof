"""2-D radar composite reflectivity for the 4dvar engine (fork; "RDA anywhere", item A10): the builder on
synthetic store slices, the operator's adjoint, the recipe lock, the CLI door and the refusals."""
from __future__ import annotations

import datetime as dt
import math
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import yaml

from woof_rda import area as rda_area
from woof_rda import cli, coverage, regions
from woof_rda.config import load_and_validate_config, validate_fourdvar_config
from woof_rda.configs import CONFIGS_DIR, FORK_RECIPES
from woof_rda.engines.fourdvar import runner
from woof_rda.errors import MissingDataError, RefusedInputError
from woof_rda.obs import composite as C

UTC = dt.timezone.utc
T0 = dt.datetime(2025, 7, 1, 17, 0, tzinfo=UTC)
NORDIC_BOX = (14.0, 16.0, 62.7, 63.3)


def _nordic_arrays(t0=T0, n_frames=4, flagged=True):
    """A Nordic-composite-like slice: LCC metres around 63N 15E, 1 km, 5-min frames ending at t0; 40 dBZ in a
    block, NaN (no echo) elsewhere, and a no_data corner."""
    x = np.arange(-80, 81, dtype=np.float64) * 1000.0
    y = np.arange(80, -81, -1, dtype=np.float64) * 1000.0
    t = t0.timestamp() - 300.0 * np.arange(n_frames)[::-1]
    v = np.full((n_frames, y.size, x.size), np.nan, np.float32)
    v[:, 70:90, 70:90] = 40.0
    nd = np.zeros(v.shape, np.int8)
    if flagged:
        nd[:, :, :60] = 1                     # the western part (about 14.0 to 14.9E) is unobserved
    return {"x": x, "y": y, "time": t[::-1].copy(), "radar_reflectivity": v, "no_data": nd}


def test_the_builder_on_a_nordic_slice(tmp_path):
    out = C.build_source(C.SOURCES["norway"], T0, NORDIC_BOX, 15, tmp_path, arrays=_nordic_arrays(), snapshot="s1")
    d = np.load(out)
    assert out.name == "composite_dbz_norway_20250701T1700Z.npz" and str(d["schema"]) == C.SCHEMA
    assert str(d["operator"]) == "low_level_max" and float(d["operator_top_m_agl"]) == 3000.0
    assert d["slot_epoch"].tolist() == [T0.timestamp() - 900.0 + 300.0 * k for k in range(4)]
    dbz, no_echo = d["dbz"], d["no_echo"]
    assert dbz.shape == (4, d["lat_centers"].size, d["lon_centers"].size) == no_echo.shape
    assert np.nanmax(dbz) == pytest.approx(40.0, abs=1e-4)                  # a full echo cell keeps its dBZ
    assert no_echo.any() and np.all(np.nan_to_num(dbz[no_echo], nan=-1.0) == 0.0)  # no echo reads 0 dBZ
    west = d["lon_centers"] < 14.5
    assert np.isnan(dbz[:, :, west]).all() and not no_echo[:, :, west].any()  # flagged pixels are unobserved
    assert 0.05 < float(d["area_coverage"]) < 1.0 and str(d["snapshot"]) == "s1"
    # cells within the echo block are the mean in linear Z: between the noise level and 40 dBZ at its edge
    edge = np.isfinite(dbz) & (dbz > 0.0) & (dbz < 39.9)
    assert edge.any() and (dbz[edge] > 0.0).all()


def test_the_builder_through_a_local_icechunk_store(tmp_path):
    icechunk = pytest.importorskip("icechunk")
    zarr = pytest.importorskip("zarr")
    pytest.importorskip("woof.obs.geo_icechunk")
    a = _nordic_arrays(flagged=False)
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "norway_radar.icechunk")))
    session = repo.writable_session("main")
    g = zarr.group(store=session.store)
    for k, v in a.items():
        arr = g.create_array(k, shape=v.shape, dtype=v.dtype)
        arr[...] = v
    g["time"].attrs["units"] = "seconds since 1970-01-01"
    session.commit("synthetic Nordic slice")
    out = C.build_composite(T0, NORDIC_BOX, 15, tmp_path / "o", source="norway", root=str(tmp_path))
    d = np.load(out)
    assert str(d["source"]) == "norway" and d["slot_epoch"].size == 4 and len(str(d["snapshot"])) > 0
    assert float(d["area_coverage"]) == pytest.approx(1.0)


def _opera_arrays(t0):
    """An OPERA-like slice: x, y pixel indices around 50N 5E; hourly frames of the last day light the western
    half of the window (the footprint) and the frames at t0 hold one echo block."""
    xm, ym = C.to_grid(C.SOURCES["opera"], 5.0, 50.0)
    i0, j0 = int(xm / 1000.0), int(-ym / 1000.0)
    x = np.arange(i0 - 80, i0 + 81, dtype=np.float64)
    y = np.arange(j0 - 80, j0 + 81, dtype=np.float64)
    hours = t0.timestamp() - 3600.0 * np.arange(1, 25)
    now = t0.timestamp() - 300.0 * np.arange(3)
    t = np.concatenate([now, hours])
    v = np.full((t.size, y.size, x.size), np.nan, np.float32)
    v[3:, :, :80] = -10.0                          # undetect seen by the radars in the west over the last day
    v[:3, 60:80, 40:60] = 45.0
    return {"x": x, "y": y, "time": t, "base_reflectivity": v}


def test_opera_footprint_and_the_column_maximum(tmp_path):
    t0 = dt.datetime(2026, 7, 2, 15, 0, tzinfo=UTC)
    out = C.build_source(C.SOURCES["opera"], t0, (4.0, 6.0, 49.6, 50.4), 10, tmp_path, arrays=_opera_arrays(t0))
    d = np.load(out)
    assert str(d["operator"]) == "column_max" and "24 hourly frames" in str(d["no_echo_basis"])
    assert d["slot_epoch"].size == 3 and np.nanmax(d["dbz"]) == pytest.approx(45.0, abs=1e-4)
    east = d["lon_centers"] > 5.2
    assert np.isnan(d["dbz"][:, :, east]).all()     # never lit in a day: outside the footprint, not no echo
    assert d["no_echo"][:, :, ~east].any()
    # without the footprint every NaN pixel is unobserved and only the echo block remains
    out2 = C.build_source(C.SOURCES["opera"], t0, (4.0, 6.0, 49.6, 50.4), 10, tmp_path / "nofp",
                          arrays=_opera_arrays(t0), footprint_hours=0, min_area_coverage=0.0)
    assert not np.load(out2)["no_echo"].any()


@pytest.mark.parametrize("key, lon, lat", [
    ("opera", [-30.0, -10.0, 10.0, 25.0, 40.0], [35.0, 70.0, 55.0, 45.0, 60.0]),
    ("norway", [5.0, 15.0, 25.0, 30.0, 12.0], [58.0, 63.0, 70.0, 60.0, 55.0]),
    ("uk", [-8.0, -2.0, 1.5, -6.0, -3.0], [50.0, 49.0, 52.5, 58.5, 61.0])])
def test_the_projections_against_proj(key, lon, lat):
    """woof_rda takes no projection library: the three grids' projections are numpy, checked against PROJ."""
    src = C.SOURCES[key]
    x, y = C.to_grid(src, np.array(lon), np.array(lat))
    lon2, lat2 = C.from_grid(src, x, y)
    assert np.allclose(lon2, lon, atol=1e-6) and np.allclose(lat2, lat, atol=1e-6)
    pyproj = pytest.importorskip("pyproj")
    px, py = pyproj.Transformer.from_crs("EPSG:4326", pyproj.CRS.from_proj4(src.crs), always_xy=True).transform(lon, lat)
    assert np.abs(x - px).max() < 1.0 and np.abs(y - py).max() < 1.0      # under a metre on 1 km grids


def test_uk_rain_rate_to_dbz():
    src = C.SOURCES["uk"]
    v = np.array([[[1.0, 0.0, np.nan, 10.0]]], np.float16)
    dbz, observed = C._frame_dbz(src, {src.variable: v}, 0, slice(0, 1), slice(0, 4), None, C.NOISE_DBZ)
    assert observed.tolist() == [[True, True, False, True]]
    assert dbz[0, 0] == pytest.approx(10.0 * math.log10(200.0), abs=1e-4)      # Z = 200 R^1.6: 23.01 dBZ at 1 mm/h
    assert dbz[0, 3] == pytest.approx(23.0103 + 16.0, abs=1e-3) and np.isnan(dbz[0, 1:3]).all()
    assert src.extra_sigma_dbz == 2.0 and src.operator == "low_level_max"


def test_refusals_by_name(tmp_path):
    for key, word in (("fmi", "NO FMI COMPOSITE"), ("sweden", "NO SWEDEN COMPOSITE")):
        with pytest.raises(MissingDataError, match=word):
            C.build_composite(T0, NORDIC_BOX, 15, tmp_path, source=key)
    with pytest.raises(RefusedInputError, match="UNKNOWN COMPOSITE"):
        C.build_composite(T0, NORDIC_BOX, 15, tmp_path, source="nexrad")
    a = _nordic_arrays()
    with pytest.raises(MissingDataError, match="NO NORWAY COMPOSITE FRAME"):
        C.build_source(C.SOURCES["norway"], T0 + dt.timedelta(hours=2), NORDIC_BOX, 15, tmp_path, arrays=a)
    with pytest.raises(MissingDataError, match="OUTSIDE THE NORWAY COMPOSITE"):
        C.build_source(C.SOURCES["norway"], T0, (40.0, 42.0, 62.7, 63.3), 15, tmp_path, arrays=a)
    a["no_data"][:] = 1
    with pytest.raises(MissingDataError, match="THE NORWAY COMPOSITE OBSERVES 0.0% OF THE AREA"):
        C.build_source(C.SOURCES["norway"], T0, NORDIC_BOX, 15, tmp_path, arrays=a)
    # auto: an area outside every grid is refused without opening a store
    opener = mock.Mock(side_effect=AssertionError("opened"))
    with pytest.raises(MissingDataError, match="NO RADAR COMPOSITE covers the area"):
        C.build_composite(T0, (-100.0, -95.0, 30.0, 35.0), 15, tmp_path, opener=opener)
    opener.assert_not_called()
    # auto falls through a refused source to the next
    seen = []

    def opener2(src):
        seen.append(src.key)
        return (_nordic_arrays(), "s") if src.key == "norway" else (_nordic_arrays(T0 - dt.timedelta(days=1)), "s")
    out = C.build_composite(T0, NORDIC_BOX, 15, tmp_path, opener=opener2)
    assert seen == ["opera", "norway"] and "norway" in out.name


def test_the_main_door(tmp_path):
    with mock.patch.object(C, "build_composite") as b:
        assert cli.main(["build-composite", "--t0", "2025-07-01T17:00Z", "--bounds", "14,16,62.7,63.3",
                         "--source", "norway", "--out-dir", str(tmp_path)]) == 0
    assert b.call_args.args[1] == NORDIC_BOX and b.call_args.kwargs["source"] == "norway"
    assert cli.main(["build-composite", "--t0", "2025-07-01T17:00Z", "--bounds", "14,16,62.7,63.3",
                     "--source", "fmi", "--out-dir", str(tmp_path)]) != 0


# --------------------------------------------------------------------------- the operator
def _cupy():
    try:
        import woof  # noqa: F401  (installs the backend's cupy: the host facade under WOOF_BACKEND=host)
        import woof.backend
        woof.backend.install()
    except Exception as exc:
        pytest.skip(f"no woof backend ({exc})")
    return pytest.importorskip("cupy")


def _geom_tree(n=30):
    from scipy.spatial import cKDTree

    lat = np.repeat(np.linspace(62.8, 63.2, 6), 5)[:n]
    lon = np.tile(np.linspace(14.2, 15.8, 5), 6)[:n]
    z = np.tile(np.arange(10, dtype=np.float64) * 500.0, (n, 1))
    cos_ref = math.cos(math.radians(lat.mean()))
    return SimpleNamespace(lat_deg=lat, lon_deg=lon, z_agl_np=z), cKDTree(np.column_stack([lat, lon * cos_ref]))


def test_level_masks():
    from woof_rda.engines.fourdvar.composite_dbz_gpu import level_mask_for

    z = np.tile(np.arange(10) * 500.0, (3, 1))
    assert level_mask_for(z, np.array([0, 2]), "column_max", float("nan")).all()
    m = level_mask_for(z, np.array([0, 2]), "low_level_max", 3000.0)
    assert m.sum(axis=1).tolist() == [7, 7]
    with pytest.raises(ValueError):
        level_mask_for(z, np.array([0]), "echo_top", 3000.0)


def test_slots_on_the_mesh_and_the_file_choice(tmp_path):
    _cupy()
    from woof_rda.engines.fourdvar.composite_dbz_gpu import load_composite_slots

    geom, tree = _geom_tree()
    out = C.build_source(C.SOURCES["norway"], T0, NORDIC_BOX, 15, tmp_path, arrays=_nordic_arrays(flagged=False))
    eps = [T0.timestamp() - 900.0 + 300.0 * k for k in range(4)] + [T0.timestamp() + 3600.0]
    slots, counts = load_composite_slots(out, geom, tree, eps, sigma_dbz=5.0, echo_min_dbz=10.0, gate_deg=0.05,
                                         half_slot_sec=150.0)
    assert slots[-1] is None and all(s is not None for s in slots[:4]) and counts["slots_matched"] == 4
    assert counts["echo"] > 0 and counts["no_echo"] > 0 and counts["operator"] == "low_level_max"
    s = slots[0]
    assert int((s.is_echo & s.is_clear).sum()) == 0 and s.level_mask.shape == (s.n, 10)
    assert float(s.inv_sigma[0]) == pytest.approx(0.2)
    # the runner takes the file whose frames match the slots, and says which it left
    other = C.build_source(C.SOURCES["norway"], T0 - dt.timedelta(days=1), NORDIC_BOX, 15, tmp_path,
                           arrays=_nordic_arrays(T0 - dt.timedelta(days=1)))
    assert other.name < out.name
    other.rename(tmp_path / "composite_dbz_zz.npz")
    cfg = {"composite_dbz": True, "half_slot_sec": 150.0}
    got, c2 = runner._load_composite(tmp_path, geom, tree, eps, cfg)
    assert got is not None and c2["file"] == out.name and c2["files_ignored"] == ["composite_dbz_zz.npz"]
    assert runner._load_composite(tmp_path, geom, tree, eps, {"half_slot_sec": 150.0}) == (None, {})


def test_the_column_maximum_adjoint_and_the_cotangent_against_finite_differences():
    cp = _cupy()
    from woof_rda.engines.fourdvar import composite_dbz_gpu as G

    rng = np.random.default_rng(3)
    z = cp.asarray(rng.normal(size=(7, 9)).astype(np.float32))
    mask = cp.asarray(rng.random((7, 9)) > 0.3)
    mask[:, 0] = True
    zm, k = G.column_max_fwd(z, mask)
    g = cp.asarray(rng.normal(size=7).astype(np.float32))
    dz = cp.asarray(rng.normal(size=(7, 9)).astype(np.float32))
    zmp, _ = G.column_max_fwd(z + np.float32(1e-3) * dz, mask)       # same argmax for a small step
    lhs = float(cp.sum(g * (zmp - zm))) / 1e-3
    rhs = float(cp.sum(G.column_max_adj(g, k, z.shape) * dz))
    assert lhs == pytest.approx(rhs, rel=1e-2, abs=1e-4)

    # the full term: a few columns, one with rain, one with snow over graupel, one clear with model echo
    nC, nz = 4, 6
    sc = np.zeros((6, nz, nC), np.float32)
    sc[0] = 0.008
    sc[2, 1, 0] = 1.2e-3                       # rain at level 1 of cell 0 (echo cell, obs 40 dBZ)
    sc[2, 0, 0] = 2.0e-4
    sc[4, 3, 1] = 6.0e-4                       # snow at level 3 of cell 1 (echo cell, obs 25 dBZ)
    sc[5, 2, 1] = 1.0e-4
    sc[2, 1, 2] = 3.0e-4                       # rain in a no-echo cell
    state = {"scalars": cp.asarray(sc), "rho": cp.asarray(np.full((nz, nC), 1.0, np.float32)),
             "rho_theta": cp.asarray(np.linspace(300.0, 260.0, nz, dtype=np.float32)[:, None].repeat(nC, 1))}
    model = SimpleNamespace(n_cells=nC, zz_d=cp.ones((nz, nC), dtype=cp.float32))
    slot = G.CompositeSlotObs(
        cell_idx=cp.asarray(np.array([0, 1, 2], np.int32)), z_obs=cp.asarray(np.array([40.0, 25.0, 0.0], np.float32)),
        is_echo=cp.asarray(np.array([True, True, False])), is_clear=cp.asarray(np.array([False, False, True])),
        inv_sigma=cp.full(3, 0.2, dtype=cp.float32), weight=cp.ones(3, dtype=cp.float32),
        level_mask=cp.ones((3, nz), dtype=bool))
    n0r = cp.full((nC, nz), 8.0e6, dtype=cp.float32)
    n0g = cp.full((nC, nz), 5.0e5, dtype=cp.float32)
    rhog = cp.full((nC, nz), 500.0, dtype=cp.float32)

    def cost(s, hail=None):
        cot = {"scalars": cp.zeros((6, nz, nC), dtype=cp.float32)}
        je, jc = G.eval_composite_dbz_and_cotangent(model, dict(state, scalars=s), cot, slot, 1.0, 1.0,
                                                    n0r, n0g, rhog, hail)
        return je + jc, je, jc, cot["scalars"]

    j0, je, jc, cot = cost(state["scalars"])
    assert je > 0.0 and jc > 0.0
    assert float(cp.abs(cot[:, :, 3]).sum()) == 0.0 and float(cp.abs(cot[0]).sum()) == 0.0
    for (i, k, c) in ((2, 1, 0), (4, 3, 1), (2, 1, 2)):
        q = float(sc[i, k, c])
        h = 0.02 * q
        sp, sm = cp.array(state["scalars"]), cp.array(state["scalars"])
        sp[i, k, c] += np.float32(h)
        sm[i, k, c] -= np.float32(h)
        fd = (cost(sp)[0] - cost(sm)[0]) / (2.0 * h)
        assert float(cot[i, k, c]) == pytest.approx(fd, rel=3e-2), (i, k, c)
    # the hail the forecast splits off its graupel (over 0.5 g/kg) is in the composite too, forward and backward
    g = cp.array(state["scalars"])
    g[4] = 0.0
    g[5, 2, 1] = 3.0e-3
    share = cp.full((nC, nz), 0.3, dtype=cp.float32)
    with_hail = cost(g, share)
    assert with_hail[0] != cost(g)[0]
    sp, sm = cp.array(g), cp.array(g)
    sp[5, 2, 1] += np.float32(6.0e-5)
    sm[5, 2, 1] -= np.float32(6.0e-5)
    fd = (cost(sp, share)[0] - cost(sm, share)[0]) / float(sp[5, 2, 1] - sm[5, 2, 1])
    assert float(with_hail[3][5, 2, 1]) == pytest.approx(fd, rel=3e-2)
    # a level below the maximum gets no cotangent
    assert float(cot[2, 0, 0]) == 0.0
    # no slot, or both weights off: nothing
    cot = {"scalars": cp.zeros((6, nz, nC), dtype=cp.float32)}
    assert G.eval_composite_dbz_and_cotangent(model, state, cot, None, 1.0, 1.0, n0r, n0g, rhog) == (0.0, 0.0)
    assert G.eval_composite_dbz_and_cotangent(model, state, cot, slot, 0.0, 0.0, n0r, n0g, rhog) == (0.0, 0.0)


# --------------------------------------------------------------------------- the recipes and the CLI
def test_the_ro_radar_recipes_are_the_ro_recipe_plus_the_radar_terms():
    for key in ("area", "area_spherical"):
        name = FORK_RECIPES[("4dvar", f"{key}_ro_radar")]
        load_and_validate_config("4dvar", background="ifs", config_arg=CONFIGS_DIR / name, verify_lock=True)
        new = yaml.safe_load((CONFIGS_DIR / name).read_text(encoding="utf-8"))
        ro = yaml.safe_load((CONFIGS_DIR / FORK_RECIPES[("4dvar", f"{key}_ro")]).read_text(encoding="utf-8"))
        rad = yaml.safe_load((CONFIGS_DIR / FORK_RECIPES[("4dvar", f"{key}_radar")]).read_text(encoding="utf-8"))
        assert new.pop("recipe_version").endswith("ro_radar_ifs_2026-12-15") and ro.pop("recipe_version")
        rad.pop("recipe_version")
        for k in ("composite_dbz", "composite_sigma_dbz", "composite_echo_min_dbz", "composite_gate_deg"):
            assert new["observations"].pop(k) == rad["observations"][k]
        for st in ("stage1_synoptic", "stage2_storm"):
            w = new[st]["weights"]
            for k in ("w_composite", "w_composite_clear"):
                assert w.pop(k) == rad[st]["weights"][k]
        assert new == ro
        assert new["observations"]["gnss_ro"] is True


def test_the_radar_recipes_are_the_area_recipes_plus_the_composite_term():
    for key in ("area", "area_spherical"):
        name = FORK_RECIPES[("4dvar", f"{key}_radar")]
        assert name.endswith("_2026-12-15.yaml")
        assert FORK_RECIPES[("4dvar", key)].endswith("_2026-12-13.yaml")    # the defaults stay
        cfg, _, _ = load_and_validate_config("4dvar", background="ifs", config_arg=CONFIGS_DIR / name, verify_lock=True)
        new = yaml.safe_load((CONFIGS_DIR / name).read_text(encoding="utf-8"))
        old = yaml.safe_load((CONFIGS_DIR / FORK_RECIPES[("4dvar", key)]).read_text(encoding="utf-8"))
        assert "composite_dbz" not in old["observations"]
        assert new.pop("recipe_version").endswith("2026-12-15") and old.pop("recipe_version").endswith("2026-12-13")
        o = new["observations"]
        assert o.pop("composite_dbz") is True and o.pop("composite_sigma_dbz") == 5.0
        assert o.pop("composite_echo_min_dbz") == 10.0 and o.pop("composite_gate_deg") == 0.05
        w1, w2 = new["stage1_synoptic"]["weights"], new["stage2_storm"]["weights"]
        assert (w1.pop("w_composite"), w1.pop("w_composite_clear")) == (0.0, 0.0)
        assert (w2.pop("w_composite"), w2.pop("w_composite_clear")) == (0.20, 0.20)
        assert new == old
    with_term = {FORK_RECIPES[("4dvar", k)] for k in ("area_radar", "area_spherical_radar", "area_ro_radar",
                                                      "area_spherical_ro_radar")}
    for name in set(FORK_RECIPES.values()) - with_term:
        assert "composite_dbz" not in (yaml.safe_load((CONFIGS_DIR / name).read_text(encoding="utf-8"))
                                       .get("observations") or {})


def test_upstream_recipes_refuse_the_term_and_bad_values_are_refused():
    up, _, _ = load_and_validate_config("4dvar", background="rrfs", verify_lock=True)
    with pytest.raises(RefusedInputError, match="POLICY REFUSAL: composite_dbz"):
        validate_fourdvar_config(dict(up, observations=dict(up["observations"], composite_dbz=True)))
    cfg, _, _ = load_and_validate_config("4dvar", background="ifs",
                                         config_arg=CONFIGS_DIR / FORK_RECIPES[("4dvar", "area_radar")])
    for bad in ({"composite_sigma_dbz": 0.0}, {"composite_gate_deg": -1}, {"composite_echo_min_dbz": "x"},
                {"composite_echo_min_dbz": float("nan")}):
        with pytest.raises(RefusedInputError, match="INVALID observations.composite_"):
            validate_fourdvar_config(dict(cfg, observations=dict(cfg["observations"], **bad)))


def _run_args(tmp_path):
    return ["run", "--engine", "4dvar", "--start", "2025-03-15T18:00:00Z", "--mesh-receipt", "m.json",
            "--obs-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")]


def test_cli_composite_radar_takes_the_radar_recipe(tmp_path, capsys):
    seen = {}
    with mock.patch.object(runner, "run_full_cycle", side_effect=lambda **k: seen.update(k) or {}), \
         mock.patch.object(cli, "_fourdvar_publish"), mock.patch.object(cli, "_refuse_empty_window") as refuse:
        assert cli.main([*_run_args(tmp_path), "--area", "box:3,7,50,54"]) == 0
        assert seen["config_path"] == (CONFIGS_DIR / FORK_RECIPES[("4dvar", "area")]).resolve()
        assert refuse.call_args.kwargs["composite"] is False
        assert cli.main([*_run_args(tmp_path), "--area", "box:3,7,50,54", "--composite-radar"]) == 0
        assert seen["config_path"] == (CONFIGS_DIR / FORK_RECIPES[("4dvar", "area_radar")]).resolve()
        assert refuse.call_args.kwargs["composite"] is True
        assert cli.main([*_run_args(tmp_path), "--area", "cap:N,80", "--composite-radar"]) == 0
        assert seen["config_path"] == (CONFIGS_DIR / FORK_RECIPES[("4dvar", "area_spherical_radar")]).resolve()
        assert cli.main([*_run_args(tmp_path), "--area", "box:3,7,50,54", "--composite-radar",
                         "--radio-occultation"]) == 0
        assert seen["config_path"] == (CONFIGS_DIR / FORK_RECIPES[("4dvar", "area_ro_radar")]).resolve()
        assert refuse.call_args.kwargs["composite"] is True and refuse.call_args.kwargs["gnss_ro"] is True
        assert cli.main([*_run_args(tmp_path), "--area", "cap:N,80", "--composite-radar",
                         "--radio-occultation"]) == 0
        assert seen["config_path"] == (CONFIGS_DIR / FORK_RECIPES[("4dvar", "area_spherical_ro_radar")]).resolve()
    assert cli.main([*_run_args(tmp_path), "--area", "box:3,7,50,54", "--background", "rrfs",
                     "--composite-radar"]) == 3
    assert "--composite-radar picks" in capsys.readouterr().err


def test_the_empty_window_and_a_missing_composite(tmp_path):
    prof = regions.from_area(rda_area.parse("box:14,16,62.7,63.3"))
    aux = tmp_path / "aux"
    aux.mkdir()
    with pytest.raises(MissingDataError, match="NO RADAR COMPOSITE for the area cycle"):
        cli._refuse_empty_window(tmp_path, aux, T0, prof, composite=True)
    C.build_source(C.SOURCES["norway"], T0, NORDIC_BOX, 15, aux, arrays=_nordic_arrays())
    f = next(aux.glob("composite_dbz_*.npz"))
    assert cli._npz_rows(f, T0.timestamp()) > 0
    assert cli._npz_rows(f, T0.timestamp() + 30 * 86400.0) == 0
    cli._refuse_empty_window(tmp_path, aux, T0, prof, composite=True)
    with pytest.raises(MissingDataError, match="NO OBSERVATIONS"):     # counts only for a recipe that reads it
        cli._refuse_empty_window(tmp_path, aux, T0, prof)


def test_coverage_names_the_composites():
    europe = coverage.report(rda_area.parse("circle:48.8,2.3,200"))
    rows = {r["source"]: r for r in europe["radar_composites"]}
    assert rows["opera"]["status"] == "the grid holds the area" and rows["norway"]["grid_fraction"] == 0.0
    assert "4dvar --composite-radar: opera" in europe["radar"]
    assert europe["engines"]["4dvar"]["recipe_composite_radar"] == FORK_RECIPES[("4dvar", "area_radar")]
    assert (europe["engines"]["4dvar"]["recipe_radio_occultation_composite_radar"]
            == FORK_RECIPES[("4dvar", "area_ro_radar")])
    nordic = coverage.report(rda_area.parse("box:14,16,62.7,63.3"))
    assert {r["source"] for r in nordic["radar_composites"] if r["grid_fraction"] > 0} >= {"opera", "norway"}
    tokyo = coverage.report(rda_area.parse("circle:35.7,139.7,300"))
    assert "no radar composite" in tokyo["radar"] and not any(r["grid_fraction"] for r in tokyo["radar_composites"])
    assert "composite opera" in coverage._text(europe)
