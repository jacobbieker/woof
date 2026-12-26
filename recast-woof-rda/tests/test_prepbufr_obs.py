"""GDAS PrepBUFR and GNSS-RO for the 4dvar engine, radio occultation term and per-family sources (fork; "RDA
anywhere" item A4)."""
from __future__ import annotations

import datetime as dt
import json
from unittest import mock

import numpy as np
import pytest

from woof_rda import cli, obs_sources
from woof_rda.config import load_and_validate_config, validate_fourdvar_config
from woof_rda.configs import FORK_RECIPES
from woof_rda.errors import MissingDataError, RefusedInputError
from woof_rda.obs import prepbufr_obs as P
from woof_rda.obs import wis2_obs as W

pytest.importorskip("woof.obs.wis2")

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
NAN = np.nan


def test_gdas_cycles_cover_the_window():
    c = P.gdas_cycles(T0 - dt.timedelta(minutes=90), T0)
    assert c == [dt.datetime(2026, 12, 10, 12, tzinfo=UTC)]
    # 14:30-16:00 meets the 12Z dump (09-15Z) and the 18Z dump (15-21Z)
    t = dt.datetime(2026, 12, 10, 16, tzinfo=UTC)
    assert P.gdas_cycles(t - dt.timedelta(minutes=90), t) == [t.replace(hour=12), t.replace(hour=18)]
    # 20:00 to 00:00 crosses the day: the 00Z dump of the next day starts at 21Z
    t = dt.datetime(2026, 12, 11, 0, tzinfo=UTC)
    assert P.gdas_cycles(t - dt.timedelta(hours=4), t) == [dt.datetime(2026, 12, 10, 18, tzinfo=UTC), t]
    assert P.gdas_cycles(t - dt.timedelta(hours=3), t) == [t]


def _rows(n, **kw):
    base = {"lat": np.full(n, 30.0, np.float32), "lon": np.full(n, -150.0, np.float32),
            "p_pa": np.full(n, NAN, np.float32), "z_m": np.full(n, NAN, np.float32),
            "elev_m": np.full(n, NAN, np.float32), "T_k": np.full(n, NAN, np.float32),
            "qv": np.full(n, NAN, np.float32), "u": np.full(n, NAN, np.float32), "v": np.full(n, NAN, np.float32),
            "epoch": np.full(n, T0.timestamp() - 600.0), "station": np.array([f"S{i}" for i in range(n)])}
    for k, v in kw.items():
        base[k] = np.asarray(v, base[k].dtype)
    return base


def _prep():
    return {
        P.FAM_RAOB: _rows(3, p_pa=[85000.0, 50000.0, NAN], z_m=[1500.0, NAN, 3000.0], T_k=[280.0, 255.0, 270.0],
                          qv=[0.006, 0.001, NAN], u=[5.0, 10.0, 1.0], v=[0.0, 1.0, 2.0], station=["91285"] * 3),
        P.FAM_AIRCRAFT: _rows(1, p_pa=[30000.0], T_k=[230.0], u=[40.0], v=[0.0]),
        P.FAM_SFC: _rows(3, lon=[-150.0, -150.0, 40.0], p_pa=[101000.0] * 3, T_k=[290.0, 291.0, 292.0],
                         qv=[0.01] * 3, elev_m=[5.0] * 3,
                         epoch=[T0.timestamp() - 600.0, T0.timestamp() - 7200.0, T0.timestamp() - 600.0]),
        # two AMVs in one 25 km box and layer, one in another layer
        P.FAM_SATWND: _rows(3, p_pa=[40000.0, 40100.0, 70000.0], u=[20.0, 21.0, 5.0], v=[0.0, 0.0, 0.0],
                            lat=[30.0, 30.01, 30.0]),
    }


def _ro():
    n = 4
    return {"lat": np.full(n, 30.0, np.float32), "lon": np.array([-150.0, -150.0, -150.0, 100.0], np.float32),
            "z_m": np.array([500.0, 2000.0, 8000.0, 2000.0], np.float32),
            "p_pa": np.full(n, NAN, np.float32), "N_obs": np.array([320.0, 250.0, 110.0, 250.0], np.float32),
            "epoch": np.full(n, T0.timestamp() - 3600.0), "station": np.array(["RO1"] * 3 + ["RO2"])}


def _fake_oi():
    return mock.patch.multiple(
        "woof_rda.engines.global_4dvar.obs_ingest", _compile_helper=mock.DEFAULT,
        decode_prepbufr=mock.Mock(return_value=(_prep(), {})), decode_gpsro=mock.Mock(return_value=(_ro(), {})))


def test_build_prepbufr_writes_the_engines_files(tmp_path):
    pytest.importorskip("eccodes")      # woof_rda.engines.global_4dvar.obs_ingest imports it
    raw = tmp_path / "raw"
    raw.mkdir()
    for n in ("prepbufr.gdas.20261210.t12z.nr", "gdas.gpsro.t12z.20261210.bufr"):
        (raw / n).write_bytes(b"x")
    out = tmp_path / "out"
    with _fake_oi():
        rec = P.build_prepbufr(T0, (-160.0, -140.0, 20.0, 40.0), out, raw_dir=raw, sources=())
    tag = "20261210T1200Z"
    sfc = np.load(out / f"surface_dense_prepbufr_{tag}.npz", allow_pickle=True)
    assert list(sfc["T2m_k"]) == [290.0]                      # outside the box and before the window dropped
    for k in ("split_withheld", "epoch", "lat", "lon", "T2m_k", "qv2m", "u10", "v10", "station", "in_da_window",
              "psfc_pa", "elev_m", "family"):
        assert k in sfc
    raob = np.load(out / f"raob_prepbufr_{tag}.npz", allow_pickle=True)
    held = np.load(out / "verif" / f"raob_prepbufr_{tag}.npz", allow_pickle=True)
    allr = {k: np.concatenate([raob[k], held[k]]) for k in ("pressure_pa", "z_msl", "Td_k")}
    assert len(allr["pressure_pa"]) == 3
    assert np.all(np.isfinite(allr["pressure_pa"])) and np.all(np.isfinite(allr["z_msl"]))   # ISA filled
    assert np.sum(np.isfinite(allr["Td_k"])) == 2
    ac = np.load(out / f"acars_prepbufr_{tag}.npz", allow_pickle=True)
    ac_h = np.load(out / "verif" / f"acars_prepbufr_{tag}.npz", allow_pickle=True)
    fams = list(ac["family"]) + list(ac_h["family"])
    assert sorted(fams) == ["aircraft", "amv", "amv"]          # AMVs thinned to one per box and layer
    assert "z_m" in ac and "in_da_window" in ac
    ro = np.load(out / f"ro_gdas_{tag}.npz", allow_pickle=True)
    assert tuple(ro.files[:len(W.RO_COLUMNS)]) == W.RO_COLUMNS
    assert list(ro["z_msl"]) == [500.0, 2000.0, 8000.0] and len(set(ro["profile"])) == 1
    assert rec["files"]["prepbufr"][0].endswith("t12z.nr") and rec["missing"] == []
    assert json.loads((out / f"prepbufr_{tag}.json").read_text())["holdout_pct"] == 20


def test_build_prepbufr_across_the_dateline(tmp_path):
    pytest.importorskip("eccodes")      # woof_rda.engines.global_4dvar.obs_ingest imports it
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "gdas.gpsro.t12z.20261210.bufr").write_bytes(b"x")
    ro = _ro()
    ro["lon"] = np.array([179.5, -179.5, 170.0, 100.0], np.float32)
    with mock.patch.multiple("woof_rda.engines.global_4dvar.obs_ingest", _compile_helper=mock.DEFAULT,
                             decode_gpsro=mock.Mock(return_value=(ro, {}))):
        P.build_prepbufr(T0, (175.0, 185.0, 20.0, 40.0), tmp_path, raw_dir=raw, kinds=("gpsro",), sources=())
    d = np.load(tmp_path / "ro_gdas_20261210T1200Z.npz", allow_pickle=True)
    assert list(d["lon"]) == [179.5, -179.5]


def test_build_prepbufr_refuses_by_name_with_no_file(tmp_path):
    pytest.importorskip("eccodes")      # woof_rda.engines.global_4dvar.obs_ingest imports it
    with mock.patch.object(P, "_get", return_value=False), \
            mock.patch("woof_rda.engines.global_4dvar.obs_ingest._compile_helper"):
        with pytest.raises(MissingDataError, match="NO GDAS FILES.*prepbufr 2026-12-10T12Z.*nomads"):
            P.build_prepbufr(T0, (-160.0, -140.0, 20.0, 40.0), tmp_path, cache_dir=tmp_path / "c")
    with pytest.raises(RefusedInputError, match="--kinds"):
        P.build_prepbufr(T0, (-160.0, -140.0, 20.0, 40.0), tmp_path, kinds=("radar",))


def test_fetch_tries_the_sources_in_order(tmp_path):
    seen = []

    def fake_get(url, dest, why=None):
        seen.append(url)
        if "gdex" in url:
            import tarfile
            import io

            with tarfile.open(dest, "w:gz") as tf:
                for name in ("prepbufr.gdas.20261210.t06z.nr", "prepbufr.gdas.20261210.t12z.nr"):
                    info = tarfile.TarInfo(name)
                    info.size = 3
                    tf.addfile(info, io.BytesIO(b"abc"))
            return True
        return False

    with mock.patch.object(P, "_get", side_effect=fake_get):
        p = P.fetch("prepbufr", T0, tmp_path)
    assert p == tmp_path / "prepbufr.gdas.20261210.t12z.nr" and p.read_bytes() == b"abc"
    assert ["nomads" in seen[0], "amazonaws" in seen[1], "d337000/tarfiles/2026/prepbufr.20261210.nr.tar.gz" in seen[2]] \
        == [True, True, True]
    # the next cycle of that day comes from the cache, with no fetch
    with mock.patch.object(P, "_get", side_effect=AssertionError("fetched")):
        assert P.fetch("prepbufr", T0.replace(hour=6), tmp_path).name == "prepbufr.gdas.20261210.t06z.nr"


def test_fetch_failure_names_the_file_and_reason(tmp_path, capsys):
    """Fork: a failed download says which file and why, on stderr and in the tried list."""
    import urllib.error

    def boom(url, timeout):
        raise urllib.error.URLError("timed out")

    tried = []
    with mock.patch.object(P.urllib.request, "urlopen", side_effect=boom):
        assert P.fetch("prepbufr", T0, tmp_path, sources=("gdex",), tried=tried) is None
    assert len(tried) == 1 and "gdex" in tried[0] and "prepbufr.20261210.nr.tar.gz" in tried[0] and "timed out" in tried[0]
    assert "could not fetch prepbufr.20261210.nr.tar.gz" in capsys.readouterr().err


def test_a_kind_with_no_file_is_refused(tmp_path):
    """Fork: RO found but no PrepBUFR at all is refused by name (it used to write the RO file alone)."""
    pytest.importorskip("eccodes")      # woof_rda.engines.global_4dvar.obs_ingest imports it
    ro = tmp_path / "gdas.20261210.t12z.gpsro.tm00.bufr_d.nr"
    ro.write_bytes(b"")

    def fake_fetch(kind, cyc, cache_dir, raw_dir, sources, tried):
        if kind == "gpsro":
            return ro
        tried.append("gdex https://x/prepbufr.20261210.nr.tar.gz: URLError: timed out")
        return None

    lib = mock.MagicMock()
    with mock.patch.object(P, "fetch", side_effect=fake_fetch), \
            mock.patch("woof_rda.engines.global_4dvar.obs_ingest._compile_helper", return_value=lib), \
            mock.patch("woof_rda.engines.global_4dvar.obs_ingest.decode_gpsro", return_value=({}, None)):
        with pytest.raises(MissingDataError, match="NO GDAS prepbufr FILE.*timed out"):
            P.build_prepbufr(T0, (-10.0, 10.0, -10.0, 10.0), tmp_path / "out", cache_dir=tmp_path)


def test_sources_pick_one_builder_per_family(tmp_path):
    for n in ("surface_dense_prepbufr_x.npz", "surface_dense_wis2_x.npz", "raob_prepbufr_x.npz", "ro_gdas_x.npz"):
        (tmp_path / n).write_bytes(b"")
    legacy = {}
    assert obs_sources.pick(tmp_path, "surface_dense", legacy).name == "surface_dense_prepbufr_x.npz"  # name order
    cfg = {"sources": {"surface": ["wis2", "prepbufr"], "upper": ["wis2", "prepbufr"], "ro": ["wis2", "gdas"]}}
    assert obs_sources.pick(tmp_path, "surface_dense", cfg).name == "surface_dense_wis2_x.npz"
    assert obs_sources.pick(tmp_path, "raob", cfg).name == "raob_prepbufr_x.npz"
    assert obs_sources.pick(tmp_path, "acars", cfg) is None
    assert obs_sources.pick(tmp_path, "ro", cfg).name == "ro_gdas_x.npz"
    assert obs_sources.chosen(tmp_path, cfg)["surface_dense"] == "surface_dense_wis2_x.npz"
    for bad in ({"radar": ["wis2"]}, {"ro": ["prepbufr"]}, {"surface": []}, ["wis2"]):
        with pytest.raises(RefusedInputError, match="INVALID observations.sources"):
            obs_sources.sources({"sources": bad})


def test_the_any_area_recipe_turns_on_radio_occultation_and_upstreams_refuse_it():
    cfg, _, _ = load_and_validate_config("4dvar", background="ifs", config_arg=FORK_RECIPES[("4dvar", "area_ro")],
                                         verify_lock=True)
    assert cfg["observations"]["gnss_ro"] is True
    default, _, _ = load_and_validate_config("4dvar", background="ifs", config_arg=FORK_RECIPES[("4dvar", "area")],
                                             verify_lock=True)
    assert "gnss_ro" not in default["observations"]          # opt-in: the default any-area recipe has no RO
    up, _, _ = load_and_validate_config("4dvar", background="rrfs", verify_lock=True)
    for extra in ({"gnss_ro": True}, {"sources": {"ro": ["gdas"]}}):
        with pytest.raises(RefusedInputError, match="POLICY REFUSAL: gnss_ro"):
            validate_fourdvar_config(dict(up, observations=dict(up["observations"], **extra)))
    for bad in ({"ro_heights_m": [5000, 100]}, {"ro_heights_m": 3}, {"ro_thin_m": -1}):
        with pytest.raises(RefusedInputError, match="INVALID observations.ro_"):
            validate_fourdvar_config(dict(cfg, observations=dict(cfg["observations"], **bad)))


def test_ro_sigma_and_thinning():
    from woof_rda.engines.fourdvar import gnss_ro_gpu as G

    s = G.ro_sigma([0.0, 10000.0, 30000.0], [300.0, 100.0, 5.0])
    assert s[0] == pytest.approx(9.0) and s[1] == pytest.approx(0.5) and s[2] == G.RO_SIGMA_FLOOR
    prof = np.array(["a", "a", "a", "b", "b"])
    z = np.array([1000.0, 1100.0, 1400.0, 1000.0, 1050.0])
    assert list(G.thin_profiles(prof, z, 300.0)) == [0, 2, 3]
    assert list(G.thin_profiles(prof, z, 0.0)) == [0, 1, 2, 3, 4]


def test_refractivity_partials_match_differences():
    from woof_rda.engines.global_4dvar.global_obs_ops import gpsro_refractivity_fwd

    p, t, q = np.array([85000.0, 30000.0]), np.array([285.0, 230.0]), np.array([0.008, 0.0002])
    n, d = gpsro_refractivity_fwd(p, t, q, wet_weight=np.array([1.0, 0.0]))
    assert 250.0 < n[0] < 330.0 and 90.0 < n[1] < 120.0
    for key, dx, arg in (("dN_dp", 1.0, 0), ("dN_dT", 1e-3, 1), ("dN_dqv", 1e-7, 2)):
        args = [p.copy(), t.copy(), q.copy()]
        args[arg] = args[arg] + dx
        n2, _ = gpsro_refractivity_fwd(*args, wet_weight=np.array([1.0, 0.0]))
        np.testing.assert_allclose((n2 - n) / dx, d[key], rtol=2e-3, atol=1e-9)


def test_the_empty_window_check_counts_radio_occultation(tmp_path):
    from woof_rda import area as rda_area, regions

    np.savez(tmp_path / "ro_gdas_20261210T1200Z.npz", lat=np.array([30.0]), lon=np.array([-150.0]),
             epoch=np.array([T0.timestamp() - 600.0]), split_withheld=np.array([0], np.int8))
    region = regions.resolve({"region": "area"}, "4dvar", area=rda_area.parse("box:-160,-140,20,40"))
    obs = tmp_path / "obs"
    obs.mkdir()
    cli._refuse_empty_window(obs, tmp_path, T0, region, gnss_ro=True)     # no refusal: one RO level
    with pytest.raises(MissingDataError, match="NO OBSERVATIONS"):         # a recipe without RO does not read it
        cli._refuse_empty_window(obs, tmp_path, T0, region)


def test_build_prepbufr_door(tmp_path):
    with mock.patch.object(P, "build_prepbufr") as b:
        assert cli.main(["build-prepbufr", "--t0", "2026-12-10T12:00:00Z", "--area", "box:-160,-140,20,40",
                         "--out-dir", str(tmp_path), "--kinds", "gpsro", "--sources", "gdex"]) == 0
    args, kw = b.call_args
    assert args[1] == (-160.0, -140.0, 20.0, 40.0) and kw["kinds"] == ("gpsro",) and kw["sources"] == ("gdex",)


def test_a_named_source_never_falls_back_to_another_sources_file(tmp_path):
    from woof_rda.engines.fourdvar import runner as R

    np.savez(tmp_path / "raob_wis2_20261210T1200Z.npz", lat=np.zeros(1))
    assert R._source_path(tmp_path, "raob", {}) is None                        # upstream's glob
    o_cfg = {"sources": {"upper": ["prepbufr"]}}
    p = R._source_path(tmp_path, "raob", o_cfg)
    assert p is not None and not p.is_file()                                   # no prepbufr file: nothing read
    np.savez(tmp_path / "raob_prepbufr_20261210T1200Z.npz", lat=np.zeros(1))
    assert R._source_path(tmp_path, "raob", o_cfg).name == "raob_prepbufr_20261210T1200Z.npz"
