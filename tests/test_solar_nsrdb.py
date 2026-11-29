"""NSRDB reader and scoring (woof.solar_nsrdb). Offline: a tiny synthetic local Icechunk store."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from woof import solar_nsrdb as sn

T0 = np.datetime64("2023-06-01T12:00:00")
NT, NG = 16, 20
# valid rows 0-5 (12:00..12:50), pad 6-7, valid 8-13 (13:00..13:50), pad 14-15
VALID = np.array([1] * 6 + [0] * 2 + [1] * 6 + [0] * 2, bool)


def _times():
    t = np.full(NT, np.nan)
    sec = (T0 - np.datetime64("1970-01-01T00:00:00")).astype(int)
    t[:6] = sec + 600 * np.arange(6)
    t[8:14] = sec + 3600 + 600 * np.arange(6)
    return t


@pytest.fixture(scope="module")
def local_store(tmp_path_factory):
    import icechunk
    import zarr

    path = tmp_path_factory.mktemp("nsrdb") / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    ses = repo.writable_session("main")
    g = zarr.open_group(ses.store, mode="w")
    g.create_array("time", data=_times(), chunks=(4,), compressors=None)
    g.create_array("valid", data=VALID, chunks=(4,), compressors=None)
    ii, jj = np.meshgrid(np.arange(4), np.arange(5), indexing="ij")
    g.create_array("latitude", data=(39.0 + 0.1 * ii).ravel().astype("f4"), chunks=(10,), compressors=None)
    g.create_array("longitude", data=(-105.0 + 0.1 * jj).ravel().astype("f4"), chunks=(10,), compressors=None)
    g.create_array("gid", data=1000 + np.arange(NG), chunks=(10,), compressors=None)
    tt, gg = np.meshgrid(np.arange(NT), np.arange(NG), indexing="ij")
    base = (100.0 * tt + gg).astype("f4")
    for name, arr in {"global_horizontal_irradiance": base,
                      "clear_sky_global_horizontal_irradiance": base + 5000,
                      "air_temperature": base / 10}.items():
        g.create_array(name, data=arr, chunks=(4, 5), compressors=None)
    ses.commit("synthetic")
    return path


def _site_ds(times, vals, *, sem="instant", site="s", lat=0.0, lon=0.0, **extra):
    data = {k: (("time", "site"), np.asarray(v, float)[:, None]) for k, v in vals.items()}
    ds = xr.Dataset(data, coords={"time": np.asarray(times, "datetime64[ns]"), "site": np.array([site], dtype=object),
                                  "latitude": ("site", [lat]), "longitude": ("site", [lon])},
                    attrs={"time_semantics": sem, **extra})
    return sn.validate_series(ds)


def test_nearest_gid_and_cache(local_store, tmp_path):
    cache = tmp_path / "cache"
    r = sn.nearest_gids([39.11, 39.3], [-104.79, -105.0], "syn", local=local_store, cache=cache)
    assert r["gid"].tolist() == [1000 + 1 * 5 + 2, 1000 + 3 * 5 + 0]
    assert r["distance_km"][0] < 3 and r["index"].tolist() == [7, 15]
    assert (cache / "syn-gids.npz").exists()
    # second call served from the cache file
    r2 = sn.nearest_gids([39.11], [-104.79], "syn", local=local_store, cache=cache)
    assert r2["gid"].tolist() == [1007]


def test_nearest_refuses_far_site(local_store, tmp_path):
    with pytest.raises(sn.NsrdbError, match="farther than"):
        sn.nearest_gids([45.0], [-105.0], "syn", local=local_store, cache=tmp_path)
    with pytest.raises(sn.NsrdbError, match="out of range"):
        sn.nearest_gids([95.0], [0.0], "syn", local=local_store, cache=tmp_path)


def test_fetch_slices_valid_rows_only(local_store, tmp_path):
    sites = {"a": (39.0, -105.0), "b": (39.3, -104.6), "a2": (39.001, -105.0)}
    ds = sn.fetch_series(sites, "2023-06-01T12:30:00", "2023-06-01T13:10:00", ["ghi", "ghi_clear", "air_temperature"],
                         "syn", local=local_store, cache=tmp_path)
    assert ds["time"].values.tolist() == [np.datetime64(f"2023-06-01T{h}:00").astype("datetime64[ns]").tolist()
                                          for h in ("12:30", "12:40", "12:50", "13:00", "13:10")]
    rows = [3, 4, 5, 8, 9]  # store rows: pad rows 6,7 are absent
    assert ds["ghi"].values[:, 0].tolist() == [100.0 * r + 0 for r in rows]
    assert ds["ghi"].values[:, 1].tolist() == [100.0 * r + 19 for r in rows]
    assert ds["ghi"].values[:, 2].tolist() == ds["ghi"].values[:, 0].tolist()  # shared pixel
    assert ds["ghi_clear"].values[0, 0] == 5300.0 and ds["air_temperature"].attrs["units"] == "degC"
    assert ds["nsrdb_gid"].values.tolist() == [1000, 1019, 1000]
    assert ds.attrs["time_semantics"] == "instant" and ds.attrs["schema"] == sn.SCHEMA
    # date-only end covers the whole day
    whole = sn.fetch_series({"a": (39.0, -105.0)}, "2023-06-01", "2023-06-01", ["ghi"], "syn",
                            local=local_store, cache=tmp_path)
    assert whole.sizes["time"] == 12 and np.isfinite(whole["ghi"].values).all()


def test_fetch_refusals(local_store, tmp_path):
    kw = dict(store="syn", local=local_store, cache=tmp_path)
    with pytest.raises(sn.NsrdbError, match="unknown variables"):
        sn.fetch_series({"a": (39.0, -105.0)}, "2023-06-01", "2023-06-01", ["nope"], **kw)
    with pytest.raises(sn.NsrdbError, match="no valid rows"):  # only pad rows in this range
        sn.fetch_series({"a": (39.0, -105.0)}, "2023-06-01T12:55:00", "2023-06-01T12:59:00", ["ghi"], **kw)
    with pytest.raises(sn.NsrdbError, match="end is before"):
        sn.fetch_series({"a": (39.0, -105.0)}, "2023-06-02", "2023-06-01", ["ghi"], **kw)
    with pytest.raises(sn.NsrdbError, match="unique"):
        sn.fetch_series([("a", 39.0, -105.0), ("a", 39.1, -105.0)], "2023-06-01", "2023-06-01", ["ghi"], **kw)


def test_validate_series_failures():
    good = _site_ds(["2023-03-21T12:00"], {"ghi": [1.0]})
    assert sn.validate_series(good) is good
    with pytest.raises(sn.NsrdbError, match="time_semantics"):
        sn.validate_series(good.assign_attrs(time_semantics="mean"))
    with pytest.raises(sn.NsrdbError, match="unknown variable"):
        sn.validate_series(good.assign(foo=good["ghi"]))
    with pytest.raises(sn.NsrdbError, match="no contract variable"):
        sn.validate_series(good.drop_vars("ghi"))
    with pytest.raises(sn.NsrdbError, match="strictly increasing"):
        sn.validate_series(_site_ds(["2023-03-21T12:00", "2023-03-21T12:00"], {"ghi": [1.0, 2.0]}))


T = ["2023-03-21T00:00", "2023-03-21T11:00", "2023-03-21T12:00", "2023-03-21T13:00"]


def test_cos_zenith_equinox_noon():
    c = sn.cos_zenith(np.array(["2023-03-21T12:00", "2023-03-21T00:00"], "datetime64[ns]"), [0.0], [0.0])
    assert c[0, 0] > 0.99 and c[1, 0] < -0.99


def test_score_instant_hand_computed():
    obs = _site_ds(T, {"ghi": [0, 800, 1000, 900]})
    mod = _site_ds(T, {"ghi": [50, 700, 1100, 900]})
    r = sn.score(mod, obs)
    p = r["variables"]["ghi"]["pooled"]
    assert r["mode"] == "instant" and p["n"] == 3  # the night row is dropped
    assert p["bias"] == pytest.approx(0.0)
    assert p["mae"] == pytest.approx(200 / 3)
    assert p["rmse"] == pytest.approx(np.sqrt(20000 / 3))
    assert p["nmae"] == pytest.approx(200 / 3 / 900) and p["mean_obs"] == pytest.approx(900)
    assert p["corr"] == pytest.approx(1.0)
    assert p["ramp_rmse"] == pytest.approx(np.sqrt((200**2 + 100**2) / 2))
    assert p["smart_persistence"] is None
    assert r["variables"]["ghi"]["by_site"]["s"]["n"] == 3
    json.dumps(r)


def test_score_nearest_within_tolerance_and_offset():
    obs = _site_ds(["2023-03-21T11:02", "2023-03-21T12:03"], {"ghi": [800, 1000]})
    mod = _site_ds(T[1:3], {"ghi": [800, 1000]})
    assert sn.score(mod, obs)["variables"]["ghi"]["pooled"]["n"] == 0  # exact match only
    p = sn.score(mod, obs, tolerance="5min")["variables"]["ghi"]["pooled"]
    assert p["n"] == 2 and p["rmse"] == 0
    p = sn.score(mod, obs, obs_time_offset="-2min")["variables"]["ghi"]["pooled"]  # obs 11:00 / 12:01
    assert p["n"] == 1


def test_score_interval_mean_window_is_left_open():
    ot = ["2023-03-21T12:00", *[f"2023-03-21T12:{m}" for m in (10, 20, 30, 40, 50)], "2023-03-21T13:00"]
    obs = _site_ds(ot, {"ghi": [9999, 100, 200, 300, 400, 500, 600]})
    mod = _site_ds(["2023-03-21T13:00", "2023-03-21T14:00"], {"ghi": [400, 400]}, sem="interval_mean_ending")
    r = sn.score(mod, obs)
    p = r["variables"]["ghi"]["pooled"]
    assert r["mode"] == "interval_mean"
    assert p["n"] == 1  # 14:00 window has no observations
    assert p["mean_obs"] == pytest.approx(350.0) and p["bias"] == pytest.approx(50.0)


def test_score_interval_mean_needs_coverage():
    ot = ["2023-03-21T12:10", "2023-03-21T12:20", "2023-03-21T12:30", "2023-03-21T12:40"]
    # observations at 10 min; window (12:00,13:00] expects 6, only 4 present
    obs = _site_ds(ot, {"ghi": [100, 100, 100, 100]})
    mod = _site_ds(["2023-03-21T12:00", "2023-03-21T13:00"], {"ghi": [1, 100]}, sem="interval_mean_ending")
    assert sn.score(mod, obs, min_coverage=0.5)["variables"]["ghi"]["pooled"]["n"] == 1
    assert sn.score(mod, obs, min_coverage=0.9)["variables"]["ghi"]["pooled"]["n"] == 0


def test_smart_persistence_skill():
    ot = ["2023-03-21T11:00", "2023-03-21T12:00", "2023-03-21T13:00"]
    obs = _site_ds(ot, {"ghi": [500, 600, 400], "ghi_clear": [1000, 1000, 1000]})
    mod = _site_ds(ot[1:], {"ghi": [550, 450]})
    p = sn.score(mod, obs, persistence_issue_time="2023-03-21T11:00")["variables"]["ghi"]["pooled"]["smart_persistence"]
    assert p["n"] == 2 and p["rmse_persistence"] == pytest.approx(100.0)
    assert p["rmse_model"] == pytest.approx(50.0) and p["skill"] == pytest.approx(0.5)


def test_score_refusals():
    obs = _site_ds(T, {"ghi": [0, 800, 1000, 900]})
    mod = _site_ds(T, {"ghi": [0, 800, 1000, 900]}, sem="interval_mean_ending")
    with pytest.raises(sn.NsrdbError, match="contradicts"):
        sn.score(mod, obs, mode="instant")
    with pytest.raises(sn.NsrdbError, match="no site"):
        sn.score(_site_ds(T, {"ghi": [0, 1, 2, 3]}, site="x"), obs)
    with pytest.raises(sn.NsrdbError, match="no shared scored"):
        sn.score(_site_ds(T, {"dni": [0, 1, 2, 3]}), obs)


def test_cli_score_roundtrip(tmp_path):
    obs = _site_ds(T, {"ghi": [0, 800, 1000, 900]})
    mod = _site_ds(T, {"ghi": [0, 700, 1100, 900]})
    obs.to_netcdf(tmp_path / "o.nc")
    mod.to_netcdf(tmp_path / "m.nc")
    args = SimpleNamespace(model=tmp_path / "m.nc", obs=tmp_path / "o.nc", out=tmp_path / "s.json", mode=None)
    assert sn.cli_score(args) == 0
    res = json.loads((tmp_path / "s.json").read_text())
    assert res["variables"]["ghi"]["pooled"]["n"] == 3


def test_cli_sites_csv(tmp_path):
    (tmp_path / "s.csv").write_text("name,lat,lon\nx,40.0,-105.25\n")
    assert sn.read_sites(tmp_path / "s.csv") == {"x": (40.0, -105.25)}
    (tmp_path / "b.csv").write_text("a,b\n1,2\n")
    with pytest.raises(sn.NsrdbError):
        sn.read_sites(tmp_path / "b.csv")


@pytest.mark.skipif(os.environ.get("WOOF_NETWORK_TESTS") != "1", reason="set WOOF_NETWORK_TESTS=1 for the live NSRDB read")
def test_live_nsrdb_one_day_conus(tmp_path):
    ds = sn.fetch_series({"boulder": (40.0, -105.25)}, "2023-06-15", "2023-06-15", ["ghi", "ghi_clear"], cache=tmp_path)
    assert ds.sizes["time"] == 144
    assert float(ds["ghi"].max()) > 500 and float(ds["pixel_distance_km"].max()) < 3
