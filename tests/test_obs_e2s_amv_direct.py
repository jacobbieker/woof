"""Direct GOES / Himawari AMVs for the Earth2Studio satwnd stream (woof.obs.e2s_amv_direct).

The NetCDF files are made up in memory with the products' variable names; the
bucket listing and GETs are a stand-in. Nothing is fetched; the values are not
observations.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from tests.test_obs_wis2 import BOX, _amv
from tests.test_obs_wis2_e2s import _merge
from woof.obs import e2s_amv_direct as direct, wis2, wis2_e2s

netCDF4 = pytest.importorskip("netCDF4")

LO, HI = np.datetime64("2008-02-05T11:00:00", "s"), np.datetime64("2008-02-05T13:00:00", "s")
J2000_NOON = (np.datetime64("2008-02-05T12:00:00", "s") - direct.J2000).astype(float)


def _nc(fill):
    ds = netCDF4.Dataset("made-up.nc", "w", memory=4096, format="NETCDF4")
    fill(ds)
    return bytes(ds.close())


def _goes(band=14, target=1, platform="G19", n=4, dqf=(0, 0, 0, 1), pressure=(500.0, 50.0, 300.0, 400.0)):
    def fill(ds):
        ds.platform_ID = platform
        ds.createDimension("nMeasures", n)
        ds.createDimension("dmw_band", 1)
        ds.createVariable("band_id", "i1", ("dmw_band",))[:] = [band]
        ds.createVariable("target_type", "i4")[...] = target
        for name, values in (("lat", [40.0, 41.0, 42.0, 43.0]), ("lon", [-95.0, -96.0, -97.0, -98.0]),
                             ("wind_speed", [10.0, 20.0, 15.0, 12.0]), ("wind_direction", [270.0, 250.0, 0.0, 90.0]),
                             ("pressure", pressure), ("local_zenith_angle", [30.0, 40.0, 50.0, 60.0]),
                             ("time", [J2000_NOON] * n)):
            ds.createVariable(name, "f8", ("nMeasures",), fill_value=-999.0)[:] = values[:n]
        ds.createVariable("DQF", "i1", ("nMeasures",), fill_value=-128)[:] = dqf[:n]
    return _nc(fill)


def _himawari(n=4):
    noon = (np.datetime64("2008-02-05T12:00:21", "s") - np.datetime64("1970-01-01", "s")).astype(int)

    def fill(ds):
        ds.createDimension("BufferSize", n)
        for name, values in (("Latitude", [10.0, 11.0, 12.0, 13.0]), ("Longitude", [140.0, 141.0, 179.5, 142.0]),
                             ("Wind_Speed", [10.0, 20.0, 15.0, 12.0]), ("Wind_Dir", [270.0, 180.0, 90.0, 45.0]),
                             ("MedianPress", [250.0, 850.0, 500.0, 700.0]), ("SatZen", [20.0, 30.0, 40.0, 50.0])):
            ds.createVariable(name, "f4", ("BufferSize",), fill_value=-999.0)[:] = values[:n]
        ds.createVariable("Time", "i4", ("BufferSize",), fill_value=-999)[:] = [noon] * n
        ds.createVariable("QINF", "i4", ("BufferSize",), fill_value=-98)[:] = [90, 79, 85, 95]
        ds.createVariable("Flag", "i4", ("BufferSize",), fill_value=-99)[:] = [0, 0, 0, 3]
    return _nc(fill)


def test_subsets_follow_the_ncep_dump_and_healda_types():
    assert direct.goes_subset(14, True) == ("NC005030", 1)
    assert direct.goes_subset(2, True) == ("NC005032", 2)
    assert direct.goes_subset(7, True) == ("NC005039", 1)
    assert direct.goes_subset(8, True) == ("NC005034", 3)
    assert direct.goes_subset(9, False) == ("NC005031", 5)
    assert direct.goes_subset(11, True) is None
    assert direct.himawari_subset(14, True) == ("NC005044", 1)
    assert direct.himawari_subset(3, True) == ("NC005045", 2)
    assert direct.himawari_subset(8, True) == ("NC005046", 3)
    assert direct.himawari_subset(10, False) == ("NC005046", 5)


def test_goes_file_keeps_good_winds_in_bounds():
    counts = Counter()
    out = direct.read_goes_dmw(_goes(), "OR_ABI-L2-DMWF-M6C14_G19_s.nc", lo=LO, hi=HI, box=BOX, counts=counts)
    # row 1 is above 100 hPa, row 2 a nonzero speed from due north, row 3 DQF 1
    assert out["lat"].tolist() == [40.0]
    assert out["said"].tolist() == [273.0] and out["subset"].tolist() == ["NC005030"]
    assert out["method"].tolist() == [1.0] and out["p"].tolist() == [50000.0]
    assert out["time"].tolist() == [np.datetime64("2008-02-05T12:00:00", "s").astype(object)]
    np.testing.assert_allclose([out["u"][0], out["v"][0]], [10.0, 0.0], atol=1e-6)
    assert counts["e2s_amvd_goes_product_flag_bad"] == 1
    assert counts["e2s_amvd_goes_pressure_out_of_bounds"] == 1
    assert counts["e2s_amvd_goes_wind_invalid"] == 1
    assert counts["e2s_amvd_273_NC005030"] == 1


def test_goes_clear_sky_water_vapour_is_the_layer_subset():
    out = direct.read_goes_dmw(_goes(band=9, target=0, platform="G18", dqf=(0, 0, 0, 0)), "x.nc",
                               lo=LO, hi=HI, box=BOX, counts=Counter())
    assert set(out["subset"]) == {"NC005031"} and set(out["method"]) == {5.0} and set(out["said"]) == {272.0}


def test_himawari_file_screens_flag_and_qi_without_forecast():
    counts = Counter()
    name = "NDMW-AHI-C14CT_v1r2_h09_s2008.nc"
    out = direct.read_himawari_ndmw(_himawari(), name, lo=LO, hi=HI, box=wis2_e2s.GLOBE, counts=counts)
    # row 1 has QINF 79, row 3 flag 3
    assert counts["e2s_amvd_himawari_qi_below_minimum"] == 1 and counts["e2s_amvd_himawari_product_flag_bad"] == 1
    assert out["lat"].tolist() == [10.0, 12.0] and out["qi"].tolist() == [90.0, 85.0]
    assert set(out["subset"]) == {"NC005044"} and set(out["said"]) == {174.0}
    assert out["time"][0] == np.datetime64("2008-02-05T12:00:21", "s")
    boxed = Counter()
    out = direct.read_himawari_ndmw(_himawari(), name, lo=LO, hi=HI, box=(0.0, 20.0, 100.0, 179.0), counts=boxed)
    assert out["lat"].tolist() == [10.0] and boxed["e2s_amvd_himawari_outside_box"] == 1


def _bucket(objects):
    """A stand-in GET: ListObjectsV2 XML for the listed prefixes, else the object's bytes."""
    import urllib.parse

    def get(url):
        bucket = url.split("//", 1)[1].split(".", 1)[0]
        path = url.split(".amazonaws.com/", 1)[1]
        if path.startswith("?"):
            prefix = urllib.parse.parse_qs(path[1:])["prefix"][0]
            keys = [k for b, k in objects if b == bucket and k.startswith(prefix)]
            return ("<ListBucketResult>" + "".join(f"<Key>{k}</Key>" for k in keys) + "</ListBucketResult>").encode()
        key = urllib.parse.unquote(path)
        for (b, k), data in objects.items():
            if b == bucket and k == key:
                return data
        raise FileNotFoundError(url)
    return get


def test_window_lists_each_hour_and_reads_both_sources():
    objects = {("noaa-goes19", "ABI-L2-DMWF/2008/036/12/OR_ABI-L2-DMWF-M6C14_G19_s200803612.nc"): _goes(),
               ("noaa-himawari9", "AHI-L2-FLDK-Winds/2008/02/05/1200/NDMW-AHI-C14CT_v1r2_h09_s.nc"): _himawari()}
    counts = Counter()
    out = direct.amv_arrays("2008-02-05T11:30:00", "2008-02-05T12:30:00", wis2_e2s.GLOBE, counts,
                            ("goes-nodd", "himawari"), get=_bucket(objects), workers=2)
    assert counts["e2s_amvd_goes_files"] == 1 and counts["e2s_amvd_himawari_files"] == 1
    assert sorted(out["subset"].tolist()) == ["NC005030", "NC005044", "NC005044"]
    assert [h.astype(str) for h in direct.hours(LO, HI)] == ["2008-02-05T11", "2008-02-05T12", "2008-02-05T13"]


def test_wis2_keeps_its_satellite_product_hours_and_direct_fills_the_rest():
    counts = Counter()
    wis2_amv = wis2_e2s.amv_arrays(_amv(), "2008-02-05T11:00:00", "2008-02-05T13:00:00", BOX, counts)
    one = direct.read_goes_dmw(_goes(), "x.nc", lo=LO, hi=HI, box=BOX, counts=Counter())
    # a GOES-19 IR wind WIS2 also holds in that hour: WIS2's stays, the direct one goes
    shadow = dict(wis2_amv, **{k: v[:1] for k, v in wis2_amv.items()})
    shadow["said"], shadow["method"] = np.array([273.0]), np.array([1.0])
    merged = direct.merge(shadow, one, counts)
    assert merged["said"].tolist() == [273.0] and counts["e2s_amvd_dropped_wis2_has_satellite_hour"] == 1
    merged = direct.merge(wis2_amv, one, counts)
    assert merged["time"].size == wis2_amv["time"].size + 1 and counts["e2s_amvd_kept"] == 1
    frame = wis2_e2s.satwnd_frame(merged, Counter())
    assert "NC005030" in set(frame["subset"].astype(str))
    assert frame.loc[frame["satellite_id"] == 273, "pres"].tolist() == [50000.0]


def test_build_adds_direct_winds_only_when_asked(tmp_path):
    objects = {("noaa-goes19", "ABI-L2-DMWF/2008/036/12/OR_ABI-L2-DMWF-M6C14_G19_s200803612.nc"): _goes()}
    plain = wis2_e2s.build("2008-02-05T12:00:00", tmp_path / "a", streams=("satwnd",), window_hours=(-1, 1),
                           root=_amv(), snapshot="S", box=BOX)
    rich = wis2_e2s.build("2008-02-05T12:00:00", tmp_path / "b", streams=("satwnd",), window_hours=(-1, 1),
                          root=_amv(), snapshot="S", box=BOX, amv_direct=("goes-nodd",), amv_get=_bucket(objects))
    assert plain["amv_direct"] == {"sources": [], "licences": {}}
    assert rich["amv_direct"]["sources"] == ["goes-nodd"] and "NODD" in rich["amv_direct"]["licences"]["goes-nodd"]
    assert rich["streams"]["satwnd"]["rows"] == plain["streams"]["satwnd"]["rows"] + 1
    with pytest.raises(wis2_e2s.E2SError, match="unknown AMV source"):
        wis2_e2s.build("2008-02-05T12:00:00", tmp_path / "c", streams=("satwnd",), root=_amv(), amv_direct=("gk2a",))


def test_archive_satellite_product_hour_wins_in_the_union():
    import pandas as pd
    merge = _merge()

    def winds(said, subset, times, lat):
        n = len(times)
        return pd.DataFrame({"time": pd.to_datetime(times), "cycle_time": pd.to_datetime(["2008-02-05T12:00"] * n),
                             "satellite_id": np.array(said, np.uint16), "subset": subset,
                             "lat": np.array(lat, np.float32), "lon": np.full(n, 265.0, np.float32),
                             "pres": np.full(n, 50000.0, np.float32)})

    archive = winds([3, 273], ["NC005081", "NC005030"], ["2008-02-05T12:05", "2008-02-05T12:00"], [70.0, 40.0])
    extra = winds([3, 3, 273, 273, 273], ["NC005081", "NC005081", "NC005030", "NC005032", "NC005030"],
                  ["2008-02-05T12:40", "2008-02-05T13:10", "2008-02-05T12:00", "2008-02-05T12:00",
                   "2008-02-05T13:00"], [60.0, 61.0, 41.0, 42.0, 43.0])
    # same satellite, subset and hour as an archive wind: dropped, wherever it is
    assert merge.unseen("satwnd", archive, extra).tolist() == [False, True, False, True, True]


def _points(files):
    """A made-up ``dmw_f_c14``-style point group: each file's rows appended, small chunks to cross boundaries."""
    zarr = pytest.importorskip("zarr")
    root = zarr.open_group(zarr.storage.MemoryStore(), mode="w")
    g = root.create_group("dmw_f_c14")
    starts = [J2000_NOON + 3600.0 * f["hour"] for f in files]
    g.create_array("time_bounds", data=np.array([[s - 300, s + 300] for s in starts]))
    g.create_array("band_id", data=np.array([[f.get("band", 14)] for f in files], np.int8))
    g.create_array("target_type", data=np.array([f.get("target", 1) for f in files], np.int32))
    cols = {k: [] for k in ("wind_file_index", "time", "latitude", "longitude", "wind_speed", "wind_direction",
                            "pressure", "local_zenith_angle", "data_quality_flag")}
    for k, (f, s) in enumerate(zip(files, starts)):
        n = f["n"]
        cols["wind_file_index"] += [k] * n
        cols["time"] += [s] * n
        cols["latitude"] += list(np.linspace(30.0, 40.0, n))
        cols["longitude"] += [-95.0] * n
        cols["wind_speed"] += [10.0] * n
        cols["wind_direction"] += [270.0] * n
        cols["pressure"] += [500.0] * (n - 1) + [-999.0]  # the last row's pressure is the fill value
        cols["local_zenith_angle"] += [30.0] * n
        cols["data_quality_flag"] += [0] * n
    dtypes = {"wind_file_index": np.int32, "data_quality_flag": np.int8}
    for name, values in cols.items():
        fill = -999.0 if name == "pressure" else None
        a = g.create_array(name, data=np.array(values, dtypes.get(name, np.float64)), chunks=(3,),
                           **({"fill_value": fill} if fill is not None else {}))
        if name == "data_quality_flag":
            a.attrs["_FillValue"] = -128
    return root


def test_goes_point_store_slices_the_window_files():
    root = _points([{"hour": -5, "n": 4}, {"hour": 0, "n": 5}, {"hour": 1, "n": 2}, {"hour": 6, "n": 3}])
    counts = Counter()
    out = direct.goes_store_arrays(LO, HI, wis2_e2s.GLOBE, counts, open_store=lambda n: root if n == 19 else None)
    # files 1 and 2 overlap the window; each loses its fill-pressure row
    assert counts["e2s_amvd_goes_files"] == 2 and counts["e2s_amvd_goes18_no_store"] == 1
    assert counts["e2s_amvd_goes_pressure_out_of_bounds"] == 2
    assert out["time"].size == 4 + 1 and set(out["subset"]) == {"NC005030"} and set(out["said"]) == {273.0}
    rows = direct._Rows(root["dmw_f_c14"]["wind_file_index"])
    assert [rows.first(k) for k in range(5)] == [0, 4, 9, 11, 14]


def test_goes_and_goes_nodd_are_one_source():
    with pytest.raises(ValueError, match="not both"):
        direct.amv_arrays(LO, HI, wis2_e2s.GLOBE, Counter(), ("goes", "goes-nodd"))
    with pytest.raises(ValueError, match="unknown AMV source"):
        direct.amv_arrays(LO, HI, wis2_e2s.GLOBE, Counter(), ("gk2a",))
