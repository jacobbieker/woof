"""WIS2 radiances as Earth2Studio DA frames (woof.obs.wis2_e2s_sat) and their merge.

Nothing is fetched: the readers run on in-memory mappings laid out like
``bkr/obs/wis2.icechunk`` with made-up footprints.
"""
from __future__ import annotations

import json
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from woof.obs import wis2_e2s, wis2_e2s_sat as sat

START, END = "2026-11-04T21:00:00", "2026-11-05T03:00:00"


@pytest.fixture(autouse=True)
def _pieces_in_this_process(monkeypatch):
    """The fake stores here are test-module objects a child Python cannot import."""
    monkeypatch.setattr(sat, "FRESH_PROCESS", frozenset())
FOOTPRINT_COLUMNS = ["time", "class", "lat", "lon", "elev", "scan_position", "scan_line", "solza", "solaza",
                     "satellite_za", "satellite_aza"]


class Arr:
    def __init__(self, values, **attrs):
        self.values = np.asarray(values)
        self.attrs = attrs
        self.shape = self.values.shape

    def __getitem__(self, key):
        return self.values[key]


def _ms(texts):
    return Arr([np.datetime64(x, "ms").astype(np.int64) for x in texts], units="milliseconds since 1970-01-01",
               _FillValue=np.iinfo(np.int64).min)


def _sec(texts):
    return Arr([np.datetime64(x, "s").astype(np.int64) for x in texts], units="seconds since 1970-01-01 00:00:00",
               _FillValue=np.iinfo(np.int64).min)


def _merge():
    spec = spec_from_file_location("e2s_obs_merge_test", Path(sat.__file__).with_name("e2s_obs_merge.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _geometry(n, sats, fov, lat=None):
    lat = np.linspace(10.0, 20.0, n).astype(np.float32) if lat is None else np.asarray(lat, np.float32)
    return {
        "first_arrival_time": _sec(["2026-11-05T00:30:00"] * n),
        "latitude": Arr(lat),
        "longitude": Arr(np.full(n, -30.0)),
        "quality_flag": Arr(np.zeros(n, np.uint16)),
        "satellite_identifier": Arr(np.asarray(sats, np.int16), _FillValue=-128),
        "field_of_view_number": Arr(np.asarray(fov, np.int8), _FillValue=-128),
        "scan_line_number": Arr(np.arange(n, dtype=np.int16), _FillValue=-32768),
        "satellite_zenith_angle": Arr(np.full(n, -20.0, np.float32)),
        "satellite_azimuth_angle": Arr(np.zeros(n, np.float32)),
        "solar_zenith_angle": Arr(np.full(n, 100.0, np.float32)),
        "solar_azimuth_angle": Arr(np.zeros(n, np.float32)),
    }


def _amsua_root():
    """0 Metop-B, 1 Metop-C, 2 a later copy of 0, 3 NOAA-19, 4 a flagged and an out-of-bounds channel,
    5 outside the window, 6 store-flagged."""
    n = 7
    group = _geometry(n, [3, 5, 3, 223, 3, 3, 3], [15, 1, 15, 15, 16, 15, 15], lat=[10, 11, 10, 12, 13, 14, 15])
    group["time"] = _ms(["2026-11-05T00:00:00"] * 5 + ["2026-11-05T06:00:00", "2026-11-05T00:00:00"])
    group["first_arrival_time"] = _sec(["2026-11-05T00:30:00", "2026-11-05T00:30:00", "2026-11-05T00:45:00"]
                                       + ["2026-11-05T00:30:00"] * 4)
    group["quality_flag"] = Arr(np.array([0] * 6 + [16], np.uint16))
    bt = np.full((n, 15), 230.0, np.float32)
    bt[4, 2] = 50.0
    q = np.zeros((n, 15), np.uint8)
    q[4, 4] = 1
    group.update(channel_number=Arr(np.arange(1, 16, dtype=np.int32)), brightness_temperature=Arr(bt),
                 brightness_temperature_quality=Arr(q), scan_quality_flags=Arr(np.zeros(n, np.int32)))
    return {"satellite/amsua": group}


def _ta_table(used_b=None):
    a = np.full((15, 30), -0.5)
    b = np.ones((15, 30))
    used = [True] * 15 if used_b is None else used_b
    return {"method": "test", "window": [START, END], "snapshot": "s", "threshold_k": 0.1, "source": "test",
            "satellites": {"metop-b": {"a": a.tolist(), "b": b.tolist(), "used": used},
                           "metop-c": {"a": (a - 0.25).tolist(), "b": b.tolist(), "used": [True] * 15}}}


def test_planck_inversion_and_cris_grid():
    nu = np.array([650.0, 1000.0, 2400.0])
    t = 250.0
    radiance = sat.PLANCK_C1 * nu ** 3 / (np.exp(sat.PLANCK_C2 * nu / t) - 1.0)
    np.testing.assert_allclose(sat.planck_bt(radiance, nu), t, rtol=1e-12)
    assert np.isnan(sat.planck_bt(np.array([0.0, -1.0]), 700.0)).all()
    np.testing.assert_allclose(sat.cris_wavenumber_cm([1, 713, 714, 2211]),
                               [650.0, 650.0 + 0.625 * 712, 1210.0, 2155.0 + 0.625 * 632])
    assert np.isnan(sat.cris_wavenumber_cm([0, 2212])).all()


def test_mw_frame_layout_quality_and_copies():
    counts = Counter()
    table, channels = sat.mw_frame(_amsua_root(), "amsua_tb", START, END, counts)
    assert channels == list(range(1, 16))
    assert table.column_names[:11] == FOOTPRINT_COLUMNS
    assert pa.types.is_fixed_size_list(table.schema.field("observation_amsua_tb").type)
    assert table.schema.field("observation_amsua_tb").type.list_size == 15
    assert table.schema.field("quality").type == pa.list_(pa.uint32(), 15)
    assert table.num_rows == 4  # the copy, the late row and the store-flagged row are out
    rows = table.to_pylist()
    assert sorted(r["satellite"] for r in rows) == ["metop-b", "metop-b", "metop-c", "n19"]
    assert all(r["lon"] == pytest.approx(330.0) and r["satellite_za"] == pytest.approx(20.0) for r in rows)
    assert {str(r["cycle_time"]) for r in rows} == {"2026-11-05 00:00:00"}
    flagged = next(r for r in rows if r["scan_position"] == 16)["observation_amsua_tb"]
    assert flagged[2] is None and flagged[4] is None and flagged[0] == pytest.approx(230.0)
    assert counts["amsua_tb_duplicate_copy"] == 1
    assert counts["amsua_tb_brightness_temperature_quality"] == 1
    assert counts["amsua_tb_brightness_temperature_out_of_bounds"] == 1
    assert counts["amsua_tb_footprints"] == 4


def test_amsua_goes_back_to_antenna_temperature_per_satellite_channel_and_fov():
    counts = Counter()
    used = [True] * 15
    used[9] = False
    table, _ = sat.mw_frame(_amsua_root(), "amsua", START, END, counts, ta_table=_ta_table(used))
    rows = {r["satellite"]: r for r in table.to_pylist()}
    assert set(rows) == {"metop-b", "metop-c"}  # NOAA-19 is no HealDA amsua platform here
    assert counts["amsua_satellite_223_not_used"] == 1
    assert rows["metop-b"]["observation_amsua"][0] == pytest.approx(229.5)
    assert rows["metop-b"]["observation_amsua"][9] is None  # the table leaves channel 10 out
    assert rows["metop-c"]["observation_amsua"][9] == pytest.approx(229.25)
    assert counts["amsua_metop-b_channels_left_out"] == 1
    ta = sat.to_antenna_temperature(np.full((1, 15), 230.0), [99], [3], range(1, 16), _ta_table())
    assert np.isnan(ta).all()


def test_the_shipped_amsua_table_is_complete_and_documents_its_fit():
    table = sat.load_ta_table()
    for key in ("method", "window", "snapshot", "threshold_k", "max_tail", "pairs", "satellites"):
        assert key in table
    for name, entry in table["satellites"].items():
        assert name in ("metop-b", "metop-c")
        assert np.asarray(entry["a"], float).shape == (15, 30) and np.asarray(entry["b"], float).shape == (15, 30)
        heldout = np.array([np.nan if h is None else h for h in entry["heldout_sd_k"]])
        tail = np.array([np.nan if h is None else h for h in entry["heldout_tail_1k"]])
        np.testing.assert_array_equal(np.asarray(entry["used"]), np.isfinite(heldout) & (heldout <= table["threshold_k"])
                                      & (tail <= table["max_tail"]))
    # Metop-C channel 8: its core fits (0.07 K) but about 8% of its held-out pairs are off by more than 1 K
    assert table["satellites"]["metop-c"]["used"][7] is False


def _iasi_root():
    n = 3
    group = _geometry(n, [3, 5, 3], [1, 120, 6])
    group["time"] = _ms(["2026-11-05T00:00:00"] * n)
    # the third row is from EUMETSAT's global product, which numbers fields of view from 0
    group["source_key"] = Arr(np.array(["data/us-cimss/x.bin", "data/de-dwd/y.bin",
                                        "data/int-eumetsat/IASI_C_EUMR_1_eps_o_red_l1.bin"], object))
    group["gqis_quality_flag"] = Arr(np.array([0, 1, 0], np.int8), _FillValue=-128)
    nchan = 6000
    wn = (645.0 + 0.25 * np.arange(nchan)) * 100.0  # m-1
    channels = np.array(sat.HEALDA_IR32["iasi"])
    nu = wn[channels - 1] / 100.0
    radiance_mw = sat.PLANCK_C1 * nu ** 3 / (np.exp(sat.PLANCK_C2 * nu / 260.0) - 1.0)
    scale = np.full((n, nchan), -128, np.int8)
    scaled = np.full((n, nchan), -32768, np.int32)
    scale[:, channels - 1] = 9
    scaled[:, channels - 1] = np.round(radiance_mw / 1e5 * 1e9).astype(np.int32)
    scaled[:, 738] = -32768  # channel 739 absent, as in EUMETSAT's 500-channel set
    group.update(channel_number=Arr(np.arange(1, nchan + 1, dtype=np.int32)),
                 channel_central_wavenumber=Arr(wn), scaled_radiance=Arr(scaled, _FillValue=-32768),
                 radiance_scale_factor=Arr(scale, _FillValue=-128))
    return {"satellite/iasi": group}


def test_iasi_scaled_radiance_to_brightness_temperature_on_healda_channels():
    counts = Counter()
    table, channels = sat.ir_frame(_iasi_root(), "iasi", START, END, counts)
    assert channels == list(sat.HEALDA_IR32["iasi"])
    obs = np.array([[np.nan if v is None else v for v in r] for r in table.column("observation_iasi").to_pylist()])
    assert obs.shape == (3, 32)
    k = channels.index(739)
    assert np.isnan(obs[:, k]).all()
    np.testing.assert_allclose(np.delete(obs, k, axis=1), 260.0, atol=0.02)
    assert counts["iasi_channel_739_absent"] == 1
    assert table.column("footprint_quality").to_pylist() == [0, 1, 0]
    assert sorted(table.column("scan_position").to_pylist()) == [1, 7, 120]
    assert counts["iasi_fov_renumbered"] == 1


def test_cris_detector_and_field_of_regard():
    n = 2
    group = _geometry(n, [225, 226], [5, 9])
    group["time"] = _ms(["2026-11-05T00:00:00"] * n)
    group["field_of_regard_number"] = Arr(np.array([30, 1], np.int8), _FillValue=-128)
    group["scan_quality_flags"] = Arr(np.array([0, 4096], np.int16), _FillValue=-128)
    nu = sat.cris_wavenumber_cm(np.arange(1, 2212))
    radiance = sat.PLANCK_C1 * nu ** 3 / (np.exp(sat.PLANCK_C2 * nu / 240.0) - 1.0) / 1000.0
    group.update(channel_number=Arr(np.arange(1, 2212, dtype=np.int32)),
                 radiance=Arr(np.tile(radiance, (n, 1)).astype(np.float32)))
    table, channels = sat.ir_frame({"satellite/cris": group}, "cris", START, END, Counter())
    rows = sorted(table.to_pylist(), key=lambda r: r["detector"])
    assert [(r["scan_position"], r["detector"]) for r in rows] == [(30, 5), (1, 9)]
    assert [r["scan_quality"] for r in rows] == [0, 4096]
    np.testing.assert_allclose(rows[0]["observation_cris"], 240.0, atol=0.05)
    assert [r["satellite"] for r in rows] == ["n20", "n21"]


def test_asr_segment_statistics_and_channel_metadata():
    n, nchan = 2, 11
    group = _geometry(n, [57, 57], [0, 0])
    del group["field_of_view_number"], group["scan_line_number"]
    group["time"] = _ms(["2026-11-05T00:00:00"] * n)
    means = np.full((n, nchan, 6), np.nan)
    means[:, :, 0], means[:, :, 1], means[:, :, 2] = 280.0, 290.0, 270.0
    sds = np.full((n, nchan, 6), np.nan)
    sds[:, :, 1] = 0.5
    bt = np.concatenate([means.reshape(n, -1), sds.reshape(n, -1)], axis=1)
    freq = np.tile(2.99792458e14 / np.linspace(0.6, 13.4, nchan), (n, 1))
    group.update(brightness_temperature=Arr(bt), satellite_channel_centre_frequency=Arr(freq),
                 cloud_amount_in_segment=Arr(np.array([[74, 74, 0, 0], [10, 0, 10, 0]], np.int32)))
    table, meta = sat.build_sensor({"satellite/seviri_asr": group}, "seviri_asr", START, END, Counter())
    row = table.to_pylist()[0]
    assert row["observation_seviri_asr"] == [pytest.approx(290.0)] * nchan
    assert row["observation_seviri_asr_allsky"] == [pytest.approx(280.0)] * nchan
    assert row["seviri_asr_clear_sd"] == [pytest.approx(0.5)] * nchan
    assert row["cloud_amount_total"] == 74 and row["satellite"] == "meteosat-10"
    assert meta["channels"] == list(range(1, nchan + 1))
    np.testing.assert_allclose(meta["wavelength_um"], np.linspace(0.6, 13.4, nchan), atol=1e-3)


def test_channel_metadata_of_the_microwave_sensors():
    atms = sat.channel_metadata("atms_tb", range(1, 23))
    assert len(atms["frequency_ghz"]) == len(atms["polarisation"]) == len(atms["nedt_k"]) == 22
    assert "ATBD" in atms["source"]
    assert len(sat.channel_metadata("amsua_tb", range(1, 16))["frequency_ghz"]) == 15
    assert sat.channel_metadata("mwhs2", range(1, 16))["polarisation"] is None
    assert len(sat.channel_metadata("mwts2", range(1, 14))["frequency_ghz"]) == 13


def test_fine_tuning_sensors_are_never_healda_streams():
    assert set(sat.FED) == {"amsua", "iasi", "cris"}
    assert not set(sat.FINE_TUNING) & set(wis2_e2s.HEALDA_STREAMS)
    assert set(_merge().RADIANCE_STREAMS) == set(sat.FED)


def test_build_writes_radiance_frames_and_their_channel_axes(tmp_path, monkeypatch):
    monkeypatch.setattr(sat, "load_ta_table", lambda path=None: _ta_table())
    receipt = wis2_e2s.build("2026-11-05T00:00:00", tmp_path, streams=("amsua", "amsua_tb", "iasi"),
                             window_hours=(-3, 3), root={**_amsua_root(), **_iasi_root()}, snapshot="snap")
    assert receipt["requested"] == ["amsua", "amsua_tb", "iasi"]
    assert receipt["streams"]["amsua"]["rows"] == 3
    assert receipt["channels"]["iasi"]["channels"] == list(sat.HEALDA_IR32["iasi"])
    assert receipt["channels"]["amsua"]["antenna_temperature"]["window"] == [START, END]
    import pyarrow.parquet as pq
    assert pa.types.is_fixed_size_list(pq.read_schema(tmp_path / "amsua.parquet").field("observation_amsua").type)
    assert json.loads((tmp_path / "wis2-e2s.json").read_text())["channels"]["amsua_tb"]["frequency_ghz"][0] == "23.8"


def test_merge_keeps_channel_lists_and_axes(tmp_path, monkeypatch):
    import pandas as pd
    merge = _merge()
    monkeypatch.setattr(sat, "load_ta_table", lambda path=None: _ta_table())
    receipt = wis2_e2s.build("2026-11-05T00:00:00", tmp_path, streams=("amsua",), window_hours=(-3, 3),
                             root=_amsua_root(), snapshot="snap")
    channels = {s: m["channels"] for s, m in receipt["channels"].items()}
    frames = merge.read_frames(tmp_path, {"amsua": "amsua.parquet"}, channels)
    wis2 = frames["amsua"]
    assert wis2.attrs["channels"] == {"amsua": list(range(1, 16))}
    assert "fixed_size_list" in str(wis2["observation_amsua"].dtype)
    archive = wis2.iloc[:1].copy()
    archive.attrs["channels"] = {"amsua": list(range(1, 16))}
    request = np.array(["2026-11-05T00"], dtype="datetime64[ns]")
    out, sources = merge.combine("nnja+wis2", ["amsua"], {"amsua": archive}, frames, request)
    assert sources["amsua"] == {"nnja": 1, "wis2": 2}  # the archive's footprint is not added twice
    assert len(out[0]) == 3 and out[0].attrs["channels"] == {"amsua": list(range(1, 16))}
    assert "fixed_size_list" in str(out[0]["observation_amsua"].dtype)
    other = archive.copy()
    other.attrs["channels"] = {"amsua": [1, 2]}
    out, sources = merge.combine("nnja+wis2", ["amsua"], {"amsua": other}, frames, request)
    assert sources["amsua"]["wis2_channels_differ"] and len(out[0]) == 1
    out, sources = merge.combine("wis2", ["atms", "amsua"], {"atms": pd.DataFrame()}, frames, request)
    assert sources == {"atms": {"nnja": 0}, "amsua": {"wis2": 3}}


def test_fit_recovers_a_known_line_and_leaves_out_a_noisy_channel():
    import importlib
    fit = importlib.import_module("tools.fit_wis2_amsua_ta")
    rng = np.random.default_rng(0)
    n = 30 * 400
    fov = np.tile(np.arange(1, 31), 400)
    tb = rng.uniform(200, 280, (n, 15))
    ta = 0.3 + 0.995 * tb + rng.normal(0, 0.003, (n, 15))
    ta[:, 9] += rng.normal(0, 0.5, n)
    ta[:, 2] = np.nan
    lines = rng.random(n) < 0.08  # channel 5: a tight core, 8% of footprints 1.5 K off
    ta[lines, 4] += rng.choice([-1.5, 1.5], lines.sum())
    t = np.arange(n) * 30
    out = fit.fit(ta, tb, np.full(n, "metop-c"), fov, t, 0.1, 0.02)["metop-c"]
    assert out["used"][9] is False and out["used"][2] is False and out["used"][0] is True
    assert out["heldout_sd_k"][4] < 0.1 and out["heldout_tail_1k"][4] > 0.05 and out["used"][4] is False
    np.testing.assert_allclose(np.asarray(out["b"], float)[0], 0.995, atol=1e-3)
    np.testing.assert_allclose(np.asarray(out["a"], float)[0], 0.3, atol=0.1)
    json.loads(json.dumps(out), parse_constant=lambda c: pytest.fail(f"{c} in the table"))  # strict JSON


def test_build_sensor_pieces_give_the_whole_window(monkeypatch):
    """Built an hour at a time from one scan, a window equals the window built at once."""
    whole, pieces = Counter(), Counter()
    expect, _ = sat.mw_frame(_amsua_root(), "amsua_tb", START, END, whole)
    monkeypatch.setattr(sat, "PIECE_HOURS", 1)
    table, meta = sat.build_sensor(_amsua_root(), "amsua_tb", START, END, pieces)
    assert table.to_pylist() == expect.to_pylist()
    assert meta["channels"] == list(range(1, 16))
    assert pieces["amsua_tb_rows_scanned"] == whole["amsua_tb_rows_scanned"]
    assert pieces["amsua_tb_in_window"] == whole["amsua_tb_in_window"]
    assert pieces["amsua_tb_footprints"] == whole["amsua_tb_footprints"]
    assert not sat._SCANS


def test_block_read_bounds_the_chunks_each_read_touches(monkeypatch):
    class Chunked(Arr):
        chunks = (10, 4)
    seen = []
    real = sat.wis2._read
    monkeypatch.setattr(sat.wis2, "_read", lambda a, rows: (seen.append(np.unique(rows // 10).size), real(a, rows))[1])
    monkeypatch.setattr(sat, "READ_BYTES", 3 * 10 * 4 * 8)  # three chunks of 10 rows x 4 float64
    values = np.arange(1000 * 4, dtype=float).reshape(1000, 4)
    index = np.arange(0, 1000, 7)
    out = sat._block_read(Chunked(values), index, columns=[1, 3], workers=1)
    np.testing.assert_array_equal(out, values[index][:, [1, 3]])
    assert max(seen) <= 3 and sum(seen) == np.unique(index // 10).size
    seen.clear()  # three workers share the budget: one chunk a read
    out = sat._block_read(Chunked(values), index, columns=[1, 3], workers=3)
    np.testing.assert_array_equal(out, values[index][:, [1, 3]])
    assert max(seen) == 1 and sum(seen) == np.unique(index // 10).size


def test_fresh_process_pieces_match_pieces_built_here(monkeypatch):
    """A sensor in FRESH_PROCESS runs each piece through the child script; the result and counts match."""
    import subprocess
    import sys
    here = Counter()
    monkeypatch.setattr(sat, "PIECE_HOURS", 1)
    expect, _ = sat.build_sensor(_iasi_root(), "iasi", START, END, here)
    calls = []

    def run(cmd, check, capture_output):
        calls.append(cmd)
        assert cmd[:2] == [sys.executable, "-c"]
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["-c", *cmd[3:]])
            exec(cmd[2], {})
        return subprocess.CompletedProcess(cmd, 0, stdout=b"printed", stderr=b"")

    monkeypatch.setattr(sat.subprocess, "run", run)
    monkeypatch.setattr(sat, "FRESH_PROCESS", frozenset({"iasi"}))
    fresh = Counter()
    table, meta = sat.build_sensor(_iasi_root(), "iasi", START, END, fresh)
    assert len(calls) == 7  # [21:00, 03:00] inclusive: six hours and the closing second
    assert table.to_pylist() == expect.to_pylist()
    assert fresh == here
    assert not sat._SCANS
    monkeypatch.setattr(sat.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, 1, b"", b"boom"))
    with pytest.raises(sat.SatError, match="failed in its own process"):
        sat.build_sensor(_iasi_root(), "iasi", START, END, Counter())


def test_iasi_radiance_reads_cap_zarr_concurrency(monkeypatch):
    import contextlib
    seen, real = [], sat._zarr_concurrency
    monkeypatch.setattr(sat, "_zarr_concurrency", lambda limit: (seen.append(limit), contextlib.nullcontext())[1])
    monkeypatch.setattr(sat, "READ_CONCURRENCY", {"iasi": 2})  # what an affected interpreter gets
    sat.ir_frame(_iasi_root(), "iasi", START, END, Counter())
    monkeypatch.setattr(sat, "READ_CONCURRENCY", {})
    sat.ir_frame(_iasi_root(), "iasi", START, END, Counter())
    assert seen == [2, None]
    zarr = pytest.importorskip("zarr")
    before = zarr.config.get("async.concurrency")
    with real(2):
        assert zarr.config.get("async.concurrency") == 2
    assert zarr.config.get("async.concurrency") == before


@pytest.mark.parametrize("version, free_threaded, malloc, kept", [
    ((3, 14, 10), True, None, True),  # gh-161420: the pixi envs' interpreter until the 3.14.11 pin
    ((3, 14, 0), True, None, True),
    ((3, 13, 1), True, None, True),  # older free-threaded builds: not measured, so kept as affected
    ((3, 14, 11), True, None, False),
    ((3, 15, 2), True, None, True),
    ((3, 15, 3), True, None, False),
    ((3, 14, 10), False, None, False),  # the GIL build's pymalloc
    ((3, 14, 10), False, "mimalloc", True),
    ((3, 16, 0), True, None, False),
])
def test_the_fresh_process_workaround_follows_the_interpreter(version, free_threaded, malloc, kept):
    assert sat.keeps_cross_thread_frees(version, free_threaded, malloc or "") is kept


def test_the_pinned_interpreter_needs_no_workaround():
    """pixi pins python-freethreading >= 3.14.11; on it the IASI pieces build in this process."""
    import sys
    import sysconfig
    if sys.version_info[:3] < (3, 14, 11) and sysconfig.get_config_var("Py_GIL_DISABLED"):
        pytest.skip("an affected interpreter: the workaround applies")
    assert not sat.LEAKY_INTERPRETER and sat.FRESH_PROCESS == frozenset() and sat.READ_CONCURRENCY == {}
