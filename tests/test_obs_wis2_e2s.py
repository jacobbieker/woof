"""WIS2 reports as Earth2Studio DA frames (woof.obs.wis2_e2s) and their merge (woof.obs.e2s_obs_merge).

Synthetic in-memory stores laid out like ``bkr/obs/wis2.icechunk`` (the
fixtures of tests/test_obs_wis2.py); nothing is fetched. The values are not
observations.
"""
from __future__ import annotations

import json
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.test_obs_wis2 import BOX, END, I32, START, Arr, _amv, _flags, _land, _ms, _ocean, _scat, _soundings, \
    _times, SEC
from woof.obs import wis2, wis2_e2s
from woof.obs.obserr_wrfda import ObsErrTable
from tests.test_earth2_assimilation import fake_runtime  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]


def _merge():
    spec = spec_from_file_location("_e2s_obs_merge", ROOT / "woof" / "obs" / "e2s_obs_merge.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reports(root, families):
    reports, counts = wis2.read_reports(root, START, END, BOX, families)
    return reports, counts


def test_cycle_is_the_six_hourly_file_holding_the_report():
    when = np.array(["2008-02-05T02:59:59", "2008-02-05T03:00:00", "2008-02-04T21:00:00", "2008-02-05T08:59:00"],
                    "datetime64[s]")
    assert wis2_e2s.cycle_of(when).astype(str).tolist() == [
        "2008-02-05T00:00:00", "2008-02-05T06:00:00", "2008-02-05T00:00:00", "2008-02-05T06:00:00"]


def test_specific_humidity_is_boltons():
    e = 611.2 * np.exp(17.67 * 10.0 / (10.0 + 243.5))
    assert wis2_e2s.specific_humidity(283.15, 100000.0) == pytest.approx(0.622 * e / (100000.0 - 0.378 * e))


def test_land_and_ocean_rows_follow_prepbufr_types():
    root = {**_land(), **_ocean()}
    reports, _ = _reports(root, ("land", "ocean"))
    counts = Counter()
    frame = wis2_e2s.prepbufr_frame(reports, counts, ObsErrTable.load())
    assert list(frame.columns) == list(wis2_e2s.PREPBUFR_COLUMNS)
    mass = frame[frame["type"] == 181]
    wind = frame[frame["type"] == 281]
    a = mass[mass["station"] == "72340"].iloc[0]
    assert a["level_cat"] == 0 and a["class"] == "ADPSFC" and a["pressure_quality"] == 2
    assert a["observation_pres"] == pytest.approx(98000.0) and a["pres"] == pytest.approx(98000.0)
    assert a["observation_t"] == pytest.approx(281.0) and a["quality_t"] == 2.0
    assert a["observation_q"] == pytest.approx(wis2_e2s.specific_humidity(276.0, 98000.0), rel=1e-6)
    assert a["elev"] == pytest.approx(191.0) and a["station_elev"] == pytest.approx(191.0)
    assert a["lon"] == pytest.approx(265.0) and a["error_t"] > 0
    w = wind[wind["station"] == "72340"].iloc[0]
    assert np.isnan(w["elev"]) and w["level_cat"] == 6
    assert w["observation_u"] == pytest.approx(5.0, abs=1e-5) and abs(w["observation_v"]) < 1e-5  # from the west
    assert np.isnan(w["observation_t"]) and np.isnan(w["quality_t"])
    assert "72649" not in set(wind["station"])  # its wind was refused (0 degrees with speed)
    ships = frame[frame["class"] == "SFCSHP"]
    assert set(ships["type"]) == {180, 280} and (ships["station_elev"] == 0).all()
    assert (frame["cycle_time"] == pd.Timestamp("2008-02-05T12:00")).all()
    assert counts["e2s_type_181"] == len(mass)


def test_msl_only_synop_is_183_and_284_with_reduced_pressure():
    root = _land()
    root["land/reports"]["surface_pressure"] = Arr([np.nan] * 5)
    root["land/synop_tac"]["surface_pressure"] = Arr([np.nan] * 2)
    reports, _ = _reports(root, ("land",))
    frame = wis2_e2s.prepbufr_frame(reports, Counter())
    assert set(frame["type"]) == {183, 284}
    row = frame[(frame["type"] == 183) & (frame["station"] == "72340")].iloc[0]
    assert np.isnan(row["observation_pres"]) and np.isnan(row["quality_pres"])
    assert row["pres"] == pytest.approx(101000.0 * (1 - 0.0065 * 191.0 / 288.15) ** 5.2559, rel=1e-6)


def test_soundings_are_120_and_220_with_surface_and_mandatory_categories():
    reports, _ = _reports(_soundings(), ("sonde",))
    frame = wis2_e2s.prepbufr_frame(reports, Counter())
    mass = frame[(frame["type"] == 120) & (frame["station"] == "72340")]
    surface = mass[mass["level_cat"] == 0]
    assert len(surface) == 1 and surface["observation_pres"].iloc[0] == pytest.approx(98400.0)
    assert mass[mass["level_cat"] != 0]["observation_pres"].isna().all()
    assert set(mass[mass["pres"].isin([92500.0, 85000.0, 50000.0])]["level_cat"]) == {1}
    assert (mass[mass["pres"] == 88100.0]["level_cat"] == 2).all()
    wind = frame[(frame["type"] == 220) & (frame["station"] == "72340")]
    assert wind["elev"].isna().all() and len(wind) > 0 and (wind["class"] == "ADPUPA").all()


def test_ascat_only_and_its_conventions():
    root = _scat()
    root["satellite/scatterometer"]["satellite_identifier"] = Arr(np.array([5, 5, 5, 5, 5, 5, 801], np.int32),
                                                                  _FillValue=I32)
    reports, _ = _reports(root, ("scat",))
    counts = Counter()
    frame = wis2_e2s.prepbufr_frame(reports, counts)
    assert set(frame["type"]) == {290} and (frame["class"] == "ASCATW").all()
    assert (frame["pres"] == 101300.0).all() and (frame["station_elev"] == 10.0).all() and frame["elev"].isna().all()
    assert counts["e2s_scat_satellite_801_not_ascat"] == 1


def test_vectorized_amvs_keep_what_amv_reports_keeps():
    counts, ref_counts = Counter(), Counter()
    ref = wis2.amv_reports(_amv(), START, END, BOX, ref_counts)
    amv = wis2_e2s.amv_arrays(_amv(), START, END, BOX, counts)
    assert sorted(zip(amv["said"].astype(int), amv["lat"])) == sorted(
        (int(r.station.split("-")[1]), r.lat) for r in ref)
    for name in ("duplicate_copy", "qi_below_minimum", "pressure_out_of_bounds", "platform_999_unknown"):
        assert counts[f"e2s_amv_{name}"] == ref_counts[f"amv_{name}"]
    assert sorted(amv["qi"]) == sorted(r.extras["qi"] for r in ref)


def test_satwnd_subsets_by_satellite_and_method():
    assert wis2_e2s.amv_subset(273, 2, None) == "NC005032"
    assert wis2_e2s.amv_subset(57, 3, None) == "NC005069"
    assert wis2_e2s.amv_subset(173, 1, None) == "NC005044"
    assert wis2_e2s.amv_subset(224, 1, "VIIRS") == "NC005091"
    assert wis2_e2s.amv_subset(524, 1, None) is None
    root = _amv()
    root["satellite/amv"]["satellite_derived_wind_computation_method"] = Arr(np.array([1] * 9, np.int32),
                                                                             _FillValue=I32)
    counts = Counter()
    frame = wis2_e2s.satwnd_frame(wis2_e2s.amv_arrays(root, START, END, BOX, counts), counts)
    by = dict(zip(frame["satellite_id"].astype(int), frame["subset"].astype(str)))
    assert by == {71: "NC005067", 852: "NC005081", 224: "NC005091"}  # 811 (GK-2A AMI) has no NCEP subset here
    assert counts["e2s_amv_satellite_811_method_1_no_subset"] == 1
    assert (frame["class"] == "SATWND").all() and frame["quality"].isna().all()
    assert (frame["lon"] >= 0).all()


def _ro_bending():
    """Two occultations in template 310026's layout: three bending-angle levels of three frequencies
    (L1, L2, corrected at mean frequency 0), no refractivity; the second a later copy."""
    n = 2
    freq = [1.5e9, 1.2e9, 0.0] * 3
    impact = [6.38e6] * 3 + [6.381e6] * 3 + [6.382e6] * 3
    bend = []
    for k in range(3):
        bend += [0.02, 1e-4, 0.021, 1e-4, 0.010 - 0.001 * k, 1e-4]
    bend[16] = np.nan  # level 2's corrected angle missing
    return {"satellite/gnss_ro": {
        "time": _ms(["2008-02-05T12:00:00"] * n),
        "first_arrival_time": _times(["2008-02-05T12:20:00", "2008-02-05T12:50:00"], SEC),
        "latitude": Arr([[40.0, 40.1, 40.2, 40.3]] * n), "longitude": Arr([[-95.0, -95.1, -95.2, -95.3]] * n),
        "quality_flag": _flags([0] * n), "bufr_template": Arr(["310026"] * n),
        "radio_occultation_data_quality_flags": Arr(np.array([8448] * n, np.int32), _FillValue=I32),
        "satellite_identifier": Arr(np.array([5] * n, np.int32), _FillValue=I32),
        "platform_transmitter_id_number": Arr(np.array([21] * n, np.int32), _FillValue=I32),
        "earth_local_radius_of_curvature": Arr([6.37e6] * n), "geoid_undulation": Arr([20.0] * n),
        "extended_delayed_descriptor_replication_factor": Arr(np.array([[3, 0, 0]] * n, np.int32), _FillValue=I32),
        "delayed_descriptor_replication_factor": Arr(np.array([[3, 3, 3]] * n, np.int32), _FillValue=I32),
        "mean_frequency": Arr([freq] * n), "impact_parameter": Arr([impact] * n), "bending_angle": Arr([bend] * n),
        "percent_confidence": Arr(np.array([[100, 90, 0, 90]] * n, np.int32), _FillValue=I32),
        "height": Arr(np.full((n, 3), I32, np.int32), _FillValue=I32),
        "atmospheric_refractivity": Arr(np.full((n, 6), np.nan)),
    }}


def test_gpsro_corrected_bending_angles_at_tangent_points():
    counts = Counter()
    frame = wis2_e2s.gpsro_frame(_ro_bending(), START, END, counts, BOX)
    assert len(frame) == 1  # level 1 is 0 % confident, level 2 has no corrected angle; one copy
    row = frame.iloc[0]
    assert row["observation_gps"] == pytest.approx(0.010) and row["elev"] == pytest.approx(10000.0)
    assert row["lat"] == pytest.approx(40.1) and row["lon"] == pytest.approx(264.9, abs=1e-4)
    assert row["station"] == "00050021" and row["type"] == 5 and row["quality_gps"] == 8448
    assert row["radius_curvature"] == 6.37e6 and np.isnan(row["observation_gps_refractivity"])
    assert counts["e2s_ro_duplicate_copy"] == 1 and counts["e2s_ro_level_confidence_zero"] == 1


def test_surface_long_frame_uses_earth2studio_names():
    reports, _ = _reports({**_land(), **_ocean()}, ("land", "ocean"))
    frame = wis2_e2s.surface_frame(reports, Counter(), ObsErrTable.load())
    assert list(frame.columns) == list(wis2_e2s.SURFACE_COLUMNS)
    assert set(frame["variable"]) == {"t2m", "d2m", "u10m", "v10m", "sp", "msl"}
    t2m = frame[(frame["variable"] == "t2m") & (frame["station"] == "72340")]
    assert t2m["observation"].iloc[0] == pytest.approx(281.0) and (frame["lon"] >= 0).all()


def test_land_extras_are_opt_in():
    root = _land()
    root["land/reports"]["snow_depth"] = Arr([0.2, 0.3, np.nan, 0.0, 0.0])
    root["land/reports"]["present_weather"] = Arr(np.array([71, 73, I32, 0, 0], np.int32), _FillValue=I32)
    plain = wis2.land_reports(root, START, END, BOX, Counter())
    assert all(r.extras == {} for r in plain)
    rich = {r.station: r for r in wis2.land_reports(root, START, END, BOX, Counter(), extras=True)}
    assert rich["72340"].extras == {"snow_depth": 0.3, "present_weather": 73.0}  # the correction's
    assert "present_weather" not in rich["72649"].extras


def test_build_writes_frames_and_receipt(tmp_path):
    root = {**_land(), **_ocean(), **_soundings(), **_scat(), **_amv(), **_ro_bending()}
    receipt = wis2_e2s.build("2008-02-05T12:00:00", tmp_path, streams=wis2_e2s.STREAMS, window_hours=(-1, 1),
                             root=root, snapshot="SNAP", box=BOX)
    assert receipt["snapshot"] == "SNAP" and receipt["window_hours"] == [-1, 1]
    for stream in wis2_e2s.CONVENTIONAL_STREAMS:
        assert (tmp_path / f"{stream}.parquet").is_file()
    for stream in wis2_e2s.RADIANCE_STREAMS:  # the made-up store has no radiance group
        assert receipt["qc"][f"e2s_{stream}_missing"] == 1 and stream not in receipt["streams"]
    assert receipt["requested"] == list(wis2_e2s.STREAMS)
    assert receipt["streams"]["prepbufr"]["rows"] > 0
    assert json.loads((tmp_path / "wis2-e2s.json").read_text())["qc"]["e2s_type_290"] >= 1


# ----------------------------------------------------------------------------- merge (runner side)
def _prepbufr_like(stations, kinds, klass="ADPSFC"):
    n = len(stations)
    return pd.DataFrame({
        "time": pd.to_datetime(["2008-02-05T12:00"] * n), "report_time": pd.to_datetime(["2008-02-05T12:00"] * n),
        "cycle_time": pd.to_datetime(["2008-02-05T12:00"] * n), "pres": np.full(n, 98000.0, np.float32),
        "type": np.array(kinds, np.uint16), "class": pd.Categorical([klass] * n), "station": stations,
        "lat": np.full(n, 40.0, np.float32), "lon": np.full(n, 265.0, np.float32),
        "observation_t": np.full(n, 280.0, np.float32)})


def test_union_adds_only_reports_the_archive_lacks():
    merge = _merge()
    archive = _prepbufr_like(["72340", "72340"], [181, 281])
    wis2_frame = _prepbufr_like(["72340", "72649", "72340"], [183, 181, 284])
    wis2_frame["error_t"] = 1.0
    frame, added = merge.union("prepbufr", archive, wis2_frame)
    assert added == 1 and list(frame["station"]) == ["72340", "72340", "72649"]
    assert list(frame.columns) == list(archive.columns)  # the archive's columns, error_t dropped
    # an empty archive frame still sets the columns and types
    frame, added = merge.union("prepbufr", archive.iloc[:0], wis2_frame)
    assert added == 3 and list(frame.columns) == list(archive.columns)


def test_combine_modes_and_request_time():
    merge = _merge()
    streams = ["prepbufr", "gpsro", "satwnd", "atms"]
    archive = {"prepbufr": _prepbufr_like(["1"], [181]), "atms": pd.DataFrame({"x": [1, 2]})}
    archive["atms"].attrs["channels"] = {"atms": [1, 2]}  # the HealDA adapter reads it
    wis2_frames = {"prepbufr": _prepbufr_like(["2", "3"], [181, 181])}
    assert merge.nnja_streams("wis2", streams) == ["atms"]
    assert merge.nnja_streams("wis2-only", streams) == []
    assert merge.nnja_streams("nnja+wis2", streams) == streams
    when = np.array(["2008-02-05T12:00"], "datetime64[ns]")
    frames, sources = merge.combine("wis2", streams, {"atms": archive["atms"]}, wis2_frames, when)
    assert len(frames[0]) == 2 and frames[1] is None and len(frames[3]) == 2
    assert sources == {"prepbufr": {"wis2": 2}, "gpsro": {"wis2": 0}, "satwnd": {"wis2": 0}, "atms": {"nnja": 2}}
    assert frames[0].attrs["request_time"].tolist() == when.tolist()
    assert frames[3].attrs["channels"] == {"atms": [1, 2]}
    frames, sources = merge.combine("nnja+wis2", streams, archive, wis2_frames, when)
    assert len(frames[0]) == 3 and sources["prepbufr"] == {"nnja": 1, "wis2": 2}
    assert frames[3].attrs["channels"] == {"atms": [1, 2]}
    with pytest.raises(ValueError, match="unknown observation mode"):
        merge.nnja_streams("wis3", streams)


def test_merge_module_imports_nothing_from_woof():
    text = (ROOT / "woof" / "obs" / "e2s_obs_merge.py").read_text()
    assert "from woof" not in text and "import woof" not in text


# ----------------------------------------------------------------------------- woof fetch --earth2-obs
def test_runner_reads_wis2_frames_and_records_sources(fake_runtime, tmp_path):
    from tests.test_earth2_assimilation import _assimilate, _request
    directory = tmp_path / "wis2-obs"
    directory.mkdir()
    _prepbufr_like(["72340", "72649"], [181, 181]).to_parquet(directory / "prepbufr.parquet")
    wis2_entry = {"mode": "wis2", "directory": str(directory), "frames": {"prepbufr": "prepbufr.parquet"},
                  "receipt": {"snapshot": "SNAP"}}
    request = _request(tmp_path)
    request["observations"] = dict(request["observations"], wis2=wis2_entry)
    result, _ = _assimilate(request)
    fetched = [type(source).__name__ for source, _ in fake_runtime["requests"]]
    assert fetched == ["NNJAObsSat"]  # only ATMS comes from NNJA: WIS2 covers AMSU-A
    frames = fake_runtime["frames"]
    assert len(frames[0]) == 2 and frames[1] is None and frames[2] is None
    obs = result["observations"]
    assert obs["source"] == "wis2" and obs["wis2"] == {"snapshot": "SNAP"}
    assert obs["counts"] == {"prepbufr": 2, "gpsro": 0, "satwnd": 0, "atms": 3, "amsua": 0}
    assert obs["by_source"]["prepbufr"] == {"wis2": 2} and obs["by_source"]["atms"] == {"nnja": 3}
    assert obs["by_source"]["amsua"] == {"wis2": 0}


def test_runner_default_reads_no_wis2(fake_runtime, tmp_path):
    from tests.test_earth2_assimilation import _assimilate, _request
    result, _ = _assimilate(_request(tmp_path))
    assert "source" not in result["observations"] and "by_source" not in result["observations"]


def test_earth2_obs_refused_on_forecast_rows(tmp_path):
    from datetime import datetime
    from woof import earth2_run
    with pytest.raises(ValueError, match="analysis rows only"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 1, 15), hours=6, area=None, out=tmp_path,
                             prepare_only=True, obs_source="wis2")
    with pytest.raises(ValueError, match="--earth2-amv adds AMVs to the WIS2 streams"):
        earth2_run.run_model(model="healda-v2", cycle=datetime(2026, 1, 15), hours=0, area=None, out=tmp_path,
                             prepare_only=True, amv_direct=("goes",))


def test_wis2_frames_are_reused_for_the_same_cycle_and_window(monkeypatch, tmp_path):
    from datetime import datetime
    from woof import earth2_run
    from woof.obs import wis2_e2s_sat
    built, fitted = [], wis2_e2s_sat.load_ta_table()["fitted"]

    def build(init, directory, *, streams, window_hours, amv_direct=()):
        built.append(str(init))
        receipt = {"schema": wis2_e2s.SCHEMA, "store": "s3://x", "snapshot": "S", "init": "2026-01-15T00:00:00",
                   "window_hours": list(window_hours), "box": list(wis2_e2s.GLOBE), "quality_mark": 2.0,
                   "errors": "e", "licence": "l", "qc": {}, "amv_direct": {"sources": list(amv_direct)},
                   "channels": {"amsua": {"channels": list(range(1, 16)),
                                          "antenna_temperature": {"fitted": fitted}}},
                   "streams": {s: {"path": f"{s}.parquet", "rows": 0} for s in streams}}
        Path(directory).mkdir(parents=True, exist_ok=True)
        for s in streams:
            (Path(directory) / f"{s}.parquet").write_bytes(b"")
        (Path(directory) / "wis2-e2s.json").write_text(json.dumps(receipt))
        return receipt

    monkeypatch.setattr(wis2_e2s, "build", build)
    obs = {"window_hours": [-45, 3]}
    first = earth2_run.wis2_observations(tmp_path, datetime(2026, 1, 15), obs, "nnja+wis2")
    second = earth2_run.wis2_observations(tmp_path, datetime(2026, 1, 15), obs, "nnja+wis2")
    assert len(built) == 1 and first == second and first["mode"] == "nnja+wis2"
    (tmp_path / earth2_run.WIS2_OBS_DIR / "wis2-e2s.json").write_text("{")  # a build cut short
    earth2_run.wis2_observations(tmp_path, datetime(2026, 1, 15), obs, "nnja+wis2")
    assert len(built) == 2
    path = tmp_path / earth2_run.WIS2_OBS_DIR / "wis2-e2s.json"
    stale = json.loads(path.read_text())
    stale["channels"]["amsua"]["antenna_temperature"]["fitted"] = "an older fit"
    path.write_text(json.dumps(stale))  # frames converted with another AMSU-A table are built again
    earth2_run.wis2_observations(tmp_path, datetime(2026, 1, 15), obs, "nnja+wis2")
    earth2_run.wis2_observations(tmp_path, datetime(2026, 1, 15), obs, "nnja+wis2")
    assert len(built) == 3
    assert first["frames"] == {s: f"{s}.parquet" for s in wis2_e2s.HEALDA_STREAMS}
    # asking for the direct AMVs builds again, and then reuses that build
    rich = earth2_run.wis2_observations(tmp_path, datetime(2026, 1, 15), obs, "nnja+wis2", ("goes",))
    earth2_run.wis2_observations(tmp_path, datetime(2026, 1, 15), obs, "nnja+wis2", ("goes",))
    assert len(built) == 4 and rich["receipt"]["amv_direct"] == {"sources": ["goes"]}


def test_gpsro_a_refused_first_copy_does_not_hide_a_valid_later_one():
    root = _ro_bending()
    group = root["satellite/gnss_ro"]
    group["earth_local_radius_of_curvature"] = Arr([np.nan, 6.37e6])  # the first copy has no radius
    counts = Counter()
    frame = wis2_e2s.gpsro_frame(root, START, END, counts, BOX)
    assert len(frame) == 1 and frame.iloc[0]["radius_curvature"] == 6.37e6
    assert counts["e2s_ro_no_radius_of_curvature"] == 1 and counts["e2s_ro_duplicate_copy"] == 0


def test_read_frames_needs_a_radiance_frames_channel_axis(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from woof.obs import e2s_obs_merge
    pq.write_table(pa.table({"lat": [1.0]}), tmp_path / "amsua.parquet")
    frames = e2s_obs_merge.read_frames(tmp_path, {"amsua": "amsua.parquet"}, {"amsua": [1, 2]})
    assert frames["amsua"].attrs["channels"] == {"amsua": [1, 2]}
    with pytest.raises(ValueError, match="channel axis"):
        e2s_obs_merge.read_frames(tmp_path, {"amsua": "amsua.parquet"}, {})
