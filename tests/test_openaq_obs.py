"""OpenAQ observation reader, units, matching and scores (synthetic only)."""

from __future__ import annotations

import gzip
import math
import os
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from woof.verify.obs import openaq
from woof.verify.obs.openaq import Pair

HEADER = ("location_id,sensors_id,location,datetime,lat,lon,parameter,"
          "units,value\n")


def _gz(rows):
    lines = [HEADER] + [
        f'7,1,"site",{stamp},1.5,2.5,{param},{unit},{value}\n'
        for stamp, param, unit, value in rows]
    return gzip.compress("".join(lines).encode("utf-8"))


def test_archive_key_layout():
    assert openaq.archive_key("7", date(2026, 1, 5)) == (
        "records/csv.gz/locationid=7/year=2026/month=01/"
        "location-7-20260105.csv.gz")


def test_cache_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(openaq.CACHE_ENV, str(tmp_path / "c"))
    assert openaq.cache_dir() == tmp_path / "c"


def test_parse_day_file_columns():
    rows = openaq.parse_day_file(_gz([("2026-01-01T01:00:00-06:00",
                                       '"pm25"', '"µg/m³"', 3.5)]))
    assert rows[0]["parameter"] == "pm25" or rows[0]["parameter"] == '"pm25"'
    assert set(rows[0]) == set(HEADER.strip().split(","))


def _reader(tmp_path, rows, **kwargs):
    key = openaq.archive_key(7, date(2026, 1, 1))
    calls = []

    def fetcher(requested):
        calls.append(requested)
        return _gz(rows) if requested == key else None

    series = openaq.read_hourly(
        [7], datetime(2026, 1, 1), datetime(2026, 1, 2), fetcher=fetcher,
        cache=tmp_path, **kwargs)
    return series, calls


ROWS = [
    ("2026-01-01T01:15:00-06:00", "pm25", "µg/m³", 10.0),   # 07:15Z -> 08Z
    ("2026-01-01T01:45:00-06:00", "pm25", "µg/m³", 20.0),   # 07:45Z -> 08Z
    ("2026-01-01T02:00:00-06:00", "pm25", "µg/m³", 30.0),   # 08:00Z -> 08Z
    ("2026-01-01T03:00:00-06:00", "pm25", "µg/m³", -5.0),   # negative
    ("2026-01-01T04:00:00-06:00", "pm25", "µg/m³", "nan"),  # non-finite
    ("2026-01-01T05:00:00-06:00", "pm25", "µg/m³", ""),     # empty
    ("2026-01-01T06:00:00-06:00", "pm25", "µg/m³", 9999.0),  # out of range
    ("2026-01-01T07:00:00-06:00", "pm10", "µg/m³", 40.0),   # not requested
    ("2025-12-20T07:00:00-06:00", "pm25", "µg/m³", 40.0),   # outside window
]


def test_flagged_dropped_and_hourly_mean(tmp_path):
    report = openaq.ReadReport()
    series, _ = _reader(tmp_path, ROWS, report=report)
    assert len(series) == 1
    item = series[0]
    assert item.times == (datetime(2026, 1, 1, 8),)
    assert item.values == (pytest.approx(20.0),)
    assert (item.latitude, item.longitude) == (1.5, 2.5)
    assert report.dropped_negative == 1
    assert report.dropped_unparsed == 2
    assert report.dropped_out_of_range == 1
    assert report.dropped_other_parameter == 1
    assert report.dropped_outside_window == 1


def test_beginning_label_floors(tmp_path):
    series, _ = _reader(tmp_path, ROWS[:2], label="beginning")
    assert series[0].times == (datetime(2026, 1, 1, 7),)


def test_cache_hit_avoids_second_fetch(tmp_path):
    _, first = _reader(tmp_path, ROWS)
    assert len(first) == 4  # one real day, three missing neighbours
    series, second = _reader(tmp_path, ROWS)
    assert second == []  # present file and missing markers both cached
    assert series[0].values == (pytest.approx(20.0),)


def test_unit_conversions_against_hand_calculation():
    # RT/p at 25 C and 1013.25 hPa = 0.0244655 m3 mol-1.
    assert openaq.convert_units(0.05, "o3", "ppm") == pytest.approx(50.0)
    assert openaq.convert_units(50.0, "no2", "ppb") == 50.0
    assert openaq.convert_units(47.9982, "o3", "µg/m³") == pytest.approx(
        24.4655, rel=1e-4)
    assert openaq.convert_units(1.0, "co", "ppm") == 1.0
    # CO in ppm from ug m-3: 28.010 ug m-3 = 1 umol m-3 -> 0.0244655 ppm.
    assert openaq.convert_units(28.010, "co", "ug/m3") == pytest.approx(
        0.0244655, rel=1e-4)
    # Colder, higher pressure packs more molecules: lower mixing ratio.
    cold = openaq.convert_units(64.066, "so2", "ug/m3", temperature_k=273.15,
                                pressure_pa=101325.0)
    assert cold == pytest.approx(22.414, rel=1e-4)
    # Round trip ppb -> ug m-3 -> ppb.
    ug = 30.0 / 1e3 * 101325.0 / (openaq.GAS_CONSTANT * 298.15) \
        * openaq.MOLAR_MASS["no2"]
    assert openaq.convert_units(ug, "no2", "ug/m3") == pytest.approx(30.0)
    assert openaq.convert_units(7.0, "pm25", "ug/m3") == 7.0


def test_unknown_units_refused_by_name():
    with pytest.raises(openaq.UnknownUnitError, match="ppt"):
        openaq.convert_units(1.0, "o3", "ppt")
    with pytest.raises(openaq.UnknownUnitError, match="ppm"):
        openaq.convert_units(1.0, "pm25", "ppm")
    with pytest.raises(ValueError, match="unknown OpenAQ parameter"):
        openaq.convert_units(1.0, "xx", "ppm")


def test_gas_rows_use_ambient_state(tmp_path):
    rows = [("2026-01-01T02:00:00-06:00", "o3", "µg/m³", 47.9982)]
    series, _ = _reader(tmp_path, rows, parameters=["o3"],
                        ambient=lambda lid, hour: (273.15, 101325.0))
    assert series[0].values == (pytest.approx(22.414, rel=1e-3),)
    assert series[0].unit == "ppb"


def test_select_locations(tmp_path):
    index = tmp_path / "locations.csv"
    index.write_text("id,lat,lon\n1,10.0,20.0\n2,11.0,25.0\n3,50.0,20.0\n")
    assert openaq.select_locations((9.0, 19.0, 12.0, 26.0), index=index) == [
        "1", "2"]
    assert openaq.select_locations((9.0, 19.0, 12.0, 21.0), ids=[3],
                                   index=index) == ["3", "1"]
    with pytest.raises(ValueError, match="no locations"):
        openaq.select_locations(ids=[])
    with pytest.raises(FileNotFoundError, match="v3 API"):
        openaq.select_locations((0, 0, 1, 1), index=tmp_path / "none.csv")


def _field():
    yy, xx = np.mgrid[0:6, 0:6].astype(float)
    return 2.0 * xx + 3.0 * yy


def test_nearest_vs_bilinear_on_linear_field():
    series = [openaq.HourlySeries(
        "A", "pm25", 1.0, 1.0, (datetime(2026, 1, 1, 8),), (5.0,), "ug/m3")]
    args = (series, lambda parameter, hour: _field(),
            lambda lat, lon: (1.4, 2.6))
    near = openaq.match_to_model(*args, method="nearest")
    bil = openaq.match_to_model(*args, method="bilinear")
    assert near[0].modelled == pytest.approx(2 * 1 + 3 * 3)
    assert bil[0].modelled == pytest.approx(2 * 1.4 + 3 * 2.6)
    outside = openaq.match_to_model(
        series, lambda p, h: _field(), lambda lat, lon: (9.0, 1.0))
    assert outside == []
    with pytest.raises(ValueError, match="unknown interpolation"):
        openaq.match_to_model(series, lambda p, h: _field(),
                              lambda a, b: (1, 1), method="cubic")


def test_scores_against_hand_values():
    t0 = datetime(2026, 1, 1, 1)
    pairs = [Pair("A", "pm25", t0 + timedelta(hours=i), o, m)
             for i, (o, m) in enumerate([(10, 12), (20, 18), (30, 36)])]
    score = openaq.score_pairs(pairs)["pm25"]
    assert score.n == 3 and score.station_count == 1
    assert score.bias == pytest.approx(2.0)
    assert score.mae == pytest.approx(10 / 3)
    assert score.rmse == pytest.approx(math.sqrt(44 / 3))
    assert score.correlation == pytest.approx(240 / math.sqrt(62400))
    assert score.exceedance.hits + score.exceedance.misses == 0
    assert math.isnan(score.exceedance.hit_rate)
    assert score.record()["unit"] == "ug/m3"


def test_constant_series_correlation_is_nan():
    t0 = datetime(2026, 1, 1, 1)
    pairs = [Pair("A", "o3", t0 + timedelta(hours=i), 30.0, 31.0 + i)
             for i in range(3)]
    score = openaq.score_pairs(pairs)["o3"]
    assert math.isnan(score.correlation)
    assert score.exceedance is None


def _day(location, obs, mod, hours=24):
    t0 = datetime(2026, 1, 1, 1)
    return [Pair(location, "pm25", t0 + timedelta(hours=i), obs, mod)
            for i in range(hours)]


def test_24h_exceedance_hit_rate_and_far():
    pairs = (_day("A", 20, 10) + _day("B", 10, 20) + _day("C", 20, 20)
             + _day("D", 10, 10) + _day("E", 20, 20, hours=10))
    ex = openaq.score_pairs(pairs)["pm25"].exceedance
    assert (ex.hits, ex.misses, ex.false_alarms, ex.correct_negatives) == (
        1, 1, 1, 1)  # E has too few hours and is excluded
    assert ex.threshold == 15.0
    assert ex.hit_rate == pytest.approx(0.5)
    assert ex.false_alarm_ratio == pytest.approx(0.5)


def test_24h_days_follow_the_hour_label():
    """Eighteen hours labelled 07:00 to the next 00:00 are one full day
    under the hour-ending label, but 17 + 1 hours (no countable day)
    under hour-beginning, where 00:00 starts the next day."""
    t0 = datetime(2026, 1, 1, 7)
    pairs = [Pair("A", "pm25", t0 + timedelta(hours=i), 20.0, 20.0)
             for i in range(18)]
    assert pairs[-1].time == datetime(2026, 1, 2, 0)
    assert openaq.exceedance(pairs, 15.0).hits == 1
    assert openaq.score_pairs(pairs, label="ending")["pm25"].exceedance.hits == 1
    late = openaq.exceedance(pairs, 15.0, label="beginning")
    assert (late.hits, late.misses, late.false_alarms,
            late.correct_negatives) == (0, 0, 0, 0)
    with pytest.raises(ValueError, match="label"):
        openaq.exceedance(pairs, 15.0, label="middle")


def test_threshold_is_configurable_per_parameter():
    pairs = _day("A", 20, 10)
    ex = openaq.score_pairs(pairs, thresholds={"pm25": 5.0})["pm25"].exceedance
    assert ex.hits == 1 and ex.hit_rate == 1.0
    assert openaq.score_pairs(pairs, thresholds={})["pm25"].exceedance is None


@pytest.mark.skipif(
    not (os.environ.get(openaq.NETWORK_ENV)
         and os.environ.get("WOOF_OPENAQ_TEST_LOCATION")),
    reason=f"opt-in: set {openaq.NETWORK_ENV}=1 and "
           "WOOF_OPENAQ_TEST_LOCATION=<id>:<yyyymmdd>")
def test_live_archive_header(tmp_path):
    lid, day = os.environ["WOOF_OPENAQ_TEST_LOCATION"].split(":")
    when = datetime.strptime(day, "%Y%m%d").date()
    payload = openaq._fetch_cached(
        openaq.archive_key(lid, when), openaq.http_fetch, tmp_path,
        remember_missing=False)
    assert payload is not None
    rows = openaq.parse_day_file(payload)
    assert {"location_id", "datetime", "lat", "lon", "parameter", "units",
            "value"} <= set(rows[0])
