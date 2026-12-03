"""PurpleAir reader, A/B screen, EPA correction, scoring (synthetic only)."""

from __future__ import annotations

import os
from datetime import datetime, timezone

import numpy as np
import pytest

from woof.verify.obs import purpleair
from woof.verify.obs.openaq import Pair

FIELDS = ["time_stamp", *purpleair.HISTORY_FIELDS]
POS = {"11": (1.5, 2.5)}


def _ts(*args):
    return int(datetime(*args, tzinfo=timezone.utc).timestamp())


def _fetcher(rows, log=None):
    def fetch(path, params):
        if log is not None:
            log.append((path, dict(params)))
        if not path.endswith("/history"):
            raise AssertionError(path)
        return {"fields": FIELDS, "data": rows}
    return fetch


def _read(tmp_path, rows, **kwargs):
    return purpleair.read_hourly(
        POS, datetime(2026, 1, 1, 8), datetime(2026, 1, 1, 12),
        fetcher=_fetcher(rows), cache=tmp_path, **kwargs)


def test_correction_arithmetic_hand_values():
    # 0.524*100 - 0.0862*50 + 5.75 = 52.4 - 4.31 + 5.75
    assert purpleair.correct_pm25(100.0, 50.0, "epa2021") == pytest.approx(
        53.84)
    # 0.52*100 - 0.086*50 + 5.75 = 52 - 4.3 + 5.75
    assert purpleair.correct_pm25(100.0, 50.0) == pytest.approx(53.45)
    # at the break the low branch still applies: 0.52*343 - 0.086*0 + 5.75
    assert purpleair.correct_pm25(343.0, 0.0) == pytest.approx(184.11)
    # 0.46*400 + 3.93e-4*160000 + 2.97 = 184 + 62.88 + 2.97
    assert purpleair.correct_pm25(400.0, 80.0) == pytest.approx(249.85)
    assert purpleair.correct_pm25(12.5, 99.0, "none") == 12.5
    with pytest.raises(ValueError):
        purpleair.correct_pm25(1.0, 1.0, "nope")


@pytest.mark.parametrize("a,b,ok", [
    (10.0, 14.0, True),     # < 5 absolute
    (10.0, 15.0, True),     # 5 abs (not < 5) but 40 % < 61 %
    (3.0, 9.0, False),      # 6 abs, 100 % -> both exceeded: drop
    (100.0, 110.0, True),   # 10 abs but 9.5 %
    (0.0, 0.0, True),
    (0.0, 8.0, False),      # 200 %
])
def test_ab_screen(a, b, ok):
    assert purpleair.ab_agree(a, b) is ok


ROWS = [
    # period starts 08:00Z and 09:00Z -> hour-ending labels 09 and 10
    [_ts(2026, 1, 1, 8), 20.0, 22.0, 50.0, 10.0],
    [_ts(2026, 1, 1, 9), 40.0, 40.0, 0.0, 10.0],
    [_ts(2026, 1, 1, 10), 3.0, 30.0, 40.0, 10.0],     # A/B disagree
    [_ts(2026, 1, 1, 11), None, 30.0, 40.0, 10.0],    # missing channel
    [_ts(2026, 1, 1, 12), 5.0, 5.0, 40.0, 10.0],      # 13Z, past the window
    [_ts(2026, 1, 1, 7), -1.0, 5.0, 40.0, 10.0],      # negative
]


def test_hourly_labels_screens_and_correction(tmp_path):
    report = purpleair.ReadReport()
    series = _read(tmp_path, ROWS, report=report, correction="epa2021")
    assert len(series) == 1
    item = series[0]
    assert (item.location_id, item.parameter) == ("11", "pm25")
    assert (item.latitude, item.longitude) == (1.5, 2.5)
    assert item.unit == "ug/m3"
    assert item.times == (datetime(2026, 1, 1, 9), datetime(2026, 1, 1, 10))
    assert item.values[0] == pytest.approx(0.524 * 21.0 - 0.0862 * 50 + 5.75)
    assert item.values[1] == pytest.approx(0.524 * 40.0 + 5.75)
    assert report.dropped_ab_disagree == 1
    assert report.dropped_missing == 1
    assert report.dropped_negative == 1
    assert report.dropped_outside_window == 1


def test_beginning_label_and_stamp_end(tmp_path):
    rows = [[_ts(2026, 1, 1, 9), 10.0, 10.0, 0.0, 0.0]]
    first = _read(tmp_path, rows, correction="none", label="beginning")
    assert first[0].times == (datetime(2026, 1, 1, 9),)
    other = _read(tmp_path / "b", rows, correction="none", stamp="end")
    assert other[0].times == (datetime(2026, 1, 1, 9),)
    assert other[0].values == (10.0,)


def test_ten_minute_rows_average_into_the_hour(tmp_path):
    rows = [[_ts(2026, 1, 1, 8, m), 10.0 + m, 10.0 + m, 0.0, 0.0]
            for m in (0, 10, 20)]
    series = _read(tmp_path, rows, correction="none", average_minutes=10)
    assert series[0].times == (datetime(2026, 1, 1, 9),)
    assert series[0].values == (pytest.approx(20.0 - 10.0 + 10.0),)


def test_negative_corrected_clipped_and_counted(tmp_path):
    rows = [[_ts(2026, 1, 1, 8), 1.0, 1.0, 100.0, 0.0]]
    report = purpleair.ReadReport()
    series = _read(tmp_path, rows, report=report, correction="epa2021")
    assert series[0].values == (0.0,)
    assert report.clipped_negative_corrected == 1


def test_bad_humidity_dropped_only_when_correcting(tmp_path):
    rows = [[_ts(2026, 1, 1, 8), 10.0, 10.0, 140.0, 0.0]]
    assert _read(tmp_path, rows) == []
    raw = _read(tmp_path / "raw", rows, correction="none")
    assert raw[0].values == (10.0,)


def test_cache_avoids_second_fetch_and_holds_no_key(tmp_path, monkeypatch):
    monkeypatch.setenv(purpleair.KEY_ENV, "SECRET-KEY-VALUE")
    log = []
    kwargs = dict(fetcher=_fetcher(ROWS, log), cache=tmp_path)
    args = (POS, datetime(2020, 1, 1, 8), datetime(2020, 1, 1, 12))
    purpleair.read_hourly(*args, **kwargs)
    n = len(log)
    purpleair.read_hourly(*args, **kwargs)
    assert n == 1 and len(log) == n
    assert log[0][0] == "sensors/11/history"
    assert log[0][1]["fields"] == ",".join(purpleair.HISTORY_FIELDS)
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert "SECRET-KEY-VALUE" not in path.read_text()


def test_chunks_long_windows(tmp_path):
    log = []
    purpleair.read_hourly(
        POS, datetime(2020, 1, 1), datetime(2020, 1, 31),
        fetcher=_fetcher([], log), cache=tmp_path)
    assert len(log) == 3
    spans = [int(p["end_timestamp"]) - int(p["start_timestamp"])
             for _, p in log]
    assert max(spans) <= 14 * 86400


def test_missing_key_refuses_naming_both_places(tmp_path, monkeypatch):
    monkeypatch.delenv(purpleair.KEY_ENV, raising=False)
    monkeypatch.setenv(purpleair.KEY_FILE_ENV, str(tmp_path / "none.key"))
    with pytest.raises(purpleair.MissingKeyError) as info:
        purpleair.read_hourly(POS, datetime(2026, 1, 1), datetime(2026, 1, 2),
                              cache=tmp_path)
    assert purpleair.KEY_ENV in str(info.value)
    assert str(tmp_path / "none.key") in str(info.value)


def test_key_sources(tmp_path, monkeypatch):
    path = tmp_path / "k"
    path.write_text("filekey\nsecond\n")
    monkeypatch.setenv(purpleair.KEY_FILE_ENV, str(path))
    monkeypatch.delenv(purpleair.KEY_ENV, raising=False)
    assert purpleair.read_key() == "filekey"
    monkeypatch.setenv(purpleair.KEY_ENV, "envkey")
    assert purpleair.read_key() == "envkey"


def test_http_fetch_needs_network_opt_in(monkeypatch):
    monkeypatch.delenv(purpleair.NETWORK_ENV, raising=False)
    monkeypatch.setenv(purpleair.KEY_ENV, "k")
    with pytest.raises(RuntimeError, match=purpleair.NETWORK_ENV):
        purpleair.http_fetch("sensors/1", {})


def test_cache_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(purpleair.CACHE_ENV, str(tmp_path / "c"))
    assert purpleair.cache_dir() == tmp_path / "c"


def test_select_sensors_bbox_and_ids(tmp_path):
    log = []

    def fetch(path, params):
        log.append((path, dict(params)))
        if path == "sensors":
            return {"fields": ["sensor_index", "latitude", "longitude"],
                    "data": [[11, 1.5, 2.5], [12, 1.6, None]]}
        return {"sensor": {"sensor_index": 13, "latitude": 3.5,
                           "longitude": 4.5}}

    found = purpleair.select_sensors(
        (1.0, 2.0, 2.0, 3.0), ids=[13], fetcher=fetch, cache=tmp_path)
    assert found == {"11": (1.5, 2.5), "13": (3.5, 4.5)}
    params = log[0][1]
    assert (params["nwlat"], params["nwlng"]) == ("2.0", "2.0")
    assert (params["selat"], params["selng"]) == ("1.0", "3.0")
    assert params["location_type"] == "0"
    with pytest.raises(ValueError):
        purpleair.select_sensors(fetcher=fetch, cache=tmp_path)


def test_ids_look_up_positions(tmp_path):
    def fetch(path, params):
        if path == "sensors/11":
            return {"sensor": {"latitude": 1.5, "longitude": 2.5}}
        return {"fields": FIELDS, "data": [
            [_ts(2026, 1, 1, 8), 10.0, 10.0, 0.0, 0.0]]}

    series = purpleair.read_hourly(
        ["11"], datetime(2026, 1, 1, 8), datetime(2026, 1, 1, 12),
        correction="none", fetcher=fetch, cache=tmp_path)
    assert (series[0].latitude, series[0].longitude) == (1.5, 2.5)


def test_scores_use_the_openaq_scorer_on_the_seam_variable(tmp_path):
    rows = [[_ts(2026, 1, 1, 8), 10.0, 10.0, 0.0, 0.0],
            [_ts(2026, 1, 1, 9), 20.0, 20.0, 0.0, 0.0]]
    series = _read(tmp_path, rows, correction="none")
    assert purpleair.SEAM_VARIABLE == "pm25_mass_concentration"
    grid = np.full((3, 3), 15.0)
    pairs = purpleair.match_to_model(
        series, lambda parameter, hour: grid, lambda lat, lon: (1.0, 1.0))
    assert all(isinstance(p, Pair) for p in pairs)
    score = purpleair.score_pairs(pairs)["pm25"]
    assert score.n == 2
    assert score.bias == pytest.approx(0.0)
    assert score.mae == pytest.approx(5.0)


@pytest.mark.skipif(
    not (os.environ.get(purpleair.NETWORK_ENV)
         and (os.environ.get(purpleair.KEY_ENV)
              or purpleair.key_file_path().is_file())),
    reason=f"opt-in: set {purpleair.NETWORK_ENV}=1 and a PurpleAir read key")
def test_live_key_is_accepted():
    payload = purpleair.http_fetch("keys", {})
    assert payload is not None
