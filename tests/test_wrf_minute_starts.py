"""Minute-resolution starts on the WRF (mapped) route.

An Earth-2 analysis (earth2-aida) is made at any minute; the boundary source
(GFS) is not.  A run starting at 07:40 fetches its analysis at 07:40 and has its
boundary series retimed onto 07:40 + k * step, each time a linear blend of the
two source times bracketing it: WRF's real.exe reads met_em at exactly
start + k * interval_seconds.  A whole-hour start is untouched.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json

import numpy as np
import pytest

import woof.mapped_direct as mapped_direct
from woof.ingest.grib import Era5Snapshot
from woof.initial_source import initial_fetch_request


_T0 = datetime(2026, 11, 5, 6)
_START = datetime(2026, 11, 5, 7, 40)
_HOUR = 3600


def _table(**changes):
    return {"source": "gfs-pressure", "cycle": "2026-11-05T06",
            "forecast_start_hour": 1, "hours": 13,
            "initial_source": "earth2-aida"} | changes


# -- the initial analysis is fetched at the start's minute ------------------

def test_initial_fetch_request_keeps_the_minute():
    assert initial_fetch_request(_table(), start_time=_START) == {
        "source": "earth2-aida", "cycle": "2026-11-05T07:40", "hours": 0,
        "as_posted": False}
    # Lead 0 from the 06 cycle: still at or before the start.
    assert initial_fetch_request(_table(forecast_start_hour=0),
                                 start_time=_START)["cycle"] == "2026-11-05T07:40"


def test_initial_fetch_request_on_the_hour_is_unchanged():
    expected = {"source": "earth2-aida", "cycle": "2026-11-05T07", "hours": 0,
                "as_posted": False}
    assert initial_fetch_request(_table()) == expected
    assert initial_fetch_request(_table(), start_time=datetime(2026, 11, 5, 7)) == expected


@pytest.mark.parametrize("changes, start, words", [
    ({"initial_source": "gfs-pressure"}, _START, "only the Earth-2 analysis sources"),
    ({"forecast_start_hour": 2}, _START, "before the boundary window's first lead"),
    ({}, _START.replace(second=30), "not a whole minute"),
])
def test_initial_fetch_request_refusals(changes, start, words):
    with pytest.raises(ValueError, match=words):
        initial_fetch_request(_table(**changes), start_time=start)


# -- the retimed boundary series --------------------------------------------

def _snapshot(hour, *, extra=None):
    """A tiny regular snapshot whose temperature is a known function of time."""
    valid = _T0 + timedelta(hours=hour)
    levels = np.array([1000.0, 500.0])
    lat = np.array([40.0, 41.0])
    lon = np.array([-100.0, -99.0])
    base = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
    fields = {
        "T": 280.0 + base + 10.0 * hour,
        "PRES": np.broadcast_to(levels[:, None, None] * 100.0, (2, 2, 2)).copy(),
        "PSFC": np.full((2, 2), 100000.0 - 100.0 * hour),
        "SOURCE_OROGRAPHY": np.array([[0.1, 0.2], [0.3, 0.7]]),
        "LANDSEA": np.array([[1.0, 0.0], [1.0, 1.0]]),
    }
    fields.update(extra or {})
    return Era5Snapshot(valid_time=valid, levels_hpa=levels, latitude=lat,
                        longitude=lon, fields=fields)


def _series(hours=range(0, 6), **kwargs):
    return tuple(_snapshot(hour, **kwargs) for hour in hours)


def _series_at(first, count, step_hours=1):
    """Snapshots at ``first + k * step`` whose T is the hours since _T0."""
    out = []
    for k in range(count):
        valid = first + timedelta(hours=k * step_hours)
        hours = (valid - _T0) / timedelta(hours=1)
        base = _snapshot(0)
        fields = dict(base.fields)
        fields["T"] = 280.0 + np.arange(8, dtype=np.float64).reshape(2, 2, 2) + 10.0 * hours
        out.append(Era5Snapshot(valid_time=valid, levels_hpa=base.levels_hpa,
                                latitude=base.latitude, longitude=base.longitude,
                                fields=fields))
    return tuple(out)


class _Packing:
    """A tuple-backed sequence with the lazy sequence's pack_uncached."""

    def __init__(self, snapshots):
        self._snapshots = tuple(snapshots)
        self.packed = []

    def __len__(self):
        return len(self._snapshots)

    def __getitem__(self, index):
        return self._snapshots[index]

    @property
    def valid_times(self):
        return tuple(s.valid_time for s in self._snapshots)

    def pack_uncached(self, index):
        self.packed.append(index)
        return self._snapshots[index]


def test_retimed_series_times_weights_and_blended_values():
    source = _series()                     # 06, 07, ..., 11
    retimed = mapped_direct._retimed_to_start(
        source, _START, 2 * _HOUR, separate_initial=True)
    assert isinstance(retimed, mapped_direct._RetimedSnapshots)
    # start + k * step through the end (09:40); the step stays the source's.
    assert retimed.valid_times == (_START, _START + timedelta(hours=1),
                                   _START + timedelta(hours=2))
    assert retimed.step_seconds == _HOUR
    assert retimed.weight == pytest.approx(40 / 60)
    assert [retimed.bracket(k) for k in range(3)] == [(1, 2), (2, 3), (3, 4)]
    for k in range(3):
        snapshot = retimed[k]
        assert type(snapshot) is Era5Snapshot
        assert snapshot.valid_time == _START + timedelta(hours=k)
        hours = 1 + k + 40 / 60
        np.testing.assert_allclose(
            snapshot.fields["T"], 280.0 + np.arange(8).reshape(2, 2, 2) + 10.0 * hours)
        np.testing.assert_allclose(snapshot.fields["PSFC"], 100000.0 - 100.0 * hours)
        # Fields the bracketing times share stay bit for bit.
        assert np.array_equal(snapshot.fields["LANDSEA"], source[0].fields["LANDSEA"])
        assert np.array_equal(snapshot.fields["SOURCE_OROGRAPHY"],
                              source[0].fields["SOURCE_OROGRAPHY"])
        uncached = _Packing(source)
        packed = mapped_direct._retimed_to_start(
            uncached, _START, 2 * _HOUR, separate_initial=True).pack_uncached(k)
        assert all(np.array_equal(packed.fields[name], snapshot.fields[name])
                   for name in snapshot.fields)
    # A wrapped sequence without pack_uncached gives none: concurrent builds
    # then take the locked indexed read.
    assert retimed.pack_uncached is None
    # The run window then keeps every retimed time and the checks after it pass.
    windowed = mapped_direct._within_run_window(retimed, _START, 2 * _HOUR)
    assert windowed is retimed
    assert mapped_direct._forcing_valid_times(windowed)[0] == _START
    assert retimed.receipt()["times"][0] == _START.isoformat()
    # The column top is read without packing a blend.
    assert np.min(retimed.source_pressure_hpa(0)) == 500.0


def test_a_run_not_a_whole_number_of_steps_still_reaches_its_end():
    retimed = mapped_direct._retimed_to_start(
        _series(), datetime(2026, 11, 5, 7, 10), int(1.5 * _HOUR), separate_initial=True)
    assert retimed.valid_times[-1] >= datetime(2026, 11, 5, 8, 40)
    assert len(retimed) == 3


def test_a_source_short_of_the_end_leaves_the_coverage_refusal_to_prep():
    retimed = mapped_direct._retimed_to_start(
        _series(range(0, 3)), _START, 3 * _HOUR, separate_initial=True)
    # Source 06, 07, 08: only 07:40 is bracketed; the preparation's own
    # "at least two forcing times" / coverage checks refuse the short window.
    assert retimed.valid_times == (_START,)


@pytest.mark.parametrize("name", ["APCP", "RAINNC", "tp"])
def test_accumulated_fields_are_refused(name):
    source = _series(extra={name: np.ones((2, 2))})
    retimed = mapped_direct._retimed_to_start(source, _START, _HOUR, separate_initial=True)
    with pytest.raises(ValueError, match="accumulated field"):
        retimed[0]


def test_a_changed_field_inventory_is_refused():
    source = (_snapshot(1), _snapshot(2, extra={"SNOW": np.zeros((2, 2))}), _snapshot(3))
    retimed = mapped_direct._retimed_to_start(source, _START, _HOUR, separate_initial=True)
    with pytest.raises(ValueError, match="field inventory"):
        retimed[0]


# -- whole-hour starts are left alone ----------------------------------------

@pytest.mark.parametrize("start", [datetime(2026, 11, 5, 7), _T0, _T0 - timedelta(hours=1)])
def test_on_clock_or_early_start_returns_the_series_itself(start):
    source = _series()
    assert mapped_direct._retimed_to_start(
        source, start, _HOUR, separate_initial=False, as_posted=True) is source


def test_within_run_window_is_unchanged_for_a_whole_hour_start():
    source = _series()
    kept = mapped_direct._within_run_window(source, datetime(2026, 11, 5, 7), _HOUR)
    assert [s.valid_time.hour for s in kept] == [7, 8]


# -- refusals ----------------------------------------------------------------

def test_minute_start_without_a_separate_analysis_is_refused():
    with pytest.raises(ValueError, match=r"initial_source"):
        mapped_direct._retimed_to_start(_series(), _START, _HOUR, separate_initial=False)


def test_minute_start_as_posted_is_refused_by_name():
    with pytest.raises(ValueError, match="--whole-cycle"):
        mapped_direct._retimed_to_start(
            _series(), _START, _HOUR, separate_initial=True, as_posted=True)


def test_uneven_source_spacing_is_refused():
    source = tuple(_snapshot(hour) for hour in (0, 1, 2, 5))
    with pytest.raises(ValueError, match="one source spacing"):
        mapped_direct._retimed_to_start(source, _START, 3 * _HOUR, separate_initial=True)


def test_a_minute_source_started_on_its_own_clock_as_posted_is_not_refused(
        monkeypatch, tmp_path):
    """A source whose own times include the minute start (an Earth-2 forecast
    from a 07:40 analysis) is not retimed, so its as-posted route stays open:
    the preparation reaches the posted source instead of refusing the minute."""
    from tests.test_mapped_direct import _install_prepare_fakes

    source = _series_at(_START, 3)
    assert mapped_direct._retimed_to_start(
        source, _START, _HOUR, separate_initial=False, as_posted=True) is source

    args, _calls, expected = _install_prepare_fakes(
        monkeypatch, tmp_path, domain_count=1, backend="cpu")
    expected.exp.start_time = expected.exp.start_time + timedelta(minutes=40)
    args["as_posted"] = tmp_path / "posting"
    # As posted, the manifest is written at the seal (no digest beforehand).
    args["input_manifest_sha256"] = None

    class Reached(Exception):
        pass

    def posted(*_args, **_kwargs):
        raise Reached

    monkeypatch.setattr(mapped_direct, "_PostedMappedSource", posted)
    with pytest.raises(Reached):
        mapped_direct.prepare_mapped_wrf(**args)


def test_the_preparation_refuses_a_minute_start_without_an_analysis(monkeypatch, tmp_path):
    from tests.test_mapped_direct import _install_prepare_fakes

    args, _calls, expected = _install_prepare_fakes(
        monkeypatch, tmp_path, domain_count=1, backend="cpu")
    expected.exp.start_time = expected.exp.start_time + timedelta(minutes=40)
    with pytest.raises(ValueError, match="separate analysis made at that minute"):
        mapped_direct.prepare_mapped_wrf(**args)


def test_the_preparation_retimes_beside_a_separate_analysis(monkeypatch, tmp_path):
    """End to end through prepare_mapped_wrf: the analysis is the start, the
    boundary series is the blend at 00:40 and 01:40, the receipt says so."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    import woof.initial_source as initial_source
    from tests.test_mapped_direct import _install_prepare_fakes

    args, calls, expected = _install_prepare_fakes(
        monkeypatch, tmp_path, domain_count=1, backend="cpu")
    start = expected.exp.start_time
    expected.exp.start_time = start + timedelta(minutes=40)
    levels = np.array([1000.0, 500.0, 100.0])
    source = tuple(Era5Snapshot(
        valid_time=start + timedelta(hours=hour), levels_hpa=levels,
        latitude=np.array([0.0, 1.0]), longitude=np.array([0.0, 1.0]),
        fields={"SOURCE_OROGRAPHY": np.zeros((2, 2)),
                "PRES": np.full((3, 2, 2), 1.0 + hour)}) for hour in range(3))
    expected.bundle.regular_snapshots = lambda: source
    seen = []

    def interpolate(snapshot, _grid, **_kwargs):
        seen.append(snapshot)
        offset = (snapshot.valid_time - expected.exp.start_time) // timedelta(hours=1)
        return expected.mets[offset]

    monkeypatch.setattr(mapped_direct, "interpolate_era5_to_lambert", interpolate)
    args["initial_inputs"] = tmp_path / "initial.json"
    monkeypatch.setattr(initial_source, "read_initial_inputs", lambda _: {})
    analysis_snapshot = SimpleNamespace(
        valid_time=expected.exp.start_time, levels_hpa=levels,
        fields=dict(expected.snapshots[0].fields))

    @contextmanager
    def analysis(*_, **kwargs):
        assert kwargs["valid_time"] == expected.exp.start_time
        yield initial_source.InitialAnalysis(
            analysis_snapshot, expected.mapping, expected.bundle.soil_layer_contract,
            {"source": "earth2-aida"}, {"request.json": b"analysis"})

    monkeypatch.setattr(initial_source, "decode_initial_analysis", analysis)
    proof = mapped_direct.prepare_mapped_wrf(**args)
    retimed = [s for s in seen if s is not analysis_snapshot]
    assert [s.valid_time for s in retimed] == [
        expected.exp.start_time, expected.exp.start_time + timedelta(hours=1)]
    np.testing.assert_allclose(retimed[0].fields["PRES"], 1.0 + 40 / 60)
    np.testing.assert_allclose(retimed[1].fields["PRES"], 2.0 + 40 / 60)
    assert analysis_snapshot in seen
    assert calls["frames"]["replaced"][0][0] == 0
    assert proof["forcing_times"] == [value.isoformat() for value in (
        expected.exp.start_time, expected.exp.start_time + timedelta(hours=1))]
    retime = proof["initial_source"]["boundary_retime"]
    assert retime["start"] == expected.exp.start_time.isoformat()
    assert retime["weight_on_later"] == pytest.approx(40 / 60)
    assert retime["step_seconds"] == _HOUR


def test_initial_evidence_accepts_only_a_retiming_that_starts_at_the_analysis():
    from woof.initial_source import validate_initial_evidence

    receipt = {"schema": initial_fetch_request.__globals__["RECEIPT_SCHEMA"],
               "source": "earth2-aida", "valid_time": _START.isoformat(),
               "evidence": {}, "aerosol_source": "initial-analysis",
               "boundary_retime": {"start": "2026-11-05T07:00:00", "times": [],
                                   "weight_on_later": 0.5}}
    with pytest.raises(ValueError, match="boundary retiming must start"):
        validate_initial_evidence("/nonexistent", receipt, valid_time=_START.isoformat())
    receipt["boundary_retime"] = {"start": _START.isoformat(), "times": [_START.isoformat()],
                                  "weight_on_later": "two thirds"}
    with pytest.raises(ValueError, match="boundary retiming must start"):
        validate_initial_evidence("/nonexistent", receipt, valid_time=_START.isoformat())


# -- woof go plans the WRF minute config ---------------------------------------

def _wrf_minute_config(tmp_path):
    """`woof domain`'s GFS 0.25 (gfs-pressure, 3-hourly) config from the 06Z cycle,
    started at 07:40 from the AIDA analysis: the boundary window 06..12Z covers 07:40..10:40."""
    import re
    from woof.cli import main

    config = tmp_path / "wrf minute.toml"
    assert main(["domain", "--point=39,-98", "--card", "16gb", "--ladder", "12",
                 "--source", "gfs-pressure", "--cycle", "2026-11-05T06",
                 "--hours", "6", "--out", str(config)]) == 0
    text = config.read_text(encoding="utf-8")
    text = text.replace("start_time = 2026-11-05T06:00:00", "start_time = 2026-11-05T07:40:00", 1)
    text = re.sub(r"(?m)^run_seconds = .*$", "run_seconds = 10800.0", text, count=1)
    text = text.replace('[fetch]\n', '[fetch]\ninitial_source = "earth2-aida"\n', 1)
    assert "07:40:00" in text and 'initial_source = "earth2-aida"' in text
    config.write_text(text, encoding="utf-8")
    return config


def test_woof_go_dry_run_plans_a_wrf_minute_start(tmp_path, capsys):
    from _staged_geog import staged_geog_tree
    from woof.cli import main

    config = _wrf_minute_config(tmp_path)
    geog = staged_geog_tree(tmp_path / "geog" / "WPS_GEOG")
    capsys.readouterr()
    rc = main(["go", str(config), "--dry-run", "--geog-root", str(geog),
               "--outdir", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert rc == 0, captured.out + captured.err
    assert "starts at a minute" not in captured.err
    assert "forecast_start_hour starts at" not in captured.err


def test_run_plan_resolves_the_wrf_minute_config_and_its_analysis_request(tmp_path):
    import tomllib
    from woof import runplan
    from woof.go_cli import checked_config_fetch_cycle

    config = _wrf_minute_config(tmp_path)
    raw = tomllib.loads(config.read_text(encoding="utf-8"))
    assert checked_config_fetch_cycle(raw["fetch"], start_time=raw["experiment"]["start_time"]) \
        == datetime(2026, 11, 5, 6)
    assert initial_fetch_request(raw["fetch"], start_time=raw["experiment"]["start_time"])["cycle"] \
        == "2026-11-05T07:40"
    plan = runplan.build_plan({"schema": runplan.PLAN_SCHEMA, "name": "minute",
        "route": "prepared", "config": {"path": str(config)},
        "output_root": str(tmp_path / "run")},
        source="test", base_dir=tmp_path, sha256="0" * 64)
    # Resolution reads the config through checked_config_fetch_cycle (runplan.resolve_plan).
    _resolution, exp, _data = runplan.resolve_plan(plan, require_inputs=False)
    assert exp.start_time == _START


def test_woof_go_dry_run_still_refuses_a_start_off_the_minute(tmp_path, capsys):
    """Negative control: the same config at 07:40:30 is refused at planning."""
    from _staged_geog import staged_geog_tree
    from woof.cli import main

    config = _wrf_minute_config(tmp_path)
    config.write_text(config.read_text(encoding="utf-8").replace(
        "2026-11-05T07:40:00", "2026-11-05T07:40:30"), encoding="utf-8")
    geog = staged_geog_tree(tmp_path / "geog" / "WPS_GEOG")
    capsys.readouterr()
    rc = main(["go", str(config), "--dry-run", "--geog-root", str(geog),
               "--outdir", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert rc == 2, captured.out + captured.err
    assert "forecast_start_hour starts at" in captured.err


# -- review follow-ups: dtypes, fills, names, clocks ----------------------------

def _blend_field(low, high, weight=0.25, name="X"):
    return mapped_direct._blend_field(name, low, high, weight, _T0, _T0 + timedelta(hours=1))


@pytest.mark.parametrize("dtype", [np.bool_, np.int32, np.uint8])
def test_a_non_floating_field_is_taken_when_equal_and_refused_when_not(dtype):
    same = np.array([[1, 0], [0, 1]], dtype=dtype)
    kept = _blend_field(same, same.copy())
    assert kept.dtype == dtype and np.array_equal(kept, same)
    with pytest.raises(ValueError, match=f"X is a {np.dtype(dtype)} field"):
        _blend_field(same, np.array([[1, 1], [0, 1]], dtype=dtype))


def test_bit_identical_floating_sides_are_taken_as_they_are():
    values = np.array([1.0, np.nan, 9.999e20, -0.0])
    assert _blend_field(values, values.copy()) is values


@pytest.mark.parametrize("fill", [np.nan, 9.999e20, -9.999e20, np.inf])
def test_missing_cells_must_match_and_keep_the_earlier_word(fill):
    low = np.array([1.0, fill, 3.0])
    high = np.array([5.0, fill, 7.0])
    blended = _blend_field(low, high)
    np.testing.assert_allclose(blended[[0, 2]], [2.0, 4.0])
    assert np.array_equal(blended[1:2], low[1:2], equal_nan=True)
    with pytest.raises(ValueError, match="missing values .* different cells"):
        _blend_field(low, np.array([5.0, 6.0, fill]))


def test_a_changed_dtype_is_refused():
    with pytest.raises(ValueError, match="shape or dtype"):
        _blend_field(np.zeros(2, np.float32), np.ones(2, np.float64))


def test_every_regular_snapshot_name_is_instantaneous():
    """Every field the mapped snapshot ABI packs is state at its valid time, so
    each is blended linearly; none is on the accumulated list (refused)."""
    from woof.ingest.analyzed_numbers import CANONICAL_NUMBER_FIELDS
    from woof.mapped_source import (
        REGULAR_SNAPSHOT_LEGACY_NAMES, VERTICAL_VELOCITY_LEGACY_NAMES)
    names = (set(REGULAR_SNAPSHOT_LEGACY_NAMES.values())
             | set(CANONICAL_NUMBER_FIELDS.values())
             | {legacy for legacy, _units in VERTICAL_VELOCITY_LEGACY_NAMES.values()})
    accumulated = {name for name in names if mapped_direct._accumulated_field(name)}
    assert accumulated == set(), accumulated
    # and the list does catch the totals a source could carry
    assert all(mapped_direct._accumulated_field(name)
               for name in ("APCP", "RAINC", "RAINNC", "tp", "ssrd"))


@pytest.mark.parametrize("start", [datetime(2026, 11, 5, 5, 40), datetime(2026, 11, 5, 12, 40)])
def test_a_minute_start_outside_the_source_window_is_refused(start):
    with pytest.raises(ValueError, match="outside the source's window"):
        mapped_direct._retimed_to_start(_series(), start, _HOUR, separate_initial=True)


def test_a_three_hourly_source_retimes_on_its_own_step():
    source = _series_at(_T0, 4, step_hours=3)          # 06, 09, 12, 15
    retimed = mapped_direct._retimed_to_start(source, _START, 3 * _HOUR, separate_initial=True)
    assert retimed.step_seconds == 3 * _HOUR
    assert retimed.valid_times == (_START, _START + timedelta(hours=3))
    assert retimed.weight == pytest.approx(100 / 180)
    for k, value in enumerate(retimed.valid_times):
        hours = (value - _T0) / timedelta(hours=1)
        np.testing.assert_allclose(
            retimed[k].fields["T"], 280.0 + np.arange(8).reshape(2, 2, 2) + 10.0 * hours)


def test_a_retimed_series_crosses_midnight():
    first = datetime(2026, 11, 5, 22)
    source = _series_at(first, 4)                      # 22, 23, 00, 01
    start = datetime(2026, 11, 5, 23, 30)
    retimed = mapped_direct._retimed_to_start(source, start, _HOUR, separate_initial=True)
    assert retimed.valid_times == (start, datetime(2026, 11, 6, 0, 30))
    hours = (datetime(2026, 11, 6, 0, 30) - _T0) / timedelta(hours=1)
    np.testing.assert_allclose(
        retimed[1].fields["T"], 280.0 + np.arange(8).reshape(2, 2, 2) + 10.0 * hours)


def test_a_whole_hour_preparation_hands_the_same_series_on(monkeypatch, tmp_path):
    """The whole-hour route never wraps: _retimed_to_start returns the very
    sequence the window and the builds then read."""
    from tests.test_mapped_direct import _install_prepare_fakes

    args, _calls, expected = _install_prepare_fakes(
        monkeypatch, tmp_path, domain_count=1, backend="cpu")
    seen = []
    original = mapped_direct._retimed_to_start

    def recording(snapshots, *positional, **keywords):
        result = original(snapshots, *positional, **keywords)
        seen.append((snapshots, result))
        return result

    monkeypatch.setattr(mapped_direct, "_retimed_to_start", recording)
    proof = mapped_direct.prepare_mapped_wrf(**args)
    assert len(seen) == 1 and seen[0][1] is seen[0][0]
    assert "boundary_retime" not in json.dumps(proof, default=str)
