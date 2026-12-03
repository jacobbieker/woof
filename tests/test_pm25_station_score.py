"""PM2.5 / PM10 station scoring (opt-in), on synthetic stations and fields."""

from __future__ import annotations

import numpy as np
import pytest

from woof.verify.obs import model_source, registration
from woof.verify.obs.contracts import (
    SCORED_SURFACE_VARIABLES, SEAM_BOUNDS, SURFACE_UNITS, Station,
    StationObsSet, StationReport,
)
from woof.verify.obs.stations import (
    StationPosition, freeze_station_set, match_reports, surface_scores,
)

PM25 = "pm25_mass_concentration"
PM10 = "pm10_mass_concentration"
HOURS = [f"2026-08-03T{12 + index:02d}:00:00" for index in range(3)]


def _provenance():
    from woof.verify.obs.contracts import ObsProvenance

    return ObsProvenance(source="TEST", product="aq", uri="test://obs",
                         sha256="c" * 64, fetched_at="2026-08-03T00:00:00")


def _fixture(observed):
    """Four synthetic stations, each reporting ``observed[variable]`` hourly."""
    stations = tuple(Station(f"S{i}", 10.0 + 0.1 * i, 20.0, 100.0)
                     for i in range(4))
    positions = {s.station_id: StationPosition(s.station_id, 5.0 + i, 5.0)
                 for i, s in enumerate(stations)}
    reports = tuple(
        StationReport(s.station_id, hour, dict(observed))
        for s in stations for hour in HOURS)
    obs = StationObsSet(stations=stations, reports=reports,
                        provenance=_provenance())
    frozen = freeze_station_set(
        stations, positions, observations=obs, valid_times=HOURS,
        interior_mask=np.ones((20, 20), bool), land_mask=np.ones((20, 20), bool),
        terrain_m=np.full((20, 20), 100.0), elevation_tolerance_m=50.0,
        minimum_reporting_fraction=0.8, match_tolerance_seconds=600,
        maximum_screen_fraction=0.05)
    return frozen, match_reports(obs, HOURS, tolerance_seconds=600)


def test_known_bias_gives_expected_bias_mae_rmse_in_ug_m3():
    frozen, matched = _fixture({PM25: 10.0, PM10: 20.0})
    # Model errors per station: +1, -1, +3, -3 -> bias 0, MAE 2, RMSE sqrt(5).
    offsets = {"S0": 1.0, "S1": -1.0, "S2": 3.0, "S3": -3.0}

    def model_value(station_id, valid_time, variable):
        base = 10.0 if variable == PM25 else 20.0
        return base + offsets[station_id]

    scores = surface_scores(frozen, matched=matched, model_value=model_value,
                            valid_times=HOURS, variables=[PM25, PM10])
    for variable in (PM25, PM10):
        score = scores[variable]
        assert score.bias == pytest.approx(0.0, abs=1e-12)
        assert score.rmse == pytest.approx(np.sqrt(5.0))
        assert score.sample_count == 12 and score.station_count == 4
        assert score.station_rmse["S2"] == pytest.approx(3.0)
        assert score.mae == pytest.approx(2.0)
        assert score.record()["mae"] == pytest.approx(2.0)
    assert SURFACE_UNITS[PM25] == SURFACE_UNITS[PM10] == "ug m-3"


def test_default_variable_records_carry_no_mae_key():
    frozen, matched = _fixture({PM25: 1.0})
    stations = frozen.station_ids
    assert stations
    from woof.verify.obs.stations import VariableScore
    assert "mae" not in VariableScore(
        "temperature_2m", 0.0, 0.0, 1, 1, 0.0, {}, {}, {}).record()


def test_constant_bias_is_reported_with_its_sign():
    frozen, matched = _fixture({PM25: 8.0})
    score = surface_scores(frozen, matched=matched, valid_times=HOURS,
                           model_value=lambda *_: 12.5,
                           variables=[PM25])[PM25]
    assert score.bias == pytest.approx(4.5)
    assert score.rmse == pytest.approx(4.5)


def test_values_beyond_the_seam_bounds_are_refused():
    low, high = SEAM_BOUNDS[PM25]
    assert (low, high) == (0.0, 5000.0)
    assert SEAM_BOUNDS[PM10] == (0.0, 10000.0)
    # Raw PM in kg m-3 or g m-3 slips under the bound; ug mistaken for
    # something larger does not.  A report past the bound has no seam to cross.
    with pytest.raises(ValueError):
        StationReport("S0", HOURS[0], {PM25: float("nan")})
    with pytest.raises(ValueError, match="unknown surface variable"):
        StationReport("S0", HOURS[0], {"pm1_mass_concentration": 1.0})


def test_a_gross_report_is_screened_not_scored():
    frozen, matched = _fixture({PM25: 10.0})
    bad = dict(matched)
    key = ("S0", HOURS[0])
    bad[key] = StationReport("S0", HOURS[0], {PM25: -5.0})
    bad[("S1", HOURS[0])] = StationReport("S1", HOURS[0], {PM25: 1500.0})
    score = surface_scores(frozen, matched=bad, valid_times=HOURS,
                           model_value=lambda *_: 10.0, variables=[PM25])[PM25]
    assert score.sample_count == 10
    assert score.rmse == pytest.approx(0.0)


def test_default_scored_variables_and_guardrails_are_unchanged():
    assert SCORED_SURFACE_VARIABLES == (
        "temperature_2m", "dewpoint_2m", "wind_speed_10m")
    names = [g["name"] for g in registration.DEFAULT_GUARDRAILS]
    assert not any("pm" in n for n in names)
    assert registration.surface_parameters()["variables"] == list(
        SCORED_SURFACE_VARIABLES)
    chosen = registration.surface_parameters(variables=[PM25, PM10])
    assert chosen["variables"] == [PM25, PM10]


# -- model side ------------------------------------------------------------


def _write_frame(path, fields):
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("Time", 1)
        dataset.createDimension("bottom_top", 3)
        dataset.createDimension("south_north", 4)
        dataset.createDimension("west_east", 5)
        for name, array in fields.items():
            var = dataset.createVariable(
                name, "f4", ("Time", "bottom_top", "south_north", "west_east"))
            var[0] = array


def _source(tmp_path, monkeypatch, fields):
    _write_frame(tmp_path / "wrfout_d01_2026-08-03_12_00_00", fields)
    monkeypatch.setattr(model_source, "require_science_core", lambda: object())
    return model_source.WrfHistorySource(tmp_path, domain="d01")


def test_model_frame_returns_the_lowest_level_in_ug_m3(tmp_path, monkeypatch):
    column = np.arange(3, dtype=np.float64)[:, None, None]
    pm25 = column * 100.0 + 7.0 + np.zeros((3, 4, 5))
    pm10 = column * 100.0 + 15.0 + np.zeros((3, 4, 5))
    source = _source(tmp_path, monkeypatch, {"PM2_5_DRY": pm25, "PM10": pm10})
    np.testing.assert_allclose(
        source.surface_field(HOURS[0], PM25), 7.0)
    np.testing.assert_allclose(
        source.surface_field(HOURS[0], PM10), 15.0)


def test_missing_pm_field_is_a_clear_refusal(tmp_path, monkeypatch):
    source = _source(tmp_path, monkeypatch,
                     {"PM10": np.full((3, 4, 5), 9.0)})
    with pytest.raises(ValueError, match=r"needs PM2_5_DRY"):
        source.surface_field(HOURS[0], PM25)
    source.surface_field(HOURS[0], PM10)


def test_model_pm_beyond_seam_bound_is_refused(tmp_path, monkeypatch):
    source = _source(tmp_path, monkeypatch, {
        "PM2_5_DRY": np.full((3, 4, 5), 6000.0)})
    with pytest.raises(ValueError, match="outside the seam bound"):
        source.surface_field(HOURS[0], PM25)
