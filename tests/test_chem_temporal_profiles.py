"""Sector temporal profiles of annual inventories (woof.chem_temporal_profiles).

Synthetic points and synthetic annual fields only; no network (the table's
regeneration from the published EDGAR files is opt-in: WOOF_EDGAR_LIVE=1 and
WOOF_EDGAR_TEMPORAL_DIR=<a directory for the downloads>).
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof import chem_inventory_frames as inv
from woof import chem_table
from woof.chem_temporal_profiles import (PROFILE_CHOICES, TemporalProfileError,
                                         TemporalProfiles, load_table)

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("bc", "oc", "so2", "co", "nox", "nh3", "nmvoc", "pm25", "pm10")

#: Generic points: every band, both sides of the dateline, and longitudes on
#: and either side of a nominal-zone edge (7.5 E).
LAT = np.array([60.0, 45.0, 30.0, 23.44, 10.0, 0.0, -10.0, -23.44, -40.0, 55.0, 55.0, 55.0])
LON = np.array([-170.0, -75.0, 0.0, 30.0, 100.0, 179.9, -179.9, 140.0, -60.0, 7.4, 7.5, 7.6])


def _local_year_seconds(profiles, year):
    """UTC instants (hours x points) at the middle of every local hour of
    the local calendar ``year`` at each point."""
    start = datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()
    hours = int((datetime(year + 1, 1, 1) - datetime(year, 1, 1)).total_seconds() // 3600)
    local = start + 3600.0 * np.arange(hours) + 1800.0
    return local[:, None] - profiles._offset_s[None, :]


# ------------------------------------------------------------------- table

def test_table_covers_every_inventory_field_band_and_sector():
    document, _sha = load_table()
    assert set(document["shares"]) == set(FIELDS)
    assert len(document["sectors"]) == 10
    for field, bands in document["shares"].items():
        for band in ("nh", "tropics", "sh"):
            assert sum(bands[band].values()) == pytest.approx(1.0, abs=1e-5), (field, band)
    for name, sector in document["sectors"].items():
        for band, profile in sector["profiles"].items():
            assert sum(profile["monthly"]) == pytest.approx(1.0, abs=1e-5)
            assert np.mean(profile["weekly"]) == pytest.approx(1.0, abs=1e-5)
            assert np.mean(profile["hourly"], axis=1) == pytest.approx(np.ones(7), abs=1e-5)
    # The published data's shape survives the reduction: road traffic has
    # a night minimum and a quieter Sunday, solvents a working week, and
    # residential combustion peaks in each hemisphere's own winter.
    road = document["sectors"]["TRO"]["profiles"]["nh"]
    assert min(road["hourly"][0][1:5]) < 0.5 < 1.2 < max(road["hourly"][0][7:19])
    assert road["weekly"][6] < road["weekly"][2]
    assert document["sectors"]["SOL"]["profiles"]["nh"]["weekly"][6] < 0.5
    rco = document["sectors"]["RCO"]["profiles"]
    assert np.argmax(rco["nh"]["monthly"]) in (0, 1, 11)
    assert np.argmax(rco["sh"]["monthly"]) in (5, 6, 7)


@pytest.mark.skipif(os.environ.get("WOOF_EDGAR_LIVE") != "1"
                    or not os.environ.get("WOOF_EDGAR_TEMPORAL_DIR"),
                    reason="set WOOF_EDGAR_LIVE=1 and WOOF_EDGAR_TEMPORAL_DIR to "
                           "rebuild the table from the published EDGAR files")
def test_table_is_the_generators_output(monkeypatch):
    path = ROOT / "tools" / "chem_temporal" / "make_edgar_temporal_profiles.py"
    spec = importlib.util.spec_from_file_location("make_edgar_temporal", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    directory = Path(os.environ["WOOF_EDGAR_TEMPORAL_DIR"])
    module.fetch(directory)
    assert (ROOT / module.OUT).read_text(encoding="utf-8") == module.text(directory)


# ----------------------------------------------------- the annual total kept

@pytest.mark.parametrize("choice", ["edgar", "edgar_solar"])
@pytest.mark.parametrize("year", [2023, 2024])
def test_every_field_keeps_its_annual_total_over_a_local_year(choice, year):
    profiles = TemporalProfiles(choice, LAT, LON)
    seconds = _local_year_seconds(profiles, year)
    for field in FIELDS:
        factor = profiles.factor_at_seconds(field, seconds)
        assert factor.shape == seconds.shape
        assert np.all(factor > 0.0)
        np.testing.assert_allclose(factor.mean(axis=0), 1.0, rtol=0, atol=1e-12,
                                   err_msg=f"{choice} {year} {field}")
        # Each local calendar month carries its monthly fraction too.
        assert factor.min() < 0.9 and factor.max() > 1.1, field


def test_a_utc_year_is_kept_to_the_year_boundary_shift():
    """Over a UTC calendar year a point's local year is shifted by its
    offset, so the total moves by at most that many hours at the ends."""
    profiles = TemporalProfiles("edgar", LAT, LON)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp()
    seconds = (start + 3600.0 * np.arange(8760) + 1800.0)[:, None] + 0.0 * LON
    factor = profiles.factor_at_seconds("nox", seconds)
    np.testing.assert_allclose(factor.mean(axis=0), 1.0, atol=4e-3)


def test_provider_frames_integrate_to_the_annual_mean_over_a_year():
    """InventoryFrames.field steps through a local year: the time integral
    of each frame is the annual mean times the year's length."""
    provider = _provider("edgar")
    annual = {field: provider._annual("profiled-fixture", field) for field in ("co", "nox")}
    offset = provider.temporal._offset_s.reshape(provider.shape)
    assert np.all(offset == offset.flat[0])        # one zone: one local year
    start = datetime(2026, 1, 1, tzinfo=timezone.utc) - timedelta(seconds=float(offset.flat[0]))
    total = {field: np.zeros(provider.shape) for field in annual}
    hours = 365 * 24
    for hour in range(hours):
        when = start + timedelta(hours=hour, minutes=30)
        for field in annual:
            total[field] += provider.field("profiled-fixture", field, when) * 3600.0
    for field, mean in annual.items():
        np.testing.assert_allclose(total[field], mean * hours * 3600.0, rtol=1e-12)


# ------------------------------------------------------------- local time

def test_nominal_zones_are_whole_hours_and_solar_time_is_continuous():
    nominal = TemporalProfiles("edgar", LAT, LON)
    solar = TemporalProfiles("edgar_solar", LAT, LON)
    hours = dict(zip(LON, nominal._offset_s / 3600.0))
    assert hours[7.4] == 0.0 and hours[7.5] == 1.0 and hours[7.6] == 1.0
    assert hours[-170.0] == -11.0 and hours[179.9] == 12.0 and hours[-179.9] == -12.0
    np.testing.assert_allclose(solar._offset_s / 3600.0,
                               (np.mod(LON + 180.0, 360.0) - 180.0) / 15.0)


def test_the_profile_follows_local_not_utc_time():
    """Two points in one band six zones apart see the same factor six UTC
    hours apart: the cycle is in local time."""
    profiles = TemporalProfiles("edgar", np.array([45.0, 45.0]), np.array([0.0, 90.0]))
    t = datetime(2026, 3, 4, 2, tzinfo=timezone.utc).timestamp()
    west = profiles.factor_at_seconds("nox", np.array([[t + 6 * 3600.0]]))[0, 0]
    east = profiles.factor_at_seconds("nox", np.array([[t]]))[0, 1]
    assert west == pytest.approx(east, rel=1e-14)
    # A working-day morning outweighs a Sunday night.
    day = profiles.factor_at_seconds("nox", datetime(
        2026, 3, 4, 8, 30, tzinfo=timezone.utc).timestamp())[0]
    night = profiles.factor_at_seconds("nox", datetime(
        2026, 3, 8, 3, 30, tzinfo=timezone.utc).timestamp())[0]
    assert day > 1.0 > night


def test_time_keys_and_cached_factors():
    nominal = TemporalProfiles("edgar", LAT, LON)
    t = datetime(2026, 5, 6, 13, 0, 1, tzinfo=timezone.utc)
    assert nominal.time_key(t) == nominal.time_key(t + timedelta(minutes=58))
    assert nominal.time_key(t) != nominal.time_key(t + timedelta(minutes=59, seconds=59))
    first = nominal.factor("co", t)
    assert nominal.factor("co", t + timedelta(minutes=30)) is first
    np.testing.assert_array_equal(
        first, nominal.factor_at_seconds("co", float(nominal.time_key(t))))
    solar = TemporalProfiles("edgar_solar", LAT, LON)
    assert solar.time_key(t) != solar.time_key(t + timedelta(minutes=1))
    # A naive datetime is UTC.
    assert nominal.time_key(t.replace(tzinfo=None)) == nominal.time_key(t)
    # A field without shares stays constant.
    assert np.all(nominal.factor("not-a-field", t) == 1.0)


def test_unknown_choice_is_refused():
    with pytest.raises(TemporalProfileError, match="inventory_temporal_profiles"):
        TemporalProfiles("cams", LAT, LON)
    assert PROFILE_CHOICES == ("edgar", "edgar_solar", "none")


# ------------------------------------------------------------- the provider

def _row():
    selector = {"url": "https://example.invalid/x.zip", "archive": "x.zip",
                "archive_sha256": "0" * 64, "archive_bytes": 1,
                "member": "x.nc", "variable": "fluxes"}
    variables = {f: {"selector": dict(selector), "units": "kg m-2 s-1"} for f in FIELDS}
    grid = {"kind": "regular_latlon", "spacing_deg": 1.0, "global": True,
            "lat_first": -89.5, "lon_first": -179.5, "nlat": 180, "nlon": 360,
            "order": "south_to_north"}
    return chem_table.SourceRow(
        name="profiled-fixture", kind="emission", route=None, credential=None,
        format="netcdf", grid=grid, variables=variables,
        time={"cadence_s": 31536000, "latency_s": 0, "persistence": "annual_mean_2022"},
        remap="bilinear", licence="test", attribution="test",
        provenance="test", source_file="sources/edgar-v81.json")


def _provider(choice, *, shape=(3, 4)):
    lat = np.linspace(48.0, 49.0, shape[0])[:, None] * np.ones((1, shape[1]))
    lon = np.linspace(1.0, 2.0, shape[1])[None, :] * np.ones((shape[0], 1))
    catalog = SimpleNamespace(sources={"profiled-fixture": _row(),
                                       "synthetic-anthro":
                                       chem_table.catalog().sources["synthetic-anthro"]})
    provider = inv.InventoryFrames(lat, lon, cell_area_m2=np.full(shape, 1.0e6),
                                   catalog=catalog, temporal_profiles=choice)
    rng = np.random.default_rng(3)
    for field in FIELDS:
        annual = 1e-10 * (1.0 + rng.random(shape))
        annual.setflags(write=False)
        provider._fields[("profiled-fixture", field)] = annual
        provider.receipts[("profiled-fixture", field)] = {"archive": "x.zip"}
    return provider


def test_none_keeps_the_annual_mean_and_says_so():
    provider = _provider("none")
    when = datetime(2026, 7, 1, 8, tzinfo=timezone.utc)
    assert provider.time_key("profiled-fixture", when) is None
    assert provider.field("profiled-fixture", "nox", when) is \
        provider.field("profiled-fixture", "nox")
    frames = inv.radm2_emission_frames(provider, "profiled-fixture", when)
    receipt = inv.radm2_emission_receipt(provider, "profiled-fixture", frames, when)
    assert receipt["time_profile"] == "annual_mean_constant"


def test_profiles_scale_every_field_and_the_receipt_names_them():
    provider = _provider("edgar")
    when = datetime(2026, 7, 1, 7, 45, tzinfo=timezone.utc)
    factor = provider.temporal.factor("nox", when).reshape(provider.shape)
    np.testing.assert_array_equal(
        provider.field("profiled-fixture", "nox", when),
        provider.field("profiled-fixture", "nox") * factor)
    assert not np.allclose(factor, 1.0)
    frames = inv.radm2_emission_frames(provider, "profiled-fixture", when)
    receipt = inv.radm2_emission_receipt(provider, "profiled-fixture", frames, when)
    profile = receipt["time_profile"]
    assert profile["profiles"] == "edgar"
    assert profile["table_sha256"] == load_table()[1]
    assert profile["evaluated_at"] == "2026-07-01T07:00:00+00:00"
    assert profile["civil_time_zones_and_dst"] == "not modelled"
    gocart = inv.inventory_receipt(provider, "profiled-fixture", {
        "so2": provider.field("profiled-fixture", "so2", when)}, when)
    assert gocart["time_profile"] == profile
    # e_co is CO's frame in mol km-2 hr-1: the profile reaches the speciation.
    co = provider.field("profiled-fixture", "co", when)
    np.testing.assert_allclose(frames["e_co"], (co * 3.6e12 / 28.01).astype(np.float32),
                               rtol=2e-6)


def test_the_synthetic_stand_in_stays_constant():
    provider = _provider("edgar")
    when = datetime(2026, 7, 1, 7, tzinfo=timezone.utc)
    assert not provider.profiled("synthetic-anthro")
    assert provider.time_key("synthetic-anthro", when) is None
    np.testing.assert_array_equal(provider.field("synthetic-anthro", "co", when),
                                  provider.field("synthetic-anthro", "co"))


# --------------------------------------------------------------- the door

def _cfg(**overrides):
    from woof.config import RunConfig

    values = dict(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0,
                  dt=18.0, run_seconds=60.0, bl_pbl_physics=1)
    values.update(overrides)
    return RunConfig(**values)


def test_default_is_edgar_and_a_bad_value_is_refused():
    from woof.config import ConfigurationRefused, RunConfig, validate_chem_config

    field = {f.name: f for f in dataclasses.fields(RunConfig)}["inventory_temporal_profiles"]
    assert field.default == "edgar" and field.kw_only
    for value in PROFILE_CHOICES:
        validate_chem_config(_cfg(chem_sets="radm2",
                                  inventory_temporal_profiles=value))
    with pytest.raises(ConfigurationRefused, match="inventory_temporal_profiles"):
        validate_chem_config(_cfg(chem_sets="radm2",
                                  inventory_temporal_profiles="hourly"))


def test_identity_binds_the_choice():
    """A default run echoes and binds the choice; "none" is absent from the
    echo, so a chem checkpoint written before the key (constant frames) has
    the bytes a "none" run writes.  As for every chem key, the resume
    comparison reads an absent key at its RunConfig default, so such a
    checkpoint resumed under the default takes the profiles from the resume
    on (docs/public/SMOKE-AND-AIR-QUALITY.md)."""
    from woof.ingest.prepared_cache import PREPARATION_INERT_RUN_FIELDS
    from woof.io import restart

    assert restart.CHEM_FORK_RUN_DEFAULTS["inventory_temporal_profiles"] == "none"
    assert restart.LATE_DEFAULT_RUN_FIELDS["inventory_temporal_profiles"] == "none"
    assert "run.inventory_temporal_profiles" in PREPARATION_INERT_RUN_FIELDS
    cfg = _cfg(chem_sets="radm2")
    echo = restart.configuration_echo(cfg)
    assert echo["inventory_temporal_profiles"] == "edgar"
    none = dataclasses.replace(cfg, inventory_temporal_profiles="none")
    old = restart.configuration_echo(none)
    assert "inventory_temporal_profiles" not in old
    restart._require_config_match(old, none, "constant-resumed-constant")
    restart._require_config_match(echo, cfg, "profiled-resumed-profiled")
    with pytest.raises(restart.RestartMismatchError, match="inventory_temporal_profiles"):
        restart._require_config_match(echo, none, "profiled-to-constant")
    solar = dataclasses.replace(cfg, inventory_temporal_profiles="edgar_solar")
    with pytest.raises(restart.RestartMismatchError, match="inventory_temporal_profiles"):
        restart._require_config_match(echo, solar, "nominal-to-solar")


# ------------------------------------------------------------ device frames

@requires_gpu
def test_device_frames_are_rebuilt_once_per_utc_hour(monkeypatch):
    """chem_inventory.inventory_frame keeps one device frame per (source,
    field) and replaces it only when the profiles' hour changes; its values
    are the host frame at that hour, in float32."""
    import cupy as cp

    from woof.core import chem_inventory

    lat, lon = np.meshgrid(np.linspace(40.0, 41.0, 4), np.linspace(-3.0, -1.0, 5),
                           indexing="ij")
    built = []

    class Frames(inv.InventoryFrames):
        def __init__(self, latitude, longitude, **kw):
            fixture = _provider(kw["temporal_profiles"], shape=lat.shape)
            super().__init__(latitude, longitude, cell_area_m2=kw["cell_area_m2"],
                             catalog=fixture._catalog,
                             temporal_profiles=kw["temporal_profiles"])
            self._fields.update(fixture._fields)
            self.receipts.update(fixture.receipts)
            built.append(self)

    monkeypatch.setattr(inv, "InventoryFrames", Frames)
    met = {"xlat": cp.asarray(lat.astype(np.float32)),
           "xlong": cp.asarray(lon.astype(np.float32))}
    ctx = SimpleNamespace(state=SimpleNamespace(chem=SimpleNamespace(),
                                                msft=cp.ones(lat.shape, cp.float32)),
                          cfg=SimpleNamespace(dx=3000.0, dy=3000.0,
                                              inventory_temporal_profiles="edgar"),
                          met=lambda name: met[name])
    t0 = datetime(2026, 2, 3, 6, 10, tzinfo=timezone.utc)
    first = chem_inventory.inventory_frame(ctx, "profiled-fixture", "so2", t0)
    again = chem_inventory.inventory_frame(ctx, "profiled-fixture", "so2",
                                           t0 + timedelta(minutes=40))
    later = chem_inventory.inventory_frame(ctx, "profiled-fixture", "so2",
                                           t0 + timedelta(minutes=50))
    assert len(built) == 1 and again is first and later is not first
    provider = built[0]
    for frame, when in ((first, t0), (later, t0 + timedelta(minutes=50))):
        want = provider.field("profiled-fixture", "so2", when).astype(np.float32)
        np.testing.assert_array_equal(cp.asnumpy(frame), want)
    receipt = ctx.state.chem.inventory_frames_receipt["profiled-fixture"]
    assert receipt["time_profile"]["evaluated_at"] == "2026-02-03T07:00:00+00:00"
