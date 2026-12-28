"""Geostationary hourly FRP as the fire diurnal cycle (woof.chem_geo_frp), on synthetic scans."""
import dataclasses
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from woof import chem_geo_frp as geo

DAY = datetime(2025, 1, 8, tzinfo=timezone.utc)
HOURS = geo.window_hours(DAY + timedelta(hours=23))
EAST = geo.source_names().index("goes-east")
WEST = geo.source_names().index("goes-west")


def _window(name, sub, fires, *, scans_per_hour=6, skip_hours=()):
    """A satellite window whose fires are ``[(lat, lon, frp_by_hour (24,)), ...]``;
    every scan of an hour sees each fire at its hour's FRP."""
    window = geo.SatelliteWindow(name, sub, HOURS)
    for h, hour in enumerate(HOURS):
        if h in skip_hours:
            continue
        for s in range(scans_per_hour):
            lat = np.array([f[0] for f in fires if f[2][h] > 0])
            lon = np.array([f[1] for f in fires if f[2][h] > 0])
            frp = np.array([f[2][h] for f in fires if f[2][h] > 0], dtype=np.float64)
            geo.add_scan(window, geo.Scan(hour + timedelta(minutes=10 * s), lat, lon, frp, sub))
    return window


def _peaked(peak_hour, base=0.0):
    curve = np.full(24, base)
    curve[(peak_hour - 1) % 24] = 50.0
    curve[peak_hour] = 200.0
    curve[(peak_hour + 1) % 24] = 80.0
    return curve


def _cell(lat, lon, deg=0.25):
    rows, cols = geo.ShapeGrid(deg).index(np.array([lat]), np.array([lon]))
    return int(rows[0]), int(cols[0])


def test_profile_mean_is_one_and_follows_the_observed_peak():
    fire = (34.2, -118.1, _peaked(21, base=5.0))
    windows = {"goes-west": _window("goes-west", -137.2, [fire])}
    cell = _cell(34.2, -118.1)
    profiles = geo.build_profiles(windows, [cell])
    profile, sat = profiles.chosen[cell]
    assert sat == WEST
    assert profile.mean() == pytest.approx(1.0, abs=1e-15)
    hourly = profiles.by_hour_of_day(profile)
    assert int(hourly.argmax()) == 21
    assert hourly[21] / hourly[3] == pytest.approx(200.0 / 5.0)


def test_daily_total_is_conserved_on_the_model_grid():
    """24 hourly emissions of (daily mean x factor) sum to the daily total,
    to float32 rounding, in a geo cell and a solar-fallback cell alike."""
    from woof.core.chem_fire import diurnal_factor

    fire = (34.2, -118.1, _peaked(21, base=1.0))
    windows = {"goes-west": _window("goes-west", -137.2, [fire])}
    lat = np.array([[34.2, 10.0]])
    lon = np.array([[-118.1, 60.0]])            # the second is beyond both GOES disks
    mass = np.array([[3.7, 2.2]], np.float32)
    rows, cols = geo.ShapeGrid(0.25).index(lat.ravel(), lon.ravel())
    profiles = geo.build_profiles(windows, set(zip(rows.tolist(), cols.tolist())))
    index, table, code = geo.model_planes(profiles, lat, lon, mass > 0)
    assert code.tolist() == [[geo.GEO_CODE + WEST, 3]]
    assert table.dtype == np.float32 and table.shape == (1, 24)
    total = np.float64(0)
    for hour in HOURS:
        factor = np.where(index >= 0, table[np.maximum(index, 0), hour.hour], 0).astype(np.float32)
        total += np.float64((mass * factor)[0, 0])
    assert total == pytest.approx(24 * float(mass[0, 0]), rel=2e-7)
    # The solar curve the fallback cell keeps also averages one over the day.
    solar = [float(diurnal_factor(np, np.array([60.0]), h + timedelta(minutes=30), 14.8333)[0]) for h in HOURS]
    assert np.mean(solar) == pytest.approx(1.0, rel=1e-3)


def test_overlap_chooses_the_smaller_view_zenith_and_never_sums_disks():
    """A fire both GOES see: the profile is one satellite's (the nearer one),
    not the sum, so the doubled FRP is never counted."""
    lat, lon = 34.2, -118.1
    z_east = float(geo.view_zenith(lat, lon, -75.2))
    z_west = float(geo.view_zenith(lat, lon, -137.2))
    assert z_west < z_east <= 65.0
    windows = {"goes-east": _window("goes-east", -75.2, [(lat, lon, _peaked(15, 1.0))]),
               "goes-west": _window("goes-west", -137.2, [(lat, lon, _peaked(21, 1.0))])}
    cell = _cell(lat, lon)
    profile, sat = geo.build_profiles(windows, [cell]).chosen[cell]
    assert sat == WEST
    hourly = geo.build_profiles(windows, [cell]).by_hour_of_day(profile)
    assert int(hourly.argmax()) == 21 and hourly[15] < 0.1
    # Where only the oblique-but-valid one sees the fire, it is used.
    windows["goes-west"] = _window("goes-west", -137.2, [])
    profile, sat = geo.build_profiles(windows, [cell]).chosen[cell]
    assert sat == EAST


def test_beyond_the_view_zenith_cut_keeps_the_solar_curve():
    lat, lon = 50.0, -20.0          # GOES-East sees it, beyond 65 degrees
    assert 65.0 < float(geo.view_zenith(lat, lon, -75.2)) < 90.0
    windows = {"goes-east": _window("goes-east", -75.2, [(lat, lon, _peaked(14, 1.0))])}
    cell = _cell(lat, lon)
    profiles = geo.build_profiles(windows, [cell])
    assert cell not in profiles.chosen and profiles.fallback[cell] == 4
    # Off every disk: no coverage; covered only by a refused source: code 7.
    far = _cell(10.0, 100.0)
    assert geo.build_profiles(windows, [far]).fallback[far] == 3
    assert geo.build_profiles(windows, [far], refused=("himawari",)).fallback[far] == 7


def test_too_few_detections_and_scan_gaps_fall_back():
    lat, lon = 34.2, -118.1
    cell = _cell(lat, lon)
    once = np.zeros(24)
    once[20] = 100.0
    windows = {"goes-west": _window("goes-west", -137.2, [(lat, lon, once)], scans_per_hour=1)}
    assert geo.build_profiles(windows, [cell]).fallback[cell] == 6
    # Four hours without any scan (more than max_missing_hours = 3).
    windows = {"goes-west": _window("goes-west", -137.2, [(lat, lon, _peaked(21, 2.0))],
                                    skip_hours=(1, 2, 3, 4))}
    assert geo.build_profiles(windows, [cell]).fallback[cell] == 5
    # Three are filled from their neighbours on the 24 h circle.
    windows = {"goes-west": _window("goes-west", -137.2, [(lat, lon, _peaked(21, 2.0))],
                                    skip_hours=(1, 2, 3))}
    profile, _ = geo.build_profiles(windows, [cell]).chosen[cell]
    assert profile.mean() == pytest.approx(1.0)
    assert np.allclose(profile[1:4], profile[0])


def test_a_missing_scan_does_not_read_as_a_quieter_hour():
    lat, lon = 34.2, -118.1
    cell = _cell(lat, lon)
    flat = np.full(24, 10.0)
    full = _window("goes-west", -137.2, [(lat, lon, flat)])
    short = geo.SatelliteWindow("goes-west", -137.2, HOURS)
    for scan in full.scans:
        if not (scan.time.hour == 5 and scan.time.minute >= 30):
            geo.add_scan(short, scan)
    assert short.scan_counts[5] == 3
    profile, _ = geo.build_profiles({"goes-west": short}, [cell]).chosen[cell]
    assert np.allclose(profile, 1.0)


def test_the_date_line_wraps_cells_and_neighbourhoods():
    grid = geo.ShapeGrid(0.25)
    assert grid.index(np.array([0.0]), np.array([190.0])) == grid.index(np.array([0.0]), np.array([-170.0]))
    row, col = _cell(-17.0, 179.9)
    assert col == grid.nlon - 1
    assert (row, 0) in grid.neighbourhood(row, col)
    # A fire just east of the date line (-179.95) gives a cell just west of it
    # (179.95) its profile through the neighbourhood (Himawari-class satellite).
    sub = 140.7
    windows = {"himawari": _window("himawari", sub, [(-17.0, -179.95, _peaked(3, 1.0))])}
    west = _cell(-17.0, 179.95)
    profiles = geo.build_profiles(windows, [west])
    profile, sat = profiles.chosen[west]
    assert sat == geo.source_names().index("himawari")
    assert int(profiles.by_hour_of_day(profile).argmax()) == 3


def test_the_profile_is_indexed_by_utc_hour_across_day_boundaries():
    """A window that starts mid-day (an hourly source's trailing 24 h) still
    gives each UTC hour of day exactly once, so a forecast on any later day
    reads the same hour's value."""
    hours = geo.window_hours(datetime(2025, 1, 9, 5, tzinfo=timezone.utc))
    assert hours[0] == datetime(2025, 1, 8, 6, tzinfo=timezone.utc)
    assert sorted(h.hour for h in hours) == list(range(24))
    window = geo.SatelliteWindow("goes-west", -137.2, hours)
    curve = _peaked(22, 1.0)
    for hour in hours:
        for s in range(6):
            geo.add_scan(window, geo.Scan(hour + timedelta(minutes=10 * s), np.array([34.2]),
                                          np.array([-118.1]), np.array([curve[hour.hour]]), -137.2))
    cell = _cell(34.2, -118.1)
    profiles = geo.build_profiles({"goes-west": window}, [cell])
    hourly = profiles.by_hour_of_day(profiles.chosen[cell][0])
    assert int(hourly.argmax()) == 22
    assert np.allclose(hourly / hourly.mean(), curve / curve.mean())


def test_solar_mode_codes_every_fire_one():
    lat = np.zeros((2, 2))
    index, table, code = geo.model_planes(None, lat, lat, np.array([[True, False], [False, True]]), mode="solar")
    assert (index == -1).all() and table.shape == (0, 24)
    assert code.tolist() == [[1, 0], [0, 1]]
    assert geo.summarize(code) == {geo.CODES[1]: 2}


def test_account_sources_are_refused_by_name_without_files(tmp_path):
    for name in ("mtg-fci", "himawari", "gk2a"):
        spec = geo._source(name)
        with pytest.raises(geo.GeoFrpRefused, match=rf"{name}.*needs.*account|{name}.*needs.*registration"):
            geo.load_account_window(spec, HOURS, root=tmp_path)
    windows, refused = geo.load_windows(HOURS, cache=tmp_path, names=("mtg-fci",), account_root=tmp_path)
    assert windows == {} and "mtg-fci" in refused


def test_account_csv_reader_reads_user_files(tmp_path):
    spec = geo._source("himawari")
    folder = tmp_path / spec["directory"]
    folder.mkdir(parents=True)
    for h in range(24):
        stamp = (DAY + timedelta(hours=h)).strftime("%Y%m%d_%H%M")
        (folder / f"H09_{stamp}_L2WLFbet_FLDK.06001_06001.csv").write_text(
            "#Year,Month,Day,Time,Lat,Lon,Area,Volcano,Level,Reliability,FRP,QF\n"
            f"2025,1,8,{h:02d}00,-17.0,135.0,4.0,N,1,2,{10.0 + (40.0 if h == 4 else 0.0)},0\n")
    window = geo.load_account_window(spec, HOURS, root=tmp_path)
    assert window.scan_counts.tolist() == [1] * 24
    (folder / "H09_20250108_0500_L2WLFbet_FLDK.06001_06001.csv").write_text("#Year,Lat,Lon,Area\n1,2,3,4\n")
    with pytest.raises(geo.GeoFrpRefused, match="frp"):
        geo.load_account_window(spec, HOURS, root=tmp_path)


def test_goes_hours_not_yet_posted_are_not_read(tmp_path):
    spec = geo._source("goes-west")
    asked = []

    def fetch(spec, hour, cache):
        asked.append(hour)
        return [geo.Scan(hour + timedelta(minutes=5), np.array([34.2]), np.array([-118.1]), np.array([5.0]), -137.0)]
    before = HOURS[20] + timedelta(hours=1, seconds=spec["latency_s"])
    window = geo.load_goes_window(spec, HOURS, cache=tmp_path, before=before, fetch_hour=fetch)
    assert asked == list(HOURS[:21])
    assert window.sub_longitude == -137.0 and window.scan_counts[21:].sum() == 0


def test_goes_hour_npz_round_trip(tmp_path):
    scans = [geo.Scan(DAY + timedelta(minutes=10 * k), np.array([1.0, 2.0][:k]), np.array([3.0, 4.0][:k]),
                      np.array([5.0, 6.0][:k]), -137.0) for k in range(3)]
    path = tmp_path / "2025010800.npz"
    geo._write_npz(path, scans, {"satellite": "GOES-18"})
    with np.load(path) as held:
        back = geo._scans_from_npz(held)
    assert [s.frp.tolist() for s in back] == [[], [5.0], [5.0, 6.0]]
    assert [s.time for s in back] == [s.time for s in scans]


def _covered(window, cells, hidden_hours, *, seen_pixels=100):
    """Give ``window`` a quality mask: ``cells`` fully seen except in ``hidden_hours``."""
    grid = geo.ShapeGrid(0.25)
    numbers = np.sort(np.array([r * grid.nlon + c for r, c in cells], np.int64))
    for h in range(24):
        seen = np.full(numbers.size, 0 if h in hidden_hours else seen_pixels, np.int64)
        window.coverage[h] = (numbers, seen, seen_pixels - seen)
    return window


def _solar(_longitude):
    return 1.0 + np.cos(2 * np.pi * (np.arange(24) - 22) / 24)


def test_unseen_hours_take_the_scaled_solar_curve_and_seen_quiet_hours_stay_zero():
    fire = (34.2, -118.1, _peaked(21))
    cell = _cell(34.2, -118.1)
    hidden = (2, 3, 4, 23)
    window = _covered(_window("goes-west", -137.2, [fire]), [cell], hidden)
    plain = geo.build_profiles({"goes-west": window}, [cell]).chosen[cell][0]
    assert all(plain[h] == 0 for h in hidden)          # today's words: cloud reads as no fire
    profiles = geo.build_profiles({"goes-west": window}, [cell], solar=_solar)
    profile = profiles.chosen[cell][0]
    assert profile.mean() == pytest.approx(1.0, abs=1e-15)
    solar = _solar(0)
    seen = [h for h in range(24) if h not in hidden]
    ratio = _peaked(21)[seen].sum() / solar[seen].sum()
    expected = _peaked(21).astype(float)
    expected[list(hidden)] = solar[list(hidden)] * ratio
    assert profile == pytest.approx(expected / expected.mean())
    assert profile[0] == 0 and profile[10] == 0        # seen, no fire
    assert profile[23] > 0                             # not seen
    assert profiles.unseen[cell] == (4, 2000, 400)
    assert geo.unseen_report(profiles) == {
        "shape_cells": 1, "hours_filled_fraction": round(4 / 24, 4),
        "pixels_unseen_fraction": round(400 / 2400, 4), "shape_cells_without_quality_mask": 0}


def test_an_hour_with_a_detection_is_kept_and_a_hidden_day_keeps_the_solar_curve():
    fire = (34.2, -118.1, _peaked(21))
    cell = _cell(34.2, -118.1)
    window = _covered(_window("goes-west", -137.2, [fire]), [cell], (21,))
    profile = geo.build_profiles({"goes-west": window}, [cell], solar=_solar).chosen[cell][0]
    assert profile[21] == pytest.approx(200.0 / _peaked(21).mean())
    window = _covered(_window("goes-west", -137.2, [fire]), [cell], tuple(range(19)))
    profiles = geo.build_profiles({"goes-west": window}, [cell], solar=_solar)
    assert profiles.fallback == {cell: 8} and not profiles.chosen


def test_without_a_quality_mask_scanned_hours_count_as_seen():
    fire = (34.2, -118.1, _peaked(21))
    cell = _cell(34.2, -118.1)
    windows = {"goes-west": _window("goes-west", -137.2, [fire])}
    profiles = geo.build_profiles(windows, [cell], solar=_solar)
    assert profiles.chosen[cell][0] == pytest.approx(geo.build_profiles(windows, [cell]).chosen[cell][0])
    assert geo.unseen_report(profiles)["shape_cells_without_quality_mask"] == 1


def test_mask_classes_sort_into_seen_unseen_and_excluded():
    spec = geo._source("goes-east")
    #                 fire low clear | cloud glint missing no-background | off-earth LZA water fill
    mask = np.array([10, 15, 100, 200, 60, 127, 170, 40, 50, 151, -99, 100])
    cells = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, -1])
    seen, unseen = geo.scan_coverage(mask, cells, spec, 3)
    assert seen.tolist() == [2, 1, 0] and unseen.tolist() == [2, 2, 0]
    packed = geo.pack_coverage(seen, unseen)
    assert [a.tolist() for a in packed] == [[0, 1], [2, 1], [2, 2]]


def test_observability_reaches_the_window(tmp_path):
    spec = geo._source("goes-west")
    asked = []

    def fetch(spec, hour, cache, *, observability=False):
        asked.append(observability)
        scan = geo.Scan(hour + timedelta(minutes=5), np.zeros(0), np.zeros(0), np.zeros(0), -137.0)
        return [scan], (np.array([7]), np.array([3]), np.array([1]))
    window = geo.load_goes_window(spec, HOURS, cache=tmp_path, fetch_hour=fetch, observability=True)
    assert all(asked) and window.coverage[5][2].tolist() == [1]


def _smoke_cfg(**overrides):
    from woof.config import RunConfig
    values = dict(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0,
                  dt=18.0, run_seconds=60.0, bl_pbl_physics=1, chem_sets="smoke")
    values.update(overrides)
    return RunConfig(**values)


def test_the_key_defaults_to_solar_and_is_validated():
    from woof.config import ConfigurationRefused, RunConfig, validate_chem_config

    field = {f.name: f for f in dataclasses.fields(RunConfig)}["fire_diurnal_profile"]
    assert field.default == "solar" and field.kw_only
    cfg = _smoke_cfg()
    validate_chem_config(dataclasses.replace(cfg, fire_diurnal_profile="geo_frp"))
    with pytest.raises(ConfigurationRefused, match="fire_diurnal_profile"):
        validate_chem_config(dataclasses.replace(cfg, fire_diurnal_profile="hourly"))
    with pytest.raises(ConfigurationRefused, match="trailing_24h_dcycle"):
        validate_chem_config(dataclasses.replace(cfg, fire_diurnal_profile="geo_frp",
                                                 fire_emission_mode="observed_hourly"))


def test_identity_binds_the_choice():
    from woof.ingest.prepared_cache import PREPARATION_INERT_RUN_FIELDS
    from woof.io import restart

    assert restart.CHEM_FORK_RUN_DEFAULTS["fire_diurnal_profile"] == "solar"
    assert restart.LATE_DEFAULT_RUN_FIELDS["fire_diurnal_profile"] == "solar"
    assert "run.fire_diurnal_profile" in PREPARATION_INERT_RUN_FIELDS
    cfg = _smoke_cfg()
    echo = restart.configuration_echo(cfg)
    assert "fire_diurnal_profile" not in echo
    changed = dataclasses.replace(cfg, fire_diurnal_profile="geo_frp")
    stored = restart.configuration_echo(changed)
    assert stored["fire_diurnal_profile"] == "geo_frp"
    with pytest.raises(restart.RestartMismatchError, match="fire_diurnal_profile"):
        restart._require_config_match(stored, cfg, "geo-changed")


@pytest.mark.parametrize("mode", ["geo_frp", "geo_frp_seen"])
def test_trailing_planes_take_the_geo_shape_for_mass_and_plume_frp(monkeypatch, mode):
    """The fire step's hourly planes: a fire with a geostationary profile is
    its daily mean times that profile (mass and plume FRP alike, so the day
    sums to the daily total); a fire beyond the disks keeps the solar curve;
    every fire's choice lands in the FIRE_DCYCLE code plane."""
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1)
    except Exception as error:
        pytest.skip(f"no device: {error}")
    from types import SimpleNamespace

    from woof.core import chem_fire

    start = datetime(2025, 1, 10, 0, tzinfo=timezone.utc)
    day = [DAY + timedelta(hours=h) for h in range(24)]
    lat = np.array([[34.2, 10.0, 34.2]], np.float32)
    lon = np.array([[-118.1, 60.0, -118.0]], np.float32)

    def at(source, field, hour):
        return np.array([[2.0, 3.0, 0.0]], np.float32) * (1.0 if field == "PM25" else 10.0)
    windows = {"goes-west": _window("goes-west", -137.2, [(34.2, -118.1, _peaked(21, 1.0))])}
    seen = {}

    def load_windows(hours, **kwargs):
        seen["hours"] = hours
        seen["before"] = kwargs["before"]
        return windows, {}
    monkeypatch.setattr(geo, "load_windows", load_windows)
    frames = SimpleNamespace(reference_time=start, available_hours=lambda s, f: frozenset(day), at=at)
    met = {"xlat": cp.asarray(lat), "xlong": cp.asarray(lon)}
    ctx = SimpleNamespace(state=SimpleNamespace(chem=SimpleNamespace()), met=met.__getitem__,
                          cfg=SimpleNamespace(fire_diurnal_profile=mode))
    source = SimpleNamespace(name="gbbepx", time={"latency_s": 100800.0, "cadence_s": 86400},
                             grid={"listing": {}}, variables={"PM25": {"fire": {"diurnal_peak_local_solar_hour": 14.8333}}})
    total = np.zeros(3)
    frp_total = np.zeros(3)
    for h in range(24):
        valid = start + timedelta(hours=h, minutes=10)
        mass, frp, hour = chem_fire.trailing_planes(ctx, frames, source, "PM25", "FRP_MEAN", valid)
        mass, frp = cp.asnumpy(mass)[0], cp.asnumpy(frp)[0]
        total += mass
        frp_total += frp
        if h == 21:
            assert mass[0] > 2.0 * 5 and frp[0] == pytest.approx(10 * mass[0], rel=1e-6)
    assert seen["hours"] == tuple(day) and seen["before"] == start
    # The day's sum is divided by the prescribed curve's own sum over 24 half hours, 24.004.
    assert total[0] == pytest.approx(48.0, rel=3e-4)
    assert frp_total[0] == pytest.approx(10 * total[0], rel=1e-6)
    assert total[1] == pytest.approx(72.0, rel=2e-2)      # the solar curve, sampled hourly
    code = cp.asnumpy(ctx.state.chem.fire_trailing["dcycle_code"])
    assert code.tolist() == [[geo.GEO_CODE + WEST, 3, 0]]


def test_pixels_without_a_position_are_not_counted():
    window = geo.SatelliteWindow("goes-west", -137.2, HOURS)
    geo.add_scan(window, geo.Scan(HOURS[0], np.array([34.2, 34.2, np.nan]), np.array([-118.1, np.nan, -118.1]),
                                  np.array([5.0, 7.0, 9.0]), -137.2))
    sums, counts, _ = geo.hourly_cell_frp(window, geo.ShapeGrid(0.25))
    assert counts == {_cell(34.2, -118.1): 1} and sums[_cell(34.2, -118.1)][0] == 5.0
