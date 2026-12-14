"""Lightning DA, satellite cloud analysis and tree increments (woof.obs.lightning, woof.da.lightning,
woof.da.satellite_cloud, woof.da.tree_increments). Host-only: no device, no network."""

from __future__ import annotations

import math

import netCDF4
import numpy as np
import pytest

from woof.da import lightning as ld
from woof.da import satellite_cloud as sc
from woof.da import tree_increments as ti
from woof.obs import lightning as lo

# ----------------------------------------------------------------------------- fixtures
NZ, NY, NX = 40, 12, 14
DX = 3000.0
LAT0, LON0 = -29.95, 22.18


def _latlon():
    j, i = np.mgrid[0:NY, 0:NX]
    lat = LAT0 + (j - NY // 2) * DX / 111200.0
    lon = LON0 + (i - NX // 2) * DX / (111200.0 * math.cos(math.radians(LAT0)))
    return lat, lon


def _write_wrfout(path, *, rh=0.5, qgraup=0.0, cloud=0.0):
    """A small WRF-shaped frame: standard-ish atmosphere, uniform RH, optional graupel/cloud."""
    from woof.core import constants as c

    lat, lon = _latlon()
    z_full = np.linspace(1050.0, 16000.0, NZ + 1)
    zc = 0.5 * (z_full[1:] + z_full[:-1])
    tk = np.maximum(300.0 - 0.0065 * (zc - 1050.0), 200.0)
    p = 90000.0 * np.exp(-(zc - 1050.0) / 7500.0)
    theta = tk * (c.P0 / p) ** c.RCP
    qs = ld.saturation_mixing_ratio(tk, p)
    shape3 = (NZ, NY, NX)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("DateStrLen", 19)
        ds.createDimension("bottom_top", NZ)
        ds.createDimension("bottom_top_stag", NZ + 1)
        ds.createDimension("south_north", NY)
        ds.createDimension("west_east", NX)
        ds.DX, ds.DY = DX, DX
        t = ds.createVariable("Times", "S1", ("Time", "DateStrLen"))
        t[0] = np.array(list("2026-02-09_12:00:00"), dtype="S1")

        def var(name, dims, value):
            v = ds.createVariable(name, "f4", ("Time",) + dims)
            v[0] = value

        m3 = ("bottom_top", "south_north", "west_east")
        var("T", m3, np.broadcast_to((theta - c.T0)[:, None, None], shape3))
        var("P", m3, np.zeros(shape3))
        var("PB", m3, np.broadcast_to(p[:, None, None], shape3))
        var("PH", ("bottom_top_stag", "south_north", "west_east"), np.zeros((NZ + 1, NY, NX)))
        var("PHB", ("bottom_top_stag", "south_north", "west_east"),
            np.broadcast_to((z_full * c.G)[:, None, None], (NZ + 1, NY, NX)))
        var("QVAPOR", m3, np.broadcast_to((rh * qs)[:, None, None], shape3))
        var("QGRAUP", m3, np.full(shape3, qgraup))
        var("QICE", m3, np.zeros(shape3))
        var("QCLOUD", m3, np.full(shape3, cloud))
        var("HGT", ("south_north", "west_east"), np.full((NY, NX), 1050.0))
        var("TSK", ("south_north", "west_east"), np.full((NY, NX), 305.0))
        var("XLAT", ("south_north", "west_east"), lat)
        var("XLONG", ("south_north", "west_east"), lon)
    return path


# ----------------------------------------------------------------------------- the formula
def test_fierro_function_limits():
    cfg = ld.FierroConfig()
    qs = 0.01
    assert ld.target_qv(qs, 0.0, 0.0, cfg) == pytest.approx(0.81 * qs)
    assert ld.target_qv(qs, 1e6, 0.0, cfg) == pytest.approx(1.01 * qs)        # A + B
    assert ld.target_qv(qs, 1e6, 50.0, cfg) == pytest.approx(0.81 * qs, rel=1e-6)  # graupel shuts it off
    # monotone in flash rate, decreasing in graupel
    r = ld.target_qv(qs, np.array([1, 10, 100.0]), 0.0, cfg)
    assert np.all(np.diff(r) > 0)
    g = ld.target_qv(qs, 50.0, np.array([0.0, 1.0, 2.0, 3.0]), cfg)
    assert np.all(np.diff(g) < 0)


def test_qv_increment_gates(tmp_path):
    state = ld.read_wrf_state(_write_wrfout(tmp_path / "w.nc", rh=0.5))
    rate = np.zeros((NY, NX))
    rate[5, 6] = 40.0
    dqv, receipt = ld.qv_increment(state, rate)
    assert np.all(dqv >= 0.0)
    lit = dqv[:, 5, 6] > 0
    assert lit.any() and dqv.sum() == pytest.approx(dqv[:, 5, 6].sum())
    tk = state.temperature[:, 5, 6]
    assert np.all((tk[lit] <= 273.15) & (tk[lit] >= 253.15))        # mixed-phase layer only
    assert not np.any(dqv[(tk > 273.15) | (tk < 253.15), 5, 6])
    qs = ld.saturation_mixing_ratio(state.temperature, state.pressure)[:, 5, 6]
    expected = ld.target_qv(qs, 40.0, 0.0) - state.qv[:, 5, 6]
    assert dqv[lit, 5, 6] == pytest.approx(expected[lit])
    assert receipt["nudged_columns"] == 1 and receipt["lit_columns"] == 1

    moist = ld.read_wrf_state(_write_wrfout(tmp_path / "m.nc", rh=0.85))       # above the 80% gate
    assert not ld.qv_increment(moist, rate)[0].any()
    graupel = ld.read_wrf_state(_write_wrfout(tmp_path / "g.nc", rh=0.5, qgraup=3.5e-3))
    assert not ld.qv_increment(graupel, rate)[0].any()
    with pytest.raises(ValueError):
        ld.qv_increment(state, np.zeros((NY + 1, NX)))


# ----------------------------------------------------------------------------- readers and gridding
def test_li_lfl_reader_data_group_packed_and_epoch(tmp_path):
    path = tmp_path / "W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+LI-2-LFL--FD--x.nc"
    with netCDF4.Dataset(path, "w") as ds:
        g = ds.createGroup("data")
        g.createDimension("flashes", 3)
        lat = g.createVariable("latitude", "i2", ("flashes",))
        lat.scale_factor, lat.add_offset = 0.0027, 0.0
        lon = g.createVariable("longitude", "i2", ("flashes",))
        lon.scale_factor, lon.add_offset = 0.0027, 0.0
        lat[:] = [-29.95, -30.0, 10.0]
        lon[:] = [22.18, 22.2, 5.0]
        ft = g.createVariable("flash_time", "f8", ("flashes",))
        ft.units = "seconds since 2000-01-01 00:00:00.0"
        base = (np.datetime64("2026-02-09T13:21:00") - np.datetime64("2000-01-01T00:00:00")) / np.timedelta64(1, "s")
        ft[:] = [base, base + 30.5, base + 3600.0]
        conf = g.createVariable("flash_filter_confidence", "f4", ("flashes",))
        conf[:] = [0.9, 0.2, 0.9]
    f = lo.read_li_lfl(path)
    assert len(f) == 3
    assert f.time[0] == np.datetime64("2026-02-09T13:21:00.000")
    assert f.time[1] == np.datetime64("2026-02-09T13:21:30.500")
    assert f.lat[0] == pytest.approx(-29.95, abs=0.002)
    assert len(lo.read_li_lfl(path, min_confidence=0.5)) == 2


def test_csv_reader_and_gridding_window_and_aggregate(tmp_path):
    lat, lon = _latlon()
    rows = ["time,lat,lon",
            f"2026-02-09T12:50:00Z,{lat[5, 6]},{lon[5, 6]}",
            f"2026-02-09T12:55:00Z,{lat[5, 6]},{lon[5, 6]}",
            f"2026-02-09T12:59:59Z,{lat[2, 3] + 0.001},{lon[2, 3]}",
            f"2026-02-09T13:00:00Z,{lat[5, 6]},{lon[5, 6]}",      # end is exclusive
            f"2026-02-09T12:51:00Z,{LAT0 + 5.0},{LON0}"]          # off the grid
    (tmp_path / "f.csv").write_text("\n".join(rows) + "\n")
    flashes = lo.read_flashes([tmp_path / "f.csv"], csv_product="mtg-li-lfl")
    grid = lo.WrfGrid.from_wrf(_write_wrfout(tmp_path / "w.nc"))
    g = lo.grid_flashes(flashes, grid, "2026-02-09T12:50Z", "2026-02-09T13:00Z")
    assert g.count[5, 6] == 2 and g.count[2, 3] == 1 and g.count.sum() == 3
    assert g.flashes_in_window == 4 and g.flashes_on_grid == 3
    assert g.rate[5, 6] == pytest.approx(2.0)          # 3 km cell, 10 min: Fierro's units
    g3 = lo.grid_flashes(flashes, grid, "2026-02-09T12:50Z", "2026-02-09T13:00Z", aggregate=3)
    assert g3.rate[3:6, 6:9].tolist() == [[2.0 / 9.0] * 3] * 3   # (3,6)..(5,8) block holds 2 flashes over 81 km2
    g5 = lo.grid_flashes(flashes, grid, "2026-02-09T12:55Z", "2026-02-09T13:00Z")
    assert g5.rate[5, 6] == pytest.approx(2.0)         # 1 flash in 5 min = 2 per 10 min
    out = g.write(tmp_path / "g.nc")
    back = lo.LightningGrid.read(out)
    assert np.array_equal(back.count, g.count) and back.aggregate == 1


# ----------------------------------------------------------------------------- pseudo-obs round trip
def test_pseudo_rh_reads_back_as_moisture_only_sounding(tmp_path):
    from woof.da.var import obs_wrfda as ow
    from woof.obs.obserr_wrfda import ObsErrTable

    state = ld.read_wrf_state(_write_wrfout(tmp_path / "w.nc", rh=0.5))
    rate = np.zeros((NY, NX))
    rate[5, 6] = 40.0
    reports = ld.pseudo_rh_reports(state, rate)
    assert len(reports) == 1 and reports[0].fm == 35
    path = tmp_path / "ob.ascii"
    counts = ld.write_obs_gts([], reports, path, ObsErrTable.load())
    assert counts[35] == 1
    proj = ow.LambertWRFDA(cen_lat=LAT0, cen_lon=LON0, stand_lon=LON0, truelat1=-19.95, truelat2=-39.95,
                           moad_cen_lat=LAT0, dx=DX, ide=NX, jde=NY)
    obs = ow.read_obs_ascii(path, proj, analysis_date="2026-02-09_12:00:00",
                            time_window_min="2026-02-09_11:30:00", time_window_max="2026-02-09_12:30:00")
    sound = obs["sound"]
    assert sound.nlocal == 1
    q, t = sound.fields["q"], sound.fields["t"]
    qc_t, qc_q = np.asarray(t.qc), np.asarray(q.qc)
    assert np.all(qc_t < 0)                     # temperature carried, not assimilated
    assert np.all(qc_q >= 0)                    # humidity assimilated
    assert np.all(np.asarray(q.inv) > np.asarray(state.qv[:, 5, 6]).min())


# ----------------------------------------------------------------------------- satellite cloud analysis
def test_cloud_clearing_and_building(tmp_path):
    state = ld.read_wrf_state(_write_wrfout(tmp_path / "w.nc", rh=0.95, cloud=1e-4))
    bt = np.full((NY, NX), np.nan)
    bt[2, 2] = 303.0           # clear: within 4 K of the 305 K skin
    bt[8, 9] = 230.0           # cold opaque top
    inc, receipt = sc.cloud_increments(state, bt)
    agl = state.height[:, 2, 2] - 1050.0
    removed = inc["QCLOUD"][:, 2, 2]
    assert np.all(removed[agl >= 1500.0] == pytest.approx(-1e-4)) and not removed[agl < 1500.0].any()
    assert not inc["QCLOUD"][:, 5, 5].any()                       # unobserved columns untouched
    qs = ld.saturation_mixing_ratio(state.temperature, state.pressure)
    assert np.all(state.qv[:, 2, 2] + inc["QVAPOR"][:, 2, 2] <= 0.9 * qs[:, 2, 2] + 1e-12) or \
        np.all(agl[(state.qv[:, 2, 2] + inc["QVAPOR"][:, 2, 2] > 0.9 * qs[:, 2, 2] + 1e-12)] < 1500.0)
    band = (state.temperature[:, 8, 9] >= 230.0) & (state.temperature[:, 8, 9] <= 245.0)
    assert band.any() and np.all(inc["QICE"][band, 8, 9] == pytest.approx(1e-4))
    assert receipt["clear_columns"] == 1 and receipt["built_columns"] == 1
    assert receipt["config"]["calibration"] == "UNCALIBRATED"


def test_scene_to_grid_parallax_moves_cold_tops_toward_the_subpoint(tmp_path):
    from types import SimpleNamespace

    state = ld.read_wrf_state(_write_wrfout(tmp_path / "w.nc"))
    lat, lon = _latlon()
    bt = np.full_like(lat, 300.0)
    bt[1, 7] = 210.0
    platform = SimpleNamespace(sub_longitude_deg=0.0)
    scene = SimpleNamespace(values={11200: bt}, lat=lat, lon=lon, view_zenith=np.full_like(lat, 40.0),
                            platforms=(platform,), platform_index=np.zeros(lat.shape, dtype=int))
    grid_bt = sc.scene_to_grid(scene, state)
    j, i = np.unravel_index(np.nanargmin(grid_bt), grid_bt.shape)
    assert j > 1        # moved north (toward the equator) ...
    assert i <= 7       # ... and west (toward 0 E)


# ----------------------------------------------------------------------------- tree increments
def test_wrf_names_map_to_engine_state():
    inc = ti.to_state_names({"T": np.ones(3), "QVAPOR": np.zeros(3), "QGRAUP": np.ones(3), "U": np.ones(2)})
    assert set(inc) == {"thp", "qv", "qg", "u"}    # zero fields stay when the domain changes (writer validates them)
    assert ti.to_state_names({"T": np.zeros(3)}) == {}   # a whole-domain no-op is empty
    with pytest.raises(ValueError):
        ti.to_state_names({"U": np.ones((2, 3)), "u": np.ones((1, 3))})   # no broadcasting
    with pytest.raises(ValueError):
        ti.merge({"T": np.ones((2, 3))}, {"T": np.ones((1, 3))})
    merged = ti.merge({"QVAPOR": np.ones(2)}, {"QVAPOR": np.ones(2), "QICE": np.ones(2)})
    assert merged["QVAPOR"].tolist() == [2.0, 2.0] and "QICE" in merged


def test_cloud_top_is_the_first_crossing_not_the_stratosphere():
    t = np.array([290.0, 250.0, 230.0, 210.0, 240.0])[:, None]
    assert sc.cloud_top_level(t, np.array([230.0]))[0] == 2
    assert sc.cloud_top_level(t, np.array([200.0]))[0] == 3     # never reached: the coldest level


def test_pseudo_reports_iterator_is_written(tmp_path):
    from woof.da.var import obs_wrfda as ow
    from woof.obs.obserr_wrfda import ObsErrTable

    state = ld.read_wrf_state(_write_wrfout(tmp_path / "w.nc", rh=0.5))
    rate = np.zeros((NY, NX))
    rate[5, 6] = 40.0
    reports = ld.pseudo_rh_reports(state, rate)
    path = tmp_path / "ob.ascii"
    counts = ld.write_obs_gts([], iter(reports), path, ObsErrTable.load())   # an iterator, not a list
    assert counts[35] == len(reports) == 1
    assert path.read_text().count("FM-35") == 1


def test_mixing_ratios_are_floored_at_zero(tmp_path):
    from woof.da.tree_increments import floor_mixing_ratios

    qv = np.full((2, 3, 4), 1e-3, dtype=np.float32)
    np.savez(tmp_path / "rst.npz", **{"state/qv": qv, "state/u": np.zeros((2, 3, 5), np.float32)})
    inc = {"qv": np.full((2, 3, 4), -2e-3), "u": np.ones((2, 3, 5))}
    inc["qv"][0, 0, 0] = -5e-4
    clipped = floor_mixing_ratios(tmp_path / "rst.npz", inc)
    assert clipped == {"qv": 23}
    assert (qv + inc["qv"] >= 0).all() and inc["qv"][0, 0, 0] == -5e-4
    assert (inc["u"] == 1).all()   # winds are not mixing ratios

    bad = {"qv": np.full((2, 3, 4), -np.inf)}
    assert floor_mixing_ratios(tmp_path / "rst.npz", bad) == {}
    assert np.isneginf(bad["qv"]).all()   # left for the writer's non-finite refusal


# ----------------------------------------------------------------------------- per-product flash rate unit
def _table(tmp_path, product=None):
    lat, lon = _latlon()
    (tmp_path / "t.csv").write_text(f"time,lat,lon\n2026-02-09T12:55:00Z,{lat[5, 6]},{lon[5, 6]}\n")
    return lo.read_flashes([tmp_path / "t.csv"], csv_product=product)


def test_unit_follows_the_product(tmp_path):
    grid = lo.WrfGrid.from_wrf(_write_wrfout(tmp_path / "w.nc"))
    w = ("2026-02-09T12:50Z", "2026-02-09T13:00Z")
    li = lo.grid_flashes(_table(tmp_path, "mtg-li-lfl"), grid, *w)
    assert (li.reference_area_km2, li.reference_seconds) == (9.0, 600.0) and li.rate[5, 6] == pytest.approx(1.0)
    wd = lo.grid_flashes(_table(tmp_path, "wrfda"), grid, *w)
    assert (wd.reference_area_km2, wd.reference_seconds) == (81.0, 1800.0)
    assert wd.rate[5, 6] == pytest.approx(li.rate[5, 6] * (81.0 / 9.0) * (1800.0 / 600.0))
    # explicit values override the product; the grid says where the unit came from
    ex = lo.grid_flashes(_table(tmp_path, "glm"), grid, *w, reference_area_km2=36.0, reference_seconds=300.0)
    assert ex.unit_basis == "explicit" and (ex.reference_area_km2, ex.reference_seconds) == (36.0, 300.0)
    back = lo.LightningGrid.read(li.write(tmp_path / "li.nc"))
    assert back.unit_basis == li.unit_basis and "Fierro" in back.unit_basis


def test_unknown_product_refused_by_name(tmp_path):
    grid = lo.WrfGrid.from_wrf(_write_wrfout(tmp_path / "w.nc"))
    w = ("2026-02-09T12:50Z", "2026-02-09T13:00Z")
    with pytest.raises(ValueError, match="flash product is unknown"):
        lo.grid_flashes(_table(tmp_path), grid, *w)                      # a table: no product, no unit
    with pytest.raises(ValueError, match="'saldn'"):
        lo.grid_flashes(_table(tmp_path), grid, *w, unit_product="saldn")
    with pytest.raises(ValueError, match="'saldn'"):
        lo.read_flash_csv(tmp_path / "t.csv", product="saldn")
    with pytest.raises(ValueError, match="both"):
        lo.grid_flashes(_table(tmp_path, "glm"), grid, *w, reference_area_km2=9.0)


def test_li_lfl_names_its_product_and_mixing_is_refused(tmp_path):
    path = tmp_path / "li.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("flashes", 1)
        for n, v in (("latitude", -30.0), ("longitude", 22.2), ("flash_time", 1.0)):
            ds.createVariable(n, "f8", ("flashes",))[:] = [v]
    _table(tmp_path)
    assert lo.read_li_lfl(path).product == "mtg-li-lfl"
    with pytest.raises(ValueError, match="different products"):
        lo.read_flashes([path, tmp_path / "t.csv"])
