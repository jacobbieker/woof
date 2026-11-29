"""PV power at listed solar sites ([output] solar_sites, NOT WRF).

CPU tier: the key and its default-off byte identity, the every-step
gather (the model's own words at each site's nearest cell), the sample
times and step weights, the PV conversion against
woof.solarfarm.system.simulate called directly, the sidecar, the registry and
the writer set's ownership of the window.  The device tier (the same code
on CuPy / the MLX facade, and real dycore steps) is
tests/test_solar_sites_diag_gpu.py.  Every site is synthetic.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import interval_diagnostics
from woof.core import solar_sites_diag as sd
from woof.io.history_selection import (HistorySelection,
                                       SolarSitesConfigError,
                                       SolarSitesRequest)

REPO = Path(__file__).resolve().parents[1]

HEADER = "name,lat,lon,dc_kw,ac_kw,mount,tilt,azimuth\n"
ROWS = ("pv-a,35.02,-106.02,5000,4000,single_axis,,\n"
        "pv-b,35.03,-106.04,2000,1600,fixed,25,180\n")


def _sites(tmp_path, rows=ROWS, header=HEADER):
    path = tmp_path / "sites.csv"
    path.write_text(header + rows)
    return path


def _latlon(ny, nx):
    lat = 35.0 + 0.01 * np.arange(ny)[:, None] + 0.0 * np.arange(nx)
    lon = -106.06 + 0.01 * np.arange(nx)[None, :] + 0.0 * np.arange(ny)[:, None]
    return lat.astype(np.float32), lon.astype(np.float32)


def _state(ny=7, nx=8, *, seed=0, farms=False):
    rng = np.random.default_rng(seed)

    def plane(lo, hi):
        return rng.uniform(lo, hi, (ny, nx)).astype(np.float32)

    fields = {"swdown": plane(0, 1000), "t2": plane(270, 310),
              "u10": plane(-8, 8), "v10": plane(-8, 8),
              "albedo": plane(0.1, 0.3)}
    if farms:
        fields.update(swdown2=plane(0, 1000), swddni2=plane(0, 900),
                      swddif2=plane(0, 400))
    physics = SimpleNamespace(
        fields=fields, radiation_active=True, swint=None,
        surface_dni=plane(0, 900), surface_dif=plane(0, 400),
        radiation_coszen=plane(0, 1),
        microphysics=SimpleNamespace(snownc=plane(0, 2)))
    return SimpleNamespace(u=np.zeros((2, ny, nx + 1), np.float32),
                           ht=np.zeros((ny, nx), np.float32),
                           physics=physics)


def _attach(tmp_path, state, **kw):
    selection = HistorySelection.from_mapping(
        {"solar_sites": str(_sites(tmp_path, **kw))})
    ny, nx = state.ht.shape
    lat, lon = _latlon(ny, nx)
    return sd.attach_solar_sites(state, selection, nx=nx, ny=ny, dx=1000.0,
                                 dy=1000.0, grid_id=2,
                                 latlon=lambda: (lat, lon))


def _refresh(state, seed):
    """New field words in place (a model step)."""
    fresh = _state(*state.ht.shape, seed=seed,
                   farms="swdown2" in state.physics.fields)
    for key, value in fresh.physics.fields.items():
        state.physics.fields[key][...] = value
    for name in ("surface_dni", "surface_dif"):
        getattr(state.physics, name)[...] = getattr(fresh.physics, name)
    state.physics.microphysics.snownc[...] = \
        fresh.physics.microphysics.snownc


# ---------------------------------------------------------------------------
# the key
# ---------------------------------------------------------------------------

def test_solar_sites_is_off_by_default():
    assert HistorySelection().solar_sites is None
    assert HistorySelection.from_mapping({}).solar_sites is None
    assert "solar_sites" not in HistorySelection().spelling()


def test_the_key_reads_a_file_relative_to_the_config(tmp_path):
    _sites(tmp_path)
    selection = HistorySelection.from_mapping({"solar_sites": "sites.csv"},
                                              base_dir=tmp_path)
    request = selection.solar_sites
    assert isinstance(request, SolarSitesRequest)
    assert request.source == str((tmp_path / "sites.csv").resolve())
    assert [s.id for s in request.systems] == ["pv-a", "pv-b"]
    assert "solar_sites=2" in selection.spelling()


@pytest.mark.parametrize("value, match", [
    (True, "must be the path of a PV system CSV"),
    ("", "must be the path of a PV system CSV"),
    ("missing.csv", "is not a file"),
])
def test_a_bad_key_value_is_refused(tmp_path, value, match):
    with pytest.raises(SolarSitesConfigError, match=match):
        HistorySelection.from_mapping({"solar_sites": value},
                                      base_dir=tmp_path)


def test_a_bad_file_is_refused_at_config_time(tmp_path):
    path = _sites(tmp_path, rows="a,35,-106,-5,,fixed,25,180\n")
    with pytest.raises(SolarSitesConfigError, match="solar_sites of <config>"):
        HistorySelection.from_mapping({"solar_sites": str(path)})


def test_the_output_key_table_declares_the_key():
    from woof.config import declared_key_rows
    from woof.io.history_selection import DOMAIN_OUTPUT_KEYS, OUTPUT_KEYS

    assert "solar_sites" in OUTPUT_KEYS and "solar_sites" in DOMAIN_OUTPUT_KEYS
    assert declared_key_rows()["output"]["solar_sites"]["default"] is None


def test_an_output_block_that_does_not_ask_keeps_its_public_bytes(tmp_path):
    from woof.experiment import _public_config_value

    assert "solar_sites" not in _public_config_value(HistorySelection())
    on = _public_config_value(HistorySelection.from_mapping(
        {"solar_sites": str(_sites(tmp_path))}))
    assert on["solar_sites"]["systems"][0]["id"] == "pv-a"


def test_every_hook_is_wired_where_the_window_needs_it():
    wrfout = (REPO / "woof/io/wrfout.py").read_text(encoding="utf-8")
    assert "_attach_solar_sites(node, case" in wrfout
    assert "self._ensure_solar_sites(node)" in wrfout
    for path in ("woof/runtime.py", "woof/offline_child_run.py"):
        assert "attach_solar_sites(" in (REPO / path).read_text(
            encoding="utf-8")
    batch = (REPO / "woof/ensemble/prepared_batch.py").read_text(
        encoding="utf-8")
    assert "solar sites fold in the original dycore epilogue" in batch
    regional = (REPO / "woof/regional_preparation.py").read_text(
        encoding="utf-8")
    assert "selection.pop('solar_sites', None)" in regional


# ---------------------------------------------------------------------------
# the window
# ---------------------------------------------------------------------------

def test_attach_is_off_unless_asked_and_refuses_a_streamed_domain(tmp_path):
    state = _state()
    lat, lon = _latlon(7, 8)
    assert sd.attach_solar_sites(state, HistorySelection(), nx=8, ny=7,
                                 dx=1e3, dy=1e3, grid_id=1) is None
    selection = HistorySelection.from_mapping(
        {"solar_sites": str(_sites(tmp_path))})
    with pytest.raises(sd.SolarSitesUnsupportedRoad, match="streamed"):
        sd.attach_solar_sites(state, selection, nx=8, ny=7, dx=1e3, dy=1e3,
                              grid_id=1, latlon=lambda: (lat, lon),
                              streamed=True)


def test_sites_outside_the_domain_are_listed_not_sampled(tmp_path):
    rows = ROWS + "pv-far,40.0,-70.0,1000,800,fixed,20,180\n"
    diag = _attach(tmp_path, _state(), rows=rows)
    assert [s.id for s in diag.systems] == ["pv-a", "pv-b"]
    assert diag.outside == ("pv-far",)


@pytest.mark.parametrize("farms", [False, True])
def test_every_step_records_the_models_own_words(tmp_path, farms):
    state = _state(farms=farms)
    diag = _attach(tmp_path, state)
    j = np.array([r[3] for r in diag.rows])
    i = np.array([r[4] for r in diag.rows])
    expected = []
    for step in range(4):
        _refresh(state, 100 + step)
        diag.on_step(state, 12.0)
        sources = sd.surface_sources(state)
        expected.append({k: v[j, i].copy() for k, v in sources.items()
                         if v is not None})
    samples = diag.window_samples(datetime(2023, 6, 21, 18, 0, 48))
    assert diag.swint_opt == (2 if farms else 0)
    assert ("GHI_FARMS" in diag.names) == farms
    for name in diag.names:
        got = samples["fields"][name]
        want = np.stack([e[name] for e in expected])
        assert got.dtype == np.float32
        assert np.array_equal(got, want), name
    assert np.array_equal(samples["fields"]["DNI"][0],
                          expected[0]["DNI"])
    # Each sample is stamped with its step's START.
    assert list(samples["times"]) == [
        np.datetime64(datetime(2023, 6, 21, 18, 0, 0) + timedelta(seconds=s),
                      "ns") for s in (0, 12, 24, 36)]
    assert list(samples["dt"]) == [12.0] * 4


def test_the_window_reads_state_and_writes_nothing_of_it(tmp_path):
    state = _state()
    diag = _attach(tmp_path, state)
    before = {k: v.copy() for k, v in state.physics.fields.items()}
    diag.on_step(state, 10.0)
    for key, value in state.physics.fields.items():
        assert np.array_equal(value, before[key])


def test_a_scheme_without_a_direct_split_is_refused_by_name(tmp_path):
    state = _state()
    state.physics.surface_dni = state.physics.surface_dif = None
    diag = _attach(tmp_path, state)
    with pytest.raises(sd.SolarSitesError, match="DNI, DHI"):
        diag.on_step(state, 10.0)


def test_the_sidecar_is_the_pv_model_of_the_recorded_series(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.solarfarm import simulate

    state = _state()
    diag = _attach(tmp_path, state)
    steps = (20.0, 20.0, 15.0, 25.0)
    for k, dt in enumerate(steps):
        _refresh(state, 200 + k)
        diag.on_step(state, dt)
    valid = datetime(2023, 6, 21, 19, 0, 0)
    samples = diag.window_samples(valid)
    path = diag.close_interval(state, valid_time=valid, output_dir=tmp_path,
                               grid_id=2)
    assert path.name == "solar_d02_2023-06-21_19:00:00.nc"
    assert diag.window_steps == 0 and diag.window_s == 0.0
    dt = np.array(steps)
    with netCDF4.Dataset(path) as ds:
        assert ds.wrf_equivalent.startswith("none")
        assert list(ds["site_name"][:]) == ["pv-a", "pv-b"]
        assert np.array_equal(ds["step_seconds"][:], dt)
        for k, system in enumerate(diag.systems):
            f = {n: samples["fields"][n][:, k].astype(np.float64)
                 for n in diag.names}
            snowfall = np.zeros(len(steps))
            snowfall[1:] = np.maximum(np.diff(f["SNOWNC"]), 0.0)
            want = simulate(system, samples["times"], f["GHI"], f["DNI"],
                            f["DHI"], f["T2"] - 273.15,
                            np.hypot(f["U10"], f["V10"]), albedo=f["ALBEDO"],
                            snowfall=snowfall)
            assert np.array_equal(ds["PAC"][:, k], want["ac_w"])
            assert np.array_equal(ds["POA_GLOBAL"][:, k], want["poa_global"])
            mean = np.sum(want["ac_w"] * dt) / np.sum(dt)
            assert ds["PAC_MEAN"][k] == mean
            assert ds["ENERGY_AC"][k] == np.sum(want["ac_w"] * dt) / 3600.0
        farm = np.sum(np.stack([ds["PAC"][:, k] for k in range(2)], 1), 1)
        assert np.array_equal(ds["PAC_FARM"][:], farm)


def test_a_window_with_no_step_writes_nothing(tmp_path):
    state = _state()
    diag = _attach(tmp_path, state)
    assert diag.close_interval(state, valid_time=datetime(2023, 6, 21),
                               output_dir=tmp_path, grid_id=2) is None
    assert not list(tmp_path.glob("solar_d02_*.nc"))


def test_registry_dispatches_and_refuses_unsupported_publishers(tmp_path):
    state = _state()
    diag = _attach(tmp_path, state)
    assert interval_diagnostics.get(state, sd.DIAGNOSTIC_NAME) is diag
    interval_diagnostics.step(state, SimpleNamespace(dt=10.0))
    assert diag.window_steps == 1
    assert interval_diagnostics.history_fields(state) == {}
    with pytest.raises(sd.SolarSitesUnsupportedRoad, match="ensemble"):
        interval_diagnostics.refuse_unsupported_publisher(
            state, "this run captures ensemble members")


def _writer_set(selection, state):
    from woof.io.wrfout import PerDomainWrfoutWriters

    ny, nx = state.ht.shape
    lat, lon = _latlon(ny, nx)
    writers = PerDomainWrfoutWriters.__new__(PerDomainWrfoutWriters)
    writers.history_selection = selection
    writers._auxiliary = SimpleNamespace(drain=lambda *gid: None)
    node = SimpleNamespace(
        state=state, grid=SimpleNamespace(latlon_mass=lambda: (lat, lon)),
        cfg=SimpleNamespace(grid_id=2, output=None,
                            run=SimpleNamespace(nx=nx, ny=ny, dx=1000.0,
                                                dy=1000.0)))
    writers.model = SimpleNamespace(_prepared_by_grid_id={2: SimpleNamespace()},
                                    node=lambda gid: node)
    return writers, node


def test_a_replaced_state_is_reattached_only_when_nothing_was_recorded(
        tmp_path):
    selection = HistorySelection.from_mapping(
        {"solar_sites": str(_sites(tmp_path))})
    writers, node = _writer_set(selection, _state())
    writers._ensure_solar_sites(node)
    first = interval_diagnostics.get(node.state, sd.DIAGNOSTIC_NAME)
    assert first is not None
    node.state = _state()
    writers._ensure_solar_sites(node)
    second = interval_diagnostics.get(node.state, sd.DIAGNOSTIC_NAME)
    assert second is not None and second is not first
    second.on_step(node.state, 10.0)
    node.state = _state()
    with pytest.raises(sd.SolarSitesError, match="replaced"):
        writers._ensure_solar_sites(node)


def test_relocation_is_refused_when_a_window_was_attached(tmp_path):
    selection = HistorySelection.from_mapping(
        {"solar_sites": str(_sites(tmp_path))})
    writers, node = _writer_set(selection, _state())
    writers._ensure_solar_sites(node)
    node.state = _state()
    with pytest.raises(sd.SolarSitesUnsupportedRoad, match="relocated"):
        writers.refresh_domain(2, grid=None, static_fields=None)


def test_snowfall_carries_across_windows(tmp_path, monkeypatch):
    import woof.solarfarm as solarfarm

    seen = []

    def fake(system, times, *args, snowfall=None, snow_state=None, **kw):
        seen.append(None if snowfall is None else snowfall.copy())
        n = len(times)
        out = {key: np.zeros(n) for key, *_ in sd.PV_SERIES}
        out.update(methods={}, snow_state=None)
        return out

    monkeypatch.setattr(solarfarm, "simulate", fake)
    state = _state()
    diag = _attach(tmp_path, state)
    snow = state.physics.microphysics.snownc
    j, i = diag.rows[0][3], diag.rows[0][4]
    for window, levels in enumerate(((1.0, 1.5), (2.5, 2.5))):
        for level in levels:
            snow[...] = level
            diag.on_step(state, 10.0)
        diag.convert(diag.window_samples(datetime(2023, 1, 1, 0, window)))
        diag.series.reset()
    assert snow[j, i] == 2.5
    assert np.array_equal(seen[0], [0.0, 0.5])
    assert np.array_equal(seen[2], [1.0, 0.0])
