"""``--physics solar_sites`` / ``solar_history`` on the MPAS v8.4.2 suite route (woof.hex.mpasdiag.solar_sites_v842; CPU).

* The keys: taken from ``--physics`` into the driver configuration, never into a namelist; refused by name in a
  namelist, with a shortwave that has no direct/diffuse split, on the RRFS table and in the run modes the window
  cannot follow; off is the route as before.
* The history: the solar fields join the default output stream only with ``solar_history=1``.
* The window: on pools holding the same words as a WRF ``(ny, nx)`` state, the sidecar is the WRF route's, word for
  word; the start instant is never sampled and a step no history frame closes stays in the window.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasdiag import solar_sites_v842 as ss

SUITE = "convection_permitting"
#: An arbitrary point, no real site.
CENTRE = (35.00, -106.00)


def _sites(tmp_path, points):
    path = tmp_path / "sites.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "lat", "lon", "dc_kw", "ac_kw", "mount"])
        for n, (lat, lon) in enumerate(points):
            writer.writerow([f"block{n:02d}", f"{lat:.5f}", f"{lon:.5f}", 2500.0, 2000.0,
                             "single_axis" if n % 2 else "fixed"])
    return path


def _route(physics, *, namelist=None, suite=SUITE):
    from woof.hex.mpasphys.forecast_v842 import native_route
    return native_route(argparse.Namespace(physics_namelist=namelist, physics_suite=suite, physics=list(physics) or None,
                                           physics_mode=None, physics_correct_skip=None,
                                           physics_default_backend=None))[0]


def test_the_suite_route_takes_the_keys_from_physics(tmp_path):
    sites = _sites(tmp_path, [CENTRE])
    config = _route([f"solar_sites={sites}", "solar_history=1"])
    assert config.solar_output == ss.SolarConfig(sites=str(sites), history=True)
    assert config.receipt()["solar_output"] == {"solar_sites": str(sites), "solar_history": 1}
    assert ss.packages(config) == {ss.HISTORY_PACKAGE}
    assert not any(key.startswith("solar") for key in config.options)
    only = _route([f"solar_sites={sites}"])
    assert only.solar_output.sites and not only.solar_output.history and ss.packages(only) == set()
    # Off, however it is spelled, is the route as before.
    plain = _route([])
    for off in (["solar_sites=off"], ["solar_history=0"], ["solar_sites=off", "solar_history=0"]):
        assert _route(off).receipt() == plain.receipt()
    assert plain.solar_output is None and "solar_output" not in plain.receipt()


@pytest.mark.parametrize("physics, message", [
    (["solar_sites=/nonexistent/sites.csv"], "not a file"),
    (["solar_history=2"], r"0 \(off\) or 1"),
    (["solar_history=1", "config_radt_sw_scheme=off"], "RRTMG shortwave"),
    (["swint=1"], "Registry has no physics option"),
])
def test_bad_values_and_shortwaves_without_the_beams_are_refused(physics, message):
    with pytest.raises(ValueError, match=message):
        _route(physics)


def test_the_keys_in_a_namelist_are_refused_by_name(tmp_path):
    namelist = tmp_path / "namelist.atmosphere"
    namelist.write_text("&physics\n config_physics_suite='convection_permitting'\n/\n&woof\n solar_history=1\n/\n")
    with pytest.raises(ValueError, match="solar_history"):
        _route([], namelist=namelist, suite=None)


def test_the_rrfs_table_is_refused():
    config = SimpleNamespace(table_key="mpasphys_rrfs", selectors={"radiation_sw": "rrtmg_sw"})
    with pytest.raises(ValueError, match="mpasphys_rrfs physics table"):
        ss.configure(config, {"solar_history": "1"})


def test_run_modes_the_window_cannot_follow_are_refused():
    window = SimpleNamespace(solar_output=ss.SolarConfig(sites="/x.csv"))
    refusal = lambda config, **kw: ss.runtime_refusal(config, **{**dict(diagnostics=object(), moving=None,
                                                                       execution=None), **kw})
    assert refusal(window) is None
    assert refusal(window, moving=SimpleNamespace(fixed_mesh=True)) is None       # a checkpoint route moves nothing
    assert "moving region" in refusal(window, moving=SimpleNamespace())
    assert "same-host rank" in refusal(window, execution=object())
    # a checkpointed or resumed run of one card (features_v842.CyclingExecution)
    assert refusal(window, execution=SimpleNamespace(single_card=True),
                   moving=SimpleNamespace(fixed_mesh=True)) is None
    assert "output diagnostics" in refusal(window, diagnostics=None)
    history = SimpleNamespace(solar_output=ss.SolarConfig(history=True))
    assert refusal(history, execution=object(), diagnostics=None) is None          # plain Registry fields
    assert refusal(SimpleNamespace(solar_output=None), execution=object()) is None


def _layout(physics=()):
    from woof.hex.mpasphys import resolve_namelist
    from woof.hex.mpasphys.framework_backend_v842 import registry_source
    from woof.hex.mpasphys.pool_v842 import RegistryLayout
    text = f"&physics\n config_physics_suite='{SUITE}'\n/\n"
    config = ss.configure(resolve_namelist(text, default_backend="hex-cuda"),
                          dict(item.split("=", 1) for item in physics))
    dims = dict(nCells=10, nEdges=30, nVertices=20, nVertLevels=12, maxEdges=6, maxEdges2=12,
                vertexDegree=3, nSoilLevels=4, nOznLevels=59, nAerLevels=1, nMonths=12)
    return RegistryLayout(registry_source(), config, text, dims)


def test_the_history_fields_join_the_output_stream_only_with_the_key(tmp_path):
    from woof.hex.mpasphys.forecast_v842 import read_streams, write_default_streams
    from woof.hex.streams_v842 import _all_packages
    off, on = _layout(), _layout(["solar_history=1"])
    assert on.fields == off.fields                      # nothing new is allocated: they are Registry fields
    streams = {}
    for label, layout in (("off", off), ("on", on)):
        folder = tmp_path / label
        write_default_streams(layout, folder / "streams.atmosphere")
        streams[label] = {s.name: tuple(s.fields)
                          for s in read_streams(folder / "streams.atmosphere", layout)}
    added = [f for f in streams["on"]["output"] if f not in streams["off"]["output"]]
    assert set(added) <= set(ss.HISTORY) <= set(streams["on"]["output"]) and added
    assert {k: v for k, v in streams["on"].items() if k != "output"} == \
        {k: v for k, v in streams["off"].items() if k != "output"}
    assert ss.HISTORY_PACKAGE in _all_packages()


# ---------------------------------------------------------------------------
# the window against the WRF route
# ---------------------------------------------------------------------------
NY, NX, DT = 3, 4, 18.0
NC = NY * NX
START = datetime(2026, 6, 21, 18, 0, 0)


class _Owner:
    """ResidentOutputDiagnostics as the module sees it, on NumPy pools with one trailing garbage cell."""

    def __init__(self, tmp_path, mesh, *, frame_every, fields, lbcs=False, streams=("output",)):
        self.cp = np
        self.pool = {("mesh", k): v for k, v in mesh.items()}
        rows = [{"pool": "diag_physics", "pool_name": n} for n in fields]
        self.session = SimpleNamespace(config=SimpleNamespace(), layout=SimpleNamespace(
            dimensions={"nCellsSolve": NC}, configs={"config_apply_lbcs": lbcs}, fields=rows))
        self.dycore = SimpleNamespace(config=SimpleNamespace(config_dt=DT))
        due = lambda name, when: name == "output" and (when - START).total_seconds() % (frame_every * DT) == 0
        self.writer = SimpleNamespace(start=START, output=tmp_path / "mpas", alarms=SimpleNamespace(due=due),
                                      streams={n: SimpleNamespace(options={"type": "output"}) for n in streams})

    def authority(self, pool, name):
        return self.pool[pool, name]


def _mesh():
    jj, ii = np.meshgrid(np.arange(NY), np.arange(NX), indexing="ij")
    pad = lambda a: np.append(np.asarray(a, np.float32), np.float32(0.0))
    return {"latCell": pad(np.radians(CENTRE[0] + 0.027 * jj.reshape(-1))),
            "lonCell": pad(np.radians(CENTRE[1] + 0.033 * ii.reshape(-1))),
            "areaCell": pad(np.full(NC, 9.0e6)), "bdyMaskCell": np.zeros(NC + 1, np.int32)}


#: diag_physics name -> (PhysicsDriver name, low, high)
WORDS = {"swdnb": ("swdown", 0.0, 900.0), "swddni": ("dni", 0.0, 950.0), "swddif": ("dif", 10.0, 300.0),
         "swdnbc": ("swdownc", 0.0, 1000.0), "t2m": ("t2", 270.0, 305.0), "u10": ("u10", -8.0, 8.0),
         "v10": ("v10", -8.0, 8.0), "sfc_albedo": ("albedo", 0.1, 0.3)}


def _step(module, step):
    """ResidentOutputDiagnostics.before_write's order for one step."""
    module.begin(step, START + timedelta(seconds=step * DT))
    module.update()
    module.compute()


@pytest.mark.parametrize("snow", [True, False])
def test_the_sidecar_is_the_wrf_routes_word_for_word(tmp_path, snow):
    import netCDF4

    from woof.core.solar_sites_diag import SolarSitesDiagnostic
    from woof.io.history_selection import parse_solar_sites

    mesh, picks = _mesh(), [5, 2, 11]
    lat, lon = np.degrees(mesh["latCell"][:NC]), np.degrees(mesh["lonCell"][:NC])
    path = _sites(tmp_path, [(lat[c] + 0.001, lon[c] - 0.001) for c in picks])
    owner = _Owner(tmp_path, mesh, frame_every=4, fields=[*WORDS, *(["snownc"] if snow else [])])
    module = ss.SolarSitesModule(owner, ss.SolarConfig(sites=str(path)))
    module.setup()
    assert [row[4] for row in module.sites.rows] == picks
    request = parse_solar_sites({"solar_sites": str(path)}, source="test")
    wrf = SolarSitesDiagnostic(request, [(r[0], r[1], r[2], c // NX, c % NX, *r[5:])
                                         for r, c in zip(module.sites.rows, picks)], grid_id=1)
    rng = np.random.default_rng(11)
    snownc = np.zeros(NC + 1, np.float32)
    files = []
    for step in range(10):
        words = {name: rng.uniform(lo, hi, NC + 1).astype(np.float32) for name, (_, lo, hi) in WORDS.items()}
        if snow:
            snownc = (snownc + rng.uniform(0.0, 0.2, NC + 1)).astype(np.float32)
        owner.pool.update({("diag_physics", k): v for k, v in words.items()})
        owner.pool["diag_physics", "snownc"] = snownc
        _step(module, step)
        if step:                                         # the start instant is no step
            grid = {WORDS[n][0]: v[:NC].reshape(NY, NX) for n, v in words.items()}
            physics = SimpleNamespace(radiation_active=True, swint=None, fields=grid, surface_dni=grid.pop("dni"),
                                      surface_dif=grid.pop("dif"),
                                      microphysics=SimpleNamespace(snownc=snownc[:NC].reshape(NY, NX)))
            wrf.on_step(SimpleNamespace(physics=physics), DT)
        if step and step % 4 == 0:
            files.append(wrf.close_interval(None, valid_time=START + timedelta(seconds=step * DT),
                                            output_dir=tmp_path / "wrf", grid_id=1))
    assert len(files) == 2 and [f.name for f in files] == sorted(p.name for p in (tmp_path / "mpas").iterdir())
    assert module.receipt() == {"sites": 3, "stream": "output",
                                "files": {str(f.stem)[len("solar_d01_"):]: str(tmp_path / "mpas" / f.name)
                                          for f in files}}
    # Step 9 closed nothing: it waits for the next frame.
    assert module.sites.diagnostic.window_steps == 1
    for reference in files:
        with netCDF4.Dataset(tmp_path / "mpas" / reference.name) as a, netCDF4.Dataset(reference) as b:
            assert set(a.variables) == set(b.variables) >= {"GHI", "DNI", "DHI", "GHI_CLEAR", "PAC", "ENERGY_AC"}
            assert a.dimensions["sample"].size == 4 and np.asarray(a["PAC"][:]).max() > 0.0
            for name in set(a.variables) - {"grid_j", "grid_i"}:
                x, y = np.asarray(a[name][:]), np.asarray(b[name][:])
                assert x.dtype == y.dtype and np.array_equal(x, y), name
            assert a.swint_opt == b.swint_opt == 0


def test_a_resumed_window_writes_the_straight_runs_files(tmp_path):
    """Sealed inside a window, after one frame: the samples, the panels' snow and the last snow total carry on."""
    import netCDF4
    import pickle

    mesh = _mesh()
    lat, lon = np.degrees(mesh["latCell"][:NC]), np.degrees(mesh["lonCell"][:NC])
    path = _sites(tmp_path, [(lat[c], lon[c]) for c in (5, 2)])

    def build(name):
        (tmp_path / name).mkdir()
        owner = _Owner(tmp_path / name, mesh, frame_every=4, fields=[*WORDS, "snownc"])
        module = ss.SolarSitesModule(owner, ss.SolarConfig(sites=str(path)))
        module.setup()
        assert owner.session.solar_sites is module
        return owner, module

    def run(owner, module, steps):
        for step in steps:
            rng = np.random.default_rng(step)
            for name, (_, lo, hi) in WORDS.items():
                owner.pool["diag_physics", name] = rng.uniform(lo, hi, NC + 1).astype(np.float32)
            owner.pool["diag_physics", "snownc"] = np.full(NC + 1, 0.3 * step, np.float32)
            _step(module, step)

    straight, sealed, resumed = build("straight"), build("sealed"), build("resumed")
    run(*straight, range(9))
    run(*sealed, range(7))
    state = pickle.loads(pickle.dumps(sealed[1].restart_state()))
    assert state["window_steps"] == 2 and state["last_snownc"] is not None
    resumed[1].restore(state)
    run(*resumed, (7, 8))
    assert resumed[1].receipt()["window_from_checkpoint"] is True
    name = "solar_d01_2026-06-21_18:02:24.nc"
    with netCDF4.Dataset(tmp_path / "straight" / "mpas" / name) as a, \
            netCDF4.Dataset(tmp_path / "resumed" / "mpas" / name) as b:
        assert set(a.variables) == set(b.variables)
        for field in a.variables:
            x, y = (np.ma.getdata(d[field][:]) for d in (a, b))
            assert (x.tolist() == y.tolist() if x.dtype == object else x.tobytes() == y.tobytes()), field
    # other sites, or a checkpoint written without them: a fresh window
    for saved in (None, {**state, "sites": []}):
        fresh = build(f"fresh{saved is None}")[1]
        fresh.restore(saved)
        assert fresh.receipt()["window_from_checkpoint"] is False and fresh.sites.diagnostic.window_steps == 0


@pytest.mark.parametrize("service, option, source, extra", [
    ("swint_sw", 1, "swint fit every step", "DNI"), ("farms_sw", 2, "FARMS every step", "GHI_FARMS")])
def test_the_sidecar_names_the_every_step_shortwave(tmp_path, service, option, source, extra):
    import netCDF4

    mesh = _mesh()
    path = _sites(tmp_path, [(np.degrees(mesh["latCell"][5]), np.degrees(mesh["lonCell"][5]))])
    owner = _Owner(tmp_path, mesh, frame_every=2, fields=list(WORDS))
    owner.session.config.service_backends = {service: "hex-cuda"}
    module = ss.SolarSitesModule(owner, ss.SolarConfig(sites=str(path)))
    module.setup()
    owner.pool.update({("diag_physics", n): np.full(NC + 1, hi, np.float32) for n, (_, _, hi) in WORDS.items()})
    for step in range(3):
        _step(module, step)
    with netCDF4.Dataset(next((tmp_path / "mpas").iterdir())) as d:
        assert d.swint_opt == option and d.irradiance_between_radiation_calls == source and extra in d.variables


def test_a_boundary_site_and_a_run_without_frames_are_refused(tmp_path):
    from woof.windfarm.cells import CellPlacementRefused

    mesh = _mesh()
    mesh["bdyMaskCell"][7] = 3
    lat, lon = np.degrees(mesh["latCell"]), np.degrees(mesh["lonCell"])
    config = ss.SolarConfig(sites=str(_sites(tmp_path, [(lat[7], lon[7])])))
    with pytest.raises(CellPlacementRefused, match="boundary columns"):
        ss.SolarSitesModule(_Owner(tmp_path, mesh, frame_every=4, fields=WORDS, lbcs=True), config).setup()
    ss.SolarSitesModule(_Owner(tmp_path, mesh, frame_every=4, fields=WORDS), config).setup()   # a global mesh has no zone
    with pytest.raises(ValueError, match="history frames"):
        ss.SolarSitesModule(_Owner(tmp_path, mesh, frame_every=4, fields=WORDS, streams=("surface",)), config).setup()
