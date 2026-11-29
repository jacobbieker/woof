"""Hex's solar physics and window on the device (CUDA; Metal under WOOF_BACKEND=mlx).

``--physics swint_opt=1`` reaches hex's generic column seam as an engine
setting: the seam's ``PhysicsDriver`` builds WRF's swint carrier
(:class:`woof.core.swint.ShortwaveInterpolation`) on its ``(1, ncol)``
columns.  These tests hold it to the WRF route on identical inputs:

* swint, word for word: at every step of a run with RTE+RRTMGP every five
  steps, the seam's SWDOWN, SWDDIR, SWDDNI, SWDDIF and GSW are bitwise
  (a) the WRF-route carrier's on a ``(2, ncol/2)`` grid replayed with the
  inputs the seam's radiation calls handed its carrier, and (b) the NumPy
  twins of WRF v4.6.1's ``update_swinterp_parameters`` /
  ``interp_sw_radiation`` (themselves word for word against compiled WRF
  v4.6.1 in tests/test_swint_interpolation.py), fed the kernel's own
  per-step zenith cosine;
* swint off is the seam as before, byte for byte: ``swint_opt = 0`` and no
  key at all leave every driver field identical;
* RTE+RRTMGP is a native direct/diffuse scheme on hex: it declares the
  surface direct beam and lit columns get a nonzero SWDDIR of their own;
* the per-site window (``--physics solar_sites``) records, on the device,
  exactly the host words of the sampled columns, and its sidecar is the
  NumPy road's byte for byte.
"""
from __future__ import annotations

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]

NCOL, RADT, NSTEPS = 8, 300.0, 16


def _cases():
    from tests import mpas_column_physics_cases as cases
    return cases


def _physics(**extra):
    physics = dict(_cases().selections()["radiation.rte-rrtmgp"])
    physics["ra_rrtmg_variant"] = "rte-rrtmgp"
    physics.update(extra)
    return physics


def _seam(physics):
    from woof.core import mpas_column_suite as suite

    cases = _cases()
    lat = np.linspace(33.0, 37.0, NCOL)
    lon = np.linspace(-104.0, -100.0, NCOL)
    plan = suite.column_physics_plan(physics, n_levels=cases.NZ, dt=cases.DT,
                                     radiation_seconds=RADT, surface_pbl_seconds=cases.DT)
    return suite.run_mpas_column_physics(
        physics=physics, n_levels=cases.NZ, n_columns=NCOL, dt=cases.DT,
        radiation_seconds=RADT, surface_pbl_seconds=cases.DT,
        start_time=cases.START.replace(hour=18), latitude_deg=lat, longitude_deg=lon,
        terrain_height_m=np.zeros(NCOL, np.float32),
        z_interface_nominal_m=np.linspace(0.0, cases.ZTOP, cases.NZ + 1),
        p_top_pa=cases.P_TOP, dx_m=3000.0, cell_area_m2=np.full(NCOL, 9.0e6),
        surface=cases.surface(plan, NCOL), statics=cases.statics(plan, NCOL))


def _step(seam, after=None):
    import cupy as cp

    fields, species = _cases().profile(cp, seam.plan, NCOL)
    seam.run_phase1(dt=_cases().DT, u=fields["u"], v=fields["v"], theta=fields["theta"],
                    pressure=fields["pressure"], pressure_interface=fields["pressure_interface"],
                    z_interface=fields["z_interface"], w=fields["w"], rho_dry=fields["rho_dry"],
                    species=species)
    seam.run_phase2(theta=fields["theta"], pressure=fields["pressure"],
                    z_interface=fields["z_interface"], w=fields["w"], rho_dry=fields["rho_dry"],
                    species=species)
    if after is not None:
        after()


def _host(value):
    import cupy as cp
    return np.array(cp.asnumpy(value), dtype=np.float32, copy=True).reshape(-1)


OUT = ("swdown", "swddir", "swddni", "swddif", "gsw")


def _live_albedo(fields):
    return fields["albsol"] if "albsol" in fields else fields["albedo"]


def test_swint_on_the_seam_is_the_wrf_route_word_for_word():
    import cupy as cp

    from woof.core.swint import (STATE_FIELDS, ShortwaveInterpolation, interp_sw_radiation,
                                 update_swinterp_parameters)

    seam = _seam(_physics(swint_opt=1))
    driver = seam._driver
    carrier = driver.swint
    assert isinstance(carrier, ShortwaveInterpolation) and carrier.shape == (1, NCOL)
    # RTE+RRTMGP computes the surface direct beam itself (woof/core/rrtmgp.py
    # supplies_surface_direct): the fit runs on the scheme's SWDDIR.
    assert getattr(driver.radiation_callable, "supplies_surface_direct", False) is True

    calls = []
    radiation_step, between_calls = carrier.radiation_step, carrier.between_calls

    def spy_radiation(fields, *, coszen, swddir, elapsed_seconds, albedo=None):
        record = {"kind": "radiation", "t": float(elapsed_seconds), "swdown": _host(fields["swdown"]),
                  "coszen": _host(coszen), "swddir": None if swddir is None else _host(swddir),
                  "albedo_arg": _host(fields["albedo"] if albedo is None else albedo),
                  "albedo": _host(_live_albedo(fields))}
        radiation_step(fields, coszen=coszen, swddir=swddir, elapsed_seconds=elapsed_seconds, albedo=albedo)
        record["coszen_loc"] = _host(carrier._coszen_loc)
        record["out"] = {name: _host(fields[name]) for name in OUT}
        calls.append(record)

    def spy_between(fields, *, elapsed_seconds):
        record = {"kind": "between", "t": float(elapsed_seconds), "albedo": _host(_live_albedo(fields))}
        between_calls(fields, elapsed_seconds=elapsed_seconds)
        record["coszen_loc"] = _host(carrier._coszen_loc)
        record["out"] = {name: _host(fields[name]) for name in OUT}
        calls.append(record)

    carrier.radiation_step, carrier.between_calls = spy_radiation, spy_between
    published = []
    for _ in range(NSTEPS):
        _step(seam, after=lambda: published.append({name: _host(driver.fields[name]) for name in OUT}))

    kinds = [c["kind"] for c in calls]
    assert len(calls) == NSTEPS and kinds.count("radiation") == 4
    assert [c["t"] for c in calls if c["kind"] == "radiation"] == [0.0, 300.0, 600.0, 900.0]
    # What the seam publishes after the step is what swint wrote.
    for call, after in zip(calls, published):
        for name in OUT:
            assert np.array_equal(call["out"][name].view(np.uint32), after[name].view(np.uint32)), name
    lit = calls[-1]["out"]["swddir"] > 0.0
    assert lit.all(), "every column is lit at 18Z over 33-37N, 104-100W"
    # Every step moves the surface shortwave (held under swint_opt = 0).
    swdown = np.stack([c["out"]["swdown"] for c in calls])
    assert (np.diff(swdown, axis=0) != 0.0).any(axis=1).all()

    # (a) The WRF-route carrier on a (2, ncol/2) grid, replayed.
    shape = (2, NCOL // 2)
    lat, lon = (_host(getattr(carrier, name)).reshape(shape) for name in ("latitude_deg", "longitude_deg"))
    wrf = ShortwaveInterpolation(start_time=carrier.start_time, latitude_deg=lat, longitude_deg=lon,
                                 shape=shape, generation=carrier.solar_generation)
    ref = {name: cp.zeros(shape, dtype=cp.float32) for name in (*STATE_FIELDS, "swdown", "gsw", "albedo")}

    def dev(values):
        return cp.asarray(np.ascontiguousarray(values.reshape(shape)))

    # (b) The NumPy twins: the fit state, zeroed as at itimestep 1.
    twin = {name: np.zeros(NCOL, np.float32) for name in
            ("swddir_ref", "bb", "bx", "swdown_ref", "gg", "gx", "coszen_ref")}
    for n, call in enumerate(calls):
        ref["albedo"][...] = dev(call["albedo"])
        if call["kind"] == "radiation":
            ref["swdown"][...] = dev(call["swdown"])
            wrf.radiation_step(ref, coszen=dev(call["coszen"]),
                               swddir=None if call["swddir"] is None else dev(call["swddir"]),
                               elapsed_seconds=call["t"], albedo=dev(call["albedo_arg"]))
            update_swinterp_parameters(
                call["coszen"], call["coszen_loc"],
                np.zeros(NCOL, np.float32) if call["swddir"] is None else call["swddir"], call["swdown"],
                twin["swddir_ref"], twin["bb"], twin["bx"], twin["swdown_ref"], twin["gg"], twin["gx"],
                twin["coszen_ref"])
        else:
            wrf.between_calls(ref, elapsed_seconds=call["t"])
        assert np.array_equal(_host(wrf._coszen_loc).view(np.uint32), call["coszen_loc"].view(np.uint32)), n
        twins = dict(zip(("swdown", "swddir", "swddni", "swddif", "gsw"), interp_sw_radiation(
            twin["coszen_ref"], call["coszen_loc"], twin["swddir_ref"], twin["bb"], twin["bx"],
            twin["swdown_ref"], twin["gg"], twin["gx"], call["albedo"])))
        for name in OUT:
            seam_words = call["out"][name].view(np.uint32)
            assert np.array_equal(_host(ref[name]).view(np.uint32), seam_words), (n, call["kind"], name)
            assert np.array_equal(twins[name].view(np.uint32), seam_words), (n, call["kind"], name)


def test_swint_off_is_the_seam_as_before_byte_for_byte():
    import cupy as cp

    runs = []
    for physics in (_physics(), _physics(swint_opt=0)):
        seam = _seam(physics)
        assert seam._driver.swint is None
        for _ in range(7):
            _step(seam)
        runs.append({name: cp.asnumpy(value).tobytes() for name, value in seam._driver.fields.items()
                     if hasattr(value, "dtype")})
    assert runs[0].keys() == runs[1].keys()
    assert [name for name in runs[0] if runs[0][name] != runs[1][name]] == []


def _sites(tmp_path, seam):
    lat = np.linspace(33.0, 37.0, NCOL)
    lon = np.linspace(-104.0, -100.0, NCOL)
    path = tmp_path / "sites.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "lat", "lon", "dc_kw", "ac_kw", "mount"])
        for n, c in enumerate((1, 4, 6)):
            writer.writerow([f"block{n}", f"{lat[c] + 0.01:.5f}", f"{lon[c] - 0.01:.5f}", 5000.0, 4000.0,
                             "single_axis"])
    from woof.io.history_selection import parse_solar_sites
    from woof.windfarm.cells import CellPlacement

    request = parse_solar_sites({"solar_sites": str(path)}, source="test")
    placement = CellPlacement(latitude_deg=lat, longitude_deg=lon, area_m2=np.full(NCOL, 9.0e6),
                              interior=np.ones(NCOL, bool), nominal_dx_m=3000.0)
    return request, placement


def _host_driver(driver):
    """The driver's sampled state as host arrays (the NumPy road's input)."""
    import cupy as cp

    def host(value):
        return None if value is None else np.array(cp.asnumpy(value), copy=True)

    micro = getattr(driver, "microphysics", None)
    return SimpleNamespace(
        fields={name: host(value) for name, value in driver.fields.items() if hasattr(value, "dtype")},
        radiation_active=driver.radiation_active, swint=driver.swint,
        surface_dni=host(getattr(driver, "surface_dni", None)),
        surface_dif=host(getattr(driver, "surface_dif", None)),
        radiation_coszen=host(getattr(driver, "radiation_coszen", None)),
        microphysics=None if micro is None else SimpleNamespace(snownc=host(getattr(micro, "snownc", None))))


@pytest.mark.parametrize("swint", [0, 1])
def test_the_device_window_is_the_host_window_word_for_word(tmp_path, swint):
    import cupy as cp
    import netCDF4

    from woof.hex.solar_sites import HexSolarSites, hook

    seam = _seam(_physics(swint_opt=swint))
    request, placement = _sites(tmp_path, seam)
    device = HexSolarSites(request, placement, xp=cp, device_id=int(cp.cuda.Device().id))
    host = HexSolarSites(request, placement)
    hook(seam, device)

    def mirror():
        host.observe(SimpleNamespace(_ncol=seam._ncol, _dt=seam._dt, _driver=_host_driver(seam._driver)))
        device.commit()
        host.commit()

    for _ in range(NSTEPS):
        _step(seam, after=mirror)
    assert device.diagnostic.series.xp is cp
    assert device.diagnostic.swint_opt == host.diagnostic.swint_opt == swint
    words = device.diagnostic.series.host()
    assert words.shape == (NSTEPS, len(device.diagnostic.names), 3)
    assert np.array_equal(words.view(np.uint32), host.diagnostic.series.host().view(np.uint32))
    ghi = words[:, device.diagnostic.names.index("GHI"), :]
    assert (ghi > 0.0).all()
    if swint:
        assert (np.diff(ghi, axis=0) != 0.0).all()
    else:
        # Held between radiation calls, as WRF holds it.
        assert (np.diff(ghi, axis=0) == 0.0).sum() >= NSTEPS - 4
    valid = "2026-10-03_18:16:00"
    a = device.close(valid_time=valid, output_dir=tmp_path / "device")
    b = host.close(valid_time=valid, output_dir=tmp_path / "host")
    with netCDF4.Dataset(a) as x, netCDF4.Dataset(b) as y:
        assert set(x.variables) == set(y.variables)
        for name in x.variables:
            assert np.array_equal(np.asarray(x[name][:]), np.asarray(y[name][:])), name
        assert float(x["PAC_FARM_MEAN"][...]) > 0.0
