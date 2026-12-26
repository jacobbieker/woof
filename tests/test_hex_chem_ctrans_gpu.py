"""chem_conv_tr = 1 (convection.grell) on hex columns, bitwise per column against the WRF path.

The hex chem step hands grelldrvct the same column bytes the WRF path's chem_step reads (the harness of
tests/test_hex_chem_wrf_gpu.py: the column-batch seam's columns, shuffled into a WRF grid), with the
column physics' time-averaged cumulus rain (the WRF PhysicsDriver's ``raincv_b``, which woof.hex.chem_backend
hands over in the driver's fields) under a Grell-Devenyi configuration.  Every row must match word for word, column by
column, at every step, and the transport must have moved something.
"""

from dataclasses import replace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import test_hex_chem_wrf_gpu as harness  # noqa: E402
from test_hex_chem_wrf_gpu import (  # noqa: E402
    DT, NCOL, START, _columns, _profile, _seam, _statics, _to_hex, _to_wrf, _wrf_load, _wrf_state)

#: 400 m layers: the harness's 20 levels over 16 km put grelldrvct's downdraft origin at or below its
#: third level (jmin <= 3, ierr 9), where no cloud forms.
NZ = 40

STEPS = 4
#: time-averaged convective rain RAINCV_B (mm per step) of the hex columns; two columns dry
RAIN = np.array([1.5, 0.0, 2.0, 0.8, 0.0, 3.0, 1.0, 0.5], dtype=np.float32)


def _runtime(seam, block, cu_physics):
    from woof.hex.chem_wrf import HexWrfChemistry, attach_solar_geometry, attach_statics
    raw = {"schema": "gpuwm-hex.chemistry/v1", "wrf_chem": block}
    runtime = HexWrfChemistry("chemistry.json", raw, "0" * 64, cfg=replace(seam._cfg, cu_physics=cu_physics),
                              area=np.full(NCOL, 2.25e8), nlev=NZ, ncells=NCOL, offset=0, start_time=START,
                              fnm=seam._state.fnm, fnp=seam._state.fnp, terrain=seam._state.ht)
    attach_statics(runtime, lat_deg=None, lon_deg=None, fields=_statics())
    lat, lon = np.linspace(20.0, 34.0, NCOL), np.linspace(-10.0, 5.0, NCOL)
    runtime.set_geography(lat, lon)
    attach_solar_geometry(runtime, lat_deg=lat, lon_deg=lon)
    return runtime


@pytest.fixture(autouse=True)
def _levels(monkeypatch):
    monkeypatch.setattr(harness, "NZ", NZ)


def _run(conv):
    from woof.core.chem_driver import chem_step
    block = {"chem_opt": 401, "dust_opt": 1, "wetscav_onoff": -1, "chem_conv_tr": conv}
    seam = _seam(False)
    inputs = _profile()
    # A stratosphere over the harness's moist column (20 K/km above 11 km): the cloud must find a top
    # below the model lid (cup_ktop, else ierr 5).
    z = cp.asarray(0.5 * (np.linspace(0.0, 16000.0, NZ + 1)[1:] + np.linspace(0.0, 16000.0, NZ + 1)[:-1]),
                   dtype=cp.float32)[:, None]
    inputs["theta"] += cp.maximum(z - np.float32(11000.0), np.float32(0.0)) * np.float32(0.02)
    state2 = {name: inputs[name].copy() for name in
              ("theta", "qv", "qc", "qr", "qi", "qs", "qg", "pressure", "rho_dry", "z_interface")}
    runtime = _runtime(seam, block, cu_physics=93)
    scalars = cp.zeros((len(runtime.rows), NZ, NCOL), dtype=cp.float32)
    # A dust column to move: the rows start from a profile, not from zero.
    for i in range(len(runtime.rows)):
        scalars[i] = cp.asarray((50.0 * (i + 1) * np.exp(-np.arange(NZ) / 3.0))[:, None]
                                * np.linspace(1.0, 2.0, NCOL)[None, :], dtype=cp.float32)
    wcfg = replace(runtime.cfg, ny=4, nx=6)
    wrf = _wrf_state(seam, wcfg)
    for i, row in enumerate(runtime.rows):
        getattr(wrf, row.state_attr)[...] = _to_wrf(scalars[i].reshape(NZ, 1, NCOL))
    rain = cp.asarray(RAIN.reshape(1, NCOL))
    history = []
    for step in range(1, STEPS + 1):
        seam.run_phase1(dt=DT, **inputs)
        seam.run_phase2(**state2)
        driver = seam._driver
        columns = _columns(inputs, state2)
        micro = getattr(driver, "microphysics", None)
        fields = {**driver.fields, "raincv_b": rain}
        runtime.step(scalars, columns, dt=DT, elapsed_seconds=step * DT, physics_fields=fields,
                     microphysics=micro)
        runtime.commit()
        _wrf_load(wrf, columns, {**fields, **runtime.geography}, micro)
        wrf.elapsed_seconds = (step - 1) * DT
        chem_step(wrf, wcfg, DT)
        history.append([(cp.asnumpy(scalars[i]), cp.asnumpy(_to_hex(getattr(wrf, row.state_attr))))
                        for i, row in enumerate(runtime.rows)])
    return runtime, history


@pytest.mark.gpu
def test_hex_convective_transport_is_the_wrf_paths_word_for_word():
    runtime, history = _run(1)
    assert "convection.grell" in runtime.table.processes
    for step, record in enumerate(history, 1):
        for row, (hexed, wrf) in zip(runtime.rows, record):
            assert np.array_equal(hexed.view(np.uint32), wrf.reshape(NZ, NCOL).view(np.uint32)), (step, row.name)
    _, off = _run(0)
    moved = np.zeros(NCOL, dtype=bool)
    for (on_row, _), (off_row, _) in zip(history[-1], off[-1]):
        moved |= (on_row != off_row).any(axis=0)
    # Convection moved the dust in some raining column and in no dry one.
    assert moved.any()
    assert not moved[RAIN == 0].any()


@pytest.mark.gpu
@pytest.mark.parametrize("block", [{"chem_opt": 401}, {"chem_opt": 401, "chem_conv_tr": 1}],
                         ids=["default", "explicit"])
def test_hex_refuses_convective_transport_with_no_cumulus_scheme_as_wrf_stops(block):
    # WRF 4.8.1 chemics_init.F:406 stops chem_conv_tr = 1 (its default) with cu_diag = 0, and cu_physics = 0
    # gives cu_diag = 0.  The hex door shares the chem law with the WRF route.
    seam = _seam(False)
    with pytest.raises(ValueError, match=r"chem_conv_tr=1 with cu_physics=0.*requires cu_diag=1"):
        _runtime(seam, {"dust_opt": 1, "wetscav_onoff": -1, **block}, cu_physics=0)
    # chem_conv_tr = 0 is WRF's way to run the same chemistry with no cumulus scheme
    _runtime(seam, {"dust_opt": 1, "wetscav_onoff": -1, **block, "chem_conv_tr": 0}, cu_physics=0)
