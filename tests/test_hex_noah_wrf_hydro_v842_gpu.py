"""The MPAS v8.4.2 suite route's Noah built with WRF_HYDRO, against WRF built -DWRF_HYDRO.

MPAS v8.4.2's ``physics_wrf/module_sf_noahlsm.F`` is WRF 4.7.1's byte for byte below its header, and its
``module_sf_noahdrv.F`` ``lsm`` is WRF's with the urban arguments trimmed, ``#ifdef WRF_HYDRO`` blocks
included.  So WRF's Noah oracle (``tools/noah_wrf461_oracle``: ``lsm`` called on 80 columns from the pinned,
byte-unmodified sources) is also an oracle for the hex route's MPAS Noah driver
(woof.hex.mpasphys.noah_v842, ``replay_driver``) fed the same ``lsm`` arguments:

* ``noah-lsm.csv`` (WRF's plain build) against the default port: the control, which shows the packing below
  hands the port the words WRF's ``lsm`` received;
* ``noah-lsm-wrf-hydro.csv`` (the same sources compiled ``-DWRF_HYDRO``, one of five ponded heads per column,
  ``infxsrt``/``soldrain`` entering as negative sentinels) against the port's WRF_HYDRO build
  (woof.hex.mpasphys.noah_wrf_hydro_v842): every output word and the three exchange planes (KNOWN_ULP
  names the port's one GRDFLX word, which the plain build shares).

The same fixture grades the WRF route's ``noah_column_hydro`` (tests/test_noah_wrf_hydro_parity.py), so a
column that passes both is the same word on the two routes.  Case 25 is held out as there (subnormal exchange
coefficients make PENMAN NaN in WRF and in both ports).
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from woof.verify.noah_oracle import (FIXTURE_DT, FIXTURE_DZS, FIXTURE_ISICE, FIXTURE_ISURBAN,
                                     FIXTURE_ITIMESTEP, FIXTURE_XICE_THRESHOLD, load_noah_oracle)

HELD_OUT_CASES = (25,)
#: The one word the MPAS route's Noah port does not share with WRF's lsm on these fixtures, MEASURED on aero
#: (RTX 3070, 2026-12-23) with the default and the WRF_HYDRO build alike: GRDFLX (= SSOIL) on one column per
#: fixture, at most 2 ulp.  It is the port's own (the plain build shows it, the WRF_HYDRO edits touch no SSOIL
#: line); every other output word, the soil and the three exchange planes are WRF's.  Metal (WOOF_BACKEND=mlx, the
#: facade's translation of the same unit) is held to the same list and bound.
KNOWN_ULP = {"noah-lsm.csv": {"grdflx": [60]}, "noah-lsm-wrf-hydro.csv": {"grdflx": [2]}}
MAX_KNOWN_ULP = 2


#: The backends the route's Noah slot (its hex-cuda port) runs on: CUDA, and Metal through woof's CuPy facade,
#: which translates the same unit (default and WRF_HYDRO builds) to Metal Shading Language.
DEVICE_BACKENDS = ("cuda", "mlx")


def _on_device() -> bool:
    try:
        from woof import backend
        return backend.active() in DEVICE_BACKENDS
    except Exception:  # noqa: BLE001
        return False


#: The words are graded on CUDA and on Metal, against the same references (WRF's Noah oracle, R1's words; WRF's
#: own Noah on R1 is 0 ulp to that oracle on Metal, docs/coupling/WRF-HYDRO-NEMO.md's table).  The host facade
#: (WOOF_BACKEND=host) runs the device kernels as host C++, where the WRF oracle's words are not the reference
#: (the R1 parity test differs there too), so these tests skip there.
requires_device = pytest.mark.skipif(not _on_device(),
                                     reason="the MPAS route's Noah words are graded on CUDA and Metal")
F32 = np.float32

#: the driver entry's float slots (noah_v842.COLUMN_LAYOUTS['driver']) -> the fixture column (input side)
_INPUT = {
    "TSK": "tsk_in", "HFX": "hfx_in", "QFX": "qfx_in", "LH": "lh_in", "GRDFLX": "grdflx_in", "QGH": "qgh",
    "SWDOWN": "swdown", "GLW": "glw", "SMSTAV": "smstav_in", "SMSTOT": "smstot_in", "SFCRUNOFF": "sfcrunoff_in",
    "UDRUNOFF": "udrunoff_in", "VEGFRA": "vegfra", "ALBEDO": "albedo_in", "ALBBCK": "albbck_in", "ZNT": "znt_in",
    "Z0": "z0_in", "TMN": "tmn", "XLAND": "xland", "XICE": "xice", "EMISS": "emiss_in", "EMBCK": "embck",
    "SNOWC": "snowc_in", "QSFC": "qsfc_in", "RAINBL": "rainbl", "SNOW": "snow_in", "CANWAT": "canwat_in",
    "CHS": "chs_in", "CHS2": "chs2_in", "CQS2": "cqs2_in", "SR": "sr", "LAI": "lai_in", "QZ0": "qz0",
    "SNOWH": "snowh_in", "SNOALB": "snoalb", "SHDMIN": "shdmin", "SHDMAX": "shdmax", "SNOTIME": "snotime_in",
    "ACSNOM": "acsnom_in", "ACSNOW": "acsnow_in", "SNOPCX": "snopcx_in", "POTEVP": "potevp_in", "RIB": "rib_in",
}
#: the driver entry's float slots -> the fixture column WRF's lsm wrote
_OUTPUT = {
    "TSK": "tsk", "HFX": "hfx", "QFX": "qfx", "LH": "lh", "GRDFLX": "grdflx", "SMSTAV": "smstav",
    "SMSTOT": "smstot", "SFCRUNOFF": "sfcrunoff", "UDRUNOFF": "udrunoff", "ALBEDO": "albedo", "ALBBCK": "albbck",
    "ZNT": "znt", "Z0": "z0", "EMISS": "emiss", "SNOWC": "snowc", "QSFC": "qsfc", "SNOW": "snow",
    "CANWAT": "canwat", "CHS": "chs_out", "CHS2": "chs2_out", "CQS2": "cqs2_out", "CHKLOWQ": "chklowq",
    "LAI": "lai", "SNOWH": "snowh", "SNOTIME": "snotime", "ACSNOM": "acsnom", "ACSNOW": "acsnow",
    "SNOPCX": "snopcx", "POTEVP": "potevp", "RIB": "rib_out", "NOAHRES": "noahres",
    **{f"{name}[{k}]": f"{name.lower()}{k + 1}" for name in ("SMOIS", "TSLB", "SH2O", "SMCREL") for k in range(4)},
}


def _rows(name):
    import csv
    from woof.verify.noah_oracle import NOAH_ORACLE_DIR
    with (NOAH_ORACLE_DIR / name).open(newline="", encoding="ascii") as fh:
        return list(csv.DictReader(fh))


def _pack(rows):
    """WRF lsm's arguments for each fixture column in the MPAS driver entry's packing (79 floats, 7 ints)."""
    from woof.hex.mpasphys.noah_v842 import COLUMN_LAYOUTS
    layout = COLUMN_LAYOUTS["driver"]
    slot = {name: k for k, name in enumerate(layout["float"])}
    x = np.zeros((len(rows), len(layout["float"])), F32)
    ix = np.zeros((len(rows), len(layout["int"])), np.int32)
    for c, row in enumerate(rows):
        value = lambda key: F32(row[key])  # noqa: E731
        psfc, sfcprs = value("psfc"), value("sfcprs")
        top = F32(F32(2.0) * sfcprs - psfc)              # p8w3d(2): run_lsm.F90 sets SFCPRS from the two levels
        assert F32((top + psfc) * F32(0.5)) == sfcprs
        for k, (key, level2) in enumerate((("dz8w1", None), ("qv1", None), ("psfc", top), ("sfctmp", None))):
            x[c, 2 * k] = value(key)
            x[c, 2 * k + 1] = value(key) if level2 is None else level2
        for name, key in _INPUT.items():
            x[c, slot[name]] = value(key)
        x[c, slot["DT"]] = FIXTURE_DT
        x[c, slot["XICE_THRESHOLD"]] = FIXTURE_XICE_THRESHOLD
        for k in range(4):
            x[c, slot[f"DZS[{k}]"]] = FIXTURE_DZS[k]
            for name in ("SMOIS", "TSLB", "SH2O"):
                x[c, slot[f"{name}[{k}]"]] = value(f"{name.lower()}{k + 1}_in")
        ix[c] = (int(row["ivgtyp"]), int(row["isltyp"]), FIXTURE_ISURBAN, FIXTURE_ISICE, FIXTURE_ITIMESTEP, 0, 1)
    return x, ix, slot


def _tables():
    """MPAS's Noah tables (VEGPARM/SOILPARM/GENPARM byte-identical to WRF's run/ copies) for the fixture's
    MODIFIED_IGBP_MODIS_NOAH and STAS classes, through the runtime's own loader and certified packet."""
    import cupy as cp
    from woof.hex.mpasphys import noah_v842
    from woof.hex.mpasphys.resources_build import ensure_packet, load_packet
    import os
    os.environ.setdefault("WOOF_HEX_PHYSICS_RESOURCES_FIRST_USE", "off")  # never fetch from a test
    try:
        packet = load_packet(ensure_packet(landuse="MODIFIED_IGBP_MODIS_NOAH"))
    except Exception as exc:  # noqa: BLE001 -- no installed physics-resources packet on this host
        pytest.skip(f"no installed MPAS physics-resources packet: {exc}")
    return noah_v842.load_native_resources(packet["sf_noah"], cp)["tables"]


def _graded(rows):
    return np.asarray([int(row["case"]) not in HELD_OUT_CASES for row in rows])


def _compare(rows, x, slot, extra=(), fixture=None):
    """Output words that differ from WRF's on the graded columns, by fixture column -> cases; a difference
    :data:`KNOWN_ULP` names for ``fixture`` is checked against :data:`MAX_KNOWN_ULP` and left out."""
    from woof.core.fp32_ulp import fp32_ulp_distance
    graded = _graded(rows)
    known = KNOWN_ULP.get(fixture, {})
    failures = {}
    for name, key in (*_OUTPUT.items(), *extra):
        want = np.asarray([F32(row[key]) for row in rows], F32)
        got = np.asarray(x[:, slot[name]] if isinstance(name, str) and name in slot else name, F32)
        same = (want.view(np.uint32) == got.view(np.uint32)) | (np.isnan(want) & np.isnan(got))
        bad = np.flatnonzero(~same & graded)
        cases = [int(rows[i]["case"]) for i in bad]
        if key in known and cases == known[key]:
            assert int(np.max(fp32_ulp_distance(got[bad], want[bad]))) <= MAX_KNOWN_ULP, key
            continue
        if bad.size:
            failures[key] = cases
    return failures


@requires_gpu
@requires_device
def test_the_default_driver_is_wrf_lsm_on_the_same_arguments():
    """The control: MPAS's own build on WRF's plain fixture, every output word."""
    import cupy as cp
    from woof.hex.mpasphys.noah_v842 import replay_columns
    rows = _rows("noah-lsm.csv")
    x, ix, slot = _pack(rows)
    xs, ixs = cp.asarray(x), cp.asarray(ix)
    status = replay_columns("driver", xs, ixs, _tables())
    assert not cp.asnumpy(status)[_graded(rows)].any()
    assert _compare(rows, cp.asnumpy(xs), slot, fixture="noah-lsm.csv") == {}


@requires_gpu
@requires_device
def test_the_wrf_hydro_driver_is_wrf_lsm_built_with_wrf_hydro():
    """The WRF_HYDRO build on WRF's -DWRF_HYDRO fixture: every output word and the three exchange planes."""
    import cupy as cp
    from woof.hex.mpasphys.noah_v842 import replay_columns
    rows = _rows("noah-lsm-wrf-hydro.csv")
    x, ix, slot = _pack(rows)
    planes = np.asarray([[F32(row[key]) for key in ("sfcheadrt_in", "infxsrt_in", "soldrain_in")] for row in rows],
                        F32)
    xs, ixs, hydro = cp.asarray(x), cp.asarray(ix), cp.asarray(planes)
    status = replay_columns("driver", xs, ixs, _tables(), hydro=hydro)
    assert not cp.asnumpy(status)[_graded(rows)].any()
    out = cp.asnumpy(hydro)
    extra = tuple((out[:, k], key) for k, key in enumerate(("sfcheadrt", "infxsrt", "soldrain")))
    assert _compare(rows, cp.asnumpy(xs), slot, extra, fixture="noah-lsm-wrf-hydro.csv") == {}
    # the fixture exercises the hydro side: some head ponded, some infiltration excess handed over
    assert np.any(out[:, 1] > 0.0) and np.any(planes[:, 0] > 0.0)


@requires_gpu
@requires_device
def test_the_cell_planes_go_in_and_come_back_on_the_slice_the_slot_runs():
    """run_mpas_surface's plane path (noah_v842.replay_driver_planes): the planes are cell rows of the whole
    pool, the slot runs cells ``start:start+count``; their slice comes back with the exchange buffer's words,
    the cells outside it and the land-less columns are untouched."""
    import cupy as cp
    from woof.hex.mpasphys import noah_v842
    rows = _rows("noah-lsm-wrf-hydro.csv")
    x, ix, slot = _pack(rows)
    n, start = len(rows), 7
    inputs = np.asarray([[F32(row[k]) for k in ("sfcheadrt_in", "infxsrt_in", "soldrain_in")] for row in rows], F32)
    # the reference: the exchange buffer straight through the entry
    buffer = cp.asarray(inputs)
    noah_v842.replay_columns("driver", cp.asarray(x), cp.asarray(ix), _tables(), hydro=buffer)
    want = cp.asnumpy(buffer)
    # the planes: (1, start + n + 3) rows with sentinels outside the slot's cells
    total = start + n + 3
    planes = {}
    for k, name in enumerate(("sfcheadrt", "infxsrt", "soldrain")):
        row = np.full((1, total), F32(-99.0 - k), F32)
        row[0, start:start + n] = inputs[:, k]
        planes[name] = cp.asarray(row)
    status = noah_v842.replay_driver_planes(cp.asarray(x), cp.asarray(ix), _tables(), planes, ncells=total,
                                            start=start, count=n)
    assert not cp.asnumpy(status)[_graded(rows)].any()
    for k, name in enumerate(("sfcheadrt", "infxsrt", "soldrain")):
        got = cp.asnumpy(planes[name])[0]
        assert got[start:start + n].tobytes() == want[:, k].tobytes(), name
        assert np.all(got[:start] == F32(-99.0 - k)) and np.all(got[start + n:] == F32(-99.0 - k)), name
    land = np.asarray([F32(r["xland"]) < 1.5 and F32(r["xice"]) < 0.5 and int(r["ivgtyp"]) != FIXTURE_ISICE
                       for r in rows])
    assert np.array_equal(want[~land], inputs[~land])
    assert not np.array_equal(want[land], inputs[land])
