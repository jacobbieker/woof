"""WRF-Hydro's nudgingLastObs files and WRF 4.8.1's diversions_file (the opt-in), on the host.

The coupled and restart parity tests grade both against the WRF-Hydro
Fortran; these check the readers' own refusals and the diversion tables
without a device.  Every test skips, naming the opt-in rule, unless
``WOOF_ENABLE_WRF_HYDRO=1``.
"""

from __future__ import annotations

import sys
import warnings
from datetime import datetime
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from woof import optin

REASON = optin.unavailable_reason("wrf_hydro")
pytestmark = pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")

START = datetime(2020, 1, 1)


def _mod(name):
    return import_module(optin.load("wrf_hydro").__name__ + "." + name)


def _synthetic():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import wrf_hydro_synthetic

    return wrf_hydro_synthetic


def test_a_last_obs_file_reads_back_as_written(tmp_path):
    ng = _mod("nudging")
    _synthetic().write_last_obs(tmp_path / "a.nc", start=START)
    ids, t, q, mq, qc, nudge = ng.read_last_obs(tmp_path / "a.nc", n_last=8, nlinks=8)
    assert [i.strip() for i in ids] == ["08888888", "07654321", "01234567"]
    assert t[1, 0] == ng.MISSING and t[1, 7] == ng._seconds("2019-12-31_23:20:00")
    assert qc.dtype == np.float32 and qc[1, 5] == np.float32(50) * np.float32(0.01)
    ng.write_last_obs(tmp_path / "b.nc", ids=ids, times=t, discharge=q, model_discharge=mq,
                      quality=qc, nudge=nudge, model_time=START)
    again = ng.read_last_obs(tmp_path / "b.nc", n_last=8, nlinks=8)
    assert again[0] == ids
    for x, y in zip(again[1:], (t, q, mq, qc, nudge)):
        assert np.array_equal(np.asarray(x).view(np.uint8), np.asarray(y).view(np.uint8))


def test_a_last_obs_file_wrf_hydro_would_misread_is_refused(tmp_path):
    import netCDF4

    ng = _mod("nudging")
    _synthetic().write_last_obs(tmp_path / "a.nc", start=START)
    with pytest.raises(ValueError, match="timeInd 8"):
        ng.read_last_obs(tmp_path / "a.nc", n_last=960, nlinks=8)
    with pytest.raises(ValueError, match="8 values for 9 reaches"):
        ng.read_last_obs(tmp_path / "a.nc", n_last=8, nlinks=9)
    with netCDF4.Dataset(tmp_path / "a.nc", "a") as ds:
        ds.variables["discharge_quality"][1, 0] = 100        # a quality on a missing time
    with pytest.raises(ValueError, match="missing time"):
        ng.read_last_obs(tmp_path / "a.nc", n_last=8, nlinks=8)


def _udmp_domain(tmp_path, *, width=20):
    syn = _synthetic()
    syn.write(tmp_path, nx=8, ny=6, agg=4, dxrt=250.0, sub=1, ov=1)
    syn.write_route_link(tmp_path, channel_option=2)
    syn.write_udmp(tmp_path, gw=1, bucket_loss=0)
    syn.write_diversions(tmp_path, start=START)
    if width != 20:
        import netCDF4

        with netCDF4.Dataset(tmp_path / "diversions.nc", "a") as ds:
            for name in ("DA_Src", "DA_Dest"):
                ds.renameVariable(name, name + "_wide")
            ds.createDimension("gage15", width)
            for name in ("DA_Src", "DA_Dest"):
                wide = np.asarray(ds.variables[name + "_wide"][...])
                ds.createVariable(name, "S1", ("diversion", "gage15"))[:] = wide[:, :width]


def test_diversions_read_the_gauge_names_as_wrf_hydro_does(tmp_path):
    dv = _mod("diversions")
    _udmp_domain(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = dv.Diversions("diversions.nc", timeslice_path="./nudgingTimeSliceObs/",
                          base=tmp_path, linkid=np.arange(1, 9))
        kind, value, dest = d.tables()
    assert d.active
    # the second and third diversions read characters 2-16 and 3-17 of the first's name
    assert [r["da_dest"] for r in d.rows] == ["       01234567", "      01234567N",
                                              "     01234567No"]
    flow = np.float32(3.2 + 0.3 * 3)                         # the +45 minute slice
    assert kind[4] == dv.FLOW and value[4] == flow and dest[6] == flow
    assert kind[5] == dv.FRACTION and value[5] == np.float32(0.25)
    # the third is type 1, which calculate_diversion skips
    assert kind[1] == dv.NONE and dest[0] == 0 and dest[7] == 0


def test_diversions_whose_names_run_past_the_string_are_turned_off(tmp_path):
    dv = _mod("diversions")
    _udmp_domain(tmp_path, width=15)
    with pytest.warns(RuntimeWarning, match="turns diversions off"):
        d = dv.Diversions("diversions.nc", timeslice_path="./nudgingTimeSliceObs/",
                          base=tmp_path, linkid=np.arange(1, 9))
    assert not d.active and not any(a.any() for a in d.tables())


def test_diversions_without_timeslices_are_off_and_a_missing_file_stops(tmp_path):
    dv = _mod("diversions")
    _udmp_domain(tmp_path)
    with pytest.warns(RuntimeWarning, match="timeslice"):
        d = dv.Diversions("diversions.nc", timeslice_path="./elsewhere/", base=tmp_path,
                          linkid=np.arange(1, 9))
    assert not d.active
    with pytest.raises(RuntimeError, match="Could not open diversions file"):
        dv.Diversions("absent.nc", timeslice_path="./nudgingTimeSliceObs/", base=tmp_path,
                      linkid=np.arange(1, 9))
