"""WRF-Hydro's own restart (HYDRO_RST) in the coupled exchange, bitwise
against WRF 4.7.1 and WRF 4.8.1 (the opt-in).

The fixtures are ``optional/wrf_hydro/oracle/build_restart.sh``: the coupled
oracle's whole hydro/ tree and wrf_cpl_HYDRO (MPP_LAND on one process)
driven by ``restart_harness.F90`` over two runs of a case of
``gen_restart_inputs``.  Run "a" couples cycles 1-4 of
``gen_coupled_inputs.cycles`` from 2020-01-01_00:00:00 with ``rst_dt = 2``,
so RESTART_OUT_nc writes HYDRO_RST files at 00:02 and 00:04.  Run "b" starts
at 00:02 with ``RESTART_FILE`` naming a's 00:02 file (RESTART_IN_nc, with
the case's rst_typ, GW_RESTART and RSTRT_SWC), couples cycles 3-4 and writes
its own 00:04 file.  The cases: the gridded network with a level-pool lake
and the bucket (rst_typ 0 with GW_RESTART = 1; rst_typ 1 with RSTRT_SWC = 1,
which keeps HYDRO_RST's soil in place of WRF's in the first call), Route_Link
reaches (rst_typ 0 and 1), the 2-D aquifer (HEAD) and lake_option 3's
hybrid reservoir; the reaches and the gridded case also from WRF 4.8.1, with
UDMP_OPT = 1, with nudging and with temporal and bias persistence
(udmpbias-t0, whose runs also write nudgingLastObs files beside their
HYDRO_RST files, and whose run b reads run a's 00:02 one).

Graded: every variable, dimension and global attribute (but
compiler_version) of the files the routing writes, against the Fortran's,
word for word; and, reading the Fortran's 00:02 file back, the state after
each of run b's cycles (the coupled oracle's fields) and its 00:04 file.
Every test skips, naming the opt-in rule, unless ``WOOF_ENABLE_WRF_HYDRO=1``.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import shutil
import sys
from collections import defaultdict

import numpy as np
import pytest

from conftest import requires_gpu
from woof import optin

REASON = optin.unavailable_reason("wrf_hydro")
pytestmark = pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")

ORACLE = optin.optional_root() / "wrf_hydro" / "oracle"
FIX = ORACLE / "fixtures" / "restart"
#: fixture directory -> (gen_restart_inputs case, WRF-Hydro tree)
CASES = {f"{case}-{v}": (case, f"wrf_{v}") for v, cases in (
    ("471", ("grid-t0", "grid-t1", "reach-t0", "reach-t1", "gw2d-t0", "da-t0")),
    ("481", ("grid-t0", "reach-t0", "reach-t1", "udmp-t0", "udmpnudge-t1", "udmpbias-t0")))
    for case in cases}
#: the cases with temporal persistence: HYDRO_rst_out also writes nudgingLastObs files
LASTOBS = ("udmpbias-t0-481",)
LASTOBS_FILE = "nudgingLastObs.2020-01-01_{}:00.nc"
START = datetime.datetime(2020, 1, 1)
RESTART_AT = datetime.datetime(2020, 1, 1, 0, 2)
RST = "HYDRO_RST.2020-01-01_{}_DOMAIN1"


def _gen():
    if str(ORACLE) not in sys.path:
        sys.path.insert(0, str(ORACLE))
    import gen_restart_inputs

    return gen_restart_inputs


def _sums(name):
    rows = (FIX / name / "restart-sha256sums.txt").read_text().splitlines()
    return {line.split()[1].rsplit("/", 1)[-1]: line.split()[0] for line in rows}


@pytest.mark.parametrize("name", sorted(CASES))
def test_fixtures_are_the_ones_the_build_hashed(tmp_path, name):
    case, version = CASES[name]
    sums = _sums(name)
    lastobs = (("restart-a-lastobs-0002.nc", "restart-a-lastobs-0004.nc",
                "restart-b-lastobs-0004.nc") if name in LASTOBS else ())
    assert all(f in sums for f in lastobs) and (name in LASTOBS) == any(
        "lastobs" in f for f in sums)
    for f in ("restart-a-0002.nc", "restart-a-0004.nc", "restart-b-0004.nc",
              "restart-b-steps.csv", *lastobs):
        assert sums[f] == hashlib.sha256((FIX / name / f).read_bytes()).hexdigest(), f
    for f in ("restart_harness.F90", "coupled_wrf_stubs.F90", "build_restart.sh",
              "gen_restart_inputs.py", "gen_coupled_inputs.py"):
        assert sums[f] == hashlib.sha256((ORACLE / f).read_bytes()).hexdigest(), f
    label = "<wrf-4.8.1-checkout>" if version == "wrf_481" else "<wrf-4.7.1-checkout>"
    assert any(label in line for line in
               (FIX / name / "restart-sha256sums.txt").read_text().splitlines())
    _gen().write(tmp_path, case)
    lines = (FIX / name / "restart-sha256sums.txt").read_text().splitlines()
    for run, f in (("a", "coupled-inputs.txt"), ("a", "hydro.namelist"),
                   ("b", "hydro.namelist")):
        want = [x.split()[0] for x in lines if x.split()[1] == f"{run}/{f}"]
        assert want == [hashlib.sha256((tmp_path / run / f).read_bytes()).hexdigest()], (run, f)


def _coupled(directory, case, version, start, output_dir):
    from importlib import import_module

    from woof.wrf_hydro_route import soil_centres

    g = _gen().gen_coupled_inputs
    variant = _gen().CASES[case][0]
    veg, sol = g.vegsoil(variant)
    nx, ny, _ = g.GRIDS[variant]
    mod = import_module(optin.load("wrf_hydro").__name__ + ".coupled")
    return mod.WrfHydroCoupled(directory / "hydro.namelist", ix=nx, jx=ny,
                               zs=soil_centres(g.DZS), vegtyp=veg, soltyp=sol,
                               hydro_dt=g.HYDRO_DT, start=start, output_dir=output_dir,
                               version=version)


def _cycle(c, variant, n):
    """Hand cycle ``n`` (1-based) of the oracle's LSM fields to ``c``; TSLB 285 K."""
    import cupy as cp

    g = _gen().gen_coupled_inputs
    sm, sh, infx, sold = g.cycles(variant)[n - 1]
    nx, ny, _ = g.GRIDS[variant]
    smois, sh2o = cp.asarray(sm), cp.asarray(sh)
    head = cp.zeros((ny, nx), cp.float32)
    c.exchange(smois=smois, sh2o=sh2o, infxsrt=cp.asarray(infx), soldrain=cp.asarray(sold),
               sfcheadrt=head, tslb=cp.full((g.NSOIL, ny, nx), 285.0, cp.float32))
    return smois, sh2o, head


def _same_file(got_path, want_path, data_model=False):
    """Every dimension, variable (bytes, dtype, dimensions) and global
    attribute but compiler_version; ``data_model``: the NetCDF format too."""
    import netCDF4

    with netCDF4.Dataset(str(got_path)) as got, netCDF4.Dataset(str(want_path)) as want:
        got.set_auto_maskandscale(False)
        want.set_auto_maskandscale(False)
        if data_model:                  # and the variables' attributes
            assert got.data_model == want.data_model
            for name, v in want.variables.items():
                assert v.ncattrs() == got[name].ncattrs(), name
                for a in v.ncattrs():
                    assert str(v.getncattr(a)) == str(got[name].getncattr(a)), (name, a)
        assert [(d.name, len(d), d.isunlimited()) for d in want.dimensions.values()] == \
               [(d.name, len(d), d.isunlimited()) for d in got.dimensions.values()]
        assert list(want.variables) == list(got.variables)
        for name, v in want.variables.items():
            assert v.dimensions == got[name].dimensions, name
            assert v.dtype == got[name].dtype, name
            w, h = np.ascontiguousarray(v[...]), np.ascontiguousarray(got[name][...])
            assert w.shape == h.shape and w.tobytes() == h.tobytes(), (
                name, np.flatnonzero(w.reshape(-1) != h.reshape(-1))[:5])
        names = [a for a in want.ncattrs() if a != "compiler_version"]
        assert names == [a for a in got.ncattrs() if a != "compiler_version"]
        for a in names:
            w, h = want.getncattr(a), got.getncattr(a)
            if isinstance(w, str):
                assert w == h, a
            else:
                assert np.asarray(w).dtype == np.asarray(h).dtype, a
                assert np.asarray(w).tobytes() == np.asarray(h).tobytes(), a


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("name", sorted(CASES))
def test_the_routing_writes_wrf_hydros_restart_files(tmp_path, name):
    case, version = CASES[name]
    _gen().write(tmp_path, case)
    variant = _gen().CASES[case][0]
    out = tmp_path / "out-a"
    c = _coupled(tmp_path / "a", case, version, START, out)
    for n in range(1, 5):
        _cycle(c, variant, n)
    for stamp, f in (("00:02", "restart-a-0002.nc"), ("00:04", "restart-a-0004.nc")):
        _same_file(out / RST.format(stamp), FIX / name / f)
    assert sorted(p.name for p in out.glob("HYDRO_RST.*")) == [RST.format("00:02"),
                                                               RST.format("00:04")]
    # output_nudging_last_obs beside each HYDRO_RST (temporalPersistence only)
    lastobs = sorted(p.name for p in out.glob("nudgingLastObs.*"))
    if name in LASTOBS:
        assert lastobs == [LASTOBS_FILE.format("00:02"), LASTOBS_FILE.format("00:04")]
        for stamp, f in (("00:02", "restart-a-lastobs-0002.nc"),
                         ("00:04", "restart-a-lastobs-0004.nc")):
            _same_file(out / LASTOBS_FILE.format(stamp), FIX / name / f, data_model=True)
    else:
        assert lastobs == []


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("name", sorted(CASES))
def test_a_run_restarted_from_wrf_hydros_file_is_bitwise(tmp_path, name):
    import cupy as cp

    case, version = CASES[name]
    _gen().write(tmp_path, case)
    variant = _gen().CASES[case][0]
    shutil.copy(FIX / name / "restart-a-0002.nc", tmp_path / "b" / RST.format("00:02"))
    if name in LASTOBS:                 # init_stream_nudging reads run a's 00:02 lastObs file
        shutil.copy(FIX / name / "restart-a-lastobs-0002.nc",
                    tmp_path / "b" / LASTOBS_FILE.format("00:02"))
    out = tmp_path / "out-b"
    c = _coupled(tmp_path / "b", case, version, RESTART_AT, out)
    want = defaultdict(dict)
    with (FIX / name / "restart-b-steps.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            want[(int(r["cycle"]), r["field"])][int(r["index"])] = int(r["bits"])
    for n in (3, 4):
        smois, sh2o, head = _cycle(c, variant, n)
        got = dict(smois=smois, sh2o=sh2o, sfcheadrt=head, infxsrt_rt=c.infxsrt,
                   head_rt=c.ostate.head, zwattablrt=c.sstate.zwattablrt,
                   qstrmvolrt_acc=c.qstrm_acc, qinflowbase=c.qinflowbase,
                   to_lake=c.ostate.to_lake, boundary_flux=c.ostate.boundary_flux,
                   qlink1=c.qlink1, hlink=c.hlink, resht=c.channel.lakes.resht,
                   qlakeo=c.channel.lakes.qlakeo, dtct=cp.asarray([c.dtct()]))
        if c.reaches:
            got.update(qlink2=c.qlink2, qlateral=c.qlateral, velocity=c.velocity,
                       qlakei=c.channel.lakes.qlakei)
            if c.cfg.channel_option == 2:
                got.update(qloss=c.qloss)
        else:
            got.update(cvol=c.cvol)
        if c.bucket is not None:
            got.update(z_gwsubbas=c.z_gw, qout_gwsubbas=c.qout_gw)
        if c.nhd is not None:                       # UDMP_OPT = 1's buckets, on the links
            got.update(z_gwsubbas=c.z_nhd, qout_gwsubbas=c.qout_nhd)
        if c.gw2d is not None:
            got.update(gw_head=c.gw2d.ho, gw_excess=c.gw2d.excess, qsgwrt=c.gw2d.qsgwrt,
                       qgw_chanrt=c.gw2d.qgw_chanrt, smcrt=c.gt_out["smcrt"])
        if c.nudging is not None:           # RT_DOMAIN%nudge, and the lastObs window
            got.update(nudge=c.nudging.nudge)
            if c.nudging.persist:
                got.update(lastobs_q=c.nudging.last_q, lastobs_mq=c.nudging.last_mq,
                           lastobs_qc=c.nudging.last_qc, lastobs_time=c.nudging.last_time)
        assert {k for (m, k) in want if m == n} == set(got), n
        for field, arr in got.items():
            w = want[(n, field)]
            expect = np.array([w[i] for i in range(len(w))], np.int64).astype(np.int32)
            if field == "lastobs_time":     # seconds after 2000-01-01, not bits
                have = np.asarray(arr.get(), np.int32).ravel()
            else:
                have = np.ascontiguousarray(arr.get(), np.float32).ravel().view(np.int32)
            assert np.array_equal(have[:len(expect)], expect), (n, field)
    _same_file(out / RST.format("00:04"), FIX / name / "restart-b-0004.nc")
    if name in LASTOBS:
        _same_file(out / LASTOBS_FILE.format("00:04"), FIX / name / "restart-b-lastobs-0004.nc",
                   data_model=True)
