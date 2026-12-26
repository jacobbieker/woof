"""The coupled WRF/WRF-Hydro exchange (the opt-in), bitwise against WRF 4.7.1.

The fixture is ``optional/wrf_hydro/oracle/build_coupled.sh``: WRF 4.7.1's
own ``wrf_cpl_HYDRO`` (hydro/CPL/WRF_cpl/module_wrf_HYDRO.F90) over the
whole hydro/ tree -- HYDRO_ini reading the synthetic Fulldom_hires.nc,
hydro2dtbl.nc, LAKEPARM.nc, GWBASINS.nc, GWBUCKPARM.nc and CHANPARM.TBL
(tests/wrf_hydro_synthetic.py), then HYDRO_exe -- compiled whole with
MPP_LAND on one process and driven over four coupling cycles with the LSM
fields of ``gen_coupled_inputs.cycles``, once with the lake a level pool
once (variant "da") as lake_option 3's USGS persistence/level-pool
hybrid reading its timeslices, and once (variant "gw2d") with GWBASESWCRT = 3's
2-D aquifer from gwhires.nc in place of the bucket, coupled to the soil and
the channel (AGGFACTRT = 1; the harness stands in the zero-length bucket
arrays WRF 4.7.1's HYDRO_ini otherwise faults on), and twice (variants
"reach" and "musk") with Route_Link reaches in place of the gridded network,
routed by Muskingum-Cunge (channel_option 2) and Muskingum (1), the lake an
outlet reach's level pool; the two reach variants are also built from WRF
4.8.1's hydro/ (``build_coupled.sh ... wrf_481``: variants "reach481" and
"musk481", run on the default ``version = "wrf_481"``; the 4.7.1 variants
pass ``version = "wrf_471"``), whose reach commit passes the
lake's outflow on downstream; and once (variant "compound") as "reach" with
compound_channel, Route_Link's TopWdth, TopWdthCC and nCC giving bankfull
depths of a few centimetres, so the reaches overflow into the compound
section; and as "reachda" (also WRF 4.8.1's "reachda481"): the reaches with
"da"'s lake_option 3 hybrid in the reach branch's reservoir call.  Graded:
and as "imperv": the run as built with imperv_adj = 1 and an IMPERVFRAC grid
(the retention depth scaled by 1 - IMPERVFRAC).  Graded: the network, slopes,
steepest-descent indices, retention depths and lake mask HYDRO_ini built;
after every cycle the SMOIS, SH2O and SFCHEADRT handed back to WRF and the
routing state (routing-grid head, water table, QSTRMVOLRT, QINFLOWBASE,
lake inflow, channel flow, head and volume, lake elevation and outflow,
bucket level and outflow, DTCT; for gw2d the aquifer head, surface excess,
soil and channel fluxes and the routing grid's soil moisture; for the
reaches the Route_Link network nhdLakeMap left, the pixel -> reach map and
each reach's flows, depth, lateral inflow, velocity and channel loss; for the
nudging builds the reaches' last nudges and, with temporal persistence --
udmpprst, udmpbias, udmpbiasage, udmpbiascount -- every gauge's lastObs
window; udmpdiv and udmpbiascount run WRF 4.8.1's diversions_file).  Every test skips, naming the opt-in rule,
unless ``WOOF_ENABLE_WRF_HYDRO=1``.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import sys
from collections import defaultdict

import numpy as np
import pytest

from conftest import requires_gpu
from woof import optin

REASON = optin.unavailable_reason("wrf_hydro")
pytestmark = pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")

ORACLE = optin.optional_root() / "wrf_hydro" / "oracle"
FIX = ORACLE / "fixtures" / "coupled"


def _gen():
    if str(ORACLE) not in sys.path:
        sys.path.insert(0, str(ORACLE))
    import gen_coupled_inputs

    return gen_coupled_inputs


#: the run as built (level-pool lake), lake_option 3's variant (the lake a
#: USGS persistence/level-pool hybrid) and GWBASESWCRT = 3's (the 2-D
#: aquifer): steps fixture, sums file, static fixture
VARIANTS = {"": ("coupled-steps.csv", "coupled-sha256sums.txt", "coupled-static.csv"),
            "da": ("coupled-da-steps.csv", "coupled-da-sha256sums.txt", "coupled-static.csv"),
            "gw2d": ("coupled-gw2d-steps.csv", "coupled-gw2d-sha256sums.txt",
                     "coupled-gw2d-static.csv"),
            "reach": ("coupled-reach-steps.csv", "coupled-reach-sha256sums.txt",
                      "coupled-reach-static.csv"),
            "musk": ("coupled-musk-steps.csv", "coupled-musk-sha256sums.txt",
                     "coupled-reach-static.csv"),
            "compound": ("coupled-compound-steps.csv", "coupled-compound-sha256sums.txt",
                         "coupled-reach-static.csv"),
            "imperv": ("coupled-imperv-steps.csv", "coupled-imperv-sha256sums.txt",
                       "coupled-imperv-static.csv"),
            "reachda": ("coupled-reachda-steps.csv", "coupled-reachda-sha256sums.txt",
                        "coupled-reach-static.csv"),
            "reachda481": ("coupled-reachda481-steps.csv", "coupled-reachda481-sha256sums.txt",
                           "coupled-reach-static.csv"),
            "reach481": ("coupled-reach481-steps.csv", "coupled-reach481-sha256sums.txt",
                         "coupled-reach-static.csv"),
            "musk481": ("coupled-musk481-steps.csv", "coupled-musk481-sha256sums.txt",
                        "coupled-reach-static.csv"),
            **{v: (f"coupled-{v}-steps.csv", f"coupled-{v}-sha256sums.txt",
                   f"coupled-{v}-static.csv") for v in ("udmp", "udmpmusk", "udmpsub", "udmp471",
                                                        "udmpnudge", "udmpnudgemusk", "udmpprst",
                                                        "udmpbias", "udmpbiasage",
                                                        "udmpbiascount", "udmpdiv")}}
#: the WRF 4.8.1 builds: the synthetic case they share with a 4.7.1 variant
WRF_481 = {"reach481": "reach", "musk481": "musk", "reachda481": "reachda"}
#: UDMP_OPT = 1 (drive_CHANNEL_RSL, the same in both trees): WRF 4.8.1 builds,
#: and "udmp471", "udmp" built from WRF 4.7.1's hydro/ and run with version wrf_471
UDMP = ("udmp", "udmpmusk", "udmpsub", "udmpnudge", "udmpnudgemusk", "udmpprst", "udmpbias",
        "udmpbiasage", "udmpbiascount", "udmpdiv")
UDMP_471 = {"udmp471": "udmp"}
#: the variants run on the default tree (wrf_481); the rest pass version wrf_471
DEFAULT_TREE = (*WRF_481, *UDMP)
REACHES = ("reach", "musk", "compound", "reachda", *WRF_481, *UDMP, *UDMP_471)
#: the variants whose lake is lake_option 3's hybrid
DA = ("da", "reachda", "reachda481")


def _case(variant):
    """The synthetic case (gen_coupled_inputs' variant) a fixture variant runs."""
    return {**WRF_481, **UDMP_471}.get(variant, variant)


def _sums(variant=""):
    rows = (FIX / VARIANTS[variant][1]).read_text().splitlines()
    return {line.split()[1].rsplit("/", 1)[-1]: line.split()[0] for line in rows}


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_fixtures_are_the_ones_the_build_hashed(tmp_path, variant):
    sums = _sums(variant)
    assert sums["coupled-steps.csv"] == hashlib.sha256(
        (FIX / VARIANTS[variant][0]).read_bytes()).hexdigest()
    assert sums["coupled-static.csv"] == hashlib.sha256(
        (FIX / VARIANTS[variant][2]).read_bytes()).hexdigest()
    for name in ("coupled_harness.F90", "coupled_wrf_stubs.F90", "build_coupled.sh",
                 "gen_coupled_inputs.py"):
        assert sums[name] == hashlib.sha256((ORACLE / name).read_bytes()).hexdigest(), name
    if variant in DEFAULT_TREE:
        assert any("<wrf-4.8.1-checkout>" in line for line in
                   (FIX / VARIANTS[variant][1]).read_text().splitlines())
    # the inputs regenerate byte for byte
    _gen().write(tmp_path, _case(variant))
    for name in ("coupled-inputs.txt", "hydro.namelist"):
        assert sums[name] == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest(), name


def _coupled(tmp_path_factory, variant):
    from importlib import import_module

    from woof.wrf_hydro_route import soil_centres

    g = _gen()
    d = tmp_path_factory.mktemp("coupled")
    case = _case(variant)
    g.write(d, case)
    veg, sol = g.vegsoil(case)
    nx, ny, _ = g.GRIDS[case]
    mod = import_module(optin.load("wrf_hydro").__name__ + ".coupled")
    return g, mod.WrfHydroCoupled(d / "hydro.namelist", ix=nx, jx=ny,
                                  zs=soil_centres(g.DZS), vegtyp=veg, soltyp=sol,
                                  hydro_dt=g.HYDRO_DT, start=datetime.datetime(2020, 1, 1),
                                  # the 4.8.1 variants run on the default tree (wrf_481)
                                  **({} if variant in DEFAULT_TREE else {"version": "wrf_471"}))


@pytest.mark.gpu
@requires_gpu
def test_compound_channel_needs_route_links_compound_variables(tmp_path):
    from importlib import import_module

    import netCDF4

    from woof.wrf_hydro_route import soil_centres

    g = _gen()
    g.write(tmp_path, "compound")
    with netCDF4.Dataset(tmp_path / "Route_Link.nc", "a") as ds:
        ds.renameVariable("TopWdthCC", "TopWdthCC_unused")
    veg, sol = g.vegsoil("compound")
    nx, ny, _ = g.GRIDS["compound"]
    mod = import_module(optin.load("wrf_hydro").__name__ + ".coupled")
    with pytest.raises(FileNotFoundError, match="TopWdthCC"):
        mod.WrfHydroCoupled(tmp_path / "hydro.namelist", ix=nx, jx=ny, zs=soil_centres(g.DZS),
                            vegtyp=veg, soltyp=sol, hydro_dt=g.HYDRO_DT,
                            start=datetime.datetime(2020, 1, 1))


def _static(variant):
    out = defaultdict(dict)
    with (FIX / VARIANTS[variant][2]).open(newline="") as fh:
        for r in csv.DictReader(fh):
            out[r["field"]][int(r["index"])] = int(r["value"])
    return {k: np.array([v[i] for i in range(len(v))], np.int64) for k, v in out.items()}


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_hydro_ini_is_bitwise_against_wrf_hydro(tmp_path_factory, variant):
    _, c = _coupled(tmp_path_factory, variant)
    want = _static(variant)
    net = c.dom.network
    bits = lambda a: np.ascontiguousarray(a, np.float32).ravel().view(np.int32)  # noqa: E731
    if variant in (*UDMP, *UDMP_471):
        # UDMP_OPT = 1 builds no node network and reads no LINKID grid
        R = c.dom.reaches
        got = dict(linkid=R["linkid"], to_node=R["to_node"], typel=R["typel"],
                   lakeidx=R["lake_lookup"], order=R["order"])
        for name, arr in got.items():
            assert np.array_equal(arr, want[name]), name
        for name in ("chanlen", "musk", "musx", "so", "mannn", "chsslp", "bw", "channk"):
            assert np.array_equal(bits(R[name]), want[name].astype(np.int32)), name
    elif variant in REACHES:
        R = c.dom.reaches
        for name in ("chanxi", "chanyj"):
            assert np.array_equal(net[name], want[name]), name
        assert np.array_equal(bits(net["node_area"]), want["node_area"].astype(np.int32))
        got = dict(linkid=R["linkid"], to_node=R["to_node"], typel=R["typel"],
                   lakeidx=R["lake_lookup"], order=R["order"])
        for name, arr in got.items():
            assert np.array_equal(arr, want[name]), name
        for name in ("chanlen", "musk", "musx", "so", "mannn", "chsslp", "bw", "channk"):
            assert np.array_equal(bits(R[name]), want[name].astype(np.int32)), name
        assert np.array_equal(R["ch_lnkrt_sl"].ravel(), want["ch_lnkrt_sl"])
    for name in (() if variant in REACHES else
                 ("chanxi", "chanyj", "to_node", "typel", "lakenode", "order")):
        assert np.array_equal(net[name], want[name]), name
    for name in (() if variant in REACHES else ("chanlen", "node_area", "bw", "zelev")):
        assert np.array_equal(np.asarray(net[name], np.float32).view(np.int32),
                              want[name].astype(np.int32)), name
    assert np.array_equal(bits(c.dom.retention), want["retention"].astype(np.int32))
    assert np.array_equal(bits(c.dom.slope), want["slope"].astype(np.int32))
    assert np.array_equal(c.dom.sdir.ravel(), want["sdir"])
    assert np.array_equal(c.lake_mask.get().ravel(), want["lake_mask"])


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_coupling_cycles_are_bitwise_against_wrf_hydro(tmp_path_factory, variant):
    import cupy as cp

    g, c = _coupled(tmp_path_factory, variant)
    assert (c.reservoir_da is not None) == (variant in DA)
    assert (c.gw2d is not None) == (variant == "gw2d")
    want = defaultdict(dict)
    with (FIX / VARIANTS[variant][0]).open(newline="") as fh:
        for r in csv.DictReader(fh):
            want[(int(r["cycle"]), r["field"])][int(r["index"])] = int(r["bits"])
    nx, ny, _ = g.GRIDS[_case(variant)]
    smois = cp.zeros((g.NSOIL, ny, nx), cp.float32)
    sh2o = cp.zeros_like(smois)
    head = cp.zeros((ny, nx), cp.float32)
    for n, (sm, sh, infx, sold) in enumerate(g.cycles(_case(variant)), start=1):
        smois[...] = cp.asarray(sm)
        sh2o[...] = cp.asarray(sh)
        c.exchange(smois=smois, sh2o=sh2o, infxsrt=cp.asarray(infx), soldrain=cp.asarray(sold),
                   sfcheadrt=head)
        got = dict(smois=smois, sh2o=sh2o, sfcheadrt=head, infxsrt_rt=c.infxsrt,
                   head_rt=c.ostate.head, zwattablrt=c.sstate.zwattablrt,
                   qstrmvolrt_acc=c.qstrm_acc, qinflowbase=c.qinflowbase,
                   to_lake=c.ostate.to_lake, qlink1=c.qlink1, hlink=c.hlink,
                   resht=c.channel.lakes.resht, qlakeo=c.channel.lakes.qlakeo)
        if variant in REACHES:
            # nlst%dtct stays the namelist's DTRT_CH (config.F90 :828)
            got.update(qlink2=c.qlink2, qlateral=c.qlateral, velocity=c.velocity,
                       qlakei=c.channel.lakes.qlakei,
                       dtct=cp.asarray([np.float32(c.cfg.dtrt_ch)]))
            if c.cfg.channel_option == 2:
                got.update(qloss=c.qloss)
        else:
            got.update(cvol=c.cvol, dtct=c.channel.dtct)
        if c.bucket is not None:
            got.update(z_gwsubbas=c.z_gw, qout_gwsubbas=c.qout_gw)
        if c.nhd is not None:
            got.update(z_gwsubbas=c.z_nhd, qout_gwsubbas=c.qout_nhd)
        if c.gw2d is not None:
            got.update(gw_head=c.gw2d.ho, gw_excess=c.gw2d.excess, qsgwrt=c.gw2d.qsgwrt,
                       qgw_chanrt=c.gw2d.qgw_chanrt, smcrt=c.gt_out["smcrt"])
        if c.nudging is not None:              # the WRF_HYDRO_NUDGING build's RT_DOMAIN%nudge
            got.update(nudge=c.nudging.nudge)
            if c.nudging.persist:              # and each gauge's lastObs window
                got.update(lastobs_q=c.nudging.last_q, lastobs_mq=c.nudging.last_mq,
                           lastobs_qc=c.nudging.last_qc, lastobs_time=c.nudging.last_time)
        assert {k for (m, k) in want if m == n} == set(got), n
        for name, arr in got.items():
            w = want[(n, name)]
            expect = np.array([w[i] for i in range(len(w))], np.int64).astype(np.int32)
            if name == "lastobs_time":         # seconds after 2000-01-01, not bits
                have = np.asarray(arr.get(), np.int32).ravel()
            else:
                have = np.ascontiguousarray(arr.get(), np.float32).ravel().view(np.int32)
            assert np.array_equal(have[:len(expect)], expect), (n, name)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("variant", ["udmp", "udmpnudge", "udmpbias", "udmpbiascount",
                                     "udmpdiv"])
def test_a_udmp_run_resumed_from_a_checkpoint_is_word_for_word(tmp_path_factory, variant):
    """A woof checkpoint of a UDMP_OPT = 1 run carries the NHD buckets, the
    reaches' last nudges and the nudging observation window, with temporal
    persistence the lastObs window and t0Discharge, and the diversions'
    gauge flows: two cycles, checkpoint, two more equal four straight."""
    import cupy as cp

    def drive(c, cycles):
        g = _gen()
        nx, ny, _ = g.GRIDS[variant]
        smois = cp.zeros((g.NSOIL, ny, nx), cp.float32)
        sh2o = cp.zeros_like(smois)
        head = cp.zeros((ny, nx), cp.float32)
        for n, (sm, sh, infx, sold) in enumerate(g.cycles(variant), start=1):
            if n in cycles:
                smois[...] = cp.asarray(sm)
                sh2o[...] = cp.asarray(sh)
                c.exchange(smois=smois, sh2o=sh2o, infxsrt=cp.asarray(infx),
                           soldrain=cp.asarray(sold), sfcheadrt=head)

    _, straight = _coupled(tmp_path_factory, variant)
    drive(straight, (1, 2, 3, 4))
    _, first = _coupled(tmp_path_factory, variant)
    drive(first, (1, 2))
    arrays = {k: v.get() for k, v in first.checkpoint_arrays().items()}
    meta = first.checkpoint_metadata()
    g = _gen()
    assert ("nudge" in arrays) == (variant in g.NUDGE) and "z_nhd" in arrays
    assert ("nudging_last_time" in arrays) == (variant in g.PERSIST)
    assert ("diversion_kind" in arrays) == (variant in g.DIVERT)
    _, resumed = _coupled(tmp_path_factory, variant)
    resumed.validate_checkpoint(meta, arrays)
    resumed.restore_checkpoint(meta, arrays)
    drive(resumed, (3, 4))
    a, b = straight.digest_arrays(), resumed.digest_arrays()
    assert set(a) == set(b)
    for k in a:
        x = np.atleast_1d(np.asarray(cp.asnumpy(cp.asarray(a[k]))))
        y = np.atleast_1d(np.asarray(cp.asnumpy(cp.asarray(b[k]))))
        assert x.dtype == y.dtype and np.array_equal(x.view(np.uint8), y.view(np.uint8)), k
