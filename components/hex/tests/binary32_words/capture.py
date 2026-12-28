# SPDX-License-Identifier: Apache-2.0
"""Binary32 words of the GFS v17 physics kernels hex runs, kept as reference fixtures.

    python capture.py [NAME ...]            # recompute and compare with the committed NAME.npz
    python capture.py --write [NAME ...]    # regenerate (CUDA; record a clean woof commit)

NAMES (default all): nsst, nsst_exact, samf, satmedmf. ``nsst_exact`` is NSST in exact physics mode, without the
repairs of its latent heat and rain: those words were taken before the repairs existed.

Each fixture holds the words of a scheme's binary32 routes, in fast numerics as a forecast runs them, on small
columns: generated ones, or columns of a fixture woof already commits (named with its sha256 in ``meta``); no
forecast, flight or site data.  Keys are ``init/<pool>/<name>``, ``callNN/in/<pool>/<name>`` and
``callNN/out/<route>/<name>``; ``meta`` is JSON (card, arch, driver, NVRTC, woof commit, numerics, the scalars of
every call and the settings).  A route starts from ``init`` and carries its own state from call to call, so
replaying the calls in order reproduces every ``out`` word.  A check replays the committed ``init`` and ``in``
arrays and compares the ``out`` words only.

Exit status: 0 words equal (or written), 1 words differ.
"""
from __future__ import annotations

import os

# Fast numerics, as a forecast runs the binary32 routes (strict numerics run the binary64 ones).
os.environ.update(GPUWM_NUMERICS="fast", WOOF_HEX_NUMERICS="fast")
os.environ.pop("GPUWM_WRF_EXACT", None)

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))  # capture the checkout whose commit ``meta`` records, not an installed woof

import woof  # noqa: E402,F401  (before any `import cupy`: installs the facade on a non-CUDA backend)


def _put(out, prefix, arrays):
    import cupy as cp
    for name, value in arrays.items():
        out[f"{prefix}/{name}"] = cp.asnumpy(value) if isinstance(value, cp.ndarray) else np.array(value)


# ------------------------------------------------------------------------------------------------------------ NSST
def _nsst_points(n, rng):
    """Surface-layer forcing NSST reads over water, one generated point each (``nsst.INPUTS`` names).

    Points 0..n-5 are open ocean between 70 S and 70 N; the last four take the scheme's other paths: a lake,
    a partly ocean point (oceanfrac 0.6), a land point and a calm ocean point (wind 0.6 m/s)."""
    from woof.ocean import nsst

    rd, rocp = nsst.CON_RD, nsst.CON_RD / nsst.CON_CP
    lat = np.deg2rad(rng.uniform(-70.0, 70.0, n))
    sst = 302.0 - 28.0 * np.sin(np.abs(lat)) ** 2 + rng.uniform(-1.0, 1.0, n)
    ps = rng.uniform(98500.0, 103000.0, n)
    prsl1 = ps * 0.9935
    t1 = sst - rng.uniform(-1.0, 3.0, n)
    es = 611.2 * np.exp(17.67 * (t1 - 273.15) / (t1 - 29.65))
    q1 = rng.uniform(0.70, 0.95, n) * nsst.CON_EPS * es / (prsl1 - (1.0 - nsst.CON_EPS) * es)
    speed = rng.uniform(1.0, 17.0, n)
    speed[-1] = 0.6
    ang = rng.uniform(0.0, 2.0 * np.pi, n)
    cm = rng.uniform(0.9e-3, 1.9e-3, n)
    rho = prsl1 / (rd * t1 * (1.0 + nsst.CON_FVIRT * q1))
    fm = rng.uniform(8.0, 13.0, n)
    pts = dict(ps=ps, u1=speed * np.cos(ang), v1=speed * np.sin(ang), t1=t1, q1=q1, cm=cm,
               ch=rng.uniform(0.8e-3, 1.5e-3, n), fm=fm, fm10=fm * rng.uniform(0.75, 0.85, n), prsl1=prsl1,
               prslki=(ps / prsl1) ** rocp, prsik1=(ps / 1.0e5) ** rocp, prslk1=(prsl1 / 1.0e5) ** rocp,
               stress=rho * cm * np.maximum(speed, 1.0) ** 2, sfcemis=np.full(n, 0.97),
               dlwflx=rng.uniform(290.0, 420.0, n), wind=np.maximum(speed, 1.0), tsfco=sst,
               xlon=rng.uniform(0.0, 2.0 * np.pi, n), sinlat=np.sin(lat), oceanfrac=np.ones(n))
    pts["oceanfrac"][-3] = 0.6
    pts["rain"] = np.where(np.arange(n) % 3 == 0, rng.uniform(5.0e-5, 1.5e-3, n), 0.0)
    wet = np.ones(n, bool)
    wet[-2] = False
    lake = np.zeros(n, bool)
    lake[-4] = True
    assert set(pts) | {"sfcnsw"} == set(nsst.INPUTS)
    return pts, lat, wet, lake


def _nsst_shortwave(pts, lat, solhr):
    """Net surface shortwave over water (0.06 albedo) under a clear sky at hour ``solhr`` UTC."""
    hour = np.mod(np.rad2deg(pts["xlon"]) / 15.0 + solhr, 24.0)
    decl = np.deg2rad(20.0)
    cosz = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(np.deg2rad(15.0 * (hour - 12.0)))
    return 0.94 * 1000.0 * np.maximum(cosz, 0.0) ** 1.2


def _nsst_generate(n, spin_steps, steps, dt, solhr0):
    """Generated points, their state after a binary64 spin-up from ``nsst.cold_start`` (so the recorded calls
    start with a warm layer and a cool skin at most points) and the recorded calls: two passes a step, the
    second iterating only the calm points, as GFS's surface loop does."""
    import cupy as cp

    from woof.ocean import nsst as N

    rng = np.random.default_rng(20261222)
    pts, lat, wet, lake = _nsst_points(n, rng)
    calm = pts["wind"] < 2.0
    kw = _nsst_settings()

    def calls(first_kdt, count):
        for kdt in range(first_kdt, first_kdt + count):
            solhr = float(np.mod(solhr0 + (kdt - 1) * dt / 3600.0, 24.0))
            inputs = dict(pts, sfcnsw=_nsst_shortwave(pts, lat, solhr),
                          rain=pts["rain"] * (1.0 + 0.5 * np.sin(0.7 * kdt)))
            for it in (1, 2):
                fiter = np.ones(n, bool) if it == 1 else calm
                yield dict(kdt=kdt, iter=it, solhr=solhr, dt=dt), inputs, fiter, calm & (it == 1)

    state = N.cold_start(pts["tsfco"])
    for sc, inputs, fiter, fguess in calls(1, spin_steps):
        N.run_pass(_device(inputs), state, N.flags(*(cp.asarray(x) for x in (wet, fiter, fguess, lake))),
                   timestep=dt, kdt=sc["kdt"], solhr=sc["solhr"], **kw)
    out = {}
    _put(out, "init/state", state)
    _put(out, "init/mask", {"wet": wet, "lake": lake})
    record = []
    for c, (sc, inputs, fiter, fguess) in enumerate(calls(spin_steps + 1, steps)):
        _put(out, f"call{c:02d}/in/inputs", inputs)
        _put(out, f"call{c:02d}/in/flags", {"flag_iter": fiter, "flag_guess": fguess})
        record.append(sc)
    return out, record


def _nsst_settings():
    from woof.ocean import nsst as N
    return {k: N.GFS_V17[k] for k in ("nstf_name1", "nstf_name4", "nstf_name5", "lseaspray", "thsfc_loc")}


def _device(arrays, dtype=None):
    import cupy as cp
    return {k: cp.ascontiguousarray(cp.asarray(v, dtype=dtype or cp.float64)) for k, v in arrays.items()}


def nsst(ref=None, n: int = 20, spin_steps: int = 162, steps: int = 4, dt: float = 600.0, solhr0: float = 6.0):
    """``woof.ocean.nsst`` with GFS v17's settings, both binary32 routes a GFS v17 forecast in fast numerics can
    take: ``f32`` (``run_pass(precision="f32")``: binary32 arithmetic on the binary64 state, the binder's route)
    and ``pool_f32`` (``GfsNsstF32``, the binary32 pool's launcher with WOOF_GFS_V17_FP32_POOL=1: binary32
    state; it reads the round-to-nearest float32 of the same inputs and starting state)."""
    import cupy as cp

    from woof.core.gfs_surface_f32 import GfsNsstF32
    from woof.ocean import nsst as N

    if ref is None:
        given, record = _nsst_generate(n, spin_steps, steps, dt, solhr0)
    else:
        given = {k: ref[k] for k in ref.files if k.startswith("init/") or "/in/" in k}
        record = json.loads(str(ref["meta"]))["calls"]
    kw = _nsst_settings()
    wet, lake = given["init/mask/wet"], given["init/mask/lake"]
    init = {k: given[f"init/state/{k}"] for k in N.STATE}
    states = {"f32": _device(init), "pool_f32": _device(init, cp.float32)}
    pool = GfsNsstF32(wet.size)
    out = dict(given)
    for c, sc in enumerate(record):
        inputs = {k: given[f"call{c:02d}/in/inputs/{k}"] for k in N.INPUTS}
        fiter, fguess = given[f"call{c:02d}/in/flags/flag_iter"], given[f"call{c:02d}/in/flags/flag_guess"]
        N.run_pass(_device(inputs), states["f32"], N.flags(*(cp.asarray(x) for x in (wet, fiter, fguess, lake))),
                   timestep=sc["dt"], kdt=sc["kdt"], solhr=sc["solhr"], precision="f32", **kw)
        i32 = [cp.asarray(x, dtype=cp.int32) for x in (wet, fiter, fguess, lake)]
        pool.run_pass(_device(inputs, cp.float32), states["pool_f32"], *i32, timestep=sc["dt"], kdt=sc["kdt"],
                      solhr=sc["solhr"], **kw)
        for route, st in states.items():
            _put(out, f"call{c:02d}/out/{route}", st)
    warm = int((init["xt"][wet & ~lake] > 0).sum())
    meta = dict(n=int(wet.size), calls=record, settings=kw, warm_points_at_init=warm,
                routes={"f32": "woof.ocean.nsst.run_pass, precision f32",
                        "pool_f32": "woof.core.gfs_surface_f32.GfsNsstF32.run_pass (fast_fwd off)"},
                note=f"generated points; init is {spin_steps} binary64 steps from nsst.cold_start")
    return out, meta


# ------------------------------------------------------------------------------------------------------------ SAMF
SAMF_COLUMNS = ROOT / "tests" / "data" / "samf_ccpp" / "fixture-c55-2024052103.npz"


def samf(ref=None):
    """``woof.core.samf_ccpp.SamfGfsV17`` with ``precision="single"`` (the binary32 SAMF kernels
    samf_deep32_ccpp.cuh and samf_shal32_ccpp.cuh, NOAA's SAMFCNV_32BIT build, inside the binary64 chain:
    samfdeepcnv -> GFS_DCNV_generic_post -> samfshalcnv -> GFS_SCNV_generic_post), on the 128 real columns that
    tests/test_samf_ccpp.py grades the binary64 chain on (tests/data/samf_ccpp, 55 levels, ``ps0`` progsigma off,
    ``ps1`` progsigma on after the first step).  The inputs are that file's; only the outputs are kept here."""
    import hashlib

    import cupy as cp

    from woof.core import samf_ccpp as S

    z = np.load(SAMF_COLUMNS)
    out, settings = {}, {}
    for tag in ("ps0", "ps1"):
        ncol, km, nn, ntr, ntk, ntrac, progsig, first, restart = (int(x) for x in z[f"{tag}.scalars"][:9])
        delt = float(z[f"{tag}.scalars"][9])

        def g(n):
            return cp.asarray(np.ascontiguousarray(z[f"{tag}.in.{n}"]))
        st = dict(gt0=g("t1"), gu0=g("u1"), gv0=g("v1"), gq0=g("gq0"), clw=g("qtr"), prsl=g("prslp"),
                  delp=g("delp"), phil=g("phil"), dot=g("dot"), q=g("q"), prevsq=g("prevsq"), qmicro=g("qmicro"),
                  tkeh=g("tkeh"), tmf=g("tmf"), psp=g("psp"), garea=g("garea"), hpbl=g("hpbl"),
                  islimsk=g("islimsk"), kcnv=g("kcnv"), sigmain=g("sigmain"), sigmaout=g("sigmaout"),
                  cnvw_phy_f3d=cp.zeros((km, ncol)), rainc=cp.zeros(ncol), cldwrk=cp.zeros(ncol))
        eng = S.SamfGfsV17(km, ncol, numerics="fast", precision="single",
                           settings=S.SamfSettings(progsigma=bool(progsig)))
        diag = eng.chain(st, delt=delt, first_time_step=bool(first), restart=bool(restart))
        _put(out, f"{tag}/out/single", {k: st[k] for k in ("gt0", "gu0", "gv0", "gq0", "kcnv",
                                                             "cnvw_phy_f3d", "rainc", "cldwrk", "sigmaout")})
        for scheme in ("deep", "shallow"):
            _put(out, f"{tag}/out/single/{scheme}", diag[scheme])
        settings[tag] = dict(ncol=ncol, km=km, delt=delt, progsigma=bool(progsig), first_time_step=bool(first),
                             restart=bool(restart))
    digest = hashlib.sha256(SAMF_COLUMNS.read_bytes()).hexdigest()
    meta = dict(inputs={"path": str(SAMF_COLUMNS.relative_to(ROOT)), "sha256": digest}, settings=settings,
                routes={"single": "woof.core.samf_ccpp.SamfGfsV17(numerics='fast', precision='single').chain"},
                note="inputs are the named file's '<tag>.in.*' arrays, read as tests/samf_ccpp_case.py reads them")
    return out, meta


# -------------------------------------------------------------------------------------------------------- satmedmf
SATMEDMF_REGIMES = ("convective_land", "stable_night", "stratocumulus", "neutral_windy", "very_shallow",
                    "weakly_stable", "sea_breeze_water", "high_terrain")


def _satmedmf_columns(n, nz, nt, rng):
    """Generated columns in the WRF-layout arrays the fused entry reads ([level, column], binary32): regimes
    after tools/satmedmf_ccpp_oracle/check.columns, tracers qv, qc, qr, qi (mixing ratios, the WRF route's
    first four) and TKE last."""
    regime = np.arange(n) % len(SATMEDMF_REGIMES)
    ter = np.where(regime == 7, rng.uniform(1500.0, 2500.0, n), rng.uniform(0.0, 300.0, n))
    dz = np.where(regime == 4, 15.0, 60.0)[None, :] * (1.0 + 0.04 * np.arange(nz + 1))[:, None]
    zif = ter[None, :] + np.concatenate([np.zeros((1, n)), np.cumsum(dz[:-1], axis=0)])
    zl = 0.5 * (zif[1:] + zif[:-1]) - ter[None, :]
    ps = 101325.0 * np.exp(-ter / 8200.0) * rng.uniform(0.985, 1.01, n)
    prsi = ps[None, :] * np.exp(-(zif - ter[None, :]) / 8200.0)
    prsl = 0.5 * (prsi[1:] + prsi[:-1])
    th = 297.0 + 0.003 * zl + rng.uniform(-2.0, 2.0, n)[None, :]
    th += np.where(regime[None] == 1, np.minimum(zl, 600.0) * 0.022, 0.0)
    th += np.where(regime[None] == 2, np.maximum(zl - 900.0, 0.0) * 0.012, 0.0)
    th += np.where(regime[None] == 5, zl * 0.004, 0.0)
    t = th * (prsl / 1.0e5) ** (287.05 / 1004.6)
    speed = np.where(regime == 3, 14.0, 4.0) + rng.uniform(-1.0, 2.0, n)
    ang = rng.uniform(0.0, 2.0 * np.pi, n)
    prof = 1.0 + 0.0008 * zl
    u, v = speed * np.cos(ang) * prof, speed * np.sin(ang) * prof
    q = np.zeros((nt, nz, n))
    q[0] = 0.013 * np.exp(-zl / 2300.0) * rng.uniform(0.6, 1.0, n)
    q[1] = np.where((regime[None] == 2) & (zl > 650.0) & (zl < 1000.0), 3.5e-4, 0.0)
    q[2] = np.where((regime[None] == 0) & (zl < 3000.0), 1.0e-4, 0.0)
    q[3] = np.where((zl > 5000.0) & (zl < 7000.0) & (regime[None] % 3 == 0), 2.0e-5, 0.0)
    q[-1] = 0.12 + 0.6 * np.exp(-zl / 300.0) * np.where(regime[None] == 0, 2.0, 0.3)
    swh = np.where(regime[None] == 0, 2.0e-5 * np.exp(-zl / 3000.0), 0.0)
    hlw = np.where(q[1] > 0, -1.2e-3, -1.0e-5)
    water = np.isin(regime, (2, 6))
    hfx = np.select([regime == 0, regime == 1, regime == 4, regime == 6], [320.0, -35.0, 5.0, -10.0], 40.0)
    hfx = hfx * rng.uniform(0.8, 1.2, n)
    br = np.select([regime == 0, regime == 1, regime == 5], [-0.6, 0.18, 0.04], -0.05) * rng.uniform(0.8, 1.2, n)
    wspd = np.hypot(u[0], v[0])
    surface = dict(rho0=ps / (287.05 * t[0]), znt=np.where(water, 2.0e-4, rng.uniform(0.03, 0.8, n)),
                   vegfra=np.where(water, 0.0, rng.uniform(10.0, 90.0, n)), xland=np.where(water, 2.0, 1.0),
                   br=br, tsk=t[0] + np.select([regime == 0, regime == 1], [8.0, -4.0], 0.5),
                   hfx=hfx, qfx=np.where(regime == 1, 0.0, rng.uniform(2.0e-5, 1.5e-4, n)),
                   ust=0.04 * wspd + 0.05, wspd=wspd, u10=0.8 * u[0], v10=0.8 * v[0],
                   fm=rng.uniform(6.0, 11.0, n), fh=rng.uniform(5.0, 10.0, n), msft=rng.uniform(1.0, 1.3, n))
    cols = dict(u=u, v=v, t=t, swh=swh, hlw=hlw, prsl=prsl, prsi=prsi, zif=zif, **surface)
    return {k: np.ascontiguousarray(a, np.float32) for k, a in cols.items()}, np.ascontiguousarray(q, np.float32)


def satmedmf(ref=None, n: int = 64, nz: int = 40, nt: int = 5, dt: float = 180.0, dxdy: float = 12000.0 ** 2):
    """SA-TKE-EDMF's fused entry ``satmedmf_column_physics_f32`` (binary32 WRF-layout fields in and out), for the
    two ``satmedmf_options`` (``hr4`` and ``gfs_v17``) and both ``satmedmf_precision`` routes: ``double`` (the
    pinned binary64 column, the default) and ``single`` (woof.core.satmedmf_fast: the same headers narrowed to
    binary32).  ``dxdy`` is the one nominal cell area the entry takes; the column's area is dxdy / msft**2."""
    import cupy as cp

    from woof.core import satmedmf as sm
    from woof.core import satmedmf_fast as sf
    from woof.core.kernels import get_kernel

    if ref is None:
        cols, q = _satmedmf_columns(n, nz, nt, np.random.default_rng(20261223))
        given = {f"in/columns/{k}": a for k, a in cols.items()}
        given["in/columns/q"] = q
        scal = dict(n=n, nz=nz, nt=nt, dt=dt, dxdy=dxdy)
    else:
        given = {k: ref[k] for k in ref.files if k.startswith("in/")}
        scal = json.loads(str(ref["meta"]))["scalars"]
    n, nz, nt, dt, dxdy = (scal[k] for k in ("n", "nz", "nt", "dt", "dxdy"))
    names = ("u", "v", "t", "swh", "hlw", "prsl", "prsi", "zif", "rho0", "znt", "vegfra", "xland", "br", "tsk",
             "hfx", "qfx", "ust", "wspd", "u10", "v10", "fm", "fh", "msft")
    ins = [cp.asarray(given[f"in/columns/{k}"]) for k in names]
    qs = [cp.asarray(given["in/columns/q"][m]) for m in range(nt)]
    qptr = cp.asarray(np.array([a.data.ptr for a in qs], dtype=np.uint64))
    out = dict(given)
    for options in ("hr4", "gfs_v17"):
        for precision in ("double", "single"):
            if precision == "single":
                table, kernel, wdt, real = sf._table_f32(), sf.get_fast_physics_kernel(options), cp.float32, np.float32
            else:
                table, wdt, real = sm._table(), cp.float64, np.float64
                kernel = get_kernel(sm.option_module(options), "satmedmf_column_physics_f32")
            res = {k: cp.zeros((nz, n), cp.float32) for k in ("du", "dv", "dtheta", "dtke", "exch_h", "exch_m")}
            dqs = [cp.zeros((nz, n), cp.float32) for _ in range(nt - 1)]
            dqptr = cp.asarray(np.array([a.data.ptr for a in dqs], dtype=np.uint64))
            pblh, kpbl = cp.zeros(n, cp.float32), cp.zeros(n, cp.int32)
            capacity = sm.workspace_capacity(nz, nt)
            ws, chunk = sm._allocate_workspace(n, n, capacity, wdt)
            status = cp.zeros(4, cp.int32)
            for first in range(0, n, chunk):
                nc = min(chunk, n - first)
                kernel(((nc + 127) // 128,), (128,),
                       (np.int32(first), np.int32(nc), np.int64(n), np.int32(nz), np.int32(nt), real(dt),
                        real(dxdy), *ins, qptr, res["du"], res["dv"], res["dtheta"], res["dtke"], dqptr, pblh, kpbl,
                        res["exch_h"], res["exch_m"], ws, np.int32(capacity), table, status))
            res.update({f"dq{j}": a for j, a in enumerate(dqs)}, pblh=pblh, kpbl=kpbl, status=status)
            _put(out, f"{options}/out/{precision}", res)
    meta = dict(scalars=scal, regimes=list(SATMEDMF_REGIMES),
                routes={"double": "woof.core.satmedmf option module, satmedmf_column_physics_f32 (binary64 column)",
                        "single": "woof.core.satmedmf_fast.get_fast_physics_kernel (binary32 column)"},
                note="generated columns; q holds qv, qc, qr, qi mixing ratios and TKE last ([tracer, level, column])")
    return out, meta


def nsst_exact(ref=None):
    from woof.correct_mode import EXACT_RUN_ENV
    os.environ[EXACT_RUN_ENV] = "1"
    try:
        return nsst(ref)
    finally:
        os.environ.pop(EXACT_RUN_ENV)


CASES = {"nsst": nsst, "nsst_exact": nsst_exact, "samf": samf, "satmedmf": satmedmf}


def provenance() -> dict:
    import cupy as cp
    from woof import numerics

    def git(*args):
        return subprocess.run(("git", "-C", str(ROOT), *args), capture_output=True, text=True).stdout.strip()

    card, driver = subprocess.run(
        ("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
        capture_output=True, text=True, check=True).stdout.strip().splitlines()[0].split(", ")
    try:
        from importlib.metadata import version
        nvrtc = version("nvidia-cuda-nvrtc")
    except Exception:  # noqa: BLE001 -- system toolkit
        nvrtc = str(cp.cuda.runtime.runtimeGetVersion())
    return dict(card=card, driver=driver, nvrtc=nvrtc, arch="sm_" + cp.cuda.Device().compute_capability,
                woof_commit=git("rev-parse", "HEAD"),
                woof_main=git("merge-base", "HEAD", "refs/remotes/origin/main"),
                woof_dirty=bool(git("status", "--porcelain", "--untracked-files=no", "--", "woof", "tools",
                                str(Path(__file__).resolve()))),
                numerics=numerics.mode())


def differences(name: str, arrays: dict) -> list:
    with np.load(HERE / f"{name}.npz") as ref:
        keys = sorted(k for k in ref.files if k != "meta")
        if keys != sorted(arrays):
            return [f"keys differ: {sorted(set(keys) ^ set(arrays))}"]
        bad = []
        for k in keys:
            a, b = ref[k], np.asarray(arrays[k])
            if a.shape != b.shape or a.dtype != b.dtype:
                bad.append(f"{k}: {a.dtype}{a.shape} != {b.dtype}{b.shape}")
            elif a.tobytes() != b.tobytes():
                bad.append(f"{k}: words differ")
        return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help=", ".join(CASES))
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    status = 0
    for name in a.names or list(CASES):
        if a.write:
            arrays, meta = CASES[name]()
            meta.update(provenance())
            np.savez_compressed(HERE / f"{name}.npz", meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
            print(f"{name}: wrote {len(arrays)} arrays, {(HERE / f'{name}.npz').stat().st_size} bytes")
        else:
            with np.load(HERE / f"{name}.npz") as ref:
                arrays, meta = CASES[name](ref)
            bad = differences(name, arrays)
            print(f"{name}: {len(arrays)} arrays, {len(bad)} differ", *bad[:8], sep="\n  ")
            if bad:
                status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
