# SPDX-License-Identifier: Apache-2.0
"""Words of woof/hex's own CUDA kernels on small synthetic columns, kept as reference fixtures.

    python capture.py [NAME ...]            # recompute and compare with the committed NAME.npz
    python capture.py --write [NAME ...]    # regenerate (CUDA; record a clean woof commit)

NAMES (default all): deng, thompson_aero_sw, moving_balance, gsl_drag, grid_nudging, obs_nudging. Strict numerics are set here.
Inputs are generated (no forecast, flight or site data); keys are ``[stepN/]in|out/<pool>|<name>`` with arrays in
hex's [level, cell] layout, and ``meta`` is JSON (card, driver, NVRTC, woof commit, scalars and options).

``thompson_aero_sw`` needs the installed physics-resources packet (``woof hex physics-resources fetch``;
``WOOF_HEX_CACHE_ROOT`` points at it).

Exit status: 0 words equal (or written), 1 words differ, 3 a case's resources are not installed.
"""
from __future__ import annotations

import os

os.environ.update(GPUWM_NUMERICS="strict", WOOF_HEX_NUMERICS="strict")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
F = np.float32
sys.path.insert(0, str(ROOT))  # capture the checkout whose commit ``meta`` records, not an installed woof

import woof  # noqa: E402,F401  (before any `import cupy`: installs the facade on a non-CUDA backend)


class NotInstalled(RuntimeError):
    pass


def _put(out, prefix, arrays):
    import cupy as cp
    for name, value in arrays.items():
        out[f"{prefix}/{name}"] = cp.asnumpy(value) if isinstance(value, cp.ndarray) else np.array(value)


# ---------------------------------------------------------------------------------------------- Deng suite operation
def deng(steps: int = 4):
    """``shcu_deng`` (driver glue), ``couple_deng`` and the cloudiness merge, ``steps`` chained steps."""
    import cupy as cp

    from tools.shcu_deng_wrf471_oracle import deng_columns as DC
    from woof.core.cumulus_radiation import merge_deng_cloud
    from woof.hex.mpasphys import shcu_deng_v842 as S

    case = next(c for c in DC.build_cases() if c.name == "cold-mynn-history")
    cols = np.array([1, 2, 4, 7, 10, 13])
    nc, nl = cols.size, case.nz
    degrad = F(np.pi / 180.0)
    session = SimpleNamespace(layout=SimpleNamespace(dimensions={"nVertLevels": nl, "nCellsSolve": nc}),
                              wrfsolar_eps=None)
    service = S.DengService(session)
    state = service._ensure_state()
    for name, value in state.arrays().items():
        if name in case.state:
            v = np.asarray(case.state[name])[..., cols]
            value[...] = cp.asarray(v.reshape(value.shape).astype(value.dtype))
    out = {}
    _put(out, "init/state", state.arrays())
    mesh = {"zgrid": cp.asarray(case.ht[cols][None].astype(F)), "lonCell": cp.asarray(case.xlong[cols].astype(F) * degrad),
            "meshDensity": cp.ones(nc, dtype=cp.float32)}
    _put(out, "in/mesh", mesh)
    mavail = cp.asarray(case.state["mavail"][cols].astype(F))
    for step, row in enumerate(case.steps[:steps], 1):
        def mid(key):
            return cp.asarray(np.ascontiguousarray(row[key][:, cols].astype(F)))
        p = row["p"][:, cols]
        pw = np.concatenate([p[:1] + 0.5 * (p[:1] - p[1:2]), 0.5 * (p[1:] + p[:-1]), p[-1:] - 0.5 * (p[-2:-1] - p[-1:])])
        prepared = {"u_p": mid("u"), "v_p": mid("v"), "t_p": mid("t"), "qv_p": mid("qv"), "qc_p": mid("qc"),
                    "qr_p": mid("qr"), "pres_p": mid("p"), "pi_p": mid("pi"), "rho_p": mid("rho"),
                    "dz_p": mid("dz8w"), "z_p": mid("z_at_w"), "w_p": mid("w"),
                    "pres2_hydd_p": cp.asarray(np.ascontiguousarray(pw.astype(F)))}
        diag = {"qke": mid("qke"), "kzh": mid("exch_h"), "el_pbl": mid("el_pbl"),
                "hpbl": cp.asarray(row["pblh"][cols].astype(F)), "mavail": mavail}
        tend = {"rthratenlw": mid("rthratenlw"), "rthratensw": mid("rthratensw")}
        pre = f"step{step}/in"
        _put(out, pre + "/prepared", prepared)
        _put(out, pre + "/diag_physics", diag)
        _put(out, pre + "/tend_physics", tend)
        pools = {"prepared": prepared, "diag_physics": diag, "tend_physics": tend, "mesh": mesh,
                 "constants": {"degrad": degrad}, "configs": {"config_len_disp": float(case.dx)}}
        provider = type("P", (), {"__getitem__": lambda self, k: pools[k]})()
        provider.cp, provider.session = cp, session
        provider.native = SimpleNamespace(get_table=lambda name: [np.asarray(case.gmt, dtype=F)])
        call = SimpleNamespace(dt=float(case.dt), time_seconds=float(row["xtime"]) * 60.0)
        S.deng_step(provider, call, service)
        post = f"step{step}/out"
        _put(out, post + "/tendencies", service.tendencies)
        _put(out, post + "/state", service.state.arrays())
        _put(out, post + "/diag_physics", {"mavail": mavail})
        # couple_deng: the Deng tendencies joining physics_get_tend's sources.
        mass, theta_m, qv = prepared["rho_p"], mid("th"), prepared["qv_p"]
        rho_theta = cp.full((nl, nc), F(1.0e-3), dtype=cp.float32)
        scalars = cp.full((3, nl, nc), F(1.0e-7), dtype=cp.float32)
        _put(out, pre + "/couple", {"rho_theta": rho_theta.copy(), "scalars": scalars.copy(), "mass": mass,
                                    "theta_m": theta_m, "qv": qv})
        S.couple_deng(cp, rho_theta=rho_theta, scalars=scalars, mass=mass, theta_m=theta_m, qv=qv,
                      tendencies=service.tendencies, index_qv=0, index_qc=1, index_qr=2, nc=nc)
        _put(out, post + "/couple", {"rho_theta": rho_theta, "scalars": scalars})
        # the radiation's cloud: cldfrac = MAX(CLDFRA_SH, cldfrac), qc = CW_RAD + qc.
        cloud = S.convective_cloud(SimpleNamespace(shcu_deng_service=service,
                                                   config=SimpleNamespace(service_backends={})))
        cldfra_sh, cw_rad = cloud["deng"]
        qc = prepared["qc_p"]
        merged, _ = S.merged_condensate(cp, qc=qc, qi=cp.zeros_like(qc), qc_cu=None, qi_cu=None, cw_rad=cw_rad,
                                        f_qc=True, f_qi=True)
        base = cp.full((nl, nc), F(0.05), dtype=cp.float32)
        cldfrac, qc_radiation = merge_deng_cloud(base, qc, cldfra_sh=cldfra_sh, cw_rad=cw_rad)
        _put(out, post + "/cloud", {"cldfra_sh": cldfra_sh, "cw_rad": cw_rad, "qc": merged,
                                    "qc_radiation": qc_radiation,
                                    "cldfrac_from_0p05": cldfrac})
    meta = dict(nVertLevels=nl, nCellsSolve=nc, dt=float(case.dt), config_len_disp=float(case.dx),
                gmt=float(case.gmt), degrad=float(degrad), steps=steps,
                time_seconds=[float(r["xtime"]) * 60.0 for r in case.steps[:steps]],
                columns=f"tools/shcu_deng_wrf471_oracle {case.name} {cols.tolist()}",
                couple_scalars=["qv", "qc", "qr"], couple_theta_m="the column's theta")
    return out, meta


# ------------------------------------------------------------------------- mp_thompson_aerosols short-wave radiation
OPTS = {"config_microp_scheme": "mp_thompson_aerosols", "config_microp_re": True, "config_radt_cld_overlap": "random",
        "config_radt_cld_dcorrlen": "2.0", "config_o3climatology": True, "config_radt_mcica_seed": "pressure"}


def _sw_engine():
    from woof.hex.mpasphys import resources_build as rb, rrtmg_sw_v842 as sw
    from woof.hex.mpasphys.resources_fetch import packet_path

    try:
        rb.resolve_resource("physics-resources")
        entry = dict(rb.load_packet(packet_path())["rrtmg_sw"])
    except rb.PhysicsResourceError as exc:  # the packet is absent or refused; the caller reports it
        raise NotInstalled(f"thompson_aero_sw: {type(exc).__name__}: {exc}") from exc
    return sw, sw.load_shortwave_resources(entry, 0)


def thompson_aero_sw(nc: int = 6, nl: int = 40):
    """``bind_native_pools`` + ``shortwave_slot`` with ``config_microp_scheme = mp_thompson_aerosols`` (aer_opt 3)."""
    import cupy as cp

    sw, engine = _sw_engine()
    rng = np.random.default_rng(439)
    zi = (np.arange(nl + 1) / nl) ** 1.3
    zi = (zi[:, None] * rng.uniform(20000.0, 30000.0, nc)[None]).astype(F)
    ps = rng.uniform(94000.0, 103000.0, nc)
    p8w = (ps[None] * np.exp(-zi / 7600.0)).astype(F)
    zm = 0.5 * (zi[1:] + zi[:-1])
    p = (0.5 * (p8w[1:] + p8w[:-1])).astype(F)
    t0 = rng.uniform(265.0, 303.0, nc)[None]
    t = (np.maximum(t0 - 0.0065 * np.minimum(zm, 12000.0), 200.0) + np.maximum(zm - 18000.0, 0.0) * 0.001).astype(F)
    t8w = np.concatenate([t[:1], 0.5 * (t[1:] + t[:-1]), t[-1:]]).astype(F)
    dz = (zi[1:] - zi[:-1]).astype(F)
    pi = ((p / 1.0e5) ** (2.0 / 7.0)).astype(F)
    qv = (rng.uniform(0.004, 0.016, nc)[None] * np.exp(-zm / 2500.0) + 3.0e-6).astype(F)
    cloudy = (rng.random((nl, nc)) < 0.2) & (zm < 11000.0)
    cloudy[:, 0] = False                                                  # one clear column
    cf = np.where(cloudy, rng.uniform(0.1, 1.0, (nl, nc)), 0.0).astype(F)
    qc = np.where(cloudy & (t > 250.0), rng.uniform(1.0e-5, 6.0e-4, (nl, nc)), 0.0).astype(F)
    qi = np.where(cloudy & (t < 265.0), rng.uniform(1.0e-6, 2.0e-4, (nl, nc)), 0.0).astype(F)
    qs = np.where(cloudy & (rng.random((nl, nc)) < 0.4), rng.uniform(1.0e-6, 3.0e-4, (nl, nc)), 0.0).astype(F)
    xland = np.where(np.arange(nc) % 2 == 0, 1.0, 2.0).astype(F)
    nwfa = (10.0 ** rng.uniform(6.0, 9.7, (nl, nc))).astype(F)
    nifa = (10.0 ** rng.uniform(2.0, 7.0, (nl, nc))).astype(F)
    ht = rng.uniform(0.0, 2500.0, nc).astype(F)
    pin = np.geomspace(1.0e2, 1.0e5, 59).astype(F)
    o3 = (6.0e-6 * np.exp(-((np.log(pin) - np.log(1.0e3)) / 1.6) ** 2) + 3.0e-8).astype(F)
    o3clim = np.ascontiguousarray(o3[:, None] * rng.uniform(0.9, 1.1, nc).astype(F)[None])
    degrad, dpd = F(np.pi / 180.0), F(360.0 / 365.0)
    a = lambda v: cp.asarray(np.ascontiguousarray(v))  # noqa: E731
    pools = {
        "prepared": {k: a(v) for k, v in dict(
            pres_hyd_p=p, t_p=t, dz_p=dz, pi_p=pi, qvrad_p=qv, qcrad_p=qc, qirad_p=qi, qsrad_p=qs,
            pres2_hyd_p=p8w, t2_p=t8w, nwfa_p=nwfa, nifa_p=nifa, qv_p=qv).items()},
        "diag_physics": {"cldfrac": a(cf), "re_cloud": a(np.where(qc > 0, 8.0e-6, 2.49e-6).astype(F)),
                         "re_ice": a(np.where(qi > 0, 4.0e-5, 4.99e-6).astype(F)),
                         "re_snow": a(np.where(qs > 0, 3.0e-4, 9.99e-6).astype(F)),
                         "sfc_albedo": a(rng.uniform(0.06, 0.6, nc).astype(F)), "o3clim": a(o3clim)},
        "sfc_input": {"skintemp": a(t0[0].astype(F)), "snow": a(np.zeros(nc, F)), "xice": a(np.zeros(nc, F)),
                      "xland": a(xland)},
        "mesh": {"latCell": a((rng.uniform(-50.0, 60.0, nc)).astype(F) * degrad),
                 "lonCell": a((rng.uniform(-30.0, 30.0, nc)).astype(F) * degrad),
                 "zgrid": a(np.concatenate([ht[None], ht[None] + zi[1:]]).astype(F)),
                 "indexToCellID": cp.arange(nc, dtype=cp.int32)},
        "atm_input": {"pin": a(pin)},
    }
    scalar_state = {"dt_radtsw": F(1800.0), "has_reqc": 1, "has_reqi": 1, "has_reqs": 1}
    constants = {"degrad": degrad, "dpd": dpd}
    calendar = {"curr_julday": F(172.5), "gmt": F(12.0), "julday": np.int32(172)}
    # The reader asks for the year too; without corrections nothing uses it, so it is not part of the fixture.
    clock = dict(calendar, year=np.int32(2024))
    out = {}
    for pool, arrays in pools.items():
        _put(out, "in/" + pool, arrays)
    results = dict(diag_physics={n: cp.zeros(nc, dtype=cp.float32) for n in sw.SCALAR_OUTPUTS},
                   tend_physics={"rthratensw": cp.zeros((nl, nc), dtype=cp.float32)})
    results["diag_physics"].update(taod5502d=cp.zeros(nc, dtype=cp.float32),
                                   taod5503d=cp.zeros((nl, nc), dtype=cp.float32))
    results["diag_physics"].update({n: cp.zeros((nl + 2, nc), dtype=cp.float32) for n in sw.PROFILE_OUTPUTS})
    pools["diag_physics"].update(results["diag_physics"])
    pools["tend_physics"] = results["tend_physics"]
    pools.update(scalar_state=scalar_state, constants=constants)

    class Provider:
        def __init__(self):
            self.values = dict(pools)

        def __getitem__(self, key):
            return self.values[key]

    provider = Provider()
    provider.rrtmg_sw_v842_resources = engine
    provider.session = SimpleNamespace(layout=SimpleNamespace(dimensions={"nVertLevels": nl, "nCellsSolve": nc}))
    provider.native = SimpleNamespace(get_table=lambda name: [np.asarray(clock[name.split(".")[-1]])])
    call = SimpleNamespace(options=dict(OPTS), time_seconds=1800.0, itimestep=3, dt=60.0, pools=None)
    call.pools = sw.bind_native_pools(provider, call)
    result = sw.shortwave_slot(call)
    # the profile diagnostics are not stored by the slot itself: take them from the engine's result
    _put(out, "out/tend_physics", results["tend_physics"])
    _put(out, "out/diag_physics", {n: results["diag_physics"][n] for n in sw.SCALAR_OUTPUTS + ("taod5502d", "taod5503d")})
    _put(out, "out/engine", {n: result[n] for n in sw.PROFILE_OUTPUTS})
    meta = dict(nVertLevels=nl, nCellsSolve=nc, options=OPTS, time_seconds=1800.0, itimestep=3,
                scalars={k: float(v) for k, v in scalar_state.items()},
                constants={k: float(v) for k, v in constants.items()},
                calendar={k: float(v) for k, v in calendar.items()})
    return out, meta


# ------------------------------------------------------------------------------------------ moving-region balance
def moving_balance(nl: int = 24, nc: int = 5):
    """``moving_balance.project_columns(backend="cuda")`` (binary64 Newton) with its production NVRTC options."""
    from woof.hex import moving_balance_cuda as balance
    from woof.hex.moving_balance import project_columns, source_pressure_acceleration

    z = np.arange(nl)[:, None] * 400.0 + 200.0
    r = np.broadcast_to(1.2 * np.exp(-z / 8500), (nl, nc)) * (1.0 + np.arange(nc)[None] * 1.0e-4)
    h = r * (300.0 + 0.004 * z)
    zz = 1.0 + 0.01 * np.sin(z / 3000.0 + np.arange(nc)[None])
    dz = 400.0 + 20.0 * np.sin(np.arange(nl) * 0.7)
    v = SimpleNamespace(zz=zz, dzw=dz, rdzu=1.0 / np.concatenate([[400.0], 0.5 * (dz[1:] + dz[:-1])]),
                        fzm=np.concatenate([[0.5], dz[:-1] / (dz[1:] + dz[:-1])]),
                        fzp=np.concatenate([[0.5], dz[1:] / (dz[1:] + dz[:-1])]))
    ref = SimpleNamespace(rho_base=0.98 * r, rho_theta_base=0.99 * h, exner_base=(287 * 0.99 * h / 1e5) ** 0.4)
    q = 0.01 * np.exp(-z / 3000.0) * np.ones_like(r)
    pb = zz * 287 * ref.rho_theta_base * ref.exner_base
    old = dict(rho=r, pressure_perturbation=1e5 * (287 * zz * h / 1e5) ** 1.4 - pb,
               density_perturbation=r - ref.rho_base, scalars=q[None])
    acc = source_pressure_acceleration(old, v, [0])
    rho = r * (1 + 0.002 * np.sin(z / 2000.0))
    heat = h * (1 + 0.002 * np.cos(z / 2000.0))
    rho *= (v.dzw @ r) / (v.dzw @ rho)
    heat *= (v.dzw @ h) / (v.dzw @ heat)
    rho, heat = np.ascontiguousarray(rho), np.ascontiguousarray(heat)
    tracer = np.ascontiguousarray(r * q)
    acc = np.ascontiguousarray(acc)
    r1, h1, receipt = project_columns(rho, heat, tracer, acc, v, ref, backend="cuda")
    out = {}
    _put(out, "in", dict(rho=rho, heat=heat, tracer=tracer, acceleration=acc))
    _put(out, "in/v", vars(v))
    _put(out, "in/ref", vars(ref))
    _put(out, "out", dict(rho=r1, heat=h1))
    meta = dict(nl=nl, nc=nc, receipt={k: (v.item() if hasattr(v, "item") else v) for k, v in receipt.items()},
                newton_options=list(balance.NEWTON_OPTIONS or ()))
    return out, meta


# ---------------------------------------------------------------------------------------------- UGWP v1 + GSL drag
def _drag_columns(nc: int, nl: int):
    rng = np.random.default_rng(321)
    g, rd = 9.80665, 287.05
    sig = 1.0 - np.linspace(0.0, 1.0, nl + 1) ** 1.6
    ps = rng.uniform(80000.0, 103000.0, nc)
    prsi = 20.0 + (ps - 20.0)[None] * sig[:, None]
    prsl = 0.5 * (prsi[1:] + prsi[:-1])
    t0 = rng.uniform(255.0, 303.0, nc)
    phii = np.zeros((nl + 1, nc))
    t, q = np.zeros((nl, nc)), np.zeros((nl, nc))
    for k in range(nl):
        zk = phii[k] / g
        t[k] = np.maximum(t0 - 0.0065 * zk, 212.0) + 8.0 * np.maximum(zk - 20000.0, 0.0) / 30000.0
        q[k] = 0.012 * np.exp(-zk / 2500.0) + 2.0e-6
        phii[k + 1] = phii[k] + rd * t[k] * (1 + 0.608 * q[k]) * np.log(prsi[k] / prsi[k + 1])
    phil = 0.5 * (phii[1:] + phii[:-1])
    z = phil / g
    jet, ang = rng.uniform(15.0, 55.0, nc), rng.uniform(0.0, 2 * np.pi, nc)
    speed = jet * np.exp(-((z - 11000.0) / 5000.0) ** 2) + 9.0 * np.exp(-z / 15000.0)
    u, v = speed * np.cos(ang), speed * np.sin(ang)
    land = np.arange(nc) % 4 != 3
    var = np.where(land, rng.uniform(80.0, 600.0, nc), 0.0)
    lat = rng.uniform(-70.0, 70.0, nc)
    hpbl = rng.uniform(200.0, 2500.0, nc)
    cols = dict(u=u, v=v, t=t, q=q, prsl=prsl, prslk=(prsl / 1.0e5) ** (rd / 1004.6), phil=phil, prsi=prsi,
                phii=phii, hpbl=hpbl, br1=rng.uniform(-1.0, 2.0, nc), slmsk=np.where(land, 1.0, 0.0),
                dx=np.array([3000.0, 13000.0, 25000.0, 60000.0])[np.arange(nc) % 4], xlat_d=lat,
                sinlat=np.sin(np.deg2rad(lat)), rain=np.where(np.arange(nc) % 2 == 0, 8.0e-4, 0.0),
                kpbl=np.array([max(1, int(np.searchsorted(z[:, c], hpbl[c]))) for c in range(nc)], np.int32),
                vtype=rng.integers(1, 18, nc).astype(np.int32))
    stat = dict(var=var, oc1=rng.uniform(0.5, 3.0, nc), varss=np.where(land, rng.uniform(5.0, 150.0, nc), 0.0),
                oc1ss=rng.uniform(0.5, 3.0, nc), elvmax=np.where(land, rng.uniform(300.0, 2500.0, nc), 0.0),
                oa4=rng.uniform(-0.5, 0.5, (4, nc)), ol4=rng.uniform(0.05, 0.8, (4, nc)),
                oa4ss=rng.uniform(-0.5, 0.5, (4, nc)), ol4ss=rng.uniform(0.05, 0.8, (4, nc)))
    nominal_zu = np.linspace(100.0, 47000.0, nl)
    return cols, stat, nominal_zu


def gsl_drag(nc: int = 8, nl: int = 55):
    """``ugwpv1_gsldrag.GfsV17Drag`` on CUDA, binary64 and binary32, GFS v17 switches and all four parts on."""
    from woof.core import ugwpv1_gsldrag as m

    cols, stat, zu = _drag_columns(nc, nl)
    out = {}
    _put(out, "in/columns", cols)
    _put(out, "in/statics", stat)
    _put(out, "in", {"nominal_zu": zu})
    settings = {"gfs_v17": m.GfsV17DragSettings.for_mesh(25000.0),
                "all_parts": m.GfsV17DragSettings.for_mesh(25000.0, do_gsl_drag_ss=True)}
    for tag, s in settings.items():
        for precision in ("double", "single"):
            drag = m.GfsV17Drag(zu, s, precision=precision, threads=64)
            _put(out, f"out/{tag}/{precision}", drag.run(cols, stat, dtp=150.0, components=True))
    meta = dict(nc=nc, nl=nl, dtp=150.0, settings={k: s.receipt() for k, s in settings.items()},
                note="synthetic columns; the real-column deck of WOOF_GFSV17_DRAG_DECK is not part of this")
    return out, meta


# -------------------------------------------------------------------------------- nudging seats, kernel by kernel
def _recorded(kernels, out):
    """``kernels`` wrapped so every launch stores its arguments and the arrays it changed, in launch order."""
    import cupy as cp

    count = [0]

    def wrap(name, kernel):
        def launch(grid, block, args):
            count[0] += 1
            key = f"{count[0]:02d}-{name}"
            before = {i: cp.asnumpy(a) for i, a in enumerate(args) if isinstance(a, cp.ndarray)}
            _put(out, f"in/{key}", {f"arg{i:02d}": before.get(i, a) for i, a in enumerate(args)})
            _put(out, f"in/{key}", {"grid": grid, "block": block})
            kernel(grid, block, args)
            for i, old in before.items():
                new = cp.asnumpy(args[i])
                if new.tobytes() != old.tobytes():
                    _put(out, f"out/{key}", {f"arg{i:02d}": new})
        return launch

    return {name: wrap(name, kernel) for name, kernel in kernels.items()}


def _winds(rng, nz, nc):
    return dict(theta_m=(300.0 + 4.0 * np.arange(nz)[:, None] + rng.normal(0, 1, (nz, nc))).astype(F),
                qv=(0.012 * np.exp(-np.arange(nz) / 3.0)[:, None] * rng.uniform(.6, 1.2, (nz, nc))).astype(F),
                u=rng.normal(5, 4, (nz, nc)).astype(F), v=rng.normal(-2, 4, (nz, nc)).astype(F))


def grid_nudging():
    """``HexNudging.tendencies``: the difference, wrf_weights and relax kernels, PBL switches and zfac on.

    The wind reconstruction and edge coupling around them need a mesh and are not recorded."""
    import cupy as cp

    from woof.hex import fdda_nudging as nudging
    from woof.spectral_nudging.config import NudgingConfig

    nz, nc, dt = 8, 6, 30.0
    rng = np.random.default_rng(122)
    z = np.cumsum(np.full((nz + 1, nc), 400.0) + rng.uniform(0, 80, (nz + 1, nc)), axis=0)
    z = (z - z[:1] + rng.uniform(0, 900, (1, nc))).astype(F)
    base = _winds(rng, nz, nc)
    analysis = [{"temperature": (base["theta_m"] / (F(1) + (F(461.6) / F(287)) * base["qv"])
                                 + rng.normal(0, 1.5, (nz, nc))).astype(F),
                 "qv": (base["qv"] * F(1.1 + .07 * i)).astype(F),
                 "u": (base["u"] + rng.normal(0, 3, (nz, nc))).astype(F),
                 "v": (base["v"] + rng.normal(0, 3, (nz, nc))).astype(F)} for i in range(2)]
    pblh = rng.uniform(300, 2500, nc).astype(F)
    settings = dict(enabled=True, convention="wrf", mode="grid", gfdda_interval_m=60.0, boundary_cells=1,
                    cutoff_x=0, cutoff_y=0, guv=3e-4, gt=3e-4, gq=1e-4, if_no_pbl_nudging_uv=1,
                    if_no_pbl_nudging_t=0, if_no_pbl_nudging_q=1, if_zfac_t=1, k_zfac_t=2, if_zfac_uv=0,
                    if_zfac_q=0)
    mesh = SimpleNamespace(n_cells=nc, n_edges=7, attrs={},
                           arrays={"latCell": np.zeros(nc), "lonCell": np.zeros(nc)})
    frames = [nudging.AnalysisFrame(None, "t", i * 3600.0, "") for i in range(2)]
    forcing = nudging.HexNudging(
        NudgingConfig(**settings), frames=frames, mesh=mesh,
        prep_geometry=SimpleNamespace(n_cells=nc, n_edges=7), physics_geometry=None, zgrid=z,
        scalar_names=("qv", "qc"), dt=dt, kernel_cache=None, run_seconds=3600.0,
        pbl_height=lambda: cp.asarray(pblh))
    device = [{k: cp.asarray(v) for k, v in fields.items()} for fields in analysis]
    forcing._frame_device = lambda index: device[index]
    winds = {"u": cp.asarray(base["u"]), "v": cp.asarray(base["v"])}
    forcing._reconstruct = lambda normal: winds
    # tendencies() allocates the weight buffers uninitialised; zeros keep leftover pool memory out of the words.
    forcing.weights = {k: cp.zeros((nz, nc), dtype=cp.float32) for k in ("uv", "t", "q")}
    out = {}
    forcing.kernels = _recorded(forcing.kernels, out)
    tend = forcing.tendencies(time_seconds=dt, theta_m=cp.asarray(base["theta_m"]),
                              scalars=cp.asarray(np.stack([base["qv"], np.zeros_like(base["qv"])])),
                              normal_velocity=None, pblh=cp.asarray(pblh))
    _put(out, "out/tendency", tend)
    return out, dict(nz=nz, nc=nc, dt=dt, settings=settings)


def obs_nudging():
    """``HexObsNudging.step_tendencies`` over two steps: publish, clock, ratios, errob, vif and nudob kernels.

    A 25-cell synthetic mesh; the wind reconstruction and edge coupling are not recorded."""
    import cupy as cp
    from scipy.spatial import Delaunay

    from woof.hex import obs_nudging as obs

    nz, dt = 6, 180.0
    rng = np.random.default_rng(122)
    lat, lon = np.meshgrid(np.arange(39.5, 40.51, 0.25), np.arange(-100.5, -99.49, 0.25), indexing="ij")
    lat = lat.ravel() + rng.uniform(-0.03, 0.03, lat.size)
    lon = lon.ravel() + rng.uniform(-0.03, 0.03, lon.size)
    nc = lat.size
    triangles = Delaunay(np.stack([lon, lat], axis=1)).simplices
    vertices = [[v for v, tri in enumerate(triangles) if c in tri] for c in range(nc)]
    voc = np.full((nc, max(map(len, vertices))), -1, dtype=np.int64)
    for c, row in enumerate(vertices):
        voc[c, :len(row)] = row
    mesh = SimpleNamespace(n_cells=nc, attrs={"sphere_radius": 6371229.0}, arrays={
        "latCell": np.radians(lat), "lonCell": np.radians(lon), "verticesOnCell": voc,
        "nEdgesOnCell": np.array([len(v) for v in vertices]), "cellsOnVertex": triangles.astype(np.int64)})
    zgrid = np.concatenate([np.zeros((1, nc)), np.cumsum(rng.uniform(250, 450, (nz, 1)) * np.ones((1, nc)), axis=0)])
    zgrid = (zgrid + rng.uniform(0, 300, (1, nc))).astype(F)
    # Two surface reports, one single-level upper-air report and one three-level sounding.
    rows = dict(latitude=[39.9, 40.2, 40.05, 39.75, 39.75, 39.75], longitude=[-100.1, -99.8, -99.95, -100.2,
                -100.2, -100.2], rko=[1.0, 1.0, -99.0, -99.0, -99.0, -99.0], nlev=[1, 1, 1, 3, 3, 3],
                lev=[1, 1, 1, 1, 2, 3], time=[0.05, 0.15, 0.08, 0.1, 0.1, 0.1])
    rows = {k: np.asarray(v, dtype=np.float64 if k in ("latitude", "longitude") else F) for k, v in rows.items()}
    pressure = [-888888.0, -888888.0, 90.0, 95.0, 88.0, 80.0]
    rows["varobs"] = np.array([[rng.normal(4, 2), rng.normal(-1, 2), rng.normal(290, 3), rng.uniform(.002, .009),
                                p if p > 0 else 99.0, -888888.0] for p in pressure], dtype=F)
    rows["metadata"] = {"source": "synthetic"}
    settings = obs._run_defaults() | dict(
        obs_nudge_opt=1, max_obs=100, fdda_end=120.0, obs_nudge_wind=1, obs_nudge_temp=1, obs_nudge_mois=1,
        obs_no_pbl_nudge_t=1, obs_no_pbl_nudge_q=1, obs_rinxy=60.0, obs_twindo=0.5, obs_ionf=1,
        obs_coef_wind=6e-4, obs_coef_temp=5e-4, obs_coef_mois=4e-4)
    surface = dict(u10=rng.normal(3, 2, nc).astype(F), v10=rng.normal(-1, 2, nc).astype(F),
                   th2=rng.normal(298, 1, nc).astype(F), kpbl=rng.integers(2, 4, nc).astype(np.int32),
                   regime=rng.choice([1.0, 2.0, 4.0], nc).astype(F), pblh=rng.uniform(300, 1500, nc).astype(F))
    surface = {k: cp.asarray(v) for k, v in surface.items()} | {"sfclay": 1, "stepbl": 1}
    forcing = obs.HexObsNudging(
        SimpleNamespace(**settings), observations=rows, mesh=mesh,
        prep_geometry=SimpleNamespace(n_cells=nc, n_edges=1), physics_geometry=None, zgrid=zgrid,
        scalar_names=("qv",), dt=dt, kernel_cache=None, surface=lambda: surface)
    out = {}
    forcing.k = _recorded(forcing.k, out)
    base = _winds(rng, nz, nc)
    winds = {"u": cp.asarray(base["u"]), "v": cp.asarray(base["v"])}
    forcing._reconstruct = lambda normal: winds
    pb = (100000.0 * np.exp(-(0.5 * (zgrid[1:] + zgrid[:-1])) / 8000.0)).astype(F)
    pp = rng.normal(0, 150, (nz, nc)).astype(F)
    for step in range(2):
        tend = forcing.step_tendencies(
            time_seconds=step * dt, theta_m=cp.asarray(base["theta_m"]), qv=cp.asarray(base["qv"]),
            normal_velocity=None, pressure_base=cp.asarray(pb), pressure_perturbation=cp.asarray(pp),
            surface=surface)
        _put(out, f"out/step{step + 1}/tendency", tend)
    return out, dict(nz=nz, nc=nc, dt=dt, settings=settings, admitted=forcing.count)


CASES = {"deng": deng, "thompson_aero_sw": thompson_aero_sw, "moving_balance": moving_balance,
         "gsl_drag": gsl_drag, "grid_nudging": grid_nudging, "obs_nudging": obs_nudging}


def provenance() -> dict:
    import cupy as cp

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
    return dict(card=card, driver=driver, nvrtc=nvrtc, woof_commit=git("rev-parse", "HEAD"),
                woof_main=git("merge-base", "HEAD", "refs/remotes/origin/main"),
                woof_dirty=bool(git("status", "--porcelain", "--untracked-files=no", "--", "woof", "tools",
                                str(Path(__file__).resolve()))),
                numerics="strict")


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
        try:
            arrays, meta = CASES[name]()
        except NotInstalled as exc:
            print(exc)
            status = status or 3
            continue
        if a.write:
            meta.update(provenance())
            np.savez_compressed(HERE / f"{name}.npz", meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
            print(f"{name}: wrote {len(arrays)} arrays, {(HERE / f'{name}.npz').stat().st_size} bytes")
        else:
            bad = differences(name, arrays)
            print(f"{name}: {len(arrays)} arrays, {len(bad)} differ", *bad[:8], sep="\n  ")
            if bad:
                status = 1  # outranks "not installed"
    return status


if __name__ == "__main__":
    sys.exit(main())
