# SPDX-License-Identifier: Apache-2.0
"""Gates of the column route's hand-over into the GFS pool and back, on real columns.

Forward: :func:`woof.core.gfs_state.from_column_state` (the phase-one atmosphere and the dry mixing ratios of the
transported scalars into the CCPP pool: moist fractions ``q = r / (1 + r_v)``, exner from pressure with GFS's
constants, geopotential above the ground) and :func:`woof.core.gfs_state.tendencies` (the group's result back to the
dycore's terms: dtheta/dt at MPAS's exner, du/dt, dv/dt, d(r)/dt of each carried tracer).  Both are smooth algebra:
no branch is held.  Their tangent-linear and adjoint are GENERATED from that source by :mod:`.gen_bookkeeping`
(:mod:`.generated.handover_gen`, pinned by digest); this module judges them against the forward.

The column side of a derivative is a dict keyed as the forward's inputs: ``atm[key]`` for the atmosphere keys
(temperature, u, v, pressure, p_interface, z_interface, exner) and ``scal[name]`` for our scalar names; the GFS side is
a :class:`.pool.DerivPool`.
"""
from __future__ import annotations

from woof.core import gfs_state as GS

from .generated.handover_gen import state_in_ad, state_in_tl, state_out_ad, state_out_tl  # noqa: F401
from .pool import HostDraws

ATM_KEYS = ("temperature", "u", "v", "pressure", "p_interface", "z_interface", "exner")
FORWARD_IN = ("gfs_state.from_column_state",)
FORWARD_OUT = ("gfs_state.tendencies",)


def column_state_from_pool(pool: dict, seed: int = 0):
    """A real column state (the route's phase-one atmosphere and dry mixing ratios) made from a harness pool: T, u,
    v, pressures and exner of the pool, heights from its geopotential over a terrain of 0-3 km, r = q / (1 - q_v)."""
    import cupy as cp
    rng = HostDraws(cp, seed)
    t = pool["physics_timestep_initial_air_temperature"]
    nlev, ncol = t.shape
    zi = pool["geopotential_at_interface"] / GS.CON_G + rng.uniform(0.0, 3000.0, ncol)[None, :]
    atm = {"temperature": t.copy(), "u": pool["physics_timestep_initial_x_wind"].copy(),
           "v": pool["physics_timestep_initial_y_wind"].copy(), "pressure": pool["air_pressure"].copy(),
           "p_interface": pool["air_pressure_at_interface"].copy(), "z_interface": zi,
           "exner": pool["dimensionless_exner_function"].copy()}
    q = pool["physics_timestep_initial_tracer_concentration"]
    scal = {}
    for n, name in enumerate(GS.TRACERS):
        key = GS.ENGINE_NAMES.get(name, name)
        scal[key] = q[n] / (1.0 - q[0]) if name in GS._PER_MASS else q[n].copy()
    return atm, scal


def gates(pool: dict, sizes=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7), seed=0, dt=360.0) -> dict:
    """TL against centred FD of the real from_column_state / tendencies, per input, and the dot test (both forms),
    on the columns of a harness pool."""
    import cupy as cp
    from .check import EPS, _dot_forms, _scale, credible_central
    from .pool import DerivPool, pool_shapes
    atm, scal = column_state_from_pool(pool, seed)
    st = GS.from_column_state(atm, scal)
    shapes = pool_shapes(st.fields)
    rng = HostDraws(cp, seed + 1)
    names = [("atm", k) for k in ATM_KEYS] + [("scal", k) for k in scal]
    out = {"state_in": [], "state_out": []}

    def _judged(name, tls, fds, sides, sizes, scale=1.0):
        """One input's verdict: each output's estimate as the slot gates read it (:func:`credible_central`: the size
        closest to 1, believed no closer than the finer sizes let it be), the worst of them.  The hand-over is
        smooth algebra but for the ``max(qv, 0)`` of the moist conversion (words of qv exactly 0 are a kink the tangent
        does not know of), so each size reads only the words where the forward alone shows its step crosses no switch
        (``forward_mask``: :func:`.check._smooth_steps`); an output whose resolved estimate no finer size checked reads as
        infinitely far from 1 (nothing accepts it pointwise here)."""
        worst, at, unchecked = None, None, []
        for o, fd in fds.items():
            tt = float(cp.sqrt(cp.sum(tls[o] * tls[o])))
            # resolved as the gate always judged it (``scale`` carries dt for the tendencies); the rounding of the
            # difference itself is the output's own, eps |y|
            res = {h: tt > 1e6 * float(cp.sqrt(cp.sum(x[1] * x[1]))) * EPS / h * scale for h, x in fd.items()}
            got = credible_central(tls[o], sizes, {h: x[0] for h, x in fd.items()}, {h: x[1] for h, x in fd.items()},
                                   resolved=res, forward_mask=True,
                                   sides={h: sides[o][h] for h in fd})
            dev = got["dev"]
            if dev is None and got["unchecked_on_switches"]:
                unchecked.append(o[0] if o[1] is None else f"{o[0]}[{o[1]}]")
                dev = float("inf")
            if dev is not None and (worst is None or dev > worst):
                worst, at = dev, got["h"]
        row = {"input": name, "worst_dev": worst, "h": at}
        if unchecked:
            row["unchecked_on_switches"] = unchecked
        return row

    for kind, key in names:
        src = atm if kind == "atm" else scal
        v = rng.standard_normal(src[key].shape) * _scale(src[key])
        d = DerivPool(shapes)
        state_in_tl(atm, scal, {key: v} if kind == "atm" else {}, {key: v} if kind == "scal" else {}, d)
        fds = {}                                 # (output, tracer) -> size -> (fd, |y| magnitude)
        sds = {}                                 # (output, tracer) -> size -> (y+ - y, y - y-)
        tls = {}
        for h in sizes:
            p_, m_ = dict(src), dict(src)
            p_[key] = src[key] + h * v
            m_[key] = src[key] - h * v
            fp = GS.from_column_state(p_ if kind == "atm" else atm, p_ if kind == "scal" else scal).fields
            fm = GS.from_column_state(m_ if kind == "atm" else atm, m_ if kind == "scal" else scal).fields
            for o in fp:
                if not hasattr(fp[o], "shape") or o not in d:
                    continue
                # a tracer array is judged tracer by tracer: its species differ by many orders of magnitude
                parts = range(fp[o].shape[0]) if fp[o].ndim == 3 else [None]
                for n in parts:
                    sel = (lambda a: a[n]) if n is not None else (lambda a: a)  # noqa: E731
                    tls[(o, n)] = sel(d[o])
                    fds.setdefault((o, n), {})[h] = ((sel(fp[o]) - sel(fm[o])) / (2 * h),
                                                     cp.maximum(cp.abs(sel(fp[o])), cp.abs(sel(fm[o]))))
                    sds.setdefault((o, n), {})[h] = (sel(fp[o]) - sel(st.fields[o]), sel(st.fields[o]) - sel(fm[o]))
        out["state_in"].append(_judged(f"{kind}:{key}", tls, fds, sds, sizes))
    # tendencies: the state as a step leaves it (the start state plus increments of a step's size)
    f = st.fields
    f["air_temperature"] += 0.5 * rng.standard_normal(f["air_temperature"].shape)
    f["x_wind"] += 0.5 * rng.standard_normal(f["x_wind"].shape)
    f["y_wind"] += 0.5 * rng.standard_normal(f["y_wind"].shape)
    f["tracer_concentration"] *= 1.0 + 0.01 * rng.standard_normal(f["tracer_concentration"].shape)
    ins = ["air_temperature", "physics_timestep_initial_air_temperature", "x_wind", "physics_timestep_initial_x_wind",
           "y_wind", "physics_timestep_initial_y_wind", "tracer_concentration",
           "physics_timestep_initial_tracer_concentration", "_mpas_exner"]
    t0 = GS.tendencies(st, dt)                    # the state the steps' increments are taken about (fixed from here)
    for name in ins:
        v = rng.standard_normal(f[name].shape) * _scale(f[name])
        d = DerivPool(shapes)
        d(name)[...] = v
        tl = state_out_tl(st, d, dt)
        fds = {}
        sds = {}
        for h in sizes:
            fp = {k: (a.copy() if hasattr(a, "copy") else a) for k, a in f.items()}
            fm = {k: (a.copy() if hasattr(a, "copy") else a) for k, a in f.items()}
            fp[name] = fp[name] + h * v
            fm[name] = fm[name] - h * v
            if name == "tracer_concentration":
                fp["specific_humidity"], fm["specific_humidity"] = fp[name][0], fm[name][0]
            tp = GS.tendencies(GS.GfsState(fields=fp, present=st.present), dt)
            tm = GS.tendencies(GS.GfsState(fields=fm, present=st.present), dt)
            for o in tl:
                fds.setdefault((o, None), {})[h] = ((tp[o] - tm[o]) / (2 * h),
                                                    cp.maximum(cp.abs(tp[o]), cp.abs(tm[o])))
                sds.setdefault((o, None), {})[h] = (tp[o] - t0[o], t0[o] - tm[o])
        out["state_out"].append(_judged(name, {(o, None): tl[o] for o in tl}, fds, sds, sizes, scale=dt))
    # dot tests (sum of squares form judged)
    va, vs = {k: rng.standard_normal(atm[k].shape) * _scale(atm[k]) for k in ATM_KEYS}, \
        {k: rng.standard_normal(scal[k].shape) * _scale(scal[k]) for k in scal}
    d = DerivPool(shapes)
    state_in_tl(atm, scal, va, vs, d)
    l2 = sum(float(cp.sum(x * x)) for x in d.values())
    aatm, ascal = state_in_ad(atm, scal, d.copy())
    r2 = sum(float(cp.sum(aatm[k] * va[k])) for k in aatm) + sum(float(cp.sum(ascal[k] * vs[k])) for k in ascal)
    out["dot_state_in"] = abs(l2 - r2) / max(abs(l2), abs(r2))
    v0 = DerivPool(shapes)
    for name in ins:
        v0(name)[...] = rng.standard_normal(f[name].shape) * _scale(f[name])
    tl = state_out_tl(st, v0, dt)
    l2 = sum(float(cp.sum(x * x)) for x in tl.values())
    a = DerivPool(shapes)
    state_out_ad(st, tl, a, dt)
    from .pool import dot
    r2 = dot(v0, a)
    out["dot_state_out"] = abs(l2 - r2) / max(abs(l2), abs(r2))
    out["worst_dev"] = max([r["worst_dev"] for r in out["state_in"] + out["state_out"] if r["worst_dev"] is not None])
    del _dot_forms
    return out
