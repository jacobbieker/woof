"""The anelastic leaf's dry CBL against the compressible leaf's.

The em_les-shaped free-convection case of
:mod:`woof.verify.cases.convective_boundary_layer` runs on the compressible
dycore under the 3-D Smagorinsky closure (km_opt = 3, Cs 0.18), with the
prescribed surface heat flux and drag of isfflx = 0.  The anelastic leaf
(:mod:`woof.core.anelastic.leaf`) runs the same case: the same w-level
heights (the compressible domain's base-state levels), the same sounding
as its base state, the same start (the compressible build's seeded
theta perturbation), the same heat flux, drag coefficient and Smagorinsky
constant, the same step.  Both are sampled every ``sample_every_s`` and
their horizontal-slab statistics averaged over the last
``average_minutes``:

* ``zi``: the height of the minimum resolved heat flux;
* ``wvar_peak``: the peak resolved var(w), over w*^2 (w* the convective
  velocity scale, (g/theta Q zi)^(1/3));
* ``theta_ml``: the mixed layer's mean theta (0.2 to 0.8 zi);
* ``flux_03``: the resolved heat flux at 0.3 zi, over Q.

:func:`compare` returns both sets and their differences.  The equations
differ (anelastic vs fully compressible, a free-slip lid vs a damped top,
different pressure and SGS details), so the comparison asks for the same
boundary layer to within bands, not the same words.
"""
from __future__ import annotations

import numpy as np

from woof.verify.cases import convective_boundary_layer as cbl


def _stats(theta, w_levels, wth, z_mass, q):
    """The comparison's numbers from slab-mean profiles (float64)."""
    k = int(np.argmin(wth))
    zi = float(z_mass[k])
    wstar = (9.81 / 300.0 * q * zi) ** (1.0 / 3.0)
    ml = (z_mass > 0.2 * zi) & (z_mass < 0.8 * zi)
    k03 = int(np.argmin(np.abs(z_mass - 0.3 * zi)))
    return dict(zi=zi, wstar=wstar, wvar_peak=float(w_levels.max() / wstar ** 2),
                theta_ml=float(theta[ml].mean()) if ml.any() else float("nan"),
                flux_03=float(wth[k03] / q))


def _slab(cp, a):
    return cp.asnumpy(a.astype(cp.float64).mean(axis=(1, 2)))


def run_compressible(cfg, *, seed=0, sample_every_s=60.0, average_minutes=20.0):
    import cupy as cp

    from woof.core.dycore import run_steps, stability_report
    state = cbl.build(cfg, seed=seed)
    z = state.height_half()
    z_mass = np.asarray(cp.asnumpy(z) if hasattr(z, "get") else z, float)
    if z_mass.ndim == 3:
        z_mass = z_mass.mean(axis=(1, 2))
    n_total = int(round(cfg.run_seconds / cfg.dt))
    n_chunk = max(int(round(sample_every_s / cfg.dt)), 1)
    keep = int(round(average_minutes * 60.0 / sample_every_s))
    samples = []
    done = 0
    while done < n_total:
        n = min(n_chunk, n_total - done)
        run_steps(state, cfg, n)
        done += n
        prof = cbl._slab_profiles(state, cfg)
        wm = 0.5 * (state.w[:-1] + state.w[1:])
        wp = wm - wm.mean(axis=(1, 2), keepdims=True)
        samples.append((prof["theta"], _slab(cp, wp * wp), prof["wth_res"]))
    nan = bool(stability_report(state, cfg)["nan"])
    tail = samples[-keep:]
    mean = [np.mean([s[i] for s in tail], axis=0) for i in range(3)]
    out = _stats(*mean, z_mass, cfg.tke_heat_flux)
    out.update(nan=nan, profiles=dict(z=z_mass, theta=mean[0], wvar=mean[1], wth=mean[2]))
    return out, state


def anelastic_config(cfg, state):
    """The anelastic leaf's settings for the compressible case ``cfg``,
    on the compressible domain's w-level heights and sounding."""
    import cupy as cp

    from woof.core.anelastic.leaf import AnelasticConfig
    from woof.core import constants as c
    phb = cp.asnumpy(state.phb).astype(np.float64)
    ht = cp.asnumpy(state.ht).astype(np.float64)
    if phb.ndim == 3:
        z_w = (phb / c.G - ht[None]).mean(axis=(1, 2))
    else:
        z_w = phb / c.G - float(ht.mean())
    z_w = z_w - z_w[0]
    thb = cp.asnumpy(state.thb).astype(np.float64)
    theta0 = thb.mean(axis=(1, 2)) if thb.ndim == 3 else thb
    return AnelasticConfig(
        nx=cfg.nx, ny=cfg.ny, dx=cfg.dx, dy=cfg.dy, z_w=tuple(z_w), dt=cfg.dt,
        theta0=tuple(theta0), p_surface=float(cfg.p_surf),
        smagorinsky=cfg.c_s, surface_heat_flux=cfg.tke_heat_flux,
        drag_coefficient=cfg.tke_drag_coefficient)


def run_anelastic(cfg, *, seed=0, sample_every_s=60.0, average_minutes=20.0):
    """The same case on the anelastic leaf, started from the compressible
    build's perturbation."""
    import cupy as cp

    from woof.core.anelastic.leaf import AnelasticLeaf
    start = cbl.build(cfg, seed=seed)
    leaf = AnelasticLeaf.build(anelastic_config(cfg, start))
    s = leaf.zeros()
    s.theta = cp.ascontiguousarray(start.thp.astype(cp.float32))
    z_w = np.asarray(leaf.cfg.z_w)
    z_mass = 0.5 * (z_w[1:] + z_w[:-1])
    n_total = int(round(cfg.run_seconds / cfg.dt))
    n_chunk = max(int(round(sample_every_s / cfg.dt)), 1)
    keep = int(round(average_minutes * 60.0 / sample_every_s))
    theta0 = cp.asnumpy(leaf.theta0).astype(np.float64)
    samples = []
    done = 0
    while done < n_total:
        n = min(n_chunk, n_total - done)
        leaf.step(s, n=n)
        done += n
        th = s.theta
        wm = 0.5 * (s.w[:-1] + s.w[1:])
        wp = wm - wm.mean(axis=(1, 2), keepdims=True)
        tp = th - th.mean(axis=(1, 2), keepdims=True)
        samples.append((theta0 + _slab(cp, th), _slab(cp, wp * wp), _slab(cp, wp * tp)))
    nan = not bool(cp.isfinite(s.theta).all()) or not bool(cp.isfinite(s.w).all())
    tail = samples[-keep:]
    mean = [np.mean([x[i] for x in tail], axis=0) for i in range(3)]
    out = _stats(*mean, z_mass, cfg.tke_heat_flux)
    out.update(nan=nan, profiles=dict(z=z_mass, theta=mean[0], wvar=mean[1], wth=mean[2]))
    return out, (leaf, s)


def compare(*, nx=48, ny=48, nz=48, dx=100.0, ztop=2400.0, dt=0.5, minutes=60.0,
            average_minutes=20.0, seed=0) -> dict:
    """Both leaves on the same case; returns their statistics and the
    differences (anelastic minus compressible, relative for zi and var(w))."""
    cfg = cbl.make_config(nx=nx, ny=ny, nz=nz, dx=dx, ztop=ztop, dt=dt,
                          minutes=minutes, km_opt=3)
    comp, _ = run_compressible(cfg, seed=seed, average_minutes=average_minutes)
    anel, _ = run_anelastic(cfg, seed=seed, average_minutes=average_minutes)
    return dict(
        compressible={k: v for k, v in comp.items() if k != "profiles"},
        anelastic={k: v for k, v in anel.items() if k != "profiles"},
        zi_rel=anel["zi"] / comp["zi"] - 1.0,
        wvar_rel=anel["wvar_peak"] / comp["wvar_peak"] - 1.0,
        theta_ml_diff=anel["theta_ml"] - comp["theta_ml"],
        flux_03_diff=anel["flux_03"] - comp["flux_03"],
        profiles=dict(compressible=comp["profiles"], anelastic=anel["profiles"]))


__all__ = ["anelastic_config", "compare", "run_anelastic", "run_compressible"]
