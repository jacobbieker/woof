"""GNSS radio-occultation refractivity in the regional 4dvar engine (fork; "RDA anywhere" item A4).

Over the open ocean WIS2 has ships, buoys, scatterometer winds and AMVs, and nothing that sees temperature and
humidity aloft.  Radio occultation does: each profile gives refractivity ``N`` against height above mean sea level,
from the lower troposphere to the stratosphere.  The global 4D-Var already assimilates it with
:func:`woof_rda.engines.global_4dvar.global_obs_ops.gpsro_refractivity_fwd` (``N = 77.6 p/T + 3.73e5 e/T^2``, p and
e in hPa); this module is that operator on the regional engine's prognostic state:

* ``N`` is evaluated on every model level from the state's pressure (``rho_theta`` through the equation of state),
  temperature and water vapour, as the other column operators of
  :func:`~woof_rda.engines.fourdvar.all7_obs_operators_gpu.eval_all7_extra_obs_and_cotangent` do;
* the observation takes ``exp`` of the 3-cell, two-level interpolation of ``ln N`` at its tangent point's height
  (refractivity falls off exponentially, about 7 km scale height, so the log is the quantity that interpolates
  linearly), through the same :class:`GpuObsInterp3D` as the upper-air term;
* the wet term is ramped out between 7 and 9 km above mean sea level, as the global operator does (its dry mask),
  so refractivity aloft does not draw humidity increments in the upper troposphere; the background's own share of the
  vapour term stands in there, a constant, as in the global operator since 1.2.11;
* the report's geometric height is turned to geopotential height, the model levels' own;
* the misfit is Huber (3 sigma), like every term of the engine, with the error a fraction of ``N`` that falls with
  height (:func:`ro_sigma`), and each profile is thinned to one level per ``thin_m`` metres (300 m by default),
  since neighbouring retrieval levels share their errors.

The adjoint goes back through ``N``'s exact partials to pressure, temperature and water vapour, and from there to
``rho_theta``, ``rho`` and ``qv`` exactly as the engine's temperature cotangent does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import cupy as cp
import numpy as np

from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D, build_obs_interp3d, huber_loss_and_grad

#: The observation-error profile: percent of N against height above mean sea level (m).  It follows the shape of
#: the refractivity errors used operationally (largest in the moist lower troposphere, smallest near the
#: tropopause, rising again in the stratosphere).
RO_SIGMA_PCT_HEIGHTS_M = (0.0, 2000.0, 5000.0, 10000.0, 20000.0, 30000.0)
RO_SIGMA_PCT = (3.0, 2.0, 1.0, 0.5, 0.7, 1.5)
#: Smallest error (N units).
RO_SIGMA_FLOOR = 0.3
#: The wet term's ramp (m above mean sea level): 1 below the first, 0 above the second (the global operator's).
RO_WET_RAMP_M = (7000.0, 9000.0)
#: Default height range assimilated (m above mean sea level).  Below 1 km super-refraction biases N low.
RO_DEFAULT_HEIGHTS_M = (1000.0, 30000.0)


def ro_sigma(z_m: np.ndarray, n_obs: np.ndarray) -> np.ndarray:
    pct = np.interp(np.asarray(z_m, np.float64), RO_SIGMA_PCT_HEIGHTS_M, RO_SIGMA_PCT)
    return np.maximum(RO_SIGMA_FLOOR, 0.01 * pct * np.asarray(n_obs, np.float64))


def thin_profiles(profile: np.ndarray, z_m: np.ndarray, thin_m: float) -> np.ndarray:
    """Indices that keep, per profile, the first level of each ``thin_m`` bin of height (all with thin_m <= 0)."""
    n = len(z_m)
    if thin_m <= 0.0 or n == 0:
        return np.arange(n)
    bins = np.floor(np.asarray(z_m, np.float64) / float(thin_m)).astype(np.int64)
    _, first = np.unique(np.stack([np.unique(profile, return_inverse=True)[1].astype(np.int64), bins], axis=1),
                         axis=0, return_index=True)
    return np.sort(first)


@dataclass
class GnssRoObs:
    interp: GpuObsInterp3D
    n_obs: cp.ndarray            # observed refractivity (N units)
    inv_sigma: cp.ndarray
    weight: cp.ndarray           # per observation (1 for assimilated rows)
    wet_cnz: cp.ndarray          # (nC, nz) wet-term weight
    wet_fixed_cnz: Optional[cp.ndarray] = None   # (nC, nz) N the wet-term weight takes away, from the background
    counts: Dict[str, int] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.interp.nObs)


def load_gnss_ro(path: Path, geom: Any, tree: Any, t_beg_ep: float, t_end_ep: float, *,
                 heights_m=RO_DEFAULT_HEIGHTS_M, thin_m: float = 300.0,
                 background: Optional[Mapping[str, np.ndarray]] = None) -> Optional[GnssRoObs]:
    """The ``ro_*.npz`` rows (``woof rda build-wis2`` or ``build-prepbufr``) not held out, with a time in
    [t_beg, t_end], a height in ``heights_m`` and inside the model column at the tangent point; None when none.  ``background``: p (Pa), T (K)
    and qv (mixing ratio) on the model's (nC, nz)."""
    from woof_rda.engines.global_4dvar.global_obs_ops import geopotential_height, gpsro_refractivity_fwd

    d = np.load(path, allow_pickle=True)
    lat = np.asarray(d["lat"], np.float64)
    lon = np.asarray(d["lon"], np.float64)
    z = np.asarray(d["z_msl"], np.float64)
    nn = np.asarray(d["refractivity_n"], np.float64)
    ep = np.asarray(d["epoch"], np.float64)
    prof = np.asarray(d["profile"]).astype(str)
    held = np.asarray(d["split_withheld"]) != 0 if "split_withheld" in d.files else np.zeros(len(lat), bool)
    counts = {"rows": int(len(lat)), "withheld": int(held.sum())}
    lo, hi = float(heights_m[0]), float(heights_m[1])
    m = (~held & np.isfinite(lat) & np.isfinite(lon) & np.isfinite(z) & np.isfinite(nn) & (nn > 0.0)
         & (ep >= t_beg_ep) & (ep <= t_end_ep) & (z >= lo) & (z <= hi))
    counts["in_window_and_height"] = int(m.sum())
    idx = np.flatnonzero(m)
    idx = idx[thin_profiles(prof[idx], z[idx], thin_m)]
    counts["after_thinning"] = int(idx.size)
    if idx.size == 0:
        return None
    z_gp = geopotential_height(z, lat)
    interp, valid = build_obs_interp3d(geom, tree, lat[idx], lon[idx], z_gp[idx])
    sel = idx[valid]
    if sel.size == 0:
        return None
    # inside the column at the nearest cell: strictly between its second and its third-from-top level
    z_cols = geom.z_mid_np[interp.c0.get()]
    inside = (z_gp[sel] > z_cols[:, 1]) & (z_gp[sel] < z_cols[:, -3])
    counts["outside_model_column"] = int((~inside).sum())
    if not inside.any():
        return None
    if not inside.all():
        interp, valid2 = build_obs_interp3d(geom, tree, lat[sel[inside]], lon[sel[inside]], z_gp[sel[inside]])
        sel = sel[inside][valid2]
    nv = geom.nVert
    z_mid = np.asarray(geom.z_mid_np, np.float64)  # (nC, nz)
    wet = np.clip((RO_WET_RAMP_M[1] - z_mid) / (RO_WET_RAMP_M[1] - RO_WET_RAMP_M[0]), 0.0, 1.0)
    fixed = None
    if background is not None:
        bg = [np.asarray(background[k], np.float64) for k in ("p", "T", "qv")]
        fixed = (gpsro_refractivity_fwd(*bg, mixing_ratio=True)[0]
                 - gpsro_refractivity_fwd(*bg, wet_weight=wet, mixing_ratio=True)[0])
    counts["assimilated"] = int(sel.size)
    counts["profiles"] = int(len(np.unique(prof[sel])))
    assert interp.nObs == sel.size and interp.nVert == nv
    return GnssRoObs(
        interp=interp,
        n_obs=cp.asarray(nn[sel].astype(np.float32)),
        inv_sigma=cp.asarray((1.0 / ro_sigma(z[sel], nn[sel])).astype(np.float32)),
        weight=cp.ones(sel.size, dtype=cp.float32),
        wet_cnz=cp.asarray(wet.astype(np.float32)),
        wet_fixed_cnz=None if fixed is None else cp.asarray(fixed.astype(np.float32)),
        counts=counts,
    )


def eval_gnss_ro_and_cotangent(model: Any, state_pad: Mapping[str, cp.ndarray], cot_pad: Dict[str, cp.ndarray],
                               ro: GnssRoObs, w_ro: float) -> float:
    """Jo of the refractivity term at one step; adds its cotangent to ``cot_pad`` (``rho_theta``, ``rho``, ``qv``)."""
    from woof_rda.engines.global_4dvar.global_obs_ops import gpsro_refractivity_fwd

    from .compiled_hrrrv5_model import CV, GAMMA, P0, RCP, RD, RVORD

    if ro is None or ro.n == 0 or w_ro <= 0.0:
        return 0.0
    nC = model.n_cells
    rho_zz = state_pad["rho"][:, :nC]
    rt = state_pad["rho_theta"][:, :nC]
    qv = cp.maximum(np.float32(1e-7), state_pad["scalars"][0, :, :nC])
    p = np.float32(P0) * cp.power(cp.maximum(np.float32(1e-6), np.float32(RD) * model.zz_d * rt / np.float32(P0)),
                                  np.float32(GAMMA))
    exner = cp.power(cp.maximum(np.float32(100.0), p) / np.float32(P0), np.float32(RCP))
    thm = rt / cp.maximum(np.float32(1e-5), rho_zz)
    denom_q = np.float32(1.0) + np.float32(RVORD) * qv
    temp = (thm / denom_q) * exner

    wet = ro.wet_cnz.T  # (nz, nC)
    # the operator's vapour pressure takes specific humidity; the engine's qv is a mixing ratio
    one_w = np.float32(1.0) + qv
    n_grid, part = gpsro_refractivity_fwd(p, temp, qv / one_w, wet_weight=wet)
    if ro.wet_fixed_cnz is not None:
        n_grid = n_grid + ro.wet_fixed_cnz.T
    n_grid = cp.maximum(np.float32(1e-3), n_grid)
    ln_cnz = cp.ascontiguousarray(cp.log(n_grid).T)
    n_mod = cp.exp(ro.interp.fwd(ln_cnz))
    j, g = huber_loss_and_grad(n_mod, ro.n_obs, ro.inv_sigma, ro.weight * np.float32(w_ro), 3.0)
    a_ln = cp.zeros_like(ln_cnz)
    ro.interp.adj((g * n_mod).astype(cp.float32), a_ln)
    a_n = a_ln.T / n_grid  # (nz, nC)
    a_p = a_n * part["dN_dp"]
    a_t = a_n * part["dN_dT"]
    a_q = a_n * part["dN_dqv"] / (one_w * one_w)  # dq/dw = 1 / (1 + w)^2
    rt_s = cp.maximum(np.float32(1e-3), rt)
    rh_s = cp.maximum(np.float32(1e-5), rho_zz)
    # p = P0 (Rd zz rho_theta / P0)^gamma: dp/d(rho_theta) = gamma p / rho_theta; T as the engine's T cotangent
    cot_pad["rho_theta"][:, :nC] += a_p * np.float32(GAMMA) * p / rt_s + a_t * np.float32(1.0 + RD / CV) * temp / rt_s
    cot_pad["rho"][:, :nC] += -a_t * temp / rh_s
    cot_pad["scalars"][0, :, :nC] += a_q - a_t * temp * np.float32(RVORD) / denom_q
    return float(j)


def ro_term_summary(ro: Optional[GnssRoObs]) -> Dict[str, Any]:
    return dict(ro.counts) if ro is not None else {"assimilated": 0}


__all__ = ["GnssRoObs", "load_gnss_ro", "eval_gnss_ro_and_cotangent", "ro_sigma", "thin_profiles",
           "RO_DEFAULT_HEIGHTS_M", "ro_term_summary"]
