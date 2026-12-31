"""2-D composite reflectivity in the regional 4dvar engine (fork; "RDA anywhere" item A10).

Outside the United States RDA has no radar volumes (no NEXRAD, and the OPERA volume adapter was dropped on
2026-12-10), but Europe has 2-D radar composites (:mod:`woof_rda.obs.composite`, ``woof rda build-composite``).
This term assimilates them:

* the model's reflectivity is the engine's own: :func:`~woof_rda.engines.fast.tempo_refl_gpu.tempo_refl_fwd_adj_s`,
  TEMPO's rain, snow and graupel reflectivity in dBZ with a 0 dBZ floor, the forward model of the NEXRAD Z term
  (:func:`~woof_rda.engines.fourdvar.obs_and_b_gpu.eval_prog_state_obs_and_cotangent`), with the same
  ``s = sqrt(q + q_eps)`` chain rule and the same frozen temperature and density;
* the composite's counterpart follows the product definition the file carries: ``column_max`` (OPERA's maximum
  reflectivity: the maximum over every model level) or ``low_level_max`` (the maximum over the levels below
  ``operator_top_m_agl`` above ground: the Nordic lowest-elevation and the UK surface composites).  The adjoint
  of a maximum sends the cotangent to the level that holds it (the maximum is differentiable wherever that level
  is unique, which is everywhere but a set of measure zero);
* the composite's cells are superobbed onto the mesh: every composite cell within ``gate_deg`` of a mesh cell's
  centre joins that cell's mean in linear Z, and the mesh cell is no echo only when all of them are;
* Jo is the engine's no-echo handling: an echo cell (``>= echo_min_dbz``) is a Huber misfit (3.5 sigma) of
  model against observed dBZ; a no-echo cell penalises only model echo above 0.5 dBZ, pulled towards 0 dBZ (the
  NEXRAD term's stratiform-safe clear-air rule).  Cells between the noise level and ``echo_min_dbz`` are not used.
  The error is ``sigma_dbz`` and the source's ``extra_sigma_dbz`` in quadrature.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cupy as cp
import numpy as np

from woof_rda.engines.fast.multi_radar_obs_gpu import huber_loss_and_grad, query_deg
from woof_rda.engines.fast.tempo_refl_gpu import Q_EPS_G, Q_EPS_R, Q_EPS_S, tempo_refl_fwd_adj_s

#: The NEXRAD term's no-echo rule: only model echo above this is penalised (dBZ).
CLEAR_TOL_DBZ = 0.5
HUBER_DELTA = 3.5


@dataclass
class CompositeSlotObs:
    """One slot's composite cells on the mesh."""

    cell_idx: cp.ndarray          # (nObs,) int32, unique mesh cells
    z_obs: cp.ndarray             # (nObs,) dBZ, floored at 0
    is_echo: cp.ndarray           # (nObs,) bool
    is_clear: cp.ndarray          # (nObs,) bool
    inv_sigma: cp.ndarray         # (nObs,) 1 / sigma
    weight: cp.ndarray            # (nObs,)
    level_mask: cp.ndarray        # (nObs, nz) bool: the levels the product's maximum runs over
    counts: Dict[str, int] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.cell_idx.size)


def level_mask_for(z_agl_np: np.ndarray, cells: np.ndarray, operator: str, top_m_agl: float) -> np.ndarray:
    """(nObs, nz) levels of the product's maximum: every level (``column_max``) or those below ``top_m_agl``
    above ground (``low_level_max``; always at least the lowest level)."""
    nz = z_agl_np.shape[1]
    if operator == "column_max":
        return np.ones((cells.size, nz), bool)
    if operator != "low_level_max" or not math.isfinite(top_m_agl):
        raise ValueError(f"unknown composite operator {operator!r} (top {top_m_agl!r} m)")
    m = np.asarray(z_agl_np[cells], np.float64) <= float(top_m_agl)
    m[:, 0] = True
    return m


def superob_to_cells(lat: np.ndarray, lon: np.ndarray, dbz: np.ndarray, no_echo: np.ndarray, tree: Any,
                     cos_ref: float, gate_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Composite cells (finite ``dbz``) to their nearest mesh cell within ``gate_deg``: (cells, dBZ as the mean in
    linear Z, no echo when every member is), cells sorted."""
    ok = np.isfinite(dbz)
    if not ok.any():
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool)
    lat, lon, dbz, no_echo = lat[ok], (lon[ok] + 180.0) % 360.0 - 180.0, dbz[ok], no_echo[ok]
    dist, idx = query_deg(tree, lat, lon, cos_ref)
    near = np.asarray(dist) <= float(gate_deg)
    if not near.any():
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool)
    idx, dbz, no_echo = np.asarray(idx)[near].astype(np.int64), dbz[near], no_echo[near]
    cells, inv = np.unique(idx, return_inverse=True)
    n = np.bincount(inv, minlength=cells.size).astype(np.float64)
    z = np.bincount(inv, weights=np.power(10.0, np.maximum(0.0, dbz) / 10.0), minlength=cells.size) / n
    clear = np.bincount(inv, weights=no_echo.astype(np.float64), minlength=cells.size) == n
    return cells, 10.0 * np.log10(z), clear


def load_composite_slots(path: Path, geom: Any, tree: Any, slot_eps: Sequence[float], *, sigma_dbz: float,
                         echo_min_dbz: float, gate_deg: float, half_slot_sec: float) -> Tuple[
                             List[Optional[CompositeSlotObs]], Dict[str, Any]]:
    """The ``composite_dbz_*.npz`` frame nearest each slot (within ``half_slot_sec``) on the mesh; a slot without a
    frame or a cell is None.  Also the receipt's counts."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    lat_c = np.asarray(d["lat_centers"], np.float64)
    lon_c = np.asarray(d["lon_centers"], np.float64)
    lat2, lon2 = np.meshgrid(lat_c, lon_c, indexing="ij")
    lat2, lon2 = lat2.ravel(), lon2.ravel()
    ep = np.asarray(d["slot_epoch"], np.float64)
    operator = str(d["operator"])
    top = float(d["operator_top_m_agl"])
    sigma = math.hypot(float(sigma_dbz), float(d["extra_sigma_dbz"]))
    cos_ref = math.cos(math.radians(float(np.mean(geom.lat_deg))))
    counts: Dict[str, Any] = {"file": Path(path).name, "source": str(d["source"]), "operator": operator,
                              **({"operator_top_m_agl": top} if operator != "column_max" else {}),
                              "sigma_dbz": round(sigma, 3), "frames": int(ep.size), "slots_matched": 0,
                              "echo": 0, "no_echo": 0}
    out: List[Optional[CompositeSlotObs]] = []
    for s_ep in slot_eps:
        j = int(np.argmin(np.abs(ep - float(s_ep)))) if ep.size else -1
        if j < 0 or abs(float(ep[j]) - float(s_ep)) > float(half_slot_sec):
            out.append(None)
            continue
        cells, z, clear = superob_to_cells(lat2, lon2, np.asarray(d["dbz"][j], np.float64).ravel(),
                                           np.asarray(d["no_echo"][j]).ravel(), tree, cos_ref, gate_deg)
        echo = (~clear) & (z >= float(echo_min_dbz))
        keep = echo | clear
        if not keep.any():
            out.append(None)
            continue
        cells, z, echo, clear = cells[keep], z[keep], echo[keep], clear[keep]
        counts["slots_matched"] += 1
        counts["echo"] += int(echo.sum())
        counts["no_echo"] += int(clear.sum())
        out.append(CompositeSlotObs(
            cell_idx=cp.asarray(cells.astype(np.int32)),
            z_obs=cp.asarray(np.maximum(0.0, z).astype(np.float32)),
            is_echo=cp.asarray(echo), is_clear=cp.asarray(clear),
            inv_sigma=cp.full(cells.size, 1.0 / sigma, dtype=cp.float32),
            weight=cp.ones(cells.size, dtype=cp.float32),
            level_mask=cp.asarray(level_mask_for(geom.z_agl_np, cells, operator, top)),
            counts={"echo": int(echo.sum()), "no_echo": int(clear.sum())},
        ))
    return out, counts


def column_max_fwd(z_cnz: cp.ndarray, level_mask: cp.ndarray) -> Tuple[cp.ndarray, cp.ndarray]:
    """(nObs,) maximum of ``z_cnz`` (nObs, nz) over ``level_mask`` and the level holding it."""
    zm = cp.where(level_mask, z_cnz, np.float32(-1.0e30))
    k = cp.argmax(zm, axis=1)
    return cp.take_along_axis(z_cnz, k[:, None], axis=1)[:, 0], k


def column_max_adj(g: cp.ndarray, k: cp.ndarray, shape: Tuple[int, int]) -> cp.ndarray:
    """Adjoint of :func:`column_max_fwd`: ``g`` at each row's maximising level, 0 elsewhere."""
    out = cp.zeros(shape, dtype=cp.float32)
    out[cp.arange(shape[0]), k] = g.astype(cp.float32)
    return out


def eval_composite_dbz_and_cotangent(model: Any, state_pad: Mapping[str, cp.ndarray], cot_pad: Dict[str, cp.ndarray],
                                     slot: Optional[CompositeSlotObs], w_echo: float, w_clear: float,
                                     n0r_cnz: cp.ndarray, n0g_cnz: cp.ndarray, rhog_cnz: cp.ndarray,
                                     hail_cnz: Optional[cp.ndarray] = None) -> Tuple[float, float]:
    """(Jo echo, Jo no-echo) of one slot; adds the cotangent to ``cot_pad['scalars']`` (rain, snow, graupel) as the
    NEXRAD Z term does (temperature and density are frozen in the reflectivity's adjoint)."""
    from .compiled_hrrrv5_model import GAMMA, P0, RCP, RD, RVORD

    if slot is None or slot.n == 0 or (w_echo <= 0.0 and w_clear <= 0.0):
        return 0.0, 0.0
    nC = model.n_cells
    ci = slot.cell_idx
    sc = state_pad["scalars"][:, :, :nC]
    rho_zz = state_pad["rho"][:, :nC][:, ci]
    rt = state_pad["rho_theta"][:, :nC][:, ci]
    zz = model.zz_d[:, ci]
    qv = cp.maximum(np.float32(1e-7), sc[0][:, ci])
    rho_dry = cp.maximum(np.float32(0.02), rho_zz * zz)
    p = np.float32(P0) * cp.power(cp.maximum(np.float32(1e-6), np.float32(RD) * zz * rt / np.float32(P0)),
                                  np.float32(GAMMA))
    exner = cp.power(cp.maximum(np.float32(100.0), p) / np.float32(P0), np.float32(RCP))
    temp = (rt / cp.maximum(np.float32(1e-5), rho_zz)) / (np.float32(1.0) + np.float32(RVORD) * qv) * exner

    raw = [sc[i][:, ci] for i in (2, 4, 5)]
    sr, ss, sg = (cp.ascontiguousarray(cp.sqrt(cp.maximum(np.float32(0.0), q) + np.float32(eps)).T)
                  for q, eps in zip(raw, (Q_EPS_R, Q_EPS_S, Q_EPS_G)))
    rho_c = cp.ascontiguousarray(rho_dry.T)
    t_c = cp.ascontiguousarray(temp.T)
    n0r, n0g, rhog = (cp.ascontiguousarray(a[ci]) for a in (n0r_cnz, n0g_cnz, rhog_cnz))
    hail = None if hail_cnz is None else cp.ascontiguousarray(hail_cnz[ci])       # as the NEXRAD Z term splits it off
    z3d, _, _, _ = tempo_refl_fwd_adj_s(sr, ss, sg, rho_c, t_c, n0r, n0g, rhog, None, z_floor=1.0, hail_share=hail)
    z_mod, k = column_max_fwd(z3d, slot.level_mask)

    g = cp.zeros_like(z_mod)
    j_e = j_c = 0.0
    if w_echo > 0.0:
        wt = cp.where(slot.is_echo, slot.weight * np.float32(w_echo), np.float32(0.0))
        j_e, g_e = huber_loss_and_grad(z_mod, slot.z_obs, slot.inv_sigma, wt, HUBER_DELTA)
        g += g_e
    if w_clear > 0.0:
        wt = cp.where(slot.is_clear & (z_mod > np.float32(CLEAR_TOL_DBZ)), slot.weight * np.float32(w_clear),
                      np.float32(0.0))
        j_c, g_c = huber_loss_and_grad(z_mod, cp.zeros_like(z_mod), slot.inv_sigma, wt, HUBER_DELTA)
        g += g_c
    dz = column_max_adj(g, k, z3d.shape)
    _, g_sr, g_ss, g_sg = tempo_refl_fwd_adj_s(sr, ss, sg, rho_c, t_c, n0r, n0g, rhog, dz, z_floor=1.0, hail_share=hail)
    cot_sc = cot_pad["scalars"]
    for i, (gs, s, q) in enumerate(zip((g_sr, g_ss, g_sg), (sr, ss, sg), raw)):
        # dJ/dq = (dJ/ds) / (2 s), zero where the q >= 0 clamp is active (the NEXRAD term's chain rule)
        cot_sc[(2, 4, 5)[i]][:, ci] += (gs / (np.float32(2.0) * s)).T * (q >= np.float32(0.0)).astype(cp.float32)
    return float(j_e), float(j_c)


__all__ = ["CompositeSlotObs", "load_composite_slots", "superob_to_cells", "level_mask_for", "column_max_fwd",
           "column_max_adj", "eval_composite_dbz_and_cotangent", "CLEAR_TOL_DBZ"]
