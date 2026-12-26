"""RDA's global observation operators on the device: ``GlobalObsOperator.eval_cost_and_cotangent`` in torch.

Used where the precision is not on the host (float32 on the Metal GPU); CUDA and the CPU keep the host operators. A
``DeviceObsOperator`` is built once from a host ``GlobalObsOperator`` after its construction, so the stencils (k-nearest
horizontal weights, log-pressure / height vertical weights) and the QC masks (the surface gross check, the upper-air
wind gross check, and any mask a caller set afterwards, e.g. ``SlotOperator``'s station-height leave-out) are the host's,
read once and uploaded once. Then on the device:

  * every family's interpolation is a fixed sparse stencil ``H`` (observation x field cell, k=4 horizontal times two
    levels), applied as a gather (``device_ops.DeviceSparse``); its adjoint, the host's scatter-add, is the gather of
    ``H^T`` summed in a fixed order (deterministic, no atomics);
  * the surface operator's elevation factor, 10 m wind factor and 2 m offsets are per-observation scales and offsets;
  * GNSS-RO refractivity and its analytical partials are elementwise, as ``gpsro_refractivity_fwd``;
  * the Huber VarQC cost and its derivative are elementwise, as ``huber_varqc``, with the host's per-family weight,
    sigma floor and masks.

``eval_cost_and_cotangent`` returns the cost as a 0-d device tensor (no host read) and the per-family metrics as device
tensors; ``metrics_to_host`` reads them once, when they are reported.

With ``dtype=ff.FF64`` (emulated float64) the observations, sigmas, scales, offsets and stencil weights are
double-float, the fields may come in as float32 tensors (the model's) or ``ff.FF``, and the interpolation, GNSS-RO
refractivity, Huber cost and its derivative, the per-family cost sums and the cotangents are all double-float; the cost
is a 0-d ``FF`` and the cotangents ``FF`` fields.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import numpy as np
from scipy import sparse

from ..engines.global_4dvar.global_obs_ops import EPS_MOIST, GlobalObsOperator
from .device_ops import DeviceSparse
from .ff import FF, as_ff, is_ff
from . import ff as _ff

FIELDS_3D = ("u", "v", "T", "qv", "p")


def _stencil_3d(op: Any, rows: np.ndarray, nz: int, nc: int) -> sparse.csr_matrix:
    """The rows ``rows`` of an operator's separable 3-D interpolation as an (n_obs, nz * nc) matrix."""
    h_idx, h_w = np.asarray(op.h_idx)[rows], np.asarray(op.h_w, dtype=np.float64)[rows]
    k = h_idx.shape[1]
    r = np.repeat(rows, k)
    cols, vals = [], []
    for kk, ww in ((op.k_lo, op.w_lo), (op.k_hi, op.w_hi)):
        lev = np.repeat(np.asarray(kk, dtype=np.int64)[rows], k)
        cols.append(lev * nc + h_idx.reshape(-1))
        vals.append((np.asarray(ww, dtype=np.float64)[rows][:, None] * h_w).reshape(-1))
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate([r, r]), np.concatenate(cols))),
                             shape=(op.n_obs, nz * nc))


def _stencil_2d(op: Any, rows: np.ndarray, n_cols: int) -> sparse.csr_matrix:
    """The rows ``rows`` of an operator's horizontal interpolation as an (n_obs, n_cols) matrix; the columns are
    the first ``nc`` of the field (level 0 of a (nz, nc) field, or a (nc,) field)."""
    h_idx, h_w = np.asarray(op.h_idx)[rows], np.asarray(op.h_w, dtype=np.float64)[rows]
    r = np.repeat(rows, h_idx.shape[1])
    return sparse.csr_matrix((h_w.reshape(-1), (r, h_idx.reshape(-1))), shape=(op.n_obs, n_cols))


class _DeviceFamily:
    """One family of a ``GlobalObsOperator`` on the device."""

    def __init__(self, name: str, op: Any, nz: int, nc: int, device: Any, dtype: Any):
        import torch

        def t(a):
            if is_ff(dtype):
                return FF.from_float64(np.asarray(a, dtype=np.float64), device)
            return torch.as_tensor(np.asarray(a, dtype=np.float64)).to(device=device, dtype=dtype)

        self.name, self.n_obs, self.weight = name, int(op.n_obs), float(op.weight)
        self.obs = t(op.obs_val)
        self.sigma = t(op.sigma)
        self.mask = t(getattr(op, "qc_mask", np.ones(self.n_obs)))
        self.stencils: Dict[str, Tuple[DeviceSparse, DeviceSparse, bool]] = {}   # field -> (H, H^T, level-0 only)
        scale = np.ones(self.n_obs)
        offset = np.zeros(self.n_obs)
        if name == "global_gpsro":
            H = _stencil_3d(op, np.arange(self.n_obs), nz, nc)
            self.ro = DeviceSparse.pair(H, device, dtype)
            self.wet, self.wet_fixed, self.mixing_ratio = t(op.wet_weight), t(op.wet_fixed), bool(op.mixing_ratio)
        elif name == "global_sfc":
            for vn, idx in op.var_slices.items():
                if vn == "p_sfc":
                    self.stencils[vn] = (*DeviceSparse.pair(_stencil_2d(op, idx, nc), device, dtype), False)
                    scale[idx] = op.ps_factor[idx]
                else:
                    self.stencils[vn] = (*DeviceSparse.pair(_stencil_2d(op, idx, nc), device, dtype), True)
                    if vn in ("u", "v"):
                        scale[idx] = op.f_10m[idx]
                    elif vn == "T":
                        offset[idx] = op.t_offset[idx]
                    elif vn == "qv":
                        offset[idx] = op.qv_sfc_offset[idx]
        else:
            for vn, idx in op.var_slices.items():
                self.stencils[vn] = (*DeviceSparse.pair(_stencil_3d(op, idx, nz, nc), device, dtype), False)
        self.scale, self.offset = t(scale), t(offset)
        self.nz, self.nc = nz, nc

    def forward(self, phys: Mapping[str, Any]):
        hx = self.offset.new_zeros((self.n_obs,))        # an observation of no stencil's variable reads 0
        for vn, (H, _, lev0) in self.stencils.items():
            f = phys[vn][0] if lev0 else phys[vn].reshape(-1)
            hx = hx + H(f)
        return hx * self.scale + self.offset

    def adjoint(self, d_hx, cot: Dict[str, Any]) -> None:
        yb = d_hx * self.scale
        for vn, (_, HT, lev0) in self.stencils.items():
            g = HT(yb)
            if lev0:
                cot[vn] = cot[vn] + _pad_level0(g, self.nz)
            elif vn == "p_sfc":
                cot[vn] = cot[vn] + g
            else:
                cot[vn] = cot[vn] + g.reshape(self.nz, self.nc)

    def gpsro(self, phys: Mapping[str, Any]):
        """N(p, T, qv) at the observations and its partials to ln p, T and qv: ``_CompiledGpsroOp`` (pressure read in its
        logarithm, the dry mask, the background's vapour share where the mask takes it away)."""
        H = self.ro[0]
        p, T, q = _exp(H(_log(_clamp_min(phys["p"].reshape(-1), 1.0)))), H(phys["T"].reshape(-1)), H(phys["qv"].reshape(-1))
        p_hpa = 0.01 * p
        t_safe = _clamp_min(T, 100.0)
        t_mask = _mask(T > 100.0, T)
        q_pos = _clamp_min(q, 0.0)
        q_mask = _mask(q > 0.0, T)
        denom = EPS_MOIST + (q_pos if self.mixing_ratio else (1.0 - EPS_MOIST) * q_pos)
        e_eff = self.wet * (p_hpa * q_pos / denom)
        de_dp = self.wet * (q_pos / denom)
        de_dq = self.wet * ((p_hpa * EPS_MOIST / (denom * denom)) * q_mask)
        t2 = t_safe * t_safe
        n = 77.6 * (p_hpa / t_safe) + 3.73e5 * (e_eff / t2) + self.wet_fixed
        parts = {"p": p_hpa * (77.6 / t_safe + (3.73e5 / t2) * de_dp),           # dN/dln p
                 "T": (-77.6 * p_hpa / t2 - 2.0 * 3.73e5 * e_eff / (t2 * t_safe)) * t_mask,
                 "qv": (3.73e5 / t2) * de_dq}
        return n, parts


def _clamp_min(x, lo: float):
    import torch

    if isinstance(x, FF):
        return _ff.clamp(x, min=lo)
    return torch.clamp(x, min=lo)


def _log(x):
    import torch

    return _ff.log(x) if isinstance(x, FF) else torch.log(x)


def _exp(x):
    import torch

    return _ff.exp(x) if isinstance(x, FF) else torch.exp(x)


def _mask(cond, like):
    """A 0/1 mask in the arithmetic of ``like`` (float32 storage for double-float: 0 and 1 are exact)."""
    import torch

    return cond.to(torch.float32 if isinstance(like, FF) else like.dtype)


def _pad_level0(g, nz: int):
    import torch

    if isinstance(g, FF):
        return FF.cat([g[None], g.new_zeros((nz - 1,) + tuple(g.shape))], dim=0)
    return torch.cat([g[None], g.new_zeros((nz - 1,) + tuple(g.shape))], dim=0)


def huber_varqc(innov, sigma, delta: float, weight: float, mask=None):
    """``huber_varqc`` on device tensors: the cost as a 0-d tensor and dJ/d(Hx)."""
    import torch

    if isinstance(innov, FF) or isinstance(sigma, FF):
        return _huber_varqc_ff(as_ff(innov), as_ff(sigma), delta, weight, mask)
    sig = torch.clamp(sigma, min=1e-12)
    r = innov / sig
    ar = r.abs()
    quad = ar <= delta
    rho = torch.where(quad, 0.5 * r * r, delta * (ar - 0.5 * delta))
    psi = torch.where(quad, r, delta * torch.sign(r))
    if mask is not None:
        rho = rho * mask
        psi = psi * mask
    return (weight * rho).sum(), (weight / sig) * psi


def _huber_varqc_ff(innov: FF, sigma: FF, delta: float, weight: float, mask=None):
    """``huber_varqc`` in double-float: the quadratic / linear switch compares the double-float ``|r|`` with delta."""
    sig = _ff.clamp(sigma, min=1e-12)
    r = innov / sig
    ar = r.abs()
    quad = ar <= delta
    rho = _ff.where(quad, 0.5 * r * r, delta * (ar - 0.5 * delta))
    psi = _ff.where(quad, r, delta * r.sign())
    if mask is not None:
        rho = rho * mask
        psi = psi * mask
    return (weight * rho).sum(), (weight / sig) * psi


class DeviceObsOperator:
    """A host ``GlobalObsOperator`` on the device: ``eval_cost_and_cotangent(phys)`` with device tensors in and out."""

    def __init__(self, host: GlobalObsOperator, nz: int, nc: int, device: Any, dtype: Any):
        self.step, self.huber_delta = host.step, host.huber_delta
        self.nz, self.nc = int(nz), int(nc)
        self.ff = is_ff(dtype)
        self.ops = {name: _DeviceFamily(name, op, self.nz, self.nc, device, dtype) for name, op in host.ops.items()}

    def eval_cost_and_cotangent(self, phys: Mapping[str, Any]):
        import torch

        T = phys["T"]
        nz, nc = self.nz, self.nc
        if self.ff and not isinstance(T, FF):             # the model's float32 fields, read as double-float
            phys = {k: as_ff(a) for k, a in phys.items()}
            T = phys["T"]
        cot = {k: T.new_zeros((nz, nc)) for k in FIELDS_3D}
        cot["p_sfc"] = T.new_zeros((nc,))
        jo = T.new_zeros(())
        metrics: Dict[str, Dict[str, Any]] = {}
        for name, f in self.ops.items():
            if name == "global_gpsro":
                hx, parts = f.gpsro(phys)
                innov = hx - f.obs
                c, d_hx = huber_varqc(innov, f.sigma, self.huber_delta, f.weight, f.mask)
                HT = f.ro[1]
                for vn in ("p", "T", "qv"):
                    g = HT(d_hx * parts[vn]).reshape(nz, nc)
                    cot[vn] = cot[vn] + (g / phys["p"] if vn == "p" else g)
                mask = f.mask
            else:
                innov = f.forward(phys) - f.obs
                mask = f.mask
                c, d_hx = huber_varqc(innov, f.sigma, self.huber_delta, f.weight, mask)
                f.adjoint(d_hx, cot)
            jo = jo + c
            if self.ff:
                n_acc = as_ff(mask).sum()
                denom = _ff.clamp(n_acc, min=1.0)
                metrics[name] = {"jo": c, "n_obs": f.n_obs, "n_accepted": n_acc,
                                 "rmse": (((innov * mask) ** 2).sum() / denom).sqrt(),
                                 "norm_rmse": ((((innov / f.sigma) * mask) ** 2).sum() / denom).sqrt()}
                continue
            n_acc = mask.sum()
            denom = torch.clamp(n_acc, min=1.0)
            metrics[name] = {"jo": c, "n_obs": f.n_obs, "n_accepted": n_acc,
                             "rmse": torch.sqrt(((innov * mask) ** 2).sum() / denom),
                             "norm_rmse": torch.sqrt((((innov / f.sigma) * mask) ** 2).sum() / denom)}
        return jo, metrics, cot


def metrics_to_host(metrics: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The per-family metrics of ``DeviceObsOperator`` as the host operator reports them (floats, ints)."""
    out = {}
    for name, m in metrics.items():
        out[name] = {"jo": float(m["jo"]), "n_obs": int(m["n_obs"]), "n_accepted": int(round(float(m["n_accepted"]))),
                     "rmse": float(m["rmse"]), "norm_rmse": float(m["norm_rmse"])}
    return out


class DeviceSlotOperator:
    """``grid_obs.SlotOperator`` (upper-air and surface parts of one slot) on the device, built from the host one after
    its masks are final. The upper-air part reads fields on the grid's levels, the surface part on one level
    (``operator_fields``)."""

    def __init__(self, host: Any, tables: Any, device: Any, dtype: Any):
        nc = tables.n_cells
        self.step = host.step
        self._parts = [(p, DeviceObsOperator(op, tables.nz if p == "upper" else 1, nc, device, dtype))
                       for p, op in host.parts()]

    def parts(self):
        return list(self._parts)

    def eval_cost_and_cotangent(self, phys: Mapping[str, Mapping[str, Any]]):
        jo = 0.0                                          # no parts: 0, as the host
        metrics: Dict[str, Dict[str, Any]] = {}
        cot: Dict[str, Dict[str, Any]] = {}
        for part, op in self._parts:
            j, m, c = op.eval_cost_and_cotangent(phys[part])
            jo = jo + j
            metrics.update(m)
            cot[part] = c
        return jo, metrics, cot
