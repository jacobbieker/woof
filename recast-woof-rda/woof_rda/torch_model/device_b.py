"""RDA's balanced spherical B on the device: ``BalancedSphericalB`` and ``LatLonBalancedB`` as torch operators.

Used where the precision is not on the host (float32 on the Metal GPU, ``precision.PRECISIONS``); CUDA and the CPU keep
the host NumPy float64 operators, unchanged. The construction stays the host's, run once: the Fibonacci nodes, the
KD-tree neighbour searches and the sparse matrices are those of the host object, and only their entries are uploaded,
once. Then, on the device:

  * ``W_smooth`` (symmetric, nodes x nodes), the vertical Cholesky factor ``L_v`` and the thermal-wind operator
    ``D_thermo`` are dense matmuls;
  * ``G_east`` / ``G_north`` (the tangent-plane gradients, self plus ten neighbours per node) and ``P_interp`` with the
    wind's ``P_uu``..``P_vv`` (nodes-to-cells weights) are gathers of the neighbours times the weights (``device_ops.DeviceSparse``); their
    adjoints (``G^T``, ``P^T``, the scatter-adds of the host's ``@ G`` / ``@ P``) are gathers of the transposed rows,
    summed in a fixed order, so the adjoint is deterministic and no atomics are used.

The control vector has the host's layout (``slices``) and the adjoint is the exact transpose of the forward in exact
arithmetic, as on the host; in float32 the adjoint dot test holds to ``Precision.dot_rtol`` (1e-4).

With ``dtype=ff.FF64`` (emulated float64, opt-in on MPS) every factor is a double-float (``ff.FF``) and so are the
control and the increments: ``W_smooth`` is applied as the sparse fixed-order gather it is on the host (instead of the
dense float32 matmul), ``L_v`` and ``D_thermo`` as double-float dense products summed by ``ff.fsum``, and the
gradients and interpolation as double-float ``DeviceSparse``. The forward and adjoint code is the same for both.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import numpy as np

from ..engines.global_4dvar.balanced_hybrid_b import BalancedSphericalB
from .background_error import B_KEYS, LatLonBalancedB
from .device_ops import DeviceSparse
from .ff import FF, as_ff, is_ff


def _t(a: Any, device: Any, dtype: Any):
    import torch

    if is_ff(dtype):
        return FF.from_float64(np.asarray(a, dtype=np.float64), device)
    return torch.as_tensor(np.asarray(a, dtype=np.float64)).to(device=device, dtype=dtype)


def _cat(xs):
    import torch

    if any(isinstance(x, FF) for x in xs):
        return FF.cat(xs)
    return torch.cat(xs)


class _SparseMatrix:
    """A sparse ``M`` that is used as ``M @ x`` (along the last axis of x) and ``b @ M`` (``(M^T b^T)^T``), each a
    fixed-order double-float gather (``DeviceSparse``)."""

    def __init__(self, M: Any, device: Any, dtype: Any):
        self.op, self.op_T = DeviceSparse.pair(M, device, dtype)

    def __matmul__(self, x):
        return self.op(x)

    def __rmatmul__(self, b):
        return self.op_T(b)


class DeviceBalancedSphericalB:
    """``BalancedSphericalB.forward`` / ``adjoint`` on device tensors, built from a host ``BalancedSphericalB``."""

    def __init__(self, host: BalancedSphericalB, device: Any, dtype: Any):
        import torch

        self.device = torch.device(device)
        self.dtype = dtype
        self.cfg = host.cfg
        self.n_levels, self.n_nodes, self.n_cells = host.n_levels, host.n_nodes, host.n_cells
        self.slices = dict(host.slices)
        self.control_size = int(host.control_size)
        if is_ff(dtype):                                    # the host's sparse W, as a fixed-order gather
            self.W = _SparseMatrix(host.W_smooth, device, dtype)
            self.WT = _SparseMatrix(host.W_smooth.T.tocsr(), device, dtype)
        else:
            self.W = _t(host.W_smooth.toarray(), device, dtype)          # symmetric in exact arithmetic
            self.WT = _t(host.W_smooth.T.toarray(), device, dtype)
        self.L_v = _t(host.L_v, device, dtype)
        self.D_thermo = _t(host.D_thermo, device, dtype)
        self.f_eff = _t(host.f_eff, device, dtype)
        self.ps_geo_coeff = _t(host.ps_geo_coeff, device, dtype)
        self.G_east, self.G_east_T = DeviceSparse.pair(host.G_east, device, dtype)
        self.G_north, self.G_north_T = DeviceSparse.pair(host.G_north, device, dtype)
        self.P, self.P_T = DeviceSparse.pair(host.P_interp, device, dtype)
        # the wind is read as arrows: each of u and v from both parts at the nodes
        self.P_uu, self.P_uu_T = DeviceSparse.pair(host.P_uu, device, dtype)
        self.P_uv, self.P_uv_T = DeviceSparse.pair(host.P_uv, device, dtype)
        self.P_vu, self.P_vu_T = DeviceSparse.pair(host.P_vu, device, dtype)
        self.P_vv, self.P_vv_T = DeviceSparse.pair(host.P_vv, device, dtype)

    def _smooth_3d(self, a):
        return (self.L_v @ a) @ self.WT

    def _smooth_3d_adj(self, b):
        return self.L_v.T @ (b @ self.W)

    def forward(self, v) -> Dict[str, Any]:
        nz, nn, c = self.n_levels, self.n_nodes, self.cfg
        s = self.slices
        psi = self._smooth_3d(v[s["psi"]].reshape(nz, nn)) * c.sigma_psi
        chi = self._smooth_3d(v[s["chi"]].reshape(nz, nn)) * c.sigma_chi
        T_u = self._smooth_3d(v[s["T_u"]].reshape(nz, nn)) * c.sigma_T_u
        qv_u = self._smooth_3d(v[s["qv_u"]].reshape(nz, nn)) * c.sigma_qv_u
        Ps_u = (self.W @ v[s["Ps_u"]]) * c.sigma_Ps_u
        u_node = -self.G_north(psi) + self.G_east(chi)
        v_node = self.G_east(psi) + self.G_north(chi)
        T_node = self.D_thermo @ (psi * self.f_eff[None, :]) + T_u
        Ps_node = self.ps_geo_coeff * psi[0] + Ps_u
        return {"u": self.P_uu(u_node) + self.P_uv(v_node), "v": self.P_vu(u_node) + self.P_vv(v_node),
                "T": self.P(T_node), "qv": self.P(qv_u), "p_sfc": self.P(Ps_node)}

    def adjoint(self, dx_bar: Mapping[str, Any]):
        c = self.cfg
        u_b = self.P_uu_T(dx_bar["u"]) + self.P_vu_T(dx_bar["v"])
        v_b = self.P_uv_T(dx_bar["u"]) + self.P_vv_T(dx_bar["v"])
        T_b, qv_b = self.P_T(dx_bar["T"]), self.P_T(dx_bar["qv"])
        Ps_b = self.P_T(dx_bar["p_sfc"])
        psi_b = (self.D_thermo.T @ T_b) * self.f_eff[None, :]
        psi_b = _cat([(psi_b[0] + self.ps_geo_coeff * Ps_b)[None], psi_b[1:]])
        psi_b = psi_b - self.G_north_T(u_b) + self.G_east_T(v_b)
        chi_b = self.G_east_T(u_b) + self.G_north_T(v_b)
        return _cat([self._smooth_3d_adj(psi_b * c.sigma_psi).reshape(-1),
                     self._smooth_3d_adj(chi_b * c.sigma_chi).reshape(-1),
                     self._smooth_3d_adj(T_b * c.sigma_T_u).reshape(-1),
                     self._smooth_3d_adj(qv_b * c.sigma_qv_u).reshape(-1),
                     self.WT @ (Ps_b * c.sigma_Ps_u)])


class DeviceLatLonBalancedB:
    """``LatLonBalancedB`` (two scales, weights, temperature and moisture tapers) on device tensors, in the solver's
    ``xform`` interface; built once from the host operator."""

    def __init__(self, host: LatLonBalancedB, device: Any, dtype: Any):
        import torch

        self.host = host
        self.device = torch.device(device)
        self.dtype = dtype
        self.syn = DeviceBalancedSphericalB(host.syn, device, dtype)
        self.meso = DeviceBalancedSphericalB(host.meso, device, dtype)
        self.w_syn, self.w_meso = host.w_syn, host.w_meso
        self.n_syn, self.total_size = host.n_syn, host.total_size
        self.T_taper = _t(host.T_taper, device, dtype)[:, None]
        self.qv_taper = _t(host.qv_taper, device, dtype)[:, None]
        self.config = host.config

    def forward(self, v) -> Dict[str, Any]:
        a = self.syn.forward(v[: self.n_syn])
        b = self.meso.forward(v[self.n_syn:])
        dx = {k: self.w_syn * a[k] + self.w_meso * b[k] for k in B_KEYS}
        dx["T"] = dx["T"] * self.T_taper
        dx["qv"] = dx["qv"] * self.qv_taper
        return dx

    def adjoint(self, dx_bar: Mapping[str, Any]):
        if is_ff(self.dtype):
            bar = {k: as_ff(dx_bar[k]) for k in B_KEYS}
        else:
            bar = {k: dx_bar[k].to(self.dtype) for k in B_KEYS}
        bar["T"] = bar["T"] * self.T_taper
        bar["qv"] = bar["qv"] * self.qv_taper
        return _cat([self.w_syn * self.syn.adjoint(bar), self.w_meso * self.meso.adjoint(bar)])

    def forward_prog_state(self, v) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        dx = self.forward(v)
        return dx, dx

    def adjoint_from_prog_cot(self, grad: Mapping[str, Any]):
        return self.adjoint(grad)


def adjoint_dot_test(B: Any, *, seed: int = 0) -> Dict[str, float]:
    """``<B v, y>`` against ``<v, B^T y>`` for random ``v`` and ``y`` on the device; the products are summed in float64
    on the host (a gate, not part of the solve). ``rel`` is the difference over the sum of the magnitudes."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    if is_ff(B.dtype):                                   # double-float in, read back as the exact float64 of the pairs
        v = FF.from_float64(torch.randn(B.total_size, generator=g, dtype=torch.float64), B.device)
        dx = B.forward(v)
        y = {k: FF.from_float64(torch.randn(tuple(dx[k].shape), generator=g, dtype=torch.float64), B.device)
             for k in B_KEYS}
        vy = B.adjoint(y)
        lhs = sum(float((dx[k].to_float64() * y[k].to_float64()).sum()) for k in B_KEYS)
        rhs = float((v.to_float64() * vy.to_float64()).sum())
        return {"lhs": lhs, "rhs": rhs, "rel": abs(lhs - rhs) / max(abs(lhs) + abs(rhs), 1e-300)}
    v = torch.randn(B.total_size, generator=g, dtype=torch.float64).to(device=B.device, dtype=B.dtype)
    dx = B.forward(v)
    y = {k: torch.randn(tuple(dx[k].shape), generator=g, dtype=torch.float64).to(device=B.device, dtype=B.dtype)
         for k in B_KEYS}
    vy = B.adjoint(y)
    lhs = sum(float((dx[k].cpu().double() * y[k].cpu().double()).sum()) for k in B_KEYS)
    rhs = float((v.cpu().double() * vy.cpu().double()).sum())
    return {"lhs": lhs, "rhs": rhs, "rel": abs(lhs - rhs) / max(abs(lhs) + abs(rhs), 1e-300)}
