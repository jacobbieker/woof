#!/usr/bin/env python3
"""NumPy word reference for ``MultiScaleMpasB`` (no CuPy).

The two diffusion kernels of ``mpas_4dvar_dyn_gpu`` in binary32, written with
the operation order NVRTC gives them under ``--use_fast_math``: the products
that feed a sum are fused into it (one rounding), and subnormal inputs and
results of the kernels are flushed to zero. The scale sum ``acc += w * cur`` is
a CuPy array operation on the card, so it is neither fused nor flushed here.

It is a reference for checking words, not a second backend: nothing selects it
by itself."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .mpas_tables import fine_cell_km, mpas_geometry_tables, passes_for_cells

_F = np.float32
_TINY = np.finfo(np.float32).tiny


def mpas_reference_geometry(init_nc_path: str) -> SimpleNamespace:
    """``MpasGpuGeometry.from_mpas_nc`` with host arrays."""
    return SimpleNamespace(**mpas_geometry_tables(init_nc_path))


def _ftz(a):
    a = np.asarray(a, _F)
    return np.where(np.abs(a) < _TINY, np.copysign(_F(0), a), a)


def _mul(a, b):
    return _ftz(_ftz(a) * _ftz(b))


def _add(a, b):
    return _ftz(_ftz(a) + _ftz(b))


def _fma(a, b, c):
    """Correctly rounded binary32 ``a * b + c``: the product is exact in binary64,
    and the sum is rounded to odd there so the final rounding is the only one."""
    product = _ftz(a).astype(np.float64) * _ftz(b).astype(np.float64)
    c = _ftz(c).astype(np.float64)
    total = np.asarray(product + c)
    part = total - product
    error = (product - (total - part)) + (c - part)
    even = (total.view(np.uint64) & np.uint64(1)) == 0
    odd = np.where((error != 0) & even, np.nextafter(total, np.copysign(np.inf, error)), total)
    return _ftz(odd.astype(_F))


class MultiScaleMpasBReference:
    """``MultiScaleMpasB.apply_sqrt`` on NumPy arrays; same arguments."""

    def __init__(self, geom, scales=((0.45, 3, 1), (0.35, 12, 2), (0.20, 64, 4)),
                 alpha_h: float = 0.45, beta_v: float = 0.25, passes_as_given: bool = False):
        self.geom = geom
        self.scales = scales if passes_as_given else passes_for_cells(scales, fine_cell_km(geom.areaCell))
        self.alpha_h = float(alpha_h)
        self.beta_v = float(beta_v)
        cells = geom.nCells
        neighbours = np.asarray(geom.cellsOnCell).reshape(cells, geom.maxEdges)
        weight, root = np.asarray(geom.bdyWeight), np.asarray(geom.invSqrtDeg)
        self._slots = []
        for j in range(geom.maxEdges):
            nb = neighbours[:, j]
            live = (j < geom.nEdgesOnCell) & (nb >= 0) & (nb < cells)
            nb = np.where(live, nb, 0)
            live &= weight[nb] > 0
            self._slots.append((nb, live[:, None], weight[nb][:, None], _mul(root, root[nb])[:, None]))

    def _horizontal(self, x):
        weight = np.asarray(self.geom.bdyWeight)[:, None]
        alpha = _F(self.alpha_h)
        xi = _mul(x, weight)
        acc = np.zeros_like(x)
        for nb, live, peer_weight, pair in self._slots:
            acc = np.where(live, _fma(_mul(x[nb], peer_weight), pair, acc), acc)
        total = _fma(_ftz(_F(1) - alpha), xi, _mul(alpha, acc))
        return np.where(weight > 0, _mul(weight, total), _F(0))

    def _vertical(self, x):
        beta = _F(self.beta_v)
        acc = np.zeros_like(x)
        degree = np.zeros(x.shape[1], _F)
        acc[:, 1:] = _add(acc[:, 1:], x[:, :-1])
        degree[1:] += 1
        acc[:, :-1] = _add(acc[:, :-1], x[:, 1:])
        degree[:-1] += 1
        return _fma(beta, acc, _mul(_fma(-degree, beta, _F(1)), x))

    def apply_sqrt(self, x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=_F)
        total = np.zeros((self.geom.nCells, self.geom.nVert), _F)
        for w, kh, kv in self.scales:
            if w == 0.0:
                continue
            cur = x
            for _ in range(kv):
                cur = self._vertical(cur)
            for _ in range(kh):
                cur = self._horizontal(cur)
            for _ in range(kv):
                cur = self._vertical(cur)
            total += _F(w) * cur
        if out is None:
            return total
        out[...] = total
        return out
