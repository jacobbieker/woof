"""The radiance term's TL and AD on the GPU (:class:`woof.da.var.radiance.RadianceTerm`, binary64).

The host route's arithmetic, operation for operation, compiled without contraction (``--fmad=false``):

- TL, one thread per (location, channel): ``da_interp_2d_partial`` of ``t``, ``q`` (and ``psfc``) at each
  layer, accumulated top first as ``(y + Kt dT) + Kr (f dq)``, then ``+ Kps (0.01 dp_s)``.
- AD column, one thread per (location, layer): channel by channel in order, then ``f`` and the four corner
  weights, into values laid out (location, corner, level) -- the host's ``np.add.at`` order.
- The scatter into the analysis fields: one thread per target point sums its entries in the host's order,
  starting from the field's value.

So the TL and AD are the host route's words on every backend.  An atomic scatter (CUDA binary64
``atomicAdd``) was measured and not taken: 2.56 against 2.61 ms for the AD of 50,000 locations x 8
channels x 50 levels on an A6000, and it would break the oracle tier's promise of the reference tier's
words.  tests/test_var_radiance_device.py.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

_TPB = 256

_SOURCE = r"""
#define AT(f, i, j, k) f[((long long)(i) * ny + (j)) * nz + (k)]
#define HCOL(f, k) (my * (mx * AT(f, i, j, k) + ddx * AT(f, i + 1, j, k)) \
                    + ddy * (mx * AT(f, i, j + 1, k) + ddx * AT(f, i + 1, j + 1, k)))

extern "C" __global__ void woof_rad_tl(
    long long n, int nchan, int ny, int nz,
    const long long* i0, const long long* j0, const double* dx, const double* dy,
    const double* dxm, const double* dym,
    const double* t, const double* q, const double* ps, const double* f,
    const double* kt, const double* kr, const double* kps, int has_ps, double* y)
{
  long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= n * nchan) return;
  long long o = g / nchan;
  long long i = i0[o], j = j0[o];
  double ddx = dx[o], ddy = dy[o], mx = dxm[o], my = dym[o];
  const double* ktr = kt + g * nz;
  const double* krr = kr + g * nz;
  double acc = 0.0;
  for (int layer = 1; layer < nz; ++layer) {
    int lev = nz - 1 - layer;
    double ta = HCOL(t, lev);
    double qa = f[o * nz + layer] * HCOL(q, lev);
    acc = (acc + ktr[layer] * ta) + krr[layer] * qa;
  }
  if (has_ps) {
    double hp = my * (mx * ps[i * ny + j] + ddx * ps[(i + 1) * ny + j])
                + ddy * (mx * ps[i * ny + j + 1] + ddx * ps[(i + 1) * ny + j + 1]);
    acc = acc + kps[g] * (0.01 * hp);
  }
  y[g] = acc;
}

extern "C" __global__ void woof_rad_ad_col(
    long long n, int nchan, int nz,
    const double* dx, const double* dy, const double* dxm, const double* dym,
    const double* f, const double* kt, const double* kr, const double* yb,
    double* vt, double* vq)
{
  long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= n * nz) return;
  long long o = g / nz;
  int layer = (int)(g - o * nz);
  double ta = 0.0, ra = 0.0;
  if (layer >= 1) {
    for (int c = 0; c < nchan; ++c) {
      long long r = (o * nchan + c) * nz + layer;
      ta = ta + kt[r] * yb[o * nchan + c];
      ra = ra + kr[r] * yb[o * nchan + c];
    }
  }
  double qa = f[o * nz + layer] * ra;
  double w[4] = {dym[o] * dxm[o], dym[o] * dx[o], dy[o] * dxm[o], dy[o] * dx[o]};
  int lev = nz - 1 - layer;
  for (int k = 0; k < 4; ++k) {
    long long e = (o * 4 + k) * nz + lev;
    vt[e] = w[k] * ta;
    vq[e] = w[k] * qa;
  }
}

extern "C" __global__ void woof_rad_ad_ps(
    long long n, int nchan,
    const double* dx, const double* dy, const double* dxm, const double* dym,
    const double* kps, const double* yb, double* vp)
{
  long long o = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= n) return;
  double pa = 0.0;
  for (int c = 0; c < nchan; ++c) pa = pa + kps[o * nchan + c] * yb[o * nchan + c];
  pa = 0.01 * pa;
  vp[o * 4 + 0] = (dym[o] * dxm[o]) * pa;
  vp[o * 4 + 1] = (dym[o] * dx[o]) * pa;
  vp[o * 4 + 2] = (dy[o] * dxm[o]) * pa;
  vp[o * 4 + 3] = (dy[o] * dx[o]) * pa;
}

extern "C" __global__ void woof_rad_scatter_ordered(
    long long ntarget, const long long* target, const long long* start, const long long* entry,
    const double* v, double* field)
{
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ntarget) return;
  double acc = field[target[t]];
  for (long long e = start[t]; e < start[t + 1]; ++e) acc = acc + v[entry[e]];
  field[target[t]] = acc;
}

// VarBC's control block (woof/da/var/varbc.py _Control), the host's serial sums in its order.
// One thread per control index g of entry base[g] (npred[g] predictors, matrix at moff[g]):
// out[g] = sum_j x[base + j] * m[i, j] from 0, left to right (diag: x[g] * m[i, j], wrfda_exact's grad_jp).
extern "C" __global__ void woof_vbc_matvec(
    int size, const int* base, const int* npred, const long long* moff, const double* m,
    const double* x, int diag, double* out)
{
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= size) return;
  int o = base[g], n = npred[g];
  const double* row = m + moff[g] + (long long)(g - o) * n;
  double acc = 0.0;
  for (int j = 0; j < n; ++j) acc = acc + (diag ? x[g] : x[o + j]) * row[j];
  out[g] = acc;
}

// da_varbc_tl: one thread per good (observation, channel) row: y += sum_i p[i] pred[i], i in order.
extern "C" __global__ void woof_vbc_tl_add(
    long long nrow, const long long* yidx, const long long* prow, const int* rbase, const int* rnp,
    const double* pred, const double* p, double* y)
{
  long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= nrow) return;
  const double* pr = pred + prow[r];
  const double* pp = p + rbase[r];
  double acc = 0.0;
  for (int i = 0; i < rnp[r]; ++i) acc = acc + pp[i] * pr[i];
  y[yidx[r]] = y[yidx[r]] + acc;
}

// da_varbc_adj's pixel sum: one thread per control index, its entry's good rows in order.
extern "C" __global__ void woof_vbc_ad_pa(
    int size, const int* base, const long long* rstart, const long long* rend,
    const long long* yidx, const long long* prow, const double* pred, const double* y, double* pa)
{
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= size) return;
  int i = g - base[g];
  double acc = 0.0;
  for (long long r = rstart[g]; r < rend[g]; ++r) acc = acc + y[yidx[r]] * pred[prow[r] + i];
  pa[g] = acc;
}
"""

def _cp():
    import cupy
    return cupy


@lru_cache(maxsize=1)
def _module():
    cp = _cp()
    return cp.RawModule(code=_SOURCE, options=("--std=c++17", "--fmad=false"))


def _fn(name: str):
    return _module().get_function(name)


def _grid(n: int):
    return ((int(n) + _TPB - 1) // _TPB,)


def on_device(a) -> bool:
    """Whether ``a`` is a device (CuPy or facade) array."""
    return hasattr(a, "get") and not isinstance(a, np.ndarray)


class _Scatter:
    """Adding values laid out like ``idx`` into a flat field, in ``idx``'s order."""

    def __init__(self, idx: np.ndarray):
        idx = np.ascontiguousarray(idx, dtype=np.int64).ravel()
        self.m = idx.size
        self._ordered = None
        self._host_idx = idx

    def _plan(self):
        if self._ordered is None:
            cp = _cp()
            idx = self._host_idx
            entry = np.argsort(idx, kind="stable")       # idx's order within a target
            sorted_idx = idx[entry]
            heads = np.flatnonzero(np.r_[True, sorted_idx[1:] != sorted_idx[:-1]]) if idx.size else np.zeros(0, int)
            start = np.r_[heads, idx.size].astype(np.int64)
            self._ordered = (cp.asarray(sorted_idx[heads]), cp.asarray(start), cp.asarray(entry.astype(np.int64)))
            self._host_idx = None
        return self._ordered

    def add(self, v, field) -> None:
        if self.m == 0:
            return
        target, start, entry = self._plan()
        _fn("woof_rad_scatter_ordered")(_grid(target.size), (_TPB,),
                                        (np.int64(target.size), target, start, entry, v, field))


class DeviceBatch:
    """One :class:`~woof.da.var.radiance.RadianceBatch` resident on the GPU (binary64)."""

    def __init__(self, b, f: np.ndarray, shape: tuple):
        cp = _cp()
        nx, ny, nz = shape
        self.n, self.nchan, self.ny, self.nz = b.n, int(b.channels.size), ny, nz
        i0, j0, dx, dy, dxm, dym = b.h
        up = lambda a, dt=np.float64: cp.asarray(np.ascontiguousarray(a, dtype=dt))
        self.i0, self.j0 = up(i0, np.int64), up(j0, np.int64)
        self.dx, self.dy, self.dxm, self.dym = (up(a) for a in (dx, dy, dxm, dym))
        self.f = up(f)
        self.kt, self.kr = up(b.kt), up(b.kr)
        self.kps = up(b.kps) if b.kps is not None else None
        i0, j0 = np.asarray(i0, np.int64), np.asarray(j0, np.int64)
        cells = np.stack([(i0 + di) * ny + (j0 + dj) for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1))], axis=1)
        self.fields = _Scatter((cells[:, :, None] * nz + np.arange(nz)[None, None, :]).ravel())
        self.surface = _Scatter(cells.ravel()) if self.kps is not None else None

    def tl(self, t, q, ps):
        cp = _cp()
        y = cp.empty(self.n * self.nchan, dtype=np.float64)
        if self.n == 0:
            return y.reshape(0, self.nchan)
        has_ps = self.kps is not None and ps is not None
        dummy = self.f
        _fn("woof_rad_tl")(_grid(y.size), (_TPB,), (
            np.int64(self.n), np.int32(self.nchan), np.int32(self.ny), np.int32(self.nz),
            self.i0, self.j0, self.dx, self.dy, self.dxm, self.dym, t, q, ps if has_ps else dummy, self.f,
            self.kt, self.kr, self.kps if has_ps else dummy, np.int32(has_ps), y))
        return y.reshape(self.n, self.nchan)

    def ad(self, yb, ft, fq, fps=None) -> None:
        if self.n == 0:
            return
        cp = _cp()
        yb = cp.ascontiguousarray(yb, dtype=np.float64)
        vt = cp.empty(self.n * 4 * self.nz, dtype=np.float64)
        vq = cp.empty_like(vt)
        _fn("woof_rad_ad_col")(_grid(self.n * self.nz), (_TPB,), (
            np.int64(self.n), np.int32(self.nchan), np.int32(self.nz), self.dx, self.dy, self.dxm, self.dym,
            self.f, self.kt, self.kr, yb, vt, vq))
        self.fields.add(vt, ft)
        self.fields.add(vq, fq)
        if self.surface is not None and fps is not None:
            vp = cp.empty(self.n * 4, dtype=np.float64)
            _fn("woof_rad_ad_ps")(_grid(self.n), (_TPB,), (
                np.int64(self.n), np.int32(self.nchan), self.dx, self.dy, self.dxm, self.dym, self.kps, yb, vp))
            self.surface.add(vp, fps)


class DeviceVarBC:
    """A :class:`~woof.da.var.varbc._Control` resident on the GPU (binary64): its TL, AD and ``grad Jp`` as the
    host's operations in the host's order (the serial sums by one thread each), so the host's words."""

    def __init__(self, ctl):
        cp = _cp()
        base, npred, moff, mat, matt, coef, rows, pos = [], [], [], [], [], [], [], []
        yidx, prow, rbase, rnp, preds, rstart, rend = [], [], [], [], [], [], []
        nrow = npos = mo = 0
        for entry in ctl.layout:
            bc, o = entry["bc"], int(entry["offset"])
            n = int(bc.npred)
            vtox = np.asarray(bc.vtox, dtype=np.float64).reshape(n, n)
            bg = np.asarray(bc.bgerr, dtype=np.float64)
            c = np.zeros(n)
            for i in range(n):
                if bg[i] > 0.0:
                    c[i] = 1.0 / math.sqrt(bg[i])
            r0 = nrow
            for kb, ch, pred in entry["members"]:
                good = np.flatnonzero(ctl.good[kb][:, ch])
                nchan = ctl.good[kb].shape[1]
                yidx.append(int(ctl.offsets[kb]) + good * nchan + ch)
                preds.append(np.ascontiguousarray(np.asarray(pred, dtype=np.float64)[good]).ravel())
                prow.append(npos + np.arange(good.size, dtype=np.int64) * n)
                npos += good.size * n
                nrow += good.size
            rbase.append(np.full(nrow - r0, o, np.int32))
            rnp.append(np.full(nrow - r0, n, np.int32))
            base += [o] * n
            npred += [n] * n
            moff += [mo] * n
            mo += n * n
            mat.append(vtox.ravel())
            matt.append(vtox.T.ravel())
            coef.append(c)
            rows.append(np.array([_serial(vtox[i, :]) for i in range(n)]))
            pos.append(bg > 0.0)
            rstart += [r0] * n
            rend += [nrow] * n
        self.size = int(ctl.size)
        self.jp_form = ctl.jp_form
        cat = lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
        up = lambda a, dt: cp.asarray(np.ascontiguousarray(a, dtype=dt))
        self.base, self.npred, self.moff = up(base, np.int32), up(npred, np.int32), up(moff, np.int64)
        self.m, self.mt = up(cat(mat, np.float64), np.float64), up(cat(matt, np.float64), np.float64)
        coef = cat(coef, np.float64)
        rows = cat(rows, np.float64)
        self.coef, self.rows, self.w = up(coef, np.float64), up(rows, np.float64), up(coef * rows, np.float64)
        self.pos = up(cat(pos, bool), bool)
        self.nrow = nrow
        self.yidx, self.prow = up(cat(yidx, np.int64), np.int64), up(cat(prow, np.int64), np.int64)
        self.rbase, self.rnp = up(cat(rbase, np.int32), np.int32), up(cat(rnp, np.int32), np.int32)
        self.pred = up(cat(preds, np.float64), np.float64)
        self.rstart, self.rend = up(rstart, np.int64), up(rend, np.int64)

    def _matvec(self, m, x, diag=False):
        cp = _cp()
        out = cp.empty(self.size, dtype=np.float64)
        if self.size:
            _fn("woof_vbc_matvec")(_grid(self.size), (_TPB,), (
                np.int32(self.size), self.base, self.npred, self.moff, m, x, np.int32(bool(diag)), out))
        return out

    @staticmethod
    def _f64(v):
        return _cp().ascontiguousarray(_cp().asarray(v), dtype=np.float64).reshape(-1)

    def tl_add(self, y, v) -> None:
        """``da_varbc_tl`` into the flat binary64 device ``y`` (the term's layout) for the block ``v``."""
        p = self._matvec(self.m, self._f64(v))
        if self.nrow:
            _fn("woof_vbc_tl_add")(_grid(self.nrow), (_TPB,), (
                np.int64(self.nrow), self.yidx, self.prow, self.rbase, self.rnp, self.pred, p, y))

    def ad(self, y):
        """``da_varbc_adj`` of the flat binary64 device ``y``: the block's adjoint, on the device."""
        pa = _cp().empty(self.size, dtype=np.float64)
        if self.size:
            _fn("woof_vbc_ad_pa")(_grid(self.size), (_TPB,), (
                np.int32(self.size), self.base, self.rstart, self.rend, self.yidx, self.prow, self.pred,
                self._f64(y), pa))
        return self._matvec(self.m, pa)

    def jp_grad(self, v):
        """``grad Jp`` of the block ``v`` (binary64, on the device), each ``jp_form`` as the host's."""
        cp = _cp()
        v = self._f64(v)
        if self.jp_form == "wrfda":
            return self.w * ((self.coef * v) * self.rows)
        if self.jp_form == "wrfda_exact":
            return cp.where(self.pos, self.coef * self._matvec(self.m, v, diag=True), 0.0)
        return self._matvec(self.mt, self.coef * (self.coef * self._matvec(self.m, v)))


def _serial(a) -> float:
    acc = 0.0
    for x in np.ravel(a).tolist():
        acc = acc + x
    return acc
