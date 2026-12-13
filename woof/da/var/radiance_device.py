"""The radiance term's TL and AD on the GPU (:class:`woof.da.var.radiance.RadianceTerm`, binary64).

The host route's arithmetic, operation for operation, compiled without contraction (``--fmad=false``):

- TL, one thread per (location, channel): ``da_interp_2d_partial`` of ``t``, ``q`` (and ``psfc``) at each
  layer, accumulated top first as ``(y + Kt dT) + Kr (f dq)``, then ``+ Kps (0.01 dp_s)``.
- AD column, one thread per (location, layer): channel by channel in order, then ``f`` and the four corner
  weights, into values laid out (location, corner, level) -- the host's ``np.add.at`` order.
- The scatter into the analysis fields.  By default (user decision 2026-12-13: the fastest route) it is
  binary64 ``atomicAdd`` on CUDA, so repeated targets are summed in whatever order threads finish and the
  last bits vary run to run.  Under ``WOOF_DETERMINISTIC=1`` (or exact or strict numerics,
  woof/determinism.py), and always on Metal (no binary64 atomics) and the host backend, one thread per target sums its entries
  in the host's order, starting from the field's value: the host route's words exactly.

So with the switch the TL and AD are the host's words on either backend; by default only the AD's
scatter differs, in the last bits.  tests/test_var_radiance_device.py.
"""

from __future__ import annotations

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
"""

_ATOMIC = r"""
extern "C" __global__ void woof_rad_scatter_atomic(
    long long m, const long long* idx, const double* v, double* field)
{
  long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= m) return;
  atomicAdd(&field[idx[e]], v[e]);
}
"""


def _cp():
    import cupy
    return cupy


def _atomics() -> bool:
    """Binary64 atomicAdd is CUDA's alone (Metal has none; the host backend's kernels take the ordered
    route too)."""
    from woof import backend
    return backend.active() == "cuda"


@lru_cache(maxsize=2)
def _module(atomic: bool):
    cp = _cp()
    return cp.RawModule(code=_SOURCE + (_ATOMIC if atomic else ""), options=("--std=c++17", "--fmad=false"))


def _fn(name: str):
    return _module(_atomics()).get_function(name)


def _grid(n: int):
    return ((int(n) + _TPB - 1) // _TPB,)


def on_device(a) -> bool:
    """Whether ``a`` is a device (CuPy or facade) array."""
    return hasattr(a, "get") and not isinstance(a, np.ndarray)


class _Scatter:
    """Adding values laid out like ``idx`` into a flat field, in ``idx``'s order under the switch."""

    def __init__(self, idx: np.ndarray):
        cp = _cp()
        idx = np.ascontiguousarray(idx, dtype=np.int64).ravel()
        self.m = idx.size
        self.idx = cp.asarray(idx)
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
        from woof.determinism import enabled
        if self.m == 0:
            return
        if enabled() or not _atomics():
            target, start, entry = self._plan()
            _fn("woof_rad_scatter_ordered")(_grid(target.size), (_TPB,),
                                            (np.int64(target.size), target, start, entry, v, field))
        else:
            _fn("woof_rad_scatter_atomic")(_grid(self.m), (_TPB,), (np.int64(self.m), self.idx, v, field))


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
        has_ps = self.kps is not None and ps is not None
        dummy = self.f
        _fn("woof_rad_tl")(_grid(y.size), (_TPB,), (
            np.int64(self.n), np.int32(self.nchan), np.int32(self.ny), np.int32(self.nz),
            self.i0, self.j0, self.dx, self.dy, self.dxm, self.dym, t, q, ps if has_ps else dummy, self.f,
            self.kt, self.kr, self.kps if has_ps else dummy, np.int32(has_ps), y))
        return y.reshape(self.n, self.nchan)

    def ad(self, yb, ft, fq, fps=None) -> None:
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
