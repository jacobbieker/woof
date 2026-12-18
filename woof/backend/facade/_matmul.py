"""``matmul`` (``@``) and 1-D/2-D ``dot`` of float arrays on the Metal GPU, in fast mode.

User decision 2026-12-18: in fast mode (the default) these run on the GPU even
though their words differ from the host route's.  The host route is NumPy's
BLAS on the host words, which sums each product in blocks of its own choosing;
here each output element is one thread's sequential fused multiply-add over
the contracted index, in index order (:func:`woof.da.fixed_order_gemm.bgemm`,
binary64 as soft-float on Metal), so the result is the same on every run and
every Mac: the fast route is also the deterministic one (``WOOF_DETERMINISTIC=1``
keeps it).  Exact mode and strict numerics keep NumPy's words on the host
(:func:`woof.backend.facade._ops._f64_fast`), and so does anything this does
not cover (mixed or non-float dtypes, an empty product, a shape NumPy refuses):
:func:`matmul` returns None and the caller keeps the host route.
tests/test_metal_facade_fast_matmul.py bounds the difference.

The GPU kernel is one thread per output element, so a large binary64 product
is slower on it than in the host's BLAS (measured on an M3 Max, 2026-12-18,
host against GPU: single 64^3 0.2 against 1.5 ms, 512^3 7.5 against 17.7 ms,
1024^3 53 against 247 ms; a batch of 16 at 160^3 6.1 against 14.5 ms).  Fast mode takes the
fastest route, so a binary64 product at or above :data:`HOST_F64_SINGLE_MNK`
multiply-adds (m*n*k; a single product) or :data:`HOST_F64_BATCH_ITEM_MNK`
(per matrix of a batch) returns None and runs on the host BLAS.  Small
products, batches of small matrices (64 of 64^3: 8.9 against 10.2 ms; the
LETKF's 5520 of 10x200x10: 14 against 68 ms) and every binary32 product (the
ensemble square roots of RdaEnsembleB: 4.3 against 27 ms) stay on the GPU.
"""

from __future__ import annotations

import numpy as np

from woof.backend.facade._array import ndarray

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))

#: m*n*k at which a single (unbatched) binary64 product goes to the host BLAS: 64^3.
HOST_F64_SINGLE_MNK = 1 << 18
#: m*n*k per matrix at which a batched binary64 product goes to the host BLAS: 2M
#: (128^3).  At 2M the host wins for a batch of 8 or 16 and ties at 32; the GPU
#: wins only for 64 or more, and above 4M the host wins by 2.5x or more at every batch.
HOST_F64_BATCH_ITEM_MNK = 1 << 21


def matmul(a, b):
    """``a @ b`` on the GPU, or None (the host route).  Both operands are
    facade float32/float64 arrays (one of them may be a NumPy array, uploaded);
    a mixed pair is promoted as NumPy does (binary32 to binary64 is exact)."""
    from woof.backend.facade._ops import _f64_fast, asarray, broadcast_to
    if not _f64_fast() or not (isinstance(a, ndarray) or isinstance(b, ndarray)):
        return None
    if not all(isinstance(x, (ndarray, np.ndarray)) for x in (a, b)):
        return None
    if a.dtype not in _FLOATS or b.dtype not in _FLOATS or a.ndim == 0 or b.ndim == 0:
        return None
    dt = np.result_type(a.dtype, b.dtype)
    a, b = asarray(a), asarray(b)
    if a.dtype != dt:
        a = a.astype(dt)
    if b.dtype != dt:
        b = b.astype(dt)
    va = a.reshape((1,) + a.shape) if a.ndim == 1 else a
    vb = b.reshape(b.shape + (1,)) if b.ndim == 1 else b
    m, k = va.shape[-2:]
    kb, n = vb.shape[-2:]
    if k != kb:
        return None
    try:
        batch = tuple(np.broadcast_shapes(va.shape[:-2], vb.shape[:-2]))
    except ValueError:
        return None
    g = int(np.prod(batch)) if batch else 1
    if g * m * n == 0 or k == 0:
        return None
    if dt == np.float64 and m * n * k >= (HOST_F64_SINGLE_MNK if g == 1 else HOST_F64_BATCH_ITEM_MNK):
        return None
    if len(batch) <= 1:
        A = broadcast_to(va, (g, m, k))
        B = broadcast_to(vb, (g, k, n))
    else:
        A = broadcast_to(va, batch + (m, k)).reshape((g, m, k))
        B = broadcast_to(vb, batch + (k, n)).reshape((g, k, n))
    from woof.da.fixed_order_gemm import bgemm
    c = bgemm(A, B)
    shape = batch + ((m,) if a.ndim > 1 else ()) + ((n,) if b.ndim > 1 else ())
    return c.reshape(shape)


def dot(a, b):
    """``dot`` where it is ``matmul`` (both operands 1-D or 2-D), or None."""
    if getattr(a, "ndim", 3) > 2 or getattr(b, "ndim", 3) > 2:
        return None
    return matmul(a, b)
