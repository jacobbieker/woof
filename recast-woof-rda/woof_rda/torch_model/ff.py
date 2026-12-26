"""Emulated float64 on a float32 device: double-float ("float-float") numbers as pairs of float32 tensors.

A value is ``hi + lo`` with ``hi = fl32(hi + lo)`` and ``|lo| <= ulp(hi) / 2``: about 48 significant bits (relative
rounding ~ 2**-48 = 3.6e-15) with float32's exponent range. The arithmetic is built from the error-free transforms of
Dekker and Knuth, which hold whenever every float32 add, subtract and multiply is rounded to nearest (IEEE 754):

  * ``two_sum(a, b)``  -> ``s + e == a + b`` exactly (Knuth, six operations, no branch);
  * ``two_prod(a, b)`` -> ``p + e == a * b`` exactly (Dekker's split by 4097 = 2**12 + 1; MPS has no exposed fused
    multiply-add: ``torch.addcmul`` is measured not to be fused, so the split is used everywhere).

Range: Dekker's split multiplies by 4097, so a factor above about 8e34 overflows, and a product's error term below
float32's normal range (about 1e-38, i.e. products below about 1e-31) loses bits: the 48-bit accuracy holds for
magnitudes between about 1e-20 and 1e30, which covers RDA's fields, increments, costs and controls.

Measured on the Metal GPU (torch 2.15 MPS, 2026-12-20): float32 add, multiply, divide and sqrt equal the CPU's IEEE
results bit for bit on 4M random operands over 1e-30..1e30, and ``two_sum`` / ``two_prod`` are exact on all of them.
Each torch call is its own kernel, so nothing is reassociated or contracted between the steps of a transform.

Addition is the accurate double-float sum (``AccurateDWPlusDW``, Joldes, Muller, Popescu 2017: relative error below
3 u**2, u = 2**-24), multiplication ``DWTimesDW`` (below 5 u**2), division three Newton-style quotient digits and the
square root one correction. Sums over an axis are pairwise in a fixed order (halves added level by level, an odd
length padded with an exact zero), so they are deterministic and their error grows as log2(n) u**2. Nothing here
uses atomics or a reduction whose order depends on the device.

``FF`` carries the two tensors and overloads the operators the device B, the observation operators and the solver use
(``+ - * / @``, indexing, reshape, ``sum``, ``sqrt``, ``abs``, comparisons, ``where``); a Python number or a float32
tensor on either side is taken as a double-float with ``lo = 0`` (a Python float is first rounded to double-float and
put on the operand's device as 0-d float32 tensors, so the transforms never run in Python's float64).
"""
from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence, Tuple

import numpy as np

SPLITTER = 4097.0  # 2**12 + 1: splits a 24-bit significand into two 12-bit halves
#: ``matmul`` forms at most this many double-float products at a time (each output column is independent)
MATMUL_ELEMENTS = 1 << 24


class _FF64Dtype:
    """The marker passed where a torch dtype is expected (``Precision.torch_dtype`` of ``ff64``): the storage is two
    float32 tensors."""

    name = "ff64"

    def __repr__(self) -> str:
        return "ff64"

    def __reduce__(self):
        return "FF64"


FF64 = _FF64Dtype()


def is_ff(dtype: Any) -> bool:
    return dtype is FF64


def storage_dtype(dtype: Any):
    """The torch dtype the values are stored in: float32 for ``FF64``, else ``dtype``."""
    import torch

    return torch.float32 if is_ff(dtype) else dtype


# -- error-free transforms -------------------------------------------------------------------------------------------
def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def quick_two_sum(a, b):
    """``two_sum`` for ``|a| >= |b|`` (or ``a == 0``)."""
    s = a + b
    return s, b - (s - a)


def split(a):
    c = a * SPLITTER
    hi = c - (c - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def split_float(c: float) -> Tuple[float, float]:
    """A Python float as the nearest double-float (``hi`` and ``lo`` are exact float32 values)."""
    hi = float(np.float32(c))
    if not np.isfinite(hi):
        return hi, 0.0
    return hi, float(np.float32(c - hi))


# -- the number type -------------------------------------------------------------------------------------------------
class FF:
    """A double-float tensor: ``hi + lo`` with ``hi`` and ``lo`` float32 tensors of the same shape."""

    __slots__ = ("hi", "lo")
    __array_priority__ = 1000          # NumPy scalars on the left defer to FF's reflected operators

    def __init__(self, hi, lo=None):
        import torch

        self.hi = hi
        self.lo = torch.zeros_like(hi) if lo is None else lo

    # construction and host reads
    @classmethod
    def from_float64(cls, a: Any, device: Any = None) -> "FF":
        """A float64 array (NumPy, or a torch tensor on a device that has float64) as double-float on ``device``."""
        import torch

        t = a.detach() if isinstance(a, torch.Tensor) else torch.as_tensor(np.asarray(a, dtype=np.float64))
        if t.device.type == "mps":
            raise ValueError("MPS has no float64: give the float64 values on the host")
        if t.dtype != torch.float64:
            t = t.to(torch.float64)
        dev = t.device if device is None else torch.device(device)
        hi = t.to(torch.float32)
        lo = (t - hi.to(torch.float64)).to(torch.float32)
        return cls(hi.to(dev), lo.to(dev))

    @classmethod
    def zeros(cls, shape: Sequence[int], device: Any) -> "FF":
        import torch

        z = torch.zeros(tuple(shape), device=device, dtype=torch.float32)
        return cls(z, z.clone())

    def to_float64(self):
        """``hi + lo`` as a float64 torch tensor on the host (exact: both fit in float64)."""
        import torch

        return self.hi.detach().cpu().to(torch.float64) + self.lo.detach().cpu().to(torch.float64)

    def numpy(self) -> np.ndarray:
        return self.to_float64().numpy()

    def __float__(self) -> float:
        return float(self.hi) + float(self.lo)

    # shape
    @property
    def shape(self):
        return self.hi.shape

    @property
    def device(self):
        return self.hi.device

    @property
    def dtype(self):
        return FF64

    @property
    def T(self) -> "FF":
        return FF(self.hi.T, self.lo.T)

    def dim(self) -> int:
        return self.hi.dim()

    def numel(self) -> int:
        return self.hi.numel()

    def __len__(self) -> int:
        return len(self.hi)

    def __getitem__(self, idx) -> "FF":
        return FF(self.hi[idx], self.lo[idx])

    def reshape(self, *shape) -> "FF":
        return FF(self.hi.reshape(*shape), self.lo.reshape(*shape))

    def movedim(self, src: int, dst: int) -> "FF":
        return FF(self.hi.movedim(src, dst), self.lo.movedim(src, dst))

    def index_select(self, dim: int, idx) -> "FF":
        return FF(self.hi.index_select(dim, idx), self.lo.index_select(dim, idx))

    def contiguous(self) -> "FF":
        return FF(self.hi.contiguous(), self.lo.contiguous())

    def clone(self) -> "FF":
        return FF(self.hi.clone(), self.lo.clone())

    def detach(self) -> "FF":
        return FF(self.hi.detach(), self.lo.detach())

    def new_zeros(self, shape: Sequence[int]) -> "FF":
        return FF.zeros(shape, self.hi.device)

    def zeros_like(self) -> "FF":
        return FF.zeros(self.hi.shape, self.hi.device)

    @staticmethod
    def cat(xs: Iterable["FF"], dim: int = 0) -> "FF":
        import torch

        xs = [as_ff(x) for x in xs]
        return FF(torch.cat([x.hi for x in xs], dim=dim), torch.cat([x.lo for x in xs], dim=dim))

    # arithmetic
    def __neg__(self) -> "FF":
        return FF(-self.hi, -self.lo)

    def __add__(self, other) -> "FF":
        return add(self, other)

    def __radd__(self, other) -> "FF":
        return add(other, self)

    def __sub__(self, other) -> "FF":
        return add(self, neg(other))

    def __rsub__(self, other) -> "FF":
        return add(other, -self)

    def __mul__(self, other) -> "FF":
        return mul(self, other)

    def __rmul__(self, other) -> "FF":
        return mul(other, self)

    def __truediv__(self, other) -> "FF":
        return div(self, other)

    def __rtruediv__(self, other) -> "FF":
        return div(other, self)

    def __pow__(self, k) -> "FF":
        if k != 2:
            raise NotImplementedError("FF ** k: only k = 2")
        return mul(self, self)

    def __matmul__(self, other):
        if isinstance(other, FF) or _is_tensor(other):
            return matmul(self, other)
        return NotImplemented

    def __rmatmul__(self, other):
        if _is_tensor(other):
            return matmul(other, self)
        return NotImplemented

    def abs(self) -> "FF":
        return where(self.hi < 0, -self, self)

    def sign(self):
        """The sign as a float32 tensor (-1, 0, 1); exact."""
        import torch

        return torch.sign(self.hi)

    def sqrt(self) -> "FF":
        return sqrt(self)

    def sum(self, dim: Optional[int] = None) -> "FF":
        return fsum(self, dim)

    def mean(self) -> "FF":
        n = self.numel()
        return fsum(self) / float(n)

    def __eq__(self, other):
        raise TypeError("FF == : compare with <, <=, >, >= or read the values (to_float64)")

    __hash__ = None

    # order (exact: hi first, then lo, for normalised pairs)
    def _cmp(self, other):
        o = as_ff(other, self)
        return o

    def __lt__(self, other):
        o = self._cmp(other)
        return (self.hi < o.hi) | ((self.hi == o.hi) & (self.lo < o.lo))

    def __le__(self, other):
        o = self._cmp(other)
        return (self.hi < o.hi) | ((self.hi == o.hi) & (self.lo <= o.lo))

    def __gt__(self, other):
        o = self._cmp(other)
        return (self.hi > o.hi) | ((self.hi == o.hi) & (self.lo > o.lo))

    def __ge__(self, other):
        o = self._cmp(other)
        return (self.hi > o.hi) | ((self.hi == o.hi) & (self.lo >= o.lo))

    def __repr__(self) -> str:
        return f"FF(shape={tuple(self.hi.shape)}, device={self.hi.device})"


def _is_tensor(x) -> bool:
    import torch

    return isinstance(x, torch.Tensor)


def as_ff(x: Any, like: Any = None) -> FF:
    """``x`` as a double-float: an ``FF`` as is, a float32 tensor with ``lo = 0``, a Python number rounded to the
    nearest double-float (scalars broadcast)."""
    import torch

    if isinstance(x, FF):
        return x
    if isinstance(x, torch.Tensor):
        if x.dtype == torch.float64:
            return FF.from_float64(x)
        t = x if x.dtype == torch.float32 else x.to(torch.float32)
        return FF(t, torch.zeros_like(t))
    hi, lo = split_float(float(x))
    dev = _device_of(like) or "cpu"
    return FF(torch.tensor(hi, dtype=torch.float32, device=dev), torch.tensor(lo, dtype=torch.float32, device=dev))


def _device_of(*xs):
    for x in xs:
        if isinstance(x, FF):
            return x.hi.device
        if _is_tensor(x):
            return x.device
    return None


def _parts(x: Any, dev: Any):
    """``(hi, lo)`` float32 tensors of an operand (``lo`` is ``None`` when it is zero). A Python number becomes 0-d
    tensors on ``dev``, so every step of the transforms is float32 arithmetic."""
    import torch

    if isinstance(x, FF):
        return x.hi, x.lo
    if isinstance(x, torch.Tensor):
        if x.dtype == torch.float64:
            f = FF.from_float64(x)
            return f.hi, f.lo
        return (x if x.dtype == torch.float32 else x.to(torch.float32)), None
    hi, lo = split_float(float(x))
    dev = "cpu" if dev is None else dev
    return (torch.tensor(hi, dtype=torch.float32, device=dev),
            torch.tensor(lo, dtype=torch.float32, device=dev) if lo != 0.0 else None)


def neg(x: Any) -> Any:
    return -x


def add(x: Any, y: Any) -> FF:
    """Accurate double-float sum (relative error < 3 u**2)."""
    dev = _device_of(x, y)
    xh, xl = _parts(x, dev)
    yh, yl = _parts(y, dev)
    s, e = two_sum(xh, yh)
    if xl is None and yl is None:
        s, e = quick_two_sum(s, e)
    elif xl is None or yl is None:
        e = e + (yl if xl is None else xl)
        s, e = quick_two_sum(s, e)
    else:
        t, f = two_sum(xl, yl)
        e = e + t
        s, e = quick_two_sum(s, e)
        e = e + f
        s, e = quick_two_sum(s, e)
    return _out(s, e)


def mul(x: Any, y: Any) -> FF:
    """Double-float product (relative error < 5 u**2)."""
    dev = _device_of(x, y)
    xh, xl = _parts(x, dev)
    yh, yl = _parts(y, dev)
    p, e = two_prod(xh, yh)
    if xl is not None:
        e = e + xl * yh
    if yl is not None:
        e = e + xh * yl
    p, e = quick_two_sum(p, e)
    return _out(p, e)


def div(x: Any, y: Any) -> FF:
    """Double-float quotient: three quotient digits, each from the float32 division of the running remainder."""
    x, y = as_ff(x, y), as_ff(y, x)
    q1 = x.hi / y.hi
    r = x - mul(y, q1)
    q2 = r.hi / y.hi
    r = r - mul(y, q2)
    q3 = r.hi / y.hi
    q1, q2 = quick_two_sum(q1, q2)
    return add(FF(q1, q2), q3)


#: ln 2 as a pair of Python floats, each a float32
LN2_PARTS = (float(np.float32(np.log(2.0))), float(np.float32(np.log(2.0) - float(np.float32(np.log(2.0))))))


def sqrt(x: FF) -> FF:
    """Double-float square root (one correction of the float32 root); 0 at 0, NaN below 0 (as float64's)."""
    import torch

    pos = x.hi > 0
    s = torch.sqrt(torch.where(pos, x.hi, torch.ones_like(x.hi)))
    p, e = two_prod(s, s)
    r = add(x, FF(-p, -e))
    hi, lo = quick_two_sum(s, r.hi / (2.0 * s))
    z = torch.where(x.hi < 0, torch.full_like(hi, float("nan")), torch.zeros_like(hi))
    return FF(torch.where(pos, hi, z), torch.where(pos, lo, z))


def exp(x: FF) -> FF:
    """``exp(x)``: x = k ln 2 + 16 s, Taylor's series of exp(s) - 1 to s**9, four doublings of that (which keep its
    relative error), and the power of two."""
    import torch

    k = torch.round(x.hi / float(np.log(2.0)))
    s = mul(add(x, neg(FF(torch.full_like(k, LN2_PARTS[0]), torch.full_like(k, LN2_PARTS[1])) * FF(k))), 0.0625)
    e = as_ff(1.0 / 362880.0, s)
    for n in (40320.0, 5040.0, 720.0, 120.0, 24.0, 6.0, 2.0, 1.0):
        e = add(mul(e, s), 1.0 / n)
    e = mul(e, s)
    for _ in range(4):
        e = add(mul(e, 2.0), mul(e, e))
    e = add(e, 1.0)
    two_k = torch.exp2(k)
    return FF(e.hi * two_k, e.lo * two_k)


def log(x: FF) -> FF:
    """``log(x)`` for x > 0: float32's value corrected once by 2 (x - e) / (x + e), e = exp(float32's value)."""
    import torch

    y = FF(torch.log(x.hi))
    e = exp(y)
    return add(y, div(mul(add(x, neg(e)), 2.0), add(x, e)))


def _out(s, e) -> FF:
    return FF(s, e)


def where(cond, a: Any, b: Any) -> FF:
    import torch

    a = as_ff(a, b)
    b = as_ff(b, a)
    return FF(torch.where(cond, a.hi, b.hi), torch.where(cond, a.lo, b.lo))


def clamp(x: FF, min: Optional[float] = None, max: Optional[float] = None) -> FF:
    if min is not None:
        x = where(x < min, as_ff(min, x), x)
    if max is not None:
        x = where(x > max, as_ff(max, x), x)
    return x


def fsum(x: FF, dim: Optional[int] = None) -> FF:
    """The sum over ``dim`` (all elements when ``None``), pairwise in a fixed order: the first half plus the second
    half, level after level; an odd length gets an exact zero appended."""
    import torch

    if dim is None:
        x = x.reshape(-1)
        dim = 0
    x = x.movedim(dim, -1)
    n = x.shape[-1]
    if n == 0:
        return FF.zeros(tuple(x.shape[:-1]), x.device)
    while n > 1:
        if n % 2:
            z = torch.zeros(tuple(x.shape[:-1]) + (1,), dtype=torch.float32, device=x.device)
            x = FF(torch.cat([x.hi, z], dim=-1), torch.cat([x.lo, z], dim=-1))
            n += 1
        h = n // 2
        x = add(x[..., :h], x[..., h:])
        n = h
    return x[..., 0]


def dot(a: FF, b: FF) -> FF:
    return fsum(mul(a, b))


def matmul(a: Any, b: Any) -> FF:
    """Dense ``a @ b`` (2-D @ 2-D or 2-D @ 1-D): the products in double-float, each output summed by ``fsum``. For the
    small dense factors of B (levels x levels); large sparse operators go through ``device_ops.DeviceSparse``."""
    a = as_ff(a, b)
    b = as_ff(b, a)
    vec = b.dim() == 1
    if vec:
        b = b.reshape(-1, 1)
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    step = max(1, MATMUL_ELEMENTS // max(m * k, 1))    # columns of b per piece: (m, k, step) products at a time
    outs = [fsum(mul(a[:, :, None], b[None, :, j:j + step]), dim=1) for j in range(0, n, step)]
    out = outs[0] if len(outs) == 1 else FF.cat(outs, dim=1)
    return out[:, 0] if vec else out


def to_host64(x: Any) -> np.ndarray:
    """A device value (``FF`` or tensor) as a host float64 array."""
    if isinstance(x, FF):
        return x.numpy()
    return x.detach().cpu().double().numpy()
