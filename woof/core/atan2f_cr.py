"""Correctly rounded binary32 ``atan2`` over arrays, the same words on every host.

``atan2f`` is not one function: macOS's libm, glibc 2.39 (the classic ``atanf``
based one), glibc 2.43 (correctly rounded) and NumPy's own float32 loops
differ by one ulp on a few percent of arguments, so a binary32 direction
difference (UFO's ``WindDirAngleDiff``) changed its last bit with the machine.
This returns the binary32 nearest the exact angle (ties to even) on all of them.

Method: the host's binary64 ``atan2`` (error well under 4 binary64 ulps; NumPy's
vector loops included) rounded once to binary32 is the correctly rounded word
unless the binary64 value lies within 4 binary64 ulps of a binary32 rounding
midpoint (about 1 in 10**7 random arguments).  Those few elements are
re-evaluated in :mod:`decimal` at 60 digits (an exact quotient, a halved-angle
reduction and the Taylor series), then rounded once.  Written from the
definition (the series of atan and the argument reduction), no libm source.
CORE-MATH (MIT, Sibidanov, Zimmermann, Glondu) proves a binary32 ``atan2f`` correct by
the same measure and was the check for the method.
"""

from __future__ import annotations

import decimal

import numpy as np

__all__ = ["atan2f", "atan2f_scalar"]

_C = decimal.Context(prec=60, rounding=decimal.ROUND_HALF_EVEN, Emax=999999, Emin=-999999)
_TINY = decimal.Decimal("1e-58")
#: guard band: binary64 atan2 is within a few ulps; 4 ulps = 2**-50 relative
_GUARD = 2.0 ** -50


def _pi() -> decimal.Decimal:
    def arctan_inv(n: int) -> decimal.Decimal:
        x = _C.divide(1, n)
        n2, term, total, k, sign = n * n, x, x, 1, -1
        while True:
            term = _C.divide(term, n2)
            add = _C.divide(term, 2 * k + 1)
            if add < _TINY:
                return total
            total = _C.add(total, add) if sign > 0 else _C.subtract(total, add)
            sign, k = -sign, k + 1

    return _C.subtract(_C.multiply(16, arctan_inv(5)), _C.multiply(4, arctan_inv(239)))


_PI = _pi()
_HALF_PI = _C.divide(_PI, 2)


def _atan_pos(t: decimal.Decimal) -> decimal.Decimal:
    """atan of t >= 0: t > 1 by pi/2 - atan(1/t), three halvings, then the series."""
    if t > 1:
        return _C.subtract(_HALF_PI, _atan_pos(_C.divide(1, t)))
    for _ in range(3):  # atan t = 2 atan(t / (1 + sqrt(1 + t^2)))
        t = _C.divide(t, _C.add(1, _C.sqrt(_C.add(1, _C.multiply(t, t)))))
    t2, term, total, k = _C.multiply(t, t), t, t, 0
    while abs(term) > _TINY * max(t, _TINY):
        term = _C.multiply(term, -t2)
        k += 1
        total = _C.add(total, _C.divide(term, 2 * k + 1))
    return _C.multiply(8, total)


def _exact(y: float, x: float) -> float:
    """atan2(y, x) of finite nonzero binary32 values, correctly rounded to binary32."""
    dy, dx = decimal.Decimal(y), decimal.Decimal(x)
    a = _atan_pos(_C.divide(abs(dy), abs(dx)))
    if dx < 0:
        a = _C.subtract(_PI, a)
    if dy < 0:
        a = -a
    # one rounding to binary32: through the exact binary64 neighbours of the value
    lo = float(a)  # nearest binary64 of a 60-digit value; refine around binary32 midpoints below
    f = np.float32(lo)
    if np.isfinite(f):
        mids = []
        for g in (np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf))):
            mids.append(g)
        best = min(mids, key=lambda g: (abs(decimal.Decimal(float(g)) - a), int(np.float32(g).view(np.uint32)) & 1))
        return float(best)
    return float(f)


def atan2f(y, x) -> np.ndarray:
    """The correctly rounded binary32 ``atan2(y, x)`` over the broadcast operands."""
    y32, x32 = np.broadcast_arrays(np.asarray(y, dtype=np.float32), np.asarray(x, dtype=np.float32))
    with np.errstate(all="ignore"):
        r = np.arctan2(y32.astype(np.float64), x32.astype(np.float64))
        out = r.astype(np.float32)
        lo = np.nextafter(out, np.float32(-np.inf))
        hi = np.nextafter(out, np.float32(np.inf))
        mid_lo = (out.astype(np.float64) + lo.astype(np.float64)) * 0.5
        mid_hi = (out.astype(np.float64) + hi.astype(np.float64)) * 0.5
        band = np.abs(r) * _GUARD
        near = (np.abs(r - mid_lo) <= band) | (np.abs(r - mid_hi) <= band)
        near &= np.isfinite(y32) & np.isfinite(x32) & (y32 != 0) & (x32 != 0) & np.isfinite(r)
    for k in np.flatnonzero(near):
        out.flat[k] = _exact(float(y32.flat[k]), float(x32.flat[k]))
    return out


def atan2f_scalar(y: float, x: float) -> float:
    return float(atan2f(np.float32(y), np.float32(x)))
