"""Array versions of :mod:`woof.core.crmath`'s ``sin_cos``, ``tan`` and ``pow_``, the same words.

:mod:`woof.core.crmath` rounds a :mod:`decimal` evaluation at 80 digits once
to binary64, which costs tens of microseconds per call; WRFDA's ``llxy`` on
every pixel of an imager scene made that the largest part of a radiance
analysis (2.6 million calls, about nine minutes).  Here each function is
evaluated in double-double arithmetic (about 104 bits) over the whole array
with a bound ``E`` on its error, and Ziv's test keeps a result only where
every value within ``E`` of the double-double rounds to the same binary64:
there the result is the correctly rounded value, which is also crmath's.
Every other element (a value within ``E`` of a rounding boundary, about one
in 2**27, and the arguments outside the evaluated range: zero, non-finite,
``|x| > 3`` for sine and cosine, a non-positive base) is computed by
:mod:`woof.core.crmath` itself.  ``E`` is a deliberately loose bound (2**-80
relative for ``pow_``, 2**-90 times the series' magnitude for the
trigonometric functions, against double-double's 2**-104 per operation), so
the test costs almost nothing in fallbacks.  ``tests/test_crmath_vec.py``
compares the words with crmath's.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from . import crmath

__all__ = ["sin_cos", "tan", "pow_"]

_SPLIT = 134217729.0  # 2**27 + 1, Dekker's splitter


def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _fast_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def _split(a):
    t = _SPLIT * a
    hi = t - (t - a)
    return hi, a - hi


def _two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _add(ah, al, bh, bl):
    s, e = _two_sum(ah, bh)
    t, f = _two_sum(al, bl)
    s, e = _fast_two_sum(s, e + t)
    return _fast_two_sum(s, e + f)


def _mul(ah, al, bh, bl):
    p, e = _two_prod(ah, bh)
    return _fast_two_sum(p, e + (ah * bl + al * bh))


def _mul_d(ah, al, b):
    p, e = _two_prod(ah, b)
    return _fast_two_sum(p, e + al * b)


def _div(ah, al, bh, bl):
    q1 = ah / bh
    ph, pl = _mul_d(bh, bl, q1)
    rh, rl = _add(ah, al, -ph, -pl)
    q2 = rh / bh
    ph, pl = _mul_d(bh, bl, q2)
    rh, rl = _add(rh, rl, -ph, -pl)
    q3 = rh / bh
    q1, q2 = _fast_two_sum(q1, q2)
    return _add(q1, q2, q3, np.zeros_like(q3))


def _dd(q: Fraction) -> tuple[float, float]:
    hi = float(q)
    return hi, float(q - Fraction(hi))


#: 1/((2k)(2k+1)) and 1/((2k-1)(2k)) for the sine and cosine series, 1/k for exp's.
_SIN_R = [_dd(Fraction(1, (2 * k) * (2 * k + 1))) for k in range(1, 26)]
_COS_R = [_dd(Fraction(1, (2 * k - 1) * (2 * k))) for k in range(1, 26)]
_EXP_R = [_dd(Fraction(1, k)) for k in range(1, 16)]
#: ln 2 in three parts; the first has 32 significant bits, so k * part is exact for |k| < 2**20.
_LN2 = Fraction(
    "0.693147180559945309417232121458176568075500134360255254120680009493393621969694715605863326996418687542")
_L1 = float(np.ldexp(np.floor(np.ldexp(float(_LN2), 31)), -31))
_L2 = float(_LN2 - Fraction(_L1))
_L3 = float(_LN2 - Fraction(_L1) - Fraction(_L2))
_LN2_F = float(_LN2)
_SIN_COS_MAX = 3.0


def _ok(h, l, err):
    """Where every value in ``[h + l - err, h + l + err]`` rounds to ``h`` (``h = fl(h + l)``)."""
    with np.errstate(all="ignore"):
        up = np.nextafter(h, np.inf) - h
        dn = h - np.nextafter(h, -np.inf)
        # 2 err: covers the roundings of these two sums (err is at least 2**-98 of |h|, they 2**-106)
        good = (l + 2.0 * err < 0.5 * up) & (2.0 * err - l < 0.5 * dn)
    return good & np.isfinite(h) & (np.abs(h) >= np.finfo(np.float64).tiny) & np.isfinite(err)


def _terms(xmax: float) -> int:
    """Series terms for ``|x| <= xmax``: the first omitted, ``xmax^(2n+1)/(2n+1)!``, is below 2**-115."""
    term, n = xmax, 0
    while n < len(_SIN_R) and term >= 2.0 ** -115:
        n += 1
        term = term * xmax * xmax / ((2 * n) * (2 * n + 1))
    return max(n, 1) if n < len(_SIN_R) else len(_SIN_R)


def _series_sin_cos(x):
    """sin(x) and cos(x) of ``|x| <= 3`` in double-double, with absolute error bounds."""
    zero = np.zeros_like(x)
    x2h, x2l = _two_prod(x, x)
    sh, sl = np.ones_like(x), zero.copy()
    ch, cl = np.ones_like(x), zero.copy()
    nterms = _terms(float(np.abs(x).max())) if x.size else 1
    for k in range(nterms, 0, -1):   # Horner: s = 1 - x^2 r_k s, innermost term first
        th, tl = _mul(x2h, x2l, sh, sl)
        th, tl = _mul(th, tl, *_SIN_R[k - 1])
        sh, sl = _add(np.ones_like(x), zero, -th, -tl)
        th, tl = _mul(x2h, x2l, ch, cl)
        th, tl = _mul(th, tl, *_COS_R[k - 1])
        ch, cl = _add(np.ones_like(x), zero, -th, -tl)
    sh, sl = _mul_d(sh, sl, x)
    # every partial sum is below cosh-like growth e^|x|; 2**-90 per unit of it is far above
    # the series' truncation (3^51/51! < 2**-115) and the ~150 roundings of 2**-104 each.
    scale = np.exp(np.abs(x)) * 2.0 ** -90
    return (sh, sl, scale * np.abs(x)), (ch, cl, scale)


def _fill(out, need, fn, x):
    for k in np.flatnonzero(need).tolist():
        out[k] = fn(float(x[k]))


_CHUNK = 32768   # elements per pass: the double-double temporaries stay in cache


def _chunked(fn, x, nout=1):
    if x.size <= _CHUNK:
        return fn(x)
    parts = [fn(x[i:i + _CHUNK]) for i in range(0, x.size, _CHUNK)]
    if nout == 1:
        return np.concatenate(parts)
    return tuple(np.concatenate([p[j] for p in parts]) for j in range(nout))


def sin_cos(x):
    """``crmath.sin_cos`` of every element: two float64 arrays."""
    x = np.asarray(x, dtype=np.float64)
    s, c = _chunked(_sin_cos, x.ravel(), 2)
    return s.reshape(x.shape), c.reshape(x.shape)


def _sin_cos(x):
    shape = x.shape
    fast = np.isfinite(x) & (x != 0.0) & (np.abs(x) <= _SIN_COS_MAX)
    xf = np.where(fast, x, 1.0)
    (sh, sl, se), (ch, cl, ce) = _series_sin_cos(xf)
    sh, sl = _fast_two_sum(sh, sl)
    ch, cl = _fast_two_sum(ch, cl)
    s_ok = fast & _ok(sh, sl, se)
    c_ok = fast & _ok(ch, cl, ce)
    s, c = np.where(s_ok, sh, np.nan), np.where(c_ok, ch, np.nan)
    _fill(s, ~s_ok, crmath.sin, x)
    _fill(c, ~c_ok, crmath.cos, x)
    return s.reshape(shape), c.reshape(shape)


def tan(x):
    """``crmath.tan`` of every element."""
    x = np.asarray(x, dtype=np.float64)
    return _chunked(_tan, x.ravel()).reshape(x.shape)


def _tan(x):
    shape = x.shape
    fast = np.isfinite(x) & (x != 0.0) & (np.abs(x) <= _SIN_COS_MAX)
    xf = np.where(fast, x, 1.0)
    (sh, sl, se), (ch, cl, ce) = _series_sin_cos(xf)
    with np.errstate(all="ignore"):
        th, tl = _div(sh, sl, ch, cl)
        th, tl = _fast_two_sum(th, tl)
        # relative errors of s and c add; the division's own is below 2**-100
        rel = se / np.abs(sh) + ce / np.abs(ch) + 2.0 ** -98
        err = np.abs(th) * rel
    ok = fast & (np.abs(ch) > 2.0 ** 20 * ce) & (np.abs(sh) > 2.0 ** 20 * se) & _ok(th, tl, err)
    t = np.where(ok, th, np.nan)
    _fill(t, ~ok, crmath.tan, x)
    return t.reshape(shape)


def _exp_dd(zh, zl):
    """e^z in double-double for ``|z| < 700``, relative error below 2**-95."""
    k = np.rint(zh / _LN2_F)
    rh, rl = _add(zh, zl, -k * _L1, np.zeros_like(zh))       # k * _L1 is exact
    ph, pl = _two_prod(k, _L2)
    rh, rl = _add(rh, rl, -ph, -pl)
    rh, rl = _add(rh, rl, -k * _L3, np.zeros_like(zh))
    rh, rl = rh * (1.0 / 256.0), rl * (1.0 / 256.0)         # |r| < 0.35 / 256
    one, zero = np.ones_like(zh), np.zeros_like(zh)
    eh, el = one.copy(), zero.copy()
    for j in range(len(_EXP_R), 0, -1):                       # 1 + r/j (1 + r/(j+1) (...))
        th, tl = _mul(rh, rl, eh, el)
        th, tl = _mul(th, tl, *_EXP_R[j - 1])
        eh, el = _add(one, zero, th, tl)
    for _ in range(8):
        eh, el = _mul(eh, el, eh, el)
    ki = k.astype(np.int64)
    return np.ldexp(eh, ki), np.ldexp(el, ki)


def pow_(x, y: float):
    """``crmath.pow_(x, y)`` of every element of ``x`` for one exponent ``y``."""
    x = np.asarray(x, dtype=np.float64)
    y = float(y)
    return _chunked(lambda v: _pow(v, y), x.ravel()).reshape(x.shape)


def _pow(x, y):
    shape = x.shape
    if y == 0.0 or not np.isfinite(y):
        out = np.empty_like(x)
        _fill(out, np.ones(x.shape, bool), lambda v: crmath.pow_(v, y), x)
        return out.reshape(shape)
    fast = np.isfinite(x) & (x > 0.0) & (x >= 2.0 ** -500) & (x <= 2.0 ** 500)
    xf = np.where(fast, x, 1.0)
    with np.errstate(all="ignore"):
        # ln x: one Newton step from the platform's log, in double-double
        y0 = np.log(xf)
        eh, el = _exp_dd(-y0, np.zeros_like(y0))
        th, tl = _mul_d(eh, el, xf)
        dh, dl = _add(th, tl, -np.ones_like(xf), np.zeros_like(xf))   # delta = x e^-y0 - 1, ~2**-50
        d2 = 0.5 * dh * dh
        lh, ll = _add(y0, np.zeros_like(y0), dh, dl - d2)
        zh, zl = _mul_d(lh, ll, y)
        ok_range = np.abs(zh) < 700.0
        zh = np.where(ok_range, zh, 0.0)
        zl = np.where(ok_range, zl, 0.0)
        ph, pl = _exp_dd(zh, zl)
        ph, pl = _fast_two_sum(ph, pl)
        # ln's absolute error (2**-90, from exp's 2**-95 and the dropped delta^3) times |y|,
        # plus exp's own: 2**-80 relative leaves a wide margin
        err = np.abs(ph) * (2.0 ** -80 * (1.0 + abs(y)))
    ok = fast & ok_range & _ok(ph, pl, err)
    out = np.where(ok, ph, np.nan)
    _fill(out, ~ok, lambda v: crmath.pow_(v, y), x)
    return out.reshape(shape)
