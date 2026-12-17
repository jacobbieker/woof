"""Correctly rounded binary64 transcendentals for the WRFDA host-side ports.

WRFDA's observation preprocessing (map projection, wind rotation, the
saturation humidity behind ``q`` from ``rh``) calls ``sin``, ``cos``, ``tan``,
``exp``, ``log10`` and real ``**``. On a glibc host :mod:`math` gives the
oracle's own words. Apple's libm and the UCRT disagree with glibc by an ulp
or two on about a fifth of the tutorial's observation positions, and an ulp
in ``dx`` reaches the binary32 production tier's rounding. That would break
the CUDA/Metal identity, because the two backends' hosts would preprocess
differently.

These functions evaluate in :mod:`decimal` at 80 significant digits (about
265 bits) and round once to binary64, so the result belongs to the algorithm
and not to the host. :mod:`woof.core.correctly_rounded_libm` makes the same
argument for ``exp`` and ``log``. glibc's result is the correctly rounded one
on all but a few of the tutorial's arguments; ``tests/test_var_obs_wrfda.py``
records those.

They are scalar, host-side and slow (tens of microseconds per call). Use them
for per-observation preprocessing, never in a kernel or a per-gridpoint loop.

Each function first evaluates at 28 digits (about three times faster) and
keeps that result only where every value within a bound on its error rounds
to the same binary64 (Ziv's test); there the 80-digit evaluation rounds to
that binary64 too, so the words are the same.  ``decimal``'s ``exp``, ``ln``
and ``log10`` are correctly rounded at the context's precision; the series
and products have their own bounds below.  Elsewhere (a value near a rounding
boundary, a sine near zero) the 80-digit evaluation runs as before.
"""

from __future__ import annotations

import decimal
import math

__all__ = ["sin", "cos", "sin_cos", "tan", "exp", "log", "log10", "pow_", "sqrt"]

_C = decimal.Context(prec=80, rounding=decimal.ROUND_HALF_EVEN, Emax=999999, Emin=-999999)
_TINY = decimal.Decimal("1e-85")


def _pi() -> decimal.Decimal:
    # Machin's formula at the working precision.
    def arctan_inv(n: int) -> decimal.Decimal:
        x = _C.divide(1, n)
        n2 = n * n
        term, total, k, sign = x, x, 1, -1
        while True:
            term = _C.divide(term, n2)
            add = _C.divide(term, 2 * k + 1)
            if add < _TINY:
                return total
            total = _C.add(total, add) if sign > 0 else _C.subtract(total, add)
            sign, k = -sign, k + 1

    return _C.subtract(_C.multiply(16, arctan_inv(5)), _C.multiply(4, arctan_inv(239)))


_PI = _pi()
_TWO_PI = _C.multiply(2, _PI)


#: the first, 28-digit evaluation (module docstring)
_F = decimal.Context(prec=28, rounding=decimal.ROUND_HALF_EVEN, Emax=999999, Emin=-999999)
_F_TINY = decimal.Decimal("1e-36")
#: relative bound for a correctly rounded 28-digit result (half an ulp is at most 5e-28), with room
_F_REL = decimal.Decimal("1e-25")


def _settle(r: decimal.Decimal, err: decimal.Decimal):
    """``float(r)`` when every value within ``err`` of ``r`` rounds to it, else ``None``."""
    f = float(r)
    if float(_C.subtract(r, err)) == f == float(_C.add(r, err)):
        return f
    return None


def _sin_cos(x: float, ctx: decimal.Context = _C,
             tiny: decimal.Decimal = _TINY) -> tuple[decimal.Decimal, decimal.Decimal]:
    r = decimal.Decimal(x)
    if not -_PI < r <= _PI:
        # The arguments here are a few radians at most; 80 digits of pi
        # leave far more than 53 bits after this subtraction.
        r = ctx.subtract(r, ctx.multiply(ctx.to_integral_value(ctx.divide(r, _TWO_PI)), _TWO_PI))
    r2 = ctx.multiply(r, r)
    s = term = r
    k = 1
    while abs(term) >= tiny:
        term = ctx.divide(ctx.multiply(-term, r2), (2 * k) * (2 * k + 1))
        s = ctx.add(s, term)
        k += 1
    c = term = decimal.Decimal(1)
    k = 1
    while abs(term) >= tiny:
        term = ctx.divide(ctx.multiply(-term, r2), (2 * k - 1) * (2 * k))
        c = ctx.add(c, term)
        k += 1
    return s, c


def _sin_cos_fast(x: float):
    """:func:`sin_cos`'s words from the 28-digit series, or ``None`` where they are not settled.

    Absolute error: the reduction's ``|n 2 pi|`` and the series' terms (their
    magnitudes sum to ``cosh(pi) < 12``, ~50 roundings of at most ``1e-27``
    relative each, the truncation under ``1e-36``) stay far below ``1e-22 (1 + |x|)``."""
    if not math.isfinite(x) or abs(x) > 1e15:
        # beyond this the 28-digit quotient x / 2 pi has too few fractional digits to reduce by
        return None
    s, c = _sin_cos(x, _F, _F_TINY)
    err = _C.multiply(decimal.Decimal("1e-22"), 1 + abs(decimal.Decimal(x)))
    fs, fc = _settle(s, err), _settle(c, err)
    if fs is None or fc is None:
        return None
    return fs, fc


def sin(x: float) -> float:
    if x == 0.0:
        return x
    sc = _sin_cos_fast(x)
    return sc[0] if sc is not None else float(_sin_cos(x)[0])


def cos(x: float) -> float:
    sc = _sin_cos_fast(x)
    return sc[1] if sc is not None else float(_sin_cos(x)[1])


def sin_cos(x: float) -> tuple[float, float]:
    """``(sin(x), cos(x))``, the words of :func:`sin` and :func:`cos`, from one series."""
    sc = _sin_cos_fast(x)
    if sc is not None:
        return (x if x == 0.0 else sc[0]), sc[1]
    s, c = _sin_cos(x)
    return (x if x == 0.0 else float(s)), float(c)


def tan(x: float) -> float:
    if x == 0.0:
        return x
    s, c = _sin_cos(x)
    return float(_C.divide(s, c))


def exp(x: float) -> float:
    if math.isfinite(x):
        r = _F.exp(decimal.Decimal(x))
        f = _settle(r, _C.multiply(abs(r), _F_REL))
        if f is not None:
            return f
    return float(_C.exp(decimal.Decimal(x)))


def log(x: float) -> float:
    if not x > 0.0:
        raise ValueError(f"log of {x!r}")
    if math.isfinite(x):
        r = _F.ln(decimal.Decimal(x))
        f = _settle(r, _C.multiply(abs(r), _F_REL))
        if f is not None:
            return f
    return float(_C.ln(decimal.Decimal(x)))


def log10(x: float) -> float:
    if not x > 0.0:
        raise ValueError(f"log10 of {x!r}")
    if math.isfinite(x):
        r = _F.log10(decimal.Decimal(x))
        f = _settle(r, _C.multiply(abs(r), _F_REL))
        if f is not None:
            return f
    return float(_C.log10(decimal.Decimal(x)))


def pow_(x: float, y: float) -> float:
    """Fortran ``x ** y`` with a real exponent, for ``x >= 0``."""
    if x == 0.0:
        # A report at the pole reaches ``tan(0) ** cone``; Fortran gives 0
        # and WRFDA then drops the report as outside the domain.
        return 1.0 if y == 0.0 else (0.0 if y > 0.0 else math.inf)
    if not x > 0.0:
        raise ValueError(f"pow of {x!r}")
    if y == 0.0:
        return 1.0
    if math.isfinite(x) and math.isfinite(y):
        # ln's and the product's relative errors (each under 1e-27) make an absolute error of
        # about |z| 2e-27 in z, so exp's result is within (|z| + 1) 1e-25 relative
        z = _F.multiply(decimal.Decimal(y), _F.ln(decimal.Decimal(x)))
        r = _F.exp(z)
        f = _settle(r, _C.multiply(_C.multiply(abs(r), _F_REL), abs(z) + 1))
        if f is not None:
            return f
    return float(_C.exp(_C.multiply(decimal.Decimal(y), _C.ln(decimal.Decimal(x)))))


def sqrt(x: float) -> float:
    # IEEE sqrt is correctly rounded on every host.
    return math.sqrt(x)
