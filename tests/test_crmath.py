"""woof.core.crmath's 28-digit first evaluation keeps the 80-digit words.

Every function is compared with its 80-digit evaluation (the words before the
first evaluation existed) over random arguments across the ranges the WRFDA
ports use, plus exact and edge cases.
"""

from __future__ import annotations

import decimal
import math
import random

import pytest

from woof.core import crmath as c

C, D = c._C, decimal.Decimal

SLOW = {
    "log": lambda x: float(C.ln(D(x))),
    "log10": lambda x: float(C.log10(D(x))),
    "exp": lambda x: float(C.exp(D(x))),
    "pow_": lambda x, y: float(C.exp(C.multiply(D(y), C.ln(D(x))))),
    "sin_cos": lambda x: (x if x == 0.0 else float(c._sin_cos(x)[0]), float(c._sin_cos(x)[1])),
}


def _args(name, rng, n):
    if name in ("log", "log10"):
        return ([(10 ** rng.uniform(-300, 300),) for _ in range(n)] + [(1 + rng.uniform(-1e-6, 1e-6),) for _ in range(n)]
                + [(rng.uniform(0.5, 2000),) for _ in range(n)] + [(1.0,), (10.0,), (1e-300,), (5e-324,), (2.0,)])
    if name == "exp":
        return ([(rng.uniform(-745, 709),) for _ in range(n)] + [(rng.uniform(-1e-8, 1e-8),) for _ in range(n)]
                + [(rng.uniform(-30, 30),) for _ in range(n)] + [(0.0,), (-0.0,), (1.0,), (709.78,), (-745.2,)])
    if name == "pow_":
        ys = (0.2857142857142857, 0.19, 0.2, 1.0 / 3.0, 2.5, -1.7, 0.5, 2.0)
        return ([(rng.uniform(0.01, 3000), rng.choice(ys)) for _ in range(n)]
                + [(float(rng.randint(1, 100)), rng.choice(ys)) for _ in range(n)]
                + [(4.0, 0.5), (2.0, 2.0), (1.0, 0.3), (1e300, 2.0), (1e-300, 2.0)])
    return ([(rng.uniform(-math.pi, math.pi),) for _ in range(n)] + [(rng.uniform(-50, 50),) for _ in range(n)]
            + [(rng.uniform(-1e-9, 1e-9),) for _ in range(n)]
            + [(0.0,), (-0.0,), (math.pi,), (-math.pi,), (math.pi / 2,), (1e-300,)])


@pytest.mark.parametrize("name", sorted(SLOW))
def test_first_evaluation_keeps_the_80_digit_words(name):
    rng = random.Random(7)
    fast = getattr(c, name)
    for a in _args(name, rng, 1500):
        assert repr(fast(*a)) == repr(SLOW[name](*a)), (name, a)


def test_settle_refuses_a_value_on_a_rounding_boundary():
    # the midpoint of 1 and its successor: both neighbours are within any error bound
    mid = C.add(D(1), C.divide(D(2) ** -52, 2))
    assert c._settle(mid, D("1e-25")) is None
    assert c._settle(D(1), D("1e-25")) == 1.0


@pytest.mark.parametrize("x", [1e15, 3.7e15, 1e30, 5.286e32, -2.05e34, 4.61e67])
def test_large_sine_arguments_keep_the_80_digit_words(x):
    # past 1e15 the 28-digit reduction is refused; the 80-digit path answers
    s, co = c.sin_cos(x)
    assert (repr(s), repr(co)) == tuple(map(repr, SLOW["sin_cos"](x)))
    assert (repr(c.sin(x)), repr(c.cos(x))) == (repr(s), repr(co))
