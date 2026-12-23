"""Maths on integer and bool arrays has NumPy's result type and values on the
Metal facade: dividing, or taking the log, sine or mean of integers gives
floats (it once kept the operands' integer type, so 1/2 was 0 and log(3) 1)."""
import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                                reason="needs mlx (Apple silicon)")

KINDS = ["bool", "int8", "uint8", "int16", "int32", "uint32", "int64"]
UNARY = ["sqrt", "exp", "log", "log10", "log2", "log1p", "expm1", "sin", "cos", "tan", "arctan",
         "sinh", "cosh", "tanh", "fabs", "rint", "cbrt", "exp2", "deg2rad", "rad2deg"]
BINARY = ["divide", "true_divide", "arctan2", "hypot", "copysign", "logaddexp", "float_power"]
REDUCE = ["mean", "var", "std", "sum"]


def _same(got, want):
    import cupy as cp
    got, want = cp.asnumpy(got), np.asarray(want)
    assert got.dtype == want.dtype and got.shape == want.shape
    if want.dtype.kind in "biu":
        np.testing.assert_array_equal(got, want)
    else:
        np.testing.assert_allclose(got, want, rtol=8 * np.finfo(want.dtype).eps, atol=0)


@pytest.mark.parametrize("kind", KINDS)
def test_float_valued_maths_of_integers(kind):
    import cupy as cp
    a = np.array([1, 2, 3, 5, 7, 1]).astype(kind)
    for name in UNARY:
        _same(getattr(cp, name)(cp.asarray(a)), getattr(np, name)(a))
    for name in BINARY:
        for other in (np.array([3, 1, 2, 4, 3, 1]).astype(kind), np.array([3, 1, 2, 4, 3, 1], np.int32), 3):
            b = cp.asarray(other) if isinstance(other, np.ndarray) else other
            _same(getattr(cp, name)(cp.asarray(a), b), getattr(np, name)(a, other))
            _same(getattr(cp, name)(b, cp.asarray(a)), getattr(np, name)(other, a))
    _same(cp.asarray(a) / 300, a / 300)
    _same(2 / cp.asarray(a), 2 / a)


@pytest.mark.parametrize("kind", KINDS)
def test_reductions_of_integers(kind):
    import cupy as cp
    top = 1 if kind == "bool" else min(np.iinfo(kind).max, 2 ** 40)
    a = (np.full(12, top, np.int64) - np.arange(12) % (1 if kind == "bool" else 5)).astype(kind).reshape(3, 4)
    for name in REDUCE:
        for kw in ({}, {"axis": 1}, {"axis": 0, "keepdims": True}):
            _same(getattr(cp, name)(cp.asarray(a), **kw), getattr(np, name)(a, **kw))
    _same(cp.asarray(a).mean(), a.mean())


def test_the_type_an_integer_operation_keeps():
    """Operations whose NumPy result is an integer or a bool still give one."""
    import cupy as cp
    a, b = np.array([5, 7, 9], np.int32), np.array([2, 3, 4], np.int32)
    for name in ("add", "subtract", "multiply", "floor_divide", "remainder", "maximum", "power", "less"):
        _same(getattr(cp, name)(cp.asarray(a), cp.asarray(b)), getattr(np, name)(a, b))
    for name in ("negative", "abs", "square", "sign", "isfinite"):
        _same(getattr(cp, name)(cp.asarray(a)), getattr(np, name)(a))


def test_in_place_maths_that_would_truncate_is_refused():
    """``integers /= 2`` raises, as on CUDA; what fits the array still works."""
    import cupy as cp
    a = cp.asarray(np.array([5, 7, 9], np.int32))
    with pytest.raises(TypeError):
        a /= 2
    with pytest.raises(TypeError):
        a *= 0.5
    a += 2
    a *= cp.asarray(np.array([1, 2, 3], np.int32))
    _same(a, np.array([7, 18, 33], np.int32))
    f = cp.asarray(np.array([1.0, 2.0], np.float32))
    f /= cp.asarray(np.array([2, 4], np.int32))
    _same(f, np.array([0.5, 0.5], np.float32))
