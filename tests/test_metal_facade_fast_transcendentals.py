"""Binary64 transcendentals through the Metal facade run on the GPU in fast mode.

User decision 2026-12-18: in fast mode (the default) ``exp``, ``log``,
``sin``, ``cos``, ``arcsin``, ... of binary64 run as translated kernels with
woof's binary64 libm (woof/backend/translate/vendor_libm64.cuh) instead of
NumPy's on the host words, although a last-bit word can differ.  The fast
route must stay within a few units in the last place of NumPy's, give the
same words on every run (so ``WOOF_DETERMINISTIC=1`` keeps it), and upload no
host words; exact mode and strict numerics keep NumPy's words.
"""

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                                reason="needs mlx (Apple silicon)")

_RNG = np.random.default_rng(20261218)
_N = 4096
#: (op, operands, max ulps from NumPy's).  vendor_libm64's exp, log, log10,
#: sin, atan and pow are correctly rounded (at most NumPy's own error away);
#: the Rust libm transcriptions are within 1 ulp of the true value.
CASES = [
    ("exp", (_RNG.uniform(-700.0, 700.0, _N),), 2),
    ("log", (np.exp(_RNG.uniform(-690.0, 690.0, _N)),), 2),
    ("log10", (np.exp(_RNG.uniform(-690.0, 690.0, _N)),), 2),
    ("log2", (np.exp(_RNG.uniform(-690.0, 690.0, _N)),), 2),
    ("log1p", (_RNG.uniform(-0.9, 10.0, _N),), 2),
    ("expm1", (_RNG.uniform(-5.0, 5.0, _N),), 2),
    ("sin", (_RNG.uniform(-10.0, 10.0, _N),), 2),
    ("cos", (_RNG.uniform(-10.0, 10.0, _N),), 2),
    ("tan", (_RNG.uniform(-1.5, 1.5, _N),), 2),
    ("arcsin", (_RNG.uniform(-1.0, 1.0, _N),), 2),
    ("arccos", (_RNG.uniform(-1.0, 1.0, _N),), 2),
    ("arctan", (_RNG.uniform(-50.0, 50.0, _N),), 2),
    ("sinh", (_RNG.uniform(-20.0, 20.0, _N),), 2),
    ("cosh", (_RNG.uniform(-20.0, 20.0, _N),), 2),
    ("tanh", (_RNG.uniform(-20.0, 20.0, _N),), 2),
    ("arctan2", (_RNG.uniform(-5.0, 5.0, _N), _RNG.uniform(-5.0, 5.0, _N)), 2),
    ("hypot", (_RNG.uniform(-5.0, 5.0, _N), _RNG.uniform(-5.0, 5.0, _N)), 2),
    ("power", (_RNG.uniform(0.0, 100.0, _N), 1.7), 2),
]


@pytest.fixture
def cp(monkeypatch):
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    for name in ("GPUWM_WRF_EXACT", "GPUWM_NUMERICS", "WOOF_HEX_NUMERICS", "WOOF_METAL_F64_HOST", "WOOF_PHYSICS_EXACT"):
        monkeypatch.delenv(name, raising=False)
    import cupy
    return cupy


@pytest.fixture
def uploads(monkeypatch):
    from woof.backend.facade import _ops
    calls = []
    real = _ops.from_host

    def counted(h):
        calls.append(np.asarray(h).shape)
        return real(h)
    monkeypatch.setattr(_ops, "from_host", counted)
    return calls


def _ulps(a, b):
    def ordered(x):
        i = x.view(np.int64)
        return np.where(i < 0, np.int64(-2 ** 63) - i, i)
    return np.abs(ordered(a) - ordered(b))


def _run(cp, op, args):
    dev = [cp.asarray(x) if isinstance(x, np.ndarray) else x for x in args]
    return getattr(cp, op)(*dev)


@pytest.mark.parametrize("op,args,bound", CASES, ids=[c[0] for c in CASES])
def test_fast_route_on_gpu_within_ulps(cp, uploads, op, args, bound):
    dev = [cp.asarray(x) if isinstance(x, np.ndarray) else x for x in args]
    del uploads[:]
    got = getattr(cp, op)(*dev).get()
    assert not uploads, f"{op}: the fast route uploaded host words {uploads}"
    want = getattr(np, op)(*args)
    assert got.dtype == np.float64
    fin = np.isfinite(want)
    np.testing.assert_array_equal(np.isfinite(got), fin)
    assert _ulps(got[fin], want[fin]).max() <= bound


@pytest.mark.parametrize("op,args,bound", CASES[:6], ids=[c[0] for c in CASES[:6]])
def test_fast_route_same_words_every_run_and_deterministic(cp, monkeypatch, op, args, bound):
    a = _run(cp, op, args).get()
    b = _run(cp, op, args).get()
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    c = _run(cp, op, args).get()
    assert a.view(np.uint64).tolist() == b.view(np.uint64).tolist() == c.view(np.uint64).tolist()


@pytest.mark.parametrize("env", [("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict"),
                                 ("WOOF_HEX_NUMERICS", "strict"), ("WOOF_METAL_F64_HOST", "1"),
                                 ("WOOF_PHYSICS_EXACT", "1")])
@pytest.mark.parametrize("op,args,bound", CASES, ids=[c[0] for c in CASES])
def test_exact_and_strict_keep_numpy_words(cp, monkeypatch, env, op, args, bound):
    monkeypatch.setenv(*env)
    got = _run(cp, op, args).get()
    want = getattr(np, op)(*args)
    np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))


def test_special_values_follow_ieee(cp):
    x = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-310, -1e-310, 710.0, -746.0])
    with np.errstate(all="ignore"):
        for op in ("exp", "sin", "cos", "tanh", "arctan"):
            got, want = getattr(cp, op)(cp.asarray(x)).get(), getattr(np, op)(x)
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
            ok = ~np.isnan(want)
            assert _ulps(got[ok], want[ok]).max() <= 1, op


def test_float32_operands_promote_exactly(cp):
    x = _RNG.uniform(-10.0, 10.0, _N).astype(np.float32)
    got = cp.exp(cp.asarray(x).astype(cp.float64)).get()
    assert _ulps(got, np.exp(x.astype(np.float64))).max() <= 2
