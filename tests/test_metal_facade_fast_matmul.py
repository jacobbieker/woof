"""``matmul``/``@``/``dot`` of float arrays through the Metal facade run on the GPU in fast mode.

User decision 2026-12-18: in fast mode (the default) a float32/float64
product runs on the GPU as woof.da.fixed_order_gemm.bgemm (one thread per
output, a fused multiply-add per contracted index in index order) instead of
NumPy's BLAS on the host words, although the words differ.  The result must
stay close to NumPy's, be the same on every run (so ``WOOF_DETERMINISTIC=1``
keeps it) and upload no host words; exact mode and strict numerics keep
NumPy's words.
"""

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                                reason="needs mlx (Apple silicon)")

_RNG = np.random.default_rng(20261218)

#: (shape of a, shape of b): 2-D, batched, broadcast batches, 1-D operands
SHAPES = [((7, 5), (5, 3)), ((4, 6, 9), (4, 9, 6)), ((6, 9), (4, 9, 2)), ((3, 1, 4, 5), (2, 5, 4)),
          ((5,), (5, 3)), ((4, 5), (5,)), ((8,), (8,)), ((64, 320), (320, 320))]


@pytest.fixture
def cp(monkeypatch):
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    for name in ("GPUWM_WRF_EXACT", "GPUWM_NUMERICS", "WOOF_HEX_NUMERICS", "WOOF_METAL_F64_HOST",
                 "WOOF_DETERMINISTIC", "WOOF_PHYSICS_EXACT"):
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


def _rel(got, want, a, b):
    # the error bound of a dot product scales with sum |a_i b_i|, not with |result|
    scale = np.matmul(np.abs(a), np.abs(b))
    return float(np.max(np.abs(got - want) / np.where(scale > 0, scale, 1.0)))


@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-15), (np.float32, 1e-6)])
@pytest.mark.parametrize("sa,sb", SHAPES, ids=[f"{a}@{b}" for a, b in SHAPES])
def test_fast_matmul_on_gpu_close_to_numpy(cp, uploads, dtype, tol, sa, sb):
    a = _RNG.standard_normal(sa).astype(dtype)
    b = _RNG.standard_normal(sb).astype(dtype)
    da, db = cp.asarray(a), cp.asarray(b)
    want = np.matmul(a, b)
    for fn in (lambda: da @ db, lambda: cp.matmul(da, db)):
        del uploads[:]
        got = fn()
        assert not uploads, f"the fast route uploaded host words {uploads}"
        got = got.get()
        assert got.dtype == want.dtype and got.shape == want.shape
        assert _rel(got, want, a, b) <= tol * sa[-1]
    if len(sa) <= 2 and len(sb) <= 2:
        got = cp.dot(da, db).get()
        assert got.shape == np.dot(a, b).shape
        assert _rel(got, np.dot(a, b), a, b) <= tol * sa[-1]


def test_transposed_views_and_mixed_dtypes(cp):
    a = _RNG.standard_normal((9, 6))
    b = _RNG.standard_normal((9, 4)).astype(np.float32)
    got = (cp.asarray(a).T @ cp.asarray(b)).get()
    want = a.T @ b
    assert got.dtype == np.float64
    assert _rel(got, want, a.T, b.astype(np.float64)) <= 1e-15 * 9


def test_same_words_every_run_and_under_determinism(cp, monkeypatch):
    a = cp.asarray(_RNG.standard_normal((16, 40, 40)))
    b = cp.asarray(_RNG.standard_normal((16, 40, 40)))
    one = (a @ b).get()
    two = (a @ b).get()
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    three = (a @ b).get()
    assert one.tobytes() == two.tobytes() == three.tobytes()


def test_fixed_order_words(cp):
    """The fast route sums in index order: the 1 is lost against 1e16 before
    -1e16 cancels it."""
    a = np.array([[1e16, 1.0, -1e16]])
    b = np.array([[1.0], [1.0], [1.0]])
    # ((0 + 1e16) + 1) - 1e16 in index order: 1e16 + 1 rounds to 1e16, so 0
    assert (cp.asarray(a) @ cp.asarray(b)).get()[0, 0] == 0.0


@pytest.mark.parametrize("env", [("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict"),
                                 ("WOOF_HEX_NUMERICS", "strict"), ("WOOF_METAL_F64_HOST", "1"),
                                 ("WOOF_PHYSICS_EXACT", "1")])
def test_exact_and_strict_keep_numpy_words(cp, monkeypatch, env):
    monkeypatch.setenv(*env)
    a = _RNG.standard_normal((4, 30, 17))
    b = _RNG.standard_normal((4, 17, 11))
    for got in ((cp.asarray(a) @ cp.asarray(b)).get(), cp.matmul(cp.asarray(a), cp.asarray(b)).get()):
        assert got.tobytes() == np.matmul(a, b).tobytes()
    assert cp.dot(cp.asarray(a[0]), cp.asarray(b[0])).get().tobytes() == np.dot(a[0], b[0]).tobytes()


def test_refusals_keep_numpy(cp):
    with pytest.raises(ValueError):
        cp.asarray(np.ones((3, 4))) @ cp.asarray(np.ones((5, 2)))
    ints = (cp.asarray(np.arange(6).reshape(2, 3)) @ cp.asarray(np.arange(6).reshape(3, 2))).get()
    np.testing.assert_array_equal(ints, np.arange(6).reshape(2, 3) @ np.arange(6).reshape(3, 2))
    empty = (cp.asarray(np.ones((0, 4))) @ cp.asarray(np.ones((4, 2)))).get()
    assert empty.shape == (0, 2)
