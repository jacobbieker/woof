"""Default-kind ``argsort``/``sort`` of floats through the Metal facade run on the GPU in fast mode.

User decision 2026-12-18: in fast mode (the default) a default-kind
(quicksort) ``argsort``/``sort`` of binary32/binary64 runs as the GPU's stable
order (woof.backend.facade._indexglue) instead of NumPy's on the host words.
Where keys tie (equal values, -0 against +0, NaNs) the stable order keeps the
index order and NumPy's quicksort may not, so an index (and the sign of a
zero, a NaN payload) can differ; the sorted values compare equal to NumPy's.
It is the same on every run (``WOOF_DETERMINISTIC=1`` keeps it); exact mode
and strict numerics keep NumPy's route.
"""

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                                reason="needs mlx (Apple silicon)")

_RNG = np.random.default_rng(20261218)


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


def _data(dtype, shape):
    x = _RNG.standard_normal(shape).astype(dtype)
    flat = x.reshape(-1)
    flat[::7] = np.round(flat[::7])          # ties
    flat[::11] = 0.0
    flat[1::13] = -0.0
    flat[2::17] = np.nan
    flat[3::19] = np.inf
    return x


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("shape,axis", [((5000,), -1), ((40, 300), 1), ((40, 300), 0), ((6, 7, 8), 1),
                                        ((40, 300), None)])
@pytest.mark.parametrize("kind", [None, "quicksort", "heapsort"])
def test_default_kind_is_the_stable_order_on_gpu(cp, uploads, dtype, shape, axis, kind):
    x = _data(dtype, shape)
    d = cp.asarray(x)
    del uploads[:]
    order = cp.argsort(d, axis=axis, kind=kind)
    srt = cp.sort(d, axis=axis, kind=kind)
    assert not uploads, f"the fast route uploaded host words {uploads}"
    order, srt = order.get(), srt.get()
    np.testing.assert_array_equal(order, np.argsort(x, axis=axis, kind="stable"))
    want = np.sort(x, axis=axis)
    assert srt.dtype == want.dtype and srt.shape == want.shape
    np.testing.assert_array_equal(srt, want)      # equal values (-0 == +0, NaN == NaN)


def test_same_order_every_run_and_under_determinism(cp, monkeypatch):
    d = cp.asarray(_data(np.float64, (20000,)))
    one, two = cp.argsort(d).get(), cp.argsort(d).get()
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    three = cp.argsort(d).get()
    assert one.tobytes() == two.tobytes() == three.tobytes()


@pytest.mark.parametrize("env", [("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict"),
                                 ("WOOF_HEX_NUMERICS", "strict"), ("WOOF_METAL_F64_HOST", "1"),
                                 ("WOOF_PHYSICS_EXACT", "1")])
def test_exact_and_strict_keep_numpy(cp, monkeypatch, env):
    monkeypatch.setenv(*env)
    x = _data(np.float64, (3000,))
    d = cp.asarray(x)
    np.testing.assert_array_equal(cp.argsort(d).get(), np.argsort(x))
    # NumPy's default sort is not byte-stable for ties across calls (a -0 and a +0,
    # NaN payloads: np.sort(x) twice on one array gives different bytes), so the
    # exact route is held to NumPy's values (equal zeros, NaNs in place).
    np.testing.assert_array_equal(cp.sort(d).get(), np.sort(x))


def test_numpy_default_sort_is_not_byte_stable_for_ties():
    """Why the exact-mode sort test compares values, not bytes."""
    x = _data(np.float64, (3000,))
    assert len({np.sort(x).tobytes() for _ in range(20)}) > 1


def test_integer_default_kind_keeps_host_order(cp):
    x = _RNG.integers(0, 5, 2000)
    np.testing.assert_array_equal(cp.argsort(cp.asarray(x)).get(), np.argsort(x))
