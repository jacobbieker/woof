"""cupy.random, divmod, argwhere and angle on the MLX facade.

They raised BackendUnsupported (the global ideal start's random field, the
structured-grid wave backend's divmod, the vortex CLI's argwhere).  The
facade computes them on the host and uploads the result; CuPy's own values
are the reference where they are deterministic.
"""

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                                reason="needs mlx (Apple silicon)")


@pytest.fixture
def cp():
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    import cupy
    return cupy


def test_shape_ndim_and_size_take_what_is_not_an_array(cp):
    """CuPy's do.  A start from a source without a skin temperature asks the shape of None (woof/ingest/real.py) and stopped."""
    on_card = cp.zeros((2, 3), dtype=cp.float32)
    for value, shape in ((None, ()), (1.5, ()), ([[1, 2, 3]], (1, 3)), (on_card, (2, 3))):
        assert (cp.shape(value), cp.ndim(value), cp.size(value)) == (shape, len(shape), int(np.prod(shape)))


def test_divmod_argwhere_and_angle_match_numpy(cp):
    a = np.arange(-7, 13, dtype=np.int32)
    q, r = cp.divmod(cp.asarray(a), 4)
    nq, nr = np.divmod(a, 4)
    assert cp.asnumpy(q).tolist() == nq.tolist() and cp.asnumpy(r).tolist() == nr.tolist()
    m = (a.reshape(4, 5) % 3) == 0
    assert cp.asnumpy(cp.argwhere(cp.asarray(m))).tolist() == np.argwhere(m).tolist()
    z = np.array([1 + 1j, -1 + 0j, 0 - 2j], dtype=np.complex64)
    assert np.allclose(cp.asnumpy(cp.angle(cp.asarray(z))), np.angle(z))


def test_random_draws_have_the_shape_dtype_and_range_asked_for(cp):
    x = cp.random.random((3, 4, 5), dtype=cp.float32)
    assert x.shape == (3, 4, 5) and x.dtype == np.float32
    host = cp.asnumpy(x)
    assert host.min() >= 0.0 and host.max() < 1.0 and np.unique(host).size > 50
    a = cp.asnumpy(cp.random.RandomState(7).random_sample(16))
    b = cp.asnumpy(cp.random.RandomState(7).random_sample(16))
    assert a.tobytes() == b.tobytes() and a.dtype == np.float64
    n = cp.asnumpy(cp.random.standard_normal((2000,), dtype=cp.float32))
    assert abs(float(n.mean())) < 0.1 and 0.9 < float(n.std()) < 1.1


def test_sparse_csr_products_match_scipy(cp):
    import scipy.sparse as sp
    from cupyx.scipy.sparse import csr_matrix
    rng = np.random.default_rng(2)
    dense = rng.random((6, 9)) * (rng.random((6, 9)) > 0.6)
    ref = sp.csr_matrix(dense)
    built = csr_matrix(cp.asarray(dense))
    x = rng.random((9, 4))
    assert np.allclose(cp.asnumpy(built @ cp.asarray(x)), ref @ x)
    triplet = csr_matrix((cp.asarray(ref.data), cp.asarray(ref.indices), cp.asarray(ref.indptr)), shape=ref.shape)
    assert np.allclose(cp.asnumpy(triplet.dot(cp.asarray(x[:, 0]))), ref @ x[:, 0])
    # the compressed parts, which the moving ocean's remap walks
    for name in ("data", "indices", "indptr"):
        assert isinstance(getattr(built, name), cp.ndarray)
        assert np.array_equal(cp.asnumpy(getattr(built, name)), getattr(ref, name))


def test_writes_to_sparse_parts_change_the_matrix(cp):
    """CuPy's ``A.data`` is the matrix's own memory; a copy dropped the write silently."""
    from cupyx.scipy.sparse import csr_matrix
    words = (np.array([1.0, 2.0, 3.0]), np.array([0, 2, 1], np.int32), np.array([0, 2, 3], np.int32))
    kept = [w.copy() for w in words]
    a = csr_matrix(words, shape=(2, 3))
    x = cp.asarray(np.array([1.0, 10.0, 100.0]))
    assert cp.asnumpy(a @ x).tolist() == [201.0, 30.0]
    a.data[:] = cp.asarray(np.array([4.0, 5.0, 6.0]))
    assert cp.asnumpy(a @ x).tolist() == [504.0, 60.0]
    a.data[1] *= 2.0
    a.indices[:] = cp.asarray(np.array([2, 0, 1], np.int32))
    assert cp.asnumpy(a @ x).tolist() == [410.0, 60.0]
    assert cp.asnumpy(a.toarray()).tolist() == a.get().toarray().tolist() == [[10.0, 0.0, 4.0], [0.0, 6.0, 0.0]]
    assert cp.asnumpy(a.T @ cp.asarray(np.array([1.0, 1.0]))).tolist() == [10.0, 6.0, 4.0]
    a.data *= 2.0
    assert cp.asnumpy(a @ x).tolist() == [820.0, 120.0] and a.nnz == 3
    assert all(np.array_equal(w, k) for w, k in zip(words, kept))      # the caller's arrays stay as they were
    a.data = a.data.astype(np.float32)
    assert a.dtype == np.float32 and cp.asnumpy(a @ x).tolist() == [820.0, 120.0]


def test_repeat_by_one_count_stays_on_the_device(cp, monkeypatch):
    """The radiation's band fluxes: a host copy here waited for every kernel queued before it."""
    rng = np.random.default_rng(5)
    arrays = [rng.standard_normal((4, 3)).astype(t) for t in (np.float32, np.float64, np.int32, np.complex128)]
    arrays += [np.array([[True, False], [False, True]]), np.float32(rng.standard_normal((6, 5)))[::2, 1:4]]
    device = [cp.asarray(a) for a in arrays]
    with monkeypatch.context() as m:
        m.setattr(cp.ndarray, "get", lambda *a, **k: pytest.fail("repeat read the array back"))
        out = [[cp.repeat(d, 14, axis=axis) for axis in (None, 0, 1, -1)] for d in device]
    for a, per_axis in zip(arrays, out):
        for axis, got in zip((None, 0, 1, -1), per_axis):
            want = np.repeat(a, 14, axis=axis)
            got = cp.asnumpy(got)
            assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()
    assert cp.repeat(device[0], 0, axis=0).shape == (0, 3)


def test_putmask_with_one_value_stays_on_the_device(cp, monkeypatch):
    """The hex step clips negative scalars with it once a step: the whole block went to the host and back."""
    rng = np.random.default_rng(6)
    for dtype, value in ((np.float32, 0), (np.float64, -0.0), (np.int32, 7)):
        want = (rng.standard_normal((3, 5, 4)) * 9).astype(dtype)
        want[0, 0] = np.array([-0.0, 1e-40, -1e-40, 3], dtype=np.float64).astype(dtype)
        got = cp.asarray(want)
        with monkeypatch.context() as m:
            m.setattr(cp.ndarray, "get", lambda *a, **k: pytest.fail("putmask read the array back"))
            mask = got < 0
            cp.putmask(got, mask, value)
        np.putmask(want, cp.asnumpy(mask), value)
        assert cp.asnumpy(got).tobytes() == want.tobytes()


def test_flat_reads_and_writes_the_arrays_own_memory(cp):
    want = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    whole = cp.asarray(want)
    views = [(whole, want), (whole[:, 1:, ::2], want[:, 1:, ::2]), (whole.T, want.T)]
    for n, (got, ref) in enumerate(views):
        assert len(got.flat) == ref.size and np.array_equal([float(x) for x in got.flat], ref.ravel(), equal_nan=True)
        for i in (0, 5, -1):
            assert cp.asnumpy(got.flat[i]).tobytes() == ref.flat[i].tobytes()
        got.flat[5] = cp.float32(-n - 1)
        ref.flat[5] = -n - 1
        got.flat[-1] = cp.nan
        ref.flat[-1] = np.nan
        assert cp.asnumpy(whole).tobytes() == want.tobytes()
        with pytest.raises(IndexError):
            got.flat[ref.size]
    whole.flat[3:9:2] = 7
    want.flat[3:9:2] = 7
    assert cp.asnumpy(whole).tobytes() == want.tobytes()
    assert cp.asnumpy(whole.flat[2:5]).tobytes() == want.flat[2:5].tobytes()
    # values run in C order and repeat, on views too; what was read stays as it was
    first, part, items = whole.flat[0], whole.flat[:3], list(whole.flat)
    old = want.copy()
    for got, ref in ((whole, want), (whole[:, 1:, ::2], want[:, 1:, ::2]), (whole.T, want.T)):
        for key, value in ((slice(None), np.float32([[1, 2], [3, 4]])), (slice(1, None, 3), [8, 9]), (..., 5),
                           (slice(None), ref.copy() * 2)):
            got.flat[key] = cp.asarray(value) if isinstance(value, np.ndarray) else value
            ref.flat[key] = value
            assert cp.asnumpy(whole).tobytes() == want.tobytes()
        assert cp.asnumpy(got.flat[::-2]).tobytes() == ref.flat[::-2].tobytes()
    whole.flat = cp.asarray(old.T)
    want.flat = old.T
    assert cp.asnumpy(whole).tobytes() == want.tobytes()
    assert float(first) == old.flat[0] and cp.asnumpy(part).tobytes() == old.flat[:3].tobytes()
    assert cp.asnumpy(items[4]).tobytes() == old.flat[4].tobytes()


def test_repeat_takes_device_counts(cp):
    counts = np.array([2, 0, 3], dtype=np.int64)
    out = cp.repeat(cp.arange(3, dtype=cp.int64), cp.asarray(counts))
    assert np.array_equal(cp.asnumpy(out), np.repeat(np.arange(3), counts))


def test_threads_read_lazy_values_together(cp):
    """nonzero reads its count with ``.item()``, which evaluates: threads
    doing so at once aborted the process.  Run apart, so a crash fails here."""
    import subprocess
    import sys
    code = """
import threading
from woof import backend
backend.install()
import cupy as cp
def work():
    a = cp.linspace(0.0, 1.0, 200000, dtype=cp.float32)
    for _ in range(150):
        assert cp.nonzero(a * 1.5 > 0.5)[0].size
threads = [threading.Thread(target=work) for _ in range(4)]
[t.start() for t in threads]
[t.join() for t in threads]
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=600)


def test_fft_plans_are_contexts_over_the_host_fft(cp):
    from cupyx.scipy.fft import get_fft_plan
    a = (np.arange(64, dtype=np.float32).reshape(8, 8) % 5).astype(np.complex64)
    work = cp.asarray(a)
    with get_fft_plan(work, axes=(-2, -1), value_type="C2C"):
        back = cp.fft.ifft2(cp.fft.fft2(work, axes=(-2, -1)), axes=(-2, -1))
    assert np.allclose(cp.asnumpy(back), a, atol=1e-5)


def test_a_memory_hook_subclass_sees_each_device_allocation(cp):
    """``from cupy.cuda import memory_hook`` (tilestream.vram's ledger)."""
    from cupy.cuda import memory_hook

    class Count(memory_hook.MemoryHook):
        name = "Count"

        def __init__(self):
            self.sizes = []

        def malloc_postprocess(self, device_id, size, mem_size, mem_ptr, pmem_id):
            self.sizes.append(size)

    hook = Count()
    with hook:
        cp.zeros(1000, dtype=cp.float32)
    assert hook.sizes and hook.sizes[-1] >= 4000


def test_clip_keywords_and_a_tuple_inside_a_key_index_like_numpy(cp):
    """ndarray.clip(min=) and a[:, :, (0, -1)] (tests/test_lateral_bc.py).

    ndarray.clip spells its bounds min=/max=, which the module function's
    a_min/a_max signature refused; a tuple inside a key is a sequence index,
    which the gather path handed to mx unconverted.
    """
    h = np.arange(-12, 12, dtype=np.float32).reshape(2, 3, 4)
    a = cp.asarray(h)
    assert cp.asnumpy(a.clip(min=0.0)).tobytes() == h.clip(min=0.0).tobytes()
    assert cp.asnumpy(a.clip(max=1.0)).tobytes() == h.clip(max=1.0).tobytes()
    assert cp.asnumpy(a.clip(-2.0, 3.0)).tobytes() == h.clip(-2.0, 3.0).tobytes()
    assert cp.asnumpy(a[:, :, (0, -1)]).tobytes() == h[:, :, (0, -1)].tobytes()
    a[:, (0, -1), :] = 5.0
    h[:, (0, -1), :] = 5.0
    assert cp.asnumpy(a).tobytes() == h.tobytes()
    mask = (True, False, True)
    assert cp.asnumpy(a[:, mask]).tobytes() == h[:, mask].tobytes()
    assert cp.asnumpy(a[:, list(mask)]).tobytes() == h[:, list(mask)].tobytes()
    assert cp.asnumpy(cp.clip(a, min=0.0)).tobytes() == np.clip(h, 0.0, None).tobytes()
    with pytest.raises(ValueError):
        a.clip()


def test_linalg_scalar_results_are_0d_device_arrays_as_cupys(cp):
    # WOOF-RDA's solvers do float(cp.linalg.norm(g).get()); NumPy hands back a
    # numpy.float64, CuPy a 0-d array.
    v = np.array([3.0, 4.0, 12.0])
    n = cp.linalg.norm(cp.asarray(v))
    assert isinstance(n, cp.ndarray) and n.shape == ()
    assert float(n.get()) == float(np.linalg.norm(v))
    m = np.array([[2.0, 1.0], [1.0, 3.0]])
    assert float(cp.linalg.det(cp.asarray(m)).get()) == float(np.linalg.det(m))
    assert f"{n:.3e}" == f"{np.linalg.norm(v):.3e}"


def test_add_at_sums_each_repeated_index_as_numpy(cp):
    rng = np.random.default_rng(3)
    for dtype in (np.float32, np.int32, np.float64):
        a = (rng.standard_normal(50) * 10).astype(dtype)
        idx = rng.integers(-50, 50, 400)
        b = (rng.standard_normal(400) * 10).astype(dtype)
        want = a.copy()
        np.add.at(want, idx, b)
        d = cp.asarray(a)
        assert cp.add.at(d, cp.asarray(idx), cp.asarray(b)) is None
        assert np.allclose(cp.asnumpy(d), want, rtol=1e-5, atol=1e-4), dtype
    # a 2-D target with a tuple of index arrays, a scalar operand and a view
    a = np.zeros((6, 7), np.float32)
    rows, cols = np.array([0, 5, 5, 2]), np.array([1, 6, 6, 3])
    want = a.copy()
    np.add.at(want, (rows, cols), 1.5)
    d = cp.asarray(a)
    cp.add.at(d, (cp.asarray(rows), cp.asarray(cols)), 1.5)
    assert cp.asnumpy(d).tolist() == want.tolist()
    base = cp.zeros(10, dtype=cp.float32)
    cp.add.at(base[2:8], cp.asarray([0, 0, 5]), cp.asarray([1.0, 2.0, 4.0], dtype=cp.float32))
    assert cp.asnumpy(base).tolist() == [0, 0, 3, 0, 0, 0, 0, 4, 0, 0]
    # another ufunc runs on the host
    m = cp.asarray(np.zeros(4, np.float32))
    cp.maximum.at(m, cp.asarray([1, 1, 3]), cp.asarray([2.0, 5.0, -1.0], dtype=cp.float32))
    assert cp.asnumpy(m).tolist() == [0, 5, 0, 0]


def test_percentile_and_quantile_match_numpy(cp):
    """WOOF-RDA's 4dvar L-BFGS soft-clips its first gradient at ``cp.percentile(act[::stride], 99.9)``."""
    a = np.random.default_rng(4).standard_normal((7, 300)).astype(np.float32)
    d = cp.asarray(a)
    got = cp.percentile(d[:, ::3], 99.9)
    assert got.dtype == np.percentile(a[:, ::3], 99.9).dtype
    assert float(got.get()) == float(np.percentile(a[:, ::3], 99.9))
    assert cp.asnumpy(cp.percentile(d, [10.0, 50.0], axis=1)).tolist() == np.percentile(a, [10.0, 50.0], axis=1).tolist()
    assert cp.asnumpy(cp.quantile(d, cp.asarray([0.25]), axis=0, keepdims=True)).tolist() == \
        np.quantile(a, [0.25], axis=0, keepdims=True).tolist()


@pytest.mark.parametrize("numerics", ("fast", "strict"))
def test_partition_puts_the_largest_last_without_the_host(cp, monkeypatch, numerics):
    """WOOF-RDA 1.2.11's 4dvar gradient clip takes a block's largest entries with ``cp.partition``; it raised
    BackendUnsupported at the first iteration."""
    from woof.backend.facade import _ops

    monkeypatch.setenv("GPUWM_NUMERICS", numerics)
    monkeypatch.setenv("WOOF_HEX_NUMERICS", numerics)
    a = np.abs(np.random.default_rng(5).standard_normal(20_001)).astype(np.float32)
    a[::7] = a[3]
    d, wide = cp.asarray(a), cp.asarray(a[:20_000].reshape(8, -1))
    uploads = []
    real = _ops.from_host
    monkeypatch.setattr(_ops, "from_host", lambda h: (uploads.append(1), real(h))[1])
    got, rows = cp.partition(d, a.size - 30), cp.partition(wide, 100, axis=1)
    assert not uploads
    assert got.dtype == np.float32
    assert sorted(cp.asnumpy(got)[-30:].tolist()) == np.sort(a)[-30:].tolist()
    assert cp.asnumpy(rows)[:, 100].tolist() == np.sort(a[:20_000].reshape(8, -1), axis=1)[:, 100].tolist()


def test_cupyx_scatter_add_with_leading_slices_matches_numpy(cp, monkeypatch):
    """WOOF-RDA's global 4D-Var control-transform adjoint folds edge cotangents onto cells with
    ``cupyx.scatter_add(du_b, (slice(None), c0), du_e_b * w0)``; it raised BackendUnsupported."""
    import cupyx
    from woof.backend.facade import _ops

    rng = np.random.default_rng(5)
    nz, nc, ne = 4, 9, 30
    c0 = rng.integers(0, nc, ne)
    vals = rng.standard_normal((nz, ne)).astype(np.float32)
    want = np.zeros((nz, nc), np.float32)
    np.add.at(want, (slice(None), c0), vals)
    d = cp.zeros((nz, nc), dtype=cp.float32)
    c0_d, vals_d = cp.asarray(c0), cp.asarray(vals)
    # the device path, not the host fallback: fail if the words go through the host
    monkeypatch.setattr(_ops, "from_host", lambda *a, **k: pytest.fail("scatter_add fell back to the host"))
    assert cupyx.scatter_add(d, (slice(None), c0_d), vals_d) is None
    assert np.allclose(cp.asnumpy(d), want, rtol=1e-6, atol=1e-6)
    monkeypatch.undo()
    # a 3-D target with two leading slices, negative indices; float64 goes through the host and agrees
    a = rng.standard_normal((2, 3, 5))
    idx = np.array([-1, 0, 4, 4])
    v = rng.standard_normal((2, 3, 4))
    for dtype in (np.float32, np.float64):
        want = a.astype(dtype)
        np.add.at(want, (slice(None), slice(None), idx), v.astype(dtype))
        d = cp.asarray(a.astype(dtype))
        cupyx.scatter_add(d, (slice(None), slice(None), cp.asarray(idx)), cp.asarray(v.astype(dtype)))
        assert np.allclose(cp.asnumpy(d), want, rtol=1e-5, atol=1e-5), dtype


def test_the_transfer_recorder_names_a_numpy_fallback(cp):
    from _host_transfers import count_transfers
    a = cp.asarray(np.float32([2.0, 1.0, 2.0]))
    with count_transfers() as seen:
        a = a + 1.0                 # on the device
        assert not seen
        cp.unique(a)                # in NumPy
    assert seen["fallback", "outside woof"] == 1
