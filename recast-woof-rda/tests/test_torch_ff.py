"""Emulated float64 (double-float pairs of float32) for the device B (woof_rda.torch_model.ff, FU-S3b).

THE BREAKAGES THESE PREVENT:
  - an error-free transform that is not exact (a device that contracts a*b+c into a fused multiply-add, or rounds
    other than to nearest): ``two_sum`` and ``two_prod`` are checked exact against float64, on the CPU and on the
    Metal GPU;
  - double-float arithmetic that silently loses its low word: +, *, /, sqrt, the fixed-order sum and the small dense
    product are checked against float64 at their bounds (about 1e-14), not at float32's 1e-7;
  - a double-float B that is not the host's or whose adjoint is not its transpose: the ff64 device B equals the host
    float64 B to 1e-13 and its dot test holds to ``PRECISIONS["ff64"].dot_rtol`` (1e-12), at the run's full size on
    the Metal GPU too, and the adjoint is bitwise repeatable (no atomics);
  - ff64 becoming a default: MPS still resolves to float32, CUDA/CPU to the host float64;
  - a result that is not a float32 pair, a lost low word under cancellation, sqrt / abs / clamp / where wrong at 0 or
    below, and the two sides of the sparse W swapped (checked on a non-symmetric matrix).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import sparse

torch = pytest.importorskip("torch")

from test_torch_device_b import SMALL, _host_b  # noqa: E402
from woof_rda.torch_model.background_error import B_KEYS  # noqa: E402
from woof_rda.torch_model.device_b import DeviceLatLonBalancedB, adjoint_dot_test  # noqa: E402
from woof_rda.torch_model.device_ops import DeviceSparse  # noqa: E402
from woof_rda.torch_model import ff as _ff_module  # noqa: E402
from woof_rda.torch_model.ff import FF, FF64, dot, fsum, split, two_prod, two_sum  # noqa: E402
from woof_rda.torch_model.precision import PRECISIONS, precision_for  # noqa: E402

MPS = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
DEVICES = ["cpu"] + (["mps"] if MPS else [])
U2 = 2.0 ** -48


def _wide(rng, n):
    return rng.normal(size=n) * np.exp(rng.normal(size=n) * 4.0)


@pytest.mark.parametrize("dev", DEVICES)
def test_error_free_transforms_are_exact(dev):
    rng = np.random.default_rng(0)
    a = torch.as_tensor(_wide(rng, 1 << 18), dtype=torch.float32)
    b = torch.as_tensor(_wide(rng, 1 << 18), dtype=torch.float32)
    s, e = two_sum(a.to(dev), b.to(dev))
    assert torch.equal(s.cpu().double() + e.cpu().double(), a.double() + b.double())
    p, e = two_prod(a.to(dev), b.to(dev))
    assert torch.equal(p.cpu().double() + e.cpu().double(), a.double() * b.double())
    hi, lo = split(a.to(dev))
    assert torch.equal(hi.cpu().double() + lo.cpu().double(), a.double())


@pytest.mark.parametrize("dev", DEVICES)
def test_double_float_arithmetic_is_near_float64(dev):
    rng = np.random.default_rng(1)
    A, B = FF.from_float64(_wide(rng, 1 << 16), dev), FF.from_float64(_wide(rng, 1 << 16), dev)
    a, b = A.numpy(), B.numpy()                          # the exact values the pairs hold

    def rel(got, want):
        return float(np.max(np.abs(got - want) / np.abs(want)))

    assert rel((A + B).numpy(), a + b) < 4 * U2
    assert rel((A - B).numpy(), a - b) < 4 * U2
    assert rel((A * B).numpy(), a * b) < 6 * U2
    assert rel((A / B).numpy(), a / b) < 10 * U2
    assert rel(A.abs().sqrt().numpy(), np.sqrt(np.abs(a))) < 10 * U2
    assert rel((A * 0.1).numpy(), a * 0.1) < 8 * U2                  # the constant is rounded to double-float too
    assert float(np.max(np.abs((3.7 - A).numpy() - (3.7 - a)) / (3.7 + np.abs(a)))) < 8 * U2
    assert bool(((A < B).cpu().numpy() == (a < b)).all()) and bool(((A >= B).cpu().numpy() == (a >= b)).all())
    x = FF.from_float64(rng.normal(size=100_003), dev)
    xs = x.numpy()
    assert abs(float(fsum(x)) - math.fsum(xs)) < 64 * U2 * np.abs(xs).sum()
    assert abs(float(dot(x, x)) - math.fsum(xs * xs)) < 64 * U2 * math.fsum(xs * xs)
    one, two = fsum(x), fsum(x)
    assert torch.equal(one.hi, two.hi) and torch.equal(one.lo, two.lo)
    M, Y = FF.from_float64(rng.normal(size=(13, 13)), dev), FF.from_float64(rng.normal(size=(13, 40)), dev)
    np.testing.assert_allclose((M @ Y).numpy(), M.numpy() @ Y.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose((M @ Y[:, 0]).numpy(), M.numpy() @ Y.numpy()[:, 0], rtol=0, atol=1e-13)


@pytest.mark.parametrize("dev", DEVICES)
def test_double_float_sparse_gather_matches_scipy(dev):
    rng = np.random.default_rng(3)
    A = sparse.random(50, 3000, density=0.05, random_state=4, format="lil")
    A[7, :] = rng.normal(size=3000)                     # three reduction levels at width 32
    A[9, :] = 0.0
    A = A.tocsr()
    for M in (A, A.T.tocsr()):
        x = rng.normal(size=(3, M.shape[1]))
        X = FF.from_float64(x, dev)
        op = DeviceSparse(M, dev, FF64)
        want = (M @ X.numpy().T).T
        np.testing.assert_allclose(op(X).numpy(), want, rtol=0, atol=1e-13 * np.abs(want).max())


def test_ff64_b_equals_the_host_b_and_its_dot_test_holds():
    host = _host_b(**SMALL)
    dev = DeviceLatLonBalancedB(host, "cpu", FF64)
    rng = np.random.default_rng(0)
    v = FF.from_float64(rng.normal(size=host.total_size))
    want = host.forward(v.numpy())
    got = dev.forward(v)
    for k in B_KEYS:
        np.testing.assert_allclose(got[k].numpy(), want[k], rtol=0, atol=1e-13 * np.abs(want[k]).max())
    y = {k: FF.from_float64(rng.normal(size=want[k].shape)) for k in B_KEYS}
    want_a = host.adjoint({k: y[k].numpy() for k in B_KEYS})
    got_a = dev.adjoint(y)
    np.testing.assert_allclose(got_a.numpy(), want_a, rtol=0, atol=1e-13 * np.abs(want_a).max())
    for seed in (0, 1, 2):
        r = adjoint_dot_test(dev, seed=seed)
        assert r["rel"] < PRECISIONS["ff64"].dot_rtol, r
    again = dev.adjoint(y)
    assert torch.equal(again.hi, got_a.hi) and torch.equal(again.lo, got_a.lo)


def test_ff64_is_opt_in():
    assert precision_for("mps").name == "float32" and precision_for("mps:0").name == "float32"
    assert precision_for("cpu") is PRECISIONS["float64"] and precision_for("cuda") is PRECISIONS["float64"]
    p = PRECISIONS["ff64"]
    assert p.emulated and not p.on_host and p.torch_dtype() is FF64 and p.dot_rtol == 1e-12
    assert not PRECISIONS["float32"].emulated and not PRECISIONS["float64"].emulated


@pytest.mark.skipif(not MPS, reason="needs the Metal GPU (torch MPS)")
def test_mps_ff64_full_size_b():
    """The run's B (2,562 + 6,400 nodes) on a 1-degree grid in ff64 on the Metal GPU: the forward and adjoint equal
    the host float64 B to 1e-13, the dot test holds to 1e-12, the adjoint is bitwise repeatable."""
    host = _host_b(181, 360)
    dev = DeviceLatLonBalancedB(host, "mps", FF64)
    rng = np.random.default_rng(2)
    v = FF.from_float64(rng.normal(size=host.total_size), "mps")
    want = host.forward(v.numpy())
    got = dev.forward(v)
    for k in B_KEYS:
        np.testing.assert_allclose(got[k].numpy(), want[k], rtol=0, atol=1e-13 * np.abs(want[k]).max())
    y = {k: FF.from_float64(rng.normal(size=want[k].shape), "mps") for k in B_KEYS}
    want_a = host.adjoint({k: y[k].numpy() for k in B_KEYS})
    a1, a2 = dev.adjoint(y), dev.adjoint(y)
    np.testing.assert_allclose(a1.numpy(), want_a, rtol=0, atol=1e-13 * np.abs(want_a).max())
    assert torch.equal(a1.hi.cpu(), a2.hi.cpu()) and torch.equal(a1.lo.cpu(), a2.lo.cpu())
    for seed in (0, 1):
        r = adjoint_dot_test(dev, seed=seed)
        assert r["rel"] < PRECISIONS["ff64"].dot_rtol, r


@pytest.mark.parametrize("dev", DEVICES)
def test_results_stay_float32_pairs_and_the_edges_are_float64s(dev, monkeypatch):
    """Every result is a pair of float32 tensors (a float64 slip in a transform would otherwise pass the exactness
    tests); cancellation keeps the low word; sqrt is 0 at 0 and NaN below; abs / clamp / where on signed pairs."""
    import woof_rda.torch_model.ff as ffm

    rng = np.random.default_rng(7)
    A, B = FF.from_float64(_wide(rng, 4096), dev), FF.from_float64(_wide(rng, 4096), dev)
    M = FF.from_float64(rng.normal(size=(5, 7)), dev)
    for r in (A + B, A - B, 2.5 - A, A * B, A * 0.1, A / B, 1.0 / A, A.abs().sqrt(), A ** 2, fsum(A), A.mean(),
              ffm.clamp(A, -1.0, 1.0), M @ FF.from_float64(rng.normal(size=(7, 3)), dev)):
        assert r.hi.dtype == r.lo.dtype == torch.float32 and r.hi.device.type == dev
    x = rng.normal(size=4096)
    tiny = x * 1e-12
    X, T = FF.from_float64(x, dev), FF.from_float64(tiny, dev)
    got = ((X + T) - X).numpy()                         # catastrophic cancellation: the low word is the answer
    np.testing.assert_allclose(got, T.numpy(), rtol=0, atol=8 * U2 * np.abs(x).max())
    s = FF.from_float64(np.array([0.0, -1.0, 4.0, 1e-20]), dev).sqrt().numpy()
    assert s[0] == 0.0 and np.isnan(s[1]) and s[2] == 2.0 and s[3] == pytest.approx(1e-10, rel=1e-14)
    v = FF.from_float64(np.array([-3.25, -0.0, 0.0, 2.0, -1e-9]), dev)
    e = v.numpy()[4]                                         # -1e-9 as a double-float
    np.testing.assert_array_equal(v.abs().numpy(), [3.25, 0.0, 0.0, 2.0, -e])
    np.testing.assert_array_equal(ffm.clamp(v, -1.0, 1.0).numpy(), [-1.0, 0.0, 0.0, 1.0, e])
    np.testing.assert_array_equal(ffm.where(v < 0, v, 7.0).numpy(), [-3.25, 7.0, 7.0, 7.0, e])
    with pytest.raises(TypeError):
        v == v                                              # noqa: B015
    monkeypatch.setattr(ffm, "MATMUL_ELEMENTS", 40)          # the product in pieces of columns: the same values
    Y = FF.from_float64(rng.normal(size=(7, 13)), dev)
    np.testing.assert_allclose((M @ Y).numpy(), M.numpy() @ Y.numpy(), rtol=0, atol=1e-13)


def test_the_sparse_matrix_sides_are_not_swapped():
    """``M @ x`` and ``b @ M`` of the double-float sparse W of B, on a non-symmetric M."""
    from woof_rda.torch_model.device_b import _SparseMatrix

    rng = np.random.default_rng(8)
    M = sparse.random(30, 30, density=0.2, random_state=9, format="csr")
    assert abs(M - M.T).max() > 0
    S = _SparseMatrix(M, "cpu", FF64)
    x = FF.from_float64(rng.normal(size=(4, 30)))
    np.testing.assert_allclose((S @ x[0]).numpy(), M @ x.numpy()[0], rtol=0, atol=1e-14)
    np.testing.assert_allclose((x @ S).numpy(), x.numpy() @ M.toarray(), rtol=0, atol=1e-14)


@pytest.mark.parametrize("dev", DEVICES)
def test_exp_and_log_are_near_float64(dev):
    """The occultation operator reads pressure in its logarithm: exp is relative to its argument's own rounding."""
    p = FF.from_float64(np.exp(np.linspace(np.log(1.0), np.log(1.1e5), 40_001)), dev)
    ln = _ff_module.log(p)
    want = np.log(p.numpy())
    assert np.max(np.abs(ln.numpy() - want) / np.maximum(want, 1.0)) < 8 * U2
    x = ln.numpy()
    got, exact = _ff_module.exp(ln).numpy(), np.exp(x)
    assert np.max(np.abs(got - exact) / exact / np.maximum(x, 1.0)) < 8 * U2
    assert float(_ff_module.exp(FF.from_float64(np.zeros(1), dev)).numpy()[0]) == 1.0
