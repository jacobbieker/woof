"""RDA's balanced B on the device (woof_rda.torch_model.device_b / device_ops).

THE BREAKAGES THESE PREVENT:
  - the device B drifting from the host's: in float64 on the CPU the device forward and adjoint equal the host NumPy
    ones to rounding, on a lat-lon grid whose poles put many cells on one node (long transposed rows);
  - an adjoint that is not the transpose: the dot test holds in float32 to 1e-4 (the MPS gate), CPU and Metal;
  - a nondeterministic scatter-add: the adjoint, a fixed-order gather, is bitwise the same call after call;
  - the float64 host path changing: CUDA/CPU keep ``LatLonBalancedB`` on the host, and building the device copy
    leaves the host operator's output bitwise unchanged.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

torch = pytest.importorskip("torch")

from woof_rda.engines.global_4dvar.gfs17_window_adapter import latlon_to_unit_xyz  # noqa: E402
from woof_rda.torch_model.background_error import B_KEYS, LatLonBalancedB  # noqa: E402
from woof_rda.torch_model.device_b import DeviceLatLonBalancedB, adjoint_dot_test  # noqa: E402
from woof_rda.torch_model.device_ops import DeviceSparse  # noqa: E402
from woof_rda.torch_model.precision import PRECISIONS, precision_for  # noqa: E402

LEVELS_HPA = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50], dtype=np.float64)
MPS = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()


def _tables(ny=19, nx=36):
    lat = np.linspace(-90.0, 90.0, ny)
    lon = np.arange(nx) * (360.0 / nx)
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    return SimpleNamespace(nz=LEVELS_HPA.size, p_pa=LEVELS_HPA * 100.0, n_cells=lat2.size,
                           mesh_xyz=latlon_to_unit_xyz(lat2.ravel(), lon2.ravel()))


def _host_b(ny=19, nx=36, **kw):
    T_mean = np.linspace(288.0, 210.0, LEVELS_HPA.size)
    qv_mean = np.geomspace(1.2e-2, 3e-6, LEVELS_HPA.size)
    return LatLonBalancedB(_tables(ny, nx), T_mean, qv_mean, **kw)


SMALL = {"syn_nodes": 162, "meso_nodes": 400}


def test_device_sparse_matches_scipy_with_long_rows():
    rng = np.random.default_rng(3)
    A = sparse.random(50, 3000, density=0.05, random_state=4, format="lil")
    A[7, :] = rng.normal(size=3000)               # 3000 terms: three reduction levels at width 32
    A[9, :] = 0.0                                 # an empty row
    A = A.tocsr()
    x = rng.normal(size=(3, 3000))
    for M in (A, A.T.tocsr()):
        op = DeviceSparse(M, "cpu", torch.float64)
        xin = x if M.shape[1] == 3000 else rng.normal(size=(3, 50))
        got = op(torch.as_tensor(xin)).numpy()
        np.testing.assert_allclose(got, (M @ xin.T).T, rtol=1e-12, atol=1e-12)
    assert DeviceSparse(A, "cpu", torch.float64).depth == 3


def test_device_b_float64_on_cpu_equals_the_host_b():
    host = _host_b(**SMALL)
    dev = DeviceLatLonBalancedB(host, "cpu", torch.float64)
    rng = np.random.default_rng(0)
    v = rng.normal(size=host.total_size)
    want = host.forward(v)
    got = dev.forward(torch.as_tensor(v))
    for k in B_KEYS:
        np.testing.assert_allclose(got[k].numpy(), want[k], rtol=1e-10, atol=1e-10 * np.abs(want[k]).max())
    y = {k: rng.normal(size=want[k].shape) for k in B_KEYS}
    want_a = host.adjoint(y)
    got_a = dev.adjoint({k: torch.as_tensor(y[k]) for k in B_KEYS}).numpy()
    np.testing.assert_allclose(got_a, want_a, rtol=1e-10, atol=1e-10 * np.abs(want_a).max())


def test_float32_adjoint_dot_test_on_cpu():
    dev = DeviceLatLonBalancedB(_host_b(**SMALL), "cpu", torch.float32)
    for seed in (0, 1):
        r = adjoint_dot_test(dev, seed=seed)
        assert r["rel"] < PRECISIONS["float32"].dot_rtol, r


def test_float64_host_path_is_unchanged_by_the_device_copy():
    assert precision_for("cpu").on_host and precision_for("cuda").on_host
    host = _host_b(**SMALL)
    v = np.random.default_rng(5).normal(size=host.total_size)
    before = host.forward(v)
    bar = host.adjoint(before)
    DeviceLatLonBalancedB(host, "cpu", torch.float32)
    after = host.forward(v)
    for k in B_KEYS:
        assert np.array_equal(before[k], after[k]) and after[k].dtype == np.float64
    assert np.array_equal(bar, host.adjoint(after))


@pytest.mark.skipif(not MPS, reason="needs the Metal GPU (torch MPS)")
def test_mps_float32_full_size_b_dot_test_and_determinism():
    """The run's B (2,562 + 6,400 nodes) on a 1-degree grid, float32 on the Metal GPU: dot test at 1e-4 and a
    bitwise-repeatable adjoint; the forward agrees with the host float64 B to float32 rounding."""
    host = _host_b(181, 360)
    prec = precision_for("mps")
    dev = DeviceLatLonBalancedB(host, "mps", prec.torch_dtype())
    assert dev.syn.P_T.depth >= 2                  # the pole node gathers 360 cells: chunked, fixed order
    for seed in (0, 1):
        r = adjoint_dot_test(dev, seed=seed)
        assert r["rel"] < prec.dot_rtol, r
    y = {k: torch.randn(tuple(s.shape), generator=torch.Generator().manual_seed(9)).to("mps")
         for k, s in dev.forward(torch.zeros(dev.total_size, device="mps")).items()}
    a1, a2 = dev.adjoint(y).cpu(), dev.adjoint(y).cpu()
    assert torch.equal(a1, a2)
    v = np.random.default_rng(2).normal(size=host.total_size)
    want = host.forward(v)
    got = dev.forward(torch.as_tensor(v, dtype=torch.float32).to("mps"))
    for k in B_KEYS:
        err = np.abs(got[k].cpu().double().numpy() - want[k]).max() / np.abs(want[k]).max()
        assert err < 1e-4, (k, err)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
def test_cuda_float64_device_b_equals_the_host_b():
    """CUDA keeps the host B (float64); the device port in float64 on the card agrees with it to rounding."""
    host = _host_b(**SMALL)
    dev = DeviceLatLonBalancedB(host, "cuda", torch.float64)
    v = np.random.default_rng(1).normal(size=host.total_size)
    want = host.forward(v)
    got = dev.forward(torch.as_tensor(v, device="cuda"))
    for k in B_KEYS:
        np.testing.assert_allclose(got[k].cpu().numpy(), want[k], rtol=1e-10, atol=1e-10 * np.abs(want[k]).max())
    assert adjoint_dot_test(dev)["rel"] < 1e-12
