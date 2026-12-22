"""WOOF_HEX_LTS_INTERFACE_DAMPING=off through the real damping kernel, on CUDA or on the Metal GPU."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("WOOF_BACKEND") not in ("cuda", "mlx"), reason="needs a GPU backend")


def test_the_shared_edges_keep_their_wind_and_every_other_edge_its_words():
    from woof import backend
    if os.environ["WOOF_BACKEND"] == "mlx" and backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    import cupy as cp
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no card")

    from woof.hex.cuda_backend import KernelCache, require_cuda
    from woof.hex.cuda_fullstep_lts_active import undamp_interface
    from woof.hex.cuda_horizontal import CudaHorizontal

    nlev, ncells, nedges = 7, 40, 90
    rng = np.random.default_rng(3)
    f32 = lambda *shape: cp.asarray(rng.normal(size=shape).astype(np.float32))
    first = rng.integers(0, ncells, nedges)
    pairs = np.stack([first, (first + rng.integers(1, ncells, nedges)) % ncells], 1).astype(np.int32)
    horizontal = CudaHorizontal.__new__(CudaHorizontal)
    horizontal.__dict__.update(
        cp=cp, nlev=nlev, ncells=ncells, nedges=nedges, _kernels={},
        kernel_cache=KernelCache(capability=require_cuda(min_compute=(12, 0))),
        mesh=SimpleNamespace(cells_on_edge=cp.asarray(pairs.reshape(-1)), nominal_min_dc=3000.0,
                             spec_zone_mask_edge=cp.zeros(nedges, dtype=cp.float32)))
    ru, theta, now, before = f32(nlev, nedges), f32(nlev, ncells) + 300.0, f32(nlev, ncells), f32(nlev, ncells)
    damp = lambda: cp.asnumpy(horizontal.divergence_damping_3d(ru, theta, now, before, dts=5.0,
                                                               native_stored_inverse=True))
    native = damp()
    layout = SimpleNamespace(edge_l2g=1000 + np.arange(nedges - 1))
    shared = np.array([4, 31, 77])
    assert undamp_interface(SimpleNamespace(horizontal=horizontal), layout, 1000 + shared) == shared.size
    off, start = damp(), cp.asnumpy(ru)
    others = np.setdiff1d(np.arange(nedges), shared)
    assert (native != start).any(0).all()
    np.testing.assert_array_equal(off[:, shared], start[:, shared])
    np.testing.assert_array_equal(off[:, others], native[:, others])
