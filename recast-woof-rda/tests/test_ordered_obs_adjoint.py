"""The fast engine's 3-D observation adjoint: atomic by default, ordered under WOOF_DETERMINISTIC=1.

The ordered kernel's words are a serial loop's over the observations (corner order within one), and the
same on every run; the atomic default agrees with them to FP32 round-off.  Runs on a CUDA card or the
Metal GPU (WOOF_BACKEND=mlx); skipped without one.
"""
from __future__ import annotations

import numpy as np
import pytest


def _cupy_or_skip():
    try:
        import woof.backend
        woof.backend.install()
    except Exception as exc:
        pytest.skip(f"no GPU backend ({exc})")
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no GPU")
    except Exception as exc:
        pytest.skip(f"no GPU ({exc})")
    return cp


def _case(cp, n_obs=20000, n_cells=300, n_vert=12, seed=0):
    from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D
    rng = np.random.default_rng(seed)
    cells = np.stack([rng.choice(n_cells, 3, replace=False) for _ in range(n_obs)]).astype(np.int32)
    k0 = rng.integers(0, n_vert - 1, n_obs).astype(np.int32)
    w = rng.random((n_obs, 3)) + 0.05
    w = (w / w.sum(axis=1, keepdims=True)).astype(np.float32)
    wz1 = rng.random(n_obs).astype(np.float32)
    wz0 = (np.float32(1.0) - wz1).astype(np.float32)
    g = rng.standard_normal(n_obs).astype(np.float32)
    g[rng.random(n_obs) < 0.1] = 0.0                    # skipped observations
    base = rng.standard_normal(n_cells * n_vert).astype(np.float32)
    interp = GpuObsInterp3D(
        n_obs, n_vert, *(cp.asarray(cells[:, j]) for j in range(3)), *(cp.asarray(w[:, j]) for j in range(3)),
        cp.asarray(k0), cp.asarray(k0 + 1), cp.asarray(wz0), cp.asarray(wz1))
    return interp, cells, k0, w, wz0, wz1, g, base


def _serial(cells, k0, w, wz0, wz1, g, base, n_vert):
    out = base.copy()
    for o in range(len(g)):
        if g[o] == 0.0:
            continue
        for j in range(6):
            c = cells[o, j // 2]
            k = k0[o] + (j & 1)
            z = wz1[o] if j & 1 else wz0[o]
            out[c * n_vert + k] = np.float32(out[c * n_vert + k] + np.float32(np.float32(g[o] * w[o, j // 2]) * z))
    return out


def test_ordered_adjoint_is_the_serial_loop_and_repeats(monkeypatch):
    cp = _cupy_or_skip()
    interp, cells, k0, w, wz0, wz1, g, base = _case(cp)
    want = _serial(cells, k0, w, wz0, wz1, g, base, interp.nVert)
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    runs = []
    for _ in range(3):
        field = cp.asarray(base)
        interp.adj(cp.asarray(g), field)
        runs.append(cp.asnumpy(field))
    for got in runs:
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_atomic_default_agrees_to_round_off(monkeypatch):
    cp = _cupy_or_skip()
    interp, cells, k0, w, wz0, wz1, g, base = _case(cp, seed=1)
    want = _serial(cells, k0, w, wz0, wz1, g, base, interp.nVert)
    for name in ("WOOF_DETERMINISTIC", "GPUWM_WRF_EXACT", "GPUWM_NUMERICS", "WOOF_HEX_NUMERICS"):
        monkeypatch.delenv(name, raising=False)
    field = cp.asarray(base)
    interp.adj(cp.asarray(g), field)
    assert interp._ordered is None                      # the default never builds the ordered plan
    np.testing.assert_allclose(cp.asnumpy(field), want, rtol=0, atol=1e-4)
