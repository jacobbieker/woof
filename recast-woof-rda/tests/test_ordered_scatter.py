"""The 4dvar's scatter-adds: atomic by default, ordered under WOOF_DETERMINISTIC=1.

``woof_rda.engines.ordered_scatter.add_at`` is ``cp.add.at`` by default; under the switch its words are a
serial loop's (``np.add.at``'s) and the same on every run.  The control transform's two atomic kernels (the
cell-to-edge wind adjoint and the synoptic coarse-grid transpose) take ordered variants under the switch
that agree with the atomic default to FP32 round-off.  Runs on a CUDA card or the Metal GPU
(WOOF_BACKEND=mlx); skipped without one.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

_SWITCHES = ("WOOF_DETERMINISTIC", "GPUWM_WRF_EXACT", "GPUWM_NUMERICS", "WOOF_HEX_NUMERICS")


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


def _default(monkeypatch):
    for name in _SWITCHES:
        monkeypatch.delenv(name, raising=False)


def _words(a):
    return np.ascontiguousarray(a).view(np.uint32)


def test_add_at_ordered_is_np_add_at_and_repeats(monkeypatch):
    cp = _cupy_or_skip()
    from woof_rda.engines import ordered_scatter as OS
    rng = np.random.default_rng(0)
    n, m, inner = 50000, 700, 5
    idx = rng.integers(0, m, n).astype(np.int32)
    vals1 = rng.standard_normal(n).astype(np.float32)
    vals2 = rng.standard_normal((n, inner)).astype(np.float32)
    base1 = rng.standard_normal(3 * m).astype(np.float32)          # a strided 1-D view: every third word
    base2 = rng.standard_normal((m, inner)).astype(np.float32)
    want1 = base1.copy()
    np.add.at(want1[::3], idx, vals1)
    want2 = base2.copy()
    np.add.at(want2, idx, vals2)
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    for _ in range(3):
        d1 = cp.asarray(base1)
        OS.add_at(d1[::3], cp.asarray(idx), cp.asarray(vals1))
        d2 = cp.asarray(base2)
        OS.add_at(d2, cp.asarray(idx), cp.asarray(vals2))
        assert np.array_equal(_words(cp.asnumpy(d1)), _words(want1))
        assert np.array_equal(_words(cp.asnumpy(d2)), _words(want2))


def test_add_at_default_is_cp_add_at(monkeypatch):
    cp = _cupy_or_skip()
    from woof_rda.engines import ordered_scatter as OS
    _default(monkeypatch)
    calls = []
    real = cp.add.at

    class _Add:
        def __getattr__(self, name):
            return getattr(cp.add, name)

        def at(self, *a):
            calls.append(a)
            return real(*a)

    monkeypatch.setattr(OS.cp, "add", _Add())
    rng = np.random.default_rng(1)
    idx = cp.asarray(rng.integers(0, 50, 400).astype(np.int32))
    vals = cp.asarray(rng.standard_normal(400).astype(np.float32))
    dst = cp.zeros((50,), dtype=cp.float32)
    OS.add_at(dst, idx, vals)
    assert len(calls) == 1 and calls[0][0] is dst and calls[0][1] is idx and calls[0][2] is vals
    np.testing.assert_allclose(cp.asnumpy(dst), np.bincount(cp.asnumpy(idx), cp.asnumpy(vals), 50),
                               rtol=0, atol=1e-5)


def _wind_model(cp, rng, n_cells=400, n_edges=1300, nz=7):
    from woof_rda.engines.fourdvar.compiled_hrrrv5_model import RegionalCompiledHrrrv5Model as M
    c0 = rng.integers(0, n_cells, n_edges).astype(np.int32)
    c1 = rng.integers(0, n_cells, n_edges).astype(np.int32)
    w = [cp.asarray(rng.standard_normal(n_edges).astype(np.float32)) for _ in range(4)]
    m = types.SimpleNamespace(nz=nz, n_cells=n_cells, n_edges=n_edges, n_edges_pad=n_edges + 1,
                              coe_c0_d=cp.asarray(c0), coe_c1_d=cp.asarray(c1),
                              proj_ex0_d=w[0], proj_ny0_d=w[1], proj_ex1_d=w[2], proj_ny1_d=w[3])
    m._cell_uv_to_edge_adj_ordered = types.MethodType(M._cell_uv_to_edge_adj_ordered, m)
    return m, M, c0, c1, [cp.asnumpy(x) for x in w]


def test_cell_uv_to_edge_adj_ordered_is_the_edge_loop(monkeypatch):
    cp = _cupy_or_skip()
    rng = np.random.default_rng(2)
    m, M, c0, c1, (ex0, ny0, ex1, ny1) = _wind_model(cp, rng)
    g = rng.standard_normal((m.nz, m.n_edges_pad)).astype(np.float32)
    want_u = np.zeros((m.nz, m.n_cells), dtype=np.float32)
    want_v = np.zeros((m.nz, m.n_cells), dtype=np.float32)
    for e in range(m.n_edges):                       # the serial loop: edge e's c0 side, then its c1 side
        want_u[:, c0[e]] += ex0[e] * g[:, e]
        want_v[:, c0[e]] += ny0[e] * g[:, e]
        want_u[:, c1[e]] += ex1[e] * g[:, e]
        want_v[:, c1[e]] += ny1[e] * g[:, e]
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    for _ in range(2):
        au, av = M.cell_uv_to_edge_adj(m, cp.asarray(g))
        assert np.array_equal(_words(cp.asnumpy(au)), _words(want_u))
        assert np.array_equal(_words(cp.asnumpy(av)), _words(want_v))


def _syn_b(cp, n_cells=900, nz=6):
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import SynopticCoarseB
    rng = np.random.default_rng(3)
    geom = types.SimpleNamespace(nCells=n_cells, nVert=nz, lat_deg=rng.uniform(-31.0, -28.0, n_cells),
                                 lon_deg=rng.uniform(20.0, 24.0, n_cells))
    return SynopticCoarseB(geom), rng


def test_synoptic_transpose_ordered_repeats_and_agrees_with_the_atomic_default(monkeypatch):
    cp = _cupy_or_skip()
    B, rng = _syn_b(cp)
    g = cp.asarray(rng.standard_normal((B.nC, B.nz)).astype(np.float32))
    _default(monkeypatch)
    atomic = cp.asnumpy(B.adj(g))
    assert getattr(B, "_c2m_plan", None) is None     # the default never builds the ordered plan
    monkeypatch.setenv("WOOF_DETERMINISTIC", "1")
    runs = [cp.asnumpy(B.adj(g)) for _ in range(3)]
    for r in runs[1:]:
        assert np.array_equal(_words(r), _words(runs[0]))
    np.testing.assert_allclose(runs[0], atomic, rtol=1e-5, atol=1e-5)
