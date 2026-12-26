# SPDX-License-Identifier: Apache-2.0
"""The pieced Wengert tape of the compiled reverse (woof.hex.ad.compiled.kernels.mpas_dycore_ad) on a card.

A reverse launch whose tape (threads x node budget) does not fit one allocation runs its threads in pieces.  THE
BREAKAGE THIS PREVENTS: the x1.40962 gather tests grew one dycore tape to about 19.8 GB, past the MLX backend's
2**31-element limit per array, and failed on Metal (about 35 GB on CUDA).  The pieces must give the unpieced
gradients word for word: every reverse kernel takes the piece's base thread, the deterministic scatter cuts the
unpieced launch's chunks across the pieces (synthetic tapes with chunks crossing every piece boundary below), and on a
real start (WOOF_HEX_COMPILED_GRID and WOOF_HEX_COMPILED_INIT) a whole step with every rule taped, forced into small
pieces, gives the unpieced step's gradients word for word in binary32 and binary64.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _CARDS = cp.cuda.runtime.getDeviceCount()
except Exception:   # no driver or no visible card: these checks need one
    _CARDS = 0
if not _CARDS:
    pytest.skip("needs a CUDA card", allow_module_level=True)

from woof.hex.ad.compiled.kernels import det_scatter_parallel as ds   # noqa: E402
from woof.hex.ad.compiled.kernels import mpas_dycore_ad as M   # noqa: E402

_LEAF = 0xFFFFFFFE


def test_every_generated_reverse_kernel_takes_a_piece_base():
    """Each generated reverse file with a tape prologue transforms: one base argument and one guard per kernel."""
    files = sorted(M.GEN_DIR.glob("*_ad.cu"))
    checked = 0
    for f in files:
        text = f.read_text(encoding="utf-8")
        if "ad::ad_flat_tid(), _ad_tape_max_threads," not in text:
            continue
        out = M.pieced_source(text)
        n = text.count("ad::ad_flat_tid(), _ad_tape_max_threads,")
        assert out.count("size_t _ad_tid_base") == n, f.name
        assert out.count("ad::ad_flat_tid() - _ad_tid_base, _ad_tape_max_threads,") == n, f.name
        assert "ad::ad_flat_tid(), _ad_tape_max_threads," not in out, f.name
        checked += 1
    assert checked >= 15, checked


def test_the_transform_refuses_text_it_does_not_know():
    with pytest.raises(RuntimeError):
        M.pieced_source("extern \"C\" __global__ void k(uint32_t* _ad_peak_nodes) {}")


def test_a_tape_that_fits_is_one_piece(monkeypatch):
    monkeypatch.setattr(M, "TAPE_PIECE_BYTES", None)
    monkeypatch.delenv("WOOF_AD_HEX_TAPE_PIECE_GB", raising=False)
    assert M.tape_piece_threads(40962 * 55, 64, 256) == 40962 * 55


def test_a_forced_piece_is_whole_blocks(monkeypatch):
    monkeypatch.setattr(M, "TAPE_PIECE_BYTES", 10 * 1024**2)
    p = M.tape_piece_threads(1_000_000, 64, 256)
    assert p % 256 == 0 and 0 < p * 64 * 20 <= 10 * 1024**2
    monkeypatch.setattr(M, "TAPE_PIECE_BYTES", 1)
    assert M.tape_piece_threads(1_000_000, 64, 256) == 256   # at least one block
    monkeypatch.setattr(M, "TAPE_PIECE_BYTES", None)
    monkeypatch.setenv("WOOF_AD_HEX_TAPE_PIECE_GB", "0.001")
    assert M.tape_piece_threads(1_000_000, 64, 128, is_fp64=True) * 64 * 32 <= 0.001 * 1024**3


def _synthetic_tape(rng, n_threads, max_nodes, n_arr, sizes, is_fp64, heavy=()):
    """A tape in the kernels' layout: per thread a random node count, some of them leaves of an input array (or of
    an array id past n_arr, which the scatter skips), some adjoints +0.0.  Threads in ``heavy`` are all leaves."""
    rec = np.dtype([("p0", "<u4"), ("p1", "<u4"), ("g", "<u8")] + ([("pad", "<u8")] if is_fp64 else []))
    nodes = np.zeros(n_threads * max_nodes, dtype=rec)
    nn = rng.integers(0, max_nodes + 1, size=n_threads).astype(np.uint32)
    for t in heavy:
        nn[t] = max_nodes
    leaf = rng.random(n_threads * max_nodes) < 0.4
    for t in heavy:
        leaf[t * max_nodes:(t + 1) * max_nodes] = True
    aid = rng.integers(0, n_arr + 1, size=n_threads * max_nodes).astype(np.uint32)   # n_arr: not an input
    nodes["p0"] = np.where(leaf, _LEAF, 0).astype(np.uint32)
    nodes["p1"] = aid
    nodes["g"] = np.array([rng.integers(0, sizes[min(a, n_arr - 1)]) for a in aid], dtype=np.uint64)
    adt = np.float64 if is_fp64 else np.float32
    adj = rng.standard_normal(n_threads * max_nodes).astype(adt)
    adj[rng.random(adj.size) < 0.1] = 0.0
    return nodes.view(np.uint64), adj, nn


def _scatter_once(nodes, adj, nn, max_nodes, n_threads, sizes, is_fp64):
    adt = cp.float64 if is_fp64 else cp.float32
    grads = [cp.zeros(s, dtype=adt) for s in sizes]
    ptrs = cp.asarray(np.array([g.data.ptr for g in grads], dtype=np.uint64))
    ds.parallel_deterministic_scatter(cp.asarray(nodes), cp.asarray(adj), cp.asarray(nn), max_nodes, n_threads,
                                      ptrs, len(sizes), is_fp64=is_fp64)
    return [cp.asnumpy(g) for g in grads]


def _scatter_pieced(nodes, adj, nn, max_nodes, bounds, sizes, is_fp64):
    adt = cp.float64 if is_fp64 else cp.float32
    grads = [cp.zeros(s, dtype=adt) for s in sizes]
    ptrs = cp.asarray(np.array([g.data.ptr for g in grads], dtype=np.uint64))
    stream = ds.DeterministicScatterStream(ptrs, len(sizes), is_fp64=is_fp64)
    words = nodes.size // (len(nn) * max_nodes)
    for a, b in zip(bounds[:-1], bounds[1:]):
        stream.add_piece(cp.asarray(nodes[a * max_nodes * words:b * max_nodes * words].copy()),
                         cp.asarray(adj[a * max_nodes:b * max_nodes].copy()), cp.asarray(nn[a:b].copy()),
                         max_nodes, b - a)
    stream.finish()
    return [cp.asnumpy(g) for g in grads], stream.chunks_reduced


@pytest.mark.parametrize("is_fp64", [False, True])
@pytest.mark.parametrize("chunk", [7, 40, 3_500_000])
def test_the_streamed_scatter_is_the_unpieced_scatter_word_for_word(monkeypatch, is_fp64, chunk):
    """Chunks small enough to cross every piece boundary (and threads with more leaves than a chunk, which take a
    chunk of their own), pieces of one thread and pieces with no leaf: the same words as one scatter."""
    monkeypatch.setattr(ds, "CHUNK_LEAVES", chunk)
    rng = np.random.default_rng(20261215 + chunk + int(is_fp64))
    n_threads, max_nodes, sizes = 300, 24, (97, 13, 400)
    nodes, adj, nn = _synthetic_tape(rng, n_threads, max_nodes, len(sizes), sizes, is_fp64, heavy=(5, 150, 299))
    nn[40:60] = 0   # a run of threads with no leaf
    want = _scatter_once(nodes, adj, nn, max_nodes, n_threads, sizes, is_fp64)
    splits = [
        [0, n_threads],
        [0, 1, 2, 3, n_threads],
        [0, 40, 60, 61, 149, 150, 151, n_threads],
        list(range(0, n_threads, 17)) + [n_threads],
        [0, 299, n_threads],
    ]
    for bounds in splits:
        got, n_chunks = _scatter_pieced(nodes, adj, nn, max_nodes, bounds, sizes, is_fp64)
        for w, g in zip(want, got):
            assert w.tobytes() == g.tobytes(), (chunk, bounds)
        if chunk == 7:
            assert n_chunks > 50


# ---------------------------------------------------------------------------------------------------------------------
# A real start: every rule taped, one whole step, unpieced against small pieces.
# ---------------------------------------------------------------------------------------------------------------------

_GRID = os.environ.get("WOOF_HEX_COMPILED_GRID")
_INIT = os.environ.get("WOOF_HEX_COMPILED_INIT")
real = pytest.mark.skipif(not (_GRID and _INIT), reason="needs WOOF_HEX_COMPILED_GRID and WOOF_HEX_COMPILED_INIT")


def _real_case():
    import argparse as _ap
    from woof.hex.ad.compiled import door as cd
    from woof.hex.ad.compiled.dycore import PROG_KEYS
    args = _ap.Namespace(grid=_GRID, init=_INIT, dt=None, dycore_levels=None, steps=1)
    dycore, cache, base, _dt, _lev = cd._build(args)
    rng = np.random.default_rng(20261215)
    cot = {}
    for k in PROG_KEYS:
        a = base[k].astype(np.float64)
        cot[k] = rng.standard_normal(a.shape) / max(float(np.std(a)), 1e-4)
    return dycore, cache, base, cot, PROG_KEYS


def _peak_pool_bytes():
    pool = cp.get_default_memory_pool()
    return int(pool.total_bytes()) if hasattr(pool, "total_bytes") else 0


@real
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_a_pieced_whole_step_is_the_unpieced_step_word_for_word(monkeypatch, precision):
    from woof.hex.ad.compiled import engine as E
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg
    reg = M.load_registry()
    # every rule on its taped reverse: the pieced launches are the taped ones
    monkeypatch.setattr(fg, "GATHER_OFF", frozenset(set(fg.GATHER_OFF) | set(reg)))
    dycore, cache, base, cot, keys = _real_case()

    def run(piece_bytes):
        monkeypatch.setattr(M, "TAPE_PIECE_BYTES", piece_bytes)
        M.PIECED_LAUNCHES.clear()
        M.clear_tape_pool()
        monkeypatch.setattr(M, "TAPE_PEAK_BYTES", 0)
        t0 = time.perf_counter()
        g, info = E.run_dycore_uncheckpointed_adjoint(dycore, cache, base, 1, cot, offload_intermediates=True,
                                                      precision=precision)
        cp.cuda.Stream.null.synchronize()
        dt = time.perf_counter() - t0
        assert not info["unhandled_kernels"] and info["n_nan"] == 0
        return g, dt, dict(M.PIECED_LAUNCHES), M.TAPE_PEAK_BYTES

    whole, t_whole, p_whole, tape_whole = run(None)
    piece_mb = int(os.environ.get("WOOF_TEST_TAPE_PIECE_MB", "64"))
    pieced, t_pieced, p_pieced, tape_pieced = run(piece_mb * 1024**2)
    print(f"{precision}: unpieced {t_whole:.1f} s, largest tape {tape_whole / 1024**2:.0f} MiB "
          f"({len(p_whole)} launches pieced by the backend); {piece_mb} MiB pieces {t_pieced:.1f} s, largest tape "
          f"{tape_pieced / 1024**2:.0f} MiB, {len(p_pieced)} launches pieced, at most "
          f"{max(p_pieced.values(), default=0)} pieces")
    assert p_pieced, "no launch ran in pieces"
    assert tape_pieced < tape_whole
    for k in keys:
        assert np.asarray(whole[k]).tobytes() == np.asarray(pieced[k]).tobytes(), k
