"""SoaGatherMeshCache keys static tables by content, so per-step snapshot copies do not grow it (CUDA only)."""
from __future__ import annotations

import pytest

cp = pytest.importorskip("cupy")


def _gpu_or_skip():
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("no CUDA device")


def _cache(monkeypatch, canon: str):
    monkeypatch.setenv("WOOF_RDA_SOA_CANON", canon)
    from woof_rda.engines.fourdvar.soa_gather_tables import SoaGatherMeshCache
    return SoaGatherMeshCache()


def test_snapshot_copies_share_one_entry(monkeypatch):
    _gpu_or_skip()
    c = _cache(monkeypatch, "1")
    base = cp.arange(6 * 5, dtype=cp.float32).reshape(6, 5)
    first = c.get_soa_t(base)
    for _ in range(20):  # what the adjoint engine does each step: a fresh copy with the same bytes
        t = c.get_soa_t(base.copy())
        assert t is first
    assert len(c._soa_t) == 1 and len(c._owners) == 1
    cp.testing.assert_array_equal(first, base.T)


def test_different_content_gets_its_own_table(monkeypatch):
    _gpu_or_skip()
    c = _cache(monkeypatch, "1")
    a = cp.zeros((4, 3), dtype=cp.float32)
    b = a.copy()
    b.view(cp.uint32)[0, 0] = 0x80000000  # -0.0: equal as a float, different bytes
    ta, tb = c.get_soa_t(a), c.get_soa_t(b)
    assert ta is not tb and len(c._soa_t) == 2
    cp.testing.assert_array_equal(tb, b.T)


def test_canonical_copy_is_private(monkeypatch):
    _gpu_or_skip()
    c = _cache(monkeypatch, "1")
    a = cp.ones((4, 3), dtype=cp.float32)
    t = c.get_soa_t(a)
    a[...] = 7.0  # the caller reusing its buffer must not change what the cache holds
    cp.testing.assert_array_equal(t, cp.ones((3, 4), dtype=cp.float32))
    t2 = c.get_soa_t(a)
    cp.testing.assert_array_equal(t2, cp.full((3, 4), 7.0, dtype=cp.float32))


def test_opt_out_keeps_pointer_keys(monkeypatch):
    _gpu_or_skip()
    c = _cache(monkeypatch, "0")
    base = cp.arange(12, dtype=cp.float32).reshape(3, 4)
    for _ in range(3):
        c.get_soa_t(base.copy())
    assert len(c._soa_t) == 3


def _bytes_of(x):
    if isinstance(x, cp.ndarray):
        return [cp.asnumpy(x).tobytes()]
    if isinstance(x, (tuple, list)):
        return [b for y in x for b in _bytes_of(y)]
    return [repr(x).encode()]


def test_tables_bytewise_equal_with_and_without_canonicalisation(monkeypatch):
    """Per-step snapshot copies give bitwise the same tables whether or not the cache canonicalises them."""
    _gpu_or_skip()
    ncells, nedges = 40, 70
    rng = cp.random.RandomState(0)
    coe = rng.randint(0, ncells, size=(nedges, 2)).astype(cp.int32)
    inv_dc = (rng.rand(nedges).astype(cp.float32) + 0.5)
    mat = rng.rand(nedges, 6).astype(cp.float32)
    outs = {}
    for canon in ("0", "1"):
        c = _cache(monkeypatch, canon)
        got = []
        for _ in range(4):  # one fresh snapshot copy per "step"
            got.append(_bytes_of(c.get_coe_topo_soa(coe.copy(), ncells, nedges)))
            got.append(_bytes_of(c.get_coe_soa(coe.copy(), inv_dc.copy(), ncells, nedges)))
            got.append(_bytes_of(c.get_soa_t(mat.copy())))
        outs[canon] = got
        if canon == "1":
            assert len(c._soa_t) == 1 and len(c._coe_topo) == 1
    assert outs["0"] == outs["1"]
