"""Address-keyed device caches stay bounded when callers pass fresh arrays.

A pointer table keyed by the addresses it carries never hits for arrays
allocated per call, so an unbounded cache grows (and, when it holds the
arrays, pins them) for the life of the process.  These check the bound and
that a served table still carries exactly the caller's addresses.
"""
from __future__ import annotations

import types

import numpy as np

from conftest import requires_gpu


def test_address_tables_keep_captured_entries_and_bound_the_rest(monkeypatch):
    from woof.core import device_cache

    tables = device_cache.AddressTables(4)
    built = []

    def build(key):
        built.append(key)
        return ("table", key)

    monkeypatch.setattr(device_cache, "_capturing", lambda: False)
    eager = tables.get(("eager",), lambda: build(("eager",)))
    monkeypatch.setattr(device_cache, "_capturing", lambda: True)
    # Served under capture: a graph now holds its address, so it is kept.
    assert tables.get(("eager",), lambda: build(("eager",))) is eager
    captured = tables.get(("graph",), lambda: build(("graph",)))
    monkeypatch.setattr(device_cache, "_capturing", lambda: False)
    for k in range(20):
        assert tables.get((k,), lambda: build((k,))) == ("table", (k,))
    assert len(tables) == 4 + 2
    assert tables.get(("eager",), lambda: build(("eager",))) is eager
    assert tables.get(("graph",), lambda: build(("graph",))) is captured
    assert built.count(("eager",)) == 1 and built.count(("graph",)) == 1
    # The most recent eager keys survive; the oldest were rebuilt on demand.
    assert tables.get((19,), lambda: build((19,))) == ("table", (19,))
    assert built.count((19,)) == 1
    assert tables.get((0,), lambda: build((0,))) == ("table", (0,))
    assert built.count((0,)) == 2


@requires_gpu
def test_urban_pointer_tables_are_bounded_and_exact():
    import cupy as cp

    from woof.core import urban_ucm

    urban_ucm._PTR_CACHE.clear()
    stable = [cp.zeros(8, dtype=cp.float32) for _ in range(3)]
    first = urban_ucm._pointer_table(stable)
    keep, keys = [], set()       # held, so every batch has fresh addresses
    for _ in range(3 * urban_ucm._PTR_CACHE_SIZE):
        fresh = [cp.zeros(8, dtype=cp.float32) for _ in range(3)]
        keep.append(fresh)
        keys.add(tuple(int(a.data.ptr) for a in fresh))
        table = urban_ucm._pointer_table(fresh)
        assert cp.asnumpy(table).tolist() == [int(a.data.ptr) for a in fresh]
        # The stable key stays hot, so it is never the one evicted.
        assert urban_ucm._pointer_table(stable) is first
    assert len(keys) > urban_ucm._PTR_CACHE_SIZE
    assert len(urban_ucm._PTR_CACHE) <= urban_ucm._PTR_CACHE_SIZE
    urban_ucm._PTR_CACHE.clear()


@requires_gpu
def test_mynnsfc_pointer_tables_are_bounded_and_exact():
    import cupy as cp

    from woof.core import mynnsfc_b66187f as mod

    sfc = mod.MynnSfcB66187f((2, 3), 3000.0)
    keep, keys = [], set()       # held, so every batch has fresh addresses
    for _ in range(3 * mod._TABLES_KEPT):
        fresh = [cp.zeros((2, 3), dtype=cp.float32) for _ in range(4)]
        keep.append(fresh)
        keys.add(tuple(int(a.data.ptr) for a in fresh))
        table = sfc._table(fresh)
        assert cp.asnumpy(table).tolist() == [int(a.data.ptr) for a in fresh]
    assert len(keys) > mod._TABLES_KEPT
    assert len(sfc._tables) <= mod._TABLES_KEPT


@requires_gpu
def test_dfi_constant_intervals_share_one_zero_plane_per_shape():
    import cupy as cp

    from woof.ingest import lateral_bc as lbc

    def interval(fill):
        fields = {}
        for name in ("u", "t"):
            sides = {}
            for side, shape in (("west", (3, 4)), ("east", (3, 4)),
                                ("south", (3, 5)), ("north", (3, 5))):
                sides[side] = lbc._DeviceSideBoundary(
                    cp.full(shape, fill, dtype=cp.float32),
                    cp.full(shape, 7.0, dtype=cp.float32))
            fields[name] = lbc._DeviceFieldBoundary(**sides)
        return lbc._DeviceBoundaryInterval(fields)

    state = types.SimpleNamespace(_dfi_boundary_start=0.0)
    cfg = types.SimpleNamespace(dfi_constant_bc=True)
    sources = [interval(k) for k in range(6)]
    served = [lbc._constant_dfi_interval(state, cfg, s) for s in sources]
    zeros = {}
    for k, device in enumerate(served):
        for field in device.fields.values():
            for side in ("west", "east", "south", "north"):
                got = getattr(field, side)
                assert float(cp.asnumpy(got.value).ravel()[0]) == k
                assert not np.any(cp.asnumpy(got.tendency))
                held = zeros.setdefault(tuple(got.tendency.shape), got.tendency)
                assert got.tendency is held
    assert len(zeros) == 2
    # A repeat of a served interval is the same wrapper, not a new one.
    assert lbc._constant_dfi_interval(state, cfg, sources[2]) is served[2]
    # The inactive path hands the interval back untouched.
    plain = interval(9)
    assert lbc._constant_dfi_interval(
        types.SimpleNamespace(), cfg, plain) is plain
