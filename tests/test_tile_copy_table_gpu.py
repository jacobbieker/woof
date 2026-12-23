"""A streamed step's kept copy parameters never outlive the arrays they serve.

The block copies' parameters, the page-locked answer and the slot classes are
kept between steps; the arrays are not.  These cases replace an array between
two copies, hand its memory to another array, and replace the registry.
"""

from __future__ import annotations

import ctypes
import weakref

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from conftest import requires_gpu
from tilestream import gather as G


def _plan(src, dst):
    copies = []
    for name in src:
        depth, ny, nx = src[name].shape
        half = nx // 2
        for x, width in ((0, half), (half, nx - half)):
            copies.append(G._FieldCopy(
                name, "mass", src[name].itemsize,
                G._memcpy_kind(G.is_device_array(src[name]), G.is_device_array(dst[name])),
                src[name].shape, dst[name].shape, 0, x, 1, x, ny, width, depth))
    return G.TilePlan("gather", None, copies, None, tuple(src))


def _case(seed=0):
    rng = np.random.default_rng(seed)
    src = {name: cp.asarray(rng.random((3, 5, 8), dtype=np.float32)) for name in ("a", "b")}
    dst = {name: cp.zeros((3, 7, 8), dtype=np.float32) for name in src}
    return src, dst


def _pinned(shape):
    """A page-locked array; skips on a backend that has none (WOOF_BACKEND=host)."""
    probe = np.frombuffer(cp.cuda.alloc_pinned_memory(16), np.float32)
    if not G.is_pinned(probe):
        pytest.skip("this backend has no page-locked host memory")
    return G.pinned_empty(shape, np.float32)


def _check(src, dst):
    cp.cuda.Device().synchronize()
    for name in src:
        want = np.zeros(dst[name].shape, np.float32)
        want[:, 1:6] = cp.asnumpy(src[name]) if G.is_device_array(src[name]) else src[name]
        assert cp.asnumpy(dst[name]).tobytes() == want.tobytes(), name


@requires_gpu
def test_an_array_swapped_between_steps_is_the_one_copied():
    src, dst = _case()
    plan = _plan(src, dst)
    plan.execute(src, dst)
    _check(src, dst)
    old = dst["b"]
    before = cp.asnumpy(old).tobytes()
    src["a"], dst["b"] = src["a"] + 1, cp.zeros_like(old)
    src["b"] = src["b"] * 2
    plan.execute(src, dst)
    _check(src, dst)
    assert cp.asnumpy(old).tobytes() == before


@requires_gpu
def test_a_new_array_at_a_freed_address_is_copied():
    src, dst = _case()
    plan = _plan(src, dst)
    plan.execute(src, dst)
    _check(src, dst)
    address = src.pop("a").data.ptr
    kept = []                   # the pool gives the block back to a request of its size
    for _ in range(64):
        fresh = cp.full((3, 5, 8), 7.0, dtype=np.float32)
        if fresh.data.ptr == address:
            break
        kept.append(fresh)
    assert fresh.data.ptr == address
    src["a"] = fresh
    plan.execute(src, dst)
    _check(src, dst)


@requires_gpu
def test_a_pinned_plan_follows_its_host_arrays_and_still_refuses_pageable():
    from tilestream.spec import plan_tiles

    n, tile_n, halo = 144, 48, 16
    spec = next(s for s in plan_tiles(n, n, tile_n, tile_n, halo=halo)
                if (s.i0, s.j0) == (tile_n, tile_n))        # no window edge on the domain's
    window = (slice(None), slice(spec.cj0, spec.cj0 + spec.cny),
              slice(spec.ci0, spec.ci0 + spec.cnx))
    whole = (slice(None), slice(spec.j0, spec.j1), slice(spec.i0, spec.i1))
    inner = (slice(None), slice(spec.j0 - spec.cj0, spec.j1 - spec.cj0),
             slice(spec.i0 - spec.ci0, spec.i1 - spec.ci0))
    rng = np.random.default_rng(3)
    plans = set()
    for _ in range(2):          # the second pass holds other arrays of the same kind
        store = {"t": _pinned((3, n, n))}
        tile = {"t": cp.zeros((3, spec.cny, spec.cnx), dtype=np.float32)}
        for _again in range(2):
            store["t"][:] = rng.random((3, n, n), dtype=np.float32)
            plan = G.make_plan(store, tile, spec, "gather")
            plan.execute(store, tile)
            cp.cuda.Device().synchronize()
            assert cp.asnumpy(tile["t"]).tobytes() == store["t"][window].tobytes()
            plans.add(id(plan))
        want = store["t"].copy()
        tile["t"] += 1
        want[whole] = cp.asnumpy(tile["t"])[inner]
        G.make_plan(tile, store, spec, "scatter").execute(tile, store)
        cp.cuda.Device().synchronize()
        assert store["t"].tobytes() == want.tobytes()
    assert len(plans) == 1
    with pytest.raises(G.PageableHostMemoryError):
        G.make_plan({"t": want}, tile, spec, "gather")


@requires_gpu
@pytest.mark.parametrize("home", ["host", "device"])
def test_replaced_ring_carriers_are_saved_and_patched(home):
    from tilestream import rings

    host = home == "host"
    empty = _pinned if host else lambda shape: cp.empty(shape, np.float32)
    kind = {"save": G._memcpy_kind(True, not host), "patch": G._memcpy_kind(not host, True)}
    shapes = {"a": (3, 5, 8), "b": (2, 5, 9)}
    # Two bands of "a", one of "b".
    bands = [("a", 0, 2), ("a", 6, 2), ("b", 4, 3)]
    views = [empty((shapes[n][0], 5, w)) for n, _x, w in bands]
    lists = {d: rings._BlockList(d, [(name, shape, [
        rings._Blk(view, shape, 4, kind[d], 0, x, 0, 0, 5, w, shape[0])
        for view, (n, x, w) in zip(views, bands) if n == name])
        for name, shape in shapes.items()]) for d in kind}
    stream = cp.cuda.get_current_stream()
    for seed in (1, 2):         # the second pass holds other arrays
        rng = np.random.default_rng(seed)
        first = {n: cp.asarray(rng.random(s, dtype=np.float32)) for n, s in shapes.items()}
        second = {n: cp.zeros(s, dtype=np.float32) for n, s in shapes.items()}
        lists["save"].execute(first, stream)
        lists["patch"].execute(second, stream)
        stream.synchronize()
        want = {n: np.zeros(s, np.float32) for n, s in shapes.items()}
        for n, x, w in bands:
            want[n][..., x:x + w] = cp.asnumpy(first[n])[..., x:x + w]
        for n in shapes:
            assert cp.asnumpy(second[n]).tobytes() == want[n].tobytes(), n
    with pytest.raises(rings.RingError, match="no longer holds"):
        lists["save"].execute({"a": first["a"]}, stream)


def test_the_table_holds_the_words_of_the_driver_struct():
    row = tuple(range(101, 114)) + (2,)
    table = G.CopyTable([row, row])
    assert len(table) == 2
    p = G._Memcpy3DParms.from_address(table._addresses[1])
    got = (p.srcPtr.pitch, p.srcPtr.xsize, p.srcPtr.ysize, p.srcPos.x, p.srcPos.y,
           p.dstPtr.pitch, p.dstPtr.xsize, p.dstPtr.ysize, p.dstPos.x, p.dstPos.y,
           p.extent.width, p.extent.height, p.extent.depth, p.kind)
    assert got == row
    assert (p.srcArray, p.srcPos.z, p.dstArray, p.dstPos.z) == (None, 0, None, 0)


def test_the_page_locked_answer_is_for_one_array_object(monkeypatch):
    asked = []
    monkeypatch.setattr(G, "is_pinned", lambda a: asked.append(id(a)) or True)
    memory = ctypes.create_string_buffer(64)
    first = np.frombuffer(memory, np.float32)
    assert G._known_pinned(first) and G._known_pinned(first)
    assert len(asked) == 1
    # Another array over the same memory.
    second = np.frombuffer(memory, np.float32)
    assert G.array_pointer(second) == G.array_pointer(first)
    assert G._known_pinned(second) and len(asked) == 2
    # An entry another object left under this array's id.
    third = np.frombuffer(memory, np.float32)
    G._PINNED[id(third)] = (weakref.ref(first), G.array_pointer(third))
    assert G._known_pinned(third) and len(asked) == 3
    key = id(first)
    del first
    assert key not in G._PINNED
    # A no is asked again.
    monkeypatch.setattr(G, "is_pinned", lambda a: asked.append(id(a)) or False)
    pageable = np.zeros(4, np.float32)
    assert not G._known_pinned(pageable) and not G._known_pinned(pageable)
    assert len(asked) == 5


def test_registry_rows_follow_a_replaced_registry(monkeypatch):
    from copy import deepcopy
    from woof import physics_registry as pr

    ask = lambda: pr.consumer_row_for_selector("microphysics", "native_column", value)
    rows = pr.consumer_rows_by_selector("microphysics", "native_column")
    value = next(iter(rows))
    assert ask() == rows[value]
    other = deepcopy(pr.registry_view())
    for option in other["components"]["microphysics"]["options"].values():
        option.get(pr.CONSUMER_ROWS_KEY, {}).pop("native_column", None)
    monkeypatch.setattr(pr, "_REGISTRY", other)
    assert ask() is None
    monkeypatch.undo()
    assert ask() == rows[value]


def test_an_unknown_slot_is_refused_every_time():
    from woof.io import restart
    for _ in range(2):
        with pytest.raises(restart.RestartManifestError):
            restart.classify_scratch_slot("no_such_slot")
