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
    address = src["a"].data.ptr
    del src["a"]
    kept = []                   # the pool gives the block back to a request of its size
    while True:
        fresh = cp.full((3, 5, 8), 7.0, dtype=np.float32)
        if fresh.data.ptr == address or len(kept) == 64:
            break
        kept.append(fresh)
    src["a"] = fresh
    plan.execute(src, dst)
    _check(src, dst)


@requires_gpu
def test_a_replaced_ring_carrier_is_saved_and_patched():
    from tilestream import rings

    band = G.pinned_empty((3, 5, 2), np.float32)
    kind = {"save": G._memcpy_kind(True, False), "patch": G._memcpy_kind(False, True)}
    lists = {d: rings._BlockList(d, [("a", (3, 5, 8), [
        rings._Blk(band, (3, 5, 8), 4, kind[d], 0, 6, 0, 0, 5, 2, 3)])]) for d in kind}
    stream = cp.cuda.get_current_stream()
    for seed in (1, 2):         # the second pass holds other arrays
        first, second = _case(seed)[0], {"a": cp.zeros((3, 5, 8), dtype=np.float32)}
        lists["save"].execute(first, stream)
        lists["patch"].execute(second, stream)
        stream.synchronize()
        want = np.zeros((3, 5, 8), np.float32)
        want[..., 6:] = cp.asnumpy(first["a"])[..., 6:]
        assert cp.asnumpy(second["a"]).tobytes() == want.tobytes()
    with pytest.raises(rings.RingError, match="no longer holds"):
        lists["save"].execute({}, stream)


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
