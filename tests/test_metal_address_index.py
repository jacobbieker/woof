"""The Metal facade's address table (woof.backend.facade._array): registrations, the sorted index, and their
removal when a storage dies or is rebound, exercised with stand-in storages so it runs without a GPU.

THE SLOWDOWN THIS GUARDS (hex Great Lakes 3 km VR case on Metal, 2026-11-29): every registration discarded the
sorted index and dead registrations were never removed, so each storages_holding call re-sorted every address
ever handed out.
"""

import gc

import pytest

from woof.backend.facade import _array


class _Buffer:
    def __init__(self, base):
        self.base = base


class _Storage:
    """What the table reads of a storage: its registered base, its size and its buffer."""

    __slots__ = ("_address", "nbytes", "arr", "__weakref__")

    def __init__(self, base, nbytes):
        self._address = base
        self.nbytes = nbytes
        self.arr = _Buffer(base)


@pytest.fixture
def table(monkeypatch):
    monkeypatch.setattr(_array, "_ADDRESSES", {})
    monkeypatch.setattr(_array, "_INDEX", [[], []])
    monkeypatch.setattr(_array, "_DEAD", _array.collections.deque())
    return _array


def _register(table, st):
    with table._ADDRESS_LOCK:
        table._register_locked(st._address, st)


def test_registrations_keep_the_index_sorted_and_current(table):
    stores = [_Storage(base, 64) for base in (5000, 1000, 9000, 3000)]
    for st in stores:
        _register(table, st)
    assert table._INDEX[0] == [1000, 3000, 5000, 9000]
    assert [ref() for ref in table._INDEX[1]] == sorted(stores, key=lambda st: st._address)
    found = table.storages_holding({1000, 3010, 9063, 9064, 42, 1064})
    assert {id(st) for st in found} == {id(stores[1]), id(stores[3]), id(stores[2])}


def test_a_dead_storage_leaves_the_table_without_a_lookup(table):
    keep = _Storage(2000, 64)
    _register(table, keep)
    for i in range(100):
        _register(table, _Storage(10_000 + 128 * i, 64))     # dies at once
    gc.collect()
    other = _Storage(1000, 8)
    _register(table, other)                                   # a registration reaps the dead
    assert sorted(table._ADDRESSES) == [1000, 2000] and table._INDEX[0] == [1000, 2000]
    assert not table._DEAD


def test_a_reused_base_keeps_its_new_registration(table):
    first = _Storage(4096, 64)
    _register(table, first)
    second = _Storage(4096, 128)                              # same address handed out again
    _register(table, second)
    del first
    gc.collect()
    assert table.storages_holding({4096 + 100}) == [second]
    assert table._INDEX[0] == [4096] and table._ADDRESSES[4096]() is second


def test_a_dead_entry_does_not_hide_the_live_buffer_below_it(table):
    live = _Storage(1000, 1000)                               # [1000, 2000)
    _register(table, live)
    inner = _Storage(1500, 16)
    _register(table, inner)
    inner._address = None                                     # rebound behind the table's back
    assert table.storages_holding({1600}) == [live]
    assert table._INDEX[0] == [1000]


def test_rebind_drops_the_old_registration(table):
    st = _Storage(7000, 64)
    _register(table, st)
    table._forget_storage(7000, st)
    assert table._INDEX[0] == [] and table._ADDRESSES == {}
    assert table.storages_holding({7000}) == []


def test_storage_at_finds_the_storage_and_skips_freed_or_rebound_ones(table, monkeypatch):
    from types import SimpleNamespace

    from woof.backend.metal import ext
    monkeypatch.setattr(ext, "load", lambda: SimpleNamespace(gpu_address=lambda arr: arr.base))
    low, high = _Storage(100_000, 256), _Storage(200_000, 256)
    _register(table, low)
    _register(table, high)
    assert table.storage_at(200_010) == (high, 10)
    assert table.storage_at(100_256) is None                  # past the end
    assert table.storage_at(99_999) is None
    high.arr = _Buffer(300_000)                               # rebound since its registration
    assert table.storage_at(200_010) is None
    assert table._INDEX[0] == [100_000]
