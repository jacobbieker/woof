"""The bounded process-wide caches filled by several threads at once.

THE BREAKAGE (28 Dec 2026, free-threaded 3.15, four threads, no card): a cache that looked an entry up and moved it to
the end, or evicted ``next(iter(cache))``, without a lock raised KeyError ("another thread evicted it") or RuntimeError
("dictionary changed size during iteration"); the pinned slab pool raised IndexError.  The same steps can interleave on
a build with the GIL, only far less often.
"""
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ad.regional import cases
from woof.hex import turbo_controls
from woof.ingest import horiz, water_temperature

THREADS = 4
MASKS = [np.arange(16).reshape(4, 4) % k == 0 for k in range(2, 14)]
CP = SimpleNamespace(asarray=np.asarray, cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0)))


def _hammer(call, rounds):
    barrier = threading.Barrier(THREADS)

    def work(rank):
        barrier.wait()
        for i in range(rounds):
            call(rank, i)

    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(THREADS) as pool:
            for done in [pool.submit(work, rank) for rank in range(THREADS)]:
                done.result()
    finally:
        sys.setswitchinterval(before)


@pytest.mark.parametrize("name", ["cached_uint64_table", "cached_int32_array"])
def test_pointer_tables(name, monkeypatch):
    monkeypatch.setattr(turbo_controls, "_TABLE_CACHE_LIMIT", 8)
    table = getattr(turbo_controls, name)

    def call(_rank, i):
        assert int(table(CP, (i % 11,))[0]) == i % 11

    _hammer(call, 20000)


def test_inland_water_labels():
    want = [horiz.inland_water_targets(mask) for mask in MASKS]

    def call(rank, i):
        k = (i + rank) % len(MASKS)
        assert np.array_equal(horiz.inland_water_targets(MASKS[k]), want[k])

    _hammer(call, 1500)


def test_surface_component_labels():
    def call(rank, i):
        water_temperature.label_surface_components(MASKS[(i + rank) % 12], MASKS[(i + rank + 3) % 12])

    _hammer(call, 1500)


def test_pinned_slab_pool(monkeypatch):
    monkeypatch.setattr(cases, "_PINNED_SLAB_POOL", [])
    held, lock = set(), threading.Lock()

    def call(_rank, _i):
        slab = cases.borrow_pinned_slab()
        slab._pm = slab._pm or object()
        with lock:
            assert id(slab) not in held, "one slab lent to two callers"
            held.add(id(slab))
        with lock:
            held.remove(id(slab))
        if not cases._PINNED_SLAB_POOL:         # keep at most one or two slabs, so borrowers meet over the last one
            cases.return_pinned_slab(slab)

    _hammer(call, 20000)
