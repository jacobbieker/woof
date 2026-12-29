"""The Metal loader's list of sources still to be read, taken by two threads at once.

THE BREAKAGE: translations take turns, but a hex forecast registers a rewritten source (uncontracted_derivative)
outside that lock, while the prefetch thread translates.  Each copied the pending list, read the source and removed
its entry; the second removal raised ValueError ("list.remove(x): x not in list"), which stops a
forecast's own compile.  A barrier in the copy makes both threads hold the entry; no Metal device is needed.
"""
import threading
from concurrent.futures import ThreadPoolExecutor

from woof.backend.metal import loader

SOURCE = "text of the registered source"


class _Pending(list):
    """Iterating (what ``list(pending)`` does) waits until both threads hold a copy."""

    barrier = threading.Barrier(2, timeout=30)

    def __iter__(self):
        entries = [self[i] for i in range(len(self))]
        self.barrier.wait()
        return iter(entries)


def test_two_threads_read_one_pending_source(monkeypatch):
    monkeypatch.setattr(loader, "_UNCONTRACTED_SOURCES", set())
    monkeypatch.setattr(loader, "_UNCONTRACTED_PENDING", _Pending([(__name__, "SOURCE")]))
    with ThreadPoolExecutor(2) as pool:
        asked = [pool.submit(loader._uncontracted, SOURCE) for _ in range(2)]
        assert [one.result() for one in asked] == [True, True]
    assert len(loader._UNCONTRACTED_PENDING) == 0
