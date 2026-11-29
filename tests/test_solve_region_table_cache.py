"""SolveRegionKernels' descriptor-table cache (WOOF_HEX_HALO_TABLE_CACHE) on CUDA and on Metal, run on the host
with a numpy stand-in for the card.

THE LEAK THIS GUARDS (hex Great Lakes 3 km VR case on Metal, 2026-11-29): a table is keyed by the addresses it
holds; MLX gives a step's new arrays new addresses, so on Metal the key almost never repeats across steps and the
8192-entry cache only filled (each entry two facade storages).  Metal keeps 256; CUDA keeps 8192 as before.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import cuda_solve_region_v841 as solve_region
from woof.hex.speed_words import TABLE_CACHE_ENTRIES


def _kernels(monkeypatch, backend_name):
    from woof import backend
    monkeypatch.setattr(backend, "active", lambda: backend_name)
    monkeypatch.setattr(solve_region, "_cp", lambda: SimpleNamespace(asarray=np.asarray, int64=np.int64))
    monkeypatch.delenv("WOOF_HEX_HALO_TABLE_CACHE", raising=False)
    return solve_region.SolveRegionKernels(object())


def _rows(step):
    """One step's table: two fields at addresses that move every step, as MLX hands them out."""
    return [(1 << 30 | step * 4096, 55, 28310, 28309, 0), (1 << 31 | step * 4096, 55, 28310, 28309, 0)]


@pytest.mark.parametrize("backend_name, kept", [("mlx", 256), ("cuda", TABLE_CACHE_ENTRIES)])
def test_the_cache_is_bounded_per_backend(monkeypatch, backend_name, kept):
    kernels = _kernels(monkeypatch, backend_name)
    steps = kept + 300
    for step in range(steps):
        table = kernels.table(_rows(step))
        assert table.tolist() == [list(row) for row in _rows(step)]
    assert len(kernels._lru) == kept
    assert kernels.table_uploads == steps


@pytest.mark.parametrize("backend_name", ["mlx", "cuda"])
def test_a_repeated_table_is_a_hit(monkeypatch, backend_name):
    kernels = _kernels(monkeypatch, backend_name)
    first = kernels.table(_rows(1))
    for step in range(100):
        kernels.table(_rows(1000 + step))
    assert kernels.table(_rows(1)) is first
    assert kernels.table_uploads == 101
