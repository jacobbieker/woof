"""The facades' hostAlloc registry under concurrent ensemble members.

Ordinary concurrent members allocate and free page-locked host blocks on their own threads while other members'
launches read the registry. A reader that iterated the live dict failed a Metal 8-member ensemble with "dictionary
changed size during iteration" (2026-12-13). These tests hammer the registry from several threads and require no
reader or writer to raise.
"""

from __future__ import annotations

import importlib
import importlib.util
import threading

import pytest


def _hammer(alloc, free, readers, *, writers=4, rounds=400, reader_threads=4):
    errors: list[BaseException] = []
    stop = threading.Event()

    def write():
        try:
            for _ in range(rounds):
                ptrs = [alloc(64) for _ in range(8)]
                for ptr in ptrs:
                    free(ptr)
        except BaseException as error:  # noqa: BLE001 - reported below
            errors.append(error)

    def read():
        try:
            while not stop.is_set():
                for reader in readers:
                    reader()
        except BaseException as error:  # noqa: BLE001 - reported below
            errors.append(error)

    readers_running = [threading.Thread(target=read) for _ in range(reader_threads)]
    writers_running = [threading.Thread(target=write) for _ in range(writers)]
    for thread in readers_running + writers_running:
        thread.start()
    for thread in writers_running:
        thread.join(timeout=120)
    stop.set()
    for thread in readers_running:
        thread.join(timeout=30)
    assert not errors, errors[:3]


def test_host_facade_registry_survives_concurrent_members():
    from woof.backend.hostfacade import cuda

    _hammer(cuda._host_alloc, cuda._free_host,
            [lambda: cuda._pointer_attributes(1)])
    assert not cuda._HOST_BLOCKS


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="the Metal facade needs MLX")
def test_metal_facade_registry_survives_concurrent_members():
    from woof.backend.facade import cuda

    before = set(cuda._HOST_BLOCKS)
    _hammer(cuda._host_alloc, cuda._free_host,
            [lambda: cuda._host_block_at(1)], writers=3, rounds=60)
    assert set(cuda._HOST_BLOCKS) == before


def _registry_with_a_finaliser_inside(cuda, monkeypatch, frees):
    """Two blocks in a registry that delivers ``_free_host(frees(first, second))`` in the middle of its first
    ``get`` or iteration, as Python delivers a finaliser. Returns ``(registry, first, second)``."""

    class Registry(dict):
        inner = None

        def deliver(self):
            if self.inner is not None:
                ptr, self.inner = self.inner, None
                cuda._free_host(ptr)

        def get(self, key, default=None):
            entry = super().get(key, default)
            self.deliver()
            return entry

        def items(self):
            for pair in super().items():
                self.deliver()
                yield pair

    registry = Registry()
    monkeypatch.setattr(cuda, "_HOST_BLOCKS", registry)
    # its own lock of the same kind: a thread this test catches waiting leaves it held
    monkeypatch.setattr(cuda, "_HOST_BLOCKS_LOCK", type(cuda._HOST_BLOCKS_LOCK)())
    first, second = cuda._host_alloc(64), cuda._host_alloc(64)
    registry.inner = frees(first, second)
    return registry, first, second


def _in_a_thread(call):
    """``call()`` on a thread of its own, so a deadlock fails the test instead of hanging it."""
    done, errors = [], []

    def run():
        try:
            done.append(call())
        except BaseException as error:  # noqa: BLE001 - reported below
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "the finaliser waited for the lock its own thread holds"
    assert not errors, errors
    return done[0]


def _facade(name):
    if name == "metal" and importlib.util.find_spec("mlx") is None:
        pytest.skip("the Metal facade needs MLX")
    return importlib.import_module({"host": "woof.backend.hostfacade.cuda", "metal": "woof.backend.facade.cuda"}[name])


@pytest.mark.parametrize("facade", ["host", "metal"])
@pytest.mark.parametrize("same", [False, True])
def test_a_free_survives_a_finaliser_inside_it(monkeypatch, facade, same):
    cuda = _facade(facade)
    registry, first, second = _registry_with_a_finaliser_inside(
        cuda, monkeypatch, lambda a, b: a if same else b)
    _in_a_thread(lambda: cuda._free_host(first))
    assert set(registry) == ({second} if same else set())


@pytest.mark.parametrize("facade", ["host", "metal"])
def test_a_reader_never_iterates_the_live_registry(monkeypatch, facade):
    cuda = _facade(facade)
    registry, first, _second = _registry_with_a_finaliser_inside(cuda, monkeypatch, lambda a, b: b)
    pairs = _in_a_thread(cuda._host_blocks)
    assert [ptr for ptr, _ in pairs] == [first] == list(registry), "the block freed meanwhile is left out"
    assert pairs[0][1] is registry[first]


def test_a_reader_survives_the_collector_inside_it(monkeypatch):
    """A collection that frees a block, started at each of the read's first 59 allocations in turn. On Python 3.11
    ``tuple(items())`` raised "dictionary changed size during iteration" here; from 3.12 a collection waits."""
    import gc

    from woof.backend.hostfacade import cuda

    class Cycle:
        def __init__(self, registry, ptr):
            self.registry, self.ptr, self.me = registry, ptr, self

        def __del__(self):
            self.registry.pop(self.ptr, None)

    old, collecting = gc.get_threshold(), gc.isenabled()
    gc.freeze()     # collect only what this test makes
    try:
        for size in (5, 20, 400):
            for allocation in range(1, 60):
                registry = {ptr: object() for ptr in range(1, size)}
                monkeypatch.setattr(cuda, "_HOST_BLOCKS", registry)
                gc.collect()
                gc.disable()
                Cycle(registry, 2)
                gc.set_threshold(gc.get_count()[0] + allocation)
                gc.enable()
                pairs = cuda._host_blocks()
                gc.set_threshold(*old)
                assert {ptr for ptr, _ in pairs} >= set(range(1, size)) - {2}
                assert all(block is not None for _, block in pairs)
    finally:
        (gc.enable if collecting else gc.disable)()
        gc.set_threshold(*old)
        gc.unfreeze()


def test_the_cpu_backends_pinned_memory_is_registered_as_long_as_an_array_holds_it():
    """A tiled run's host store asks ``pointerGetAttributes`` whether its memory is page-locked, and stopped."""
    import gc

    import numpy as np
    from woof.backend.hostfacade import cuda
    memory = cuda.alloc_pinned_memory(64)
    address = memory.ptr
    values = np.frombuffer(memory, dtype=np.float32, count=16).reshape(4, 4)[1:]
    values[...] = 3.0
    del memory
    gc.collect()
    assert cuda.runtime.pointerGetAttributes(address + 16).type == cuda.runtime.memoryTypeHost
    assert float(values.sum()) == 36.0
    del values
    gc.collect()
    assert address not in cuda._HOST_BLOCKS
