"""The facades' hostAlloc registry under concurrent ensemble members.

Ordinary concurrent members allocate and free page-locked host blocks on their own threads while other members'
launches read the registry. A reader that iterated the live dict failed a Metal 8-member ensemble with "dictionary
changed size during iteration" (2026-12-13). These tests hammer the registry from several threads and require no
reader or writer to raise.
"""

from __future__ import annotations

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


def _free_with_a_finaliser_inside(cuda, monkeypatch, same):
    """Free one block while the registry's own ``get`` delivers another free, as Python delivers a finaliser."""
    first, second = cuda._host_alloc(64), cuda._host_alloc(64)
    inner = first if same else second

    class Registry(dict):
        delivered = False

        def get(self, key, default=None):
            entry = super().get(key, default)
            if not self.delivered:
                self.delivered = True
                cuda._free_host(inner)
            return entry

    registry = Registry(cuda._HOST_BLOCKS)
    monkeypatch.setattr(cuda, "_HOST_BLOCKS", registry)
    # its own lock of the same kind: a thread this test catches waiting leaves it held
    monkeypatch.setattr(cuda, "_HOST_BLOCKS_LOCK", type(cuda._HOST_BLOCKS_LOCK)())
    errors = []

    def free():
        try:
            cuda._free_host(first)
        except BaseException as error:  # noqa: BLE001 - reported below
            errors.append(error)

    thread = threading.Thread(target=free, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "the finaliser waited for the lock its own thread holds"
    assert not errors, errors
    assert first not in registry and (second in registry) == same


@pytest.mark.parametrize("same", [False, True])
def test_host_facade_free_survives_a_finaliser_inside_it(monkeypatch, same):
    from woof.backend.hostfacade import cuda

    _free_with_a_finaliser_inside(cuda, monkeypatch, same)


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="the Metal facade needs MLX")
@pytest.mark.parametrize("same", [False, True])
def test_metal_facade_free_survives_a_finaliser_inside_it(monkeypatch, same):
    from woof.backend.facade import cuda

    _free_with_a_finaliser_inside(cuda, monkeypatch, same)
