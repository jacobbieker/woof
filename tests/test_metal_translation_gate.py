"""Every kernel source woof ships translates to Metal, or is named with the reason (tools/metal_translation_gate.py).

Needs libclang and no Metal device, so a new kernel Metal cannot take fails on a CUDA host.
"""
import json
import os

import pytest

from tools import metal_translation_gate as gate


@pytest.fixture(scope="module")
def units():
    return gate.composed()


def test_every_shipped_kernel_translates_to_metal(units):
    pytest.importorskip("clang.cindex", reason="the translator needs libclang (pip install libclang)")
    everything = units + gate.standalone(gate.uncovered(units))
    passed = set(json.loads(gate.PASSED.read_text())["passed"])
    todo = {gate.record_digest(u): u for u in everything}
    bad = gate.failures([u for key, u in todo.items() if key not in passed], min(8, (os.cpu_count() or 2) // 2))
    assert not bad, "\n".join(f"{key}: {error[:400]}" for key, error in bad.items())


def test_the_unchecked_files_are_named_and_still_exist(units):
    rows = gate.unlisted()
    missing = gate.uncovered(units)
    stale = sorted({row for row in rows if not row.startswith("hex:")} - set(missing))
    assert not stale, f"composed or gone, so take them off {gate.UNLISTED.name}: {stale}"
    assert all(reason.strip() for reason in rows.values())
