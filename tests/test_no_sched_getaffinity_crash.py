"""macOS has no os.sched_getaffinity; paths that counted CPUs through it crashed there."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOUCHED = [
    "components/hex/tests/bench_projected_intermediate.py",
    "components/hex/tests/mpas_convective_rrfs_native_witness.py",
    "components/hex/tests/replay_rrfs_mpassit.py",
    "components/hex/tests/rrfs_gfl/native_repeat.py",
    "components/hex/tests/rrfs_native_failure.py",
    "components/hex/tools/bench/history_replay/ceilings.py",
    "components/hex/tools/bench/history_replay/replay.py",
    "components/hex/tools/bench_contract.py",
    "components/hex/tools/native_physics_reference/rrfs/cache_cases.py",
    "components/hex/tools/native_physics_reference/rrfs/create_region_reference.py",
    "components/hex/tools/native_physics_reference/rrfs/measure_dycore.py",
    "components/hex/tools/native_physics_reference/rrfs/run_forecast.py",
    "components/hex/tools/native_physics_reference/rrfs/run_tables.py",
    "tilestream/node_probe.py",
    "woof/hex/ad/record/chain.py",
]


@pytest.mark.parametrize("path", TOUCHED)
def test_every_call_is_guarded(path):
    for line in (ROOT / path).read_text().splitlines():
        if "os.sched_getaffinity(" in line:
            assert "hasattr(os, 'sched_getaffinity')" in line, line


def test_guard_expression_matches_linux_and_falls_back(monkeypatch):
    guard = "(os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else range(os.cpu_count() or 1))"
    if hasattr(os, "sched_getaffinity"):
        assert sorted(eval(guard)) == sorted(os.sched_getaffinity(0))
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    assert sorted(eval(guard)) == list(range(os.cpu_count() or 1))


def test_chain_check_and_core_plan_without_affinity(monkeypatch, tmp_path):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    from tilestream import node_probe
    assert node_probe.core_plan([]) == {} or node_probe.core_plan([])
    from woof.hex.ad.record import chain
    from woof.hex import cpu_budget
    assert cpu_budget.affinity_cpus() >= 1
    assert chain.affinity_cpus() >= 1
    (tmp_path / "recording" / "payloads").mkdir(parents=True)
    (tmp_path / "plan.json").write_text("{}")
    assert chain.check_payloads(tmp_path) == {"checked": 0, "bad": []}


@pytest.mark.parametrize("script", ["components/hex/tools/bench_contract.py"])
def test_script_compiles(script):
    compile((ROOT / script).read_text(), script, "exec")
