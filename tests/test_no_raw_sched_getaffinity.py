"""os.sched_getaffinity exists on Linux only; macOS (Metal) raises AttributeError.

Every caller in woof/ and components/ reads the CPU count through woof.hex.cpu_budget.affinity_cpus (or the set
through affinity_cpu_set), which falls back to os.cpu_count().  This fails when a raw call appears elsewhere.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HELPER = "woof/hex/cpu_budget.py"
#: Standalone runner that imports no woof module (see its docstring): it repeats the guarded call.
STANDALONE = {"woof/earth2_runner.py"}
#: Stand-alone recording scripts; each call there must sit behind hasattr or a try.
TOOLS = "components/hex/tools/"
CALL = re.compile(r"os\.sched_getaffinity\(|\bgetattr\(os, ['\"]sched_getaffinity")


def _calls():
    for base in ("woof", "components"):
        for path in sorted((ROOT / base).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if "/tests/" in rel or rel == HELPER:
                continue
            lines = path.read_text(errors="replace").splitlines()
            for number, line in enumerate(lines):
                if CALL.search(line) and not line.lstrip().startswith("#"):
                    yield rel, number + 1, line, lines[number - 1] if number else ""


def test_no_raw_sched_getaffinity_outside_the_helper():
    bad = []
    for rel, number, line, before in _calls():
        if rel in STANDALONE:
            assert "hasattr(os" in line, (rel, number)
        elif rel.startswith(TOOLS):
            if "hasattr(os" not in line and before.strip() != "try:":
                bad.append(f"{rel}:{number}")
        else:
            bad.append(f"{rel}:{number}")
    assert not bad, "use woof.hex.cpu_budget.affinity_cpus / affinity_cpu_set instead of os.sched_getaffinity: " + ", ".join(bad)


def test_the_set_helper_returns_none_without_an_affinity_call(monkeypatch):
    import os

    from woof.hex import cpu_budget

    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    assert cpu_budget.affinity_cpu_set() is None
    assert cpu_budget.affinity_cpus() == max(1, os.cpu_count() or 1)
