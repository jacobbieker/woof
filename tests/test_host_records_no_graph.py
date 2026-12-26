"""The CPU backend (WOOF_BACKEND=host) records no CUDA graph: every caller
launches its steps, and a caller that would record one is stopped by name.

Its begin_capture once ran the work and the graph then launched nothing, so
Noah-MP, nest forcing and river routing took a step and stood still without
an error.
"""

import re
import shutil
from pathlib import Path

import pytest

from test_host_backend import _run

ROOT = Path(__file__).resolve().parents[1]
needs_compiler = pytest.mark.skipif(not any(shutil.which(c) for c in ("clang++", "g++", "c++")),
                                    reason="the host backend needs a C++ compiler")

#: Files that call begin_capture without asking supports_graphs() themselves, and what stops them instead.
ASKS_ELSEWHERE = {
    "woof/core/wsm6.py": "physics_graph.graphs_allowed()",
    "woof/core/noahmp_runtime.py": "_backend_replays_array_ops()",
    "woof/grad/wrfplus/_tapegraph.py": "_real_cupy()",
    "woof/hex/multi_member.py": "wraps the callers' begin_capture in a lock",
}


def test_every_caller_that_records_a_graph_asks_the_backend_first():
    callers = {}
    for path in sorted((ROOT / "woof").rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        if name.startswith("woof/backend/") or "/validation/" in name or not re.search(r"\.begin_capture\(", text):
            continue
        callers[name] = text
    assert len(callers) >= 18, "the search finds the callers"
    missing = [n for n, t in callers.items() if n not in ASKS_ELSEWHERE and "supports_graphs" not in t]
    assert not missing, f"{missing} record a graph without asking woof.hip_backend.supports_graphs()"


@needs_compiler
def test_a_recording_is_refused_by_name(tmp_path):
    _run(tmp_path, '''
from woof.hip_backend import supports_graphs
assert not supports_graphs()
stream = cp.cuda.Stream(non_blocking=True)
x = cp.zeros(2)
try:
    with stream:
        stream.begin_capture()
        x += 1
except RuntimeError as error:
    assert "records no CUDA graph" in str(error)
else:
    raise AssertionError("begin_capture did not raise")
assert not stream.is_capturing() and x.get().tolist() == [0, 0]
''')


@needs_compiler
def test_direct_steps_run_at_every_launch(tmp_path):
    _run(tmp_path, '''
from woof.hip_backend import DirectSteps
x = cp.zeros(2)
def step():
    x[...] = x + 1
graph = DirectSteps(step)
assert x.get().tolist() == [0, 0]
outer, s = cp.cuda.get_current_stream(), cp.cuda.Stream()
with s:
    graph.launch(stream=s)
assert cp.cuda.get_current_stream() is outer
graph.launch()
assert x.get().tolist() == [2, 2]
''')


@needs_compiler
def test_the_device_and_copy_calls_a_forecast_makes(tmp_path):
    """History frames copy on a stream, and RRTMG asks for the shared memory limit: each once stopped a CPU forecast."""
    _run(tmp_path, '''
a, b = cp.arange(6.0), cp.zeros(6)
b.data.copy_from_device_async(a.data, a.nbytes, stream=cp.cuda.Stream())
assert (b == a).all()
rt = cp.cuda.runtime
assert (rt.deviceGetAttribute(rt.cudaDevAttrMaxSharedMemoryPerBlockOptin, 0)
        == cp.cuda.Device().attributes["MaxSharedMemoryPerBlockOptin"])
''')
