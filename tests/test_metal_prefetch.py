"""The compile prefetch: a run records its units; the next builds them ahead, the same."""

import importlib.util
import json
import os
import subprocess
import sys
import time

import pytest

needs_mlx = pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs mlx (Apple silicon)")

_SLOW_FAKE = r'''
import sys, threading, time, types
from woof.backend.metal import ext, loader, prefetch
started, first = [], threading.Event()
class Fake:
    def build_ahead(self, key, msl, kernels, mode):
        started.append(key); first.set(); time.sleep(120)
    def stop_building(self):
        time.sleep(0.5); print("started", len(started), flush=True)
ext.load = lambda: Fake()
loader.translate_unit = lambda name, source, **k: types.SimpleNamespace(key=name * 24, msl=source)
loader._with_nonce = lambda unit: unit
root = prefetch.plan_root()
rows = {}
for n in range(6):
    text = f"// unit {n}"
    prefetch._store_source(root, prefetch._digest(text), text)
    rows[str(n)] = dict(unit=str(n), name=str(n), source=prefetch._digest(text), options=[], kernels=["k"])
prefetch._state["plan"], prefetch._state["entries"] = root / "plan.json", rows
prefetch.start()
assert first.wait(60)
time.sleep(0.5)
sys.exit(7)
'''


def test_exit_leaves_a_slow_compile_and_drops_the_queue(tmp_path):
    """A finished forecast waited 12 minutes at exit for Apple's compiler, holding the GPU's lock."""
    env = dict(os.environ, WOOF_METAL_PLAN_DIR=str(tmp_path), WOOF_METAL_PREFETCH_WORKERS="2",
               WOOF_METAL_DYLIB_MAX_KERNELS="0")
    done = subprocess.run([sys.executable, "-c", _SLOW_FAKE], env=env, timeout=100, capture_output=True, text=True)
    assert done.returncode == 7, done.stderr
    assert done.stdout.split() == ["started", "2"]

_SCRIPT = r'''
import json, sys, time
import numpy as np
import woof, cupy as cp
from woof.backend.metal import prefetch
src = """extern "C" __global__ void scale(float* x, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * s + 1.0f;
}
extern "C" __global__ void shift(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] - 0.25f;
}"""
first = cp.RawModule(code="// unit one\n" + src)
second = cp.RawModule(code="// unit two\n" + src)
deadline = time.monotonic() + 120
while prefetch.status()["queued"] and sum(prefetch.status()[k] for k in ("built", "failed")) < prefetch.status()["queued"]:
    if time.monotonic() > deadline:
        break
    time.sleep(0.1)
status = prefetch.status()
x = cp.asarray(np.linspace(0, 1, 1000, dtype=np.float32))
for m in (first, second):
    m.get_function("scale")((4,), (256,), (x, np.float32(1.5), np.int32(1000)))
    m.get_function("shift")((4,), (256,), (x, np.int32(1000)))
print(json.dumps({"status": status, "words": x.get().view(np.uint32).tolist()}))
'''


def _run(env):
    out = subprocess.run([sys.executable, "-c", _SCRIPT], env=env, check=True, timeout=600,
                         capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


@needs_mlx
def test_a_second_run_builds_the_first_runs_units_ahead_with_the_same_words(tmp_path):
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    env = dict(os.environ, WOOF_METAL_PLAN_DIR=str(tmp_path / "plans"))
    first = _run(env)
    assert first["status"]["queued"] == 0                 # nothing recorded yet
    plans = list((tmp_path / "plans").glob("*.json"))
    assert len(plans) == 1
    rows = json.loads(plans[0].read_text())
    assert sum(1 for r in rows if set(r["kernels"]) == {"scale", "shift"}) == 2
    second = _run(env)
    assert second["status"]["queued"] >= 2
    assert second["status"]["built"] >= 2 and second["status"]["failed"] == 0
    assert second["words"] == first["words"]
    off = _run(dict(env, WOOF_METAL_PREFETCH_WORKERS="0"))
    assert off["status"]["queued"] == 0 and off["words"] == first["words"]


_LEAVE = r'''
import sys, time
import numpy as np
import woof, cupy as cp
from woof.backend.metal import prefetch
body = "".join(f"    x[i] = sqrtf(fabsf(x[i] * {n}.5f + powf(fabsf(x[i]), 1.{n}f))) + expf(-x[i]);\n"
               for n in range(1, 60))
kernels = "".join(f'extern "C" __global__ void k{k}(float* x, int n) {{\n'
                  f"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i >= n) return;\n"
                  f"    x[i] += {k}.0f;\n{body}}}\n" for k in range(4))
if sys.argv[1] == "record":
    x = cp.asarray(np.linspace(0, 1, 1000, dtype=np.float32))
    for u in range(4):
        module = cp.RawModule(code=f"// unit {u}\n" + kernels)
        for k in range(4):
            module.get_function(f"k{k}")((4,), (256,), (x, np.int32(1000)))
    print(x.get().tobytes().hex())
else:
    cp.asnumpy(cp.arange(8) + 1)
    prefetch.start()
    time.sleep(float(sys.argv[1]))
    status = prefetch.status()
    print(status["queued"], status["built"] + status["failed"], time.time(), flush=True)
    sys.exit(7)
'''


@needs_mlx
def test_a_process_leaves_apples_compiler_running_without_a_crash(tmp_path):
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    env = dict(os.environ, WOOF_METAL_PLAN_DIR=str(tmp_path / "plans"),
               WOOF_METAL_PIPELINE_DIR=str(tmp_path / "pipelines"))

    def run(arg, **extra):
        return subprocess.run([sys.executable, "-c", _LEAVE, arg], env=dict(env, **extra), timeout=600,
                              capture_output=True, text=True)
    words = run("record")
    assert words.returncode == 0, words.stderr
    left, waits = 0, []
    for n in range(int(os.environ.get("WOOF_TEST_PREFETCH_EXITS", "4"))):
        # a fresh nonce: nothing is cached, so the exit falls inside a compile
        out = run(str(0.2 + 0.25 * (n % 8)), WOOF_METAL_COMPILE_NONCE=f"{tmp_path.name}-{os.getpid()}-{n}")
        assert out.returncode == 7, (n, out.returncode, out.stderr[-2000:])
        waits.append(time.time() - float(out.stdout.split()[-1]))
        queued, done = map(int, out.stdout.split()[-3:-1])
        assert queued == 4
        left += done < queued
    print("left", left, "of", len(waits), "exit seconds", [round(w, 1) for w in waits])
    assert left > 0                                       # some exit did leave a compile behind
    assert not list(tmp_path.glob("pipelines/*.partial"))
    assert run("record").stdout == words.stdout           # the caches still serve
