"""The host backend (WOOF_BACKEND=host): CUDA units built as host C++.

Breakage this prevents: a block's threads that synchronise must see each
other's shared-memory writes (fibers, woof/backend/host/rt.h), warp
collectives must exchange lanes, atomics must hold across blocks that run
on several workers at once, binary32 arithmetic must be CUDA's
--fmad=false words (nothing contracted) with subnormals flushed exactly in
-ftz=true units, and ``import cupy`` must hand out arrays that woof's
``isinstance(x, np.ndarray)`` checks treat as device arrays, as CuPy's.
Each probe runs in a fresh process, because the backend is chosen once per
process.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    not any(shutil.which(c) for c in ("clang++", "g++", "c++")),
    reason="the host backend needs a C++ compiler")


def _run(tmp_path, body):
    env = dict(os.environ, WOOF_BACKEND="host", WOOF_HOST_CACHE=str(tmp_path / "cache"),
               WOOF_HOST_THREADS="4", CUDA_VISIBLE_DEVICES="-1")
    script = "import json, numpy as np, woof\nimport cupy as cp\nout = {}\n" + body + \
        "\nprint('RESULT ' + json.dumps(out))\n"
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env,
                          timeout=900)
    assert done.returncode == 0, done.stderr[-4000:]
    line = [ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):])


def test_import_cupy_is_a_facade_over_host_memory(tmp_path):
    out = _run(tmp_path, r'''
x = cp.arange(10, dtype=cp.float32)
out["facade"] = bool(cp.__woof_facade__)
out["device_not_numpy"] = isinstance(x, cp.ndarray) and not isinstance(x, np.ndarray)
out["cuda_interface"] = hasattr(x, "__cuda_array_interface__")
s = (x * 2 + 1).sum()
out["reduction_0d"] = isinstance(s, cp.ndarray) and s.shape == () and float(s) == 100.0
out["dispatch"] = isinstance(np.where(x > 3, x, 0), cp.ndarray)
h = cp.asnumpy(x); h[0] = 99
out["asnumpy_copies"] = type(h) is np.ndarray and float(x[0]) == 0.0
v = x.reshape(2, 5); v[0, 1] = 42
out["views_share"] = float(x[1]) == 42.0 and x.data.mem is v.data.mem
m = cp.ndarray((10,), cp.float32, memptr=x.data)
out["memptr"] = float(m[1]) == 42.0
''')
    assert all(out.values()), out


def test_barriers_shared_memory_warps_and_atomics(tmp_path):
    out = _run(tmp_path, r'''
src = r"""
extern "C" __global__ void blocksum(const float* x, float* out, int n) {
  __shared__ float s[256];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  s[threadIdx.x] = i < n ? x[i] : 0.0f;
  __syncthreads();
  for (int k = blockDim.x / 2; k > 0; k >>= 1) {
    if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = s[0];
}
extern "C" __global__ void warps(const float* x, float* sums, unsigned* ballots, int* count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = x[i];
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  unsigned b = __ballot_sync(0xffffffffu, x[i] > 0.5f);
  if ((threadIdx.x & 31) == 0) { sums[i / 32] = v; ballots[i / 32] = b; }
  atomicAdd(count, 1);
}
extern "C" __global__ void reverse(float* out) {
  extern __shared__ float buf[];
  buf[threadIdx.x] = (float)(blockIdx.x * 1000 + threadIdx.x);
  __syncthreads();
  out[blockIdx.x * blockDim.x + threadIdx.x] = buf[blockDim.x - 1 - threadIdx.x];
}
"""
mod = cp.RawModule(code=src)
rng = np.random.default_rng(0)
x = rng.random(1000, dtype=np.float32)
sums = cp.zeros(4, cp.float32)
mod.get_function("blocksum")((4,), (256,), (cp.asarray(x), sums, np.int32(1000)))
ref = [float(np.add.reduce(np.pad(x, (0, 24))[b * 256:(b + 1) * 256])) for b in range(4)]
out["blocksum"] = np.allclose(sums.get(), ref, rtol=1e-6)
x2 = rng.random(512, dtype=np.float32)
ws, wb, n = cp.zeros(16, cp.float32), cp.zeros(16, cp.uint32), cp.zeros(1, cp.int32)
mod.get_function("warps")((4,), (128,), (cp.asarray(x2), ws, wb, n))
out["shuffle"] = np.allclose(ws.get(), x2.reshape(16, 32).sum(1), rtol=1e-6)
out["ballot"] = [int(b) for b in wb.get()] == [
    sum(1 << l for l in range(32) if x2[w * 32 + l] > 0.5) for w in range(16)]
out["atomics"] = int(n.get()[0]) == 512
r = cp.zeros(64 * 64, cp.float32)
mod.get_function("reverse")((64,), (64,), (r,), shared_mem=64 * 4)
expect = np.array([b * 1000 + 63 - t for b in range(64) for t in range(64)], np.float32)
out["dynamic_shared"] = bool((r.get() == expect).all())
''')
    assert all(out.values()), out


def test_a_kernel_named_as_a_library_function_is_the_units_own(tmp_path):
    """glibc still exports ``advance`` and ``step``; the launch called them instead and never returned."""
    out = _run(tmp_path, r'''
mod = cp.RawModule(code=r"""
extern "C" __global__ void advance(int* x, int* n) { x[threadIdx.x] += 1; if (threadIdx.x == 0) n[0] += 60; }
extern "C" __global__ void step(const int* x, int* y) { y[threadIdx.x] = 2 * x[threadIdx.x]; }
""")
x, y, n = cp.zeros(64, cp.int32), cp.zeros(64, cp.int32), cp.zeros(1, cp.int32)
mod.get_function("advance")((1,), (64,), (x, n))
mod.get_function("step")((1,), (64,), (x, y))
out["advance"] = bool((x.get() == 1).all()) and int(n.get()[0]) == 60
out["step"] = bool((y.get() == 2).all())
''')
    assert all(out.values()), out


def test_an_unroll_hint_without_a_loop_is_left_out(tmp_path):
    """clang refused the whole unit for one stray hint, so MYNN 4.8.0 did not run on the CPU backend."""
    out = _run(tmp_path, r'''
mod = cp.RawModule(code=r"""
extern "C" __global__ void total(int* x) {
#pragma unroll 1
  int top = 0;
#pragma unroll 1
  for (int k = 0; k < 5; ++k) top += k;
  x[0] = top;
}
""")
x = cp.zeros(1, cp.int32)
mod.get_function("total")((1,), (1,), (x,))
out["total"] = int(x.get()[0]) == 10
''')
    assert all(out.values()), out


def test_a_warp_collective_waits_for_the_lanes_its_mask_names(tmp_path):
    """The lanes that voted yes shuffle among themselves while the rest of the warp is at the next vote, or has left it
    for the block barrier.  The mask was ignored, so TEMPO's column sort read the vote as its place in the list and
    wrote outside it: the process died."""
    out = _run(tmp_path, r'''
src = r"""
__device__ int place(int* counter, bool pred) {
  unsigned mask = __ballot_sync(0xffffffffu, pred);
  if (!pred) return -1;
  int lane = threadIdx.x & 31, leader = __ffs(mask) - 1, base = 0;
  if (lane == leader) base = atomicAdd(counter, __popc(mask));
  base = __shfl_sync(mask, base, leader);
  return base + __popc(mask & ((1u << lane) - 1u));
}
extern "C" __global__ void sort2(const int* kind, int* cursors, int* slot, int n) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int a = place(&cursors[0], c < n && kind[c] == 0);
  int b = place(&cursors[1], c < n && kind[c] == 1);
  if (c < n) slot[c] = a >= 0 ? a : b;
}
extern "C" __global__ void aside(int* all, int* sum) {
  unsigned mask = 0x0000ff00u;
  int lane = threadIdx.x & 31, v = lane;
  if ((mask >> lane) & 1u) {
    all[threadIdx.x] = __all_sync(mask, lane >= 8) && !__any_sync(mask, lane >= 16);
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
  }
  __syncthreads();
  sum[threadIdx.x] = v;
}
"""
mod = cp.RawModule(code=src)
kind = np.random.default_rng(3).integers(0, 3, 500).astype(np.int32)
cursors, slot = cp.asarray(np.array([0, 1000], np.int32)), cp.full(500, -7, cp.int32)
mod.get_function("sort2")((4,), (128,), (cp.asarray(kind), cursors, slot, np.int32(500)))
slot = slot.get()
for b, first in ((0, 0), (1, 1000)):
    out[f"bucket{b}"] = sorted(slot[kind == b].tolist()) == list(range(first, first + int((kind == b).sum())))
out["others"] = bool((slot[kind == 2] == -1).all())
every, total = cp.zeros(64, cp.int32), cp.zeros(64, cp.int32)
mod.get_function("aside")((1,), (64,), (every, total))
lane = np.arange(64) % 32
named = (lane >= 8) & (lane < 16)
out["votes"] = bool((every.get() == named).all())
out["sums"] = bool((total.get() == np.where(named, sum(range(8, 16)), lane)).all())
''')
    assert all(out.values()), out


def test_binary32_words(tmp_path):
    out = _run(tmp_path, r'''
src = r"""
extern "C" __global__ void k(const float* a, const float* b, const float* c, float* r) {
  r[0] = a[0] * b[0] + c[0];          // never contracted
  r[1] = a[1] * b[1];                 // subnormal product
  float q; asm("mul.rn.f32 %0, %1, %2;" : "=f"(q) : "f"(a[1]), "f"(b[1])); r[2] = q;
  r[3] = fminf(-0.0f, 0.0f);
  r[4] = fmaxf(-0.0f, 0.0f);
  float m; asm("min.f32 %0, %1, %2;" : "=f"(m) : "f"(0.0f), "f"(c[1])); r[5] = m;
}
"""
a = np.array([1.1, 1e-20], np.float32); b = np.array([1.3, 1e-20], np.float32)
c = np.array([-(np.float32(1.1) * np.float32(1.3)), 1e-40], np.float32)
for label, opts in (("ftz", ("-std=c++17",)), ("keep", ("-std=c++17", "--ftz=false"))):
    r = cp.zeros(6, cp.float32)
    cp.RawModule(code=src, options=opts).get_function("k")((1,), (1,), (cp.asarray(a), cp.asarray(b), cp.asarray(c), r))
    out[label] = [float(v) for v in r.get()] + [bool(np.signbit(r.get()[3])), bool(np.signbit(r.get()[4]))]
''')
    sub = float(__import__("numpy").float32(1e-20) * __import__("numpy").float32(1e-20))
    for label in ("ftz", "keep"):
        assert out[label][0] == 0.0, out           # a*b+c with c = -(a*b): no FMA
        assert out[label][2] == sub, out           # PTX without .ftz keeps subnormals
        assert out[label][5] == 0.0, out           # PTX min.f32 orders a subnormal above +0
        assert out[label][6] is True and out[label][7] is False, out   # -0 < +0
    assert out["ftz"][1] == 0.0, out
    assert out["keep"][1] == sub, out


def test_launch_errors_are_raised_and_the_pool_recovers(tmp_path):
    out = _run(tmp_path, r'''
from woof.backend.host.loader import LaunchError
src = r"""
extern "C" __global__ void trap(int* x) { if (threadIdx.x == 3) __trap(); x[threadIdx.x] = 1; }
extern "C" __global__ void split(int* x) { if (threadIdx.x < 16) __syncthreads(); else __syncwarp(); x[0] = 1; }
extern "C" __global__ void ok(int* x) { x[blockIdx.x * blockDim.x + threadIdx.x] = 7; }
"""
mod = cp.RawModule(code=src)
for name in ("trap", "split"):
    try:
        mod.get_function(name)((2,), (32,), (cp.zeros(64, cp.int32),))
        out[name] = "no error"
    except LaunchError as exc:
        out[name] = str(exc)
y = cp.zeros(64, cp.int32)
mod.get_function("ok")((2,), (32,), (y,))
out["recovered"] = bool((y.get() == 7).all())
''')
    assert "__trap" in out["trap"], out
    assert "deadlock" in out["split"], out
    assert out["recovered"], out


def test_elementwise_and_reduction_kernels(tmp_path):
    out = _run(tmp_path, r'''
ek = cp.ElementwiseKernel("float32 a, float32 b", "float32 c", "c = a * b + 1.0f", "ew")
x = cp.arange(8, dtype=cp.float32)
out["elementwise"] = [float(v) for v in ek(x, x).get()]
rk = cp.ReductionKernel("T x", "T y", "x", "a + b", "y = a", "0", "rsum")
out["reduction"] = int(rk(cp.arange(100, dtype=cp.int32)))
''')
    assert out["elementwise"] == [float(i * i + 1) for i in range(8)], out
    assert out["reduction"] == 4950, out


def test_broadcast_to_is_as_writeable_as_cupys(tmp_path):
    """cp.broadcast_to's view is writeable, as CuPy's is (NumPy's never
    is): a field made as ascontiguousarray(broadcast_to(x, shape)) takes
    a later write (initialize_physics' surface fields, then
    initialize_wrfinput_physics's XLAND)."""
    out = _run(tmp_path, r'''
x = cp.asarray(np.ones((3, 4)))
f = cp.ascontiguousarray(cp.broadcast_to(x, (3, 4)))
f[...] = 2.0
out["same"] = float(x.sum())
b = cp.broadcast_to(cp.arange(4.0), (3, 4))
out["shape"] = list(b.shape)
out["row"] = [float(v) for v in cp.ascontiguousarray(b)[2].get()]
src = cp.arange(4.0)
e = cp.broadcast_to(src, (3, 4))
e[0, 1] = 7.0   # a write through the expanded view lands in the shared source
out["src"] = [float(v) for v in src.get()]
out["col"] = [float(v) for v in cp.ascontiguousarray(e)[:, 1].get()]
''')
    assert out["same"] == 24.0, out
    assert out["shape"] == [3, 4] and out["row"] == [0.0, 1.0, 2.0, 3.0], out
    assert out["src"] == [0.0, 7.0, 2.0, 3.0] and out["col"] == [7.0, 7.0, 7.0], out


def test_a_kernel_marked_by_a_restored_global_is_found(tmp_path):
    """The fused RUC unit undefines ``__global__`` over the text it borrows and restores it as CUDA's own headers
    spell it; the loader then found no kernel in the unit.  ``__maxnreg__`` is a register bound with no meaning here."""
    out = _run(tmp_path, r'''
src = r"""
#undef __global__
#define __global__ __device__
extern "C" __global__ void borrowed(float* x) { x[0] = 2.0f; }
#undef __global__
#define __global__ __location__(global)
extern "C" __global__ __maxnreg__(160) void fill(float* x) { if (threadIdx.x == 0) borrowed(x); }
"""
x = cp.zeros(1, dtype=cp.float32)
cp.RawModule(code=src, options=("-std=c++17",)).get_function("fill")((1,), (4,), (x,))
out["ran"] = float(x[0]) == 2.0
''')
    assert out["ran"]
