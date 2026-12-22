"""Grade tools/glibc239_libm_gpu/glibc239_atan2_flt64.cuh word for word.

``g239::g239_atan2`` is glibc 2.39's binary64 atan2 as its x86-64 FMA variant
computes it. ``cpu`` holds it to the host's ``libm.so.6`` (the oracle host's
glibc 2.44 has the same sources) over the pairs of grade_atan2_args.h; ``gpu``
compiles it with NVRTC option --fmad=true on the active backend and holds the
device to the host transcription. Both check the Rust transcription's pinned
words. Exit status is non-zero on any mismatch.

    pixi run -e default python tools/glibc239_libm_gpu/grade_atan2.py cpu --count 4294967296
    pixi run -e default python tools/glibc239_libm_gpu/grade_atan2.py gpu --count 268435456
"""
from __future__ import annotations

import argparse
import ctypes
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
HEADERS = (HERE / "glibc239_trig_flt64.cuh", HERE / "glibc239_atan2_flt64.cuh", HERE / "grade_atan2_args.h")
RUST = ROOT / "tools" / "rustwx" / "crates" / "glibc239-libm" / "src" / "atan2.rs"
CHUNK = 1 << 24

KERNEL = r'''
extern "C" __global__ void atan2_grade(unsigned long long start, unsigned long long n, double *y, double *x, double *out)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    atan2_args(start + i, &y[i], &x[i]);
    out[i] = g239::g239_atan2(y[i], x[i]);
}
'''


def build(work: Path) -> ctypes.CDLL:
    omp = [] if sys.platform == "darwin" else ["-fopenmp"]
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off", *omp, "-shared", "-fPIC",
                    f"-I{ROOT / 'woof' / 'backend' / 'host'}", f"-I{HERE}", str(HERE / "grade_atan2.cpp"), "-ldl",
                    "-o", str(work / "grade_atan2.so")], check=True)
    lib = ctypes.CDLL(str(work / "grade_atan2.so"))
    u64, ptr = ctypes.c_uint64, ctypes.c_void_p
    lib.atan2_words.argtypes = (u64, ptr, ptr, ptr)
    lib.atan2_evaluate.argtypes = (u64, u64, ptr, ptr, ptr)
    lib.atan2_sweep.argtypes, lib.atan2_sweep.restype = (u64, u64, ptr), u64
    return lib


def _words(a: np.ndarray) -> np.ndarray:
    """The bit patterns, every NaN one word."""
    return np.where(np.isnan(a), np.uint64(0x7FF8 << 48), a.view(np.uint64))


def pinned(lib) -> int:
    rows = np.array([[int(w, 16) for w in row] for row in re.findall(
        r"\((0x[0-9a-f]{16}), (0x[0-9a-f]{16}), (0x[0-9a-f]{16})\),", RUST.read_text(encoding="utf-8"))], np.uint64)
    y, x, want = (rows[:, k].copy().view(np.float64) for k in range(3))
    got = np.empty_like(y)
    lib.atan2_words(y.size, y.ctypes.data, x.ctypes.data, got.ctypes.data)
    bad = int((_words(got) != _words(want)).sum())
    print(f"pinned: {y.size} glibc 2.39 words: {bad} mismatches")
    return bad + (y.size == 0)


def cpu(lib, count: int) -> int:
    if not lib.atan2_bind_host_libm():
        raise SystemExit("the cpu leg needs a glibc host (libm.so.6)")
    total, first = 0, None
    for start in range(0, count, CHUNK):
        at = np.zeros(1, np.uint64)
        bad = lib.atan2_sweep(start, min(CHUNK, count - start), at.ctypes.data)
        if bad and first is None:
            first = int(at[0])
            print(f"  first mismatch: pair {first}")
        total += bad
    print(f"cpu: {count} pairs; transcription against glibc {platform.libc_ver()[1]}: {total} mismatches")
    return total + pinned(lib)


def gpu(lib, count: int) -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from woof.backend import install

    install()  # WOOF_BACKEND: CUDA, or Metal through woof's cupy facade
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    source = "\n".join(p.read_text(encoding="utf-8") for p in HEADERS) + KERNEL
    image, _ = compile_using_nvrtc(source, ("--std=c++17", "--fmad=true", "--ftz=false"), None, "atan2_grade.cu")
    module = cp.cuda.function.Module()
    module.load(image.encode() if isinstance(image, str) else image)
    kernel, total = module.get_function("atan2_grade"), 0
    for start in range(0, count, CHUNK):
        n = min(CHUNK, count - start)
        device, host = [cp.empty(n, cp.float64) for _ in range(3)], [np.empty(n) for _ in range(3)]
        kernel(((n + 255) // 256,), (256,), (np.uint64(start), np.uint64(n), *device))
        lib.atan2_evaluate(start, n, *(a.ctypes.data for a in host))
        y, x, out = (cp.asnumpy(a) for a in device)
        if (_words(y) != _words(host[0])).any() or (_words(x) != _words(host[1])).any():
            raise SystemExit("device and host argument streams differ")
        bad = np.flatnonzero(_words(out) != _words(host[2]))
        if bad.size and not total:
            k = bad[0]
            print(f"  first mismatch: atan2({float(y[k]).hex()}, {float(x[k]).hex()}) device {float(out[k]).hex()} "
                  f"host {float(host[2][k]).hex()}")
        total += bad.size
    print(f"gpu: {count} pairs; device against host transcription: {total} mismatches")
    return total + pinned(lib)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("leg", choices=("cpu", "gpu"))
    parser.add_argument("--count", type=int, default=1 << 24)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        bad = {"cpu": cpu, "gpu": gpu}[args.leg](build(Path(tmp)), args.count)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
