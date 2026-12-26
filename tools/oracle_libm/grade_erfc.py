"""Grade woof/core/kernels/cr_erfc_flt64.cuh word for word.

The transcription (``g64_erfc::cr_erfc``) is held to CORE-MATH's own C
(``upstream/erfc.c``, compiled as it is) and, on a glibc host, to
``libm.so.6``'s erfc: at glibc 2.44 the words gfortran's ``erfc`` gives the
E3SM ocean oracle.

``cpu``  compiles the header for the host (woof/backend/host/cuda_host_shim.h)
         and sweeps arguments 0..count-1 of the stream in grade_erfc_args.h.
``gpu``  compiles the header with NVRTC option --fmad=true (so only the
         explicit rounding holds the words) on the active backend (CUDA, or
         Metal through the facade) and compares the same stream with the host
         transcription, after the host's own sweep.

Exit status is non-zero on any mismatch.

    pixi run -e default python tools/oracle_libm/grade_erfc.py cpu --count 4294967296
    pixi run -e default python tools/oracle_libm/grade_erfc.py gpu --count 268435456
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
HEADER = ROOT / "woof" / "core" / "kernels" / "cr_erfc_flt64.cuh"
ARGS = HERE / "grade_erfc_args.h"
CHUNK = 1 << 24

KERNEL = r'''
extern "C" __global__ void erfc_grade(unsigned long long start, unsigned long long n, double *x, double *y)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = erfc_arg(start + i);
    x[i] = a;
    y[i] = g64_erfc::cr_erfc(a);
}
'''


def build(work: Path) -> ctypes.CDLL:
    omp = [] if sys.platform == "darwin" else ["-fopenmp"]
    flags = ["-O2", "-ffp-contract=off", "-fPIC"]
    subprocess.run([os.environ.get("CC", "cc"), "-std=gnu11", "-w", *flags, "-c", str(HERE / "upstream" / "erfc.c"),
                    "-o", str(work / "upstream.o")], check=True)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", *flags, *omp, "-shared",
                    f"-I{ROOT / 'woof' / 'backend' / 'host'}", f"-I{HEADER.parent}", f"-I{HERE}",
                    str(HERE / "grade_erfc.cpp"), str(work / "upstream.o"), "-lm", "-ldl",
                    "-o", str(work / "grade_erfc.so")], check=True)
    lib = ctypes.CDLL(str(work / "grade_erfc.so"))
    u64, ptr = ctypes.c_uint64, ctypes.c_void_p
    lib.erfc_evaluate.argtypes = (u64, u64, ptr, ptr)
    lib.erfc_sweep.argtypes = (u64, u64, ptr, ptr)
    lib.erfc_words.argtypes = (u64, ptr, ptr, ptr, ptr)
    return lib


def cpu(lib, count: int) -> int:
    libm = "glibc " + platform.libc_ver()[1] if lib.erfc_bind_host_libm() else ""
    total, first = np.zeros(3, np.uint64), None
    for start in range(0, count, CHUNK):
        got, bad = np.zeros(3, np.uint64), np.zeros(1, np.uint64)
        lib.erfc_sweep(start, min(CHUNK, count - start), got.ctypes.data, bad.ctypes.data)
        total += got
        if first is None and got[:2].any():
            first = int(bad[0])
            print(f"  first mismatch: argument {first}")
    print(f"cpu: {count} arguments ({int(total[2])} on the accurate path); mismatches against upstream's C: "
          f"{int(total[0])}, against {libm or 'libm: not a glibc host'}: {int(total[1])}")
    return int(total[:2].sum()) + tabulated(lib)


def tabulated(lib) -> int:
    """The hard cases upstream lists in its tables, which a sweep would not meet."""
    source = (HERE / "upstream" / "erfc.c").read_text(encoding="utf-8")
    rows = [row for table in re.findall(r"double exceptions\[\w*\]\[3\] = \{(.*?)\};", source, re.S)
            for row in re.findall(r"\{\s*(-?0x[^,\s]+)\s*,", table)]
    x = np.array([float.fromhex(row) for row in rows])
    ours, upstream, host = np.empty_like(x), np.empty_like(x), np.empty_like(x)
    lib.erfc_words(x.size, *(a.ctypes.data for a in (x, ours, upstream, host)))
    bad = int((ours != upstream).sum() + (ours != host).sum())
    print(f"cpu: {x.size} tabulated hard cases; {bad} mismatches")
    return bad + (not x.size)


def gpu(lib, count: int) -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from woof.backend import install

    install()  # WOOF_BACKEND: CUDA, or Metal through woof's cupy facade
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    source = HEADER.read_text(encoding="utf-8") + "\n" + ARGS.read_text(encoding="utf-8") + KERNEL
    image, _ = compile_using_nvrtc(source, ("--std=c++17", "--fmad=true", "--ftz=false"), None, "cr_erfc_grade.cu")
    module = cp.cuda.function.Module()
    module.load(image.encode() if isinstance(image, str) else image)
    kernel, bad = module.get_function("erfc_grade"), 0
    for start in range(0, count, CHUNK):
        n = min(CHUNK, count - start)
        device = cp.empty(n, cp.float64), cp.empty(n, cp.float64)
        kernel(((n + 255) // 256,), (256,), (np.uint64(start), np.uint64(n), *device))
        (x, y), (hx, hy) = (cp.asnumpy(a) for a in device), (np.empty(n), np.empty(n))
        lib.erfc_evaluate(start, n, hx.ctypes.data, hy.ctypes.data)
        if not np.array_equal(x.view(np.uint64), hx.view(np.uint64)):
            raise SystemExit("device and host argument streams differ")
        differ = np.flatnonzero((y.view(np.uint64) != hy.view(np.uint64)) & ~(np.isnan(y) & np.isnan(hy)))
        if differ.size and not bad:
            k = differ[0]
            print(f"  first mismatch: {float(x[k]).hex()} device {float(y[k]).hex()} host {float(hy[k]).hex()}")
        bad += differ.size
    print(f"gpu: {count} arguments; device against host transcription: {bad} mismatches")
    return bad + cpu(lib, count)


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
