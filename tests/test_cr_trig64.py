"""The correctly rounded binary64 sin, cos, atan and asin behind ``g239::g239_*`` (cr_trig64_g239.cuh).

Corrected-mode routes with no correctly rounded path of their own (the E3SM
coupler's flux psimhu atan and orbital albedo) compile their glibc-gated
sections over ``woof.core.glibc239_gpu.cr_header_text()``: woof's
``wcr_sin``/``wcr_atan`` (f64cr.cuh), CORE-MATH's ``cr_cos``
(cr_cos_flt64.cuh, glibc_flt64.cuh's own) and CORE-MATH's ``cr_asin`` (cr_asin_flt64.cuh, new).

THE BREAKAGES THESE PREVENT
---------------------------
1. A transcription of CORE-MATH asin.c that misrounds: the device words are
   graded against mpmath at 240 bits on uniform, random-bit and upstream's
   hard-case arguments (tests/data/oracles/cr_trig64, cr_trig64_cases.py),
   and against upstream's own C, compiled here, on 2^20 arguments.
2. A stand-in that is not the function it names (g239_cos calling sin, an
   asin that is the platform's): every g239 name is graded the same way.
3. LGPL text in the stand-ins, or the header drifting from its source: the
   composed text holds no glibc table and the pinned upstream digest is
   the header's.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "woof/core/kernels"
LIBM64 = ROOT / "tools/uwpbl_wrf471_oracle/libm64"
CASES = ROOT / "tests/data/oracles/cr_trig64/cases.npz"
FUNCS = ("asin", "sin", "cos", "atan")


def test_the_stand_ins_hold_no_glibc_text():
    from woof.core import glibc239_gpu
    text = glibc239_gpu.cr_header_text()
    assert "#define WOOF_GLIBC239_TRIG64 1" in text and "#define WOOF_TRIG64_CR 1" in text
    for name, fn in (("sin", "wcr_sin"), ("cos", "uw_cr_cos"), ("atan", "wcr_atan"), ("asin", "uw_asin")):
        assert f"double g239_{name}(double x) {{ return {fn}(x); }}" in text
    for glibc in ("SINCOSTAB", "branred", "ASNCS", "IBM Accurate Mathematical Library"):
        assert glibc not in text
    assert glibc239_gpu.header_text("cr") == text


def test_the_asin_header_is_upstreams():
    upstream = LIBM64 / "upstream" / "asin.c"
    digest = hashlib.sha256(upstream.read_bytes()).hexdigest()
    assert digest == "08c4d31ad429e4aac3cc1adf9dbc6e31d59b6ff997626fbfcd3b60ebe2cbffe8"
    assert json.loads((LIBM64 / "upstream-sha256.json").read_text())["upstream\\asin.c"] == digest
    header = (KERNELS / "cr_asin_flt64.cuh").read_text(encoding="utf-8")
    assert digest in header and "Permission is hereby granted" in header
    assert "__device__ __forceinline__ double uw_asin(double x){return g64_asin::cr_asin(x);}" in header


def test_the_cos_header_is_glibc_flt64s_cr_cos():
    flt64 = (KERNELS / "glibc_flt64.cuh").read_text(encoding="utf-8")
    body = flt64[flt64.index("/* Correctly-rounded cosine"):flt64.index("/* Correctly-rounded arc cosine")].rstrip()
    header = (KERNELS / "cr_cos_flt64.cuh").read_text(encoding="utf-8")
    helpers = ("__device__ __forceinline__ double g64_inf(){return __longlong_as_double(0x7ff0000000000000ULL);}\n"
               "__device__ __forceinline__ int g64_clzll(unsigned long long x){return __clzll(x);}")
    assert body.replace("namespace g64_cos {", "namespace g64_crcos {\n" + helpers) in header


def test_routes_without_a_mode_change_nothing(monkeypatch):
    from woof.core import glibc239_gpu
    from woof.hex.mpas_ice import rkind
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    assert glibc239_gpu.route() is None and rkind.trig64() is None and rkind.r8_trig_prelude() == ""
    assert glibc239_gpu.route(corrected=True) == "cr" and rkind.r8_trig_prelude(corrected=True).startswith("//")
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    assert glibc239_gpu.route() == glibc239_gpu.route(corrected=True) == "glibc239"


def _cases():
    with np.load(CASES) as z:
        return {f: (z[f"{f}_x"].view(np.float64), z[f"{f}_expected"]) for f in FUNCS}


def _device_eval(fname, x):
    import cupy as cp
    from woof.core import glibc239_gpu
    probe = r'''
extern "C" __global__ void cr_trig64_probe(int f, int n, const double* x, double* out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double a = x[i];
    out[i] = f == 0 ? g239::g239_asin(a) : f == 1 ? g239::g239_sin(a) : f == 2 ? g239::g239_cos(a)
           : f == 3 ? g239::g239_atan(a) : uw_asin(a);
}
'''
    source = glibc239_gpu.cr_header_text() + "\n" + probe     # self-contained: no glibc_flt64.cuh
    module = cp.RawModule(code=source, options=("--std=c++17", "--fmad=false", "--ftz=false"))
    n = len(x)
    out = cp.empty(n, cp.float64)
    module.get_function("cr_trig64_probe")(((n + 127) // 128,), (128,),
                                            (np.int32(fname), np.int32(n), cp.asarray(x), out))
    return cp.asnumpy(out)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("fname", FUNCS)
def test_device_stand_ins_are_correctly_rounded(fname):
    x, expected = _cases()[fname]
    got = _device_eval(FUNCS.index(fname), x).view(np.uint64)
    bad = np.flatnonzero(got != expected)
    assert bad.size == 0, [(x[j].hex(), got[j:j + 1].view(np.float64)[0].hex(),
                            expected[j:j + 1].view(np.float64)[0].hex()) for j in bad[:5]]
    if fname == "asin":
        assert (_device_eval(4, x).view(np.uint64) == expected).all()


def _host_compiler():
    return shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")


@pytest.mark.skipif(_host_compiler() is None, reason="needs a host C++ compiler")
def test_the_asin_transcription_is_upstreams_word_for_word(tmp_path):
    cxx = _host_compiler()
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    harness = tmp_path / "asin_batch.cpp"
    harness.write_text(r'''
#include "cuda_host_shim.h"
#include "cr_asin_flt64.cuh"
#include <cstdio>
#include <cstring>
extern "C" double cr_asin(double);
static unsigned long long mix(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ULL; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31);
}
int main() {
    unsigned long long bad = 0, n = 1ULL << 20;
    for (unsigned long long i = 0; i < n; ++i) {
        unsigned long long r = mix(i);
        double x = (i & 1) ? -1.0 + 2.0 * (double)(r >> 11) * 0x1p-53 : 0.0;
        if (!(i & 1)) { unsigned long long b = r & 0x3fefffffffffffffULL | (r & 0x8000000000000000ULL);
                        std::memcpy(&x, &b, 8); }
        double a = uw_asin(x), c = cr_asin(x);
        if (std::memcmp(&a, &c, 8)) ++bad;
    }
    std::printf("%llu %llu\n", n, bad);
    return 0;
}
''')
    obj = tmp_path / "asin.o"
    subprocess.run([cc, "-O2", "-ffp-contract=off", "-c", str(LIBM64 / "upstream" / "asin.c"), "-o", str(obj)],
                   check=True)
    exe = tmp_path / "asin_batch"
    subprocess.run([cxx, "-std=c++17", "-O2", "-ffp-contract=off", "-I", str(ROOT / "woof/backend/host"),
                    "-I", str(KERNELS), str(harness), str(obj), "-o", str(exe)], check=True)
    n, bad = map(int, subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.split())
    assert n == 1 << 20 and bad == 0
