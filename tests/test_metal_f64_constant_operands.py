"""Binary64 operations whose operands Metal's compiler knows to be constants.

THE BREAKAGE THIS PREVENTS
--------------------------
Apple's Metal compiler miscompiles an out-of-line call whose operands are
all constants: a later use of one of those constants in the caller reads the
call's result instead.  In woof.ad's smag2d unit,
``wrf_smag_hd_w_bwd_stage1_pretau`` computed ``2.0 * SMAG_G`` (inlined
``sg_rdz``) and then divided ``SMAG_G / dn`` with 19.62 for 9.81: outputs
wrong by uniform factors (x39.24, x769.9), silently.  The soft-float
(f64_soft.h) and df64 (f64_df64.h) operations are such calls, so any
``2.0 * 9.81``, ``sqrt(2.0)``, ``exp(2.0)``, ``(double)(1 << 20) * 9.81``,
or constants the compiler propagates into a ``__noinline__`` function,
followed by another use of the constant, gave wrong words.  The headers'
entries (F64_ENTRYn) pass a constant operand through memory.

1. Every out-of-line operation in the two headers is entered through
   F64_ENTRYn (a new ``noinline`` operation would bypass the guard).
2. Each pattern, in the df64 (the fast default) and soft binary64, gives
   the right words on the GPU.
"""

from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
METAL = ROOT / "woof" / "backend" / "metal"


def _metal_section(text: str) -> str:
    start = text.index("#if defined(__METAL_VERSION__)")
    return text[start:text.index("#else", start)]


def test_every_out_of_line_operation_is_entered_through_the_guard():
    soft = (METAL / "f64_soft.h").read_text(encoding="utf-8")
    df64 = (METAL / "f64_df64.h").read_text(encoding="utf-8")
    assert _metal_section(soft).count("return name##_call(F64_K(a)") == 3, "F64_ENTRY1/2/3 call through F64_K"
    assert "#define F64_K(x) (__builtin_constant_p(x) ? f64_opaque(x) : (x))" in soft
    for name, text in (("f64_soft.h", soft), ("f64_df64.h", df64)):
        # the only noinline functions are the entries' out-of-line copies
        lines = [ln for ln in text.splitlines() if "noinline" in ln and not ln.lstrip().startswith("//")]
        assert all("name##_call(" in ln for ln in lines), (name, lines)
        bodies = re.findall(r"^(?:F64_OP|DF_OP) f64_u64 (\w+)_body\(([^)]*)\)", text, re.M)
        assert bodies, name
        for op, params in bodies:
            assert f"F64_ENTRY{params.count(',') + 1}({op})" in text, (name, op)
        assert not re.search(r"^(?:F64_OP|DF_OP) f64_u64 \w+(?<!_body)\(", text, re.M), name
    for macro in ("#define F64_OP static inline __attribute__((always_inline))",
                  "#define DF_OP static inline __attribute__((always_inline))"):
        assert macro in soft + df64


_PRE = r'''
__device__ __noinline__ double g2(double a, double b) { return a * b + 1.0; }
__device__ __noinline__ double g1(double a) { return a * a; }
'''

#: (statement giving a, the constant reused, a's value)
_CASES = {
    "mul": ("double a = 2.0 * 9.81;", 9.81, 2.0 * 9.81),
    "add": ("double a = 2.0 + 9.81;", 9.81, 2.0 + 9.81),
    "sub": ("double a = 9.81 - 2.0;", 9.81, 9.81 - 2.0),
    "div": ("double a = 2.0 / 9.81;", 9.81, 2.0 / 9.81),
    "sqrt": ("double a = sqrt(2.0);", 2.0, math.sqrt(2.0)),
    "fma": ("double a = fma(2.0, 9.81, 1.0);", 9.81, math.fsum([2.0 * 9.81, 1.0])),
    "converted": ("double a = (double)(1 << 20) * 9.81;", 9.81, (1 << 20) * 9.81),
    "exp": ("double a = exp(2.0);", 2.0, math.exp(2.0)),
    "log": ("double a = log(9.81);", 9.81, math.log(9.81)),
    "pow": ("double a = pow(2.0, 9.81);", 9.81, 2.0 ** 9.81),
    "atan2": ("double a = atan2(2.0, 9.81);", 9.81, math.atan2(2.0, 9.81)),
    "noinline_g2": ("double a = g2(2.0, 9.81);", 9.81, 2.0 * 9.81 + 1.0),
    "noinline_g1": ("double a = g1(9.81);", 9.81, 9.81 * 9.81),
}

_mlx = pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs mlx (Apple silicon)")


@_mlx
@pytest.mark.parametrize("f64", ["df64", "soft"])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_a_constant_reused_after_an_operation_on_constants(case, f64, monkeypatch):
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    from woof.backend.metal import loader
    monkeypatch.setattr(loader, "f64_mode", lambda *_: f64)   # either binary64, whatever the numerics
    if case.startswith("noinline"):
        monkeypatch.setenv("WOOF_INLINE_NOINLINE", "0")   # the source __noinline__ stands
    import cupy as cp
    statement, constant, value = _CASES[case]
    src = (_PRE + f"// {case} {f64}\n"
           'extern "C" __global__ void k(const double* p, const double* dn, double* out, int n) {\n'
           "  int i = threadIdx.x; if (i >= n) return;\n"
           f"  {statement}\n"
           f"  out[i] = a / p[i];\n  out[n + i] = {constant!r} / dn[i];\n}}\n")
    n = 32
    p = np.random.default_rng(1).uniform(50.0, 100.0, n)
    dn = np.random.default_rng(2).uniform(0.5, 2.0, n)
    out = cp.zeros(2 * n, dtype=cp.float64)
    cp.RawKernel(src, "k")((1,), (n,), (cp.asarray(p), cp.asarray(dn), out, np.int32(n)))
    got = cp.asnumpy(out)
    # the constant after the operation: the correctly rounded quotient's words
    assert np.array_equal(got[n:].view(np.uint64), (constant / dn).view(np.uint64)), \
        np.max(np.abs(got[n:] * dn / constant - 1.0))
    # the operation itself: its words, or the df64 libm's bound
    assert np.max(np.abs(got[:n] * p / value - 1.0)) < 2.0 ** -40
