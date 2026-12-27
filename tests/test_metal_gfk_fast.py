"""glibc_flt32.cuh's gfk_log, gfk_exp and gfk_pow on Metal: the binary32
shortcut of woof/backend/metal/gfk_fast.h returns the binary64 routine's
word, or defers to it.

On Metal the routines' binary64 arithmetic is integer soft-float, which made
sfclay's option-1 surface layer (a secant loop over logs and powers) cost
about 12 ms for 4,565 points on an M3 Max; with the shortcut it is about
2 ms, with the same words.  tools/metal_gfk_fast_grade.py grades every
logf/expf input and every powf base for a set of exponents; these tests run
a strided sample of the same probes, check the translator's rewrite and the
opt-out, and check the header's constants against their generator.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import metal_gfk_fast_constants as constants  # noqa: E402

HEADER = ROOT / "woof" / "core" / "kernels" / "glibc_flt32.cuh"
FAST = ROOT / "woof" / "backend" / "metal" / "gfk_fast.h"


def test_the_header_carries_the_generators_constants():
    text = FAST.read_text()
    begin = text.index(constants.BEGIN)
    end = text.index(constants.END) + len(constants.END)
    assert text[begin:end] == constants.block()


def test_the_constants_sum_to_the_binary64_values():
    tables = constants.tables()
    text = HEADER.read_text(encoding="utf-8")
    for name in ("GFK_LOGF_INVC", "GFK_LOGF_LOGC", "GFK_POWF_INVC", "GFK_POWF_LOGC"):
        exact = constants._array(text, name)
        hi, lo = tables[name + "_HI"], tables[name + "_LO"]
        assert all(abs((h + l) - d) <= abs(d) * 2.0 ** -48 for h, l, d in zip(hi, lo, exact))
    hi, lo, lo2 = tables["GFK_EXPF_INVLN2N"]
    assert hi + lo + lo2 == float.fromhex("0x1.71547652b82fep+0") * 32.0


needs_clang = pytest.mark.skipif(shutil.which("clang") is None and shutil.which("clang++") is None,
                                 reason="the translator preprocesses with clang")


@needs_clang
def test_the_translator_routes_the_three_routines(monkeypatch):
    from woof.backend import translate
    monkeypatch.delenv(translate.GFK_FAST_ENV, raising=False)
    src = translate.preprocess(HEADER.read_text(encoding="utf-8"))
    out = translate.gfk_fast(src)
    for name, params, args in translate._GFK_SHORTCUTS:
        assert f"float {name}_soft({params}) {{" in out
        assert f"unsigned int __b = __woof_{name}({args});" in out
    assert out.count("__woof_gfk_") == 3
    monkeypatch.setenv(translate.GFK_FAST_ENV, "0")
    assert translate.gfk_fast(src) == src


@needs_clang
def test_only_glibc_definitions_are_rerouted(monkeypatch):
    """A same-signature routine that is not glibc_flt32.cuh's, or glibc's
    body over a different table, keeps its own words: no wrapper."""
    from woof.backend import translate
    monkeypatch.delenv(translate.GFK_FAST_ENV, raising=False)
    impostor = "float gfk_log(float x) { return x; }\nfloat gfk_exp(float x) { return x; }\n"
    assert translate.gfk_fast(impostor) == impostor
    src = translate.preprocess(HEADER.read_text(encoding="utf-8"))
    head, sep, tail = src.partition("float gfk_log(float x)")
    body = tail[:tail.index("\n}\n") + 3]
    swapped = src.replace(sep + body, "float gfk_log(float x)\n{\n    return x;\n}\n")
    out = translate.gfk_fast(swapped)
    assert "gfk_log_soft" not in out and "__woof_gfk_exp(" in out and "__woof_gfk_pow(" in out
    # glibc's definition in one namespace (signature spaced differently, so
    # only the impostor matches the rewrite) and an impostor in another
    spaced = src.replace("float gfk_log(float x)", "float gfk_log(float  x)")
    namespaced = ("namespace A {\n" + spaced + "\n}\nnamespace B {\n"
                  "float gfk_log(float x)\n{\n    return x;\n}\n}\n")
    assert "gfk_log_soft" not in translate.gfk_fast(namespaced)
    # two definitions with the routine's signature are ambiguous: neither is rewritten
    twice = src + "\nnamespace C {\n" + src + "\n}\n"
    assert translate.gfk_fast(twice).count("__woof_gfk_") == 0
    # spacing is ignored but token boundaries are not: "- -" is not "--"
    assert translate._GFK_TOKEN.findall("a - -b") != translate._GFK_TOKEN.findall("a-- b")
    # the closure reaches gfk_d2f_rn through "return gfk_d2f_rn(...)"
    assert all("gfk_d2f_rn" in closure for closure in translate._gfk_reference()["gfk_exp"])
    assert all("gfk_d2f_rn" in closure for closure in translate._gfk_reference()["gfk_pow"])
    # one table word changed: the routines reading GFK_EXP2F_TAB keep their bodies
    table = src.index("GFK_EXP2F_TAB")
    first = re.compile(r"0x[0-9a-fA-F]+").search(src, src.index("{", table))
    altered = src[:first.start()] + hex(int(first.group(), 16) ^ 1) + src[first.end():]
    out = translate.gfk_fast(altered)
    assert "__woof_gfk_log(" in out and "__woof_gfk_exp(" not in out and "__woof_gfk_pow(" not in out


@needs_clang
def test_the_hex_physics_expf_is_routed(monkeypatch):
    """The hex maths headers carry the expf glibc_flt32.cuh had before its reduction was fused.  When that
    header changed, theirs stopped matching and every hex expf went back to soft binary64 with no sign of it."""
    from woof.backend import translate
    monkeypatch.delenv(translate.GFK_FAST_ENV, raising=False)
    src = translate.preprocess(translate.HEX_GFK_REFERENCE.read_text(encoding="utf-8"))
    assert src != translate.preprocess(HEADER.read_text(encoding="utf-8"))
    out = translate.gfk_fast(src)
    assert all(f"float {name}_soft(" in out for name, _, _ in translate._GFK_SHORTCUTS)
    # neither header's
    mixed = src.replace("DMUL(0x1.71547652b82fep+0 * 32.0, xd)", "DMUL(0x1.71547652b82ffp+0 * 32.0, xd)")
    if mixed == src:                                        # DMUL is a macro: preprocessed away
        mixed = src.replace("0x1.71547652b82fep+0 * 32.0", "0x1.71547652b82ffp+0 * 32.0")
    assert mixed != src and "gfk_exp_soft" not in translate.gfk_fast(mixed)


MYNN = ROOT / "woof" / "core" / "kernels" / "mynn_libm.cuh"


@needs_clang
def test_the_translator_routes_mynn_libm_through_the_same_shortcuts(monkeypatch):
    """mynn_libm.cuh's mynn_glibc_logf/expf/powf (glibc's routines with the
    binary64 products fused) take gfk_fast.h's shortcuts, only where ``real``
    is float and their definitions and tables are mynn_libm.cuh's."""
    from woof.backend import translate
    monkeypatch.delenv(translate.GFK_FAST_ENV, raising=False)
    src = translate.preprocess("typedef float real;\n" + MYNN.read_text(encoding="utf-8"))
    out = translate.gfk_fast(src)
    for (name, params, args), (gfk, _, _) in zip(translate._MYNN_SHORTCUTS, translate._GFK_SHORTCUTS):
        assert f"real {name}_soft({params}) {{" in out
        assert f"unsigned int __b = __woof_{gfk}({args});" in out
    assert out.count("__woof_gfk_") == 3
    # the closures carry the __constant__ tables
    assert {"MYNN_LOGF_TAB", "MYNN_LOGF_MISC"} <= set(translate._gfk_reference()["mynn_glibc_logf"][0])
    assert "MYNN_POWF_LOG2_TAB" in translate._gfk_reference()["mynn_glibc_powf"][0]
    # real as double: the binary32 shortcut does not apply
    wide = src.replace("typedef float real;", "typedef double real;")
    assert translate.gfk_fast(wide) == wide
    # one word of the logf table changed: logf keeps its body, the others route
    table = src.index("MYNN_LOGF_TAB")
    first = re.compile(r"0x[0-9a-fA-F]+").search(src, src.index("{", table))
    altered = src[:first.start()] + hex(int(first.group(), 16) ^ 1) + src[first.end():]
    out = translate.gfk_fast(altered)
    assert "mynn_glibc_logf_soft" not in out and "mynn_glibc_expf_soft" in out
    monkeypatch.setenv(translate.GFK_FAST_ENV, "0")
    assert translate.gfk_fast(src) == src


needs_mlx = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                               reason="needs mlx (Apple silicon)")


def _mlx_or_skip():
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    if os.environ.get("WOOF_METAL_GFK_FAST", "1").strip() == "0":
        pytest.skip("WOOF_METAL_GFK_FAST=0")


@needs_mlx
@pytest.mark.parametrize("family", ["gfk", "mynn", "hex"])
@pytest.mark.parametrize("contract", ["ftz", "noftz", "fmad"])
def test_logf_and_expf_shortcuts_give_the_binary64_words(contract, family):
    """Bit for bit: the grade's probe kernels compare the two results' uint32 words."""
    _mlx_or_skip()
    import metal_gfk_fast_grade as grade
    module = grade.probe_module(grade.OPTION_SETS[contract], family)
    for which in (0, 1):
        # an odd stride walks every exponent and sign with varied mantissas
        bad, deferred, total, first, _ = grade.run_unary(module, which, stride=65_521)
        assert bad == 0, f"first differing input 0x{first:08x}"
        assert deferred < total
        # and densely through the range the physics uses: |x| in [2^-8, 2^8)
        for start in (0x3b800000, 0xbb800000):
            bad, _, _, first, _ = grade.run_unary(module, which, stride=7, start=start,
                                                  stop=start + 0x08000000)
            assert bad == 0, f"first differing input 0x{first:08x}"
    # the two inputs on which the hex copy's word is not the fused one's
    for start in (0x4202422F, 0xC27C65D9):
        assert grade.run_unary(module, 1, stride=1, start=start, stop=start + 1)[0] == 0


@needs_mlx
@pytest.mark.parametrize("family", ["gfk", "mynn"])
@pytest.mark.parametrize("contract", ["ftz", "noftz", "fmad"])
def test_powf_shortcut_gives_the_binary64_words(contract, family):
    """Bit for bit: the grade's probe kernels compare the two results' uint32 words."""
    _mlx_or_skip()
    import metal_gfk_fast_grade as grade
    module = grade.probe_module(grade.OPTION_SETS[contract], family)
    exponents = grade.POW_EXPONENTS + (grade.MYNN_POW_EXPONENTS if family == "mynn" else ())
    for y in dict.fromkeys(exponents):
        bad, _, _, first = grade.run_pow_sweep(module, y, stride=4099)
        assert bad == 0, f"powf(0x{first:08x}, {y!r})"
    bad, deferred, total, pairs = grade.run_pow_random(module, 1 << 20, seed=7)
    assert bad == 0, pairs
    assert deferred < total // 2
