"""The opt-in CUDA-word binary64 libm for woof.ad's units on Metal (WOOF_METAL_CUDA_LIBM=1,
woof.core.metal_cuda_libm; tools/cuda_libm64/, NOTICE).

Host: the switch, its refusal beside WOOF_MAC_NATIVE_LIBM=1, the receipt block, the translator's binding,
the generated header up to date with its PTX and seed table, and none of it package data.  Metal: the
translated transcription gives CUDA's words (tools/cuda_libm64/vectors_sm86.npz, an RTX A6000's)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from woof.core import metal_cuda_libm as M

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "cuda_libm64"
AD_UNIT = '#include "ad_dual_rev.cuh"\nextern "C" __global__ void k(double* a) { a[0] = exp(a[0]); }\n'


def test_off_by_default_and_parsed_by_name():
    assert not M.requested({})
    assert not M.requested({M.VARIABLE: "0"})
    assert M.requested({M.VARIABLE: "1"})
    with pytest.raises(ValueError, match=M.VARIABLE):
        M.requested({M.VARIABLE: "yes please"})
    assert M.receipt({}) is None


def test_refused_with_the_native_macos_libm():
    env = {M.VARIABLE: "1", "WOOF_MAC_NATIVE_LIBM": "1"}
    with pytest.raises(M.CudaLibmRefusal, match="WOOF_MAC_NATIVE_LIBM"):
        M.active(env, "darwin")
    with pytest.raises(M.CudaLibmRefusal):
        M.receipt(env, "darwin")


def test_inert_off_macos():
    """Neither opt-in acts on a CUDA (Linux) host, so both set there is no refusal, and no receipt claims it."""
    for env in ({M.VARIABLE: "1"}, {M.VARIABLE: "1", "WOOF_MAC_NATIVE_LIBM": "1"}):
        assert not M.active(env, "linux")
        assert M.receipt(env, "linux") is None
        assert not M.applies(AD_UNIT, (), env, "linux")


def test_applies_to_woof_ad_units_only():
    env = {M.VARIABLE: "1"}
    plain = 'extern "C" __global__ void k(double* a) { a[0] = exp(a[0]); }'
    assert M.applies(AD_UNIT, (), env, "darwin")
    assert M.applies(AD_UNIT.replace("ad_dual_rev", "ad_gpuwm_compat"), (), env, "darwin")
    # a derivative module with its own maths (Noah's surface diagnostics, the held-top YSU adjoint)
    assert M.applies(plain, ("-std=c++17", M.AD_OPTION), env, "darwin")
    assert not M.applies(plain, ("-std=c++17",), env, "darwin")
    assert not M.applies(AD_UNIT, (), {}, "darwin")


def test_the_held_ysu_and_noah_diagnostics_units_are_covered():
    from woof.ad.regional.families.pbl_sfclay_noah import handlers as H
    assert M.is_ad_unit(H._SFCDIAGS_AD_SRC, ("-std=c++17", "--fmad=false", M.AD_OPTION))
    assert M.AD_OPTION in (Path(H.__file__).read_text(encoding="utf-8"))


def test_the_receipt_names_the_transcription():
    block = M.receipt({M.VARIABLE: "1"}, "darwin")
    assert block["variable"] == M.VARIABLE and block["functions"] == list(M.FUNCTIONS)
    assert block["sha256"] and Path(block["source"]) == TOOLS / "cuda_libm64.cuh"


def test_a_missing_transcription_is_refused_by_name(tmp_path):
    with pytest.raises(RuntimeError, match="no wheel"):
        M.source_text({M.VARIABLE: "1", M.SOURCE_VARIABLE: str(tmp_path / "absent.cuh")})


def test_the_vendored_wrappers_bind_to_the_transcription():
    from woof.backend.translate import CUDA_LIBM_FUNCTIONS, VENDOR_LIBM64, compose, cuda_libm_bound
    assert CUDA_LIBM_FUNCTIONS == M.FUNCTIONS
    bound = cuda_libm_bound(VENDOR_LIBM64.read_text(encoding="utf-8"))
    for name in M.FUNCTIONS:
        assert f"return woof_cuda_{name}(" in bound
    text = compose(AD_UNIT, None, "soft", False, "// the transcription\n")
    assert text.startswith("// the transcription\n") and "return woof_cuda_exp(x); }" in text
    with pytest.raises(ValueError):
        compose(AD_UNIT, None, "df64", False, "// the transcription\n")


def test_the_loader_keeps_soft_binary64_for_such_a_unit(monkeypatch):
    from woof.backend.metal import loader
    monkeypatch.setenv("WOOF_METAL_F64", "df64")
    monkeypatch.setenv(M.VARIABLE, "1")
    monkeypatch.delenv("WOOF_MAC_NATIVE_LIBM", raising=False)
    monkeypatch.setattr(M.sys, "platform", "darwin")
    assert loader.f64_mode("u", AD_UNIT, ()) == "soft"
    assert loader.f64_mode("u", "__global__ void k(double* a) {}", (M.AD_OPTION,)) == "soft"


def test_the_header_is_the_generator_output():
    subprocess.run([sys.executable, str(TOOLS / "generate.py"), "--check"], check=True, cwd=ROOT)


def test_the_transcription_is_not_package_data():
    assert not list((ROOT / "woof").rglob("cuda_libm64*"))
    assert (TOOLS / "cuda_libm64.cuh").is_file()
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    setuptools = config["tool"]["setuptools"]
    # tools/cuda_libm64 is no Python package, and no find pattern reaches below tools
    assert not (TOOLS / "__init__.py").exists()
    assert not any(name.startswith("tools.") or name.startswith("tools*")
                   for name in setuptools["packages"]["find"]["include"])
    # no package-data glob of the tools package (or of every package) matches a file in it
    shipped = []
    for package, patterns in setuptools["package-data"].items():
        if package in ("tools", "*", ""):
            for pattern in patterns:
                shipped += [path for path in (ROOT / "tools").glob(pattern) if TOOLS in path.parents or path == TOOLS]
    assert not shipped, shipped


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs mlx (Apple silicon)")
def test_metal_gives_cudas_words(monkeypatch):
    """The seven functions in a woof.ad unit under the opt-in, against an A6000's words."""
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    monkeypatch.setenv(M.VARIABLE, "1")
    import cupy as cp
    import woof.ad
    headers = Path(woof.ad.__file__).resolve().parent / "headers"
    src = ('#include "ad_dual_rev.cuh"\n'
           'extern "C" __global__ void k(const double* a, const double* b, double* o, int n) {\n'
           '  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;\n'
           '  o[7*i] = exp(a[i]); o[7*i+1] = log(a[i]); o[7*i+2] = pow(a[i], b[i]); o[7*i+3] = tanh(a[i]);\n'
           '  o[7*i+4] = expm1(a[i]); o[7*i+5] = atan(a[i]); o[7*i+6] = log10(a[i]); }\n')
    d = np.load(TOOLS / "vectors_sm86.npz")
    x, y = d["x"], d["y"]
    k = cp.RawModule(code=src, options=("-std=c++17", "--fmad=false", f"-I{headers}",
                                        "-DAD_REAL=double")).get_function("k")
    o = cp.zeros(7 * x.size)
    k(((x.size + 127) // 128,), (128,), (cp.asarray(x), cp.asarray(y), o, np.int32(x.size)))
    got = o.get().reshape(-1, 7).view(np.uint64)
    want = d["cuda"].view(np.uint64)
    differ = {name: int((got[:, j] != want[:, j]).sum()) for j, name in enumerate(M.FUNCTIONS)}
    assert not any(differ.values()), differ
