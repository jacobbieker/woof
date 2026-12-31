# WOOF-OPTIN: noahmp-v5
"""The translated Noah-MP v5.0 column against MPAS v8.4.2's own Fortran, word for word (UCAR's Noah-MP terms).

THE BREAKAGES THESE PREVENT
---------------------------
1. kernels/noahmp_v5.cuh stops being what the translator makes of the pinned physics_noahmp
   (NOAHMP_V5_MPAS_SOURCE: an MPAS-Model tree at f34984b2c).
2. The translation's words drift from the Fortran's: the host build (g++ at -ffp-contract=off) and the device step
   (CUDA through NVRTC, Metal through woof's translator) must give every NoahmpIO word of the fixtures, which are
   NoahmpDriverMain steps of MPAS's own physics_noahmp compiled by gfortran at the native library's flags
   (oracle/build.py; fixtures/oracle-receipt.json), on 64 land columns of x1.2562 (glacier, snow, sea ice, urban
   and frozen soil among them) under MPAS's defaults and nine one-switch config_noahmp_iopt_* rows.

The per-column loop scratch NoahmpIO%i, %j and %ice is not compared on the device (each column keeps its own).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE / "oracle"))
sys.path.insert(0, str(PACKAGE))
import dump  # noqa: E402

FIXTURES = HERE / "fixtures"
CASES = sorted(p.name for p in FIXTURES.iterdir() if p.is_dir())
HEADER = PACKAGE / "woof_noahmp_v5" / "kernels" / "noahmp_v5.cuh"


def _steps(case):
    return sorted(int(p.name[2:].split(".")[0]) for p in (FIXTURES / case).glob("in*.dump.gz"))


def test_the_header_is_the_translation_of_the_pin():
    source = os.environ.get("NOAHMP_V5_MPAS_SOURCE")
    if not source:
        pytest.skip("set NOAHMP_V5_MPAS_SOURCE to an MPAS-Model f34984b2c tree to regenerate the header")
    r = subprocess.run([sys.executable, str(PACKAGE / "tools" / "translate.py"), source, str(HEADER), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    import gen_harness
    work = tmp_path_factory.mktemp("noahmp_v5_host")
    (work / "harness.cpp").write_text(gen_harness.generate(HEADER))
    exe = work / "harness"
    subprocess.run([cxx, "-std=c++17", "-O2", "-ffp-contract=off", "-I", str(HEADER.parent),
                    str(work / "harness.cpp"), "-o", str(exe)], check=True)
    return exe


@pytest.mark.skipif(sys.platform == "darwin", reason=(
    "the host harness calls the host's own libm (noahmp_v5_math_host.h) and the fixtures carry gfortran's words "
    "with glibc's libm; Apple's libm rounds some calls differently, so macOS cannot give them. "
    "test_the_device_step_gives_the_fortran_words carries glibc's words on Metal"))
@pytest.mark.parametrize("case", CASES)
def test_the_host_build_gives_the_fortran_words(case, harness, tmp_path):
    for n in _steps(case):
        src = tmp_path / f"in{n}.dump"
        src.write_bytes(__import__("gzip").decompress((FIXTURES / case / f"in{n}.dump.gz").read_bytes()))
        out = tmp_path / f"out{n}.dump"
        subprocess.run([str(harness), str(src), str(out)], check=True)
        fortran, port = dump.read(FIXTURES / case / f"fortran{n}.dump"), dump.read(out)
        assert dump.compare(fortran, port, zero_sign=False) == {}, (case, n)


def _device():
    from woof import backend
    name = backend.active()
    if name not in ("cuda", "mlx"):
        pytest.skip(f"the device step needs CUDA or Metal (WOOF_BACKEND={name})")
    return name


@pytest.mark.parametrize("case", CASES)
def test_the_device_step_gives_the_fortran_words(case):
    _device()
    from woof_noahmp_v5 import column
    for n in _steps(case):
        out = column.step(dump.read(FIXTURES / case / f"in{n}.dump"))
        assert not out.pop("__stops__").any()
        fortran = dump.read(FIXTURES / case / f"fortran{n}.dump")
        assert dump.compare(fortran, out, skip=column.COLUMN_SCRATCH, zero_sign=False) == {}, (case, n)
