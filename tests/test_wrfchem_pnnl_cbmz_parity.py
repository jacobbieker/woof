"""WRF-Chem's CBM-Z gas phase (the PNNL opt-in), bitwise against WRF v4.8.1.

``woof_wrfchem_pnnl.cbmz.Cbmz`` runs, one column per thread, on the oracle's 28 columns of 20 levels for chem_opt = 7
(CBMZ_MOSAIC_4BIN) with emiss_opt = 4 (ECBMZ_MOSAIC): ``cbmz_driver`` (the mechanism by RODAS3, through day and
night, 60-780 s steps), ``cbmz_addemiss_anthro`` (anthropogenic gas emissions) and ``cbmz_init_wrf_mixrats`` (the HCl
start profile).  The fixture is optional/wrfchem_pnnl/oracle/cbmz/build.sh (gfortran -O0 -finit-local-zero, glibc
2.39).  Every test skips, naming the rule, unless ``WOOF_ENABLE_WRFCHEM_PNNL=1`` (the Battelle/PNNL terms).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import requires_gpu
from woof import optin

REASON = optin.unavailable_reason("wrfchem_pnnl")
pytestmark = pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")

FIX = optin.optional_root() / "wrfchem_pnnl" / "oracle" / "fixtures" / "cbmz"
_STACKS: dict = {}


def _cols(mode, name):
    """Every case, the case first, Fortran's other dimensions reversed to C order."""
    key = (mode, name)
    if key not in _STACKS:
        d = FIX / mode
        for line in (d / "MANIFEST.txt").read_text().splitlines():
            parts = line.split()
            if parts[0] == name:
                dims = tuple(int(x) for x in parts[3:])
                dtype = np.float32 if parts[1] == "f4" else np.int32
                a = np.fromfile(d / f"{name}.bin", dtype=np.dtype(dtype).newbyteorder("<")).reshape(dims, order="F")
                _STACKS[key] = np.ascontiguousarray(np.moveaxis(a, -1, 0).transpose(0, *range(a.ndim - 1, 0, -1)))
                break
        else:
            raise KeyError(name)
    return _STACKS[key]


def _same(a, b, what):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    bad = np.argwhere(a.view(np.int32) != b.view(np.int32))
    assert bad.size == 0, (what, bad[:8].tolist(), a[tuple(bad[:8].T)], b[tuple(bad[:8].T)])


def test_fixtures_are_the_ones_the_build_hashed():
    for line in (FIX / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((FIX / rel.lstrip("*")).read_bytes()).hexdigest() == digest, rel


def test_the_cases_do_something():
    for mode in ("c", "e", "i"):
        moved = (_cols(mode, "chem_out") != _cols(mode, "chem_in")).any(axis=(1, 2))
        assert moved.sum() >= 27, mode
    assert (_cols("c", "col")[:, 9:] == 0).all(axis=(1, 2)).any()          # night columns
    assert (_cols("c", "col")[:, 9:] > 0).any(axis=(1, 2)).any()           # day columns


def test_the_generated_block_is_the_pinned_files_translation():
    src = os.environ.get("WOOF_WRF481_SOURCE")
    if not src:
        pytest.skip("WOOF_WRF481_SOURCE is not set (the transcriber reads your WRF v4.8.1 tree)")
    tool = optin.optional_root() / "wrfchem_pnnl" / "tools" / "transcribe_cbmz.py"
    subprocess.run([sys.executable, str(tool), src, "--check"], check=True)


def _cbmz(mode, c):
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import cbmz
    return cbmz.Cbmz(_cols(mode, "runtime")[c])


@requires_gpu
def test_cbmz_driver_matches_the_oracle_word_for_word():
    for c in range(_cols("c", "chem_in").shape[0]):
        cz = _cbmz("c", c)
        fpar, ipar = _cols("c", "fpar")[c], _cols("c", "ipar")[c]
        chem, vdrog3 = cz.step(_cols("c", "chem_in")[c:c + 1], _cols("c", "moist")[c:c + 1], _cols("c", "col")[c:c + 1],
                               dtstep=float(fpar[0]), ktau=int(ipar[0]), julday=int(ipar[2]), gmt=float(fpar[2]),
                               curr_secs=600.0 * (c + 1))
        _same(chem[0], _cols("c", "chem_out")[c], ("chem", c))
        _same(vdrog3[0], _cols("c", "vdrog3")[c], ("vdrog3", c))


@requires_gpu
def test_cbmz_addemiss_and_init_match_the_oracle_word_for_word():
    for c in range(_cols("e", "chem_in").shape[0]):
        cz = _cbmz("e", c)
        out = cz.addemiss(_cols("e", "chem_in")[c:c + 1], _cols("e", "col")[c:c + 1], _cols("e", "emis_ant")[c:c + 1],
                          dtstep=float(_cols("e", "fpar")[c][0]), kemit=int(_cols("e", "ipar")[c][4]))
        _same(out[0], _cols("e", "chem_out")[c], ("addemiss", c))
        cz = _cbmz("i", c)
        out = cz.init(_cols("i", "chem_in")[c:c + 1], _cols("i", "col")[c:c + 1], numgas=int(_cols("i", "ipar")[c][3]))
        _same(out[0], _cols("i", "chem_out")[c], ("init", c))
