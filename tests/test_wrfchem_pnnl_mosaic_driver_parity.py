"""MOSAIC v1's WRF driver layer (the PNNL opt-in), bitwise against WRF v4.8.1.

``woof_wrfchem_pnnl.mosaic.Setup`` runs WRF's own ``init_data_mosaic_asect`` on device from the Registry's species
indices and the namelist (chem_opt = 7, CBMZ_MOSAIC_4BIN, with emiss_opt = 4, ECBMZ_MOSAIC); then, one column per
thread on the chem array, the oracle's 28 columns of 20 levels each go through

* ``mosaic_aerchem_driver`` (chem and moist into rsub, the aerosol step, rsub back into chem),
* ``mosaic_drydep_driver`` (the aerosol dry deposition velocities),
* ``mosaic_addemiss`` (anthropogenic aerosol emissions; sea salt off and by the 1, 3 and 4 schemes).

The fixture is optional/wrfchem_pnnl/oracle/mosaic_driver/build.sh (gfortran -O0 -finit-local-zero, glibc 2.39).
Every test skips, naming the rule, unless ``WOOF_ENABLE_WRFCHEM_PNNL=1`` (the Battelle/PNNL terms).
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

FIX = optin.optional_root() / "wrfchem_pnnl" / "oracle" / "fixtures" / "mosaic_driver"
_STACKS: dict = {}


def _stack(mode, name):
    key = (mode, name)
    if key not in _STACKS:
        d = FIX / mode
        for line in (d / "MANIFEST.txt").read_text().splitlines():
            parts = line.split()
            if parts[0] == name:
                dims = tuple(int(x) for x in parts[3:])
                dtype = np.float32 if parts[1] == "f4" else np.int32
                raw = np.fromfile(d / f"{name}.bin", dtype=np.dtype(dtype).newbyteorder("<"))
                _STACKS[key] = raw.reshape(dims, order="F")
                break
        else:
            raise KeyError(name)
    return _STACKS[key]


def _cols(mode, name):
    """Every case, the case first: (ncase, ...) with Fortran's last-but-one dims reversed to C order."""
    a = _stack(mode, name)
    return np.ascontiguousarray(np.moveaxis(a, -1, 0).transpose(0, *range(a.ndim - 1, 0, -1)))


def _same(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    bad = np.argwhere(a.view(np.int32) != b.view(np.int32))
    assert bad.size == 0, (bad[:8].tolist(), a[tuple(bad[:8].T)], b[tuple(bad[:8].T)])


def test_fixtures_are_the_ones_the_build_hashed():
    for line in (FIX / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((FIX / rel.lstrip("*")).read_bytes()).hexdigest() == digest, rel


def test_the_cases_do_something():
    for mode in ("a", "e"):
        assert (_stack(mode, "chem_out") != _stack(mode, "chem_in")).any(axis=(0, 1)).sum() > 20, mode
    assert ((_stack("d", "ddvel") > 0).sum(axis=0) >= 40).all()           # the 4 sections' species and number
    assert set(_cols("e", "ipar")[:, 4].tolist()) == {0, 1, 3, 4}          # sea salt off and its 3 schemes


def test_the_generated_block_is_the_pinned_files_translation():
    src = os.environ.get("WOOF_WRF481_SOURCE")
    if not src:
        pytest.skip("WOOF_WRF481_SOURCE is not set (the transcriber reads your WRF v4.8.1 tree)")
    tool = optin.optional_root() / "wrfchem_pnnl" / "tools" / "transcribe_mosaic_driver.py"
    subprocess.run([sys.executable, str(tool), src, "--check"], check=True)


def _setup():
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import mosaic as mo
    return mo


def _by_runtime(mode):
    groups: dict = {}
    for c, rt in enumerate(_cols(mode, "runtime")):
        groups.setdefault(rt.tobytes(), []).append(c)
    return groups


@requires_gpu
def test_aerchem_driver_matches_the_oracle_word_for_word():
    mo = _setup()
    chem, moist, tpr, dt = (_cols("a", n) for n in ("chem_in", "moist", "tpr", "dt"))
    want = _cols("a", "chem_out")
    for rt, cases in _by_runtime("a").items():
        setup = mo.Setup(np.frombuffer(rt, np.int32))
        for c in cases:          # dt differs by case
            out, _ph = setup.aerchem(chem[c:c + 1], moist[c:c + 1], tpr[c:c + 1, 0], tpr[c:c + 1, 1],
                                     tpr[c:c + 1, 2], float(dt[c]), curr_secs=3600.0 * (c + 1), ktau=5 + c)
            _same(out[0], want[c])


@requires_gpu
def test_drydep_driver_matches_the_oracle_word_for_word():
    mo = _setup()
    chem, moist, tpr, ur = (_cols("d", n) for n in ("chem_in", "moist", "tpr", "ust_res"))
    dt = _cols("a", "dt")
    for rt, cases in _by_runtime("d").items():
        setup = mo.Setup(np.frombuffer(rt, np.int32))
        for c in cases:
            ddvel, out = setup.drydep(chem[c:c + 1], moist[c:c + 1], tpr[c:c + 1, 0], tpr[c:c + 1, 1],
                                      tpr[c:c + 1, 2], ur[c:c + 1, 0], ur[c:c + 1, 1], float(dt[c]),
                                      curr_secs=3600.0 * (c + 1), ktau=5 + c)
            _same(ddvel[0], _cols("d", "ddvel")[c])
            _same(out[0], _cols("d", "chem_out")[c])


@requires_gpu
def test_addemiss_matches_the_oracle_word_for_word():
    mo = _setup()
    chem, col, emis, ipar, fpar = (_cols("e", n) for n in ("chem_in", "col", "emis_ant", "ipar", "fpar"))
    for rt, cases in _by_runtime("e").items():
        setup = mo.Setup(np.frombuffer(rt, np.int32))
        for c in cases:
            out, flux = setup.addemiss(chem[c:c + 1], col[c:c + 1], emis[c:c + 1], ipar[c], float(fpar[c, 0]),
                                       float(fpar[c, 1]))
            _same(out[0], _cols("e", "chem_out")[c])
            _same(flux[:1], [_stack("e", "seas_flux")[c]])
