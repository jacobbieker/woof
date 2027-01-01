"""MOSAIC's cloud chemistry (the PNNL opt-in, chem_opt 9), bitwise against WRF v4.8.1.

``woof_wrfchem_pnnl.mosaic.Setup(runtime, kernel=CLOUDCHEM_KERNEL)`` runs WRF's own ``init_data_mosaic_asect`` for
CBMZ_MOSAIC_4BIN_AQ; then ``Setup.cloudchem`` runs ``mosaic_cloudchem_driver`` one column per thread: the cloud-borne
aerosol and the soluble gases into the CMU bulk aqueous chemistry (``aqoperator1``, integrated by DVODE), the
sulfate, nitrate and ammonium it makes distributed over the sections, the sections regridded.  The fixture is
optional/wrfchem_pnnl/oracle/mosaic_cloudchem/build.sh (gfortran -O0 -finit-local-zero, glibc 2.39): 28 columns of
20 levels, clouds of 0 to 6 levels, with and without H2O2/SO2 to oxidise and NO2 photolysis.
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

FIX = optin.optional_root() / "wrfchem_pnnl" / "oracle" / "fixtures" / "mosaic_cloudchem"


def _stack(name):
    for line in (FIX / "c" / "MANIFEST.txt").read_text().splitlines():
        parts = line.split()
        if parts[0] == name:
            dims = tuple(int(x) for x in parts[3:])
            dtype = np.float32 if parts[1] == "f4" else np.int32
            raw = np.fromfile(FIX / "c" / f"{name}.bin", dtype=np.dtype(dtype).newbyteorder("<"))
            return raw.reshape(dims, order="F")
    raise KeyError(name)


def _cols(name):
    """Every case first, Fortran's other dimensions reversed to C order."""
    a = _stack(name)
    return np.ascontiguousarray(np.moveaxis(a, -1, 0).transpose(0, *range(a.ndim - 1, 0, -1)))


def _same(a, b, what):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    bad = np.argwhere(a.view(np.int32) != b.view(np.int32))
    assert bad.size == 0, (what, bad[:8].tolist(), a[tuple(bad[:8].T)], b[tuple(bad[:8].T)])


def test_fixtures_are_the_ones_the_build_hashed():
    for line in (FIX / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((FIX / rel.lstrip("*")).read_bytes()).hexdigest() == digest, rel


def test_the_cases_do_something():
    changed = (_cols("chem_out") != _cols("chem_in")).any(axis=2)          # (case, species)
    assert changed.any(axis=1).sum() >= 20                                  # most cases change something
    assert (_cols("gas_aqfrac") > 0).any(axis=(1, 2)).sum() >= 15           # gases dissolve where there is cloud


def test_the_generated_block_is_the_pinned_files_translation():
    src = os.environ.get("WOOF_WRF481_SOURCE")
    if not src:
        pytest.skip("WOOF_WRF481_SOURCE is not set (the transcriber reads your WRF v4.8.1 tree)")
    tool = optin.optional_root() / "wrfchem_pnnl" / "tools" / "transcribe_mosaic_cloudchem.py"
    subprocess.run([sys.executable, str(tool), src, "--check"], check=True)


@requires_gpu
def test_cloudchem_matches_the_oracle_word_for_word():
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import mosaic as mo
    runtime = _stack("runtime")
    chem, moist, cols, dtk = _cols("chem_in"), _cols("moist"), _cols("cols"), _cols("dt_ktau")
    want_chem, want_ph, want_aq = _cols("chem_out"), _cols("ph_cw"), _cols("gas_aqfrac")
    setups = {}
    for c in range(runtime.shape[-1]):
        key = runtime[:, c].tobytes()
        if key not in setups:
            setups[key] = mo.Setup(runtime[:, c], kernel=mo.CLOUDCHEM_KERNEL)
        p, t, rho, alt, cld, no2 = (cols[c:c + 1, k] for k in range(6))
        out, ph, aq = setups[key].cloudchem(chem[c:c + 1], moist[c:c + 1], p, t, rho, alt, cld, no2,
                                             float(dtk[c, 0]), ktau=int(dtk[c, 1]), ktauc=int(dtk[c, 1]),
                                             numgas_aqfrac=want_aq.shape[1])
        _same(out[0], want_chem[c], f"chem case {c + 1}")
        _same(ph[0], want_ph[c], f"ph_cw case {c + 1}")
        _same(aq[0], want_aq[c], f"gas_aqfrac case {c + 1}")
