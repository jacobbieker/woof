"""WRF-Chem's sectional aerosol optics on MOSAIC (the PNNL opt-in, aer_op_opt 3-5), bitwise against WRF v4.8.1.

``woof_wrfchem_pnnl.mosaic.Setup(runtime, kernel=OPTICS_KERNEL)`` runs WRF's own ``init_data_mosaic_asect`` for
CBMZ_MOSAIC_4BIN_AQ; then ``Setup.optics`` runs ``optical_averaging`` one column per thread as optical_driver calls
it for aer_op_opt 3 (VOLUME_EXACT), 4 (MAXWELL_EXACT) and 5 (SHELL_EXACT): ``optical_prep_sectional``'s wet and core
radii and refractive indices, then ``mieaer_sc``'s core/shell Mie (``miedriver``, ``DMIESS``, ``PFCNPARTICLE``,
``lpcoefjcb``) at 300, 400, 600 and 999 nm.  The fixture is optional/wrfchem_pnnl/oracle/mosaic_optics/build.sh
(gfortran -O0 -finit-local-zero, glibc 2.39): 20 columns of 20 levels for each option, with aerosol water, emptied,
pure black carbon and thinned sections.  Every test skips, naming the rule, unless ``WOOF_ENABLE_WRFCHEM_PNNL=1``.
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

FIX = optin.optional_root() / "wrfchem_pnnl" / "oracle" / "fixtures" / "mosaic_optics"
OUTPUTS = ("tauaersw", "extaersw", "gaersw", "waersw", "bscoefsw", "l2aer", "l3aer", "l4aer", "l5aer", "l6aer",
           "l7aer", "tauaerlw", "extaerlw")


def _stack(name, mode):
    for line in (FIX / mode / "MANIFEST.txt").read_text().splitlines():
        parts = line.split()
        if parts[0] == name:
            dims = tuple(int(x) for x in parts[3:])
            dtype = np.float32 if parts[1] == "f4" else np.int32
            raw = np.fromfile(FIX / mode / f"{name}.bin", dtype=np.dtype(dtype).newbyteorder("<"))
            return raw.reshape(dims, order="F")
    raise KeyError(name)


def _cols(name, mode):
    """Every case first, Fortran's other dimensions reversed to C order."""
    a = _stack(name, mode)
    return np.ascontiguousarray(np.moveaxis(a, -1, 0).transpose(0, *range(a.ndim - 1, 0, -1)))


def _same(a, b, what):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    bad = np.argwhere(a.view(np.int32) != b.view(np.int32))
    assert bad.size == 0, (what, bad.shape[0], bad[:8].tolist(), a[tuple(bad[:8].T)], b[tuple(bad[:8].T)])


def test_fixtures_are_the_ones_the_build_hashed():
    for line in (FIX / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((FIX / rel.lstrip("*")).read_bytes()).hexdigest() == digest, rel


def test_the_cases_do_something():
    for mode in "345":
        tau = _cols("tauaersw", mode)
        assert np.isfinite(tau).all() and (tau > 1e-6).any(axis=(1, 2)).sum() >= 18, mode
        assert (_cols("tauaerlw", mode) == np.float32(1e-20)).all(), mode      # the exact Mie has no longwave
    # the three mixing rules differ
    assert (_cols("tauaersw", "3") != _cols("tauaersw", "4")).any()
    assert (_cols("tauaersw", "3") != _cols("tauaersw", "5")).any()


def test_the_generated_block_is_the_pinned_files_translation():
    src = os.environ.get("WOOF_WRF481_SOURCE")
    if not src:
        pytest.skip("WOOF_WRF481_SOURCE is not set (the transcriber reads your WRF v4.8.1 tree)")
    tool = optin.optional_root() / "wrfchem_pnnl" / "tools" / "transcribe_mosaic_optics.py"
    subprocess.run([sys.executable, str(tool), src, "--check"], check=True)


@requires_gpu
@pytest.mark.parametrize("aer_op_opt", [3, 4, 5])
def test_optics_match_the_oracle_word_for_word(aer_op_opt):
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import mosaic as mo
    mode = str(aer_op_opt)
    runtime = _stack("runtime", mode)
    setup = mo.Setup(runtime[:, 0], kernel=mo.OPTICS_KERNEL)
    got = setup.optics(_cols("chem_in", mode), _cols("alt", mode), _cols("dz8w", mode), aer_op_opt)
    for name in OUTPUTS:
        _same(got[name], _cols(name, mode), (aer_op_opt, name))
