"""MOSAIC v1's column step (the PNNL opt-in), bitwise against WRF v4.8.1.

What ``mosaic_aerchem_driver`` runs for one (i, j) between its two ``mapaer_tofrom_host`` calls -- ``aerchemistry``
(``mosaic`` and the section regridding ``move_sections`` on every level), new-particle formation
(``mosaic_newnuc_1clm``) and coagulation (``mosaic_coag_1clm``) -- run by ``woof_wrfchem_pnnl.mosaic.launch_column``
on the oracle's 42 columns of 20 levels for chem_opt = 7 (CBMZ_MOSAIC_4BIN), set up by WRF's own
``init_data_mosaic_asect``: the 14 compositions of the box oracle thinning with height, relative humidity 0.20-0.97
over the levels, 60-900 s steps, n2o5_hetchem 0, 1 and 2, nucleation aloft in the clean columns.  The fixture is
optional/wrfchem_pnnl/oracle/mosaic_column/build.sh (gfortran -O0 -finit-local-zero, glibc 2.39).  Every test
skips, naming the rule, unless ``WOOF_ENABLE_WRFCHEM_PNNL=1`` (the Battelle/PNNL terms).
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

FIX = optin.optional_root() / "wrfchem_pnnl" / "oracle" / "fixtures" / "mosaic_column"
_STACKS: dict = {}


def _stack(name):
    """The array for every column, the column the last dimension."""
    if name not in _STACKS:
        d = FIX / "columns"
        for line in (d / "MANIFEST.txt").read_text().splitlines():
            parts = line.split()
            if parts[0] == name:
                dims = tuple(int(x) for x in parts[3:])
                dtype = np.float32 if parts[1] == "f4" else np.int32
                raw = np.fromfile(d / f"{name}.bin", dtype=np.dtype(dtype).newbyteorder("<"))
                _STACKS[name] = raw.reshape(dims, order="F")
                break
        else:
            raise KeyError(name)
    return _STACKS[name]


def _col(name, c):
    a = _stack(name)[..., c]
    return a[()] if a.ndim == 0 else np.ascontiguousarray(a)


def test_fixtures_are_the_ones_the_build_hashed():
    for line in (FIX / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((FIX / rel.lstrip("*")).read_bytes()).hexdigest() == digest, rel


def test_the_columns_reach_the_processes():
    ncol = _stack("dtchem").shape[-1]
    assert ncol == 42
    assert set(_stack("n2o5").tolist()) == {0, 1, 2}
    rin, rout = _stack("rsub_in"), _stack("rsub_out")
    # number changes beyond what mosaic alone does: new particles in the first section somewhere
    assert (rout != rin).any(axis=(0, 1)).sum() > 38
    assert (_stack("istat") == 0).all()


def test_the_generated_block_is_the_pinned_files_translation():
    """The committed kernel is the transcriber's output (needs your WRF tree; nothing of it is committed)."""
    src = os.environ.get("WOOF_WRF481_SOURCE")
    if not src:
        pytest.skip("WOOF_WRF481_SOURCE is not set (the transcriber reads your WRF v4.8.1 tree)")
    tool = optin.optional_root() / "wrfchem_pnnl" / "tools" / "transcribe_mosaic_column.py"
    subprocess.run([sys.executable, str(tool), src, "--check"], check=True)


@requires_gpu
def test_mosaic_column_matches_the_oracle_word_for_word():
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import mosaic as mo
    ncol = _stack("dtchem").shape[-1]
    groups: dict = {}
    for c in range(ncol):
        key = (_col("setup_i", c).tobytes(), _col("setup_f", c).tobytes(), float(_col("dtchem", c)))
        groups.setdefault(key, []).append(c)
    checked = 0
    for (si, sf, dt), cols in groups.items():
        rsub = np.stack([_col("rsub_in", c).T for c in cols])          # (ncol, nk, nl)
        clm = np.stack([_col("clm", c).T for c in cols])
        out, status = mo.launch_column(np.frombuffer(si, np.int32), np.frombuffer(sf, np.float32), rsub, clm, dt)
        assert not status[:, 2].any(), dict(zip(cols, status[:, 2]))
        for k, c in enumerate(cols):
            want = _col("rsub_out", c).T
            bad = np.argwhere(out[k].view(np.int32) != want.view(np.int32))
            assert bad.size == 0, (c, bad[:8].tolist(), out[k][tuple(bad[:8].T)], want[tuple(bad[:8].T)])
            assert status[k, :2].tolist() == _col("istat", c).tolist(), c
            checked += 1
    assert checked == ncol
