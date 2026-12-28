"""MOSAIC v1's box (the PNNL opt-in), bitwise against WRF v4.8.1.

``mosaic`` from chem/module_mosaic_therm.F, run by ``woof_wrfchem_pnnl.mosaic`` on the oracle's 168 boxes of the
4-bin CBM-Z/MOSAIC packages (chem_opt 7 and 9): acidic sulfate, ammonium nitrate, sea salt with chloride
displacement, ammonia-free and sulfate-rich sea salt, cold ammonium nitrate and chloride, dust, organics, mixed
polluted boxes, near-clean and aerosol-free boxes; dry to near-saturated air,
255-310 K, both water hysteresis legs, 60-900 s steps and n2o5_hetchem 0, 1 and 2.  The fixture is
optional/wrfchem_pnnl/oracle/mosaic/build.sh (gfortran -O0, glibc 2.39).  Every test skips, naming the rule,
unless ``WOOF_ENABLE_WRFCHEM_PNNL=1`` (the Battelle/PNNL terms).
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

FIX = optin.optional_root() / "wrfchem_pnnl" / "oracle" / "fixtures" / "mosaic"


_STACKS: dict = {}


def _stack(name, where="cases"):
    """The array for every box, the box the last dimension (build.sh stacks oracle_io's one-case files)."""
    key = (where, name)
    if key not in _STACKS:
        d = FIX / where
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


def _load(case, name, where="cases"):
    a = _stack(name, where)[..., int(case[1:]) - 1]
    return a[()] if a.ndim == 0 else np.ascontiguousarray(a)


def _cases():
    return [f"c{k + 1:03d}" for k in range(_stack("istat").shape[-1])]


def test_fixtures_are_the_ones_the_build_hashed():
    for line in (FIX / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((FIX / rel.lstrip("*")).read_bytes()).hexdigest() == digest, rel


def _has_empty_section(case):
    rin = _load(case, "rsub_in")
    # 11 per section from position 18 (run_mosaic.F90's layout): so4 no3 cl nh4 na oin oc bc hysw water num
    return any(not rin[17 + 11 * s:17 + 11 * s + 8].any() for s in range(4))


def test_wrf_column_order_matters_only_where_a_section_is_empty():
    """WRF calls the boxes in turn with the module state left over.  Each box in a fresh process (WRF's first
    box, and the kernel's default) gives the same words except where a section is empty: equilibrium reads that
    section's kg, which only the box before it set (mosaic.launch_box's docstring)."""
    differ = [c for c in _cases()
              if _load(c, "rsub_out").tobytes() != _load(c, "rsub_out", "sequential").tobytes()]
    assert 0 < len(differ) < 10, differ
    assert all(_has_empty_section(c) for c in differ), differ


def test_the_cases_reach_the_branches():
    cases = _cases()
    assert len(cases) == 168
    rh = np.array([_load(c, "clm")[2] for c in cases])
    n2o5 = {int(_load(c, "setup_i")[_SETUP_N2O5]) for c in cases}
    assert rh.min() < 0.3 and rh.max() > 0.98 and n2o5 == {0, 1, 2}
    moved = [np.any(_load(c, "rsub_out") != _load(c, "rsub_in")) for c in cases]
    assert sum(moved) > 140
    assert all(int(_load(c, "istat")) >= 0 for c in cases)


def test_the_generated_block_is_the_pinned_files_translation():
    """The committed kernel is the transcriber's output (needs your WRF tree; nothing of it is committed)."""
    src = os.environ.get("WOOF_WRF481_SOURCE")
    if not src:
        pytest.skip("WOOF_WRF481_SOURCE is not set (the transcriber reads your WRF v4.8.1 tree)")
    tool = optin.optional_root() / "wrfchem_pnnl" / "tools" / "transcribe_mosaic.py"
    subprocess.run([sys.executable, str(tool), src, "--check"], check=True)


def _setup_index(name):
    """Position of an int setup field in the setup_i stream (setup_fields.inc's order)."""
    text = (optin.optional_root() / "wrfchem_pnnl" / "oracle" / "mosaic" / "setup_fields.inc").read_text()
    at = 0
    for line in text.splitlines():
        if not line.strip().startswith("call put_i"):
            continue
        field, size = line.split("([", 1)[1].split("],")
        if field == name:
            return at
        at += int(size.strip(" )"))
    raise KeyError(name)


_SETUP_N2O5 = _setup_index("n2o5_flag") if REASON is None else 0


@requires_gpu
def test_mosaic_matches_the_oracle_word_for_word():
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import mosaic as mo
    groups: dict = {}
    for case in _cases():
        key = (_load(case, "setup_i").tobytes(), _load(case, "setup_f").tobytes(), float(_load(case, "dtchem")))
        groups.setdefault(key, []).append(case)
    checked = 0
    for (si, sf, dt), cases in groups.items():
        rsub = np.stack([_load(c, "rsub_in") for c in cases])
        clm = np.stack([_load(c, "clm") for c in cases])
        out, istat, fatal = mo.launch_box(np.frombuffer(si, np.int32), np.frombuffer(sf, np.float32), rsub, clm,
                                          dt)
        assert not fatal.any(), dict(zip(cases, fatal))
        for k, case in enumerate(cases):
            want = _load(case, "rsub_out")
            bad = np.flatnonzero(out[k].view(np.int32) != want.view(np.int32))
            assert bad.size == 0, (case, bad[:8], out[k][bad[:8]], want[bad[:8]])
            assert int(istat[k]) == int(_load(case, "istat")), case
            checked += 1
    assert checked == 168


@requires_gpu
def test_mosaic_replays_wrfs_column_order_word_for_word():
    """With the state carried box to box, the kernel gives WRF's in-turn words for all 168 boxes, the ones the
    stale kg moves included."""
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import mosaic as mo
    state = None
    for case in _cases():
        out, _istat, fatal, state = mo.launch_box(
            _load(case, "setup_i"), _load(case, "setup_f"), _load(case, "rsub_in")[None], _load(case, "clm")[None],
            float(_load(case, "dtchem")), state=state, return_state=True)
        assert not fatal.any(), case
        assert out[0].tobytes() == _load(case, "rsub_out", "sequential").tobytes(), case
