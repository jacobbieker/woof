"""Every kernel tools/chem_f2cu translates is still what the translator makes of its pinned WRF source.

THE BREAKAGE THIS PREVENTS.  tools/chem_f2cu is shared: the WRF-Chem MADE/SORGAM and Fast-TUV kernels and the
PNNL activation opt-in are generated with it, and other translators import its exact-arithmetic helpers (the
Noah-MP v5.0 opt-in reads them).  A change to the translator that moves one generated character of an existing
kernel would change words nobody re-graded.  Each transcriber's ``--check`` regenerates its block from the pinned
WRF v4.7.1 files and compares it with the committed kernel.  Set WOOF_WRF471_SOURCE to a WRF v4.7.1 tree (and
WOOF_WRF481_SOURCE to a v4.8.1 tree for the MOSAIC opt-in); every file read is checked against the transcriber's
SOURCES.sha256.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRANSCRIBERS = ["tools/chem_sorgam/transcribe_sorgam.py", "tools/chem_ftuv/transcribe_ftuv.py",
                "optional/wrfchem_pnnl/tools/transcribe_activate.py"]
#: transcribers pinned to WRF v4.8.1 (WOOF_WRF481_SOURCE)
TRANSCRIBERS_481 = ["optional/wrfchem_pnnl/tools/transcribe_mosaic.py",
                    "optional/wrfchem_pnnl/tools/transcribe_mosaic_column.py",
                    "optional/wrfchem_pnnl/tools/transcribe_mosaic_driver.py",
                    "optional/wrfchem_pnnl/tools/transcribe_cbmz.py",
                    "optional/wrfchem_pnnl/tools/transcribe_mosaic_cloudchem.py"]


@pytest.mark.parametrize("tool", TRANSCRIBERS)
def test_a_chem_f2cu_kernel_regenerates_byte_for_byte(tool):
    source = os.environ.get("WOOF_WRF471_SOURCE")
    if not source:
        pytest.skip("set WOOF_WRF471_SOURCE to a WRF v4.7.1 tree to regenerate the chem_f2cu kernels")
    if not (ROOT / tool).is_file():
        pytest.skip(f"{tool} is not in this tree")
    r = subprocess.run([sys.executable, str(ROOT / tool), source, "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


@pytest.mark.parametrize("tool", TRANSCRIBERS_481)
def test_a_chem_f2cu_kernel_of_wrf481_regenerates_byte_for_byte(tool):
    source = os.environ.get("WOOF_WRF481_SOURCE")
    if not source:
        pytest.skip("set WOOF_WRF481_SOURCE to a WRF v4.8.1 tree to regenerate the v4.8.1 chem_f2cu kernels")
    if not (ROOT / tool).is_file():
        pytest.skip(f"{tool} is not in this tree")
    r = subprocess.run([sys.executable, str(ROOT / tool), source, "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def test_every_user_of_chem_f2cu_is_listed():
    """A new generated kernel joins the list above, so the guard keeps covering every output."""
    users = sorted(str(p.relative_to(ROOT)) for d in ("tools", "optional") for p in (ROOT / d).rglob("*.py")
                   if "import f2cu" in p.read_text(encoding="utf-8", errors="ignore")
                   and "chem_f2cu" in p.read_text(encoding="utf-8", errors="ignore"))
    readers = {"optional/noahmp_v5/tools/translate.py"}      # helpers only; its own output is graded there
    listed = set(TRANSCRIBERS) | set(TRANSCRIBERS_481)
    assert set(users) - readers <= listed, set(users) - readers - listed
