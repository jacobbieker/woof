# WOOF-OPTIN: noahmp-v5
"""The host-side NoahmpIO init (NoahmpIOVarInitDefault + NoahmpReadTable) against MPAS v8.4.2's Fortran, word for
word (UCAR's Noah-MP terms).

THE BREAKAGES THESE PREVENT
---------------------------
1. kernels/noahmp_v5_init.py stops being what tools/translate_init.py makes of the pinned NoahmpIOVarInitMod.F90,
   NoahmpReadTableMod.F90 and mpas_atmphys_lsm_noahmpinit.F (NOAHMP_V5_MPAS_SOURCE: an MPAS-Model tree at
   f34984b2c).
2. host_init.default_state drifts from gfortran: every NoahmpIO member of the fixtures (oracle/oracle.F90 mode
   ``default``, MPAS's own routines compiled at the native library's flags, oracle/grade_init.py) must come back
   with the same kind, lower bounds, shape and bits (NaN payloads and the sign of zero included), for
   MODIFIED_IGBP_MODIS_NOAH and USGS under MPAS's default switches and iopt_soil = 3 (which allocates soilcomp
   and soilcl1..4); members it does not return must be scalars still at NoahmpIO_type's static initial values.
3. data/NoahmpTable.TBL stops being upstream's table byte for byte (its sha256, checked at load).
4. The NAMELIST reader rounds a real twice (decimal -> binary64 -> binary32) instead of once as gfortran's
   strtof does, or quietly invents a value the Fortran leaves undefined (IRRI, which the table never sets;
   arrays NoahmpIOVarInitDefault allocates and never assigns; a land-use name the table does not know).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE / "oracle"))
sys.path.insert(0, str(PACKAGE))
import dump  # noqa: E402
import grade_init  # noqa: E402
from case import DEFAULT_OPTIONS  # noqa: E402
from woof_noahmp_v5 import host_init  # noqa: E402

FIXTURES = HERE / "host_init_fixtures"
CASES = sorted(p.name for p in FIXTURES.iterdir() if p.is_dir())
GENERATED = PACKAGE / "woof_noahmp_v5" / "kernels" / "noahmp_v5_init.py"
NEVER_ASSIGNED = ["gddxy", "grainxy", "nonriverxy", "rechclim", "rivermask"]


def _source():
    source = os.environ.get("NOAHMP_V5_MPAS_SOURCE")
    if not source:
        pytest.skip("set NOAHMP_V5_MPAS_SOURCE to an MPAS-Model f34984b2c tree")
    return Path(source)


def test_the_init_data_is_the_transcription_of_the_pin():
    source = _source()
    r = subprocess.run([sys.executable, str(PACKAGE / "tools" / "translate_init.py"), str(source), str(GENERATED),
                        "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_the_table_is_upstreams_byte_for_byte():
    raw = host_init.TABLE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == host_init.TABLE_SHA256
    assert host_init.table_text() == raw.decode("ascii")
    if os.environ.get("NOAHMP_V5_MPAS_SOURCE"):
        upstream = _source() / "src/core_atmosphere/physics/physics_noahmp/parameters/NoahmpTable.TBL"
        assert upstream.read_bytes() == raw


def _inputs(fortran):
    dims = {k: int(fortran[k].value) for k in host_init.DIMENSIONS}
    options = {k: int(fortran[k].value) for k in DEFAULT_OPTIONS}
    return dims, options, bytes(fortran["llanduse"].value).decode().rstrip()


@pytest.mark.parametrize("case", CASES)
def test_default_state_gives_the_fortran_words(case):
    fortran = dump.read(FIXTURES / case / "fortran.dump.gz")
    dims, options, llanduse = _inputs(fortran)
    port = host_init.default_state(**dims, options=options, llanduse=llanduse, undefined_locals={"irri": 0.0},
                                   allocated_undefined="omit")
    bad, words = grade_init.compare(fortran, port, skip=("irri_table", *NEVER_ASSIGNED))
    assert bad == {}, (case, bad)
    assert words > 7000
    assert sorted(n for n, m in fortran.items() if np.ndim(m.value) and n not in port) == NEVER_ASSIGNED


def test_what_the_fortran_leaves_undefined_is_refused_by_name():
    kw = dict(its=1, ite=3, kts=1, kte=55, nsoil=4, nsnow=3, options=DEFAULT_OPTIONS)
    with pytest.raises(host_init.Undefined, match="irri"):
        host_init.default_state(**kw, llanduse="USGS", allocated_undefined="omit")
    with pytest.raises(host_init.Undefined, match="gddxy"):
        host_init.default_state(**kw, llanduse="USGS", undefined_locals={"irri": 0.0})
    with pytest.raises(host_init.Undefined, match="isurban"):
        host_init.default_state(**kw, llanduse="NLCD40", undefined_locals={"irri": 0.0}, allocated_undefined="omit")
    zero = host_init.default_state(**kw, llanduse="USGS", undefined_locals={"irri": 0.0}, allocated_undefined="zero")
    assert zero["gddxy"].lb == [1] and not np.asarray(zero["gddxy"].value).any()


def test_reals_round_once_to_binary32():
    # 1 + 2**-24 + 1e-33: binary64 rounds it to 1 + 2**-24, a binary32 tie that then goes to 1.0; once, it is
    # 1 + 2**-23 (what strtof gives)
    text = "1.000000059604644775390625000000001"
    assert host_init.decimal_to_float32(text) == np.float32(1 + 2 ** -23)
    assert np.float32(float(text)) == np.float32(1.0)
    for text, want in (("3.E4", 3.0e4), ("-0.0", -0.0), ("1.0D-4", 1.0e-4), ("268", 268.0), ("1.4E-45", 1.4e-45)):
        got = host_init.decimal_to_float32(text)
        assert got.view(np.uint32) == np.float32(want).view(np.uint32), text


def test_the_namelist_reader_keeps_unset_elements_and_reads_nulls_and_repeats():
    spec = {"kind": 1, "dims": ((1, 6),), "charlen": None, "init": None}
    var = host_init._Var("x", spec)
    var.value[:] = 7.0
    var.defined[:] = True
    f = host_init.NamelistFile("! &g in a comment\n&g\n x = 1.5, , 2*2.5 ! note\n /\n")
    f.read("g", {"x": var})
    assert var.value.tolist() == [1.5, 7.0, 2.5, 2.5, 7.0, 7.0]
    with pytest.raises(host_init.NamelistError, match="cannot match"):
        host_init.NamelistFile("&g\n y = 1\n/\n").read("g", {"x": var})
