"""BEIS 3.1.4 biogenic emissions (bio_emiss_opt = 2, the WRF-Chem opt-in), word for word against WRF v4.8.1.

optional/wrfchem_pnnl/oracle/beis/run_beis.F90 runs the unmodified bio_emissions_beis314
(chem/module_bioemi_beis314.F, compiled whole) and add_biogenics (chem/module_emissions_anthropogenics.F,
case BEIS314) for RADM2SORG on 24 x 10 columns in eight cases: days on both sides of the growing season
(91..304) and its edges, every hour kind, day and night columns, the coszen threshold, slai on both sides of
0.1, the 315 K clamp and both hrno temperature branches.  add_biogenics runs twice on the same ebio.  Every
ebio word the RADM2 rows read and every touched chem word after each add must equal the Fortran's.  Every
test skips, naming the rule, unless ``WOOF_ENABLE_WRFCHEM_PNNL=1``.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from conftest import requires_gpu
from woof import optin
from woof.verify.chem_oracle import load

REASON = optin.unavailable_reason("wrfchem_pnnl")
pytestmark = pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")

FIX = optin.optional_root() / "wrfchem_pnnl" / "oracle" / "fixtures" / "beis"
CASES = tuple(range(1, 9))
#: The oracle's stacked sebio planes (run_beis.F90 se_names) and ebio planes (out_names, the subroutine's
#: argument order).
SE_NAMES = ("iso", "oli", "api", "lim", "xyl", "hc3", "ete", "olt", "ket", "ald", "hcho", "eth", "ora2", "co",
            "nr", "sesq", "mbo")
OUT_NAMES = ("iso", "oli", "api", "lim", "xyl", "hc3", "ete", "olt", "ket", "ald", "hcho", "eth", "ora2", "co",
             "nr", "no", "sesq", "mbo")
#: The kernel's slots (ol2 reads ebio_ete).
EBIO = ("iso", "oli", "xyl", "hc3", "olt", "ket", "ald", "hcho", "eth", "ora2", "co", "no", "ete")


def _plane(a):
    return np.ascontiguousarray(np.transpose(a, (1, 0)), dtype=np.float32)


def test_fixture_checksums_and_coverage():
    for line in (FIX / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((FIX / rel).read_bytes()).hexdigest() == digest, rel
    cases = load(FIX)
    days = []
    for c in CASES:
        case = cases[f"case{c}"]
        assert int(case["upper_unchanged"]) == 1 and int(case["rest_unchanged"]) == 1
        days.append(int(case["julday"]))
    assert min(days) < 91 <= max(days) and max(days) > 304


def test_clock_and_refused_day():
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import beis
    cases = load(FIX)
    for c in CASES:
        case = cases[f"case{c}"]
        assert beis.gmtp(float(case["curr_secs"]), float(case["gmt"])).view(np.uint32) == \
            np.float32(case["gmtp"]).view(np.uint32)
    assert beis.refuse_day(0) and not beis.refuse_day(1) and not beis.refuse_day(366)


@requires_gpu
@pytest.mark.parametrize("case", CASES)
def test_beis_matches_wrf_word_for_word(case):
    import cupy as cp
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import beis

    data = load(FIX)[f"case{case}"]
    chem_in = data["chem_in"]
    nx, ny, nslot = chem_in.shape
    assert nslot == len(beis.ROWS)
    rows = [cp.asarray(_plane(chem_in[..., s])[None]) for s in range(nslot)]
    ebio = cp.full((nslot, ny, nx), np.nan, dtype=cp.float32)
    se = data["sebio"]
    inputs = {"sebio": cp.asarray(np.stack([_plane(se[..., SE_NAMES.index(n[6:].lower())])
                                            for n in beis.SEBIO])),
              "noag": cp.asarray(np.stack([_plane(data["noag"][..., k]) for k in range(3)])),
              "slai": cp.asarray(_plane(data["slai"]))}
    planes = {k: cp.asarray(_plane(data[v])) for k, v in (
        ("t1", "t_phy"), ("p1", "p_phy"), ("gsw", "gsw"), ("xlat", "xlat"), ("xlong", "xlong"),
        ("rho1", "rho_phy"), ("dz1", "dz8w"))}
    kwargs = dict(inputs=inputs, julday=int(data["julday"]),
                  gmtp_hours=beis.gmtp(float(data["curr_secs"]), float(data["gmt"])),
                  dtstep=float(np.float32(data["dtstep"])), **planes)
    beis.launch_beis(rows, ebio, compute=True, **kwargs)
    got = cp.asnumpy(ebio)
    bad = [n for s, n in enumerate(EBIO)
           if not np.array_equal(got[s].view(np.uint32), _plane(data["ebio"][..., OUT_NAMES.index(n)]).view(np.uint32))]
    assert not bad, bad
    for step, compute in (("chem_step1", None), ("chem_step2", False)):
        if compute is not None:
            beis.launch_beis(rows, ebio, compute=compute, **kwargs)
        for s, row in enumerate(rows):
            assert np.array_equal(cp.asnumpy(row)[0].view(np.uint32),
                                  _plane(data[step][..., s]).view(np.uint32)), (step, beis.ROWS[s])


def test_config_and_hex_door():
    from dataclasses import replace
    from woof.config import ConfigurationRefused, RunConfig, validate_chem_config
    from woof.hex.chem_wrf import knobs

    base = RunConfig(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0, dt=18.0, run_seconds=60.0,
                     chem_sets="radm2", chem_conv_tr=0, bl_pbl_physics=1, bio_emiss_opt=2)
    with pytest.raises(ConfigurationRefused, match="bio_emiss_input"):
        validate_chem_config(base)
    validate_chem_config(replace(base, bio_emiss_input="/data/wrfbiochemi_d01"))
    with pytest.raises(ValueError, match="MPAS mesh"):
        knobs({"chem_sets": "radm2", "chem_conv_tr": 0, "bio_emiss_opt": 2})


def test_rows_are_add_biogenics_beis_rows():
    optin.load("wrfchem_pnnl")
    from woof import chem_table
    from woof.core.chem_beis import KEY, ROWS
    from woof_wrfchem_pnnl import beis
    assert ROWS == beis.ROWS
    for name in ("radm2", "radm2sorg"):
        assert sorted(r.name for r in chem_table.load_sets([name]).rows_for(KEY)) == sorted(ROWS)
