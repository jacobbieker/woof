"""WRF-Chem's CBM-Z background gas profile (chem_opt = 7, chem_in_opt = 0) against WRF, word for word.

tools/chem_wrf471_oracle/gasprofile/run_gasprofile_cbmz.F90 calls the byte-copied setup_gasprofile_map_cbmz /
input_chem_profile / make_chem_profile (chem/module_input_chem_data.F, identical in v4.7.1 and v4.8.1) for
chem_opt 7: real.exe's entry on 6 x 2 grids of 20 and 44 levels and make_chem_profile on the RADM2 lane's
hand-picked mass heights, PAR built from ALD, the HC3/HC5/HC8 rows, KET, OLI, OLT and ORA2.  Pure NumPy: runs on
every host.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from woof.verify.chem_oracle import load

ROOT = Path(__file__).resolve().parents[1] / "tests/data/oracles/chem/gasprofile_cbmz"


@pytest.fixture(scope="module")
def cases():
    return load(ROOT)


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def _assert_words(got, want, what):
    from woof.core.chem_gas_profile import CBMZ_GASES
    bad = [(name, int(np.sum(_bits(got[name]) != _bits(want[..., n]))))
           for n, name in enumerate(CBMZ_GASES) if not np.array_equal(_bits(got[name]), _bits(want[..., n]))]
    assert not bad, f"{what}: words differ in {bad}"


def test_fixture_checksums(cases):
    for line in (ROOT / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel


def test_tables_are_the_oracles_words(cases):
    from woof.core import chem_gas_profile as gp
    t = cases["tables_c7"]
    n = len(gp.CBMZ_GASES)
    assert int(t["numgas"]) == n + 1
    assert np.array_equal(gp.CBMZ_IREF, t["iref"][:n])
    assert np.array_equal(_bits(gp.CBMZ_FRACREF), _bits(t["fracref"][:n]))
    assert list(t["iref"][n + 1:n + 4]) == [26, 13, 11]


def test_initial_profile_matches_input_chem_profile(cases):
    from woof.core.chem_gas_profile import CBMZ_GASES, cbmz_background_profile, zsigf_from_geopotential
    for case in ("ic_c7_nz20", "ic_c7_nz44"):
        c = cases[case]
        ph = np.transpose(c["ph_1"], (1, 2, 0))
        phb = np.transpose(c["phb"], (1, 2, 0))
        chem = np.transpose(c["chem"], (1, 2, 0, 3))
        zf = zsigf_from_geopotential(ph, phb)
        got = cbmz_background_profile(zf, include_top=True)
        _assert_words(got, chem[..., 1:len(CBMZ_GASES) + 1], case)
        assert np.all(chem[..., len(CBMZ_GASES) + 1:] == np.float32(-7.0))   # the MOSAIC rows: untouched


def test_make_chem_profile_edge_heights(cases):
    from woof.core.chem_gas_profile import CBMZ_GASES, cbmz_profile_on_mass_levels
    c = cases["mk_c7"]
    _assert_words(cbmz_profile_on_mass_levels(c["z"][:, 0, 0]), c["chem"][:, 0, 0, 1:len(CBMZ_GASES) + 1], "mk_c7")
