"""Wesely gas dry deposition of the CBMZ_MOSAIC_4BIN set (chem_opt 7) against unmodified WRF-Chem.

The fixtures are the Fortran's own output (tools/chem_wrf471_oracle/wesely/run_wesely_cbmz.F90: the RADM2 driver's
columns with the 53 gases of Registry/registry.chem:3948 at chem indices 2:54 and chem_opt = CBMZ_MOSAIC_4BIN;
chem/module_dep_simple.F is byte-identical in v4.7.1 and v4.8.1), 4 cases, both land-use maps and both seasons.
wesely_driver's CBM-Z branch (:270-312) copies hno3's velocity to sulf and hcl, hcho's to ch3oh and c2h5oh, xyl's to
open and op2's to op3, and zeroes the short-lived radicals; ho and ho2 keep rc's surface resistance.  The set's rows
(their by_set blocks applied by woof.chem_table) must give every velocity word for word, and the rows that do not
name drydep.wesely are exactly the ones the Fortran zeroes.
"""
from pathlib import Path

import numpy as np
import pytest

from test_chem_wesely_wrf471_parity import fixture
from woof import chem_table
from woof.core.chem_drydep_gas import LAUNCH_FIELDS, pack_rows, rows, wesely_ddvel
from woof.core.chem_gas_profile import CBMZ_GASES

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/data/oracles/chem/wesely_cbmz'
CASES = tuple(sorted(FIXTURES.glob('case_*')))
ORDER = tuple(CBMZ_GASES)
COPIES = {'sulf': 'hno3', 'hcl': 'hno3', 'ch3oh': 'hcho', 'c2h5oh': 'hcho', 'open': 'xyl', 'op3': 'op2'}


def _acting():
    return rows(chem_table.load_sets(['cbmz_mosaic_4bin']))


def test_fixture_inventory():
    assert len(CASES) == 4
    seen = set()
    for case in CASES:
        data = fixture(case)
        assert int(data['chem_opt']) == 7 and int(data['nrow']) == len(ORDER)
        seen.add((int(data['map_kind']), int(data['julday']) < 90 or int(data['julday']) > 270))
        assert np.isfinite(data['ddvel']).all()
    assert {kind for kind, _ in seen} == {0, 1} and {winter for _, winter in seen} == {False, True}


@pytest.mark.parametrize('case', CASES, ids=lambda p: p.name)
def test_rows_are_the_fortrans(case):
    """The acting rows are the gases the Fortran gives a velocity, with dep_init's numbers (a copied row: its
    source's); every other gas's velocity is the Fortran's zero."""
    data = fixture(case)
    acting = _acting()
    names = [row.name for row in acting]
    for index, name in enumerate(ORDER):
        if name not in names:
            assert not data['ddvel'][:, :, index].any(), name
    params, arms, nh3, so2, scpr = pack_rows(acting)
    source = [ORDER.index(COPIES.get(name, name)) for name in names]
    for col, key in enumerate(('hstar', 'dhr', 'f0', 'dratio')):
        np.testing.assert_array_equal(params[:, col], data[key][source], err_msg=key)
    np.testing.assert_array_equal(scpr, data['scpr23'][source])
    assert (names[nh3], names[so2]) == ('nh3', 'so2')
    # The other selections keep their own blocks (by_set applies only to the set naming it).
    radm2 = {row.name: row for row in rows(chem_table.load_sets(['radm2']))}
    assert radm2['ho'].drydep['wesely']['arm'] == 'zero_surface'
    assert 'by_set' not in radm2['ho'].drydep['wesely']


@pytest.mark.gpu
@pytest.mark.parametrize('case', CASES, ids=lambda p: p.name)
def test_gpu_parity_cbmz(case):
    """Every CBM-Z gas velocity and aer_res, word for word (0 ULP, signed zeros and all)."""
    cp = pytest.importorskip('cupy')
    data = fixture(case)
    acting = _acting()
    index = [ORDER.index(row.name) for row in acting]
    fields = {name: cp.asarray(np.ascontiguousarray(data[name].T)) for name in LAUNCH_FIELDS}
    fields['chem_k1'] = cp.asarray(np.ascontiguousarray(data['chem_k1'][:, :, index].transpose(2, 1, 0)))
    for name in ('aer_res_def', 'aer_res_zcen'):
        fields[name] = cp.empty(fields['tsk'].shape, dtype=cp.float32)
    mminlu = 'MODIFIED_IGBP_MODIS_NOAH' if data['map_kind'] else 'USGS'
    got = cp.asnumpy(wesely_ddvel(fields, acting, julday=int(data['julday']), mminlu=mminlu))
    want = np.ascontiguousarray(data['ddvel'][:, :, index].transpose(2, 1, 0))
    bad = [row.name for k, row in enumerate(acting) if got[k].tobytes() != want[k].tobytes()]
    assert not bad, f'{case.name}: rows off the Fortran: {bad}'
    for name in ('aer_res_def', 'aer_res_zcen'):
        assert cp.asnumpy(fields[name]).tobytes() == np.ascontiguousarray(data[name].T).tobytes(), name
