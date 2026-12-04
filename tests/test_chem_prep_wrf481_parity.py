"""WRF v4.8.1 chem_prep identity (chem_prep_version = "wrf_480", the
default): dry rho = 1/alt (WRF 4.8.0 change C1) and, under use_theta_m = 1,
t_phy from theta_m/(1 + Rv/Rd*qv) (WRF 4.8.1 change C4).  Fixtures:
tools/chem_wrf481_oracle (tests/data/oracles/chem/core/chem_prep_wrf481)."""
import numpy as np
import pytest
from woof.core.chem_prep import ChemPrep, chem_prep_defines
from woof.verify.chem_prep_ref import chem_prep_reference
from woof.verify.chem_oracle import ORACLE_ROOT, load
from tests.test_chem_prep_wrf471_parity import OUTPUTS, _identity, _state, _tile

CASES = load(ORACLE_ROOT / 'core' / 'chem_prep_wrf481')


def _state481(case):
    s = _state(CASES[case])
    s.chem_prep_version = 'wrf_480'
    s.use_theta_m = int(case.endswith('_thm1'))
    return s


def test_cases_cover_both_theta_arms():
    assert len(CASES) == 10
    assert sum(c.endswith('_thm1') for c in CASES) == 8


def test_defines():
    from types import SimpleNamespace as N
    assert chem_prep_defines(N()) == ()
    assert chem_prep_defines(N(use_theta_m=1, chem_prep_version='wrf_471')) == (
        ('GPUWM_USE_THETA_M', 1), ('GPUWM_CHEM_RHO_MOIST', 1))
    with pytest.raises(ValueError, match='chem_prep_version'):
        chem_prep_defines(N(chem_prep_version='wrf_481'))


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('tiled', (False, True))
def test_cpu_oracle(case, tiled):
    a = CASES[case]; s = _state481(case)
    if tiled: s = _tile(s)
    out = chem_prep_reference(s.p, s.thp + s.thb[:, None, None], s.alt, s.php,
                              s.phb[:, None, None] if s.phb.ndim == 1 else s.phb,
                              s.u, s.v, s.qv, s.fnm, s.fnp,
                              version='wrf_480', use_theta_m=bool(s.use_theta_m))
    _identity(out, a)
    np.testing.assert_array_equal(out['rho'], np.float32(1) / s.alt)


def test_theta_m_arm_moves_t_phy():
    """The thm1 fixtures are not the thm0 ones: C4 is exercised."""
    for case in CASES:
        if case.endswith('_thm1') and case[:-1] + '0' in CASES:
            other = CASES[case[:-1] + '0']
            assert not np.array_equal(CASES[case]['t_phy'], other['t_phy']), case


@pytest.mark.gpu
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('tiled', (False, True))
def test_gpu_oracle(case, tiled):
    import cupy as cp
    s = _state481(case)
    if tiled: s = _tile(s)
    for key, value in vars(s).items():
        if isinstance(value, np.ndarray): setattr(s, key, cp.asarray(value))
    prep = ChemPrep(s)
    _identity({key: cp.asnumpy(prep.get(key)) for key in OUTPUTS}, CASES[case])
