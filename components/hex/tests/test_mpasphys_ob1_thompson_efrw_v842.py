"""OB1 (W09): Thompson t_Efrw/t_Efsw second index int(mvd_c*1e6) has no upper clamp.

module_mp_thompson.F:1994, 2183 read past the 100-wide table once mvd_c >= 101 um.  Correct mode clamps the index
at 100 (as idx is clamped); exact mode keeps the read, counts it and refuses.  Host checks: settlement, the text
substitution in every numerics/workspace build, the exact-mode guard, the refusal, and the committed index words
(fixtures/ob1_efrw_words.json) a torch-hex port gates.  The column words need a device (see the PR).
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import thompson_aero_v842, thompson_v842
from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842, resolve_namelist

from test_mpasphys_correct_mode_v842 import deck

FIXTURE = Path(__file__).parent / 'mpas_ob1_v842' / 'fixtures' / 'ob1_efrw_words.json'
BUILDS = [(n, w) for n in ('strict', 'fast') for w in (False, True)]


def source(corrections=(), module=thompson_v842, numerics='strict', workspace=False):
    return module.cuda_source(device_math_source='/* maths */', max_levels=55, numerics=numerics,
                              workspace=workspace, corrections=corrections)


def test_OB1_settles_for_both_thompson_slots_and_not_for_others():
    for scheme in ('mp_thompson', 'mp_thompson_aerosols'):
        config = resolve_namelist(deck('none', mode='correct', config_microp_scheme=scheme),
                                  backends={'microphysics': 'hex-cuda'})
        assert 'OB1' in config.corrections and not any(g.finding == 'OB1' for g in config.gaps), scheme
    native = resolve_namelist(deck('convection_permitting', mode='correct', skip='RP1,RP3'))
    assert 'OB1' not in native.corrections
    assert any(g.finding == 'OB1' for g in native.gaps) or native.selectors['microphysics'] != 'mp_thompson'
    assert 'OB1' not in resolve_namelist(deck('none', mode='correct', config_microp_scheme='mp_kessler')).corrections
    assert 'OB1' not in resolve_namelist(deck()).corrections
    assert set(CORRECTIONS_V842['OB1']['slots']['microphysics']) == {'mp_thompson', 'mp_thompson_aerosols'}


@pytest.mark.parametrize('numerics,workspace', BUILDS)
@pytest.mark.parametrize('module', [thompson_v842, thompson_aero_v842])
def test_correct_text_clamps_both_lookups_and_changes_nothing_else(module, numerics, workspace):
    exact, fixed = source((), module, numerics, workspace), source(('OB1',), module, numerics, workspace)
    changed = [(a, b) for a, b in zip(exact.splitlines(), fixed.splitlines()) if a != b]
    assert len(exact.splitlines()) == len(fixed.splitlines()) + 1 + 2          # declaration + two guard lines
    assert 'tc_oob_efr' not in fixed and fixed.count('tc_min(100,((int)(tc_mul(mvd_c[') == 2
    assert exact.count('tc_oob_efr') == 3 and 'tc_min(100,((int)' not in exact
    assert exact.count('atomicAdd(tc_oob_efr,1u)') == 2
    stripped = '\n'.join(l for l in exact.splitlines() if 'tc_oob_efr' not in l) + '\n'
    assert stripped == ('\n'.join(fixed.splitlines()) + '\n').replace('tc_min(100,((int)(tc_mul(mvd_c[0+tc_sub(k,(kts))*(1)],1.e6f))))',
                                                                       '((int)(tc_mul(mvd_c[0+tc_sub(k,(kts))*(1)],1.e6f)))')


def test_exact_text_is_the_upstream_read_behind_a_count():
    exact = source()
    for table, head in (('t_efrw', 'ef_rw = '), ('t_efsw', 'ef_sw = ')):
        line = f'{head}{table}[0+tc_sub(idx,(1))*(1)+tc_sub({thompson_v842._MVD_INDEX},(1))*tc_mul(1,((100)-(1)+1))];'
        assert line in exact
        assert f'if({thompson_v842._MVD_INDEX}>100)atomicAdd(tc_oob_efr,1u);\n{line}' in exact


class FakeCupy:
    uint32 = np.uint32

    @staticmethod
    def ndarray(shape, dtype, memptr):
        return np.array([memptr], dtype)


@pytest.mark.parametrize('count,corrections,refuses', [(0, (), False), (3, (), True), (3, ('OB1',), False),
                                                       (3, ('OB1', 'WB3'), False)])
def test_exact_mode_refuses_a_counted_overrun(monkeypatch, count, corrections, refuses):
    import sys
    monkeypatch.setitem(sys.modules, 'cupy', FakeCupy)
    module = SimpleNamespace(get_global=lambda name: count if name == 'tc_oob_efr' else None)
    if refuses:
        with pytest.raises(RuntimeError, match=r'3 time\(s\).*OB1'):
            thompson_v842.check_efr_overrun(module, corrections)
    else:
        thompson_v842.check_efr_overrun(module, corrections)


def test_steps_pass_the_runs_corrections_to_the_column_module(monkeypatch):
    pytest.importorskip('cupy')
    seen = []
    monkeypatch.setattr(thompson_v842, 'launch_precip', lambda *a, **kw: None)
    for name in ('launch_conversion', 'launch_radar'):
        monkeypatch.setattr(thompson_v842, name, lambda *a, **kw: None)
    monkeypatch.setattr(thompson_v842, 'launch_driver', lambda *a, **kw: seen.append(kw.get('corrections')))
    pools = {'thompson_v842': {'n_microp': 2, 'device_math_source': '/* maths */', 'fields': {},
                               'model': None, 'mesh': None, 'diagnostics': {}, 'tendencies': None,
                               'constants': None, 'surface': None, 'precip': None, 'tables': None,
                               'l_acrain': False, 'dt_microp': 10.0, 'mp_top_level': 1,
                               'has_reqc': 1, 'has_reqi': 1, 'has_reqs': 1}}
    call = SimpleNamespace(slot='microphysics', corrections=frozenset({'OB1', 'WB3', 'RP6'}),
                           scheme=thompson_v842.SCHEME, backend=thompson_v842.BACKEND, pools=pools, dt=10.0,
                           options={'config_bucket_rainnc': 0.0}, flags=SimpleNamespace(diagnostics=False))
    thompson_v842._run_bound_slot(call)
    # Without WB1 the step passes OB1 alone (main passes no corrections there).
    assert seen == [('OB1',)] * 2


def emulate(mvd_bits, idx, clamp):
    """The kernel's index arithmetic on the fixture's synthetic Fortran-order (100,100) table."""
    table = np.fromfunction(lambda j, i: (i + 1) * 1e-3 + (j + 1) * 1e-6, (100, 100))     # flat = (i-1) + 100 (j-1)
    j = int(np.uint32(mvd_bits).view(np.float32) * np.float32(1e6))
    j = min(100, j) if clamp else j
    flat = (idx - 1) + (j - 1) * 100
    return j, (float(table.reshape(-1)[flat]) if 0 <= flat < table.size else None)


def test_committed_index_words():
    rows = json.loads(FIXTURE.read_text())['rows']
    assert any(r['j_upstream'] > 100 for r in rows) and any(r['j_upstream'] <= 100 for r in rows)
    for r in rows:
        assert emulate(r['mvd_c_bits'], r['idx'], False)[0] == r['j_upstream']
        j, word = emulate(r['mvd_c_bits'], r['idx'], True)
        assert j == r['j_correct'] and word == pytest.approx(r['word_correct'], rel=0, abs=1e-15)
        if r['word_exact'] is not None:
            assert emulate(r['mvd_c_bits'], r['idx'], False)[1] == pytest.approx(r['word_exact'], abs=1e-15)
            assert r['word_exact'] == r['word_correct']                       # in-table columns do not change
        else:
            assert r['j_upstream'] > 100 and r['j_correct'] == 100


def test_the_counter_reads_through_a_loaded_cuda_module():
    """A loaded cupy Module has get_global_var only; exact mode must still read (and refuse on) the counter."""
    cp = pytest.importorskip('cupy')
    import woof.backend
    if woof.backend.active() != 'cuda':
        pytest.skip('needs the CUDA backend')
    from woof.hex.mpasphys.deferred_checks_v842 import device_global
    module = thompson_v842.compile_module('__device__ unsigned int tc_oob_efr[1];\n'
                                          'extern "C" __global__ void bump() { atomicAdd(tc_oob_efr, 3u); }')
    assert not hasattr(module, 'get_global')
    thompson_v842.check_efr_overrun(module, ())
    module.get_function('bump')((1,), (1,), ())
    assert int(device_global(module, 'tc_oob_efr', cp.uint32)[0]) == 3
    with pytest.raises(RuntimeError, match='OB1'):
        thompson_v842.check_efr_overrun(module, ())
