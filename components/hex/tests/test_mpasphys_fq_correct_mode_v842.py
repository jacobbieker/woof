"""Correct mode FQ2-FQ11 on the MPAS v8.4.2 suite route: the WRF route's findings of the same id.

MPAS v8.4.2's YSU (FQ2), MYNN surface layer (FQ3, FQ10), Noah (FQ4, FQ8, FQ9), Thompson (FQ5, FQ7), RRTMG
longwave (FQ6) and Kain-Fritsch (FQ11) carry the quirks the WRF route corrects (woof.correct_mode,
docs/public/FORK.md).  Each hex-cuda slot declares its findings in the suite table and applies them in correct
mode only; exact mode compiles the unchanged text.  CPU checks here; the forecast words (exact mode byte
identical to main, correct-mode differences per field) are in the PR's x1.2562 gate on CUDA and Metal.
"""
import pytest

from woof.hex.mpasphys import kain_fritsch_v842, noah_v842, rrtmg_lw_v842, sf_mynn_v842, thompson_v842
from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842, resolve_namelist

from test_mpasphys_correct_mode_v842 import deck

HEX = 'hex-cuda'


def changed(exact, corrected):
    a, b = exact.splitlines(), corrected.splitlines()
    return [line for line in b if line not in set(a)], [line for line in a if line not in set(b)]


@pytest.mark.parametrize('suite, extra, findings', [
    ('mesoscale_reference', {}, {'FQ2', 'FQ4', 'FQ6', 'FQ8', 'FQ9'}),
    ('convection_permitting', {}, {'FQ3', 'FQ4', 'FQ5', 'FQ6', 'FQ8', 'FQ9', 'FQ10', 'FQ26'}),
    ('none', {'config_microp_scheme': 'mp_thompson_aerosols'}, {'FQ5', 'FQ7', 'FQ26'}),
    ('none', {'config_convection_scheme': 'cu_kain_fritsch'}, {'FQ11'}),
])
def test_each_suite_applies_the_fq_findings_its_gpu_schemes_carry(suite, extra, findings):
    slots = ('microphysics', 'convection', 'pbl', 'surface_layer', 'land_surface', 'seaice', 'radiation_lw')
    config = resolve_namelist(deck(suite, mode='correct', **extra), backends=dict.fromkeys(slots, HEX))
    assert {f for f in config.corrections if f.startswith('FQ')} == findings
    assert not any(g.finding.startswith('FQ') for g in config.gaps)
    exact = resolve_namelist(deck(suite, **extra), backends=dict.fromkeys(slots, HEX))
    assert exact.corrections == frozenset()
    skipped = resolve_namelist(deck(suite, mode='correct', skip=','.join(sorted(findings)), **extra),
                               backends=dict.fromkeys(slots, HEX))
    assert not any(f.startswith('FQ') for f in skipped.corrections)


def test_native_cpu_slots_name_the_fq_findings_as_gaps():
    config = resolve_namelist(deck(mode='correct', skip='RP3,WB3,WB5'))
    assert {(g.finding, g.slot) for g in config.gaps} == {
        ('FQ2', 'pbl'), ('FQ4', 'land_surface'), ('FQ6', 'radiation_lw'), ('FQ8', 'land_surface'),
        ('FQ9', 'land_surface')}
    assert all(CORRECTIONS_V842[g.finding]['breakage'] for g in config.gaps)


def test_mynn_surface_layer_fq3_fq10_change_exactly_their_statements():
    exact = sf_mynn_v842._cuda_source()
    assert exact == sf_mynn_v842._cuda_source(corrections=('RP3',)).replace(
        sf_mynn_v842._driver_source(('RP3',)), sf_mynn_v842._driver_source())
    added, removed = changed(exact, sf_mynn_v842._cuda_source(corrections=('FQ3',)))
    # psih10 and psih2 in the stable and unstable branches, each over land and over water (two copies).
    assert len(set(removed)) == 4 and all('zolz0,0));' in line and line.startswith('psih') for line in removed)
    assert sorted(added) == sorted(line.replace('zolz0,0));', 'zolzt,0));') for line in removed)
    added, removed = changed(exact, sf_mynn_v842._cuda_source(corrections=('FQ10',)))
    assert removed == ['q2 = fminf(q2,__fmul_rn(0x1.0ccccc0000000p+0f,qv1d));']
    assert added == ['if ((xland<0x1.8000000000000p+0f)) q2 = fminf(q2,__fmul_rn(0x1.0ccccc0000000p+0f,qv1d));']


@pytest.mark.parametrize('numerics', ['strict', 'fast'])
@pytest.mark.parametrize('workspace', [False, True])
def test_thompson_fq5_fq7_compose_in_every_numerics_and_storage(numerics, workspace):
    def source(corrections=()):
        return thompson_v842.cuda_source(device_math_source='// maths', workspace=workspace,
                                         numerics=numerics, corrections=corrections)
    exact = source()
    corrected = source(('FQ5',))
    head, block = corrected.split('// FQ5 (correct mode)')
    assert exact.startswith(head) and corrected.count('\n') == exact.count('\n') + 8
    block = block.split('\n')[1:8]
    # Each rate in the form the composed text uses (array, or the fast phase split's cell scalar).
    prr, prs = (f'tc_cell_{n}' if f'tc_cell_{n}' in exact else f'{n}[0+tc_sub(k,(kts))*(1)]'
                for n in ('prr_rcs', 'prs_rcs'))
    assert block[0] == 'if((temp[0+tc_sub(k,(kts))*(1)]<t_0)) {'
    assert block[1] == f'prg_rcs[0+tc_sub(k,(kts))*(1)] = (-(tc_add({prr},{prs})));'
    assert block[3] == f'{prs} = (-{prr});'
    added, removed = changed(exact, source(('FQ7',)))
    assert len(removed) == 1 and removed[0].startswith('lamc = ') and ',rc[0+tc_sub(k,(kts))*(1)])),obmr);' in removed[0]
    assert added == [removed[0].replace(',rc[0+tc_sub(k,(kts))*(1)])),obmr);', ',xrc)),obmr);')]
    # FQ26: MPAS's own dt > 120 s branch (riming at or above 0 C to rain) taken at every dt.
    added, removed = changed(exact, source(('FQ26',)))
    assert removed == ['if((dt>120.f)) {']
    assert added == ['// FQ26 (correct mode): the collected water goes to rain at every dt', 'if((1)) {']


def test_noah_fq4_fq8_fq9_change_exactly_their_statements():
    exact = noah_v842.composed_source()
    added, removed = changed(exact, noah_v842.composed_source(corrections=('FQ4',)))
    assert not removed and added == [
        'if ((STOT < 0x1.47ae140000000p-6f)) { WPLUS = MU(SU(STOT,0x1.47ae140000000p-6f),DDZ); } // FQ4']
    added, removed = changed(exact, noah_v842.composed_source(corrections=('FQ8',)))
    assert not removed and added == ['RUNOFF1 = AD(RUNOFF1,MU(PRCPF,0x1.0624de0000000p-10f)); // FQ8']
    added, removed = changed(exact, noah_v842.composed_source(corrections=('FQ9',)))
    assert len(removed) == 1 and 'MU(DF1A,SNCOVR)' in removed[0]
    assert added == [removed[0].replace('MU(DF1A,SNCOVR)', 'MU(DF1H,SNCOVR)') + ' FQ9']
    # The WRF_HYDRO build does not read FQ4 (the WRF route's rule): only FQ8 and FQ9 change its text.
    hydro = noah_v842.composed_source(hydro=True)
    added, _ = changed(hydro, noah_v842.composed_source(hydro=True, corrections=('FQ4', 'FQ8', 'FQ9')))
    assert len(added) == 2 and not any('FQ4' in line for line in added)


def test_rrtmg_lw_fq6_anchors_at_the_model_top():
    exact = rrtmg_lw_v842.composed_source()
    added, removed = changed(exact, rrtmg_lw_v842.composed_source(('FQ6',)))
    assert removed == ['    float anchor=RLW_SU(T(nm-1),mpas_profile(P(nm-1)));',
                       '    for(int k=nm;k<=nl;++k){T(k)=RLW_AD(mpas_profile(P(k)),anchor);'
                       'A(1,k-1)=RLW_MU(0.5f,RLW_AD(T(k),T(k-1)));}']
    assert added == ['    float anchor=RLW_SU(T(nm),mpas_profile(P(nm)));',
                     '    for(int k=nm+1;k<=nl;++k){T(k)=RLW_AD(mpas_profile(P(k)),anchor);'
                     'A(1,k-1)=RLW_MU(0.5f,RLW_AD(T(k),T(k-1)));}']


def test_kain_fritsch_fq11_floors_the_rain_flux():
    for base in ((), ('OB2',)):
        exact = kain_fritsch_v842.cuda_source(base)
        added, removed = changed(exact, kain_fritsch_v842.cuda_source(base + ('FQ11',)))
        assert removed == ['    pptflx = __fsub_rn(trppt, tder); // L1546']
        assert added == ['    pptflx = fmaxf(__fsub_rn(trppt, tder), 0.0f); // L1546 FQ11']
