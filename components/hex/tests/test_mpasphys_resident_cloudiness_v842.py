"""cld_incidence and cld_fraction_thompson (WRF icloud = 3) on the resident GPU glue of the MPAS v8.4.2 route.

Both are opt-in through config_radt_cld_scheme; the suites keep cld_fraction.  They run the hex-cuda cloudiness slot
(radshared_v842.cloudiness_slot) that cld_fraction already runs there.  The fixture holds columns of cloudiness calls
captured from resident x1.2562 forecasts (one per scheme) and the words native MPAS v8.4.2's driver_cloudiness writes
from the same inputs (components/hex/tools/build_native_cloudiness_deck.sh; fixtures/native_cloudiness_v842/
provenance.txt).
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import resolve_namelist
from woof.hex.mpasphys.resident_v842 import RESIDENT_SCHEMES, TARGET, ported_route_refusal, resident_requested

FIXTURE = Path(__file__).with_name('fixtures') / 'native_cloudiness_v842'
SLOTS = ('microphysics', 'convection', 'pbl', 'gwdo', 'radiation_lw', 'radiation_sw', 'cloudiness',
         'surface_layer', 'land_surface', 'seaice')
PROFILES = ('qv', 'qc', 'qi', 'qs', 't', 'pres', 'pres_hyd', 'rho')
RADIATION = ('qvrad', 'qcrad', 'qirad', 'qsrad', 'cldfrac')
DIMS = dict(nCells=3, nCellsSolve=3, nEdges=6, nEdgesSolve=6)


def _config(suite, scheme, mode):
    namelist = f'&physics\nconfig_physics_suite="{suite}"\n'
    if scheme is not None:
        namelist += f'config_radt_cld_scheme="{scheme}"\n'
    return resolve_namelist(namelist + '/', backends={slot: 'hex-cuda' for slot in SLOTS}, physics_mode=mode)


@pytest.mark.parametrize('mode', ['exact', 'correct'])
@pytest.mark.parametrize('suite', ['convection_permitting', 'mesoscale_reference'])
def test_every_mpas_cloudiness_scheme_runs_resident_and_the_suites_keep_cld_fraction(monkeypatch, suite, mode):
    monkeypatch.setenv('WOOF_HEX_MPAS_RESIDENT', 'auto')
    assert TARGET['cloudiness'] == 'cld_fraction'
    assert _config(suite, None, mode).selectors['cloudiness'] == 'cld_fraction'
    for scheme in ('cld_fraction', 'cld_incidence', 'cld_fraction_thompson'):
        assert scheme in RESIDENT_SCHEMES['cloudiness']
        config = _config(suite, scheme, mode)
        assert config.selectors['cloudiness'] == scheme
        # Before: "cloudiness=<scheme> (its scheme driver entry is not bound to the resident GPU glue)".
        assert ported_route_refusal(config) is None
        assert resident_requested(config, DIMS)


def _cases(scheme):
    with np.load(FIXTURE / f'{scheme}.npz') as data:
        arrays = {key: data[key] for key in data.files}
    for call in sorted({key.split('/')[0] for key in arrays}):
        yield call, {key.split('/', 1)[1]: value for key, value in arrays.items() if key.startswith(call + '/')}


def _words(expected, actual):
    expected, actual = np.ascontiguousarray(expected, np.float32), np.ascontiguousarray(actual, np.float32)
    assert expected.shape == actual.shape
    return int((expected.view(np.uint32) != actual.view(np.uint32)).sum())


# cloudiness_slot launches the device kernels (radshared_v842 imports cupy itself), which the conftest's AST scan
# of this function cannot see, so the marker is explicit.
@pytest.mark.gpu
@pytest.mark.parametrize('scheme', ['cld_incidence', 'cld_fraction', 'cld_fraction_thompson'])
def test_resident_cloudiness_slot_is_word_exact_to_native_v842(scheme):
    import cupy as cp
    from woof.hex.mpasphys import radshared_v842 as rad
    sentinel = np.float32(-12345.0)
    checked = 0
    for call, case in _cases(scheme):
        nz, nc = case['in_qv'].shape
        # Public [level, cell] pools with halo columns and the native extra top row, as the glue binds them
        # (radshared_v842.bind_native_pools): the slot must write only owned columns and kts:kte.
        public = {name: np.full((nz + 1, nc + 3), sentinel, np.float32) for name in PROFILES}
        for name in PROFILES:
            public[name][:nz, :nc] = case['in_' + name]
        prepared_full = {name: cp.asarray(value) for name, value in public.items()}
        prepared = {name: value[:nz] for name, value in prepared_full.items()}
        radiation_full = {name: cp.full((nz + 1, nc + 3), sentinel, dtype=cp.float32) for name in RADIATION}
        radiation = {name: value[:nz] for name, value in radiation_full.items()}
        for name in ('dx', 'xland'):
            radiation_full[name] = radiation[name] = cp.full(nc + 3, sentinel, dtype=cp.float32)
        cldfrac = cp.full((nz, nc + 3), sentinel, dtype=cp.float32)
        pools = {'prepared': prepared, 'radiation_prepared': radiation,
                 'mesh': {'meshDensity': cp.asarray(np.append(case['in_meshDensity'], [sentinel] * 3))},
                 'sfc_input': {'xland': cp.asarray(np.append(case['in_xland'], [sentinel] * 3))},
                 'diag_physics': {'cldfrac': cldfrac}, 'nCellsSolve': nc,
                 'config_len_disp': float(case['len_disp']), 'f_qc': bool(case['f_qc']),
                 'f_qi': bool(case['f_qi']), 'radshared': {}}
        rad.cloudiness_slot(SimpleNamespace(scheme=scheme, pools=pools, options={}, itimestep=int(case['itimestep'])))
        out = cp.asnumpy(cldfrac)
        assert _words(case['native_cldfrac'], out[:, :nc]) == 0, call
        assert np.all(out[:, nc:] == sentinel)
        for name in RADIATION:
            full = cp.asnumpy(radiation_full[name])
            # driver_cloudiness's own cldfrac_p carrier (radiation reads it) and the q*rad_p copies.
            native = case['native_cldfrac_p' if name == 'cldfrac' else 'native_' + name]
            assert _words(native, full[:nz, :nc]) == 0, (call, name)
            assert np.all(full[nz] == sentinel) and np.all(full[:, nc:] == sentinel)
        for name in ('dx', 'xland'):
            full = cp.asnumpy(radiation_full[name])
            assert _words(case['native_' + name], full[:nc]) == 0, (call, name)
            assert np.all(full[nc:] == sentinel)
        for name in PROFILES:   # the prognostic carriers are read only
            assert _words(public[name], cp.asnumpy(prepared_full[name])) == 0, (call, name)
        checked += 1
    assert checked >= 2
