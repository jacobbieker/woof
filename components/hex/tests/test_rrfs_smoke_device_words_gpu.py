"""The pinned RRFS smoke-and-dust graph gives the same words on every device backend.

The default RRFS row's graph (SMOKE 5d2c71e2, RRFSx 44c0849; smoke_resident.new_state, column launches) runs a
deterministic synthetic tile through four consecutive ``mpas_smoke_driver`` calls under strict numerics: fires
with plume rise (the column routine's plume phase), FENGSHA dust, anthropogenic emissions, sea salt and the
TEMPO aerosol emission, Emerson dry deposition with settling, large-scale wet deposition, AOD and visibility.
Every word of every array argument after each call is compared with the words the CUDA backend gave
(``rrfs_smoke_device_words.json``, recorded on an RTX 3070, sm_86). CUDA runs the plume solver as a master
lane and 32 level workers on a counted barrier; Metal runs the single-lane routine
(smoke_9652bbf._single_lane_plumes), which must keep the same words. The host backend takes the same routine
(measured with this file's ``__main__`` and ``--dump`` on aero: 0 of 1,813,308 words differ from CUDA); the
hex pytest process imports the real CuPy, so this test itself runs on CUDA and Metal only.

Record again (CUDA only, after a deliberate change of the graph's words)::

    WOOF_BACKEND=cuda WOOF_HEX_NUMERICS=strict python components/hex/tests/test_rrfs_smoke_device_words_gpu.py --record
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

EXPECTED = Path(__file__).with_name('rrfs_smoke_device_words.json')
COLUMNS, LEVELS, CALLS = 192, 60, 4
NSOIL, NLCAT = 9, 20
SPECIES = ('smoke_fine', 'smoke_coarse', 'dust_fine', 'dust_coarse', 'unspc_fine')


def _f(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float32))


def _i(a):
    return np.asfortranarray(np.asarray(a, dtype=np.int32))


def case():
    """Host arrays and scalars of one tile (j = 1), in the driver's dummy order and Fortran layout."""
    rng = np.random.default_rng(20261224)
    n, nz, nk = COLUMNS, LEVELS, LEVELS + 1
    col = np.arange(n)
    land = (col % 5) != 0                       # every fifth column is water
    fire = land & (col % 7 == 3)                # active fires, some far above the plume threshold
    desert = land & (col % 3 == 1)              # dry, sandy, windy: FENGSHA emits
    # Interfaces: stretched levels, surface height 0-1.5 km over land.
    hsfc = np.where(land, rng.uniform(0.0, 1500.0, n), 0.0)
    eta = np.linspace(0.0, 1.0, nk) ** 2.0
    zw = hsfc[:, None] + 25000.0 * eta[None, :]
    zm = 0.5 * (zw[:, 1:] + zw[:, :-1])
    dz = zw[:, 1:] - zw[:, :-1]
    t0 = rng.uniform(268.0, 312.0, n) - 4.0 * (~land)
    pblh = rng.uniform(150.0, 3200.0, n)

    def temperature(z):     # dry adiabatic in the boundary layer, 6.5 K/km above, 214 K floor
        h = z - hsfc[:, None]
        mixed = np.minimum(h, pblh[:, None])
        return np.maximum(t0[:, None] - 0.0098 * mixed - 0.0065 * (h - mixed), 214.0)

    tm, tw = temperature(zm), temperature(zw)
    psfc = 101325.0 * np.exp(-hsfc / 8000.0) * rng.uniform(0.985, 1.015, n)
    rd, cp, g = 287.0, 1004.5, 9.81
    pw = psfc[:, None] * np.exp(-(zw - hsfc[:, None]) * g / (rd * 0.5 * (tw + t0[:, None])))
    pm = np.sqrt(pw[:, 1:] * pw[:, :-1])
    rh = np.clip(np.where(desert[:, None], 0.15, 0.7) * np.exp(-(zm - hsfc[:, None]) / 6000.0)
                 + rng.uniform(-0.05, 0.25, (n, nz)), 0.02, 1.0)
    es = 611.2 * np.exp(17.67 * (tm - 273.15) / (tm - 29.65))
    qv = np.clip(0.622 * rh * es / np.maximum(pm - es, 1.0), 1e-6, 0.03)
    rho = pm / (rd * tm * (1.0 + 0.61 * qv))
    pi = (pm / 1.0e5) ** (rd / cp)
    shear = rng.uniform(2.0, 30.0, n)
    u = shear[:, None] * np.sqrt(eta[None, 1:]) + rng.normal(0.0, 1.5, (n, nz))
    v = 0.4 * shear[:, None] * np.sqrt(eta[None, 1:]) + rng.normal(0.0, 1.5, (n, nz))
    w = rng.normal(0.0, 0.05, (n, nz))
    cld = np.clip(rh - 0.75, 0.0, 0.25) * 4.0
    kpbl = np.array([max(1, int(np.searchsorted(zm[i] - hsfc[i], pblh[i]))) for i in range(n)])
    rain = np.where(rng.uniform(size=n) < 0.3, rng.uniform(0.0, 2.5, n), 0.0)
    ivg = np.where(land, rng.integers(1, 17, n), 17)
    ivg = np.where(desert, 16, ivg)
    landusef = np.zeros((n, NLCAT))
    landusef[col, ivg - 1] = 0.7
    landusef[col, (ivg + 3) % NLCAT] += 0.3
    lat = rng.uniform(-50.0, 65.0, n)
    lon = rng.uniform(-170.0, 170.0, n)
    u10 = np.where(desert, rng.uniform(8.0, 16.0, n), rng.uniform(0.5, 9.0, n))
    v10 = rng.normal(0.0, 3.0, n)

    def level(a):   # (n, nz) mid-level -> (n, nk, 1), top word repeated
        return _f(np.concatenate([a, a[:, -1:]], axis=1)[:, :, None])

    def surf(a):
        return _f(np.asarray(a, dtype=np.float64).reshape(n, 1))

    chem = np.zeros((n, nk, 1, len(SPECIES)))
    chem[:, :, 0, 0] = np.where(fire[:, None], 40.0, 2.0) * np.exp(-np.arange(nk) / 8.0)
    chem[:, :, 0, 1] = 0.2 * chem[:, :, 0, 0]
    chem[:, :, 0, 2] = np.where(desert[:, None], 15.0, 0.5) * np.exp(-np.arange(nk) / 5.0)
    chem[:, :, 0, 3] = 2.0 * chem[:, :, 0, 2]
    chem[:, :, 0, 4] = rng.uniform(0.5, 8.0, (n, nk)) * np.exp(-np.arange(nk) / 6.0)
    frp = np.where(fire, 10.0 ** rng.uniform(6.5, 10.0, n), 0.0)
    ebb = np.zeros((n, 1, 1, 2))
    ebb[:, 0, 0, 0] = np.where(fire, frp * 2.0e-8, 0.0)
    ebb[:, 0, 0, 1] = 0.3 * ebb[:, 0, 0, 0]
    eant = np.zeros((n, 1, 1, 2))
    eant[:, 0, 0, 0] = np.where(land, rng.uniform(0.0, 0.4, n), 0.0)
    eant[:, 0, 0, 1] = 0.5 * eant[:, 0, 0, 0]
    smois = np.where(desert[:, None], rng.uniform(0.01, 0.05, (n, NSOIL)), rng.uniform(0.1, 0.45, (n, NSOIL)))
    smois = np.where(land[:, None], smois, 1.0)
    dx = rng.uniform(2800.0, 3200.0, n)
    arrays = dict(
        chem=_f(chem),
        frp_in=surf(frp), frp_out=surf(np.zeros(n)), fre_in=surf(frp * 3600.0), fre_out=surf(np.zeros(n)),
        hwp=surf(rng.uniform(0.0, 60.0, n)), coef_bb_dc=surf(np.ones(n)),
        totprcp_prev24=_f(np.full((1, 1), 0.5)), hwp_avg=_f(np.full((1, 1, 1), 20.0)),
        frp_avg=_f(np.full((1, 1, 1), 1.0e7)), fre_avg=_f(np.full((1, 1, 1), 3.6e10)),
        fire_end_hr=_f(np.full((1, 1), 6.0)), efs_map=surf(np.zeros(n)), eco_id=_i(ivg.reshape(n, 1)),
        efs_smold=_f(np.full((1, 1), 0.4)), efs_flam=_f(np.full((1, 1), 0.6)),
        efs_rsmold=_f(np.full((1, 1), 0.1)), fmc_avg=_f(np.full((1, 1), 30.0)),
        hfx_bb=surf(np.zeros(n)), qfx_bb=surf(np.zeros(n)), frac_grid_burned=surf(np.zeros(n)),
        min_bb_plume=_i(np.zeros((n, 1))), max_bb_plume=_i(np.zeros((n, 1))),
        sandfrac_in=surf(np.where(desert, rng.uniform(0.6, 0.95, n), rng.uniform(0.05, 0.6, n))),
        clayfrac_in=surf(np.where(desert, rng.uniform(0.02, 0.1, n), rng.uniform(0.1, 0.4, n))),
        uthres_in=surf(rng.uniform(0.25, 0.9, n)), rdrag_in=surf(rng.uniform(0.1, 1.0, n)),
        ssm_in=surf(np.where(desert, rng.uniform(0.3, 1.0, n), rng.uniform(0.0, 0.2, n))),
        e_ant_in=_f(eant), e_ant_out=_f(np.zeros((n, nk, 1, 2))),
        e_bb_in=_f(ebb), e_bb_out=_f(np.zeros((n, nk, 1, 2))), e_dust_out=_f(np.zeros((n, nk, 1, 2))),
        drydep_flux=_f(np.zeros((n, 1, len(SPECIES)))), ddvel=_f(np.zeros((n, 1, len(SPECIES)))),
        wetdep_resolved=_f(np.zeros((n, 1, len(SPECIES)))),
        tend_chem_settle=_f(np.zeros((n, nk, 1, len(SPECIES)))),
        rwc_denominator=_f(np.ones((1, 1))), rwc_annual_sum=_f(np.zeros((1, 1, 1))),
        rwc_annual_sum_smoke_fine=_f(np.zeros((1, 1, 1))), rwc_annual_sum_smoke_coarse=_f(np.zeros((1, 1, 1))),
        rwc_annual_sum_unspc_fine=_f(np.zeros((1, 1, 1))), rwc_annual_sum_unspc_coarse=_f(np.zeros((1, 1, 1))),
        vis=surf(np.full(n, 2.0e4)),
        qc_vis=level(np.where(cld > 0, 2.0e-4, 0.0)), qr_vis=level(np.where(cld > 0.5, 5.0e-5, 0.0)),
        qi_vis=level(np.where((cld > 0) & (tm < 250.0), 5.0e-5, 0.0)), qs_vis=level(np.zeros((n, nz))),
        qg_vis=level(np.zeros((n, nz))), blcldw_vis=level(np.zeros((n, nz))), blcldi_vis=level(np.zeros((n, nz))),
        coszen=surf(np.clip(np.cos(np.radians(lat)) * 0.8, 0.0, 1.0)),
        aod3d_smoke=level(np.zeros((n, nz))), aod3d=level(np.zeros((n, nz))),
        dxcell=surf(dx), area=surf(dx * dx), xland=surf(np.where(land, 1.0, 2.0)),
        u10=surf(u10), v10=surf(v10), ust=surf(np.where(desert, rng.uniform(0.5, 1.1, n), rng.uniform(0.05, 0.6, n))),
        xlat=surf(lat), xlong=surf(lon), tskin=surf(t0 + 2.0), pblh=surf(pblh), t2m=surf(t0 - 0.5),
        p8w=_f(pw[:, :, None]), dz8w=level(dz), z_at_w=_f(zw[:, :, None]), p_phy=level(pm), t_phy=level(tm),
        u_phy=level(u), v_phy=level(v), qv=level(qv), vvel=_f(np.concatenate([w, w[:, -1:]], 1)[:, :, None]),
        pi_phy=level(pi), rho_phy=level(rho), kpbl=_i(kpbl.reshape(n, 1)),
        smois=_f(smois[:, :, None]), tslb=_f((t0[:, None] - 0.3 * np.arange(NSOIL))[:, :, None]),
        ivgtyp=_i(ivg.reshape(n, 1)), isltyp=_i(np.where(land, np.where(desert, 1, (col % 12) + 1), 14).reshape(n, 1)),
        swdown=surf(np.clip(np.cos(np.radians(lat)), 0.0, 1.0) * 900.0), z0=surf(np.where(land, 0.1, 0.0002)),
        snowh=surf(np.where(lat > 55.0, 0.05, 0.0)), rmol=surf(rng.uniform(-0.05, 0.05, n)),
        raincv=surf(0.3 * rain), rainncv=surf(rain), dpt2m=surf(t0 - 8.0), znt=surf(np.where(land, 0.1, 0.0002)),
        mavail=surf(np.where(desert, 0.05, rng.uniform(0.2, 1.0, n))), vegfra=surf(np.where(desert, 2.0, 60.0)),
        landusef=_f(landusef[:, :, None]), cldfrac=level(cld), ktop_deep=_i(np.full((n, 1), 12)),
        nwfa2d=surf(np.zeros(n)), nifa2d=surf(np.zeros(n)),
    )
    scalars = dict(
        num_chem=len(SPECIES), chemistry_start=1, kanthro=1, kbio=1, kfire=1, kvol=1, krwc=1,
        index_smoke_fine=1, index_smoke_coarse=2, index_dust_fine=3, index_dust_coarse=4, index_unspc_fine=5,
        index_e_bb_in_smoke_fine=1, index_e_bb_in_smoke_coarse=2, index_e_ant_in_unspc_fine=1,
        index_e_ant_in_unspc_coarse=2, index_e_bb_out_smoke_fine=1, index_e_bb_out_smoke_coarse=2,
        index_e_dust_out_dust_fine=1, index_e_dust_out_dust_coarse=2, index_e_ant_out_unspc_fine=1,
        index_e_ant_out_unspc_coarse=2, nblocks=1, num_e_ant_in=2, num_e_ant_out=2, num_e_bb_in=2,
        num_e_bb_out=2, num_e_dust_out=2,
        do_mpas_smoke=True, do_mpas_dust=True, do_mpas_anthro=True, do_mpas_rwc=False,
        calc_bb_emis_online=False, bb_beta=1, hwp_method=1, hwp_alpha=1.0, wetdep_ls_opt=1, wetdep_ls_alpha=0.5,
        plumerise_opt=1, plume_wind_eff=1, plume_alpha=0.05, bb_emis_scale_factor=1.0, ebb_dcycle=1,
        drydep_opt=1, pm_settling=1, add_fire_heat_flux=True, add_fire_moist_flux=True, plumerisefire_frq=1,
        bb_qv_scale_factor=1.0, dust_alpha=1.0, dust_gamma=1.3, dust_drylimit_factor=1.0,
        dust_moist_correction=1.0, bb_input_prevh=24, rwc_emis_scale_factor=1.0,
        dt=60.0, julian=200.5, g=g, config_mp_aero_emission=True, cp=cp, rd=rd, gmt=18.0, nsoil=NSOIL, nlcat=NLCAT,
        ids=1, ide=n, jds=1, jde=1, kds=1, kde=nk, ims=1, ime=n, jms=1, jme=1, kms=1, kme=nk,
        its=1, ite=n, jts=1, jte=1, kts=1, kte=nz,
    )
    return arrays, scalars


def words():
    """{'<call>.<argument>': sha256 of its words} after each of CALLS driver calls, on the process's backend.

    Strict numerics, fixed for the process (run it in a fresh one: see _run)."""
    from woof.hex import numerics
    from woof.hex.mpasphys.rrfs import smoke_5d2c71e2 as graph, smoke_resident
    import cupy as cp
    if numerics.mode() != 'strict':
        raise RuntimeError('run with WOOF_HEX_NUMERICS=strict')
    host, scalars = case()
    routine = graph.ROUTINES['mpas_smoke_driver']
    device = {name: cp.asarray(value, order='F') for name, value in host.items()}
    state = smoke_resident.new_state(graph)
    out, raw = {}, {}
    for call in range(1, CALLS + 1):
        arguments = dict(scalars, ktau=call, **device)
        missing = [name for name in routine['args']
                   if name not in arguments and not routine['symbols'][name]['optional']]
        assert not missing, missing
        state.call('mpas_smoke_driver', arguments)
        for name in routine['args']:
            if name in device:
                value = cp.asnumpy(device[name])
                raw[f'{call}.{name}'] = value
                out[f'{call}.{name}'] = hashlib.sha256(np.ascontiguousarray(value.ravel(order='F'))
                                                       .view(np.uint32).tobytes()).hexdigest()
    return out, raw


def coverage(raw):
    """What the tile exercised (so a silent no-op cannot pass)."""
    last = CALLS
    return dict(
        plume_columns=int(np.count_nonzero(raw[f'{last}.max_bb_plume'] > raw[f'{last}.min_bb_plume'].min() + 1)),
        plume_top_level=int(raw[f'{last}.max_bb_plume'].max()),
        fire_heat_columns=int(np.count_nonzero(raw[f'{last}.hfx_bb'] > 0)),
        bb_emission_words=int(np.count_nonzero(raw[f'{last}.e_bb_out'] > 0)),
        dust_emission_words=int(np.count_nonzero(raw[f'{last}.e_dust_out'] > 0)),
        anthro_emission_words=int(np.count_nonzero(raw[f'{last}.e_ant_out'] > 0)),
        settling_words=int(np.count_nonzero(raw[f'{last}.tend_chem_settle'])),
        wet_deposition_words=int(np.count_nonzero(raw[f'{last}.wetdep_resolved'])),
        dry_deposition_words=int(np.count_nonzero(raw[f'{last}.drydep_flux'])),
        tempo_aerosol_words=int(np.count_nonzero(raw[f'{last}.nwfa2d'])),
        aod_words=int(np.count_nonzero(raw[f'{last}.aod3d'])),
        finite=bool(all(np.isfinite(v).all() for v in raw.values() if v.dtype == np.float32)),
    )


def _device_backend():
    from woof import backend
    requested = backend.requested()
    if requested == 'mlx':
        return requested
    if requested == 'cuda':
        try:
            import cupy
            cupy.cuda.runtime.getDeviceCount()
            return requested
        except Exception:
            return None
    return None


def _run(tmp_path):
    """The words in a fresh strict-numerics process (one process runs one numerics mode)."""
    import subprocess
    env = dict(os.environ, WOOF_HEX_NUMERICS='strict', GPUWM_NUMERICS='strict')
    out = tmp_path / 'words.json'
    run = subprocess.run([sys.executable, __file__, '--json', str(out)], env=env, timeout=3600,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-8000:]
    return json.loads(out.read_text())


@pytest.mark.gpu
def test_rrfs_smoke_graph_words_match_cuda(tmp_path):
    backend = _device_backend()
    if backend is None:
        pytest.skip('needs a GPU backend (CUDA or Metal)')
    expected = json.loads(EXPECTED.read_text())
    got = _run(tmp_path)
    assert set(got['words']) == set(expected['words'])
    differ = sorted(key for key in expected['words'] if got['words'][key] != expected['words'][key])
    assert not differ, f'{len(differ)} of {len(got["words"])} argument words differ from CUDA on {backend}: {differ[:12]}'
    assert got['coverage'] == expected['coverage']


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', action='store_true', help='write the expected words (CUDA only)')
    parser.add_argument('--json', type=Path, help='write the coverage and words (.json)')
    parser.add_argument('--dump', type=Path, help='write every argument word of every call (.npz) for diagnosis')
    options = parser.parse_args()
    got, raw = words()
    print(json.dumps(coverage(raw), indent=1))
    if options.json:
        options.json.write_text(json.dumps(dict(coverage=coverage(raw), words=got)))
    if options.dump:
        np.savez_compressed(options.dump, **raw)
    if options.record:
        from woof import backend
        if backend.requested() != 'cuda':
            sys.exit('record on CUDA only')
        EXPECTED.write_text(json.dumps(dict(coverage=coverage(raw), words=got), indent=1, sort_keys=True) + '\n')
