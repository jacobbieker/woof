"""AFWA visibility's WRF-Chem dust carrier (docs/dev/URBAN-AEROSOL-PLAN.md P1b).

WRF-Chem's vis_diagnostics (phys/module_diag_afwa.F, byte-identical in WRF
4.7.1 and 4.8.1) reads the five GOCART dust bins at the lowest level as
dustc(d) = chem(k_start, p_dust_d) * rho(k_start) (lines 424-433) and sums
dustfact(d) * dustc(d) into the extinction (2075-2078, 2129-2156).  These
tests hold the kernel word for word to a float32 NumPy transcription of
that arithmetic, hold the no-dust path bitwise to the WRF_CHEM = 0 result,
and hold the configuration door.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from test_restart import _cfg

DUSTFACT = np.array([1.470E-6, 7.877E-7, 4.623E-7, 2.429E-7, 1.387E-7], np.float32)
NZ, N = 3, 4096


def test_chem_without_the_dust_bins_is_refused_by_name():
    from woof.afwa_config import validate
    with pytest.raises(ValueError, match="five GOCART dust bins"):
        validate(_cfg(moist=True, mp_physics=8, afwa_diag_opt=1, afwa_vis_opt=1,
                      chem_sets="smoke"))


@pytest.mark.parametrize("sets", ["dust", "gocart_primary", "gocart_simple,smoke"])
def test_chem_with_the_dust_bins_passes_and_gets_the_carrier(sets):
    from woof.afwa_config import validate
    from woof.core import afwa_diagnostics as afwa
    cfg = _cfg(moist=True, mp_physics=8, afwa_diag_opt=1, afwa_vis_opt=1, chem_sets=sets)
    validate(cfg)
    assert afwa.dust_rows(cfg) == afwa.DUST_ROWS
    assert afwa.scratch_shapes(cfg)["afwa_dust_mix"] == (5, cfg.ny, cfg.nx)
    assert "afwa_dust_mix" in afwa.WORK


def test_no_chem_has_no_carrier():
    from woof.core import afwa_diagnostics as afwa
    cfg = _cfg(moist=True, mp_physics=8, afwa_diag_opt=1, afwa_vis_opt=1)
    assert afwa.dust_rows(cfg) == ()
    assert "afwa_dust_mix" not in afwa.scratch_shapes(cfg)


def test_the_carrier_starts_cold_after_restart():
    from woof.ingest import wrfrst
    assert wrfrst.scratch_restore_plan("afwa_dust_mix", 0)[0] == "cold"


def _inputs(rng, *, dry):
    f = np.float32
    t = (280 + 10 * rng.random((NZ, N))).astype(f)
    p = (9e4 + 1e3 * rng.random((NZ, N))).astype(f)
    q = (5e-3 * rng.random((NZ, N))).astype(f)
    ht = (100 * rng.random(N)).astype(f)
    z = (ht + np.array([[30.], [150.], [400.]], f)).astype(f)
    u = (10 * rng.standard_normal((NZ, N))).astype(f)
    v = (10 * rng.standard_normal((NZ, N))).astype(f)
    rho = (1.0 + 0.2 * rng.random((NZ, N))).astype(f)
    hyd = [(np.zeros(N, f) if dry else (1e-4 * rng.random(N)).astype(f)) for _ in range(3)]
    psfc = (1e5 + 500 * rng.random(N)).astype(f)
    t2 = (285 + 5 * rng.random(N)).astype(f)
    q2 = (np.zeros(N, f) if dry else (8e-3 * rng.random(N)).astype(f))
    pwat = (30 * rng.random(N)).astype(f)
    if not dry:
        # Near-saturated, calm, low-PWAT cells where WRF's haze/fog term
        # (and its alpha below 3.6) wins without dust.
        fog = slice(0, N // 4)
        t2[fog], q2[fog], pwat[fog] = f(285), f(9.8e-3), f(3)
        u[:, fog], v[:, fog] = f(0.5), f(0.5)
    # Dust mixing ratios (ug kg-1) spanning clean air to a dust storm, with
    # exact zeros in some cells.
    dmix = (10.0 ** rng.uniform(-2, 4, (5, N))).astype(f)
    dmix[:, ::7] = 0
    return t, p, q, z, u, v, ht, *hyd, rho, psfc, t2, q2, pwat, dmix


def _run(args, dmix, has_dust):
    import cupy as cp
    from woof.core.kernels import get_kernel
    t, p, q, z, u, v, ht, qr, qs, qg, rho, psfc, t2, q2, pwat = (cp.asarray(a) for a in args)
    vis, dust, alpha = (cp.zeros(N, cp.float32) for _ in range(3))
    get_kernel("afwa_diagnostics", "afwa_visibility")(
        ((N + 127) // 128,), (128,),
        (t, p, q, z, u, v, ht, qr, qs, qg, rho, psfc, t2, q2, pwat, vis, dust, alpha,
         np.int32(NZ), np.int32(N), cp.asarray(dmix), np.int32(has_dust)))
    return cp.asnumpy(vis), cp.asnumpy(dust), cp.asnumpy(alpha)


def _wrf_dust_extcoeff(dmix, rho0):
    f = np.float32
    ext = np.zeros(N, f)
    for d in range(5):
        dustc = (dmix[d] * rho0).astype(f)                     # line 428-432
        ext = (ext + (DUSTFACT[d] * dustc).astype(f)).astype(f)  # line 2077
    return ext


def _wrf_vis(ext):
    with np.errstate(divide="ignore"):
        q = np.where(ext > 0, (np.float32(3.912) / np.where(ext > 0, ext, 1)).astype(np.float32),
                     np.float32(999999))
    return np.minimum(q, np.float32(999999)).astype(np.float32)


@requires_gpu
def test_dust_visibility_is_wrfs_float32_arithmetic_word_for_word():
    """Dry, cloud-free cells (no hydrometeors, q2 = 0 so haze is 999999):
    AFWA_VIS and AFWA_VIS_DUST are both 3.912 / dust_extcoeff capped at
    999999, bit for bit against the float32 transcription of WRF."""
    rng = np.random.default_rng(11)
    *args, dmix = _inputs(rng, dry=True)
    vis, dust, alpha = _run(args, dmix, 1)
    want = _wrf_vis(_wrf_dust_extcoeff(dmix, args[10][0]))
    assert np.array_equal(dust.view(np.uint32), want.view(np.uint32))
    assert np.array_equal(vis.view(np.uint32), want.view(np.uint32))
    assert np.all(dust[::7] == np.float32(999999))
    assert np.all(dust[dmix.sum(0) > 1e3] < 5e5)           # a dust event is seen
    assert np.all(alpha == np.float32(3.6))


@requires_gpu
def test_zero_dust_is_bitwise_the_no_chemistry_path():
    """WRF_CHEM = 0 has dustc = 0: has_dust with all-zero bins gives the
    same bits as the no-carrier launch, and dust only ever lowers AFWA_VIS."""
    rng = np.random.default_rng(12)
    *args, dmix = _inputs(rng, dry=False)
    off = _run(args, np.zeros_like(dmix), 0)
    zero = _run(args, np.zeros_like(dmix), 1)
    for a, b in zip(off, zero):
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    assert np.all(off[1] == np.float32(999999))
    vis, dust, alpha = _run(args, dmix, 1)
    assert np.all(vis <= off[0])
    assert np.all(vis <= dust)
    # WRF's branch (lines 2129-2146): either haze still wins (the same vis
    # and alpha words as without dust) or the hydrometeor+dust term wins
    # (alpha 3.6). The hydrometeor and haze words themselves are the
    # existing AFWA oracle's (tools/diag_wrf471_oracle, has_dust = 0).
    haze = (vis.view(np.uint32) == off[0].view(np.uint32)) & (alpha.view(np.uint32) == off[2].view(np.uint32))
    lith = (alpha == np.float32(3.6)) & (vis <= off[0])
    assert np.all(haze | lith)
    assert np.any(haze & (off[2] != np.float32(3.6))) and np.any(lith & (vis < off[0]))


def test_capture_copies_the_lowest_level_of_each_bin_before_chem_step():
    """The carrier holds chem(k_start, p_dust_d) as the dynamics left it:
    capture_chem_dust runs in the step before chem_step (woof/core/dycore.py),
    as WRF's diagnostics_driver runs before chem_driver."""
    from types import SimpleNamespace
    from woof.chem_table import state_attr
    from woof.core import afwa_diagnostics as afwa
    cfg = _cfg(moist=True, mp_physics=8, afwa_diag_opt=1, afwa_vis_opt=1, chem_sets="dust")
    rng = np.random.default_rng(3)
    shape = (cfg.nz, cfg.ny, cfg.nx)
    state = SimpleNamespace(**{state_attr(n): rng.random(shape).astype(np.float32)
                               for n in afwa.DUST_ROWS})
    carrier = np.full(afwa.scratch_shapes(cfg)["afwa_dust_mix"], np.nan, np.float32)
    state.existing_scratch = lambda name: {"afwa_dust_mix": carrier}[name]
    afwa.capture_chem_dust(state, cfg)
    for d, name in enumerate(afwa.DUST_ROWS):
        assert np.array_equal(carrier[d], getattr(state, state_attr(name))[0])
    source = Path(afwa.__file__).with_name("dycore.py").read_text()
    assert source.index("capture_chem_dust(state, cfg)") < source.index("chem_step(state, cfg, cfg.dt)")
