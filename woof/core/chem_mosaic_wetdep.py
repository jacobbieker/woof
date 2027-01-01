"""MOSAIC's wet scavenging in a chem_opt = 9 run (process ``wetdep.mosaic``).

WRF-Chem's wetscav_driver for CBMZ_MOSAIC_4BIN_AQ (chem/module_wetscav_driver.F:364-372), on chem steps after the
aerosol (chem/chem_driver.F:1624-1640, wetscav_onoff = 1): ``wetscav_cbmz_mosaic`` removes cloud-borne aerosol and
dissolved gases by the grid-scale precipitation, interstitial aerosol by impaction, and the soluble gases by mass
transfer to rain.  It reads the microphysics' cloud-water sink and precipitation fluxes (qlsink, precr, preci,
precs, precg), which WOOF's Lin (mp_physics 2) and Morrison with prescribed aerosol (40) publish into
``state.mp_wetscav`` exactly as WRF computes them (woof.core.lin, woof.core.morrison_aero); any other microphysics
is refused, as the fluxes would be WRF's zeros.  The code is the Battelle/PNNL opt-in's
(``woof_wrfchem_pnnl.mosaic.Setup.wetscav``, graded by oracle/mosaic_cloudchem's wet mode).
"""
from __future__ import annotations

import numpy as np

KEY = "wetdep.mosaic"
LEDGER = "scavenged"
KERNEL_MODULES = ()
REQUIRES = ("t_phy", "p_phy", "rho", "alt", "p8w", "t8w")
ALLOCATES: tuple = ()
#: the microphysics that publish the wet-scavenging inputs
MP_WITH_FLUXES = (2, 40)


def rows(table):
    return table.rows_for(KEY)


def _table_refusal(table, cfg):
    from woof.core import chem_cbmz
    mp = int(getattr(cfg, "mp_physics", 0) or 0)
    if int(getattr(cfg, "wetscav_onoff", 0) or 0) > 0 and mp not in MP_WITH_FLUXES:
        return (f"wetscav_onoff = 1 with mp_physics = {mp}: MOSAIC's wet scavenging reads the microphysics' cloud-water "
                "sink and precipitation fluxes, which only Lin (2) and Morrison with prescribed aerosol (40) publish "
                "(WRF hands every other scheme's zeros).  Next: mp_physics = 2 or 40, or wetscav_onoff = 0.")
    return chem_cbmz._table_refusal(table, cfg)


def refusal(cfg):
    from woof.chem_table import load
    table = load(cfg)
    if table is None or not table.rows_for(KEY):
        return None
    return _table_refusal(table, cfg)


def init(ctx):
    reason = _table_refusal(ctx.table, ctx.cfg)
    if reason:
        raise ValueError(reason)
    import cupy as cp
    state = ctx.state
    nz, ny, nx = ctx.met("t_phy").shape
    if int(getattr(ctx.cfg, "wetscav_onoff", 0) or 0) > 0 and getattr(state, "mp_wetscav", None) is None:
        # the microphysics fill it from the next call (woof.core.lin / morrison_aero apply); WRF zeroes it there
        state.mp_wetscav = cp.zeros((5, nz, ny, nx), cp.float32)


def step(ctx, dt, ktau):
    if int(getattr(ctx.cfg, "wetscav_onoff", 0) or 0) <= 0:
        return
    import cupy as cp
    from woof.core import chem_cbmz as cz
    from woof.core.chem_mosaic_aq import aq_setup, column_host, padded
    from woof.core.chem_mosaic_cloudchem import NUMGAS
    run, dtstepc = cz.chem_clock(ctx, dt, ktau)
    if not run:
        return
    names = cz.package(True)
    chem = cp.asnumpy(cz.stack(ctx, names, len(names) + 1))
    ncol, nc, nz = chem.shape
    nk = nz + 1
    chem_w = np.zeros((ncol, nc, nk), np.float32)
    chem_w[:, :, :nz] = chem
    wet = ctx.state.mp_wetscav
    plane = lambda a: padded(cp.asnumpy(a.reshape(nz, -1).T), nk)
    fields = {"alt": padded(column_host(ctx, "alt", nz), nk), "t_phy": padded(column_host(ctx, "t_phy", nz), nk),
              "p8w": cp.asnumpy(cz.columns(ctx.met("p8w")))[:, :nk], "t8w": cp.asnumpy(cz.columns(ctx.met("t8w")))[:, :nk],
              "p_phy": padded(column_host(ctx, "p_phy", nz), nk), "rho_phy": padded(column_host(ctx, "rho", nz), nk),
              "cldfra": plane(ctx.diag["mosaic_cldfra"]), "qlsink": plane(wet[0]), "precr": plane(wet[1]),
              "preci": plane(wet[2]), "precs": plane(wet[3]), "precg": plane(wet[4])}
    aq = np.zeros((ncol, NUMGAS, nk), np.float32)
    for g in range(1, NUMGAS):
        aq[:, g, :nz] = cp.asnumpy(ctx.diag[f"mosaic_gas_aqfrac{g:02d}"].reshape(nz, -1).T)
    out, _qsrflx = aq_setup(ctx).wetscav(chem_w, fields, aq, float(dt), dtstepc, ktau=ktau, ktauc=ktau)
    cz.unstack(ctx, names, cp.asarray(np.ascontiguousarray(out[:, :, :nz])))
