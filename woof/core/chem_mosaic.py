"""MOSAIC's aerosol step in a chem_opt = 7 (CBMZ_MOSAIC_4BIN) run (process ``aerosol.mosaic``).

The aerosol code is the Battelle/PNNL opt-in's (``woof_wrfchem_pnnl.mosaic.Setup``: WRF v4.8.1's
``init_data_mosaic_asect`` once, then ``mosaic_aerchem_driver`` -- chem and moist into MOSAIC's box arrays, the box
chemistry and section regridding on every level, nucleation, coagulation, back -- one column per (j, i), graded
word for word against its oracles); this module is the chem driver's view of it, after chem.cbmz on the same chem
step (aerosol_driver.F:290, chem_driver.F:1577), and refuses by name unless the opt-in is enabled.
"""
from __future__ import annotations

KEY = "aerosol.mosaic"
LEDGER = "chemistry"
KERNEL_MODULES = ()
ALLOCATES = ()
REQUIRES = ("t_phy", "p_phy", "rho", "qv")


def rows(table):
    return table.rows_for(KEY)


def refusal(cfg):
    from woof.core import chem_cbmz
    return chem_cbmz.refusal(cfg)


def init(ctx):
    from woof.core import chem_cbmz
    reason = chem_cbmz._table_refusal(ctx.table, ctx.cfg)
    if reason:
        raise ValueError(reason)


def _setup(ctx):
    chem = ctx.state.chem
    setup = getattr(chem, "mosaic_setup", None)
    if setup is None:
        from woof import optin
        from woof.core import chem_cbmz
        optin.load("wrfchem_pnnl")
        from woof_wrfchem_pnnl import mosaic
        setup = chem.mosaic_setup = mosaic.Setup(chem_cbmz.runtime_values(mosaic.runtime_names(), ctx.cfg))
    return setup


def step(ctx, dt, ktau):
    import cupy as cp
    from woof.core import chem_cbmz as cz
    run, dtstepc = cz.chem_clock(ctx, dt, ktau)
    if not run:
        return
    names = cz.package(cz.aqueous(ctx.cfg))
    chem = cz.stack(ctx, names, len(names) + 1)

    def col(name):
        return cp.asnumpy(cz.columns(ctx.met(name)))
    out, _ph = _setup(ctx).aerchem(cp.asnumpy(chem), cp.asnumpy(cz.moist(ctx)), col("t_phy"), col("p_phy"),
                                   col("rho"), float(dt), dtstepc=dtstepc, curr_secs=float(ctx.clock.curr_secs),
                                   ktau=ktau, ktauc=ktau)
    # mapaer_tofrom_host writes the gases MOSAIC exchanges and every aerosol row back
    cz.unstack(ctx, names, cp.asarray(out))
