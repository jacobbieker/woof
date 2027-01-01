"""MOSAIC's cloud chemistry in a chem_opt = 9 run (process ``cloudchem.mosaic``).

WRF-Chem's cloudchem_driver for CBMZ_MOSAIC_4BIN_AQ (chem/cloudchem_driver.F:190-210), on chem steps after the gas
phase (chem/chem_driver.F:1561-1575, cldchem_onoff = 1): ``mosaic_cloudchem_driver`` takes the cloud-borne aerosol
and the soluble gases of every cloudy level into the CMU bulk aqueous chemistry (aqoperator1 integrated by DVODE),
distributes the sulfate, nitrate, ammonium and chloride it makes over the sections and regrids them.  It reads this
step's cloud fraction (activation.mosaic's, WRF's grid%cldfra after mixactivate) and NO2 photolysis, and writes the
dissolved fraction of each gas (``mosaic_gas_aqfrac``, which wetdep.mosaic reads).  (WRF's ph_cw argument is not
written on this path, oracle/mosaic_cloudchem shows; WOOF keeps no copy.)  Cloud chemistry is always on in this set
(the door takes cldchem_onoff = 1 only).  The code is the
Battelle/PNNL opt-in's (``woof_wrfchem_pnnl.mosaic.Setup.cloudchem``, graded by oracle/mosaic_cloudchem).
"""
from __future__ import annotations

import numpy as np

from woof.core.chem_context import ChemAllocation

KEY = "cloudchem.mosaic"
LEDGER = "chemistry"
KERNEL_MODULES = ()
REQUIRES = ("t_phy", "p_phy", "rho", "alt", "qv")
#: numgas_aqfrac = numgas (chemics_init.F:222-227): the CBM-Z gases and index 1
NUMGAS = 54
ALLOCATES = (
    *(ChemAllocation(f"mosaic_gas_aqfrac{g:02d}", "3d", restart="rebuild", units="1",
                     description=f"the dissolved fraction of chem species {g + 1} (WRF's gas_aqfrac), zeroed each "
                                 "chem step (chem_driver.F:1454-1457), for the wet scavenging")
      for g in range(1, NUMGAS)),
)


def rows(table):
    return table.rows_for(KEY)


def _table_refusal(table, cfg):
    from woof.core import chem_cbmz
    return chem_cbmz._table_refusal(table, cfg)


def refusal(cfg):
    from woof.chem_table import load
    table = load(cfg)
    return None if table is None else _table_refusal(table, cfg)


def init(ctx):
    reason = _table_refusal(ctx.table, ctx.cfg)
    if reason:
        raise ValueError(reason)


def zero_aqfrac(ctx):
    for g in range(1, NUMGAS):
        ctx.diag[f"mosaic_gas_aqfrac{g:02d}"][...] = 0


def step(ctx, dt, ktau):
    import cupy as cp
    from woof.core import chem_cbmz as cz
    from woof.core.chem_mosaic_aq import aq_setup, column_host, store_planes
    run, dtstepc = cz.chem_clock(ctx, dt, ktau)
    if not run:
        return
    zero_aqfrac(ctx)
    names = cz.package(True)
    chem = cz.stack(ctx, names, len(names) + 1)
    ncol, nc, nz = chem.shape
    col = {n: column_host(ctx, n, nz) for n in ("p_phy", "t_phy", "rho", "alt")}
    cld = cp.asnumpy(ctx.diag["mosaic_cldfra"].reshape(nz, -1).T)
    no2 = cp.asnumpy(cz.columns(ctx.diag["ph_no2"]))
    out, _ph, aq = aq_setup(ctx).cloudchem(cp.asnumpy(chem), cp.asnumpy(cz.moist(ctx)), col["p_phy"], col["t_phy"],
                                           col["rho"], col["alt"], cld, no2, dtstepc, ktau=ktau, ktauc=ktau,
                                           numgas_aqfrac=NUMGAS)
    cz.unstack(ctx, names, cp.asarray(out))
    for g in range(1, NUMGAS):
        store_planes(aq[:, g, :], ctx.diag[f"mosaic_gas_aqfrac{g:02d}"])
