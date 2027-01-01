"""MOSAIC aerosol dry deposition velocities in a chem_opt = 7 run (process ``drydep.mosaic``).

WRF-Chem's dry_dep_driver for CBMZ_MOSAIC_4BIN with aer_drydep_opt = 1 (chem/dry_dep_driver.F:592-600):
mosaic_drydep_driver writes the deposition velocities of MOSAIC's aerosol rows from the lowest layer, with the
aerodynamic resistance the Wesely gas pass computed for the same column (aer_res_def, :487-493, aer_aerodynres_opt's
default), then every aerosol velocity is capped at 0.5 m/s (:652-656).  The velocities go into ``ctx.ddvel``, which
vertical mixing reads as its lower boundary.  The code is the Battelle/PNNL opt-in's (``woof_wrfchem_pnnl.mosaic.
Setup.drydep``, graded word for word against its oracle); this module refuses by name unless the opt-in is enabled.

Cadence: WRF runs dry_dep_driver only when ``vertmix_onoff > 0`` and ``ktau > 2`` (chem/chem_driver.F:1046-1047).
"""
from __future__ import annotations

import numpy as np

KEY = "drydep.mosaic"
#: Velocities only; vertical mixing books the deposited mass.
LEDGER = "deposited"
KERNEL_MODULES = ()
REQUIRES = ("t_phy", "p_phy", "rho", "qv", "ust")
ALLOCATES: tuple = ()
MAX_VELOCITY = np.float32(0.50)
WESELY_KEY = "drydep.wesely"


def rows(table):
    return table.rows_for(KEY)


def _table_refusal(table, cfg):
    from woof.core import chem_cbmz
    if not table.rows_for(WESELY_KEY):
        return ("mosaic_drydep_driver takes its aerodynamic resistance from the Wesely gas pass (drydep.wesely, "
                "gas_drydep_opt = 1), which no active row names")
    return chem_cbmz._table_refusal(table, cfg)


def refusal(cfg):
    from woof.chem_table import load
    table = load(cfg)
    return None if table is None else _table_refusal(table, cfg)


def init(ctx):
    reason = _table_refusal(ctx.table, ctx.cfg)
    if reason:
        raise ValueError(reason)


def step(ctx, dt, ktau):
    if ktau <= 2 or getattr(ctx.cfg, "vertmix_onoff", 1) <= 0:
        return
    import cupy as cp
    from woof.core import chem_cbmz as cz
    from woof.core.chem_mosaic import _setup

    names = cz.package(cz.aqueous(ctx.cfg))
    chem = cz.stack(ctx, names, len(names) + 1)
    def col(name):
        return cp.asnumpy(cz.columns(ctx.met(name)))
    ust = cp.asnumpy(ctx.met("ust")).reshape(-1)
    aer_res = cp.asnumpy(ctx.diag["wesely_aer_res_def"]).reshape(-1)
    ddvel, _chem = _setup(ctx).drydep(cp.asnumpy(chem), cp.asnumpy(cz.moist(ctx)), col("t_phy"), col("p_phy"),
                                      col("rho"), ust, aer_res, float(dt), curr_secs=float(ctx.clock.curr_secs),
                                      ktau=ktau, gmt=float(ctx.clock.gmt), julday=int(ctx.clock.julday))
    ddvel = cp.asarray(ddvel).reshape(chem.shape[0], -1)
    shape = ctx.ddvel.shape[1:]
    for row in rows(ctx.table):
        plane = ddvel[:, names.index(row.name) + 1].reshape(shape)
        cp.minimum(MAX_VELOCITY, plane, out=ctx.ddvel[ctx.row_index(row)])
