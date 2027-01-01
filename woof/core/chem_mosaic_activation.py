"""MOSAIC's droplet activation and aerosol mixing in a chem_opt = 9 run (process ``activation.mosaic``).

WRF-Chem's dry_dep_driver for CBMZ_MOSAIC_4BIN_AQ (chem/dry_dep_driver.F:1100-1160): after the gases' vertical
mixing (vertmx mixes only gases in this package, :776-790), ``mosaic_mixactivate`` mixes every aerosol row,
interstitial and cloud-borne, with the aerosol dry deposition as its lower boundary, and activates and resuspends
aerosol where the cloud fraction (its own cal_cldfra2 of qc and qi) grows and shrinks, updating the droplet number.
The code is the Battelle/PNNL opt-in's (``woof_wrfchem_pnnl.mosaic_mixactivate``: the wrapper graded by
oracle/mosaic_mixactivate, mixactivate by oracle/activate, whose Numerical Recipes erfc is built from YOUR WRF tree,
``WOOF_WRF_SOURCE``).

State carried between steps (WRF's grid%cldfra_old and, with progn = 0, the scalar array's dummy slot that
mixactivate's droplet number lives in): ``mosaic_cldfra_old`` and ``mosaic_qndrop``; ``mosaic_cldfra`` is this
step's cloud fraction, which cloudchem.mosaic reads (WRF's grid%cldfra after mixactivate).

Cadence: dry_dep_driver's, ``vertmix_onoff > 0`` and ``ktau > 2`` (chem/chem_driver.F:1046-1047).
"""
from __future__ import annotations

import numpy as np

from woof.core.chem_context import ChemAllocation

KEY = "activation.mosaic"
#: mixing conserves each row, activation moves mass between the two phases; what leaves is the deposition
LEDGER = "deposited"
KERNEL_MODULES = ()
REQUIRES = ("t_phy", "alt", "z", "dz8w", "p8w", "t8w", "qv", "exch_h")
ALLOCATES = (
    ChemAllocation("mosaic_cldfra_old", "3d", units="1",
                   description="WRF's grid%cldfra_old: mixactivate's cloud fraction of the previous call "
                               "(module_mixactivate.F:1149); carried by a restart"),
    ChemAllocation("mosaic_qndrop", "3d", units="kg-1",
                   description="mixactivate's droplet number (WRF's scalar qndrop slot; with progn = 0 the "
                               "scalar array's dummy, carried from call to call); carried by a restart"),
    ChemAllocation("mosaic_cldfra", "3d", restart="rebuild", units="1",
                   description="this step's cloud fraction (mixactivate's cal_cldfra2), which cloud chemistry "
                               "reads"),
)


def rows(table):
    return table.rows_for(KEY)


def _table_refusal(table, cfg):
    from woof.core import chem_cbmz
    if int(getattr(cfg, "progn", 0) or 0):
        return ("progn = 1 makes the microphysics read the droplet number mixactivate writes, which WOOF's Lin and "
                "Morrison schemes do not carry.  Next: set progn = 0.")
    reason = chem_cbmz._table_refusal(table, cfg)
    if reason:
        return reason
    from woof import optin
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import activate
    return activate.byo_reason()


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
    from woof.core.chem_mosaic_aq import column_host, padded, store_planes
    from woof_wrfchem_pnnl.mosaic_mixactivate import mosaic_mixactivate

    names = cz.package(True)
    chem = cp.asnumpy(cz.stack(ctx, names, len(names) + 1))          # (ncol, num_chem, nz)
    ncol, nc, nz = chem.shape
    nk = nz + 1
    f = lambda a: np.ascontiguousarray(padded(a, nk)[:, :, None])   # (ncol, nk) -> [i, k, j]
    host = {n: column_host(ctx, n, nz) for n in ("t_phy", "alt", "z", "dz8w", "qv", "exch_h")}
    qc = column_host(ctx, "qc", nz) if ctx.has("qc") else np.zeros((ncol, nz), np.float32)
    qi = column_host(ctx, "qi", nz) if ctx.has("qi") else np.zeros((ncol, nz), np.float32)
    w = cp.asnumpy(cz.columns(ctx.state.w[:nk]))
    fields = {"qv": f(host["qv"]), "qc": f(qc), "qi": f(qi),
              "qndrop3d": f(column_host_diag(ctx, "mosaic_qndrop")), "temp": f(host["t_phy"]),
              "w": np.ascontiguousarray(w[:, :, None]), "rho": f(1.0 / host["alt"]),
              "zm": f(host["z"]), "dz8w": f(host["dz8w"]),
              "p_at_w": np.ascontiguousarray(cp.asnumpy(cz.columns(ctx.met("p8w")))[:, :nk, None]),
              "t_at_w": np.ascontiguousarray(cp.asnumpy(cz.columns(ctx.met("t8w")))[:, :nk, None]),
              "kvh": f(host["exch_h"]), "cldfra": f(np.zeros((ncol, nz), np.float32)),
              "cldfra_old": f(column_host_diag(ctx, "mosaic_cldfra_old"))}
    chem_f = np.zeros((ncol, nk, 1, nc), np.float32)
    chem_f[:, :nz, 0, :] = np.transpose(chem, (0, 2, 1))
    ddvel = np.zeros((ncol, 1, nc), np.float32)
    index = {name: k + 1 for k, name in enumerate(names)}
    for row in ctx.table.rows:
        if row.name in index:
            ddvel[:, 0, index[row.name]] = cp.asnumpy(ctx.ddvel[ctx.row_index(row)]).reshape(-1)
    dims = (1, ncol + 1, 1, 2, 1, nk, 1, ncol, 1, 1, 1, nk, 1, ncol, 1, 1, 1, nz)
    out = mosaic_mixactivate(_setup(ctx), dims, fields, chem=chem_f, ddvel=ddvel, dtstep=float(dt), ktau=ktau,
                             idrydep_onoff=1 if int(getattr(ctx.cfg, "aer_drydep_opt", 0) or 0) > 0 else 0,
                             f_qc=True, f_qi=True)
    cz.unstack(ctx, names, cp.asarray(np.ascontiguousarray(np.transpose(out["chem"][:, :nz, 0, :], (0, 2, 1)))))
    for name, key in (("mosaic_qndrop", "qndrop3d"), ("mosaic_cldfra", "cldfra"), ("mosaic_cldfra_old", "cldfra_old")):
        store_planes(out[key][:, :nz, 0], ctx.diag[name])


def column_host_diag(ctx, name):
    import cupy as cp
    a = ctx.diag[name]
    nz = a.shape[0]
    return cp.asnumpy(a.reshape(nz, -1).T)
