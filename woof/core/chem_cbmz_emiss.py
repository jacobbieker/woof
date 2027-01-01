"""WRF-Chem's anthropogenic emissions in a chem_opt = 7 run with emiss_opt = 4 (process ``emission.cbmz``).

What emissions_driver does for CBMZ_MOSAIC_4BIN (chem/emissions_driver.F, WRF v4.8.1): cbmz_addemiss_anthro
(module_cbmz_addemiss.F) adds the gases from the ECBMZ_MOSAIC emis_ant rows (Registry/registry.chem:4071) in
mol km-2 hr-1 on levels kts..kemit (:1142-1158), then mosaic_addemiss (module_mosaic_addemiss.F) adds the aerosol
mass and number of every section from the ug m-2 s-1 rows (:1731-1750).  Both are the Battelle/PNNL opt-in's code
(``woof_wrfchem_pnnl``, graded word for word against its oracles); this module is the chem driver's view and
refuses by name unless the opt-in is enabled.  The emis_ant frames are WOOF's speciation of the run's inventory
(woof/data/chem/speciation/cbmz_mosaic.v1.json, woof.chem_inventory_frames).

Every step, first, chem_driver's floor: every chem row to at least chem_minval = epsilc (chem/chem_driver.F:456,
693-701), which WRF applies to the whole chem array on each call; this process runs first in a chem_opt 7 run
and names every row of the set, so the floor is WRF's whatever the emission switch.  With no enabled inventory
(emiss_opt = 0) nothing is emitted.  Sea salt and dust (seas_opt, dust_opt) are not carried here and are refused.
"""
from __future__ import annotations

import numpy as np

from woof.core.chem_context import ChemAllocation

KEY = "emission.cbmz"
LEDGER = "emitted"
KERNEL_MODULES = ()
REQUIRES = ("t_phy", "p_phy", "rho", "alt", "dz8w", "z", "z_at_w", "p8w", "t8w")
EPSILC = np.float32(1.e-16)
#: registry.chem:4071 package ecbmz_mosaic (emiss_opt == 4), in its order: emis_ant index = position + 2
EMISSIONS = ("e_iso e_so2 e_no e_co e_eth e_hc3 e_hc5 e_hc8 e_xyl e_ol2 e_olt e_oli e_tol e_csl e_hcho e_ald e_ket "
             "e_ora2 e_nh3 e_no2 e_ch3oh e_c2h5oh e_pm25i e_pm25j e_eci e_ecj e_orgi e_orgj e_so4i e_so4j e_no3i "
             "e_no3j e_so4c e_no3c e_orgc e_ecc").split()
SPECIATION = "cbmz_mosaic"
#: The level-1 emis_ant planes vertical mixing reads for WRF's urban mixing enhancement (dry_dep_driver.F:715-735).
PUBLISHED = (("anth_co_kts", "e_co"), ("anth_pm25i_kts", "e_pm25i"), ("anth_pm25j_kts", "e_pm25j"))
ALLOCATES = tuple(
    ChemAllocation(name, "2d", restart="rebuild", units="emis_ant units",
                   description=f"this step's {e} at the lowest level, for vertical mixing (dry_dep_driver.F:715-735)")
    for name, e in PUBLISHED)


def rows(table):
    return table.rows_for(KEY)


def _table_refusal(table, cfg):
    from woof.core import chem_cbmz
    for key, what in (("seas_opt", "MOSAIC's sea salt"), ("dust_opt", "MOSAIC's dust")):
        if int(getattr(cfg, key, 0) or 0):
            return (f"{key} = {getattr(cfg, key)} asks for {what} (mosaic_addemiss), which WOOF's CBMZ_MOSAIC_4BIN "
                    f"does not carry yet.  Next: set {key} = 0.")
    return chem_cbmz._table_refusal(table, cfg)


def refusal(cfg):
    from woof.chem_table import load
    table = load(cfg)
    return None if table is None else _table_refusal(table, cfg)


def init(ctx):
    reason = _table_refusal(ctx.table, ctx.cfg)
    if reason:
        raise ValueError(reason)


def inventory_source(table):
    """The one enabled inventory this run's emission rows read, or None."""
    enabled = set(getattr(table, "enabled_sources", ()))
    named = []
    for row in rows(table):
        for entry in row.emissions:
            if entry["field"] in EMISSIONS and entry["source"] in enabled and entry["source"] not in named:
                named.append(entry["source"])
    if len(named) > 1:
        raise ValueError(f"chem_sources enables two CBM-Z inventories {named}; every emitted species would be "
                         "added twice")
    return named[0] if named else None


def frames_for_context(ctx):
    """``{e_name: (ny, nx) float32 device frame}`` at this step, or None with no enabled inventory."""
    from woof.core.chem_radm2_emiss import _valid_time
    chem = ctx.state.chem
    if not hasattr(chem, "cbmz_source"):
        chem.cbmz_source = inventory_source(ctx.table)
    source = chem.cbmz_source
    if source is None:
        return None
    provider = getattr(chem, "cbmz_provider", None)
    if provider is None:
        from woof.core.chem_inventory import build_provider
        provider = chem.cbmz_provider = build_provider(ctx)
    valid_time = _valid_time(ctx)
    key = provider.time_key(source, valid_time)
    if getattr(chem, "cbmz_frames", None) is not None and getattr(chem, "cbmz_frames_key", None) == key:
        return chem.cbmz_frames
    import cupy as cp
    from woof.chem_inventory_frames import radm2_emission_receipt, speciation_frames
    host = speciation_frames(provider, source, valid_time, SPECIATION, EMISSIONS)
    chem.cbmz_frames_receipt = radm2_emission_receipt(provider, source, host, valid_time, speciation=SPECIATION)
    chem.cbmz_frames = {name: cp.asarray(np.ascontiguousarray(a, np.float32)) for name, a in host.items()}
    chem.cbmz_frames_key = key
    return chem.cbmz_frames


def source_receipt(state):
    return getattr(state.chem, "cbmz_frames_receipt", None)


def _emis_ant(frames, ncol, kemit):
    """WRF's emis_ant (ncol, 1 + len(EMISSIONS), kemit): slot 0 is index 1, the dummy; 0 above a frame's levels."""
    import cupy as cp
    out = cp.zeros((ncol, len(EMISSIONS) + 1, kemit), cp.float32)
    for k, name in enumerate(EMISSIONS):
        frame = frames[name]
        frame = frame.reshape(1, -1) if frame.ndim == 2 else frame.reshape(frame.shape[0], -1)
        levels = min(kemit, frame.shape[0])
        out[:, k + 1, :levels] = frame[:levels].T
    return out


def step(ctx, dt, ktau):
    import cupy as cp
    from woof.core import chem_cbmz as cz
    from woof.core.chem_mosaic import _setup

    for row in rows(ctx.table):
        a = ctx.field(row)
        cp.maximum(a, EPSILC, out=a)
    frames = frames_for_context(ctx)
    if frames is None:
        for name, _e in PUBLISHED:
            ctx.diag[name][...] = 0
        return
    names = cz.package(cz.aqueous(ctx.cfg))
    chem = cz.stack(ctx, names, len(names) + 1)
    ncol, _nc, nz = chem.shape
    kemit = int(getattr(ctx.cfg, "kemit", 1) or 1)
    if kemit > nz:
        raise ValueError(f"kemit = {kemit} exceeds the {nz} model levels (emissions_driver.F:1148-1151)")
    emis = cp.asnumpy(_emis_ant(frames, ncol, kemit))
    chem = cz._cbmz(ctx).addemiss(cp.asnumpy(chem), cp.asnumpy(cz._col(ctx, nz)), emis, dtstep=float(dt),
                                  kemit=kemit)
    col = np.zeros((ncol, 6 + 6 * nz), np.float32)
    col[:, 5] = 9.81
    for k, name in enumerate(("alt", "dz8w")):
        col[:, 6 + k * nz:6 + (k + 1) * nz] = cp.asnumpy(cz.columns(ctx.met(name)))
    col[:, 6 + 4 * nz:6 + 5 * nz] = cp.asnumpy(cz.columns(ctx.met("rho")))
    ipar = (ktau, 0, 0, 0, 0, kemit, 16, 14)
    chem, _flux = _setup(ctx).addemiss(chem, col, emis, ipar, float(dt), float(getattr(ctx.cfg, "dx", 0.0)))
    cz.unstack(ctx, names, cp.asarray(chem))
    for name, e in PUBLISHED:
        frame = frames[e]
        ctx.diag[name][...] = frame if frame.ndim == 2 else frame[0]
