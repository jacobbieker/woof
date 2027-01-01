"""WRF-Chem's CBM-Z gas phase in a chem_opt = 7 (CBMZ_MOSAIC_4BIN) run (process ``chem.cbmz``).

The mechanism is the Battelle/PNNL opt-in's (``optional/wrfchem_pnnl``, ``woof_wrfchem_pnnl.cbmz``: WRF v4.8.1's
``cbmz_driver`` integrated by RODAS3, graded word for word against its oracle); this module is the chem driver's
view of it, and refuses by name unless the opt-in is enabled (``WOOF_ENABLE_WRFCHEM_PNNL=1``, a source checkout).

Each chem step it stacks the package's rows into WRF's chem array, one column per (j, i), in the Registry's
species order (:data:`PACKAGE`: p_so2 = 2 ... p_isopo2 = 54, then MOSAIC's 44 aerosol rows to num_chem = 98),
hands ``cbmz_driver`` the met fields and Fast-TUV's photolysis rates, and writes the gases back.  The chem clock
is WRF's (chem_driver.F:366-417, the RADM2 lane's rule): the mechanism runs on chem steps with ``dtstepc``.

Cold start (chem_in_opt = 0): real.exe's CBM-Z background gas profile
(:func:`woof.core.chem_gas_profile.cbmz_background_profile`), then ``cbmz_init_wrf_mixrats``' HCl profile
(chemics_init.F:2052-2063); MOSAIC's ``mosaic_init_wrf_mixrats`` is compiled out in WRF (``CASENAME 4``), so the
aerosol rows stay at their floor.

Column-based and mesh-agnostic: the (nz, ny, nx) fields are ny*nx independent columns.
"""
from __future__ import annotations

import numpy as np

from woof.core.chem_context import ChemAllocation

KEY = "chem.cbmz"
LEDGER = "chemistry"
#: The opt-in's kernels are built by the opt-in itself (woof_wrfchem_pnnl), not from woof's kernel registry.
KERNEL_MODULES = ()
REQUIRES = ("t_phy", "p_phy", "rho", "qv", "p8w", "t8w", "z", "z_at_w", "dz8w")
SET = "cbmz_mosaic_4bin"
#: chem_opt 9 (CBMZ_MOSAIC_4BIN_AQ): the same 97 species, then MOSAIC's cloud-borne aerosol
SET_AQ = "cbmz_mosaic_4bin_aq"
#: MOSAIC's cloud-borne rows, in registry.chem:3950's order
MOSAIC_CW_ROWS = tuple(f"{s}_cw0{n}" for n in range(1, 5)
                       for s in ("so4", "no3", "cl", "nh4", "na", "oin", "oc", "bc", "num"))
PHOTOLYSIS_KEY = "photolysis.ftuv"
MOSAIC_KEY = "aerosol.mosaic"
#: cbmz_driver's photolysis arguments, in its order (module_cbmz.F:79-84)
PHOTOLYSIS = ("o31d", "o33p", "no2", "no3o2", "no3o", "hno2", "hno3", "hno4", "h2o2", "ch2or", "ch2om",
              "ch3o2h", "n2o5")
#: MOSAIC's 4-section rows, in registry.chem:3948's order
MOSAIC_ROWS = tuple(f"{s}_a0{n}" for n in range(1, 5)
                    for s in ("so4", "no3", "cl", "nh4", "na", "oin", "oc", "bc", "hysw", "water", "num"))
ALLOCATES = (
    ChemAllocation("cbmz_last_chem_secs", "2d", dtype="float64",
                   description="WRF's last_chem_time as seconds since the start (chem_driver.F:366-417; "
                               "chemics_init.F:2070-2073 starts it at -dt), every element equal; carried by a "
                               "restart"),
)


def aqueous(cfg) -> bool:
    """True for a chem_opt 9 (CBMZ_MOSAIC_4BIN_AQ) run."""
    return SET_AQ in [s.strip() for s in str(getattr(cfg, "chem_sets", "") or "").split(",")]


def package(aq: bool = False):
    """The CBMZ_MOSAIC_4BIN (or, ``aq``, CBMZ_MOSAIC_4BIN_AQ) package's species in Registry order (p index =
    position + 2)."""
    from woof.core.chem_gas_profile import CBMZ_GASES
    return tuple(CBMZ_GASES) + MOSAIC_ROWS + (MOSAIC_CW_ROWS if aq else ())


def rows(table):
    return table.rows_for(KEY)


def optin_reason() -> str | None:
    """Why the opt-in cannot run here, or None."""
    from woof import optin
    return optin.unavailable_reason("wrfchem_pnnl")


def _table_refusal(table, cfg):
    names = {row.name for row in table.rows}
    aq = SET_AQ in table.sets
    missing = [name for name in package(aq) if name not in names]
    if missing:
        return f"CBMZ_MOSAIC_4BIN{'_AQ' if aq else ''} needs all of its rows; {missing} are not in this selection"
    others = [name for name in table.sets if name != (SET_AQ if aq else SET)]
    if others:
        return (f"chem_sets {list(table.sets)} combine CBMZ_MOSAIC_4BIN with {others}; WRF runs one chem_opt "
                "package")
    if not table.rows_for(PHOTOLYSIS_KEY):
        return "CBM-Z reads its photolysis rates from photolysis.ftuv (phot_opt = 3), which no active row names"
    return optin_reason()


def refusal(cfg):
    from woof.chem_table import load
    table = load(cfg)
    return None if table is None else _table_refusal(table, cfg)


def runtime_values(names, cfg) -> np.ndarray:
    """Values for the opt-in's runtime names (the Registry's indices and counts, the namelist keys)."""
    from woof.core.chem_cbmz_emiss import EMISSIONS
    aq = aqueous(cfg)
    index = {f"p_{name}": k + 2 for k, name in enumerate(package(aq))}
    index.update({"p_qv": 2, "p_qc": 3})
    # ECBMZ_MOSAIC's emis_ant (registry.chem:4071): emiss_opt = 4 when the run enables an inventory for
    # emission.cbmz, else WRF's emiss_opt = 0 (the rows exist either way; nothing reads them then).
    index.update({f"p_{name}": k + 2 for k, name in enumerate(EMISSIONS)})
    emiss_opt = 4 if _emitting(cfg) else 0
    config = {
        "chem_opt": 9 if aq else 7, "gaschem_onoff": 1, "phot_opt": 3, "n2o5_hetchem": int(getattr(cfg, "n2o5_hetchem", 0) or 0),
        "mosaic_aerchem_optaa": 1, "aerchem_onoff": 1, "mozart_ph_diag": 0,
        "emiss_opt": emiss_opt, "emiss_inpt_opt": 1,
        "kemit": int(getattr(cfg, "kemit", 1) or 1), "num_soil_layers": 4,
        "biomass_burn_opt": int(getattr(cfg, "biomass_burn_opt", 0) or 0), "start_month": 1,
        "bio_emiss_opt": int(getattr(cfg, "bio_emiss_opt", 0) or 0), "chem_in_opt": 0, "gas_ic_opt": 1,
    }
    counts = {"num_chem": len(package(aq)) + 1, "num_moist": 3, "num_emis_ant": len(EMISSIONS) + 1, "num_ebu": 1,
              "num_emis_dust": 1, "num_soil_layers": 4}
    out = []
    for name in names:
        if name.startswith("cfg_"):
            if name[4:] not in config:
                raise ValueError(f"the opt-in reads namelist key {name[4:]!r}, which chem.cbmz does not set")
            out.append(config[name[4:]])
        elif name in counts:
            out.append(counts[name])
        else:
            out.append(index.get(name, 1))
    return np.asarray(out, np.int32)


def _emitting(cfg) -> bool:
    try:
        from woof.chem_table import load
        from woof.core.chem_cbmz_emiss import inventory_source
        table = load(cfg)
        return table is not None and inventory_source(table) is not None
    except (AttributeError, TypeError, ValueError):  # a hand-built cfg (tests) carries no chem selection
        return False


def stack(ctx, names, num):
    """WRF's (ncol, num, nk) array of the rows ``names`` (index = position + 2) from (nz, ny, nx) fields."""
    import cupy as cp
    t = ctx.met("t_phy")
    nz = t.shape[0]
    ncol = t.size // nz
    out = cp.full((ncol, num, nz), np.float32(1.e-16), cp.float32)
    for k, name in enumerate(names):
        out[:, k + 1, :] = ctx.field(ctx.table.row(name)).reshape(nz, ncol).T
    return out


def unstack(ctx, names, chem):
    import cupy as cp
    for k, name in enumerate(names):
        field = ctx.field(ctx.table.row(name))
        field[...] = cp.ascontiguousarray(chem[:, k + 1, :].T).reshape(field.shape)


def columns(a):
    """(nz, ny, nx) -> (ncol, nz)."""
    nz = a.shape[0]
    return a[:nz].reshape(nz, -1).T


def moist(ctx):
    import cupy as cp
    qv = columns(ctx.met("qv"))
    out = cp.zeros((qv.shape[0], 3, qv.shape[1]), cp.float32)
    out[:, 1, :] = qv
    if ctx.has("qc"):
        out[:, 2, :] = columns(ctx.met("qc"))
    return out


def chem_clock(ctx, dt, ktau):
    """``(run, dtstepc)``: do_chemstep and dtstepc as chem_driver computes them (chem_driver.F:366-417), decided
    once per step and cached for aerosol.mosaic."""
    from woof.core.chem_radm2 import _wrf_due
    chem = ctx.state.chem
    cached = getattr(chem, "cbmz_chem_clock", None)
    if cached is not None and cached[0] == ktau:
        return cached[1], cached[2]
    curr = np.float64(ctx.clock.curr_secs)
    last_arr = ctx.diag["cbmz_last_chem_secs"]
    last = getattr(chem, "cbmz_last_chem_host", None)
    if last is None:
        import cupy as cp
        last = float(cp.asnumpy(last_arr.reshape(-1)[:1])[0])
    dtstepc = np.float32(dt) if ktau == 1 else np.float32(curr - np.float64(last))
    run = _wrf_due(ktau, curr, dt, getattr(ctx.cfg, "chemdt", 0.0))
    if run and ktau != 1:
        last = float(curr)
        last_arr[...] = last
    chem.cbmz_last_chem_host = last
    chem.cbmz_chem_clock = (ktau, run, float(dtstepc))
    return run, float(dtstepc)


def _cbmz(ctx):
    chem = ctx.state.chem
    model = getattr(chem, "cbmz_model", None)
    if model is None:
        from woof import optin
        optin.load("wrfchem_pnnl")
        from woof_wrfchem_pnnl import cbmz
        model = chem.cbmz_model = cbmz.Cbmz(runtime_values(cbmz.runtime_names(), ctx.cfg))
    return model


def init(ctx):
    reason = _table_refusal(ctx.table, ctx.cfg)
    if reason:
        raise ValueError(reason)


def _col(ctx, nz):
    """cbmz.py's ``col``: T, p8w, t8w, p, rho, dz8w, z, z_at_w, alt, then the 13 photolysis rates."""
    import cupy as cp
    names = ("t_phy", "p8w", "t8w", "p_phy", "rho", "dz8w", "z", "z_at_w", "alt")
    parts = [columns(ctx.met(n)[:nz]) for n in names]
    parts += [columns(ctx.diag[f"ph_{n}"]) for n in PHOTOLYSIS]
    return cp.ascontiguousarray(cp.stack(parts, axis=1))


def cold_start(ctx):
    """real.exe's chem_in_opt = 0 start: the CBM-Z background gas profile, then cbmz_init_wrf_mixrats' HCl
    profile; and WRF's initial last_chem_time = start - dt (chemics_init.F:2070)."""
    import cupy as cp
    from woof.core.chem_gas_profile import cbmz_background_profile

    ctx.diag["cbmz_last_chem_secs"][...] = -float(ctx.cfg.dt)
    ctx.state.chem.cbmz_last_chem_host = -float(ctx.cfg.dt)
    profile = cbmz_background_profile(cp.asnumpy(ctx.met("z_at_w")))
    for name, value in profile.items():
        ctx.field(ctx.table.row(name))[...] = cp.asarray(value, dtype=cp.float32)
    names = package(aqueous(ctx.cfg))
    chem = stack(ctx, names, len(names) + 1)
    nz = chem.shape[2]
    col = np.zeros((chem.shape[0], 22, nz), np.float32)
    col[:, 7, :] = cp.asnumpy(columns(ctx.met("z_at_w")[:nz]))
    out = _cbmz(ctx).init(cp.asnumpy(chem), col, numgas=len(profile) + 1)
    unstack(ctx, ("hcl",), cp.asarray(out)[:, [0, names.index("hcl") + 1], :])


def step(ctx, dt, ktau):
    import cupy as cp
    run, dtstepc = chem_clock(ctx, dt, ktau)
    if not run:
        return
    names = package(aqueous(ctx.cfg))
    chem = stack(ctx, names, len(names) + 1)
    nz = chem.shape[2]
    clock = ctx.clock
    out, _vdrog3 = _cbmz(ctx).step(cp.asnumpy(chem), cp.asnumpy(moist(ctx)), cp.asnumpy(_col(ctx, nz)),
                                   dtstep=float(dt), dtstepc=dtstepc, ktau=ktau, julday=int(clock.julday),
                                   gmt=float(clock.gmt),
                                   curr_secs=float(clock.curr_secs))
    gases = names[:names.index("so4_a01")]
    unstack(ctx, gases, cp.asarray(out))
