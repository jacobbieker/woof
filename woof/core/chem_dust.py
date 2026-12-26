"""Pure surface dust launchers. Species arrays are float32 (nz, ny, nx).

Only level 0 is changed. AFWA diagnostics cover levels 0 through nz-1.
All input arrays must be C contiguous. Erodibility is (3, ny, nx).
Packing keeps WRF REAL arrays in float32 and REAL*8 arrays in float64.
"""
from __future__ import annotations

import numpy as np



def pack_dust_rows(rows):
    """Pack dict keys den_dust, reff_dust, frac_s, ipoint, ch_dust,
    distr_dust, and vis_coefficient. No species identity is inspected.

    vis_coefficient carries the REAL coefficients in AFWA.F:357-361.
    Unused process keys can be omitted: packing is process specific below.
    """
    kinds = {"den_dust": np.float64, "reff_dust": np.float64,
             "frac_s": np.float32, "ipoint": np.int32,
             "ch_dust": np.float32, "distr_dust": np.float64,
             "vis_coefficient": np.float32}
    rows = tuple(rows)
    if not rows:
        raise ValueError("dust requires at least one row")
    return {key: np.asarray([r[key] for r in rows], dtype=kind)
            for key, kind in kinds.items() if all(key in r for r in rows)}


def _arrays(species, emissions, fields, integer=()):
    import cupy as cp
    if not species or len(species) != len(emissions):
        raise ValueError("one emission array is required per species row")
    shape = species[0].shape
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("species must have shape (nz, ny, nx)")
    for a in species:
        if not isinstance(a, cp.ndarray) or a.dtype != cp.float32 or a.shape != shape or not a.flags.c_contiguous:
            raise ValueError("species must be contiguous float32 arrays of equal shape")
    for a in emissions:
        if not isinstance(a, cp.ndarray) or a.dtype != cp.float32 or a.shape != shape[1:] or not a.flags.c_contiguous:
            raise ValueError("emissions must be contiguous float32 (ny, nx)")
    for key, a in fields.items():
        dtype = cp.int32 if key in integer else cp.float32
        if not isinstance(a, cp.ndarray) or a.dtype != dtype or not a.flags.c_contiguous:
            raise ValueError(f"{key} must be a contiguous {dtype} CuPy array")
    pointers = lambda arrays: cp.asarray([a.data.ptr for a in arrays], dtype=cp.uint64)
    return cp, shape, pointers(species), pointers(emissions)


def _params(cp, params, keys, count):
    kinds = {"den_dust": np.float64, "reff_dust": np.float64,
             "frac_s": np.float32, "ipoint": np.int32, "ch_dust": np.float32,
             "distr_dust": np.float64, "vis_coefficient": np.float32}
    out = []
    for key in keys:
        a = np.asarray(params[key])
        if a.dtype != kinds[key] or a.shape != (count,):
            raise ValueError(f"{key} must have WRF dtype {kinds[key]} and shape ({count},)")
        out.append(cp.asarray(a))
    return out


def launch_dust_gocart(species, emissions, params, *, xland, u10, v10,
                       smois, isltyp, erod, rho_phy, dz8w, u_phy, v_phy,
                       dt, g=9.81):
    """Update level 0 mixing ratios and accumulate EDUST in kg/m2.

    Workspace: two row pointer arrays and five small parameter arrays.
    smois is the surface soil layer, (ny, nx). g and dt are WRF REAL.
    """
    from woof.core.kernels import get_kernel
    fields = dict(xland=xland, u10=u10, v10=v10, smois=smois, isltyp=isltyp,
                  erod=erod, rho_phy=rho_phy, dz8w=dz8w, u_phy=u_phy, v_phy=v_phy)
    cp, shape, ptr, eptr = _arrays(species, emissions, fields, ("isltyp",))
    nz, ny, nx = shape
    for key in ("xland", "u10", "v10", "smois", "isltyp"):
        if fields[key].shape != (ny, nx):
            raise ValueError(f"{key} must have shape (ny, nx)")
    if erod.shape != (3, ny, nx):
        raise ValueError("erod must have shape (3, ny, nx)")
    for a in (rho_phy, dz8w, u_phy, v_phy):
        if a.shape != shape:
            raise ValueError("mass level fields must match species shape")
    packed = _params(cp, params, ("den_dust", "reff_dust", "frac_s", "ipoint", "ch_dust"), len(species))
    if np.any((params["ipoint"] < 1) | (params["ipoint"] > 3)):
        raise ValueError("ipoint must be 1, 2 or 3")
    nc = nx * ny
    get_kernel("chem_dust", "chem_dust_gocart")(((nc+127)//128,), (128,),
        (ptr, eptr, np.int32(len(species)), np.int32(nc), *packed,
         xland, u10, v10, smois, isltyp, erod, rho_phy, dz8w, u_phy, v_phy,
         np.float32(dt), np.float32(g)))
    return species, emissions


def launch_dust_afwa(species, emissions, params, *, xland, u10, v10,
                     smois, isltyp, erod, erod_dri, rho_phy, dz8w, snowh,
                     vegfra, lai_vegmask, ust, znt, clay_wrf, sand_wrf,
                     clay_nga, sand_nga, afwa_dustloft, tot_dust, tot_edust,
                     vis_dust, dust_dsr, dust_veg, dust_soils, dust_smois,
                     sf_surface_physics, alpha, gamma, smtune, ustune, dt, g=9.81):
    """All AFWA switches are passed directly, with WRF's default else arms.

    Workspace: two pointer arrays and four row parameter arrays. No shared
    persistent workspace. Diagnostics are updated in place; tot_edust is
    an accumulator even though WRF declares it INTENT(OUT).
    """
    from woof.core.kernels import get_kernel
    fields = {k: v for k, v in locals().items() if hasattr(v, "data") and hasattr(v, "dtype")}
    cp, shape, ptr, eptr = _arrays(species, emissions, fields, ("isltyp",))
    nz, ny, nx = shape
    for key, a in fields.items():
        wanted = (3, ny, nx) if key in ("erod", "erod_dri") else shape if key in ("rho_phy", "dz8w", "tot_dust", "vis_dust") else (ny, nx)
        if a.shape != wanted:
            raise ValueError(f"{key} must have shape {wanted}")
    packed = _params(cp, params, ("den_dust", "reff_dust", "distr_dust", "vis_coefficient"), len(species))
    nc = ny*nx
    args = (ptr, eptr, np.int32(len(species)), np.int32(nc), np.int32(nz), *packed,
            xland, u10, v10, smois, isltyp, erod, erod_dri, rho_phy, dz8w,
            snowh, vegfra, lai_vegmask, ust, znt, clay_wrf, sand_wrf, clay_nga,
            sand_nga, afwa_dustloft, tot_dust, tot_edust, vis_dust,
            *map(np.int32, (dust_dsr, dust_veg, dust_soils, dust_smois, sf_surface_physics)),
            *map(np.float32, (alpha, gamma, smtune, ustune, dt, g)))
    get_kernel("chem_dust", "chem_dust_afwa")(((nc+127)//128,), (128,), args)
    return species, emissions


#: run/SOILPARM.TBL (WRF v4.8.1) DRYSMC, soil classes 1-12: the STAS set Noah
#: reads (phys/module_sf_noahdrv.F SOIL_VEG_GEN_PARM) and the STAS-RUC set
#: RUC reads (phys/module_sf_ruclsm.F:7058, 7332).
UOC_DRYSMC_STAS = (0.010, 0.028, 0.047, 0.084, 0.061, 0.066, 0.069, 0.120,
                   0.103, 0.100, 0.126, 0.138)
UOC_DRYSMC_STAS_RUC = (0.002, 0.035, 0.041, 0.034, 0.034, 0.050, 0.068,
                       0.060, 0.050, 0.070, 0.070, 0.068)
#: module_uoc_dust.F:89's thr, which the driver writes into Noah's DRYSMC for
#: sf_surface_physics 0, 1, 5, 7 and 8 (:196-201).
UOC_DRYSMC_THR = (0.001, 0.003, 0.037, 0.061, 0.072, 0.049, 0.084, 0.110,
                  0.095, 0.126, 0.141, 0.156)
UOC_THR_SURFACES = (0, 1, 5, 7, 8)


def uoc_air_dry_moisture(sf_surface_physics: int) -> np.ndarray:
    """The 12 air-dry soil moistures (wr) qf03 reads, by land scheme.

    module_uoc_dust.F:190-201: RUC (3) copies RUC's table into Noah's
    DRYSMC; Noah (2) keeps the table its LSMINIT read; Noah-MP (4) keeps
    Noah's DRYSMC as it is, and under Noah-MP nothing fills it (WRF v4.8.1
    calls SOIL_VEG_GEN_PARM only from Noah's and Pleim-Xiu's LSMINIT), so
    every wr is 0; 0, 1, 5, 7 and 8 take the driver's own thr.  Any other
    scheme is refused: the driver leaves DRYSMC to whatever that scheme
    set, which WRF does not define.
    """
    sf = int(sf_surface_physics)
    if sf == 2:
        values = UOC_DRYSMC_STAS
    elif sf == 3:
        values = UOC_DRYSMC_STAS_RUC
    elif sf == 4:
        values = (0.0,) * 12
    elif sf in UOC_THR_SURFACES:
        values = UOC_DRYSMC_THR
    else:
        raise ValueError(
            f"dust_opt=4 with sf_surface_physics={sf}: WRF's UoC driver reads "
            "the air-dry soil moisture from Noah's DRYSMC table, which this "
            "land scheme neither fills nor resets")
    return np.asarray(values, dtype=np.float32)


#: dust_schme -> qf03's imod (chem/emissions_driver.F:831-840; any other
#: value takes Shao 2004).
def uoc_imod(dust_schme: int) -> int:
    return int(dust_schme) if int(dust_schme) in (1, 2, 3) else 2


def uoc_psd_table():
    """psd_create's 12 soil textures x 100 sizes, built once on the device."""
    import cupy as cp
    from woof.core.kernels import get_kernel
    table = cp.zeros(2 * 100 + 1 + 6 * 12 * 100, dtype=cp.float64)
    get_kernel("chem_dust_uoc", "chem_dust_uoc_psd")((1,), (32,), (table,))
    # The kernel keeps qf03's fff for the sizes <= 20 um only (idst of them,
    # 40 on this grid): a table that put more there would not fit.
    dd = cp.asnumpy(table[101:201])
    if int(np.count_nonzero(np.cumprod(dd <= 20.0))) > 48:
        raise RuntimeError("psd_create's grid puts more than 48 sizes under 20 um")
    return table


def launch_dust_uoc(species, emissions, *, soilctop, erod, smois, ust,
                    vegfra, isltyp, rho_phy, dz8w, ust_t, rough_cor,
                    smois_cor, set_flags, table, wr, imod, dt, g=9.81):
    """uoc_dust_driver on level 0: five dust rows (p_dust_1..5 in order),
    EDUST accumulated in kg m-2, and the UST_T / ROUGH_COR / SMOIS_COR
    diagnostics with WRF's cell-to-cell carry.

    soilctop is (>=12, ny, nx) top-soil fractions (WRF soil_top_cat); smois
    the surface layer (ny, nx), clipped to 1 for the scheme as WRF does
    (WRF also writes the clip back into the land state; woof leaves the
    land scheme's field alone).  Workspace: set_flags, int32 (ny, nx).
    """
    from woof.core.kernels import get_kernel
    if len(species) != 5:
        raise ValueError("the UoC scheme emits into exactly five dust bins")
    fields = dict(smois=smois, ust=ust, vegfra=vegfra, isltyp=isltyp,
                  rho_phy=rho_phy, dz8w=dz8w, ust_t=ust_t,
                  rough_cor=rough_cor, smois_cor=smois_cor,
                  set_flags=set_flags, soilctop=soilctop, erod=erod)
    cp, shape, ptr, eptr = _arrays(species, emissions, fields,
                                   ("isltyp", "set_flags"))
    nz, ny, nx = shape
    for key in ("smois", "ust", "vegfra", "isltyp", "ust_t", "rough_cor",
                "smois_cor", "set_flags"):
        if fields[key].shape != (ny, nx):
            raise ValueError(f"{key} must have shape (ny, nx)")
    if erod.shape != (3, ny, nx):
        raise ValueError("erod must have shape (3, ny, nx)")
    if soilctop.ndim != 3 or soilctop.shape[0] < 12 or soilctop.shape[1:] != (ny, nx):
        raise ValueError("soilctop must have shape (>=12, ny, nx)")
    for a in (rho_phy, dz8w):
        if a.shape != shape:
            raise ValueError("mass level fields must match species shape")
    if table.dtype != cp.float64 or table.size != 2 * 100 + 1 + 6 * 12 * 100:
        raise ValueError("table must be uoc_psd_table()")
    wr = cp.asarray(np.asarray(wr, dtype=np.float32))
    if wr.shape != (12,):
        raise ValueError("wr must hold 12 air-dry soil moistures")
    if int(imod) not in (1, 2, 3):
        raise ValueError("imod must be 1, 2 or 3 (Shao 2001, 2004, 2011)")
    erodible = (erod[0] + erod[1] + erod[2]) > 0
    if bool(cp.any((smois < 0) & erodible)):
        raise ValueError("negative soil moisture on an erodible cell: WRF's "
                         "h_c stops the run there")
    nc = nx * ny
    top = cp.ascontiguousarray(soilctop[:12])
    blocks = ((nc + 127) // 128,)
    get_kernel("chem_dust_uoc", "chem_dust_uoc")(blocks, (128,), (
        ptr, eptr, np.int32(nc), top, erod, smois, ust, vegfra, isltyp,
        rho_phy, dz8w, ust_t, rough_cor, smois_cor, set_flags, table, wr,
        np.int32(imod), np.float32(dt), np.float32(g)))
    get_kernel("chem_dust_uoc", "chem_dust_uoc_carry")(blocks, (128,), (
        ust_t, rough_cor, smois_cor, set_flags, np.int32(nc)))
    return species, emissions


# ---------------------------------------------------------------------------
# The process (``emission.dust``, DESIGN 3 and 6): the chem driver's view.
# ---------------------------------------------------------------------------

from woof.core.chem_context import ChemAllocation  # noqa: E402
from woof.core.chem_statics import (  # noqa: E402,F401  -- re-exported
    DUST_STATIC_ALLOCATIONS, STATIC_VARIABLES, UOC_SOILCTOP_NAMES,
    attach_dust_statics, static_specs)

KEY = "emission.dust"
LEDGER = "emitted"
#: The kernel translation units step() launches (priced by the preflight).
KERNEL_MODULES = ("chem_dust", "chem_dust_uoc")
#: What both dust schemes read (chem_prep fields and physics fields by their
#: WRF names).  AFWA adds ust, znt, snowh and vegfra, checked at init when
#: dust_opt = 3 selects it.
REQUIRES = ("xland", "u10", "v10", "smois", "isltyp", "rho", "dz8w",
            "u_phy", "v_phy")
AFWA_REQUIRES = ("ust", "znt", "snowh", "vegfra")
#: What the University of Cologne scheme (dust_opt = 4) reads besides the
#: statics (chem/emissions_driver.F:841-846).
UOC_REQUIRES = ("smois", "isltyp", "rho", "dz8w", "ust", "vegfra")

ALLOCATES = (
    ChemAllocation("edust", "rows_2d", output_name="EDUST{n}",
                   units="kg m-2",
                   description="accumulated dust emission, WRF EMIS_DUST "
                               "(chem/module_gocart_dust.F:103-107)"),
    *DUST_STATIC_ALLOCATIONS,
    ChemAllocation("tot_edust", "2d", output_name="TOT_EDUST",
                   units="kg m-2",
                   description="AFWA total accumulated dust emission"),
    ChemAllocation("afwa_dustloft", "2d", restart="rebuild",
                   output_name="AFWA_DUSTLOFT", units="m s-1",
                   description="AFWA dust lofting potential (-99 masked)"),
    # UoC diagnostics (Registry/registry.chem:203-205), rewritten every step
    # (a cell that assigns none takes the previous cell's value of the same
    # step); zero under the other dust schemes.
    ChemAllocation("uoc_ust_t", "2d", restart="rebuild", output_name="UST_T",
                   units="m s-1",
                   description="UoC minimum threshold friction velocity "
                               "(-9999 where nothing is erodible)"),
    ChemAllocation("uoc_rough_cor", "2d", restart="rebuild",
                   output_name="ROUGH_COR", units="1",
                   description="UoC roughness-element threshold correction"),
    ChemAllocation("uoc_smois_cor", "2d", restart="rebuild",
                   output_name="SMOIS_COR", units="1",
                   description="UoC soil-moisture threshold correction"),
)

#: WRF's gravity (share/module_model_constants.F:17, REAL 9.81).
G = 9.81


def rows(table):
    return table.rows_for(KEY)


def row_parameters(row) -> dict:
    """One dust row's WRF bin constants, from its settling and dust_emission
    columns (the same REAL*8 den_dust/reff_dust the settling reads)."""
    if row.settling is None or row.dust_emission is None:
        raise ValueError(f"dust row {row.name!r} needs settling (radius, "
                         "density) and dust_emission columns")
    e = row.dust_emission
    return {"den_dust": row.settling["density_kg_m3"],
            "reff_dust": row.settling["radius_m"],
            "frac_s": e["frac_s"], "ipoint": e["erod_class"],
            "ch_dust": e["ch_dust"], "distr_dust": e["afwa_distr"],
            "vis_coefficient": e["afwa_vis_coefficient"]}


def _cache(ctx):
    chem = ctx.state.chem
    cache = getattr(chem, "gocart_dust_cache", None)
    if cache is None:
        rs = rows(ctx.table)
        cache = chem.gocart_dust_cache = {
            "rows": rs,
            "params": pack_dust_rows([row_parameters(r) for r in rs])}
    return cache


def init(ctx):
    option = int(getattr(ctx.cfg, "dust_opt", 0))
    if option == 0:
        return
    if option == 4:
        _init_uoc(ctx)
        return
    needed = REQUIRES + (AFWA_REQUIRES if option == 3 else ())
    missing = [name for name in needed if not ctx.has(name)]
    if missing:
        raise ValueError(
            f"dust_opt={option} reads {missing}, which this run's schemes "
            "do not produce: the emission threshold would read garbage "
            "(dust needs a land surface scheme's smois and the surface "
            "layer's u10/v10, ust and znt)")
    import cupy as cp
    ready = ctx.diag["dust_statics_ready"]
    if not bool(cp.any(ready > 0)):
        raise ValueError(
            "the dust statics (EROD, CLAYFRAC, SANDFRAC) were never sampled "
            "onto this domain: without them no cell is erodible and the "
            "dust rows would emit nothing.  Stage them with woof fetch-geog "
            "--datasets chem-dust and prepare the case again")
    _cache(ctx)


def _init_uoc(ctx):
    missing = [name for name in UOC_REQUIRES if not ctx.has(name)]
    if missing:
        raise ValueError(
            f"dust_opt=4 reads {missing}, which this run's schemes do not "
            "produce: the UoC threshold would read garbage (it needs a land "
            "surface scheme's smois and vegfra and the surface layer's ust)")
    uoc_air_dry_moisture(int(getattr(ctx.cfg, "sf_surface_physics", 0)))
    if len(rows(ctx.table)) != 5:
        raise ValueError(
            "dust_opt=4 emits into WRF's five GOCART dust bins (p_dust_1..5); "
            f"this selection has {len(rows(ctx.table))} dust rows")
    import cupy as cp
    if not bool(cp.any(ctx.diag["dust_statics_ready"] > 0)):
        raise ValueError(
            "the dust statics (EROD) were never sampled onto this domain: "
            "without them no cell is erodible.  Stage them with woof "
            "fetch-geog --datasets chem-dust and prepare the case again")
    top = sum(float(cp.sum(ctx.diag[name])) for name in UOC_SOILCTOP_NAMES)
    if not top > 0.0:
        raise ValueError(
            "dust_opt=4 reads the top-soil texture fractions (SOILCTOP, "
            "categories 1-12), which were never written onto this domain "
            "(a state prepared before dust_opt = 4 existed carries none): "
            "prepare the case again")
    _cache(ctx)


def _step_uoc(ctx, dt, cache):
    import cupy as cp
    rs = cache["rows"]
    if "uoc_table" not in cache:
        cache["uoc_table"] = uoc_psd_table()
        cache["erod"] = cp.ascontiguousarray(cp.stack(
            [ctx.diag[f"dust_erod_{k}"] for k in (1, 2, 3)]))
        cache["soilctop"] = cp.ascontiguousarray(cp.stack(
            [ctx.diag[name] for name in UOC_SOILCTOP_NAMES]))
        cache["isltyp"] = cp.ascontiguousarray(
            ctx.met("isltyp").astype(cp.int32))
        cache["uoc_flags"] = cp.zeros(cache["isltyp"].shape, cp.int32)
        cache["uoc_wr"] = uoc_air_dry_moisture(
            int(getattr(ctx.cfg, "sf_surface_physics", 0)))
    smois = ctx.met("smois")
    smois0 = cp.ascontiguousarray(smois[0] if smois.ndim == 3 else smois)
    edust = ctx.diag["edust"]
    launch_dust_uoc(
        [ctx.field(r) for r in rs], [edust[i] for i in range(len(rs))],
        soilctop=cache["soilctop"], erod=cache["erod"], smois=smois0,
        ust=cp.ascontiguousarray(ctx.met("ust")),
        vegfra=cp.ascontiguousarray(ctx.met("vegfra")),
        isltyp=cache["isltyp"], rho_phy=ctx.met("rho"),
        dz8w=ctx.met("dz8w"), ust_t=ctx.diag["uoc_ust_t"],
        rough_cor=ctx.diag["uoc_rough_cor"],
        smois_cor=ctx.diag["uoc_smois_cor"], set_flags=cache["uoc_flags"],
        table=cache["uoc_table"], wr=cache["uoc_wr"],
        imod=uoc_imod(int(getattr(ctx.cfg, "dust_schme", 2))),
        dt=float(dt), g=G)


def step(ctx, dt, ktau):
    option = int(getattr(ctx.cfg, "dust_opt", 0))
    if option == 0:
        return
    import cupy as cp

    cache = _cache(ctx)
    if option == 4:
        _step_uoc(ctx, dt, cache)
        return
    rs = cache["rows"]
    species = [ctx.field(r) for r in rs]
    edust = ctx.diag["edust"]
    emissions = [edust[i] for i in range(len(rs))]
    if "erod" not in cache:
        cache["erod"] = cp.ascontiguousarray(cp.stack(
            [ctx.diag[f"dust_erod_{k}"] for k in (1, 2, 3)]))
        cache["isltyp"] = cp.ascontiguousarray(
            ctx.met("isltyp").astype(cp.int32))
    smois = ctx.met("smois")
    smois0 = cp.ascontiguousarray(smois[0] if smois.ndim == 3 else smois)
    common = dict(xland=ctx.met("xland"), u10=ctx.met("u10"),
                  v10=ctx.met("v10"), smois=smois0,
                  isltyp=cache["isltyp"], erod=cache["erod"],
                  rho_phy=ctx.met("rho"), dz8w=ctx.met("dz8w"),
                  dt=float(dt), g=G)
    if option == 1:
        launch_dust_gocart(species, emissions, cache["params"],
                           u_phy=ctx.met("u_phy"), v_phy=ctx.met("v_phy"),
                           **common)
        return
    if option != 3:
        raise ValueError(f"dust_opt={option} is not transcribed")
    cfg = ctx.cfg
    if "zeros2" not in cache:
        ny, nx = common["xland"].shape
        cache["zeros2"] = cp.zeros((ny, nx), cp.float32)
        # AFWA's DRI and NGA fields are optional WRF inputs ArWen does not
        # carry; their negative sentinel takes WRF's own fallback to EROD and
        # to the WRF clay/sand fractions (module_gocart_dust_afwa.F).
        cache["neg3"] = cp.full((3, ny, nx), -1.0, cp.float32)
        cache["neg2"] = cp.full((ny, nx), -1.0, cp.float32)
        cache["tot_dust"] = cp.zeros_like(common["rho_phy"])
        cache["vis_dust"] = cp.zeros_like(common["rho_phy"])
    launch_dust_afwa(
        species, emissions, cache["params"],
        erod_dri=cache["neg3"], snowh=ctx.met("snowh"),
        vegfra=ctx.met("vegfra"), lai_vegmask=cache["zeros2"],
        ust=ctx.met("ust"), znt=ctx.met("znt"),
        clay_wrf=ctx.diag["dust_clayfrac"], sand_wrf=ctx.diag["dust_sandfrac"],
        clay_nga=cache["neg2"], sand_nga=cache["neg2"],
        afwa_dustloft=ctx.diag["afwa_dustloft"], tot_dust=cache["tot_dust"],
        tot_edust=ctx.diag["tot_edust"], vis_dust=cache["vis_dust"],
        dust_dsr=0, dust_veg=0, dust_soils=0, dust_smois=0,
        sf_surface_physics=int(getattr(cfg, "sf_surface_physics", 2)),
        alpha=float(cfg.dust_alpha), gamma=float(cfg.dust_gamma),
        smtune=float(cfg.dust_smtune), ustune=float(cfg.dust_ustune),
        **common)
