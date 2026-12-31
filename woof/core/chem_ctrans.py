"""WRF-Chem's subgrid convective transport of the chem species
(``chem_conv_tr = 1``, grelldrvct; process ``convection.grell``).

What WRF does (WRF 4.8.1):

* chem_driver (chem/chem_driver.F:1149-1172) calls ``grelldrvct``
  (chem/module_ctrans_grell.F) on every step, after dry deposition and
  vertical mixing (and the settling inside dry_dep_driver) and before the gas
  and aerosol chemistry, when ``cu_physics > 0`` and ``chem_conv_tr > 0``,
  except under Grell-Freitas (cu_physics = 3, which moves the chem species
  inside its own cumulus driver) and KF-CuP (10, chem_cup_driver).
* grelldrvct re-diagnoses one Grell-Devenyi deep cloud per column from the
  chem step's met (CUP_ct, the phys/module_cu_gd.F cloud routines) and
  closes it on the cumulus scheme's rain: ``pret = RAINCV_B/dt``.
* chemics_init stops a chem run with chem_conv_tr = 1 and cu_diag = 0
  ("chem_conv_tr=1 requires cu_diag=1", chem/chemics_init.F:406-409), and
  check_a_mundo forces cu_diag = 1 for the Grell schemes 3, 5, 10 and 93 and
  0 for every other scheme (share/module_check_a_mundo.F:2290-2300).  With
  3 and 10 excluded from the call, grelldrvct runs in WRF only under Grell
  3D (5) and Grell-Devenyi (93), where RAINCV_B is convtrans_prep's
  convtrans_avglen_m-averaged rain (dyn_em/module_convtrans_prep.F, the
  physics driver's ``raincv_b``: woof.core.g3.run_g3_diag).
* every species of the package's chem array (nv = 2..num_chem) goes up the
  updraft and down the downdraft (cup_up_tracer, cup_dd_tracer), and the
  column's tendency (cup_dellabot_tr, cup_dellas_tr), limited by neg_check_ct
  to the column's own range, updates chem.  With ``conv_tr_wetscav = 1``
  (the Registry default) the updraft also rains out a fraction of each
  species: Henry's-law partitioning (aq_frac) for the soluble gases WRF
  lists, fixed fractions for the aerosols.  ``conv_tr_aqchem = 1`` (also the
  default) adds CMAQ aqueous chemistry in the updraft for the SORGAM
  packages (AQCHEM).

This port runs the deep cloud with ``ishallow = 0``, ``conv_tr_wetscav`` 0
or 1, and ``conv_tr_aqchem`` 1 only where WRF reads it for nothing (the
non-SORGAM packages); kernels/chem_ctrans_grell.cu does the arithmetic and
tests/test_chem_ctrans_wrf481_parity.py grades it word for word against
the compiled Fortran.  The wet-deposition diagnostics grelldrvct
accumulates (wd_so4_cu and the others) and cu_co_ten are diagnostics, not
chem, and are not produced.

What the chem law refuses (:func:`refusal_reason`), each by name:

* cu_physics 3 (GF's in-scheme chem transport) and 10 (KF-CuP's
  chem_cup_driver): not ported;
* every other scheme but 5 and 93: WRF stops the run (cu_diag = 0);
* Grell 3D with cu_diag = 0 (WRF forces 1; the physics driver writes
  raincv_b only with it);
* ``conv_tr_aqchem = 1`` on a SORGAM set: AQCHEM in the updraft is not
  ported (set it to 0);
* a selection with no WRF package (smoke, gocart_primary, ...): grelldrvct
  acts on a package's chem array, and these sets have none.
"""
from __future__ import annotations

import numpy as np

#: The process key (woof.chem_table.CHEM_PROCESS_MODULES).
KEY = "convection.grell"
#: The net column change is wet removal; the rest is redistribution.
LEDGER = "scavenged"
KERNEL_MODULES = ("chem_ctrans_grell",)
REQUIRES = ("t_phy", "p_phy", "qv", "u_phy", "v_phy", "z_at_w")
ALLOCATES = ()

#: cu_physics values whose WRF chem transport is not grelldrvct, or whose
#: closure rain is a time average, and why.
CU_REFUSED = {
    3: ("Grell-Freitas moves the chem species inside its own cumulus driver "
        "(module_cumulus_driver.F's GFLSCHEME call with chem3d), and that "
        "transport is not ported"),
    10: ("KF-CuP transports the chem species in chem_cup_driver, which is "
         "not ported"),
}
#: The schemes WRF runs grelldrvct under (cu_diag = 1, not 3 or 10).
CU_CARRIED = frozenset({5, 93})

#: The chem arrays of the WRF packages WOOF's sets carry, in package order
#: (Registry/registry.chem:3944, 3945, 4037, 4046, WRF 4.8.1), and each
#: package's last gas, get_last_gas (share/module_chem_share.F): p_ho2,
#: p_ho2, p_msa, 0.
_RADM2 = ("so2 sulf no2 no o3 hno3 h2o2 ald hcho op1 op2 paa ora1 ora2 nh3 "
          "n2o5 no3 pan hc3 hc5 hc8 eth co ol2 olt oli tol xyl aco3 tpan hono "
          "hno4 ket gly mgly dcb onit csl iso hcl ho ho2").split()
_SORGAM = ("so4aj so4ai nh4aj nh4ai no3aj no3ai naaj naai claj clai orgaro1j "
           "orgaro1i orgaro2j orgaro2i orgalk1j orgalk1i orgole1j orgole1i "
           "orgba1j orgba1i orgba2j orgba2i orgba3j orgba3i orgba4j orgba4i "
           "orgpaj orgpai ecj eci p25j p25i antha seas soila nu0 ac0 "
           "corn").split()
PACKAGES = {
    1: ("RADM2", tuple(_RADM2), "ho2"),
    2: ("RADM2SORG", tuple(_RADM2 + _SORGAM), "ho2"),
    300: ("GOCART_SIMPLE", tuple("so2 sulf dms msa p25 bc1 bc2 oc1 oc2 dust_1 "
                                 "dust_2 dust_3 dust_4 dust_5 seas_1 seas_2 "
                                 "seas_3 seas_4 p10".split()), "msa"),
    401: ("DUST", ("dust_1", "dust_2", "dust_3", "dust_4", "dust_5"), None),
}
#: SORGAM packages, where conv_tr_aqchem = 1 runs AQCHEM in the updraft
#: (cup_up_tracer's first branch).
AQCHEM_CHEM_OPT = frozenset({2})

#: cup_up_tracer's Henry's-law gases for the non-MOZART packages
#: (module_ctrans_grell.F:2040-2071): name -> (Kh_298 M/atm, dH/R K), the
#: literals as WRF writes them.
AQ_FRAC = {
    "h2o2": ("8.33e+04", "7379."), "hno3": ("2.6e+06", "8700."),
    "hcho": ("6.30e+03", "6425."), "ch3ooh": ("3.11e+02", "5241."),
    "c3h6ooh": ("2.20e+02", "5653."), "paa": ("8.37e+02", "5308."),
    "hno4": ("1.2e+04", "6900."), "onit": ("1.00e+03", "6000."),
    "mvk": ("1.7e-03", "0."), "macr": ("1.70e-03", "0."),
    "etooh": ("3.36e+02", "5995."), "prooh": ("3.36e+02", "5995."),
    "acetp": ("3.36e+02", "5995."), "mgly": ("3.71e+03", "7541."),
    "mvkooh": ("2.6e+06", "8700."), "onitr": ("7.51e+03", "6485."),
    "isooh": ("2.6e+06", "8700."), "ch3oh": ("2.20e+02", "4934."),
    "c2h5oh": ("2.00e+02", "6500."), "glyald": ("4.14e+04", "4630."),
    "hydrald": ("7.00e+01", "6000."), "ald": ("1.14e+01", "6267."),
    "isopn": ("1.00e+01", "0."), "alkooh": ("3.11e+02", "5241."),
    "mekooh": ("3.11e+02", "5241."), "tolooh": ("3.11e+02", "5241."),
    "terpooh": ("3.11e+02", "5241."), "nh3": ("7.40e+01", "3400."),
    "xooh": ("90.5", "5607."), "ch3cooh": ("4.1e3", "6300."),
    "so2": ("1.2", "3100."), "sulf": ("1e+11", "0."),
}

#: Workspace slots per column (kernels/chem_ctrans_grell.cu CT_NSLOT).
NSLOT = 40
BLOCK = 64


def _wrf_package(table, cfg):
    """The single WRF package of the selection, or None."""
    from woof.chem_table import catalog, chem_names

    sets = catalog().sets
    opts = {getattr(sets.get(name), "wrf_chem_opt", None)
            for name in chem_names(cfg.chem_sets, "chem_sets")}
    if len(opts) != 1:
        return None
    opt = next(iter(opts))
    return opt if opt in PACKAGES else None


def _selects_wrf_chem_opt(cfg) -> bool:
    """Some selected set is a WRF-Chem package (WRF's chem_opt /= 0)."""
    from woof.chem_table import catalog, chem_names

    sets = catalog().sets
    return any(getattr(sets.get(name), "wrf_chem_opt", None) is not None
               for name in chem_names(cfg.chem_sets, "chem_sets"))


def active(cfg) -> bool:
    """grelldrvct runs (chem_driver.F:1149): chem_conv_tr > 0 under a
    cumulus scheme."""
    return (int(getattr(cfg, "chem_conv_tr", 0) or 0) > 0
            and int(getattr(cfg, "cu_physics", 0) or 0) > 0)


def serves(cfg, table) -> bool:
    """This port runs the transport: WRF-Chem runs grelldrvct for this
    scheme and package, and nothing it needs is missing.  Any other cumulus
    scheme's transport is woof.core.chem_convective's."""
    return active(cfg) and refusal_reason(cfg, table) is None


def refusal_at_door(cfg, table) -> str | None:
    """:func:`refusal_reason` as a configuration meets it.  A run that
    promises WRF's words has no transport where WRF has none; any other run
    has woof.core.chem_convective there, so only a value WRF has not, or a
    WRF-Chem package with no cumulus scheme, is refused."""
    from woof.correct_mode import matched_text

    if matched_text() or not active(cfg):
        return refusal_reason(cfg, table)
    return switch_refusal(cfg)


def switch_refusal(cfg) -> str | None:
    """A chem_conv_tr switch outside WRF's 0 and 1, or None."""
    for name in ("chem_conv_tr", "conv_tr_wetscav", "conv_tr_aqchem"):
        value = getattr(cfg, name, 0)
        if value not in (0, 1):
            return (f"{name}={value!r}: WRF's switch is 0 or 1 "
                    "(Registry/registry.chem:3831-3833)")
    return None


def refusal_reason(cfg, table) -> str | None:
    """Why grelldrvct's port does not run on this config, or None."""
    why = switch_refusal(cfg)
    if why:
        return why
    if (int(getattr(cfg, "chem_conv_tr", 0) or 0) == 1
            and int(getattr(cfg, "cu_physics", 0) or 0) == 0
            and _selects_wrf_chem_opt(cfg)):
        # chemics_init.F:406-409 stops every chem_opt /= 0 run with
        # chem_conv_tr = 1 and cu_diag = 0, and check_a_mundo gives cu_diag = 0
        # to cu_physics = 0 as to every non-Grell scheme.  WRF's default for
        # chem_conv_tr is 1, so a WRF-Chem run with no cumulus scheme stops in
        # WRF unless the namelist sets chem_conv_tr = 0.  The sets with no
        # WRF chem_opt (smoke, tracers, CAMS) are not a WRF-Chem run: WRF's
        # check reads chem_opt, so they keep the silent no-op.
        return ("chem_conv_tr=1 with cu_physics=0: WRF-Chem 4.8.1 stops this "
                "run ('chem_conv_tr=1 requires cu_diag=1', "
                "chem/chemics_init.F:406), because check_a_mundo sets "
                "cu_diag = 0 when no Grell cumulus scheme runs.  Set "
                "chem_conv_tr = 0 (WRF's way to run chemistry with no cumulus "
                "scheme), or choose Grell 3D (5) or Grell-Devenyi (93)")
    if not active(cfg):
        return None
    cu = int(cfg.cu_physics)
    head = (f"chem_conv_tr=1 with cu_physics={cu}: WRF-Chem moves the chem "
            "species with the cumulus scheme's subgrid convection")
    if cu in CU_REFUSED:
        return (f"{head}, and {CU_REFUSED[cu]}.  Set chem_conv_tr = 0 to run "
                "without it")
    if cu not in CU_CARRIED:
        return (f"chem_conv_tr=1 with cu_physics={cu}: WRF-Chem 4.8.1 stops "
                "this run ('chem_conv_tr=1 requires cu_diag=1', "
                "chem/chemics_init.F:406), because check_a_mundo sets "
                "cu_diag = 0 for every scheme but the Grell ones; its "
                "convective transport (grelldrvct) runs under Grell 3D (5) and "
                "Grell-Devenyi (93) only.  Set chem_conv_tr = 0, WRF's way to "
                "run chemistry under this scheme")
    if cu == 5 and not (int(getattr(cfg, "cu_diag", 0) or 0) == 1
                        or bool(getattr(cfg, "cu_rad_feedback", False))):
        return (f"{head} (grelldrvct), which closes on convtrans_prep's "
                "time-averaged rain RAINCV_B; WRF forces cu_diag = 1 for Grell "
                "3D (module_check_a_mundo.F:2290-2300), and with cu_diag = 0 "
                "this run averages none.  Set cu_diag = 1")
    if int(getattr(cfg, "ishallow", 0) or 0) != 0:
        return (f"{head}; with ishallow = 1 grelldrvct also runs the shallow "
                "cloud on Grell 3D's k22/kbcon/ktop/xmb_shallow, which is not "
                "ported.  Set ishallow = 0 or chem_conv_tr = 0")
    opt = _wrf_package(table, cfg)
    if opt is None:
        return (f"{head} (grelldrvct) on the chem array of a WRF-Chem package, "
                f"and chem_sets {cfg.chem_sets!r} is not one package "
                "(radm2, radm2sorg, gocart_simple or dust), so there is no "
                "WRF transport to port.  Set chem_conv_tr = 0")
    if int(getattr(cfg, "conv_tr_aqchem", 1)) == 1 and opt in AQCHEM_CHEM_OPT:
        return (f"{head}; for {PACKAGES[opt][0]} conv_tr_aqchem = 1 (the WRF "
                "default) also runs CMAQ's aqueous chemistry (AQCHEM, "
                "module_ctrans_aqchem) in every updraft level, which is not "
                "ported.  Set conv_tr_aqchem = 0 to run the transport and its "
                "wet scavenging without it")
    rows = {row.name for row in table.rows_for(KEY)}
    transported = {row.name for row in table.transported}
    missing = sorted(transported - rows)
    if missing:
        return (f"{head}, which acts on every species of the package's chem "
                f"array, and the rows {missing} do not name {KEY}")
    return None


def aq_table(rows, chem_opt: int):
    """(mode int32, params float32 (n, 2)) for the rows: cup_up_tracer's
    aq_gas_ratio rule (module_ctrans_grell.F:2038-2085), its overrides applied
    in WRF's order."""
    _, species, last_gas = PACKAGES[chem_opt]
    index = {name: i + 2 for i, name in enumerate(species)}
    numgas = index[last_gas] if last_gas else 0
    mode = np.zeros(len(rows), dtype=np.int32)
    params = np.zeros((len(rows), 2), dtype=np.float32)
    for r, row in enumerate(rows):
        name = row.name
        if name not in index:
            raise ValueError(f"row {name!r} is not a species of WRF's "
                             f"{PACKAGES[chem_opt][0]} chem array")
        m, a, b = 0, np.float32(0.0), np.float32(0.0)
        if name in AQ_FRAC:
            m = 1
            a, b = (np.float32(v) for v in AQ_FRAC[name])
        if index[name] > numgas:
            m, a = 0, np.float32(0.5)
        if name in ("so4aj", "nh4aj", "no3aj"):
            m, a = 0, np.float32(1.0)
        if name in ("bc1", "oc1", "dms"):
            m, a = 0, np.float32(0.0)
        if name in ("sulf", "seas_1", "seas_2", "seas_3", "seas_4"):
            m, a = 0, np.float32(1.0)
        if name in ("bc2", "oc2"):
            m, a = 0, np.float32(0.8)
        mode[r] = m
        params[r] = (a, b if m == 1 else np.float32(0.0))
    return mode, params


#: module_model_constants (share/module_model_constants.F:17-55): XLV, CP
#: (7*r_d/2), G, r_v, as chem_driver hands them.
XLV = np.float32(2.5e6)
CP = np.float32(np.float32(7.0) * np.float32(287.0) / np.float32(2.0))
G = np.float32(9.81)
RV = np.float32(461.6)


def launch_ctrans(rows, *, t_phy, p_phy, qv, u_phy, v_phy, z1, raincv, dt,
                  wetscav: int, aq_mode, aq_params, tile: int = 4096):
    """One grelldrvct call, in place on ``rows`` (float32 (nz, ny, nx)).

    t_phy, p_phy (Pa), qv, u_phy, v_phy: float32 (nz, ny, nx).  z1: the
    surface z_at_w, float32 (ny, nx).  raincv: the step's cumulus rain, mm,
    float32 (ny, nx).
    """
    import cupy as cp
    from woof.core.kernels import load_module

    nz, ny, nx = t_phy.shape
    ncol = ny * nx
    for name, a in (("t_phy", t_phy), ("p_phy", p_phy), ("qv", qv),
                    ("u_phy", u_phy), ("v_phy", v_phy), *(
                        (f"row {i}", r) for i, r in enumerate(rows))):
        if a.dtype != cp.float32 or a.shape != (nz, ny, nx) \
                or not a.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous float32 {(nz, ny, nx)}")
    for name, a in (("z1", z1), ("raincv", raincv)):
        if a.dtype != cp.float32 or a.shape != (ny, nx) or not a.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous float32 {(ny, nx)}")
    if not rows:
        return
    ptrs = cp.asarray(np.array([a.data.ptr for a in rows], dtype=np.uint64))
    mode = cp.asarray(np.ascontiguousarray(aq_mode, dtype=np.int32))
    params = cp.asarray(np.ascontiguousarray(aq_params, dtype=np.float32))
    err = cp.zeros(1, dtype=cp.int32)
    tile = max(1, min(int(tile), ncol))
    blocks = (tile + BLOCK - 1) // BLOCK
    ws = cp.empty(blocks * BLOCK * NSLOT * (nz + 2), dtype=cp.float32)
    fn = load_module("chem_ctrans_grell").get_function("chem_ctrans_grell")
    for lo in range(0, ncol, tile):
        n = min(tile, ncol - lo)
        fn(((n + BLOCK - 1) // BLOCK,), (BLOCK,),
           (ptrs, mode, params, t_phy, p_phy, qv, u_phy, v_phy, z1, raincv,
            ws, err, np.int32(len(rows)), np.int32(wetscav), np.float32(dt),
            XLV, CP, G, RV, np.int64(lo), np.int32(n), np.int32(ncol),
            np.int32(nz)))
    if int(err.get()[0]):
        raise RuntimeError(
            "convective chem transport: cup_dellas_tr's mass budget "
            "|totmas| > 1e-6 in some column (WRF stops with 'cup_dellas_tr: "
            "TOTMAS > CRITICAL VALUE')")


# ---------------------------------------------------------------------------
# The process (``convection.grell``): the chem driver's view.
# ---------------------------------------------------------------------------


def rows(table):
    return table.rows_for(KEY)


def refusal(cfg):
    """The chem law's per-process hook (woof.config.validate_chem_config)."""
    from woof.chem_table import load

    table = load(cfg)
    return None if table is None else refusal_at_door(cfg, table)


def _raincv(ctx):
    """RAINCV_B: the physics driver's convtrans_prep average (woof.core.g3
    run_g3_diag, after G3 and Grell-Devenyi), on both routes."""
    return ctx.physics_fields.get("raincv_b")


def init(ctx):
    if not active(ctx.cfg):
        return
    reason = refusal_reason(ctx.cfg, ctx.table)
    if reason:
        raise ValueError(reason)
    if _raincv(ctx) is None:
        raise ValueError(
            "chem_conv_tr = 1: the cumulus scheme publishes no time-averaged "
            "convective rain (RAINCV_B, convtrans_prep's raincv_b), which "
            "grelldrvct closes on")


def _contiguous(value):
    import cupy as cp
    return cp.ascontiguousarray(value, dtype=cp.float32)


def step(ctx, dt, ktau):
    if not active(ctx.cfg):
        return
    chem = ctx.state.chem
    cache = getattr(chem, "ctrans_aq", None)
    acted = rows(ctx.table)
    if cache is None:
        opt = _wrf_package(ctx.table, ctx.cfg)
        cache = chem.ctrans_aq = aq_table(acted, opt)
    z_at_w = ctx.met("z_at_w")
    launch_ctrans([ctx.field(row) for row in acted],
                  t_phy=_contiguous(ctx.met("t_phy")),
                  p_phy=_contiguous(ctx.met("p_phy")),
                  qv=_contiguous(ctx.met("qv")),
                  u_phy=_contiguous(ctx.met("u_phy")),
                  v_phy=_contiguous(ctx.met("v_phy")),
                  z1=_contiguous(z_at_w[0]),
                  raincv=_contiguous(_raincv(ctx)),
                  dt=float(dt), wetscav=int(ctx.cfg.conv_tr_wetscav),
                  aq_mode=cache[0], aq_params=cache[1])
