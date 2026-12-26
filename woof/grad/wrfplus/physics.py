"""WRFPLUS's simplified physics in a step (4D-Var L0): the TL/AD of the
physics WRFDA's TL and adjoint models run (da_tl_model.inc,
da_ad_model.inc) around :mod:`mkessler`, :mod:`sfcdrag` and :mod:`ducu`.

WRFDA runs its TL and AD models with the forecast's physics swapped for
WRFPLUS's simplified set (``da_tl_model.inc`` before ``wrf_run_tl``):
``mp_physics`` other than 0, 98 and 99 becomes ``mp_physics_ad`` (99, the
modified Kessler), ``bl_pbl_physics > 0`` becomes 98 (surface drag),
``cu_physics > 0`` becomes 98 (DUCU) with ``cudt = 0`` (every step),
radiation and the surface layer are switched off, and ``mp_zero_out``
stays.  :func:`wrfplus_physics` makes that swap on a RunConfig; the step
(:mod:`woof.grad.wrfplus.model`) runs two composites of it:

- :func:`start_tl` / :func:`start_ad`, rk_step 1's physics
  (first_rk_step_part1/part2): g_phy_prep's columns (``th_phy``,
  ``t_phy``, ``pi_phy``, ``rho``, the mass-point winds, ``z``, ``dz8w``
  and the hydrostatic ``p_hyd``), the PBL driver's surface drag
  (``rublten``, ``rvblten``; ``rthblten`` and ``rqvblten`` stay zero),
  the cumulus driver's DUCU (``rthcuten``, ``rqvcuten``), calculate_phy_tend
  (each tendency times ``mut``) and update_phy_ten's adds into the held
  rows (WRF's ``ru_tendf``, ``rv_tendf``, ``t_tendf`` and qv's
  ``moist_tend``: woof's smag_ru, smag_rv, smag_rth and smag_rqv), from
  the time-t state;
- :func:`mp_tl` / :func:`mp_ad`, the microphysics after the RK loop
  (solve_em_tl.F's post-RK block): g_moist_physics_prep_em, G_MKESSLER,
  the zero-outs (``mp_zero_out``: zero_outb on the domain's edge rows and
  columns, then zero_outa on the driver's columns) and
  g_moist_physics_finish_em (``t_2 += mpten``, clipped at
  ``mp_tend_lim dt``; ``h_diabatic = mpten/dt``).

Each composite records on one :class:`~woof.grad.wrfplus._lintape.Tape`,
the routines through their ``_record`` with the composite's variables, so
its adjoint is its TL's transpose.  Arrays are woof's (k, j, i) step dict:
``p_pert`` is WRF's ``grid%p``, ``alt`` WRF's ``alt``, ``thp`` WRF's
``t_2`` (theta - 300) and the time-t copies ``u0`` .. ``qr0`` what rk_step
1 reads.  The columns are a specified domain's (the update ranges are
update_phy_ten's ``specified`` ones).

An ice scheme's other species (``PhysicsSpec.species``: qi, qs, qg under
Thompson, WRFPLUS's g_moist for that ``mp_physics``) enter g_phy_prep's
``qtot`` and the zero-outs' n_moist loops; the modified Kessler reads and
writes qv, qc and qr only.  ``zadvect_implicit`` is off in the swapped
view: wrftladj has no IEVA, and its G_/A_W_DAMP measure the excess from
``w_beta`` (so ``w_crit_cfl`` is 1 there).

Kept as WRFPLUS has them (findings for the report, not fixed here):

- g_phy_prep's ``p_hyd_w`` integrates ``(1 + qtot) mut dnw`` down from
  ``p_top`` with no ``c1h``/``c2h`` (module_big_step_utilities_em_tl.F,
  G_PHY_PREP's last loops): the pre-hybrid column; equal to WRF's only
  at ``hybrid_opt = 0``.
- g_moist_physics_prep_em zeroes the whole ``g_h_diabatic`` array before
  filling the driver's columns, so outside them the step's
  ``h_diabatic`` tangent is zero while its base keeps its value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from woof.core.constants import G, P0, RCP, T0

from . import ducu as _cu
from . import mkessler as _mk
from . import sfcdrag as _sd
from . import _fused, _tapegraph
from ._lintape import Tape, join

#: The start composite's inputs (time-t copies, the step-start diagnosis),
#: its passive arrays and the held rows it adds into.
START_ACTIVE = ("u0", "v0", "thp0", "php0", "qv0", "qc0", "qr0", "mup0", "p_pert", "alt")
#: The species the composites read (mkessler's three) and the rest of a
#: scheme's moist species (PhysicsSpec.species): phy_prep's qtot and the
#: zero-outs loop over every one (n_moist).
MK_SPECIES = ("qv", "qc", "qr")
START_PASSIVE = ("pb", "phb", "mub2d", "dnw", "xland", "ht")
START_HELD = ("smag_ru", "smag_rv", "smag_rth", "smag_rqv")
#: The microphysics composite's inputs, passive arrays and outputs.
MP_ACTIVE = ("thp", "al", "p_pert", "qv", "qc", "qr")
MP_PASSIVE = ("alb", "pb", "php", "phb", "h_diabatic")
MP_WRITTEN = ("thp", "qv", "qc", "qr", "h_diabatic")


@dataclass(frozen=True)
class PhysicsSpec:
    """The simplified physics of a step: ``mp`` (modified Kessler, None if
    off) with ``zero_out``, ``zero_thresh`` and ``tend_lim`` (the namelist's
    ``mp_zero_out``, ``mp_zero_out_thresh`` and ``mp_tend_lim``) and the
    step's ``dt``; ``sd`` (surface drag) and ``cu`` (DUCU), None if off;
    ``p_top`` for phy_prep's ``p_hyd_w``."""
    nz: int
    ny: int
    nx: int
    dt: float
    p_top: float
    mp: object = None
    sd: object = None
    cu: object = None
    zero_out: int = 0
    zero_thresh: float = 1.0e-8
    tend_lim: float = 10.0
    #: every moist species the step carries (WRFPLUS's g_moist: qv, qc, qr
    #: and, under an ice scheme, qi, qs, qg ...)
    species: tuple = MK_SPECIES

    @property
    def start(self) -> bool:
        return self.sd is not None or self.cu is not None


@dataclass(frozen=True)
class Selection:
    """Which simplified schemes WRFDA's swap leaves on."""
    mp: bool
    bl: bool
    cu: bool


class _Swapped:
    """A read-only view of a RunConfig with some fields replaced."""

    def __init__(self, cfg, **over):
        self._cfg, self._over = cfg, over

    def __getattr__(self, name):
        over = self.__dict__["_over"]
        return over[name] if name in over else getattr(self.__dict__["_cfg"], name)


def wrfplus_physics(cfg):
    """WRFDA's TL/AD physics swap on ``cfg`` (module docstring): returns
    the dycore's view of ``cfg`` (the physics the composites take off it:
    microphysics, radiation, the surface layer and land surface, PBL and
    cumulus all 0) and the :class:`Selection`.  Raises NotImplementedError
    for what the swap leaves on that no composite covers."""
    mp, bl, cu = int(cfg.mp_physics), int(cfg.bl_pbl_physics), int(cfg.cu_physics)
    bad = {
        "mp_physics 98 (WRFPLUS's large-scale condensation)": mp == 98,
        "mp_zero_out outside 0-2": mp != 0 and int(cfg.mp_zero_out) not in (0, 1, 2),
        "mp_zero_out_all (the scalar and tracer zero-outs)":
            mp != 0 and int(cfg.mp_zero_out) > 0 and bool(getattr(cfg, "mp_zero_out_all", 0)),
        "no_mp_heating": mp != 0 and bool(getattr(cfg, "no_mp_heating", 0)),
        # the PBL driver's gravity-wave drag (g_pbl_driver after the drag)
        "gwd_opt with the surface drag": bl > 0 and bool(getattr(cfg, "gwd_opt", 0)),
        "simplified physics without specified lateral boundaries": (
            (mp or bl or cu) and not cfg.specified),
        # the theta-m and the hybrid coordinate would change prep's words
        "simplified physics with use_theta_m": (mp or bl or cu) and bool(cfg.use_theta_m),
    }
    bad = [k for k, v in bad.items() if v]
    if bad:
        raise NotImplementedError("the WRFPLUS physics TL/AD does not cover: " + ", ".join(bad))
    # WRFPLUS's TL/AD has no IEVA (wrftladj never reads zadvect_implicit,
    # WRFPLUS 4.8.1 and 4.7.1): the vertical advection is the explicit
    # one, and G_/A_W_DAMP take w_beta both as the onset and as the level
    # the excess is measured from (module_big_step_utilities_em_tl.F:3028-
    # 3048), where WRF's w_damp measures it from w_crit_cfl
    # (module_big_step_utilities_em.F:2601-2689)
    view = _Swapped(cfg, mp_physics=0, bl_pbl_physics=0, cu_physics=0, ra_lw_physics=0,
                    ra_sw_physics=0, sf_sfclay_physics=0, sf_surface_physics=0,
                    zadvect_implicit=0, w_crit_cfl=1.0)
    return view, Selection(mp=mp not in (0, 98), bl=bl > 0, cu=cu > 0)


def start_active(s: PhysicsSpec) -> tuple:
    """The start composite's inputs: START_ACTIVE and the other species'
    time-t copies (phy_prep's qtot)."""
    return START_ACTIVE + tuple(n + "0" for n in s.species if n not in MK_SPECIES)


def mp_active(s: PhysicsSpec) -> tuple:
    """The microphysics composite's inputs: MP_ACTIVE and the other
    species (the zero-outs)."""
    return MP_ACTIVE + tuple(n for n in s.species if n not in MK_SPECIES)


def mp_written(s: PhysicsSpec) -> tuple:
    return MP_WRITTEN + tuple(n for n in s.species if n not in MK_SPECIES)


def physics_spec(state, cfg, sel: Selection, species=MK_SPECIES) -> PhysicsSpec:
    """The :class:`PhysicsSpec` of ``cfg`` (the forecast's RunConfig);
    ``species`` the moist species the step carries."""
    nz, ny, nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
    dt = float(cfg.dt)
    sz = int(cfg.spec_zone) if cfg.specified else 0
    return PhysicsSpec(
        nz, ny, nx, dt=dt, p_top=float(0.0 if state.p_top is None else state.p_top),
        mp=_mk.MKGeometry(nz, ny, nx, dt, spec_zone=sz) if sel.mp else None,
        sd=_sd.SDGeometry(nz, ny, nx) if sel.bl else None,
        cu=_cu.CUGeometry(nz, ny, nx) if sel.cu else None,
        zero_out=int(cfg.mp_zero_out) if sel.mp else 0,
        zero_thresh=float(cfg.mp_zero_out_thresh), tend_lim=float(cfg.mp_tend_lim),
        species=tuple(species))


def _dtype(arrs):
    kinds = {np.dtype(a.dtype) for a in arrs}
    if len(kinds) != 1 or not kinds <= {np.dtype(np.float64), np.dtype(np.float32)}:
        raise TypeError(f"the physics runs in one of float64/float32, got {sorted(map(str, kinds))}")
    return kinds.pop()


# --------------------------------------------------------- rk_step 1's physics

def _half(T, x, key0, key1):
    """``0.5 (x[key0] + x[key1])`` on the tape."""
    return T.lin((0.5, T.pick(x, key0)), (0.5, T.pick(x, key1)))


def _start_record(T, xp, b, s: PhysicsSpec):
    """phy_prep, the drivers, calculate_phy_tend and update_phy_ten's
    increments: ``[(held name, key, base, variable)]``."""
    d = {n: T.input(b[n].shape) for n in start_active(s)}
    K, ny, nx = b["thp0"].shape
    # g_phy_prep on every mass column (module_big_step_utilities_em_tl.F)
    th = b["thp0"] + T0
    p_phy = b["p_pert"] + b["pb"]
    pw = p_phy / P0
    pi = pw ** RCP
    t = th * pi
    alt, qv = b["alt"], b["qv0"]
    rho = 1.0 / alt * (1.0 + qv)
    u0, v0 = b["u0"], b["v0"]
    u_phy = 0.5 * (u0[..., :-1] + u0[..., 1:])
    v_phy = 0.5 * (v0[:, :-1] + v0[:, 1:])
    zw = (b["phb"] + b["php0"]) / G
    dz8w = zw[1:] - zw[:-1]
    z = 0.5 * (zw[:-1] + zw[1:])
    mu = b["mub2d"] + b["mup0"]                         # grid%mut (rk_step_prep)
    # G_PHY_PREP's qtot: every moist species past qv
    # (module_big_step_utilities_em_tl.F:5423)
    more = [n + "0" for n in s.species if n not in MK_SPECIES]
    qtot = (qv + b["qc0"]) + b["qr0"]
    for n in more:
        qtot = qtot + b[n]
    dnw = b["dnw"]
    lev = [None] * (K + 1)
    lev[K] = xp.full_like(mu, b["p_top"])
    for k in range(K - 1, -1, -1):
        lev[k] = lev[k + 1] - (1.0 + qtot[k]) * mu * dnw[k]
    phw = join(xp, lev, stack=True)
    p_hyd = 0.5 * (phw[:-1] + phw[1:])
    dd = {}
    if T.on:
        pid = T.lin((RCP * pw ** (RCP - 1.0) / P0, d["p_pert"]))
        dd["t"] = T.lin((pi, d["thp0"]), (th, pid))
        dd["rho"] = T.lin((1.0 / alt, d["qv0"]), (-(1.0 + qv) / (alt * alt), d["alt"]))
        dd["u_phy"] = _half(T, d["u0"], np.s_[..., :-1], np.s_[..., 1:])
        dd["v_phy"] = _half(T, d["v0"], np.s_[:, :-1], np.s_[:, 1:])
        zwd = T.lin((1.0 / G, d["php0"]))
        dd["dz8w"] = T.lin((1.0, T.pick(zwd, np.s_[1:])), (-1.0, T.pick(zwd, np.s_[:-1])))
        dd["z"] = _half(T, zwd, np.s_[:-1], np.s_[1:])
        qtotd = T.lin(*((1.0, d[n]) for n in ("qv0", "qc0", "qr0", *more)))
        levd = [None] * (K + 1)
        levd[K] = T.lin(shape=mu.shape)
        for k in range(K - 1, -1, -1):
            levd[k] = T.lin((1.0, levd[k + 1]), (-dnw[k] * mu, T.pick(qtotd, k)),
                            (-dnw[k] * (1.0 + qtot[k]), d["mup0"]))
        phwd = T.cat([T.reshape(v, (1, ny, nx)) for v in levd], axis=0)
        dd["p"] = _half(T, phwd, np.s_[:-1], np.s_[1:])
        dd["th"] = d["thp0"]
        dd["qv"] = d["qv0"]
    out = []
    if s.sd is not None:
        # the PBL driver: surface drag on every column (rublten, rvblten
        # zeroed first: SURFACE_DRAG adds), then calculate_phy_tend's mut
        sb = {"u_phy": u_phy, "v_phy": v_phy, "z": z, "xland": b["xland"], "ht": b["ht"]}
        sdd = {n: dd.get(n) for n in _sd.SD_ACTIVE} if T.on else None
        _, so, sod = _sd._record(T, xp, sb, s.sd, d=sdd)
        r = {}
        for n in _sd.SD_STATE:
            r[n] = (mu * so[n], T.lin((so[n], d["mup0"]), (mu, sod[n])) if T.on else None)
        # update_phy_ten (g_phy_bl_ten's SURFDRAGSCHEME): add_a2c_u on the
        # u faces 1..nx-1 of rows 1..ny-2, add_a2c_v on the v faces 1..ny-1
        # of columns 1..nx-2 (the specified ranges)
        ru, rud = r["rublten"]
        out.append(("smag_ru", np.s_[:, 1:ny - 1, 1:nx],
                    0.5 * (ru[:, 1:ny - 1, 1:nx] + ru[:, 1:ny - 1, 0:nx - 1]),
                    _half(T, rud, np.s_[:, 1:ny - 1, 1:nx], np.s_[:, 1:ny - 1, 0:nx - 1])))
        rv, rvd = r["rvblten"]
        out.append(("smag_rv", np.s_[:, 1:ny, 1:nx - 1],
                    0.5 * (rv[:, 1:ny, 1:nx - 1] + rv[:, 0:ny - 1, 1:nx - 1]),
                    _half(T, rvd, np.s_[:, 1:ny, 1:nx - 1], np.s_[:, 0:ny - 1, 1:nx - 1])))
    if s.cu is not None:
        # the cumulus driver: DUCU on its columns (a one-point ring off),
        # P = p_hyd; calculate_phy_tend's mut; add_a2a on columns 1..n-2,
        # which are DUCU's
        c = s.cu.cols
        full = {"th": th, "t": t, "qv": qv, "p": p_hyd, "rho": rho, "z": z, "dz8w": dz8w}
        cb = {n: full[n][c] for n in _cu.CU_ACTIVE}
        cdd = {n: T.pick(dd[n], c) for n in _cu.CU_ACTIVE} if T.on else None
        _, co, cod = _cu._record(T, xp, cb, s.cu, d=cdd)
        mc = mu[c[1:]]
        mcd = T.pick(d["mup0"], c[1:])
        for n, held in (("rthcuten", "smag_rth"), ("rqvcuten", "smag_rqv")):
            out.append((held, c, mc * co[n],
                        T.lin((co[n], mcd), (mc, cod[n])) if T.on else None))
    return d, out


def _start_base(x, s):
    b = {n: x[n] for n in start_active(s) + START_PASSIVE}
    b["p_top"] = s.p_top
    return b


def start_tl(x, dx, s: PhysicsSpec, tl: bool = True) -> None:
    """rk_step 1's physics: its increments added into the held rows of
    ``x`` (and their TL into ``dx``'s, when ``tl``) from the time-t
    state of ``x`` (the perturbation ``dx``).  Replayed as a CUDA graph
    after its first calls (:mod:`woof.grad.wrfplus._tapegraph`)."""
    io = {"x": {n: x[n] for n in start_active(s) + START_PASSIVE + START_HELD}}
    written = {"x": START_HELD}
    if tl:
        io["dx"] = {n: dx[n] for n in start_active(s) + START_HELD}
        written["dx"] = START_HELD
    _tapegraph.run("start_tl", (s, tl), io, written,
                   lambda a: _start_tl(a["x"], a.get("dx"), s, tl))


def _start_tl(x, dx, s, tl):
    import cupy as cp
    b = _start_base(x, s)
    dtype = _dtype([x[n] for n in start_active(s) + START_HELD])
    T = Tape(cp, dtype, on=tl)
    d, out = _start_record(T, cp, b, s)
    if tl:
        r = T.tl({d[n]: dx[n] for n in start_active(s)})
        for held, key, _, v in out:
            dx[held][key] += r[v]
    for held, key, base, _ in out:
        x[held][key] += base


def start_ad(ax, base, s: PhysicsSpec) -> None:
    """Adjoint of :func:`start_tl`: the held rows' adjoint (kept: the
    composite adds) into the inputs' (``base`` the state it read)."""
    io = {"base": {n: base[n] for n in start_active(s) + START_PASSIVE},
          "ax": {n: ax[n] for n in start_active(s) + START_HELD}}
    _tapegraph.run("start_ad", (s,), io, {"ax": start_active(s)},
                   lambda a: _start_ad(a["ax"], a["base"], s))


def _start_ad(ax, base, s):
    import cupy as cp
    dtype = _dtype([base[n] for n in start_active(s)] + [ax[n] for n in START_HELD])
    T = Tape(cp, dtype, on=True)
    d, out = _start_record(T, cp, _start_base(base, s), s)
    ins = T.ad({v: ax[held][key].copy() for held, key, _, v in out})
    for n in start_active(s):
        ax[n] += ins[d[n]]


# ------------------------------------------------------- post-RK microphysics

def _mp_prep(b, s: PhysicsSpec):
    """g_moist_physics_prep_em on the driver's columns: the Kessler
    columns (and ``thp``, ``ala``, ``pw`` for the record's coefficients)."""
    c = s.mp.cols
    thp = b["thp"][c]
    th = thp + T0                                        # th_phy = h_diabatic
    ala = b["al"][c] + b["alb"][c]
    rho = 1.0 / ala
    pf = b["p_pert"][c] + b["pb"][c]
    pw = pf / P0
    pii = pw ** RCP
    zw = ((b["php"] + b["phb"]) / G)[c]
    kb = {"th": th, "qv": b["qv"][c], "qc": b["qc"][c], "qr": b["qr"][c], "p": pf, "rho": rho,
          "pii": pii, "z": 0.5 * (zw[:-1] + zw[1:]), "dz8w": zw[1:] - zw[:-1]}
    return kb, thp, ala, pw


def _mp_nmax(xp, b, s: PhysicsSpec):
    """The Kessler sedimentation substeps the record will loop over (read
    ahead of a graph, which cannot read the card); None off CUDA graphs
    and on the fused route (each column loops its own count there)."""
    if not _tapegraph.active() or _fused.active(xp):
        return None
    return _mk.nfall_max(xp, _mp_prep(b, s)[0], s.mp)


def _mp_record(T, xp, b, s: PhysicsSpec, nmax=None):
    """moist_physics_prep_em, MKESSLER, the zero-outs and
    moist_physics_finish_em: the outputs (whole fields) and their
    variables."""
    d = {n: T.input(b[n].shape) for n in mp_active(s)}
    g = s.mp
    c = g.cols
    sh = b["thp"].shape
    # g_moist_physics_prep_em on the driver's columns
    kb, thp, ala, pw = _mp_prep(b, s)
    th = kb["th"]
    kd = None
    if T.on:
        pd = T.pick(d["p_pert"], c)
        kd = {"th": T.pick(d["thp"], c), "qv": T.pick(d["qv"], c), "qc": T.pick(d["qc"], c),
              "qr": T.pick(d["qr"], c), "p": pd,
              "rho": T.lin((-1.0 / (ala * ala), T.pick(d["al"], c))),
              "pii": T.lin((RCP * pw ** (RCP - 1.0) / P0, pd))}
    _, ko, kod = _mk._record(T, xp, kb, g, d=kd, nmax=nmax)
    inside = xp.zeros(sh, dtype=bool)
    inside[c] = True
    keep = (~inside).astype(b["thp"].dtype)
    out, outd = {}, {}
    for n in MK_SPECIES:
        q = b[n].copy()
        q[c] = ko[n]
        out[n] = q
        outd[n] = T.lin((keep, d[n]), (1.0, T.place(kod[n], c, sh))) if T.on else None
    for n in s.species:   # the ice: untouched by the modified Kessler
        if n not in MK_SPECIES:
            out[n] = b[n]
            outd[n] = d[n] if T.on else None
    if s.zero_out > 0:
        # zero_outb: the domain's edge rows and columns, every species
        # (sign(1, q) keeps the tangent where q >= 0; the n_moist loops of
        # module_microphysics_zero_out_tl.F:97-159 and :30-78)
        edge = xp.zeros(sh, dtype=bool)
        edge[:, 0], edge[:, -1], edge[:, :, 0], edge[:, :, -1] = True, True, True, True
        for n in s.species:
            neg = edge & (out[n] < 0)
            out[n] = xp.where(neg, xp.zeros_like(out[n]), out[n])
            if T.on:
                outd[n] = T.lin(((~neg).astype(keep.dtype), outd[n]))
        # zero_outa on the driver's columns: the condensates under the
        # threshold, and (mode 2) negative vapour
        for n in (n for n in s.species if n != "qv"):
            small = inside & (out[n] < s.zero_thresh)
            out[n] = xp.where(small, xp.zeros_like(out[n]), out[n])
            if T.on:
                outd[n] = T.lin(((~small).astype(keep.dtype), outd[n]))
        if s.zero_out == 2:
            neg = inside & (out["qv"] < 0)
            out["qv"] = xp.where(neg, xp.zeros_like(out["qv"]), out["qv"])
            if T.on:
                outd["qv"] = T.lin(((~neg).astype(keep.dtype), outd["qv"]))
    # g_moist_physics_finish_em (no_mp_heating 0): mpten clipped to
    # +-mp_tend_lim dt (its TL zeroed where clipped)
    lim = s.tend_lim * s.dt
    mpten = ko["th"] - th
    hi = ~(lim > mpten)
    mpten = xp.where(hi, xp.full_like(mpten, lim), mpten)
    lo = ~(-lim < mpten)
    mpten = xp.where(lo, xp.full_like(mpten, -lim), mpten)
    t_new = b["thp"].copy()
    t_new[c] = thp + mpten
    h = b["h_diabatic"].copy()
    h[c] = mpten / s.dt
    out["thp"], out["h_diabatic"] = t_new, h
    if T.on:
        f = (~(hi | lo)).astype(keep.dtype)
        mptend = T.lin((f, kod["th"]), (-f, kd["th"]))
        outd["thp"] = T.lin((1.0, d["thp"]), (1.0, T.place(mptend, c, sh)))
        # the whole g_h_diabatic was zeroed by the prep (module docstring)
        outd["h_diabatic"] = T.place(T.lin((1.0 / s.dt, mptend)), c, sh)
    return d, out, outd


def mp_tl(x, dx, s: PhysicsSpec, tl: bool = True) -> None:
    """The post-RK microphysics on ``x`` (:data:`MP_WRITTEN`) and, when
    ``tl``, its TL on ``dx``.  Replayed as a CUDA graph after its first
    calls (:mod:`woof.grad.wrfplus._tapegraph`)."""
    import cupy as cp
    names = tuple(dict.fromkeys(mp_active(s) + MP_PASSIVE + mp_written(s)))
    io = {"x": {n: x[n] for n in names}}
    written = {"x": mp_written(s)}
    if tl:
        io["dx"] = {n: dx[n] for n in dict.fromkeys(mp_active(s) + mp_written(s))}
        written["dx"] = mp_written(s)
    nmax = _mp_nmax(cp, x, s)
    _tapegraph.run("mp_tl", (s, tl, nmax), io, written,
                   lambda a: _mp_tl(a["x"], a.get("dx"), s, tl, nmax))


def _mp_tl(x, dx, s, tl, nmax):
    import cupy as cp
    b = {n: x[n] for n in mp_active(s) + MP_PASSIVE}
    dtype = _dtype([x[n] for n in mp_active(s) + mp_written(s)])
    T = Tape(cp, dtype, on=tl)
    d, out, outd = _mp_record(T, cp, b, s, nmax)
    if tl:
        r = T.tl({d[n]: dx[n] for n in mp_active(s)})
        for n in mp_written(s):
            dx[n][...] = r[outd[n]]
    for n in mp_written(s):
        x[n][...] = out[n]


def mp_ad(ax, base, s: PhysicsSpec) -> None:
    """Adjoint of :func:`mp_tl` (``base`` the state before it)."""
    import cupy as cp
    names = tuple(dict.fromkeys(mp_written(s) + mp_active(s)))
    io = {"base": {n: base[n] for n in mp_active(s) + MP_PASSIVE},
          "ax": {n: ax[n] for n in names}}
    nmax = _mp_nmax(cp, base, s)
    _tapegraph.run("mp_ad", (s, nmax), io, {"ax": names},
                   lambda a: _mp_ad(a["ax"], a["base"], s, nmax))


def _mp_ad(ax, base, s, nmax):
    import cupy as cp
    b = {n: base[n] for n in mp_active(s) + MP_PASSIVE}
    dtype = _dtype([base[n] for n in mp_active(s)] + [ax[n] for n in mp_written(s)])
    T = Tape(cp, dtype, on=True)
    d, _, outd = _mp_record(T, cp, b, s, nmax)
    cot = {}
    for n in mp_written(s):
        cot[outd[n]] = ax[n].copy()
        ax[n][...] = 0
    ins = T.ad(cot)
    for n in mp_active(s):
        ax[n] += ins[d[n]]


# ------------------------------------------------------- rk_addtend_dry heat

def heating_tl(x, dx, tl: bool = True) -> None:
    """rk_addtend_dry's held heating on every stage (mp_physics != 0):
    ``rth_t += (c1h mut + c2h) h_diabatic / msft``, ``mut = mub + mu'``."""
    c1, c2 = x["c1h"][:, None, None], x["c2h"][:, None, None]
    mut = x["mub2d"] + x["mup"]
    h, m = x["h_diabatic"], x["msft"][None]
    if tl:
        dx["rth_t"] += (c1 * dx["mup"][None]) * h / m + (c1 * mut[None] + c2) * dx["h_diabatic"] / m
    x["rth_t"] += (c1 * mut[None] + c2) * h / m


def heating_ad(ax, base) -> None:
    """Adjoint of :func:`heating_tl` (``rth_t``'s adjoint kept)."""
    c1, c2 = base["c1h"][:, None, None], base["c2h"][:, None, None]
    mut = base["mub2d"] + base["mup"]
    a = ax["rth_t"] / base["msft"][None]
    ax["h_diabatic"] += (c1 * mut[None] + c2) * a
    ax["mup"] += (c1 * base["h_diabatic"] * a).sum(axis=0)
