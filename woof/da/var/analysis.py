"""The analysis step of WRFDA's 3D-Var: first guess in, WRF analysis out
(docs/dev/WRFDA-3DVAR-PLAN.md, sections 4.1-4.3; plan item V1.5).

- :func:`read_first_guess` reads a WRF ``wrfinput``/``wrfout`` (WRFDA's
  ``fg``) into Fortran index order ``(i, j, k)``, binary64.
- :func:`wrftoxb` is ``da_transfer_wrftoxb`` (regional ARW, C grid,
  ``da_setup_firstguess``'s ``coefx``/``coefy``): the background ``xb`` the
  innovations, ``U`` and the analysis transfer read, and the WRF state
  ``grid`` with WRFDA's recomputed base state (``mub``, ``phb``, ``pb``).
- :func:`xa_from_cv` is ``da_transform_vtox`` then ``da_transform_xtoxa``.
- :func:`xatowrf` is ``da_transfer_xatowrf`` (no ``A2C``, ``var4d`` off;
  the hydrometeors are :func:`add_hydrometeors`): the increment to WRF's prognostics. Moisture
  first (specific humidity to mixing ratio), then the dry column mass
  ``mu``, the perturbation pressure (Guo's tangent-linear ``p``), the
  optional ``check_rh``, ``theta`` and the hydrostatic ``ph``
  (``hypsometric_opt`` 1 or 2), and the A- to C-grid winds with WRFDA's
  linear extrapolation at the boundaries.
- :func:`analyse` runs the whole thing: observations, innovations, ``VarCost``,
  ``da_minimise_cg`` (outer loops), the transfer, and returns the analysed
  WRF fields and WRFDA's log.
- :func:`write_bundle` writes the analysed fields as a ``wrf-analysis-bundle/1``
  through :mod:`woof.io.analysis_bundle`, the format ``woof run --analysis``
  reads.

The arithmetic is element by element in WRFDA's statement order on the host,
binary64; the column sums (``sdmd``, ``s1md``, ``tpw``) and the vertical
recurrences (``p``, ``ph``) run level by level in WRFDA's order.  On the
tutorial :func:`wrftoxb` is the oracle's ``xb`` to a few ulps (9e-14
relative at most, in ``p`` and what derives from it), on glibc and macOS
alike; per-element glibc ``pow``/``log``/``exp`` give the same words, so
the residual is not the maths library (docs/var.md).

Derived from WRFDA 4.7.1 (``var/da/da_transfer_model/da_transfer_wrftoxb.inc``,
``da_transfer_xatowrf.inc``, ``da_transfer_xatoanalysis.inc``,
``var/da/da_setup_structures/da_setup_firstguess.inc``,
``var/da/da_physics/da_tp_to_qs.inc``, ``da_tpq_to_rh.inc``,
``da_integrat_dz.inc``, ``da_transform_xtogpsref.inc``,
``da_roughness_from_lanu.inc``, ``da_check_rh_simple.inc``,
``var/da/da_main/da_solve.inc``), public domain; see
``licenses/LICENSE-WRF-public-domain.txt``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .be_dat import HYDRO_KEYS
from .obsop_wrfda import COEFF

__all__ = [
    "FirstGuess",
    "HYDRO_FIELDS",
    "VarResult",
    "add_hydrometeors",
    "analyse",
    "increment_stats",
    "obs_window",
    "read_first_guess",
    "restamp_start",
    "roughness_from_lanu",
    "wrftoxb",
    "write_analysis_file",
    "write_bundle",
    "write_var4d_lbc",
    "xa_from_cv",
    "xatowrf",
    "WRF_FIELDS",
]

# da_control.f90 (binary64 under WRFDA's -fdefault-real-8)
GAS_CONSTANT = 287.0
GAS_CONSTANT_V = 461.6
CP = 7.0 * GAS_CONSTANT / 2.0
KAPPA = GAS_CONSTANT / CP
RD_OVER_RV = GAS_CONSTANT / GAS_CONSTANT_V
RD_OVER_RV1 = 1.0 - RD_OVER_RV
GRAVITY = 9.81
T0 = 300.0
T_KELVIN = 273.15
ES_ALPHA, ES_BETA, ES_GAMMA = 611.2, 17.67, 243.5
QLIMIT = 1.0e-12

#: The WRF fields :func:`xatowrf` changes (``da_update_firstguess`` writes them).
WRF_FIELDS = ("U", "V", "T", "QVAPOR", "MU", "P", "PH", "PSFC")
#: The WRF hydrometeors :func:`add_hydrometeors` changes with ``cloud_cv_options = 3``, in ``HYDRO_KEYS``'s order.
HYDRO_FIELDS = ("QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP")

_FG_3D = ("U", "V", "W", "PH", "PHB", "T", "P", "PB", "QVAPOR")
_FG_2D = ("MU", "MUB", "PSFC", "HGT", "MAPFAC_M", "F", "XLAT", "XLONG", "LU_INDEX", "LANDMASK", "XLAND",
          "SST", "TMN", "TSK", "SNOWC")
_FG_1D = ("ZNU", "ZNW", "DN", "DNW", "RDNW", "RDN", "C1H", "C2H", "C3H", "C4H", "C1F", "C2F", "C3F", "C4F")
_FG_0D = ("P_TOP", "P00", "T00", "TLP", "TISO", "P_STRAT", "TLP_STRAT")


# --------------------------------------------------------------------------- the first guess


@dataclass
class FirstGuess:
    """One WRF file's first record in Fortran index order, binary64."""

    path: Path
    fields: dict
    attrs: dict
    times: str
    #: 4D-Var outer loops: the boundary-table perturbation of the loop that
    #: made this analysis (``WindowModel.boundary_increment``, its tables'
    #: names and layout), which WRFDA adds to the tables the next loop's
    #: nonlinear run reads (da_transfer_xatowrf.inc:665-727).  None
    #: elsewhere.
    lbc_increment: dict | None = None

    def __getitem__(self, k):
        return self.fields[k]


def read_first_guess(path, *, hydrometeors: bool = False) -> FirstGuess:
    """The fields ``da_transfer_wrftoxb`` reads, first record, ``(i, j, k)`` binary64.

    ``hydrometeors`` also reads those of :data:`HYDRO_FIELDS`, ``T2`` and ``Q2`` the file has."""
    import netCDF4

    path = Path(path)
    out = {}
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        attrs = {k: nc.getncattr(k) for k in nc.ncattrs()}
        for names, rank in ((_FG_3D + (HYDRO_FIELDS if hydrometeors else ()), 3), (_FG_2D + (("T2", "Q2") if hydrometeors else ()), 2), (_FG_1D, 1), (_FG_0D, 0)):
            for n in names:
                if n not in nc.variables:
                    continue
                a = np.asarray(nc.variables[n][0], dtype=np.float64)
                out[n] = a.transpose() if rank >= 2 else (a if rank == 1 else float(a))
        times = b"".join(nc.variables["Times"][0]).decode() if "Times" in nc.variables else attrs["START_DATE"]
    missing = [n for n in _FG_3D + ("MU", "MUB", "PSFC", "HGT", "MAPFAC_M", "ZNU", "ZNW", "DNW", "RDNW", "RDN",
                                     "P_TOP") if n not in out]
    if missing:
        raise ValueError(f"{path.name}: not a WRF first guess, it lacks {missing}")
    return FirstGuess(path=path, fields=out, attrs=attrs, times=times)


def roughness_from_lanu(lanu: np.ndarray, mminlu: str, date: str, table=None) -> np.ndarray:
    """``da_roughness_from_lanu``: ``SFZ0 / 100`` of the land-use category, summer or winter.

    ``table`` is a ``LANDUSE.TBL`` path (default woof's packaged copy, which
    is WRF's). WRFDA reads ``SFZ0`` as ``real(kind=4)``.
    """
    from woof.core.landuse import LANDUSE_COLUMNS, load_landuse_table

    if table is not None and Path(table).name != "LANDUSE.TBL":
        raise ValueError(f"{table}: the land-use table must be named LANDUSE.TBL")
    tbl = load_landuse_table(mminlu.strip(), None if table is None else Path(table).parent)
    col = LANDUSE_COLUMNS.index("z0_cm")
    y, m, d = int(date[0:4]), int(date[5:7]), int(date[8:10])
    julday = _dt.date(y, m, d).timetuple().tm_yday
    isn = 1 if 105 <= julday <= 288 else 2
    sfz0 = np.asarray(tbl.values[isn - 1, :, col], dtype=np.float32).astype(np.float64)
    li = (np.asarray(lanu, dtype=np.float64) + 0.001).astype(np.int64)
    return sfz0[li - 1] / 100.0


def _coefficients(fg: FirstGuess) -> dict:
    """``c1f..c4h`` as ``da_solve`` sets them (``hybrid_opt <= 0``: the terrain-following eta)."""
    f = fg.fields
    hyb = int(fg.attrs.get("HYBRID_OPT", 0))
    if hyb <= 0 or "C3F" not in f:
        nz = f["ZNU"].size
        return {"c3f": f["ZNW"].copy(), "c3h": f["ZNU"].copy(), "c4f": np.zeros(nz + 1), "c4h": np.zeros(nz),
                "c1f": np.ones(nz + 1), "c1h": np.ones(nz), "c2f": np.zeros(nz + 1), "c2h": np.zeros(nz)}
    return {k.lower(): f[k].copy() for k in ("C1F", "C2F", "C3F", "C4F", "C1H", "C2H", "C3H", "C4H")}


def wrftoxb(fg: FirstGuess, *, hypsometric_opt: int | None = None, landuse_table=None) -> tuple[dict, dict]:
    """``da_transfer_wrftoxb`` for a regional ARW first guess: returns ``(xb, grid)``.

    ``xb`` has the keys :func:`woof.da.var.innov_wrfda.innovations`,
    :class:`~woof.da.var.transforms.DeviceU` and :func:`xatowrf` read;
    ``grid`` is the WRF state WRFDA holds after it (the recomputed base
    state, ``QVAPOR`` floored at ``qlimit``) that :func:`xatowrf` updates.
    """
    f = fg.fields
    if hypsometric_opt is None:
        hypsometric_opt = int(fg.attrs.get("HYPSOMETRIC_OPT", 2))
    if hypsometric_opt not in (1, 2):
        raise NotImplementedError(f"hypsometric_opt = {hypsometric_opt}")
    c = _coefficients(fg)
    nx, ny, nz = f["T"].shape
    ptop = f["P_TOP"]
    base_pres, base_temp, base_lapse = f["P00"], f["T00"], f["TLP"]
    iso_temp = f["TISO"]
    base_pres_strat, base_lapse_strat = f.get("P_STRAT", 0.0), f.get("TLP_STRAT", 0.0)
    if base_temp < 100.0 or base_pres < 10000.0:
        raise ValueError("did not find base state parameters in the first guess (P00, T00)")
    ht = f["HGT"]
    mu_2, ph_2, t_2 = f["MU"], f["PH"], f["T"]
    qv = f["QVAPOR"].copy()
    cvpm = -(1.0 - GAS_CONSTANT / CP)
    cpovcv = CP / (CP - GAS_CONSTANT)
    no_ppb = float(np.sum(f["PB"] * f["PB"])) == 0.0
    if no_ppb:
        raise NotImplementedError("a first guess without PB (WRFDA's no_ppb branch)")
    c3h, c4h, c3f, c4f = c["c3h"], c["c4h"], c["c3f"], c["c4f"]
    c1h, c2h = c["c1h"], c["c2h"]
    # base state (the else branch: pb, t_init, alb, mub, phb recomputed)
    p_surf = base_pres * np.exp(-base_temp / base_lapse + np.sqrt(
        (base_temp / base_lapse) * (base_temp / base_lapse) - 2.0 * GRAVITY * ht / base_lapse / GAS_CONSTANT))
    pb = np.empty((nx, ny, nz))
    alb = np.empty((nx, ny, nz))
    for k in range(nz):
        pbk = c3h[k] * (p_surf - ptop) + c4h[k] + ptop
        temp = np.maximum(iso_temp, base_temp + base_lapse * np.log(pbk / base_pres))
        if base_pres_strat > 0.0:
            strat = pbk < base_pres_strat
            temp = np.where(strat, iso_temp + base_lapse_strat * np.log(pbk / np.where(strat, base_pres_strat, 1.0)),
                            temp)
        t_init = temp * (base_pres / pbk) ** (GAS_CONSTANT / CP) - T0
        alb[..., k] = (GAS_CONSTANT / base_pres) * (t_init + T0) * (pbk / base_pres) ** cvpm
        pb[..., k] = pbk
    mub = p_surf - ptop
    phb = np.empty((nx, ny, nz + 1))
    phb[..., 0] = ht * GRAVITY
    for k in range(nz):
        if hypsometric_opt == 1:
            phb[..., k + 1] = phb[..., k] - f["DNW"][k] * (c1h[k] * mub + c2h[k]) * alb[..., k]
        else:
            pfu = mub * c3f[k + 1] + c4f[k + 1] + ptop
            pfd = mub * c3f[k] + c4f[k] + ptop
            phm = mub * c3h[k] + c4h[k] + ptop
            phb[..., k + 1] = phb[..., k] + alb[..., k] * phm * np.log(pfd / pfu)
    mu = mub + mu_2
    al = np.empty((nx, ny, nz))
    for k in range(nz):
        if hypsometric_opt == 1:
            al[..., k] = (-1.0 / (c1h[k] * mu + c2h[k])
                          * (alb[..., k] * (c1h[k] * mu_2) + f["RDNW"][k] * (ph_2[..., k + 1] - ph_2[..., k])))
        else:
            pfu = mu * c3f[k + 1] + c4f[k + 1] + ptop
            pfd = mu * c3f[k] + c4f[k] + ptop
            phm = mu * c3h[k] + c4h[k] + ptop
            al[..., k] = ((ph_2[..., k + 1] - ph_2[..., k] + phb[..., k + 1] - phb[..., k]) / phm
                          / np.log(pfd / pfu) - alb[..., k])
    rho = 1.0 / (alb + al)
    qvf1 = 1.0 + qv / RD_OVER_RV
    p = base_pres * ((GAS_CONSTANT * (T0 + t_2) * qvf1) / (base_pres * (al + alb))) ** cpovcv
    hf = (phb + ph_2) / GRAVITY
    u = 0.5 * (f["U"][:-1] + f["U"][1:])
    v = 0.5 * (f["V"][:, :-1] + f["V"][:, 1:])
    h = np.empty((nx, ny, nz))
    for k in range(nz):
        if hypsometric_opt == 1:
            h[..., k] = 0.5 * (hf[..., k] + hf[..., k + 1])
        else:
            pf_k = mu * c3f[k] + c4f[k] + ptop
            pf_k1 = mu * c3f[k + 1] + c4f[k + 1] + ptop
            pp_k = mu * c3h[k] + c4h[k] + ptop
            h[..., k] = hf[..., k] + (hf[..., k + 1] - hf[..., k]) * np.log(pf_k / pp_k) / np.log(pf_k / pf_k1)
    qv = np.maximum(qv, QLIMIT)  # num_pseudo == 0
    t = (T0 + t_2) * (p / base_pres) ** KAPPA
    q = qv / (1.0 + qv)
    psac = mub + mu_2
    ds = float(fg.attrs["DX"])
    map_factor = f["MAPFAC_M"]
    tmp = ds / map_factor
    grid_box_area = tmp * tmp
    # da_tpq_to_rh
    t_c = t - T_KELVIN
    es = ES_ALPHA * np.exp(ES_BETA * t_c / (t_c + ES_GAMMA))
    qs = RD_OVER_RV * es / (p - RD_OVER_RV1 * es)
    # da_integrat_dz
    pw = np.zeros((nx, ny))
    for k in range(nz):
        pw = pw + (hf[..., k + 1] - hf[..., k]) * q[..., k] * rho[..., k]
    tpw = 0.1 * pw
    # da_transform_xtogpsref
    partone = 0.776 * p / t
    dividnd = t * (0.622 + 0.378 * q)
    ref = partone * (1.0 + COEFF * q / dividnd)
    mminlu = str(fg.attrs.get("MMINLU", "USGS"))
    rough = roughness_from_lanu(f["LU_INDEX"], mminlu, fg.times, landuse_table)
    coefx = 0.5 * map_factor / ds
    xb = {
        "u": u, "v": v, "w": f["W"].copy(), "t": t, "p": p, "q": q, "h": h, "hf": hf, "rho": rho, "qs": qs,
        "es": es, "ref": ref, "reflog": np.log(ref), "tpw": tpw, "psac": psac, "psfc": f["PSFC"].copy(),
        "terr": ht.copy(), "lat": f.get("XLAT"), "lon": f.get("XLONG"), "map_factor": map_factor.copy(),
        "cori": f.get("F"), "landmask": f.get("LANDMASK"), "xland": f.get("XLAND"), "lanu": f["LU_INDEX"].copy(),
        "rough": rough, "grid_box_area": grid_box_area, "coefx": coefx, "coefy": coefx.copy(),
        "znu": f["ZNU"].copy(), "znw": f["ZNW"].copy(), "dn": f.get("DN"), "dnw": f["DNW"].copy(),
        "sigmah": f["ZNU"].copy(), "sigmaf": f["ZNW"].copy(), "ptop": ptop, "ds": ds, "ztop": float(hf[..., nz].max()),
        **{k: c[k].copy() for k in ("c1h", "c2h", "c1f", "c2f")},
    }
    xb = {k: v for k, v in xb.items() if v is not None}
    grid = {
        "u_2": f["U"].copy(), "v_2": f["V"].copy(), "w_2": f["W"].copy(), "t_2": t_2.copy(), "ph_2": ph_2.copy(),
        "mu_2": mu_2.copy(), "p": f["P"].copy(), "psfc": f["PSFC"].copy(), "qv": qv, "mub": mub, "phb": phb,
        "pb": pb, "ht": ht.copy(), "rdnw": f["RDNW"].copy(), "rdn": f["RDN"].copy(), "dnw": f["DNW"].copy(),
        "p_top": ptop, "base_pres": base_pres, "hypsometric_opt": hypsometric_opt, **c,
    }
    return xb, grid


# --------------------------------------------------------------------------- x_a


def xa_from_cv(b, xb: dict, cv) -> dict:
    """``da_transform_vtox`` and ``da_transform_xtoxa`` in binary64 (the reference ``U``)."""
    from . import reference as ref

    return ref.transform_u(np.asarray(cv, dtype=np.float64), b, xb)["xa"]


def _device_xa(u, cv) -> dict:
    """:func:`xa_from_cv` on the oracle tier's device ``U`` (``DeviceU``):
    the reference ``U``'s words (``tests/test_var_transforms_gpu.py``), without
    rerunning the host transforms."""
    import cupy as cp

    xa = u.apply(cp.asarray(np.asarray(cv, dtype=np.float64)))["xa"]
    return {k: np.asarray(v.get(), dtype=np.float64) for k, v in xa.items()}


def _tp_to_qs(t, p):
    t_c = t - T_KELVIN
    es = ES_ALPHA * np.exp(ES_BETA * t_c / (t_c + ES_GAMMA))
    return RD_OVER_RV * es / (p - RD_OVER_RV1 * es)


def check_rh_simple(xa_q, xb: dict, xa_p, xa_t):
    """``da_check_rh_simple``: ``xa%q`` within ``[1e-6 qs, qs] - xb%q``, zero above the tropopause."""
    nx, ny, nz = xb["t"].shape
    t_tropp = np.full((nx, ny), 999.0)
    k_tropp = np.full((nx, ny), nz - 1)
    for k in range(nz - 1, -1, -1):
        sel = (xb["t"][..., k] < t_tropp) & (xb["p"][..., k] > 5000.0)
        t_tropp = np.where(sel, xb["t"][..., k], t_tropp)
        k_tropp = np.where(sel, k, k_tropp)
    out = xa_q.copy()
    for k in range(nz):
        q_new = _tp_to_qs(xb["t"][..., k] + xa_t[..., k], xb["p"][..., k] + xa_p[..., k])
        dqmax = q_new * 1.0 - xb["q"][..., k]
        dqmin = q_new * 1.0e-6 - xb["q"][..., k]
        lim = np.minimum(np.maximum(out[..., k], dqmin), dqmax)
        out[..., k] = np.where(k > k_tropp, 0.0, lim)
    return out


def xatowrf(grid: dict, xb: dict, xa: dict, *, check_rh: int = 0, var4d: bool = False) -> dict:
    """``da_transfer_xatowrf``: the analysed WRF fields (Fortran order, binary64).

    With ``var4d`` WRFDA's 4D-Var branch: no pressure increment
    (``xa%p = 0``; the boundary tendencies it also adds are not ported).
    Returns ``U V T QVAPOR MU P PH PSFC`` (the full WRF variables, ``T`` and
    ``PH`` as perturbations as in the file) and the internal ``xa%p`` it
    recomputes (``"xa_p"``), ``mu_cgrid``, ``q_cgrid``.
    """
    if check_rh not in (0, 1):
        raise NotImplementedError(f"check_rh = {check_rh} (only 0 and 1, simple)")
    nx, ny, nz = xb["t"].shape
    qv = grid["qv"]
    dnw, rdnw, rdn = grid["dnw"], grid["rdnw"], grid["rdn"]
    c1f, c3f, c4f, c3h, c4h, c1h, c2h = (grid[k] for k in ("c1f", "c3f", "c4f", "c3h", "c4h", "c1h", "c2h"))
    mub, mu_2, p_top = grid["mub"], grid["mu_2"], grid["p_top"]
    base_pres = grid["base_pres"]
    xa_q = np.asarray(xa["q"], dtype=np.float64)
    xa_t = np.asarray(xa["t"], dtype=np.float64)
    xa_psfc = np.asarray(xa["psfc"], dtype=np.float64)
    xbq = xb["q"]
    ph_old = grid["ph_2"].copy()
    # [1.0] mixing ratio
    one = (1.0 - xbq) * (1.0 - xbq)
    q_cgrid = np.where(xbq + xa_q < 0.0, -xbq / one, xa_q / one)
    # [2.0] dry column mass
    sdmd = np.zeros((nx, ny))
    s1md = np.zeros((nx, ny))
    for k in range(nz):
        sdmd = sdmd + q_cgrid[..., k] * dnw[k]
        s1md = s1md + (1.0 + qv[..., k]) * dnw[k]
    mu_cgrid = -(xa_psfc + xb["psac"] * sdmd) / s1md
    # [3.0] pressure (Guo's TL of real.exe's p)
    xa_p = np.zeros((nx, ny, nz))
    if not var4d:
        for k in range(nz - 1, -1, -1):
            kk = k if k == nz - 1 else k + 1
            qvf1 = 0.5 * (q_cgrid[..., k] + q_cgrid[..., kk])
            qvf1_b = 0.5 * (qv[..., k] + qv[..., kk])
            qvf2 = -qvf1 / ((1.0 + qvf1_b) * (1.0 + qvf1_b))
            qvf2_b = 1.0 / (1.0 + qvf1_b)
            qvf1 = qvf1 * qvf2_b + qvf1_b * qvf2
            qvf1_b = qvf1_b * qvf2_b
            term = ((c1f[k] * mu_cgrid + qvf1 * c1f[k] * mub) / qvf2_b
                    - (c1f[k] * mu_2 + qvf1_b * c1f[k] * mub) * qvf2 / (qvf2_b * qvf2_b))
            if k == nz - 1:
                xa_p[..., k] = (-0.5 / rdnw[k]) * term
            else:
                xa_p[..., k] = xa_p[..., k + 1] - (1.0 / rdn[k + 1]) * term
    p_new = grid["p"] + xa_p
    if check_rh == 1:
        xa_q = check_rh_simple(xa_q, xb, xa_p, xa_t)
    q_cgrid = xa_q / ((1.0 - xbq) * (1.0 - xbq))
    # [4.0] theta and geopotential
    t_2 = np.empty((nx, ny, nz))
    ph_2 = grid["ph_2"].copy()
    ht = grid["ht"]
    if grid["hypsometric_opt"] == 1:
        ph_full = ht * GRAVITY
        ph_xb_hd = ht * GRAVITY
        for k in range(nz):
            t_full = xa_t[..., k] + xb["t"][..., k]
            p_full = xa_p[..., k] + xb["p"][..., k]
            q_full = qv[..., k] + q_cgrid[..., k]
            rho_dry = p_full / (GAS_CONSTANT * t_full * (1.0 + q_full / RD_OVER_RV))
            t_2[..., k] = t_full * (base_pres / p_full) ** KAPPA - T0
            ph_full = ph_full - xb["dnw"][k] * ((c1h[k] * xb["psac"] + c2h[k]) + c1h[k] * mu_cgrid) / rho_dry
            ph_xb_hd = ph_xb_hd - xb["dnw"][k] * (c1h[k] * xb["psac"] + c2h[k]) / xb["rho"][..., k]
            ph_2[..., k + 1] = ph_full - grid["phb"][..., k + 1] + (xb["hf"][..., k + 1] * GRAVITY - ph_xb_hd)
    else:
        cvpm = -(1.0 - GAS_CONSTANT / CP)
        mu_full = mub + mu_2 + mu_cgrid
        ph = ht * GRAVITY
        for k in range(nz):
            p_full = xb["p"][..., k] + xa_p[..., k]
            t_full = xb["t"][..., k] + xa_t[..., k]
            q_full = qv[..., k] + q_cgrid[..., k]
            theta = t_full * (base_pres / p_full) ** KAPPA
            t_2[..., k] = theta - T0
            thetam = theta * (1.0 + q_full / RD_OVER_RV)
            ald = (GAS_CONSTANT / base_pres) * thetam * (p_full / base_pres) ** cvpm
            pfu = mu_full * c3f[k + 1] + c4f[k + 1] + p_top
            pfd = mu_full * c3f[k] + c4f[k] + p_top
            phm = mu_full * c3h[k] + c4h[k] + p_top
            ph = ph + ald * phm * np.log(pfd / pfu)
            ph_2[..., k + 1] = ph - grid["phb"][..., k + 1]
    # A grid to C grid, with WRFDA's boundary extrapolation
    ua = np.zeros((nx + 2, ny + 1, nz))  # i = -1..nx, j = 0..ny (j = ny is the unset halo, unused)
    va = np.zeros((nx + 1, ny + 2, nz))
    ua[1:nx + 1, :ny] = xa["u"]
    va[:nx, 1:ny + 1] = xa["v"]
    ua[0, :ny] = 2.0 * ua[1, :ny] - ua[2, :ny]
    ua[nx + 1, :ny] = 2.0 * ua[nx, :ny] - ua[nx - 1, :ny]
    va[:nx, 0] = 2.0 * va[:nx, 1] - va[:nx, 2]
    va[:nx, ny + 1] = 2.0 * va[:nx, ny] - va[:nx, ny - 1]
    u_cgrid = 0.5 * (ua[0:nx + 1, :ny] + ua[1:nx + 2, :ny])  # (nx+1, ny, nz)
    v_cgrid = 0.5 * (va[:nx, 0:ny + 1] + va[:nx, 1:ny + 2])  # (nx, ny+1, nz)
    # [5.0] add to the first guess
    qv_new = np.maximum(qv + q_cgrid, QLIMIT)
    return {
        "U": grid["u_2"] + u_cgrid,
        "V": grid["v_2"] + v_cgrid,
        "T": t_2,
        "QVAPOR": qv_new,
        "MU": mu_2 + mu_cgrid,
        "P": p_new,
        "PH": ph_2,
        "PSFC": grid["psfc"] + xa_psfc,
        "xa_p": xa_p,
        "mu_cgrid": mu_cgrid,
        "q_cgrid": q_cgrid,
        "ph_cgrid": ph_2 - ph_old,
    }


def add_hydrometeors(fg: FirstGuess, xa: dict) -> dict:
    """``da_transfer_xatowrf``'s hydrometeor update with ``cloud_cv_options >= 2``: ``max(q + dq, 0)``.

    WRFDA goes by the size of ``moist``: ``qc`` and ``qr`` together, ``qi`` and
    ``qs`` together, ``qg`` on its own; here by the fields the first guess has.
    Species it lacks keep no increment.
    """
    out = {}
    names = dict(zip(HYDRO_FIELDS, HYDRO_KEYS))
    for group in (HYDRO_FIELDS[:2], HYDRO_FIELDS[2:4], HYDRO_FIELDS[4:]):
        if all(n in fg.fields for n in group):
            for n in group:
                out[n] = np.maximum(fg.fields[n] + np.asarray(xa[names[n]], dtype=np.float64), 0.0)
    return out


# --------------------------------------------------------------------------- the whole step

#: The background fields ``U`` reads.
_XBU = ("grid_box_area", "coefx", "coefy", "qs", "q", "psac", "dnw", "rho", "p", "t", "c1h", "c2h")


@dataclass
class VarResult:
    """One analysis: per outer loop the CG results, the control vector, ``xa`` and the WRF fields."""

    log: str
    cg: list
    cvt: np.ndarray
    xa: dict
    wrf: dict
    xb: dict
    grid: dict
    nobs: int
    timings: dict = field(default_factory=dict)
    #: The radiance door's report (counts per sensor, Jo, VarBC), or None.
    radiance: dict | None = None
    #: With radiances: O-B and O-A (linearised, ``d - H' U cvt``) per term over the used observations.
    fit: dict = field(default_factory=dict)
    #: With lightning: reports, and per variable the pseudo-observations used and failing the max-iv check.
    lightning: dict | None = None
    #: With radar: reports, and per variable the observations used and failing the max-iv check.
    radar: dict | None = None
    #: 4D-Var with ``var4d_lbc``: the end of the window's analysis (WRFDA's ``ana02``):
    #: ``first_guess`` (``fg02``), ``cv`` (the ``Jl`` control it is made from), ``xa``
    #: (``x6a``), ``wrf`` (:func:`xatowrf`'s fields about ``fg02``) and ``increment``
    #: (``Var4D.lbc_end_increment``).  :func:`write_var4d_lbc` writes it and the boundary.
    lbc: dict | None = None
    #: ``multi_inc = 1``: the innovation files written (``gts_omb.NNN.<type>``); nothing else is set.
    omb: list | None = None


def obs_window(fg: FirstGuess, minutes: float = 60.0) -> dict:
    """The observation window around the first guess's time (WRFDA's ``time_window_min/max``)."""
    t = _dt.datetime.strptime(fg.times[:19], "%Y-%m-%d_%H:%M:%S")
    fmt = "%Y-%m-%d_%H:%M:%S"
    return {"analysis_date": t.strftime(fmt),
            "time_window_min": (t - _dt.timedelta(minutes=minutes)).strftime(fmt),
            "time_window_max": (t + _dt.timedelta(minutes=minutes)).strftime(fmt)}


def analyse(be, obs, first_guess, *, tier: str = "reference", ntmax=50, eps=0.01, max_ext_its: int = 1,
            orthonorm_gradient: bool = True, precondition_cg: bool = False, check_rh: int = 0,
            window_minutes: float = 60.0, landuse_table=None, xb_override: dict | None = None,
            write=None, radiances=None, crtm=None, radiance_qc=None, varbc=None, report_fit: bool | None = None,
            ensemble=None, hybrid=None, vertloc=None, fgat=None,
            time_window: tuple[str, str] | None = None, var4d=None, lightning=None,
            lightning_options=None, radar=None, radar_options=None, multi_inc: int = 0, omb_dir=None, rtm_emulator=None,
            rtm_emulator_options=None, be_config=None) -> VarResult:
    """3D-Var from files: ``be.dat``, OBSPROC's ``ob.ascii`` and a WRF first guess.

    ``tier`` is ``reference`` (NumPy binary64), ``oracle`` (device binary64,
    WRFDA's serial dot) or ``production`` (device binary32, fixed-tree dot).
    ``write`` receives each line of WRFDA's minimiser log.  ``xb_override``
    replaces the background fields :func:`wrftoxb` derives (the oracle's own
    ``xb`` dump, for the oracle tests).  With one outer loop the innovations
    are the nonlinear ones at ``x_b``; later loops relinearise ``H'`` about
    the previous loop's analysis (the linear update ``d - H' U xhat``).

    Radiances (opt-in, plan section 13): ``radiances`` is a list of
    :class:`~woof.da.var.radiance.RadianceObs`; ``crtm`` an open
    :class:`woof.rtm.crtm.ClearSkyOperator` with their sensors (one is opened
    from the ``crtm_build --install`` location or ``WOOF_CRTM_LIB``/``WOOF_CRTM_COEFFS`` when None); ``radiance_qc``
    a :class:`~woof.da.var.radiance.RadianceQC`; ``varbc`` a
    :class:`~woof.da.var.varbc.VarBC` whose coefficients are updated in
    place (after every 4D-Var outer loop, as ``da_varbc_update``; ``crtm``
    may then be a list, one operator per outer loop).  Without ``radiances``
    nothing here changes.  ``report_fit``
    (default: with radiances) fills :attr:`VarResult.fit` at the cost of one more ``H' U``.

    CRTM emulator (opt-in, off by default; refused under ``GPUWM_WRF_EXACT=1``):
    ``rtm_emulator`` names a :mod:`woof.rtm.emulator` artefact; every CRTM call
    (``crtm``'s, or the one opened here, kept for fallbacks and spot checks)
    goes through :class:`~woof.rtm.emulator.EmulatedOperator`, built with
    ``rtm_emulator_options`` (``backend``, ``spot_fraction``, ``margin``,
    ``seed``).  :attr:`VarResult.radiance` gains ``rtm_emulator``: the
    operator's receipt (one per outer loop when ``crtm`` is a list).

    Hybrid 3DEnVar (opt-in, plan V3): ``ensemble`` is a
    :class:`~woof.da.var.hybrid.Ensemble` (e.g. from
    :func:`~woof.da.var.hybrid.ep_from_wrf` or ``read_ep``) on the first
    guess's grid and ``hybrid`` its :class:`~woof.da.var.hybrid.HybridConfig`
    (``je_factor`` given); ``vertloc`` WRFDA's ``be.vertloc.dat`` contents
    for ``alpha_vertloc_opt = 1`` (option 2 computes it).  The alpha control
    variable follows the static one; the analysis is ``U_s v_s + sum_n alpha_n
    o x'_n`` in binary64.

    FGAT (opt-in, plan V5.1; WRFDA ``num_fgat_time > 1``): ``fgat`` is the
    first guesses at the slot times (``fg01`` .. ``fgNN``: the window's
    start, evenly spaced, its end) and ``obs`` the matching ``ob01.ascii``
    .. ``obNN.ascii``.  Each slot's innovations, QC and vertical positions
    are computed against its own first guess
    (:mod:`woof.da.var.fgat`); ``H'``, the increment and the analysis stay
    at ``first_guess``'s time, which must be one of the slot times.  One
    outer loop; no hybrid.  Radiances are binned by time into the slots
    (:func:`~woof.da.var.radiance.bin_slots`), each slot's against its own
    first guess, with VarBC's one set of coefficients over the window
    (:func:`~woof.da.var.radiance.radiance_term_slots`).

    4D-Var (opt-in, EXPERIMENTAL; plan docs/dev/WRFDA-4DVAR-PLAN.md, WRFDA
    ``var4d``): ``var4d`` is a :class:`~woof.da.var.fourd.Var4D` (the
    tangent-linear model, the identity by default) and needs ``fgat``: the
    trajectory's states at the slot times, with ``first_guess`` at the
    window's start.  Each slot's ``H'`` is linearised about its own state
    and applied to the TL model's perturbation there
    (:class:`~woof.da.var.fourd.FourDObsTerm`); the analysis is
    ``first_guess`` plus the increment, with no pressure increment
    (``da_transfer_xatowrf``'s ``var4d`` branch).  With ``var4d.lbc``
    (WRFDA's ``var4d_lbc``) the boundary at the window's end is in the
    control too, about ``var4d.lbc_first_guess`` (``fg02``), and
    :attr:`VarResult.lbc` holds the end of the window's analysis
    (``ana02``); :func:`write_var4d_lbc` writes it and the updated
    ``wrfbdy``.  FGAT's refusals apply.  4D-Var's own
    refusals and where each is enforced are listed in :func:`_var4d_refusals`;
    the ``reference`` tier only.  Outer loops (``max_ext_its > 1``) need
    ``var4d.nl_model``: each loop after the first reruns it from the
    previous loop's analysis, relinearises ``var4d.model`` about the run
    and recomputes every slot's innovations, as WRFDA's ``da_solve`` does
    (:mod:`woof.da.var.outer4d`); ``Jb`` stays measured from the first
    guess, :attr:`VarResult.cg` holds each loop's log and ``J``, and
    :attr:`VarResult.xa` is the last loop's increment (WRFDA's ``xa``).
    Radiances join the 4D-Var term per slot (``H'`` of slot ``n`` on the TL
    model's perturbation there); with outer loops VarBC is updated after
    each loop from that loop's ``xhat`` (WRFDA's ``da_varbc_update``).
    Hybrid 4D-Var (``ensemble`` and ``hybrid`` with ``var4d``; WRFDA's
    ``var4d`` with ``ensdim_alpha > 0``): one ensemble at the window's
    start, its alpha control variable after the static one; the TL model
    starts from the static plus the ensemble increment.  The analysis adds
    the ensemble increment by default (``Var4D.hybrid_increment``; WRFDA
    leaves it out).

    ``time_window`` is WRFDA's ``(time_window_min, time_window_max)``; by
    default the first guess's time plus and minus ``window_minutes``.

    Lightning (opt-in; WRFDA ``use_lightningobs``, :mod:`woof.da.var.lightning_wrfda`): ``lightning`` is
    WRFDA's ``ob.lightning`` (a path, a ``LightningFile`` or :func:`~woof.da.var.lightning_wrfda.lightning_obs`'s
    output) for 3D-Var, or one per slot (``obNN.lightning``) with ``fgat`` (FGAT and 4D-Var);
    ``lightning_options`` a :class:`~woof.da.var.lightning_wrfda.LightningOptions`.  The file is read
    against ``first_guess`` (WRFDA reads it before the slots); each slot's innovations are against its own
    first guess; ``H'`` is the analysis-time one in 3D-Var and FGAT and each slot's own in 4D-Var.
    Multi-incremental (WRFDA ``multi_inc``, :mod:`woof.da.var.multi_inc`):
    ``multi_inc = 1`` computes the innovations (3D-Var, FGAT or 4D-Var's
    slots, the nonlinear ones at full resolution), writes them to
    ``omb_dir`` as ``gts_omb.NNN.<type>`` and returns without reading ``be``
    or minimising (``be`` may be None; :attr:`VarResult.omb` lists the
    files); ``multi_inc = 2`` minimises on this (low-resolution) first guess
    with the innovations, QC and errors replaced from ``omb_dir``'s files
    (``da_read_iv_for_multi_inc``).  One outer loop (WRFDA resets
    ``max_ext_its`` to 1, here more is refused); no radiances, no
    4DEnVar.  The hybrid, var4d_lbc and the lightning options each belong to one
    stage: the B and the end of the window to stage 2, the options (which the
    lightning files carry) to stage 1.

    Radar (opt-in; WRFDA ``use_radarobs``, :mod:`woof.da.var.radar_wrfda`): ``radar`` is WRFDA's
    ``ob.radar`` (a path or a list of ``RadarSite``) for 3D-Var, or one per slot (``obNN.radar``) with
    ``fgat``; ``radar_options`` a :class:`~woof.da.var.radar_wrfda.RadarOptions`: radial
    velocity, retrieved hydrometeors and humidity.  An ensemble or 4DEnVar takes them too.  The reports are filtered by the assimilation window.

    ``be_config`` is the :class:`~woof.da.var.be_dat.BeConfig` of ``da_setup_be_regional``'s
    namelist settings (default: WRFDA's).  ``cloud_cv_options`` 2 or 3 (opt-in; 3D-Var, FGAT,
    4D-Var, their hybrids and 4DEnVar) adds the hydrometeor control variables: ``xa`` gains ``qcw qrn qci qsn
    qgr`` and the analysis those of :data:`HYDRO_FIELDS` the first guess has
    (:func:`add_hydrometeors`).  Of the observations here only a hydrometeor pseudo observation
    (:mod:`~woof.da.var.pseudo_wrfda`) sees them, so with others only negative values change (to 0);
    in 4D-Var the window model does, when its physics carries them.
    """
    if rtm_emulator is not None:
        return _analyse_with_rtm_emulator(dict(locals()))
    from . import be_dat as bd
    from . import innov_wrfda as iw
    from . import obs_wrfda as ow
    from .cost import VarCost
    from .minimise import minimise
    from .obsop_wrfda import FlatObsTerm

    if var4d is not None and fgat is None:
        raise ValueError("var4d needs the trajectory: fgat=[fg01, ..., fgNN] at the slot times")
    _multi_inc_refusals(multi_inc, omb_dir, max_ext_its=max_ext_its, radiances=radiances, ensemble=ensemble,
                        hybrid=hybrid, xb_override=xb_override, lightning_options=lightning_options,
                        var4d=var4d, lightning=lightning)
    cloud = _cloud_cv(be_config, obs, var4d=var4d, hybrid=hybrid, multi_inc=multi_inc)
    if fgat is not None:   # every FGAT refusal, before anything is read
        _fgat_refusals(obs, fgat, first_guess, window_minutes=window_minutes, time_window=time_window,
                       max_ext_its=max_ext_its, radiances=radiances, xb_override=xb_override,
                       ensemble=ensemble, hybrid=hybrid, var4d=var4d, tier=tier, crtm=crtm)
    if lightning is not None:
        _lightning_refusals(lightning, fgat)
    if radar is not None:
        _radar_refusals(radar, fgat, var4d=var4d, multi_inc=multi_inc, options=radar_options, cloud=cloud,
                        loops=max_ext_its)
    timings = {}
    t0 = time.perf_counter()
    fg = first_guess if isinstance(first_guess, FirstGuess) else read_first_guess(
        first_guess, hydrometeors=cloud or radar is not None)
    if cloud and not all(n in fg.fields for n in HYDRO_FIELDS[:2]):
        raise ValueError("cloud_cv_options needs QCLOUD and QRAIN in the first guess"
                         " (read_first_guess(path, hydrometeors=True))")
    if radar is not None:
        for f in (first_guess, *(fgat or ())):   # a file without rain has no fall speed; this one may have been cut
            if isinstance(f, FirstGuess) and "QRAIN" not in f.fields:
                raise ValueError("radar needs the first guess's rain: read_first_guess(path, hydrometeors=True), "
                                 "or the path itself for a file without QRAIN")
    xb, grid = wrftoxb(fg, landuse_table=landuse_table)
    if xb_override is not None:
        xb = dict(xb, **xb_override)
    nx, ny, nz = xb["t"].shape
    if multi_inc == 1:   # da_solve.inc:495: no B for stage 1
        return _multi_inc_stage1(fg, xb, grid, obs, fgat, omb_dir, window_minutes=window_minutes,
                                 time_window=time_window, landuse_table=landuse_table, timings=timings, t0=t0,
                                 lightning=lightning, lightning_options=lightning_options)
    config = be_config or bd.BeConfig()
    b = bd.setup_be_regional(be if not isinstance(be, (str, Path))
                             else bd.read_be_dat(be, config.cv_options, config.cloud_cv_options),
                             ix=nx, jy=ny, kz=nz, ds=float(xb["ds"]), config=config)
    proj = ow.LambertWRFDA.from_attributes(fg.attrs)
    window = obs_window(fg, window_minutes)
    if time_window is not None:
        window.update(time_window_min=time_window[0], time_window_max=time_window[1])
    if var4d is not None:
        if ensemble is not None and ensemble.shape != (nx, ny, nz):
            raise ValueError(f"the ensemble is on {ensemble.shape}, the first guess on {(nx, ny, nz)}")
        return _analyse_var4d(b, fg, xb, grid, obs, fgat, proj, window, var4d, max_ext_its=max_ext_its,
                              ensemble=ensemble, hybrid=hybrid, vertloc=vertloc,
                              ntmax=ntmax, eps=eps, check_rh=check_rh, landuse_table=landuse_table, write=write,
                              timings=timings, t0=t0, orthonorm_gradient=orthonorm_gradient,
                              precondition_cg=precondition_cg,
                              report_fit=bool(radiances) if report_fit is None else bool(report_fit),
                              lightning=lightning, lightning_options=lightning_options,
                              radar=radar, radar_options=radar_options,
                              radiances=radiances, crtm=crtm, radiance_qc=radiance_qc, varbc=varbc,
                              omb_dir=omb_dir if multi_inc == 2 else None)
    states = None
    if radar is not None and fgat is not None:   # each slot's background rain is in its fall speed
        fgat = [f if isinstance(f, FirstGuess) else read_first_guess(f, hydrometeors=True) for f in fgat]
    if fgat is None:
        if ensemble is not None and hybrid is not None:
            _ensemble_slots(ensemble, hybrid, None)
        wobs = obs if not isinstance(obs, (str, Path)) else ow.read_obs_ascii(obs, proj, **window)
        iv = iw.innovations(wobs, xb)
        states = None
    else:
        iv, states = _fgat_innovations(obs, fgat, xb, proj, window, landuse_table=landuse_table)
        if hybrid is not None and hybrid.use_4denvar:
            liv = None
            if lightning is not None:   # each slot's lightning with that slot's increment (WRFDA's 4DEnVar vtoy)
                from . import lightning_wrfda as lw

                liv = lw.innovations_fgat(_read_lightning(lightning, fgat, proj, xb, lightning_options),
                                          [x for x, _ in states], options=lightning_options)
            rterm = rreport = None
            if radiances:   # each slot's radiances against its own first guess, H' on that slot's increment
                from . import radiance as rad

                rterm, rreport = _radiance_term_slots(rad, radiances, fgat, states, proj, window, crtm,
                                                      radiance_qc, varbc)
            div = None if radar is None else _radar_innovations(radar, fgat, states, fg, xb, proj, window,
                                                                radar_options)
            return _analyse_4denvar(b, fg, xb, grid, iv, ensemble, hybrid, vertloc, window, len(fgat), tier=tier,
                                    ntmax=ntmax, eps=eps, max_ext_its=max_ext_its, check_rh=check_rh, write=write,
                                    timings=timings, t0=t0, orthonorm_gradient=orthonorm_gradient,
                                    precondition_cg=precondition_cg,
                                    report_fit=bool(radiances) if report_fit is None else bool(report_fit),
                                    lightning=liv, radar=div, radiance=rterm, radiance_report=rreport, varbc=varbc)
    if multi_inc == 2:   # da_get_innov_vector.inc:185-187
        from . import multi_inc as mi

        iv = mi.read_iv(iv, omb_dir)
    term = FlatObsTerm(iv, xb)
    terms = [term]
    lreport = None
    if lightning is not None:
        from . import lightning_wrfda as lw

        lobs = _read_lightning(lightning, fgat, proj, xb, lightning_options,
                               edge="missing" if multi_inc == 2 else "refuse")
        if fgat is None:
            liv = lw.innovations(lobs, xb, options=lightning_options)
        else:
            liv = lw.innovations_fgat(lobs, [x for x, _ in states], options=lightning_options)
        if multi_inc == 2:
            liv = _stage1_lightning(liv, omb_dir, xb)
        lterm = lw.LightningTerm(liv, xb)   # FGAT: H' about the analysis-time background, as WRFDA
        terms.append(lterm)
        lreport = _lightning_report(liv)
    dreport = None
    if radar is not None:
        from . import radar_wrfda as rw

        div = _radar_innovations(radar, fgat, states, fg, xb, proj, window, radar_options)
        terms.append(rw.RadarTerm(div, xb, with_hydro=cloud))
        dreport = _radar_report(div)
    rterm = rreport = None
    if radiances:
        from . import radiance as rad

        if states is None:
            rterm, rreport = _radiance_term(rad, radiances, xb, fg, proj, crtm, radiance_qc, varbc)
        else:   # FGAT: each slot's radiances against its own first guess, H' on the one increment
            rterm, rreport = _radiance_term_slots(rad, radiances, fgat, states, proj, window, crtm, radiance_qc,
                                                  varbc)
        terms.append(rterm)
    xbu = {k: xb[k] for k in _XBU}
    hu = None
    if ensemble is not None:
        from . import hybrid as hy

        if hybrid is None:
            raise ValueError("an ensemble needs a HybridConfig (hybrid=...) with je_factor")
        if ensemble.shape != (nx, ny, nz):
            raise ValueError(f"the ensemble is on {ensemble.shape}, the first guess on {(nx, ny, nz)}")
        cost = hy.hybrid_cost(b, dict(xbu, ds=xb["ds"], znw=xb["znw"], ptop=xb["ptop"]), terms, ensemble, hybrid,
                              tier=tier, vertloc=vertloc)
        hu = cost.u if tier == "reference" else hy.HybridReferenceU(
            b, cost.u.alpha, hybrid.ensemble(ensemble), xbu, cost.u.jb_factor)
    elif hybrid is not None:
        raise ValueError("a HybridConfig needs an ensemble")
    else:
        cost = VarCost.reference(b, xbu, terms) if tier == "reference" else VarCost.device(b, xbu, terms, tier)
    timings["setup_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    d0 = [np.array(d, dtype=np.float64) for d in cost.d]
    results, cvt = minimise(cost, max_ext_its=max_ext_its, ntmax=ntmax, eps=eps,
                            orthonorm_gradient=orthonorm_gradient, precondition_cg=precondition_cg, write=write)
    if tier != "reference":
        import cupy as cp

        cp.cuda.Stream.null.synchronize()
    timings["minimise_s"] = time.perf_counter() - t1
    fit = _fit(cost, d0, cvt, terms) if (rterm is not None if report_fit is None else report_fit) else {}
    cvt = np.asarray(cvt.get() if hasattr(cvt, "get") else cvt, dtype=np.float64)
    if rterm is not None:
        rreport["j_final"] = results[-1].j_final
        if varbc is not None and rterm.control_size:
            varbc.update(rterm, cvt[cost.cv_u:])
            rreport["varbc_controls"] = int(rterm.control_size)
        cvt = cvt[:cost.cv_u]
    t2 = time.perf_counter()
    if hu is not None:
        xa = hu.apply(cvt)["xa"]
    elif tier == "oracle":
        xa = _device_xa(cost.u, cvt)
    else:
        xa = xa_from_cv(b, xbu, cvt)
    wrf = xatowrf(grid, xb, xa, check_rh=check_rh)
    if cloud:
        wrf.update(add_hydrometeors(fg, xa))
    timings["transfer_s"] = time.perf_counter() - t2
    log = "".join(r.log for r in results)
    return VarResult(log=log, cg=results, cvt=cvt, xa=xa, wrf=wrf, xb=xb, grid=grid, nobs=int(term.mask.sum()),
                     timings=timings, radiance=rreport, fit=fit, lightning=lreport, radar=dreport)


def _analyse_4denvar(b, fg, xb, grid, iv, ensembles, hybrid, vertloc, window, nslots, *, ntmax, eps, max_ext_its,
                     check_rh, write, timings, t0, report_fit=False, tier="reference", lightning=None, radar=None,
                     radiance=None, radiance_report=None, varbc=None, **cg_kw) -> VarResult:
    """:func:`analyse`'s 4DEnVar (:mod:`woof.da.var.envar4d`), after FGAT's innovations.

    The analysis is the static increment plus the ensemble increment of the
    slot at the analysis time (WRFDA's ``ifgat_ana``, ``da_solve.inc``
    1018-1024).  ``radiance``: FGAT's per-slot radiance term, each batch's
    ``H'`` on its own slot's increment, VarBC's block after the alpha
    control variables (``cv_size_jb + cv_size_je``, WRFDA's ``size_jp``),
    its coefficients updated from the solution (``da_varbc_update``).
    """
    from . import envar4d as e4
    from . import fgat as fm
    from .minimise import minimise

    nx, ny, nz = xb["t"].shape
    e4.check_ensembles(ensembles, nslots, (nx, ny, nz))
    ifgat_ana = fm.time_slots(nslots, window["time_window_min"], window["analysis_date"],
                              window["time_window_max"])[1]
    cost = e4.envar_cost(b, xb, iv, ensembles, hybrid, vertloc=vertloc, tier=tier, lightning=lightning,
                         radar=radar, radiance=radiance)
    timings["setup_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    d0 = [np.array(d, dtype=np.float64) for d in cost.d]
    results, cvt = minimise(cost, max_ext_its=max_ext_its, ntmax=ntmax, eps=eps, write=write, **cg_kw)
    if tier != "reference":
        import cupy as cp

        cp.cuda.Stream.null.synchronize()
    timings["minimise_s"] = time.perf_counter() - t1
    fit = _fit(cost, d0, cvt, cost.terms) if report_fit else {}
    cvt = np.asarray(cvt.get() if hasattr(cvt, "get") else cvt, dtype=np.float64)
    if radiance is not None:
        radiance_report["j_final"] = results[-1].j_final
        if varbc is not None and radiance.control_size:
            varbc.update(radiance, cvt[cost.cv_u:])
            radiance_report["varbc_controls"] = int(radiance.control_size)
        cvt = cvt[:cost.cv_u]
    t2 = time.perf_counter()
    xa = cost.slot_xa(cvt, ifgat_ana - 1)
    wrf = xatowrf(grid, xb, xa, check_rh=check_rh)
    if b.hydro_keys:
        wrf.update(add_hydrometeors(fg, xa))
    timings["transfer_s"] = time.perf_counter() - t2
    return VarResult(log="".join(r.log for r in results), cg=results, cvt=cvt, xa=xa, wrf=wrf, xb=xb, grid=grid,
                     nobs=sum(int(np.sum(getattr(t, "parts", [t])[0].mask)) for t in cost.term.terms),
                     timings=timings, fit=fit, lightning=_lightning_report(lightning) if lightning is not None else None,
                     radar=_radar_report(radar) if radar is not None else None, radiance=radiance_report)


def _hybrid4d_increment(u, cv, how: str) -> dict:
    """Hybrid 4D-Var's analysis increment from ``U``'s part of ``xhat``
    (:class:`~woof.da.var.hybrid.HybridReferenceU`): with ``how = "add"``
    the static plus the ensemble increment (``u.apply``, the increment the
    TL model started from); with ``"wrfda"`` the static only, as
    ``da_solve.inc:1030-1033``'s var4d branch leaves ``grid%xa``
    (``da_transform_vtox`` on ``xhat(1:size_jb)``; ``da_transform_vpatox``
    fills ``xa_ens``, which nothing adds), then ``da_transform_xtoxa``."""
    from . import reference as ref

    if how == "add":
        return u.apply(cv)["xa"]
    static, _, _ = u.split(cv)
    return ref.xtoxa(static, u.xb, u.xb["c1h"], u.xb["c2h"])


def _analysis_state(start: FirstGuess, wrf: dict) -> FirstGuess:
    """``start`` with :data:`WRF_FIELDS` replaced by the analysis's (WRFDA's
    ``grid`` after ``da_transfer_xatowrf``): what an outer loop's nonlinear
    rerun starts from.  ``path`` stays ``start``'s, whose file does not hold
    this state; :func:`write_analysis_file` writes it
    (``write_analysis_file(state, state.fields, out)``)."""
    fields = dict(start.fields)
    for k in WRF_FIELDS + tuple(n for n in HYDRO_FIELDS if n in wrf):
        fields[k] = np.array(wrf[k], dtype=np.float64)
    return FirstGuess(path=start.path, fields=fields, attrs=dict(start.attrs), times=start.times)


def _analyse_with_rtm_emulator(kw: dict) -> VarResult:
    """:func:`analyse` with every CRTM call through :mod:`woof.rtm.emulator`, and its receipt."""
    from woof.rtm.emulator import refuse_in_exact_mode, wrap

    refuse_in_exact_mode()
    artefact = kw.pop("rtm_emulator")
    options = dict(kw.pop("rtm_emulator_options") or {})
    if not kw.get("radiances"):
        raise ValueError("rtm_emulator emulates CRTM for radiances; there are none (radiances=...)")
    sensors = sorted({r.sensor for r in kw["radiances"]})
    kw["crtm"], ops = wrap(kw["crtm"], artefact, sensors=sensors, **options)
    try:
        result = analyse(**kw)
    finally:
        for op in ops:
            op.close()
    receipts = [op.emulator_receipt() for op in ops]
    if result.radiance is not None:
        result.radiance["rtm_emulator"] = receipts[0] if len(receipts) == 1 else receipts
    return result


def _analyse_var4d(b, fg, xb, grid, obs, fgat, proj, window, var4d, *, max_ext_its, ntmax, eps, check_rh,
                   landuse_table, write, timings, t0, report_fit=False, lightning=None, lightning_options=None,
                   radar=None, radar_options=None, omb_dir=None, radiances=None, crtm=None, radiance_qc=None, varbc=None, ensemble=None,
                   hybrid=None, vertloc=None, **cg_kw) -> VarResult:
    """:func:`analyse`'s 4D-Var: :func:`woof.da.var.outer4d.outer_loops` with
    WRFDA's pieces (after :func:`_fgat_refusals`).

    Loop 1 is the one-loop 4D-Var: the increment transferred about
    ``first_guess`` (``fg``/``xb``/``grid``), the slots ``fgat``'s.  Loop
    ``it > 1`` reruns ``var4d.nl_model`` from the previous loop's analysis
    (:func:`_analysis_state`), and everything (``U``'s background, the
    transfer about the window's start, each slot's innovations, QC and
    ``H'``, the analysis) is about that run: its slot 1 is the start, as
    WRFDA's var4d ``da_get_innov_vector`` leaves slot 1's state in ``grid``.
    The observations are read once; each loop recomputes the innovations
    and QC from them (WRFDA carries the previous loop's QC flags, see
    docs/var.md).  ``report_fit``: :func:`_fit` of the last loop (its
    innovations, about the last rerun, and its own ``xhat``).  ``omb_dir``
    (``multi_inc = 2``): loop 1's innovations, QC and errors replaced from its
    ``gts_omb`` files, as WRFDA's ``da_get_innov_vector`` does after each slot.

    Radiances are binned into the
    slots by time, each slot's against its own state
    (:func:`~woof.da.var.radiance.radiance_term_slots`), and join the
    :class:`~woof.da.var.fourd.FourDObsTerm`: ``H'`` of slot ``n`` reads the
    TL model's perturbation at slot ``n``.  VarBC's block is one set of
    coefficients for the window.

    The hybrid (``ensemble``, ``hybrid``): ``U`` is
    :class:`~woof.da.var.hybrid.HybridReferenceU` about each loop's start,
    the control ``[v_s, alpha, VarBC]`` as WRFDA's ``[jb, je, jp]``; its
    ``apply`` (static plus ensemble increment, ``xtoxa``) is what the TL
    model starts from (``da_transform_vtoy.inc:45-50``).  Each loop's
    analysis holds the ensemble increment with ``var4d.hybrid_increment =
    "add"``, the static one only with ``"wrfda"`` (``da_solve.inc:1030-1033``).
    """
    cloud = {"cloud_cv_options": b.cloud_cv_options} if getattr(b, "hydro", ()) else {}
    from . import fgat as fm
    from .cost import ReferenceU, VarCost
    from .fourd import FourDObsTerm
    from .outer4d import Trajectory, outer_loops

    paths = [obs] if isinstance(obs, (str, Path)) else list(obs)
    wobs = fm.read_obs_ascii_fgat(paths, proj, **window)
    nslots = len(fgat)
    lobs = None
    if lightning is not None:
        lobs = _read_lightning(lightning, fgat, proj, xb, lightning_options,
                               edge="refuse" if omb_dir is None else "missing")
    lbc_end = None
    if var4d.lbc:
        # var4d_lbc: fg02 read once and held for every loop (da_wrfvar_init2.inc:230-257), the end's U
        # about it (da_transform_vtoy.inc:54-75), the model's end coupled about it
        fge = var4d.lbc_first_guess
        fge = fge if isinstance(fge, FirstGuess) else read_first_guess(fge)
        ((xbe, gride),) = _slot_states([fge], xb, proj, landuse_table=landuse_table,
                                        what="var4d_lbc's end-of-window first guess")
        lbc_end = (xbe, gride, ReferenceU(b, {k: xbe[k] for k in _XBU}))
        if callable(getattr(var4d.model, "set_lbc_end", None)):
            var4d.model.set_lbc_end(fge.fields)
    jc_coef = None
    if var4d.jcdfi is not None and var4d.jcdfi.active:
        # jcdfi_init_coef over the run (the window), at the TL model's time step
        from .fourd import check_var4d_bins
        from .jcdfi import jc_coefficients
        bins = check_var4d_bins(window["time_window_min"], window["time_window_max"], nslots,
                                var4d_bin=var4d.var4d_bin, time_step=var4d.time_step)
        jc_coef = jc_coefficients(bins["var4d_bin"] * (nslots - 1), var4d.time_step, var4d.jcdfi.nfilter,
                                  var4d.jcdfi.cutoff_seconds)
    clock = {"setup1_s": 0.0, "setup_s": 0.0, "transfer_s": 0.0, "nl_model_s": 0.0}
    last: dict = {}

    def setup(it, trajectory):
        t = time.perf_counter()
        if it == 1:
            start, (xb0, grid0) = fg, (xb, grid)
            slots = list(trajectory.slots)
            if radar is not None:   # each slot's background rain is in its fall speed
                slots = [f if isinstance(f, FirstGuess) else read_first_guess(f, hydrometeors=True) for f in slots]
        else:
            slots = [f if isinstance(f, FirstGuess) else read_first_guess(
                f, hydrometeors=bool(cloud) or radar is not None) for f in trajectory.slots]
            if len(slots) != nslots:
                raise ValueError(f"outer loop {it}: the rerun has {len(slots)} slot states, the window {nslots}")
            try:
                fm.check_fgat(nslots, [fm.first_guess_time(f) for f in slots],
                              time_window_min=window["time_window_min"], time_window_max=window["time_window_max"])
            except ValueError as exc:
                raise ValueError(f"outer loop {it}: the rerun's slots: {exc}") from None
            start = slots[0]
        if radar is not None:
            rain = ["QRAIN" in s.fields for s in slots]
            if last.setdefault("rain", rain) != rain:
                raise ValueError(f"outer loop {it}: radar needs the rerun's QRAIN, which the slots before it had")
        states = _slot_states(slots, xb, proj, landuse_table=landuse_table,
                              what="FGAT slot" if it == 1 else f"outer loop {it}: slot")
        if it > 1:
            xb0, grid0 = states[0]   # the rerun's start (WRFDA leaves slot 1 in grid)
        iv = fm.innovations_fgat(wobs, [x for x, _ in states])
        liv = None
        if lobs is not None:
            from . import lightning_wrfda as lw

            liv = lw.innovations_fgat(lobs, [x for x, _ in states], options=lightning_options)
        if omb_dir is not None:   # multi_inc = 2 (one outer loop): da_get_innov_vector.inc:185-187
            from . import multi_inc as mi

            iv = mi.read_iv(iv, omb_dir)
            if liv is not None:
                liv = _stage1_lightning(liv, omb_dir, xb)
        if liv is not None:
            last["lightning"] = _lightning_report(liv)
        div = None
        if radar is not None:
            div = _radar_innovations(radar, slots, states, start, xb0, proj, window, radar_options)
            last["radar"] = _radar_report(div)
        if it > 1 and var4d.base_rtol is not None and callable(getattr(var4d.model, "check_base", None)):
            var4d.model.check_base(states, rtol=var4d.base_rtol)
        jc = {} if jc_coef is None else {"jcdfi": var4d.jcdfi, "jc_coef": jc_coef}
        rterm = None
        if radiances:
            from . import radiance as rad

            # WRFDA per outer loop (da_get_innov_vector.inc:200-224): the innovations, VarBC's
            # cold start (warm channels skipped) and bias with the coefficients so far, the QC;
            # the preconditioning in loop 1 only; a pixel missing in an earlier loop stays missing
            op = crtm[it - 1] if isinstance(crtm, (list, tuple)) else crtm
            rterm, last["radiance"] = _radiance_term_slots(rad, radiances, slots, states, proj, window, op,
                                                           radiance_qc, varbc, precondition=it == 1,
                                                           missing=last.get("radiance_missing"))
            last["radiance_missing"] = [b.extra["not_monotonic"] if m is None else (m | b.extra["not_monotonic"])
                                        for b, m in zip(rterm.batches, last.get("radiance_missing")
                                                        or [None] * len(rterm.batches))]
        term = FourDObsTerm(iv, states, (xb0, grid0), model=var4d.model, press=var4d.press, ph=var4d.ph,
                            **({"lightning": liv} if liv is not None else {}),
                            **({} if div is None else {"radar": div}),
                            **({} if lbc_end is None else {"lbc_end": lbc_end}),
                            **({} if rterm is None else {"radiance": rterm}),
                            **cloud, **jc)
        xbu = {k: xb0[k] for k in _XBU}
        if ensemble is None:
            cost = VarCost.reference(b, xbu, [term])
        else:   # hybrid 4D-Var: U about this loop's start, alpha after the static control
            from . import hybrid as hy

            cost = hy.hybrid_cost(b, dict(xbu, ds=xb0["ds"], znw=xb0["znw"], ptop=xb0["ptop"]), [term], ensemble,
                                  hybrid, vertloc=vertloc)
        last["cost"] = cost
        clock["setup_s" if it > 1 else "setup1_s"] += time.perf_counter() - t
        return cost, (start, xb0, grid0, xbu, term)

    def update(it, context, xhat):
        t = time.perf_counter()
        start, xb0, grid0, xbu, term = context
        cv_u = last["cost"].cv_u
        xhat = np.asarray(xhat, dtype=np.float64)
        if ensemble is None:
            xa = xa_tl = xa_from_cv(b, xbu, xhat[:cv_u])
        else:
            xa = _hybrid4d_increment(last["cost"].u, xhat[:cv_u], var4d.hybrid_increment)
            # the last TL call started from the hybrid increment (static + ensemble) whatever the
            # analysis keeps (da_transform_vtoy.inc:45-50); its table perturbation follows that
            xa_tl = xa if var4d.hybrid_increment == "add" else _hybrid4d_increment(
                last["cost"].u, xhat[:cv_u], "add")
        wrf = xatowrf(grid0, xb0, xa, check_rh=check_rh, var4d=True)
        if cloud:
            wrf.update(add_hydrometeors(start, xa))
        last.update(xa=xa, wrf=wrf, xhat_jl=xhat[cv_u:cv_u + term.control_size] if lbc_end is not None else None)
        if varbc is not None and getattr(term, "radiance", None) is not None and lbc_end is None \
                and term.control_size:
            # da_varbc_update after every outer loop (da_solve.inc:1090) with that loop's xhat
            # (not cvt), pred_use 0 -> 1 where nobs >= varbc_nobsmin; VARBC.out_NN before the last
            varbc.update(term.radiance, xhat[cv_u:cv_u + term.control_size])
            last.setdefault("varbc_loops", []).append(
                {k: [(c.channel, c.pred_use.tolist(), c.param.tolist()) for c in inst.channels if c.npred > 0]
                 for k, inst in varbc.instruments.items()})
        state = _analysis_state(start, wrf) if it < max_ext_its else None
        if state is not None and callable(getattr(var4d.model, "boundary_increment", None)):
            # da_transfer_xatowrf.inc:665-727: the last TL call's table
            # perturbation (da_minimise_cg.inc:258, this loop's xhat) joins
            # the tables; the TL model's now, the nonlinear run's from
            # state.lbc_increment (a run sharing the model's window has it)
            from . import transfer4d as t4
            # (the hydrometeors have no tables: g_qv only)
            x0 = {k: np.asarray(xa_tl[k], dtype=np.float64) for k in ("u", "v", "t", "q", "psfc")}
            g0 = t4.xa_to_tl(x0, xb0, grid0, press=var4d.press, ph=var4d.ph)
            # var4d_lbc: the tendencies run toward this loop's own end (its xhat's Jl part)
            ge = term.end_tl(last["xhat_jl"]) if lbc_end is not None else None
            inc = (var4d.model.boundary_increment(g0, ge) if ge is not None
                   else var4d.model.boundary_increment(g0))
            if inc and xa_tl is not xa and var4d.write_increments:
                # WRFDA with write_increments (da_transfer_xatoanalysis.inc:24-27): the value tables
                # are rewritten from the written static-only analysis (da_transfer_xatowrftl.inc:282),
                # the tendencies stay the hybrid TL call's
                xs = {k: np.asarray(xa[k], dtype=np.float64) for k in ("u", "v", "t", "q", "psfc")}
                values = var4d.model.boundary_increment(t4.xa_to_tl(xs, xb0, grid0, press=var4d.press,
                                                                    ph=var4d.ph))
                inc = {k: (v if k.endswith("_t") else values[k]) for k, v in inc.items()}
            if inc:
                var4d.model.add_boundary_increment(inc)
                state.lbc_increment = inc
        clock["transfer_s"] += time.perf_counter() - t
        return state

    def nl_model(it, state):
        t = time.perf_counter()
        run = var4d.nl_model(it, state)
        clock["nl_model_s"] += time.perf_counter() - t
        return run

    t1 = time.perf_counter()
    results, cvt, _, context = outer_loops(
        setup, update, Trajectory(slots=list(fgat)), max_ext_its=max_ext_its,
        nl_model=nl_model if var4d.nl_model is not None else None, model=var4d.model, ntmax=ntmax, eps=eps,
        write=write, **cg_kw)
    total = time.perf_counter() - t1
    timings["setup_s"] = (t1 - t0) + clock["setup1_s"]
    timings["minimise_s"] = total - sum(clock.values())
    timings["transfer_s"] = clock["transfer_s"]
    if max_ext_its > 1:
        timings["outer_setup_s"] = clock["setup_s"]
        timings["nl_model_s"] = clock["nl_model_s"]
    _, xb0, grid0, _, term = context
    log = "".join(r.log for r in results)
    fit = _fit(last["cost"], [term.d], results[-1].xhat, [term]) if report_fit else {}
    cvt = np.asarray(cvt, dtype=np.float64)
    lbc = None
    if lbc_end is not None:
        # ana02 (da_solve.inc:1137-1150): fg02 plus U_end of cvt's end part, of the last loop's xhat's,
        # or (WRFDA as it runs: Var4D's docstring) of nothing
        xbe, gride, _ = lbc_end
        cv_u = last["cost"].cv_u
        v = {"total": cvt[cv_u:cv_u + term.control_size], "last": last["xhat_jl"],
             "wrfda": np.zeros(term.control_size)}[var4d.lbc_end_increment]
        x6a = term.end_increment(v)
        wrf = ({k: np.array(fge.fields[k], dtype=np.float64) for k in WRF_FIELDS if k in fge.fields}
               if var4d.lbc_end_increment == "wrfda" else xatowrf(gride, xbe, x6a, check_rh=check_rh, var4d=True))
        lbc = {"first_guess": fge, "cv": np.array(v), "xa": x6a, "increment": var4d.lbc_end_increment, "wrf": wrf}
    rreport = last.get("radiance")
    if rreport is not None:
        cv_u = last["cost"].cv_u
        rreport["j_final"] = results[-1].j_final
        if varbc is not None and lbc_end is None and term.control_size:
            # the coefficients were updated after each loop (update above)
            rreport["varbc_controls"] = int(term.control_size)
            rreport["varbc_loops"] = last.get("varbc_loops", [])
        if lbc_end is None:
            cvt = cvt[:cv_u]   # U's part (VarBC's block is in the coefficients now)
    return VarResult(log=log, cg=results, cvt=cvt, xa=last["xa"], wrf=last["wrf"],
                     xb=xb0, grid=grid0, nobs=int(term.mask[:getattr(term, "nconv", term.mask.size)].sum()),
                     timings=timings, fit=fit, radiance=rreport, lightning=last.get("lightning"), radar=last.get("radar"),
                     lbc=lbc)


def _cloud_cv(be_config, obs, *, var4d, hybrid, multi_inc) -> bool:
    """Whether ``be_config`` turns the hydrometeor control variables on, after what they refuse."""
    on = be_config is not None and be_config.cloud_cv_options != 0
    if getattr(hybrid, "alpha_hydrometeors", False) and not on:
        raise ValueError("alpha_hydrometeors needs cloud_cv_options 2 or 3 (with 0 WRFDA drops the increments)")
    pseudo = getattr(obs, "types", {}).get("pseudo")
    if not on:
        if pseudo is not None and pseudo.extra.get("q_from") is not None:   # da_setup_obs_structures.inc:258
            raise ValueError(f"cloud_cv_options must be 2 or 3 for pseudo_var = {pseudo.extra['q_from'][0]}")
        return False
    if multi_inc:
        raise NotImplementedError("cloud_cv_options with multi_inc is not ported")
    return True


def _lightning_refusals(lightning, fgat) -> None:
    """One lightning source for 3D-Var, one per slot with ``fgat`` (WRFDA's ``ob.lightning`` / ``obNN.lightning``)."""
    from .obs_wrfda import WrfdaObs

    single = isinstance(lightning, (str, Path, WrfdaObs)) or not isinstance(lightning, (list, tuple))
    if fgat is None:
        if not single:
            raise ValueError("3D-Var takes one lightning file (WRFDA's ob.lightning); one per slot is FGAT's")
    elif isinstance(lightning, WrfdaObs):
        if lightning.plocal is None or len(lightning.plocal["lightning"]) - 1 != len(fgat):
            raise ValueError(f"FGAT/4D-Var lightning needs {len(fgat)} slots (plocal)")
    elif single or len(lightning) != len(fgat):
        raise ValueError(f"FGAT/4D-Var needs one lightning file per slot (ob01.lightning ..), {len(fgat)} here")


def _radar_refusals(radar, fgat, *, var4d, multi_inc, options=None, cloud=True, loops=1) -> None:
    """One radar file for 3D-Var, one per slot with ``fgat`` (WRFDA's ``ob.radar`` / ``obNN.radar``)."""
    if multi_inc:
        raise NotImplementedError("radar observations with multi_inc are not ported")
    if loops > 1 and options is not None:
        if options.use_rqv:
            raise NotImplementedError("humidity retrieved from radar with several outer loops is not ported: WRFDA "
                                      "recomputes which levels it observes in each loop")
        if options.use_rhv and var4d is not None:
            raise NotImplementedError("hydrometeors retrieved from radar with several 4D-Var outer loops are not "
                                      "ported (WRFDA keeps the first loop's retrieval)")
    if options is not None and options.use_rhv and not cloud:
        raise ValueError("hydrometeors retrieved from radar (use_rhv) need hydrometeor control variables: "
                         "cloud_cv_options 2 or 3 (WRFDA runs without them and changes nothing)")
    many = isinstance(radar, (list, tuple)) and bool(radar) and not hasattr(radar[0], "reports")
    if fgat is None and many:
        raise ValueError("3D-Var takes one radar file (WRFDA's ob.radar); one per slot is FGAT's")
    if fgat is not None and (not many or len(radar) != len(fgat)):
        raise ValueError(f"FGAT needs one radar file per slot (ob01.radar ..), {len(fgat)} here")


def _radar_innovations(radar, fgat, states, fg, xb, proj, window, options):
    """3D-Var's radar innovations, or FGAT's slot by slot (``states``: each slot's ``(xb, grid)``)."""
    from . import radar_wrfda as rw

    if fgat is None:
        return rw.innovations(rw.radar_obs(radar, proj, **window), rw.radar_background(fg, xb), options=options)
    return rw.innovations_fgat(rw.radar_obs_fgat(radar, proj, **window),
                               rw.radar_backgrounds(fgat, [x for x, _ in states], fg, xb), options=options)


def _radar_report(div) -> dict:
    from .radar_wrfda import BELOW_MODEL_SURFACE, FAILS_ERROR_MAX, QRRC, RHV

    t = div.types["radar"]
    inside = t.extra["height_qc"] != BELOW_MODEL_SURFACE
    used = {v: (t.fields[v].qc >= 0) & inside for v in ("rv",) + RHV + ("rqv",) if v in t.fields}
    out = {"reports": int(t.nlocal), "ntotal": int(div.ntotal["radar"]), "levels": int(inside.size),
           "outside_column": int((~inside).sum()), **{v: {"used": int(u.sum())} for v, u in used.items()}}
    if "rqv" in t.fields:
        dry = used["rqv"] & (t.extra["ob_null"] > 0)
        out["rqv"].update(moistened=int((used["rqv"] & ~dry).sum()), dried=int(dry.sum()))
    out["rv"].update(fails_error_max=int((t.fields["rv"].qc == FAILS_ERROR_MAX).sum()),
                     with_fall_speed=int((used["rv"] & (t.extra["model_qrn"] * 1000.0 > QRRC)).sum()))
    return out


def _stage1_lightning(liv, omb_dir, xb):
    """``multi_inc = 2``: the lightning innovations with stage 1's values, QC and errors."""
    from . import lightning_wrfda as lw
    from . import multi_inc as mi

    liv = mi.read_iv(liv, omb_dir)
    lw.check_edges(liv, xb)
    return liv


def _read_lightning(lightning, fgat, proj, xb, options, *, edge: str = "refuse"):
    """The lightning reports, read against ``xb`` (the analysis-time first guess, as WRFDA reads them)."""
    from . import lightning_wrfda as lw
    from .obs_wrfda import WrfdaObs

    if isinstance(lightning, WrfdaObs):
        return _lightning_use(lightning, options)
    if fgat is None:
        return lw.lightning_obs(lightning, proj, xb, options=options, edge=edge)
    return lw.lightning_obs_fgat(list(lightning), proj, xb, options=options, edge=edge)


def _lightning_use(lobs, options):
    """Prebuilt lightning observations under ``options``: the ``use_*`` switches apply to a copy (a field
    switched off is not used, as at read time); the options that make the pseudo-observations
    (``min_flashrate``, ``lightning_min_rh``) apply only when the file is read, so prebuilt observations
    refuse values other than the defaults."""
    import copy

    from . import lightning_wrfda as lw
    from .obs_wrfda import MISSING_DATA

    if options is None:
        return lobs
    d = lw.LightningOptions()
    for k in ("min_flashrate", "lightning_min_rh"):
        if getattr(options, k) != getattr(d, k):
            raise ValueError(f"{k} applies when the lightning file is read: pass it to lightning_obs(), "
                             "or pass the file")
    off = [v for v in lw.FIELDS if not getattr(options, f"use_{v}")]
    if not off:
        return lobs
    out = copy.deepcopy(lobs)
    for v in off:
        out.types["lightning"].fields[v].qc[...] = MISSING_DATA
    return out


def _lightning_report(liv) -> dict:
    from .lightning_wrfda import FAILS_ERROR_MAX, FIELDS

    t = liv.types["lightning"]
    out = {"reports": int(t.nlocal), "ntotal": int(liv.ntotal.get("lightning", t.nlocal))}
    for v in FIELDS:
        qc = t.fields[v].qc
        out[v] = {"used": int((qc >= 0).sum()), "fails_error_max": int((qc == FAILS_ERROR_MAX).sum())}
    return out


def _fgat_refusals(obs, fgat, first_guess, *, window_minutes, time_window, max_ext_its, radiances, xb_override,
                   ensemble, hybrid, var4d=None, tier="reference", crtm=None):
    """What FGAT (and 4D-Var) refuses, from the arguments and the files'
    headers alone (``Times``, global attributes, variable names): no field
    and no ``be.dat`` is read."""
    import types

    from . import fgat as fm

    if var4d is not None:
        end = [var4d.lbc_first_guess] if var4d.lbc and var4d.lbc_first_guess is not None else []
        _var4d_refusals(var4d, tier, [first_guess, *fgat, *end], max_ext_its=max_ext_its)

    if radiances and isinstance(crtm, (list, tuple)) and (var4d is None or len(crtm) != max_ext_its):
        raise ValueError(f"crtm is a list of {len(crtm)} operators: one per 4D-Var outer loop "
                         f"({max_ext_its if var4d is not None else 'not 4D-Var'})")
    if ensemble is not None or hybrid is not None:
        if ensemble is None or hybrid is None:
            raise ValueError("the hybrid needs both an ensemble and a HybridConfig (hybrid=...)")
        if var4d is not None:
            _hybrid4d_refusals(ensemble, hybrid, var4d)
        else:
            _ensemble_slots(ensemble, hybrid, len(fgat))
    if xb_override is not None:
        raise ValueError("xb_override replaces the analysis-time background only; it is not FGAT's slots")
    window = obs_window(types.SimpleNamespace(times=fm.first_guess_time(first_guess)), window_minutes)
    if time_window is not None:
        window.update(time_window_min=time_window[0], time_window_max=time_window[1])
    paths = [obs] if isinstance(obs, (str, Path)) else list(obs)
    fm.check_fgat(len(paths), [fm.first_guess_time(f) for f in fgat], time_window_min=window["time_window_min"],
                  time_window_max=window["time_window_max"], max_ext_its=1 if var4d is not None else max_ext_its,
                  analysis_date=window["analysis_date"])
    if var4d is not None:
        from .fourd import check_var4d_bins
        from .obs_wrfda import _date_minutes

        if abs(_date_minutes(window["analysis_date"]) - _date_minutes(window["time_window_min"])) >= 0.1:
            raise ValueError(f"4D-Var: the first guess is at {window['analysis_date'][:19]}, not at the window's "
                             f"start {window['time_window_min'][:19]} (the TL model starts from the analysis)")
        if var4d.lbc:
            te = fm.first_guess_time(var4d.lbc_first_guess)
            if abs(_date_minutes(te) - _date_minutes(window["time_window_max"])) >= 0.1:
                raise ValueError(f"4D-Var var4d_lbc: the end-of-window first guess (fg02) is at {te[:19]}, not at "
                                 f"the window's end {window['time_window_max'][:19]}")
        bins = check_var4d_bins(window["time_window_min"], window["time_window_max"], len(fgat),
                                var4d_bin=var4d.var4d_bin, time_step=var4d.time_step)
        uneven = getattr(var4d.model, "slot_steps", None) is not None   # the model's own steps (adaptive)
        if uneven and var4d.jcdfi is not None and var4d.jcdfi.active:
            raise NotImplementedError("4D-Var: var4d.jcdfi with an adaptive time step: WRF's digital-filter "
                                      "weights (dfcoef) are for equal steps")
        if uneven:
            at = var4d.model.slot_seconds
            if any(abs(t - n * bins["var4d_bin"]) > 1e-3 for n, t in enumerate(at)):
                raise ValueError(f"4D-Var: the window model's slots are at {list(at)} s, not every var4d_bin = "
                                 f"{bins['var4d_bin']} s")
        sps = None if uneven else getattr(var4d.model, "sps", None)
        if sps is not None and bins["steps_per_bin"] is not None and sps != bins["steps_per_bin"]:
            raise ValueError(f"4D-Var: the window model reads a slot every {sps} steps, but var4d_bin / time_step "
                             f"= {bins['var4d_bin']} / {var4d.time_step} = {bins['steps_per_bin']}")


def _hybrid4d_refusals(ensemble, hybrid, var4d) -> None:
    """What hybrid 4D-Var (``var4d`` with an ensemble) refuses, before anything is read."""
    # var4d.hybrid_increment is checked for every 4D-Var in _var4d_refusals
    if isinstance(ensemble, (list, tuple)) or hybrid.use_4denvar:
        # WRFDA reads use_4denvar only outside var4d (da_transform_vtoy.inc:185,207): the TL model
        # carries the one ensemble increment at the window's start through the window
        raise ValueError("4D-Var takes one ensemble at the window's start (the TL model carries its increment); "
                         "use_4denvar and a list of ensembles per slot are 4DEnVar's (no var4d)")
    if var4d.lbc:
        raise NotImplementedError("hybrid 4D-Var with var4d_lbc is not ported (WRFDA's end-of-window vtox reads "
                                  "the alpha block past cv(jl_start:jl_end); no oracle lane)")
    hybrid.check()


def _ensemble_slots(ensemble, hybrid, nslots: int | None) -> list | None:
    """The hybrid's ensembles by time slot: one per slot with ``use_4denvar``
    (FGAT's slots, WRFDA's ``ep01`` .. ``epNN``), else None (one ensemble
    for every slot, or 3D-Var).  Refuses the other combinations."""
    many = isinstance(ensemble, (list, tuple))
    if hybrid.use_4denvar and nslots is not None:
        if not many:
            raise ValueError("4DEnVar (use_4denvar) needs one ensemble per time slot: ensemble=[ep01, ..., epNN]")
        from .envar4d import check_ensembles

        check_ensembles(ensemble, nslots)
        return list(ensemble)
    if many:
        raise ValueError("a list of ensembles (one per time slot) is 4DEnVar's: set HybridConfig(use_4denvar=True) "
                         "and give the FGAT slots")
    return None


def _var4d_refusals(var4d, tier, first_guesses, *, max_ext_its: int = 1) -> None:
    """4D-Var's refusals from the options and the first guesses' headers.

    Where each of the 4D-Var plan's refusals is enforced:

    - here, before anything is read: a device ``tier`` (the 4D-Var term is
      host binary64 and has no device-tier comparison yet), ``press`` and
      ``ph`` values, ``HYBRID_OPT > 0`` and a first guess without ``DN``;
    - here too: more than one outer loop without ``var4d.nl_model`` (or with
      a TL model that cannot be relinearised);
    - :func:`_fgat_refusals` (also before reading): radiances with more
      than one outer loop, ``xb_override``, a first guess not at the window's
      start, and :func:`~woof.da.var.fourd.check_var4d_bins` (WRFDA's
      ``var4d_bin`` and ``time_step`` rules, the slot count);
    - :func:`_analyse_var4d`, in each outer loop after the first: a rerun
      whose slots are not at the slot times, off the projection or shape;
    - :class:`~woof.da.var.fourd.FourDObsTerm` (after the files are read):
      :func:`~woof.da.var.transfer4d.check_supported` again on the read
      states (the ``c1``..``c4`` coefficients themselves, ``DN``, binary64,
      at least 2 points each way);
    - not options of :func:`analyse` at all, so nothing can ask for them:
      rain observations (``use_rainobs``);
    - here: ``var4d.lbc`` without ``var4d.lbc_first_guess`` (or the
      reverse), an unknown ``lbc_end_increment``, and a window model whose
      boundary is not WRFDA's tables (``lbc="wrfda"``); in
      :func:`_fgat_refusals`, ``fg02`` not at the window's end;
      ``var4d.jcdfi`` (:class:`~woof.da.var.jcdfi.JcDFI`, which refuses
      WRFDA's own bad values) without ``var4d.time_step`` or with a TL
      model that has no ``tl_jcdfi``.
    - ``multi_inc`` is an option of :func:`analyse` (:func:`_multi_inc_refusals`).
    - :func:`_hybrid4d_refusals` (from :func:`_fgat_refusals`): the hybrid with
      ``use_4denvar`` or a list of ensembles, with ``var4d.lbc``, and
      :meth:`~woof.da.var.hybrid.HybridConfig.check`'s. An unknown
      ``var4d.hybrid_increment`` is refused here, with or without an ensemble.
    """
    from . import transfer4d as t4
    from .jcdfi import JcDFI

    if var4d.jcdfi is not None:
        if not isinstance(var4d.jcdfi, JcDFI):
            raise TypeError(f"var4d.jcdfi must be a woof.da.var.jcdfi.JcDFI, not {type(var4d.jcdfi).__name__}")
        if var4d.jcdfi.active:
            if var4d.time_step is None:
                raise ValueError("var4d.jcdfi: the digital filter's weights need var4d.time_step (WRFDA's "
                                 "time_step, the TL model's step)")
            if not callable(getattr(var4d.model, "tl_jcdfi", None)):
                raise TypeError(f"var4d.jcdfi: {type(var4d.model).__name__} has no tl_jcdfi (the TL model's "
                                "digital-filter accumulation)")

    if tier != "reference":
        raise NotImplementedError(f"4D-Var with tier={tier!r}: the 4D-Var observation term runs on the host in "
                                  "binary64 and has no device-tier comparison yet; use tier='reference'")
    if var4d.press not in t4._PRESS:
        raise ValueError(f"var4d.press must be one of {t4._PRESS}, not {var4d.press!r}")
    if var4d.ph not in t4._PH:
        raise ValueError(f"var4d.ph must be one of {t4._PH}, not {var4d.ph!r}")
    if max_ext_its < 1:
        raise ValueError(f"max_ext_its must be >= 1, not {max_ext_its}")
    from .fourd import HYBRID_INCREMENTS

    if var4d.hybrid_increment not in HYBRID_INCREMENTS:
        raise ValueError(f"var4d.hybrid_increment must be one of {HYBRID_INCREMENTS}, "
                         f"not {var4d.hybrid_increment!r}")
    if var4d.lbc:
        if var4d.lbc_first_guess is None:
            raise ValueError("4D-Var var4d_lbc needs var4d.lbc_first_guess: the first guess at the window's end "
                             "(WRFDA's fg02), about which the end-of-window boundary perturbation is made")
        from .fourd import LBC_END_INCREMENTS

        if var4d.lbc_end_increment not in LBC_END_INCREMENTS:
            raise ValueError(f"var4d.lbc_end_increment must be one of {LBC_END_INCREMENTS}, "
                             f"not {var4d.lbc_end_increment!r}")
        if callable(getattr(var4d.model, "set_lbc_end", None)):
            if getattr(var4d.model, "lbc", "wrfda") != "wrfda":
                raise ValueError(f"4D-Var var4d_lbc perturbs WRFDA's boundary tables; the window model has "
                                 f"lbc={var4d.model.lbc!r}, not 'wrfda'")
        elif type(var4d.model).__name__ != "IdentityModel":
            raise TypeError(f"4D-Var var4d_lbc: {type(var4d.model).__name__} has no set_lbc_end(fields), so the "
                            "end-of-window boundary perturbation would not reach its boundary")
    elif var4d.lbc_first_guess is not None:
        raise ValueError("var4d.lbc_first_guess is set but var4d.lbc is False")
    if max_ext_its > 1:
        if var4d.nl_model is None:
            raise NotImplementedError(f"4D-Var with max_ext_its = {max_ext_its} needs var4d.nl_model: WRFDA reruns "
                                      "the nonlinear model from the updated analysis in every outer loop "
                                      "(da_nl_model), and there is no nonlinear model to rerun without one")
        if not callable(getattr(var4d.model, "relinearise", None)):
            raise TypeError(f"4D-Var with max_ext_its = {max_ext_its}: {type(var4d.model).__name__} has no "
                            "relinearise(trajectory), so its TL and AD would stay on loop 1's trajectory")
    for f in first_guesses:
        attrs, names = _header(f)
        if int(attrs.get("HYBRID_OPT", 0)) > 0:
            raise NotImplementedError(f"4D-Var: {_name(f)} has HYBRID_OPT = {attrs['HYBRID_OPT']}; WRFDA's TL "
                                      "transfer assumes terrain-following eta (hybrid_opt <= 0)")
        if names is not None and "DN" not in names:
            raise ValueError(f"4D-Var: {_name(f)} has no DN, which da_transfer_xatowrftl integrates with")


def _multi_inc_refusals(multi_inc, omb_dir, *, max_ext_its, radiances, ensemble, hybrid, xb_override,
                        lightning_options=None, var4d=None, lightning=None) -> None:
    """What ``multi_inc`` refuses, before anything is read."""
    if multi_inc not in (0, 1, 2):
        raise ValueError(f"multi_inc must be 0, 1 or 2, not {multi_inc!r}")
    if not multi_inc:
        return
    if omb_dir is None:
        raise ValueError(f"multi_inc = {multi_inc} needs omb_dir: the gts_omb files' directory "
                         f"({'written' if multi_inc == 1 else 'read'} here)")
    if max_ext_its != 1:
        raise NotImplementedError(f"multi_inc = {multi_inc} with max_ext_its = {max_ext_its}: WRFDA's stage 2 "
                                  "runs one outer loop (da_solve.inc:659-664 resets max_ext_its to 1) and stage 1 "
                                  "none; the outer loops of the multi-resolution scheme are the driver's")
    if radiances:
        raise NotImplementedError("multi_inc with radiances is not ported (da_write_iv_rad_for_multi_inc's "
                                  "per-sensor files)")
    if ensemble is not None or hybrid is not None:
        if multi_inc == 1:
            raise ValueError("multi_inc = 1 with the hybrid (ensemble) B: stage 1 writes the innovations and uses "
                             "no B; give the ensemble, on the thinned grid, to stage 2")
        if hybrid is not None and getattr(hybrid, "use_4denvar", False):
            raise NotImplementedError("multi_inc with 4DEnVar is not ported")
    if multi_inc == 1 and var4d is not None and var4d.lbc:
        raise ValueError("multi_inc = 1 with var4d_lbc: stage 1 writes the innovations and has no control; give the "
                         "end-of-window first guess, on the thinned grid, to stage 2")
    if multi_inc == 2 and lightning_options is not None:
        raise ValueError("multi_inc = 2 with lightning_options: stage 2 takes the reports' use, innovations and "
                         "errors from stage 1's files; give the options to stage 1")
    if multi_inc == 2 and lightning is None:
        from .multi_inc import refuse_unread_lightning

        refuse_unread_lightning(omb_dir)
    if xb_override is not None:
        raise NotImplementedError("multi_inc with xb_override is not supported")


def _multi_inc_stage1(fg, xb, grid, obs, fgat, omb_dir, *, window_minutes, time_window, landuse_table,
                      timings, t0, lightning=None, lightning_options=None) -> VarResult:
    """``multi_inc = 1``: the innovations (3D-Var's, or each FGAT / 4D-Var slot's against its
    own state; the lightning reports' too), written to ``omb_dir`` (da_get_innov_vector.inc:181-183); da_solve returns
    before B and the minimisation (da_solve.inc:495, 933-937)."""
    from . import innov_wrfda as iw
    from . import multi_inc as mi
    from . import obs_wrfda as ow

    proj = ow.LambertWRFDA.from_attributes(fg.attrs)
    window = obs_window(fg, window_minutes)
    if time_window is not None:
        window.update(time_window_min=time_window[0], time_window_max=time_window[1])
    if fgat is None:
        wobs = obs if not isinstance(obs, (str, Path)) else ow.read_obs_ascii(obs, proj, **window)
        iv = iw.innovations(wobs, xb)
    else:
        iv, states = _fgat_innovations(obs, fgat, xb, proj, window, landuse_table=landuse_table)
    paths = mi.write_iv(iv, omb_dir)
    lreport = None
    if lightning is not None:
        from . import lightning_wrfda as lw

        lobs = _read_lightning(lightning, fgat, proj, xb, lightning_options)
        liv = (lw.innovations(lobs, xb, options=lightning_options) if fgat is None else
               lw.innovations_fgat(lobs, [x for x, _ in states], options=lightning_options))
        paths += mi.write_iv(liv, omb_dir)
        lreport = _lightning_report(liv)
    mi.drop_stale(omb_dir, paths)
    timings["setup_s"] = time.perf_counter() - t0
    nobs = int(sum(t.nlocal for t in iv.types.values()))
    return VarResult(log="", cg=[], cvt=np.zeros(0), xa={}, wrf={}, xb=xb, grid=grid, nobs=nobs, timings=timings,
                     omb=paths, lightning=lreport)


def _name(f) -> str:
    return Path(getattr(f, "path", f)).name


def _header(f) -> tuple[dict, set | None]:
    """A first guess's global attributes and variable names (``None``: not
    known without reading, for an in-memory :class:`FirstGuess`)."""
    if isinstance(f, FirstGuess):
        return dict(f.attrs), set(f.fields)
    import netCDF4

    with netCDF4.Dataset(Path(f)) as nc:
        return {k: nc.getncattr(k) for k in nc.ncattrs()}, set(nc.variables)


def _fgat_innovations(obs, fgat, xb, proj, window, *, landuse_table):
    """FGAT's innovation vector, each slot's observations against its own first guess
    (after :func:`_fgat_refusals`), and the slots' ``(xb, grid)``."""
    from . import fgat as fm

    paths = [obs] if isinstance(obs, (str, Path)) else list(obs)
    states = _slot_states(fgat, xb, proj, landuse_table=landuse_table)
    wobs = fm.read_obs_ascii_fgat(paths, proj, **window)
    return fm.innovations_fgat(wobs, [x for x, _ in states]), states


def _slot_states(fgat, xb, proj, *, landuse_table, what: str = "FGAT slot") -> list:
    """Each slot's ``(xb, grid)`` (:func:`wrftoxb`), refusing a slot off the
    first guess's projection or shape."""
    from . import obs_wrfda as ow

    fgs = [f if isinstance(f, FirstGuess) else read_first_guess(f) for f in fgat]
    states = []
    for n, f in enumerate(fgs, start=1):
        if ow.LambertWRFDA.from_attributes(f.attrs) != proj:
            raise ValueError(f"{what} {n}: {f.path.name} is not on the first guess's projection")
        x, g = wrftoxb(f, landuse_table=landuse_table)
        if x["t"].shape != xb["t"].shape:
            raise ValueError(f"{what} {n}: {f.path.name} is {x['t'].shape}, the first guess {xb['t'].shape}")
        states.append((x, g))
    return states


def _fit(cost, d0, cvt, terms) -> dict:
    """RMS of O-B and of the linearised O-A (``d - H' U cvt``) per term, per conventional type and
    variable, and per radiance sensor and channel (a 4D-Var term's radiances, after its
    conventional slots, are reported as the radiance term)."""
    ys = cost.vtoy(cvt)
    out = {}
    rms = (lambda v, k: float(np.sqrt(np.mean(v[k] ** 2))) if k.any() else float("nan"))
    parts = []
    for n, (t, d, y) in enumerate(zip(terms, d0, ys)):
        size = getattr(t, "obs_size", None)   # FourDObsTerm: its Jc entries follow the observations
        m = np.asarray(t.mask, bool)[:size]
        d = np.asarray(d, np.float64)[:size]
        a = d - np.asarray(y, np.float64)[:size]
        rt = getattr(t, "radiance", None)
        if rt is not None:   # FourDObsTerm: conventional slots, then the radiances
            k = int(t.nconv)
            parts.append(("conventional", t, d[:k], a[:k], m[:k]))
            parts.append(("radiance", rt, d[k:], a[k:], m[k:]))
        else:
            parts.append(("conventional" if not n else getattr(t, "kind", "radiance"), t, d, a, m))
    for name, t, d, a, m in parts:
        mc = m
        if name == "conventional":
            # a 4D-Var term's own radiance groups index past its conventional slots
            # (and Jc's entries follow the observations)
            groups = [(kind, variables) for kind, variables in t.jo_split() if kind not in ("radiance", "jcdfi")] \
                if hasattr(t, "nconv") else list(t.jo_split())
            # 4D-Var's and 4DEnVar's terms hold every slot's lightning and radar too: each is summarised on its own
            for own in ("lightning", "radar"):
                idx = [np.asarray(i, dtype=np.int64) for kind, variables in groups if kind == own for _, i in variables]
                if idx:
                    ko = np.zeros(m.size, bool)
                    ko[np.concatenate(idx)] = True
                    mc = mc & ~ko
                    out[own] = {"n": int((m & ko).sum()), "omb_rms": rms(d, m & ko), "oma_rms": rms(a, m & ko)}
        out[name] = {"n": int(mc.sum()), "omb_rms": rms(d, mc), "oma_rms": rms(a, mc)}
        if name == "conventional":  # per conventional type and variable (``sound:t`` ...), in the term's Jo groups
            for kind, variables in groups:
                for var, idx in variables:
                    idx = np.asarray(idx, dtype=np.int64)
                    k = np.zeros(m.size, bool)
                    k[idx] = m[idx]
                    if k.any():
                        out[f"{kind}:{var}"] = {"n": int(k.sum()), "omb_rms": rms(d, k), "oma_rms": rms(a, k)}
        elif getattr(t, "kind", None) in ("lightning", "radar"):
            for kind, variables in t.jo_split():
                for var, idx in variables:
                    k = np.zeros(m.size, bool)
                    k[np.asarray(idx, dtype=np.int64)] = m[np.asarray(idx, dtype=np.int64)]
                    if k.any():
                        out[f"{kind}:{var}"] = {"n": int(k.sum()), "omb_rms": rms(d, k), "oma_rms": rms(a, k)}
        elif hasattr(t, "batches"):
            per: dict = {}
            for k, b in enumerate(t.batches):
                sl = slice(int(t.offsets[k]), int(t.offsets[k + 1]))
                dd, aa, mm = (v[sl].reshape(b.n, -1) for v in (d, a, m))
                for c, ch in enumerate(b.channels.tolist()):
                    acc = per.setdefault(f"{b.sensor}:{ch}", ([], [], []))
                    acc[0].append(dd[:, c])
                    acc[1].append(aa[:, c])
                    acc[2].append(mm[:, c])
            for key, (dd, aa, mm) in per.items():
                dd, aa, mm = np.concatenate(dd), np.concatenate(aa), np.concatenate(mm)
                out[key] = {"n": int(mm.sum()), "omb_rms": rms(dd, mm), "oma_rms": rms(aa, mm)}
    return out


def _slot_surface(rad, f) -> dict:
    """A slot's CRTM surface (:func:`~woof.da.var.radiance.read_surface`): from
    the state's own fields when it holds them (an outer loop's rerun), else its file."""
    fields = getattr(f, "fields", None)
    path = f.path if hasattr(f, "path") else f
    if fields is not None and "TSK" in fields and "LANDMASK" in fields:
        # the state's own fields, the rest (SEAICE, U10, ...) from its file when it has one
        try:
            base = rad.read_surface(path)
        except (OSError, ValueError, TypeError):
            base = {}
        out = {k: (np.asarray(fields[k], dtype=np.float64) if k in fields else base.get(k)) for k in rad.SURFACE_FIELDS}
        shape = out["TSK"].shape
        for k in ("U10", "V10", "XICE", "SNOWC"):
            if out[k] is None:
                out[k] = np.zeros(shape)
        return out
    return rad.read_surface(path)


def _radiance_term_slots(rad, radiances, fgat, states, proj, window, crtm, qc, varbc, precondition=True,
                         missing=None):
    """FGAT's/4D-Var's radiance term: the records binned by time into the slots
    (:func:`~woof.da.var.radiance.bin_slots`), each slot's against its own
    first guess, VarBC's cold start, bias and preconditioning over the window
    (``precondition``: a 4D-Var outer loop after the first keeps loop 1's;
    ``missing``: radiance_term_slots')."""
    nslots = len(states)
    slots, dropped = rad.bin_slots(radiances, nslots, window["time_window_min"], window["time_window_max"],
                                   window.get("analysis_date"))
    if not any(slots):
        raise ValueError(f"no radiance record is in the window {window['time_window_min'][:19]} to "
                         f"{window['time_window_max'][:19]} (WRFDA bins radiances by time and drops the rest)")
    surfaces = [_slot_surface(rad, f) for f in fgat]
    xbs = [x for x, _ in states]
    sensors = sorted({r.sensor for recs in slots for r in recs})   # only the sensors with in-window records
    if crtm is None:
        from woof.rtm.crtm import ClearSkyOperator

        with ClearSkyOperator(sensors) as op:
            term, report = rad.radiance_term_slots(slots, xbs, surfaces, proj, op, settings=qc, varbc=varbc,
                                                   missing=missing)
    else:
        term, report = rad.radiance_term_slots(slots, xbs, surfaces, proj, crtm, settings=qc, varbc=varbc,
                                               missing=missing)
    if varbc is not None:
        varbc.attach(term, precondition=precondition)
    report["used"] = int(term.mask.sum())
    report["binned"] = [[str(r.time) for r in recs] for recs in slots]
    report["dropped_outside_window"] = [str(r.time) for r in dropped]
    return term, report


def _radiance_term(rad, radiances, xb, fg, proj, crtm, qc, varbc):
    """The radiance term at ``x_b`` (and VarBC's block), opening CRTM when the caller did not."""
    surface = rad.read_surface(fg.path)
    sensors = sorted({r.sensor for r in radiances})
    bias = None if varbc is None else varbc.bias
    if crtm is None:
        from woof.rtm.crtm import ClearSkyOperator

        with ClearSkyOperator(sensors) as op:
            term, report = rad.radiance_term(radiances, xb, surface, proj, op, settings=qc, bias=bias)
    else:
        term, report = rad.radiance_term(radiances, xb, surface, proj, crtm, settings=qc, bias=bias)
    if varbc is not None:
        varbc.attach(term)
    report["used"] = int(term.mask.sum())
    return term, report


# --------------------------------------------------------------------------- the bundle


def _to_file_order(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64).transpose())


def write_analysis_file(first_guess, wrf: dict, out) -> Path:
    """The first guess with :data:`WRF_FIELDS` (and :data:`HYDRO_FIELDS` in ``wrf``) replaced, NetCDF classic
    (``da_update_firstguess``).

    Written through :func:`woof.io.analysis_bundle.write_analysis`: the
    increments (analysis minus first guess, binary64) added to the first
    guess and rounded to each variable's stored type.  A first guess from
    the middle of a forecast is restamped to start at its valid time
    (:func:`restamp_start`), as WRFDA's output is.
    """
    from woof.io.analysis_bundle import write_analysis

    fg = first_guess if isinstance(first_guess, FirstGuess) else read_first_guess(first_guess)
    import netCDF4

    increments = {}
    with netCDF4.Dataset(fg.path) as nc:
        nc.set_auto_mask(False)
        for name in WRF_FIELDS + tuple(n for n in HYDRO_FIELDS if n in wrf):
            base = np.asarray(nc.variables[name][0], dtype=np.float64)
            increments[name] = _to_file_order(wrf[name]) - base
    write_analysis(fg.path, increments, out)
    restamp_start(out, fg.times)
    return Path(out)


def write_var4d_lbc(result: VarResult, first_guess, out, *, wrfbdy=None, end_record: str = "first") -> dict:
    """4D-Var ``var4d_lbc``'s files for the forecast that follows, in the directory ``out``:
    ``wrfvar_output`` (the start analysis, :func:`write_analysis_file` of ``first_guess``),
    ``ana02`` (the end-of-window analysis ``result.lbc``, about ``fg02``) and, given the
    background's ``wrfbdy``, ``wrfbdy_d01``: WRFDA's ``da_update_bc`` with ``var4d_lbc =
    .true.`` (:func:`woof.da.analysis_boundary.rebase_first_record` with ``end=``), the first
    record the start analysis's coupling and its tendency running to ``ana02``'s.
    ``end_record="any"``: a window over several boundary intervals (the record ``ana02`` ends).
    Returns the paths and the boundary's receipt."""
    from woof.da.analysis_boundary import rebase_first_record

    if result.lbc is None:
        raise ValueError("write_var4d_lbc needs a 4D-Var result with var4d.lbc (result.lbc is None)")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"wrfvar_output": write_analysis_file(first_guess, result.wrf, out / "wrfvar_output"),
             "ana02": write_analysis_file(result.lbc["first_guess"], result.lbc["wrf"], out / "ana02")}
    if wrfbdy is not None:
        paths["wrfbdy_d01"] = out / "wrfbdy_d01"
        paths["receipt"] = rebase_first_record(wrfbdy, paths["wrfvar_output"], paths["wrfbdy_d01"],
                                               end=paths["ana02"], end_record=end_record)
    return paths


def restamp_start(path, valid_time: str) -> bool:
    """Stamp a written analysis as starting at its valid time, as WRFDA's
    ``da_med_initialdata_output`` does (``start_date = current_date``, then
    ``GMT``/``JULYR``/``JULDAY`` from it; the run's simulation start is the
    analysis time too).

    A first guess from the middle of a forecast (a ``wrfout`` or a
    ``write_input`` file at 15Z of a run started at 12Z) carries the
    forecast's ``START_DATE``; without this the analysis would claim to start
    at 12Z while holding the 15Z state, and the bundle refuses it.  Files
    whose ``START_DATE`` is already the valid time are not touched, byte for
    byte.  Returns whether the file was changed.
    """
    import netCDF4

    stamp = str(valid_time)[:19]
    t = _dt.datetime.strptime(stamp, "%Y-%m-%d_%H:%M:%S")
    with netCDF4.Dataset(path) as nc:
        attrs = {k: nc.getncattr(k) for k in nc.ncattrs()}
    if str(attrs.get("START_DATE", stamp)) == stamp:
        return False
    want = {"START_DATE": stamp, "SIMULATION_START_DATE": stamp,
            "GMT": np.float32(t.hour + t.minute / 60.0 + t.second / 3600.0),
            "JULYR": np.int32(t.year), "JULDAY": np.int32(t.timetuple().tm_yday)}
    with netCDF4.Dataset(path, "a") as nc:
        for k, v in want.items():
            if k in attrs:
                old = attrs[k]
                nc.setncattr(k, v if isinstance(old, str) else np.asarray(old).dtype.type(v))
    return True


def write_bundle(out, first_guess, wrf: dict, *, recipe: dict, grid_id: str, physics_suite: str = "unspecified",
                 iau_window_s: float | None = None, ph: str = "analysis", notes: dict | None = None,
                 increment_out=None):
    """Write ``wrf`` (from :func:`xatowrf`) as a ``wrf-analysis-bundle/1`` at ``out``.

    ``increment_out`` also writes the bundle's analysis minus the first guess, in
    the bundle's ``increment.nc`` form (float64), to that path outside the bundle:
    the increment a cycle applies to a checkpoint when it inserts at once (a bundle
    carries ``increment.nc`` only beside an IAU window).

    The analysis is a patched copy of the first guess (:func:`write_analysis_file`);
    :func:`woof.io.analysis_bundle.make_bundle` then digests it, checks it and
    writes the manifest (``kind = control``, one member, one cycle).  ``ph``
    ``analysis`` keeps WRFDA's hydrostatic ``PH``; ``balance`` lets the
    bundle writer recompute it.  ``recipe`` is the run's configuration,
    digested into ``analysis.recipe_sha256``.
    """
    from woof.io.analysis_bundle import make_bundle

    import dataclasses

    from woof.io.analysis_bundle import classic_copy

    if increment_out is not None:
        # Inside the bundle it would be an unlisted file (load_bundle refuses
        # the bundle) or would overwrite the digested analysis.
        inc, root = Path(increment_out).resolve(), Path(out).resolve()
        if inc == root or root in inc.parents:
            raise ValueError(f"increment_out {increment_out} is inside the bundle {out}; "
                             "write it beside the bundle (a bundle carries increment.nc only with an IAU window)")
    fg = first_guess if isinstance(first_guess, FirstGuess) else read_first_guess(first_guess)
    recipe_bytes = json.dumps(recipe, sort_keys=True).encode()
    with tempfile.TemporaryDirectory(prefix="woof-var-") as tmp:
        # A compressed (NetCDF-4) woof history frame is the template as a
        # classic copy: the bundle's files are patched copies of it.
        fg = dataclasses.replace(fg, path=classic_copy(fg.path, Path(tmp) / "first_guess.nc"))
        a = write_analysis_file(fg, wrf, Path(tmp) / "analysis.nc")
        bundle, record = make_bundle(
            out, background=fg.path, analysis=a, grid_id=grid_id, static_builder="wrf first guess",
            physics_suite=physics_suite, physics_mode="correct", kind="control", members=1,
            recipe_id="woof-var-3dvar", recipe_sha256=hashlib.sha256(recipe_bytes).hexdigest(), cycles=1,
            window=None, producer="woof var (WRFDA 4.7.1 3D-Var port)", iau_window_s=iau_window_s, ph=ph,
            hypsometric_opt=int(fg.attrs.get("HYPSOMETRIC_OPT", 2)), notes=notes)
        if increment_out is not None:
            from woof.io.analysis_bundle import ANALYSIS, write_increment
            record["increment_out"] = write_increment(Path(out) / ANALYSIS, fg.path, increment_out)
    return bundle, record


def increment_stats(ours: np.ndarray, theirs: np.ndarray) -> dict:
    """O7's numbers: max |difference| over the increment's RMS, and the correlation."""
    a = np.asarray(ours, dtype=np.float64).ravel()
    b = np.asarray(theirs, dtype=np.float64).ravel()
    rms = math.sqrt(float(np.mean(b * b)))
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    if np.std(a) == 0.0 or np.std(b) == 0.0:
        corr = 1.0 if np.array_equal(a, b) else 0.0
    else:
        corr = float(np.corrcoef(a, b)[0, 1])
    return {"rms": rms, "max_abs_diff": diff, "max_over_rms": diff / rms if rms else (0.0 if diff == 0 else math.inf),
            "corr": corr}
