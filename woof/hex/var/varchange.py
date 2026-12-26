"""Variable changes between control, analysis and hex/MPAS model variables, with adjoints.

Ports of MPAS-JEDI 4.0.1:

* ``Control2Analysis`` (``mpasjedi_linvarcha_c2a_mod.F90``): variables of the same name are
  copied; pseudo relative humidity becomes specific humidity, sh = rh * qs(T_fg, p_fg) / 100
  (``pseudorh_to_spechum``, ``da_tp_to_qs``); stream function and velocity potential become
  cell zonal/meridional wind (:mod:`.psichi`).  The order of the three steps, and of their
  adjoints, is MPAS-JEDI's.
* the analysis-to-model change inside ``mpas_state_mod`` ``add_incr`` (line 64): the specific
  humidity increment is cut to zero at levels >= 20 where the background pressure is at most
  150 hPa, converted to a mixing-ratio increment (``q_to_w_tl``); the linearised hydrostatic
  balance (``mpas2ufo_vars_mod`` ``linearized_hydrostatic_balance``, line 448) turns the
  temperature, mixing-ratio and surface-pressure increments into pressure, dry-density and
  potential-temperature increments; the cell-wind increment becomes an edge-normal wind increment
  (``mpas4da_mod`` ``uv_cell_to_edges``).  :class:`AnalysisToModel` is its tangent linear and
  adjoint, and :func:`add_increment` the full update of a background.

The variables are JEDI's names (``air_temperature``, ``eastward_wind``, ...); model fields keep
their MPAS names (``theta``, ``rho``, ``qv``, ``u``, ``pressure_p``, ``surface_pressure``,
``uReconstructZonal``, ``uReconstructMeridional``).  Arrays are (nCells|nEdges, nVertLevels),
surface fields (nCells,), float64.  The tangent-linear arithmetic is MPAS-JEDI's expression for
expression, so a binary64 run reproduces its roundings to the last few units.

``mode``: "correct" (the default) and "exact".  Exact mode is MPAS-JEDI: the analysis mixing
ratio is q_to_w(max(0, w_to_q(qv_b) + dsh)) everywhere, so a cell with no humidity increment
still takes the w -> q -> w round trip (a few units of the last place), every hydrometeor below
zero is set to zero whether or not it was analysed, pressure_p is rebuilt as
(pressure_base + pressure_p + dp) - pressure_base, and the psi/chi "inverse" is MPAS-JEDI's
dummy (u copied into psi, v into chi).  Correct mode keeps the background mixing ratio where the
humidity increment is zero, leaves fields the increment does not touch alone, adds dp to
pressure_p directly, and refuses the psi/chi inverse it does not have, so a zero increment
returns the background unchanged, bit for bit.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from .geometry import GeometryRefusal, HexVarGeometry
from .psichi import psichi_to_uv, psichi_to_uv_ad, uv_cell_to_edges, uv_cell_to_edges_ad

# MPAS framework constants (mpas_constants.F) and MPAS-JEDI's (mpas_constants_mod.F90)
RGAS = 287.0
RV = 461.6
CP = 7.0 * RGAS / 2.0
GRAVITY = 9.80616
P0 = 1.0e5
RD_OVER_RV = RGAS / RV
RD_OVER_RV1 = 1.0 - RD_OVER_RV
T_KELVIN = 273.15
ES_ALPHA = 611.2
ES_BETA = 17.67
ES_GAMMA = 243.5
KAPPA = RGAS / CP
KAPPA_M1 = RGAS / CP - 1.0
RVORDM1 = RV / RGAS - 1.0

#: add_incr's stratospheric humidity cut: levels from 20 (one-based) where p <= 150 hPa
SH_CUT_LEVEL = 19
SH_CUT_PRESSURE = 15000.0

T = "air_temperature"
SH = "water_vapor_mixing_ratio_wrt_moist_air"
QV = "water_vapor_mixing_ratio_wrt_dry_air"
UZ = "eastward_wind"
UM = "northward_wind"
PS = "air_pressure_at_surface"
P = "air_pressure"
RHO = "dry_air_density"
TH = "air_potential_temperature"
RH = "relative_humidity"
PSI = "air_horizontal_streamfunction"
CHI = "air_horizontal_velocity_potential"

#: the analysis variables of MPAS-JEDI's 3D-Var/EnVar configurations
ANALYSIS_VARIABLES = (T, SH, UZ, UM, PS)
SURFACE = frozenset({PS})
#: MPAS-JEDI's hydrometeors (mpas_fields_mod mpas_hydrometeor_fields) present in an MPAS file
HYDROMETEORS = ("qc", "qi", "qr", "qs", "qg", "qh", "nc", "ni", "nr", "ns", "ng", "nh")
MODES = ("correct", "exact")
#: a 4D (EnVar) increment or state is one dict over the time slots, keyed ``<name>@<slot>``
SLOT_SEP = "@"


def slot_key(name: str, k: int) -> str:
    """The key of ``name`` in time slot ``k`` of a 4D dict."""
    return f"{name}{SLOT_SEP}{int(k)}"


def base_name(key: str) -> str:
    """A key's name without its time slot (``air_temperature@1`` -> ``air_temperature``)."""
    return key.split(SLOT_SEP, 1)[0]


def is_surface(key: str) -> bool:
    """Whether ``key`` (a name or a 4D key) is a surface field, ``(nCells,)``."""
    return base_name(key) in SURFACE


def slot_keys(names, n: int) -> tuple[str, ...]:
    """The 4D keys of ``names`` over ``n`` slots, slot-major (OOPS's ``Increment4D`` order)."""
    return tuple(slot_key(v, k) for k in range(int(n)) for v in names)


def join_slots(parts) -> dict:
    """Per-slot dicts -> one 4D dict."""
    return {slot_key(name, k): v for k, part in enumerate(parts) for name, v in part.items()}


def slot_of(d, k: int) -> dict:
    """Slot ``k`` of a 4D dict, keyed by name."""
    tail = f"{SLOT_SEP}{int(k)}"
    return {key[:-len(tail)]: v for key, v in d.items() if key.endswith(tail) and SLOT_SEP not in key[:-len(tail)]}


def split_slots(d, n: int) -> list[dict]:
    """A 4D dict -> its ``n`` per-slot dicts."""
    return [slot_of(d, k) for k in range(int(n))]


class VarChangeRefusal(ValueError):
    """A variable change this module does not (or MPAS-JEDI does not) define."""


def _mode(mode: str) -> str:
    if mode not in MODES:
        raise VarChangeRefusal(f"mode {mode!r} is not one of {MODES}")
    return mode


# ---------------------------------------------------------------------------------------------
# pointwise thermodynamics (mpas2ufo_vars_mod, mpasjedi_linvarcha_c2a_mod)
# ---------------------------------------------------------------------------------------------
def saturation_specific_humidity(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """``da_tp_to_qs``: Rogers and Yau es over water, qs = (Rd/Rv) es / (p - (1 - Rd/Rv) es)."""

    t_c = np.asarray(t, dtype=np.float64) - T_KELVIN
    es = ES_ALPHA * np.exp(ES_BETA * t_c / (t_c + ES_GAMMA))
    return RD_OVER_RV * es / (np.asarray(p, dtype=np.float64) - RD_OVER_RV1 * es)


def theta_to_temp(theta: np.ndarray, p: np.ndarray) -> np.ndarray:
    return theta / (P0 / p) ** KAPPA


def w_to_q(w: np.ndarray) -> np.ndarray:
    return w / (1.0 + w)


def q_to_w(q: np.ndarray) -> np.ndarray:
    return q / (1.0 - q)


def q_to_w_tl(dq: np.ndarray, q: np.ndarray) -> np.ndarray:
    return dq / (1.0 - q) ** 2


def q_to_w_ad(dw: np.ndarray, q: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 - q) ** 2 * dw


# ---------------------------------------------------------------------------------------------
# Control2Analysis
# ---------------------------------------------------------------------------------------------
def _zeros(geom: HexVarGeometry, name: str, n_levels: int) -> np.ndarray:
    return np.zeros(geom.n_cells) if name in SURFACE else np.zeros((geom.n_cells, n_levels))


@dataclass
class Control2Analysis:
    """MPAS-JEDI's ``Control2Analysis`` linear variable change.

    ``first_guess`` carries ``air_temperature`` and ``air_pressure`` (the trajectory of the
    pseudo relative humidity) and is needed only when ``relative_humidity`` is a control variable."""

    geom: HexVarGeometry
    control_variables: tuple[str, ...]
    analysis_variables: tuple[str, ...] = ANALYSIS_VARIABLES
    first_guess: Mapping[str, np.ndarray] | None = None
    mode: str = "correct"
    qs: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.control_variables = tuple(self.control_variables)
        self.analysis_variables = tuple(self.analysis_variables)
        _mode(self.mode)
        if (PSI in self.control_variables) != (CHI in self.control_variables):
            raise VarChangeRefusal("stream function and velocity potential are controlled together or not at all")
        if RH in self.control_variables and SH in self.control_variables:
            raise VarChangeRefusal("relative humidity and specific humidity both control the analysis humidity")
        if PSI in self.control_variables and (UZ in self.control_variables or UM in self.control_variables):
            raise VarChangeRefusal("psi/chi and the cell winds both control the analysis winds")
        if RH in self.control_variables:
            if self.first_guess is None or T not in self.first_guess or P not in self.first_guess:
                raise VarChangeRefusal("relative humidity control needs the first guess air_temperature and "
                                       "air_pressure (MPAS-JEDI's trajectory)")
            self.qs = saturation_specific_humidity(self.first_guess[T], self.first_guess[P])

    @property
    def _rh(self) -> bool:
        return RH in self.control_variables and SH in self.analysis_variables

    @property
    def _psichi(self) -> bool:
        return PSI in self.control_variables and UZ in self.analysis_variables and UM in self.analysis_variables

    def _n_levels(self, fields: Mapping[str, np.ndarray]) -> int:
        for value in fields.values():
            value = np.asarray(value)
            if value.ndim == 2:
                return int(value.shape[1])
        return self.geom.n_levels

    def multiply(self, xctl: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Control increment -> analysis increment (K)."""

        nlev = self._n_levels(xctl)
        xana = {name: _zeros(self.geom, name, nlev) for name in self.analysis_variables}
        for name in self.control_variables:
            if name in xana:
                xana[name] = np.array(xctl[name], dtype=np.float64)
        if self._rh:
            xana[SH] = np.asarray(xctl[RH], dtype=np.float64) * self.qs / 100.0
        if self._psichi:
            xana[UZ], xana[UM] = psichi_to_uv(self.geom, xctl[PSI], xctl[CHI])
        return xana

    def multiply_ad(self, xana: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Analysis increment -> control increment (K^T)."""

        nlev = self._n_levels(xana)
        xctl = {name: _zeros(self.geom, name, nlev) for name in self.control_variables}
        for name in self.control_variables:
            if name in self.analysis_variables:
                xctl[name] = xctl[name] + np.asarray(xana[name], dtype=np.float64)
        if self._rh:
            xctl[RH] = xctl[RH] + np.asarray(xana[SH], dtype=np.float64) * self.qs / 100.0
        if self._psichi:
            psi, chi = psichi_to_uv_ad(self.geom, xana[UZ], xana[UM])
            xctl[PSI] = xctl[PSI] + psi
            xctl[CHI] = xctl[CHI] + chi
        return xctl

    def multiply_inverse(self, xana: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Analysis increment -> control increment (MPAS-JEDI's ``multiplyinverse``)."""

        nlev = self._n_levels(xana)
        xctl = {name: _zeros(self.geom, name, nlev) for name in self.control_variables}
        for name in self.control_variables:
            if name in self.analysis_variables:
                xctl[name] = np.array(xana[name], dtype=np.float64)
        if self._rh:
            xctl[RH] = np.asarray(xana[SH], dtype=np.float64) / self.qs * 100.0
        if self._psichi:
            if self.mode == "correct":
                raise VarChangeRefusal("psi/chi have no inverse here (MPAS-JEDI's is a dummy that copies u into psi "
                                       "and v into chi; mode='exact' reproduces it)")
            xctl[PSI] = np.array(xana[UZ], dtype=np.float64)
            xctl[CHI] = np.array(xana[UM], dtype=np.float64)
        return xctl


# ---------------------------------------------------------------------------------------------
# background in analysis variables (mpas_fields_mod read_fields, "transform model to analysis")
# ---------------------------------------------------------------------------------------------
def model_to_analysis(background: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """MPAS fields -> the analysis and model-thermodynamic variables MPAS-JEDI's state holds.

    p = pressure_base + pressure_p, T = theta / (P0/p)**(R/cp), sh = qv / (1 + qv); the cell winds
    are the file's ``uReconstructZonal/Meridional`` (MPAS-JEDI does not recompute them)."""

    f = {k: np.asarray(v, dtype=np.float64) for k, v in background.items()}
    p = f["pressure_base"] + f["pressure_p"]
    out = {P: p, TH: f["theta"], QV: f["qv"], T: theta_to_temp(f["theta"], p), SH: w_to_q(f["qv"])}
    if "rho" in f:
        out[RHO] = f["rho"]
    if "surface_pressure" in f:
        out[PS] = f["surface_pressure"]
    if "uReconstructZonal" in f:
        out[UZ] = f["uReconstructZonal"]
        out[UM] = f["uReconstructMeridional"]
    return out


# ---------------------------------------------------------------------------------------------
# linearised hydrostatic balance (mpas2ufo_vars_mod.F90:448)
# ---------------------------------------------------------------------------------------------
@dataclass
class HydrostaticBalance:
    """Tangent linear and adjoint of ``linearized_hydrostatic_balance`` about (zw, t, qv, ps, p).

    ``zw`` (nCells, nVertLevels+1); t, qv, p (nCells, nVertLevels); ps (nCells,).  The tangent
    linear repeats the Fortran expressions; the adjoint uses the same coefficients."""

    zw: np.ndarray
    t: np.ndarray
    qv: np.ndarray
    ps: np.ndarray
    p: np.ndarray

    def __post_init__(self) -> None:
        zw, t, qv, p = (np.asarray(a, dtype=np.float64) for a in (self.zw, self.t, self.qv, self.p))
        ps = np.asarray(self.ps, dtype=np.float64)
        n, nlev = t.shape
        if zw.shape != (n, nlev + 1):
            raise GeometryRefusal(f"zgrid is {zw.shape}, the state is {t.shape}")
        self.zw, self.t, self.qv, self.ps, self.p = zw, t, qv, ps, p
        one = 1.0
        zu = 0.5 * (zw[:, :-1] + zw[:, 1:])
        self.a = one + RVORDM1 * qv                     # dtv_h = a*dt + b*dqv
        self.b = t * RVORDM1
        tvh = t * self.a
        self.tvh = tvh
        nq = one + qv
        # drho = dp*r1 - r2*dtv_h - r3*dqv ; dtheta = dt*q1 - q2*dp
        self.r1 = 1.0 / (RGAS * tvh * nq)
        self.rho_terms = (RGAS * tvh * nq, RGAS * tvh ** 2 * nq, RGAS * tvh * nq ** 2)
        self.q1 = (P0 / p) ** KAPPA
        self.q2 = t * RGAS / CP * (P0 / p) ** KAPPA_M1 * P0 / p ** 2
        self.zu = zu
        # vertical integration coefficients
        self.e0 = np.exp(-GRAVITY * (zu[:, 0] - zw[:, 0]) / (RGAS * tvh[:, 0]))
        self.c0 = ps * self.e0 * GRAVITY * (zu[:, 0] - zw[:, 0]) / (RGAS * tvh[:, 0] ** 2)
        self.w = np.zeros((n, nlev))
        self.e1 = np.zeros((n, nlev))
        self.c1 = np.zeros((n, nlev))
        self.e2 = np.zeros((n, nlev))
        self.c2 = np.zeros((n, nlev))
        for k in range(1, nlev):
            w = (zu[:, k] - zw[:, k]) / (zu[:, k] - zu[:, k - 1])
            tvf = w * tvh[:, k - 1] + (one - w) * tvh[:, k]
            tv1 = 0.5 * (tvh[:, k - 1] + tvf)
            e1 = np.exp(-GRAVITY * (zw[:, k] - zu[:, k - 1]) / (RGAS * tv1))
            pf = p[:, k - 1] * e1
            tv2 = 0.5 * (tvh[:, k] + tvf)
            e2 = np.exp(-GRAVITY * (zu[:, k] - zw[:, k]) / (RGAS * tv2))
            self.w[:, k] = w
            self.e1[:, k] = e1
            self.c1[:, k] = p[:, k - 1] * e1 * GRAVITY * (zw[:, k] - zu[:, k - 1]) / (RGAS * tv1 ** 2)
            self.e2[:, k] = e2
            self.c2[:, k] = pf * e2 * GRAVITY * (zu[:, k] - zw[:, k]) / (RGAS * tv2 ** 2)

    def tl(self, dt: np.ndarray, dqv: np.ndarray, dps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(dp, drho, dtheta), the Fortran expressions in the Fortran order."""

        zw, t, qv, ps, p, zu, tvh = self.zw, self.t, self.qv, self.ps, self.p, self.zu, self.tvh
        dt, dqv, dps = (np.asarray(a, dtype=np.float64) for a in (dt, dqv, dps))
        one, half = 1.0, 0.5
        nlev = t.shape[1]
        dp = np.zeros_like(t)
        drho = np.zeros_like(t)
        dth = np.zeros_like(t)
        dtvh = np.zeros_like(t)

        def rho_theta(k: int) -> None:
            drho[:, k] = (dp[:, k] / (RGAS * tvh[:, k] * (one + qv[:, k]))
                          - p[:, k] / (RGAS * tvh[:, k] ** 2 * (one + qv[:, k])) * dtvh[:, k]
                          - p[:, k] / (RGAS * tvh[:, k] * (one + qv[:, k]) ** 2) * dqv[:, k])
            dth[:, k] = (dt[:, k] * (P0 / p[:, k]) ** KAPPA
                         - t[:, k] * RGAS / CP * (P0 / p[:, k]) ** KAPPA_M1 * P0 / p[:, k] ** 2 * dp[:, k])

        k = 0
        dtvh[:, k] = dt[:, k] * (one + RVORDM1 * qv[:, k]) + t[:, k] * RVORDM1 * dqv[:, k]
        arg = -GRAVITY * (zu[:, k] - zw[:, k]) / (RGAS * tvh[:, k])
        dp[:, k] = (dps * np.exp(arg)
                    + ps * np.exp(arg) * GRAVITY * (zu[:, k] - zw[:, k]) / (RGAS * tvh[:, k] ** 2) * dtvh[:, k])
        rho_theta(k)
        for k in range(1, nlev):
            w = self.w[:, k]
            dtvh[:, k] = dt[:, k] * (one + RVORDM1 * qv[:, k]) + t[:, k] * RVORDM1 * dqv[:, k]
            tvf = w * tvh[:, k - 1] + (one - w) * tvh[:, k]
            dtvf = w * dtvh[:, k - 1] + (one - w) * dtvh[:, k]
            tv = half * (tvh[:, k - 1] + tvf)
            dtv = half * (dtvh[:, k - 1] + dtvf)
            arg = -GRAVITY * (zw[:, k] - zu[:, k - 1]) / (RGAS * tv)
            pf = p[:, k - 1] * np.exp(arg)
            dpf = (dp[:, k - 1] * np.exp(arg)
                   + p[:, k - 1] * np.exp(arg) * GRAVITY * (zw[:, k] - zu[:, k - 1]) / (RGAS * tv ** 2) * dtv)
            tv = half * (tvh[:, k] + tvf)
            dtv = half * (dtvh[:, k] + dtvf)
            arg = -GRAVITY * (zu[:, k] - zw[:, k]) / (RGAS * tv)
            dp[:, k] = dpf * np.exp(arg) + pf * np.exp(arg) * GRAVITY * (zu[:, k] - zw[:, k]) / (RGAS * tv ** 2) * dtv
            rho_theta(k)
        return dp, drho, dth

    def ad(self, adp: np.ndarray, adrho: np.ndarray, adth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Adjoint: (dt, dqv, dps) from the adjoints of (dp, drho, dtheta)."""

        adp = np.array(adp, dtype=np.float64)
        adrho = np.asarray(adrho, dtype=np.float64)
        adth = np.asarray(adth, dtype=np.float64)
        rd1, rd2, rd3 = self.rho_terms
        nlev = self.t.shape[1]
        adt = adth * self.q1
        adtvh = -(adrho * self.p / rd2)
        adqv = -(adrho * self.p / rd3)
        adp = adp + adrho / rd1 - adth * self.q2
        adps = np.zeros(self.t.shape[0])
        for k in range(nlev - 1, 0, -1):
            w = self.w[:, k]
            # dp_k = e2*dpf + c2*dtv2 ; dtv2 = .5*(dtvh_k + dtvf)
            adpf = adp[:, k] * self.e2[:, k]
            adtv2 = adp[:, k] * self.c2[:, k]
            # dpf = e1*dp_{k-1} + c1*dtv1 ; dtv1 = .5*(dtvh_{k-1} + dtvf)
            adp[:, k - 1] += adpf * self.e1[:, k]
            adtv1 = adpf * self.c1[:, k]
            adtvf = 0.5 * adtv2 + 0.5 * adtv1
            adtvh[:, k] += 0.5 * adtv2 + (1.0 - w) * adtvf
            adtvh[:, k - 1] += 0.5 * adtv1 + w * adtvf
        adps += adp[:, 0] * self.e0
        adtvh[:, 0] += adp[:, 0] * self.c0
        adt = adt + adtvh * self.a
        adqv = adqv + adtvh * self.b
        return adt, adqv, adps


# ---------------------------------------------------------------------------------------------
# analysis increment -> model increment (the linear part of add_incr)
# ---------------------------------------------------------------------------------------------
class AnalysisToModel:
    """Tangent linear and adjoint of the analysis-to-model change ``add_incr`` makes.

    ``background`` holds MPAS fields (theta, qv, pressure_p, pressure_base, surface_pressure; rho
    optional).  The increment's variables are :data:`ANALYSIS_VARIABLES`; any missing one is zero.
    The model increment holds theta, rho, qv, pressure_p, u (edges), surface_pressure and
    uReconstructZonal/Meridional."""

    def __init__(self, geom: HexVarGeometry, background: Mapping[str, np.ndarray]) -> None:
        if geom.zgrid is None:
            raise GeometryRefusal("the analysis-to-model change integrates hydrostatically and needs zgrid")
        self.geom = geom
        self.traj = model_to_analysis(background)
        ps = np.asarray(background["surface_pressure"], dtype=np.float64)
        self.balance = HydrostaticBalance(geom.zgrid, self.traj[T], self.traj[QV], ps, self.traj[P])
        n, nlev = self.traj[T].shape
        cut = np.zeros((n, nlev), dtype=bool)
        cut[:, SH_CUT_LEVEL:] = True
        self.sh_cut = cut & (self.traj[P] <= SH_CUT_PRESSURE)

    def _cut(self, dsh: np.ndarray) -> np.ndarray:
        return np.where(self.sh_cut, 0.0, dsh)

    def _get(self, dx: Mapping[str, np.ndarray], name: str) -> np.ndarray:
        if name in dx:
            return np.asarray(dx[name], dtype=np.float64)
        return np.zeros(self.geom.n_cells) if name in SURFACE else np.zeros_like(self.traj[T])

    def tl(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        dsh = self._cut(self._get(dx, SH))
        dt, dps, du, dv = (self._get(dx, n) for n in (T, PS, UZ, UM))
        dqv = q_to_w_tl(dsh, self.traj[SH])
        dp, drho, dth = self.balance.tl(dt, dqv, dps)
        return {"theta": dth, "rho": drho, "qv": dqv, "pressure_p": dp, "u": uv_cell_to_edges(self.geom, du, dv),
                "surface_pressure": dps, "uReconstructZonal": du, "uReconstructMeridional": dv}

    def ad(self, dm: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        shape = self.traj[T].shape

        def get(name: str, like: tuple[int, ...]) -> np.ndarray:
            return np.asarray(dm[name], dtype=np.float64) if name in dm else np.zeros(like)

        adt, adqv, adps = self.balance.ad(get("pressure_p", shape), get("rho", shape), get("theta", shape))
        adqv = adqv + get("qv", shape)
        adsh = self._cut(q_to_w_ad(adqv, self.traj[SH]))
        du, dv = uv_cell_to_edges_ad(self.geom, get("u", (self.geom.n_edges, shape[1])))
        return {T: adt, SH: adsh, PS: adps + get("surface_pressure", (shape[0],)),
                UZ: du + get("uReconstructZonal", shape), UM: dv + get("uReconstructMeridional", shape)}


def add_increment(geom: HexVarGeometry, background: Mapping[str, np.ndarray], dx: Mapping[str, np.ndarray], *,
                  mode: str = "correct") -> dict[str, np.ndarray]:
    """The analysis ``add_incr`` makes from a background (MPAS fields) and an analysis increment.

    Returns the MPAS fields it changes: theta, rho, qv, pressure_p, u, surface_pressure,
    uReconstructZonal/Meridional, and in exact mode every hydrometeor of ``background`` (set to
    max(0, q)).  See the module docstring for the two modes."""

    _mode(mode)
    a2m = AnalysisToModel(geom, background)
    bg = {k: np.asarray(v, dtype=np.float64) for k, v in background.items()}
    traj = a2m.traj
    dsh = a2m._cut(a2m._get(dx, SH))
    dt, dps, du, dv = (a2m._get(dx, n) for n in (T, PS, UZ, UM))
    dqv = q_to_w_tl(dsh, traj[SH])
    dp, drho, dth = a2m.balance.tl(dt, dqv, dps)
    out: dict[str, np.ndarray] = {}
    if mode == "exact":
        def add(b: np.ndarray, d: np.ndarray) -> np.ndarray:
            return b + d
    else:   # keep the background's bits (-0.0 included) where the increment is zero
        def add(b: np.ndarray, d: np.ndarray) -> np.ndarray:
            return np.where(d == 0.0, b, b + d)
    p = traj[P] + dp
    out["rho"] = add(bg["rho"], drho)
    out["theta"] = add(bg["theta"], dth)
    out["surface_pressure"] = add(bg["surface_pressure"], dps)
    out["uReconstructZonal"] = add(bg["uReconstructZonal"], du)
    out["uReconstructMeridional"] = add(bg["uReconstructMeridional"], dv)
    sh = np.maximum(0.0, traj[SH] + dsh)
    if mode == "exact":
        for name in HYDROMETEORS:
            if name in bg:
                out[name] = np.maximum(0.0, bg[name])
        out["qv"] = q_to_w(sh)
        out["pressure_p"] = p - bg["pressure_base"]
    else:
        out["qv"] = np.where(dsh == 0.0, bg["qv"], q_to_w(sh))
        out["pressure_p"] = add(bg["pressure_p"], dp)
    out["u"] = add(bg["u"], uv_cell_to_edges(geom, du, dv))
    return out


def analysis_fields(names: Iterable[str]) -> tuple[str, ...]:
    """The analysis variables MPAS-JEDI's add_incr handles, in its order, from ``names``."""

    names = set(names)
    unknown = names - set(ANALYSIS_VARIABLES)
    if unknown:
        raise VarChangeRefusal(f"add_incr does not handle {sorted(unknown)}")
    return tuple(n for n in ANALYSIS_VARIABLES if n in names)
