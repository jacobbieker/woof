"""``RdaSurface``: WOOF-RDA's global surface observation operator as an opt-in hex 3-D-Var operator (H2d).

This is RDA's operator (``_CompiledSurfaceOp`` in ``woof_rda.engines.global_4dvar.global_obs_ops``),
not MPAS-JEDI's, so there is no MPAS-JEDI oracle.  The gate is parity with RDA's own operator.

Per observation location, from the lowest model level (GeoVaLs are top-down, so ``[:, -1]``):

* ``stationPressure``: ``ps * ps_factor``, with the hypsometric ``ps_factor = exp(-g dz / (R_d Tv))``
  and ``dz = stationElevation - model surface height``;
* ``airTemperature``: ``T + clip(T2 - T, +-4 K) - GAMMA_LAPSE dz``;
* ``specificHumidity``: ``q + clip(q2 - q, +-2e-3)``;
* ``windEastward`` / ``windNorthward``: the lowest-level wind times the 10 m factor ``f_10m``.

The factors come from RDA's :func:`compute_surface_transfer_fields` on the per-location GeoVaLs.
The 10 m wind, 2 m temperature and 2 m humidity and the land mask are trajectory-only GeoVaLs, used
when the state has them (``optional_geovars``); without them RDA's own defaults apply.

The linear operator is RDA's ``forward(linear=True)``: the T and qv offsets drop out, the factors
stay at the trajectory's values.  Its adjoint puts increments on the lowest level only.

The gross check (``gross check sigma``, default 8, 0 = off) is RDA's: a ``stationPressure`` or
``airTemperature`` row whose H(x) departs from the observation by more than sigma * ObsError is
given a missing H(x), so the term masks it.  It is applied about the state the term is built on, so
an outer loop that rebuilds the term about a new state re-evaluates it.

WOOF-RDA is optional: without it the operator is refused with an install hint.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from . import geovals as gvm
from . import varchange as vc
from .interp import MISSING
from .ioda import ObsSpace
from .ufo import Operator, OperatorRefusal

#: simulated variable -> RDA's variable name
RDA_NAMES = {"stationPressure": "p_sfc", "airTemperature": "T", "specificHumidity": "qv",
             "windEastward": "u", "windNorthward": "v"}
#: simulated variable -> the state GeoVaL it reads (at the lowest level; the surface for pressure)
STATE_GEOVAL = {"stationPressure": vc.PS, "airTemperature": vc.T, "specificHumidity": vc.SH,
                "windEastward": vc.UZ, "windNorthward": vc.UM}
T2 = "air_temperature_at_2m"
U10 = "eastward_wind_at_10m"
V10 = "northward_wind_at_10m"
Q2 = gvm.Q2
XLAND = gvm.XLAND
OPTIONAL = (T2, U10, V10, Q2, XLAND)
INSTALL_HINT = 'install WOOF-RDA: pip install "recast-woof[rda]" (or run from the checkout with recast-woof-rda/ on PYTHONPATH)'


def _rda():
    """RDA's pieces, or a refusal with an install hint when woof_rda is not importable."""

    try:
        from woof_rda.engines.global_4dvar.global_obs_ops import GAMMA_LAPSE
        from woof_rda.engines.global_4dvar.gfs17_window_adapter import GRAVITY, R_D
        from woof_rda.engines.global_4dvar.physics_calibration import compute_surface_transfer_fields
    except ImportError as exc:
        raise OperatorRefusal(f"RdaSurface needs WOOF-RDA (woof_rda), which cannot be imported ({exc}): "
                              f"{INSTALL_HINT}") from None
    return GRAVITY, R_D, GAMMA_LAPSE, compute_surface_transfer_fields


@dataclass
class RdaSurface(Operator):
    station_altitude: str = "stationElevation"
    gross_check_sigma: float = 8.0
    geovar_sfc_geomz: str = gvm.SFC_GEOMZ

    @property
    def optional_geovars(self) -> tuple[str, ...]:
        return OPTIONAL if set(self.op_vars) - {"stationPressure"} else ()   # the pressure factor reads none of them

    def __post_init__(self) -> None:
        super().__post_init__()
        bad = [v for v in self.op_vars if v not in RDA_NAMES]
        if bad:
            raise OperatorRefusal(f"RdaSurface simulates {sorted(RDA_NAMES)}, not {bad}")
        if float(self.gross_check_sigma) < 0.0:
            raise OperatorRefusal("RdaSurface: gross check sigma must be >= 0 (0 = off)")
        self._rda = _rda()

    # state GeoVaLs the operator needs: T always (offsets, the hypsometric factor), the rest by variable
    def _state(self) -> tuple[str, ...]:
        need = {vc.T}
        if "stationPressure" in self.op_vars:
            need |= {vc.PS, vc.SH}
        if "specificHumidity" in self.op_vars:
            need.add(vc.SH)
        if "windEastward" in self.op_vars or "windNorthward" in self.op_vars:
            need |= {vc.UZ, vc.UM}
        return tuple(g for g in (vc.PS, vc.T, vc.SH, vc.UZ, vc.UM) if g in need)

    @property
    def geovars(self) -> tuple[str, ...]:
        return (*self._state(), self.geovar_sfc_geomz)

    @property
    def linear_geovars(self) -> tuple[str, ...]:
        return tuple(STATE_GEOVAL[v] for v in dict.fromkeys(self.op_vars))

    # ---- the trajectory's factors --------------------------------------------------------------
    @staticmethod
    def _low(gv: Mapping[str, np.ndarray], g: str) -> np.ndarray | None:
        if g not in gv:
            return None
        a = np.asarray(gv[g], dtype=np.float64)
        return a[:, 0] if a.shape[1] == 1 else a[:, -1]

    def _factors(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> dict:
        grav, r_d, gamma, transfer = self._rda
        low = {g: self._low(gv, g) for g in (vc.PS, vc.T, vc.SH, vc.UZ, vc.UM, T2, U10, V10, Q2, XLAND,
                                              self.geovar_sfc_geomz)}
        n = obs.n_locs
        elev = obs.get_f64("MetaData", self.station_altitude)
        inputs = [low[self.geovar_sfc_geomz], low[vc.T], elev]
        for g in (vc.PS, vc.SH, vc.UZ, vc.UM):
            if g in self._state():
                inputs.append(low[g])
        valid = np.ones(n, dtype=bool)
        for a in inputs:
            valid &= np.isfinite(a) & (a != MISSING)
        safe = {k: (None if a is None else np.where(valid, a, 0.0)) for k, a in low.items()}
        safe[vc.T] = np.where(valid, low[vc.T], 288.0)
        t0 = safe[vc.T]
        q0 = safe[vc.SH] if safe[vc.SH] is not None else np.zeros(n)
        dz = np.where(valid, elev, 0.0) - np.where(valid, low[self.geovar_sfc_geomz], 0.0)
        q2 = None
        if safe[Q2] is not None:                       # MPAS q2 is a mixing ratio wrt dry air; q0 is specific
            q2 = vc.w_to_q(safe[Q2])
        # RDA's per-cell path (compute_surface_transfer_fields, as its global run feeds f_10m_cell and the
        # offset cells): an unclipped qv0 in the q offset and the 0.8575 wind fallback without a land mask
        have10 = safe[U10] is not None and safe[V10] is not None
        res = transfer(u0_bg=safe[vc.UZ], v0_bg=safe[vc.UM], T0_bg=t0, qv0_bg=q0,
                       u10_bg=safe[U10] if have10 else None, v10_bg=safe[V10] if have10 else None,
                       t2_bg=safe[T2], q2_bg=q2, xland_bg=safe[XLAND])
        tv_ref = np.maximum(t0 * (1.0 + 0.608 * np.maximum(q0, 0.0)), 180.0)
        f = {"valid": valid, "dz": dz, "ps_factor": np.exp(-grav * dz / (r_d * tv_ref))}
        if have10 or safe[XLAND] is not None:
            f["f10"] = np.clip(res["f_10m_cell"], 0.50, 1.00)
        else:
            f["f10"] = np.ones(n)
        f["t_offset"] = np.clip(res.get("t_sfc_offset_cell", np.zeros(n)), -4.0, 4.0) - gamma * dz
        f["q_offset"] = np.clip(res.get("qv_sfc_offset_cell", np.zeros(n)), -2.0e-3, 2.0e-3)
        f["low"] = safe
        return f

    def simulate(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> np.ndarray:
        f = self._factors(gv, obs)
        low, n = f["low"], obs.n_locs
        hofx = self._new_hofx(n)
        for v, j in zip(self.op_vars, self.op_index):
            if v == "stationPressure":
                h = low[vc.PS] * f["ps_factor"]
            elif v == "airTemperature":
                h = low[vc.T] + f["t_offset"]
            elif v == "specificHumidity":
                h = low[vc.SH] + f["q_offset"]
            else:
                h = low[STATE_GEOVAL[v]] * f["f10"]
            bad = ~f["valid"]
            sig = float(self.gross_check_sigma)
            if sig > 0.0 and v in ("stationPressure", "airTemperature") and obs.has("ObsValue", v) \
                    and obs.has("ObsError", v):
                yo, err = obs.get_f64("ObsValue", v), obs.get_f64("ObsError", v)
                ok = (yo != MISSING) & (err != MISSING) & np.isfinite(yo) & np.isfinite(err)
                bad = bad | (ok & (np.abs(h - yo) > sig * err))
            hofx[:, j] = np.where(bad, MISSING, h)
        return hofx

    # ---- linear --------------------------------------------------------------------------------
    def set_trajectory(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> None:
        f = self._factors(gv, obs)
        self._valid = f["valid"]
        self._ps_factor, self._f10 = f["ps_factor"], f["f10"]
        self._shape = {g: np.asarray(gv[g]).shape for g in self.linear_geovars}

    def _scale(self, v: str) -> np.ndarray | float:
        return self._ps_factor if v == "stationPressure" else self._f10 if v in ("windEastward", "windNorthward") else 1.0

    def tl(self, dgv: Mapping[str, np.ndarray]) -> np.ndarray:
        nloc = next(iter(self._shape.values()))[0]
        dy = self._new_hofx(nloc)
        for v, j in zip(self.op_vars, self.op_index):
            a = np.asarray(dgv[STATE_GEOVAL[v]], dtype=np.float64)
            dy[:, j] = np.where(self._valid, a[:, 0 if a.shape[1] == 1 else -1] * self._scale(v), MISSING)
        return dy

    def ad(self, dy: np.ndarray) -> dict[str, np.ndarray]:
        out = {g: np.zeros(s) for g, s in self._shape.items()}
        for v, j in zip(self.op_vars, self.op_index):
            a = out[STATE_GEOVAL[v]]
            lev = 0 if a.shape[1] == 1 else -1
            a[:, lev] += np.where(self._valid & (dy[:, j] != MISSING), dy[:, j] * self._scale(v), 0.0)
        return out
