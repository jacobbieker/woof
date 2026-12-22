"""The full linear form of hex's H: the derivative of the nonlinear ``H(add_incr(x, dx))`` (opt-in).

UFO's linear operators, which hex var minimises with by default (``linearisation="ufo"``), hold parts of
the nonlinear operator fixed: ``VertInterp``'s weights do not move with the pressure profile, nor its 10 m
wind factor with the wind; ``GnssroRefNCEP`` holds the extrapolated pressure's temperature; and the linear
``Model2GeoVars`` drops the pressure increment that ``add_incr``'s hydrostatic balance makes from T, qv and
ps.  ``SfcCorrected`` has no linear operator at all.  3D-FGAT holds more still: every observation's linear
operator is taken about the window midpoint.

``linearisation="full"`` keeps all of it: about each observation's own state (each slot's, in FGAT), the
tangent linear is the derivative of the nonlinear operator on the state ``add_incr`` makes, and ``ad`` is
its transpose.  Finite differences of the nonlinear operator are its gate; it has no MPAS-JEDI counterpart,
so a parity run keeps the default.

:class:`FullLinearGetValues` replaces :class:`~woof.hex.var.geovals.LinearGetValues`.  An increment that
carries ``air_pressure`` (a 4D-Var model's slot increment) gives the pressure itself; otherwise it follows
from ``add_incr``'s balance and humidity cut.  The 2 m, 10 m and skin fields of the state are held, as
``add_incr`` leaves them.  :func:`full_operator` gives the operators' full linear forms.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from . import geovals as gvm
from . import ufo
from . import varchange as vc
from .geometry import HexVarGeometry
from .interp import MISSING, BarycentricInterpolator
from .ioda import ObsSpace

LINEARISATIONS = ("ufo", "full")
_EPS = vc.RV / vc.RGAS - 1.0
#: state fields ``add_incr`` does not touch, so their increment is zero
HELD = frozenset({"eastward_wind_at_10m", "northward_wind_at_10m", "air_temperature_at_2m",
                  "skin_temperature_at_surface", gvm.Q2, gvm.XLAND})


def check_linearisation(name: str) -> str:
    if name not in LINEARISATIONS:
        raise ufo.OperatorRefusal(f"linearisation {name!r} (one of {LINEARISATIONS})")
    return name


# ---------------------------------------------------------------------------------------------
# GeoVaLs
# ---------------------------------------------------------------------------------------------
class FullLinearGetValues:
    """The derivative of ``Model2GeoVars(add_incr(state, dx))``, interpolated; and its adjoint."""

    def __init__(self, geom: HexVarGeometry, state: Mapping[str, np.ndarray], interp: BarycentricInterpolator,
                 names: Iterable[str]) -> None:
        self.interp = interp
        self.names = tuple(dict.fromkeys(names))
        known = {vc.P, vc.T, vc.UZ, vc.UM, vc.QV, vc.SH, vc.PS, gvm.TV, gvm.FACT10} | HELD | gvm.GEOMETRIC
        bad = [g for g in self.names if g not in known]
        if bad:
            raise gvm.GeoVaLsRefusal(f"no full linear GeoVaL for {bad}")
        self.n_cells, self.n_levels = geom.n_cells, geom.n_levels
        self.balance = self.cut = self.clip = None
        need = set(self.names)
        if need & {gvm.TV, vc.QV, vc.P}:
            self.t = gvm._need(state, vc.T, "the full linear form")
            self.sh = gvm._need(state, vc.SH, "the full linear form")
            self.w = vc.q_to_w(self.sh)
        if need & {gvm.TV, vc.QV, vc.P, vc.SH}:
            p = gvm._need(state, vc.P, "the full linear form")
            self.cut = np.zeros(p.shape, dtype=bool)
            self.cut[:, vc.SH_CUT_LEVEL:] = p[:, vc.SH_CUT_LEVEL:] <= vc.SH_CUT_PRESSURE
            # add_incr clips a negative humidity to zero, after the balance has used its increment
            self.clip = self.cut | (gvm._need(state, vc.SH, "the full linear form") < 0.0)
        if vc.P in need:
            if geom.zgrid is None:
                raise gvm.GeoVaLsRefusal("the full linear form integrates hydrostatically and needs zgrid")
            qv = np.asarray(state[vc.QV], dtype=np.float64) if vc.QV in state else self.w
            #: only the columns the locations read: the balance is per column, its coefficients are not small
            self.cols = c = np.unique(interp.index[interp.valid])
            self.balance = vc.HydrostaticBalance(geom.zgrid[c], self.t[c], qv[c], gvm._need(state, vc.PS, vc.P)[c], p[c])
        if gvm.FACT10 in need:
            u, v = (gvm._need(state, k, gvm.FACT10)[:, 0] for k in (vc.UZ, vc.UM))
            f = gvm.model_to_geovars(geom, state, (gvm.FACT10,))[gvm.FACT10]
            f10 = np.sqrt(gvm._need(state, "eastward_wind_at_10m", gvm.FACT10) ** 2
                          + gvm._need(state, "northward_wind_at_10m", gvm.FACT10) ** 2)
            s2 = u ** 2 + v ** 2
            live = (f10 > 0.0) & (s2 > 0.0)     # elsewhere the factor is the constant 1
            r = np.where(live, -f / np.where(live, s2, 1.0), 0.0)
            self.fu, self.fv = r * u, r * v

    def _shape(self, name: str) -> tuple[int, ...]:
        return (self.n_cells,) if vc.is_surface(name) else (self.n_cells, self.n_levels)

    def _dsh(self, dx: Mapping[str, np.ndarray]) -> np.ndarray:
        d = np.asarray(dx[vc.SH], dtype=np.float64) if vc.SH in dx else np.zeros(self._shape(vc.SH))
        return d if vc.P in dx else np.where(self.clip, 0.0, d)   # add_incr's doing, not a model's

    def tl(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        def get(name: str) -> np.ndarray:
            return np.asarray(dx[name], dtype=np.float64) if name in dx else np.zeros(self._shape(name))

        out: dict[str, np.ndarray] = {}
        for g in self.names:
            if g == vc.SH:
                cell = self._dsh(dx)
            elif g == vc.QV:
                cell = vc.q_to_w_tl(self._dsh(dx), self.sh)
            elif g == gvm.TV:
                cell = get(vc.T) * (1.0 + _EPS * np.maximum(0.0, self.w)) + self.t * _EPS * vc.q_to_w_tl(self._dsh(dx), self.sh)
            elif g == vc.P:
                cell = get(vc.P)
                if vc.P not in dx:
                    c = self.cols
                    dsh = np.where(self.cut[c], 0.0, get(vc.SH)[c])
                    cell[c] = self.balance.tl(get(vc.T)[c], vc.q_to_w_tl(dsh, self.sh[c]), get(vc.PS)[c])[0]
            elif g == gvm.FACT10:
                cell = self.fu * get(vc.UZ)[:, 0] + self.fv * get(vc.UM)[:, 0]
            elif g in (vc.T, vc.UZ, vc.UM, vc.PS):
                cell = get(g)
            else:                               # held by add_incr, or geometry
                surface = g in HELD or g in (gvm.SFC_GPH, gvm.SFC_GEOMZ)
                cell = np.zeros(self.n_cells if surface else (self.n_cells, self.n_levels))
            out[g] = gvm._to_geoval(self.interp, cell)
        return out

    def ad(self, dgv: Mapping[str, np.ndarray], keys: Iterable[str]) -> dict[str, np.ndarray]:
        keys = tuple(keys)
        given = vc.P in keys
        a = {k: np.zeros(self._shape(k)) for k in (vc.T, vc.SH, vc.UZ, vc.UM, vc.PS, vc.P)}
        through_p = None
        for g in reversed(self.names):
            if g not in dgv or g in HELD or g in gvm.GEOMETRIC:
                continue
            cell = gvm._from_geoval_ad(self.interp, dgv[g], g in (vc.PS, gvm.FACT10))
            if g == vc.QV:
                a[vc.SH] += vc.q_to_w_ad(cell, self.sh)
            elif g == gvm.TV:
                a[vc.T] += cell * (1.0 + _EPS * np.maximum(0.0, self.w))
                a[vc.SH] += vc.q_to_w_ad(self.t * _EPS * cell, self.sh)
            elif g == vc.P and not given:
                c = self.cols                   # the other columns' adjoint is zero
                zero = np.zeros((c.size, self.n_levels))
                dt, dqv, dps = self.balance.ad(cell[c], zero, zero)
                a[vc.T][c] += dt
                through_p = np.where(self.cut[c], 0.0, vc.q_to_w_ad(dqv, self.sh[c]))
                a[vc.PS][c] += dps
            elif g == gvm.FACT10:
                a[vc.UZ][:, 0] += self.fu * cell
                a[vc.UM][:, 0] += self.fv * cell
            else:
                a[g] += cell
        if self.cut is not None and not given:
            a[vc.SH] = np.where(self.clip, 0.0, a[vc.SH])
        if through_p is not None:
            a[vc.SH][self.cols] += through_p
        return {k: a[k] for k in keys if k in a}


# ---------------------------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------------------------
class _Full:
    """One operator's full linear form about a trajectory: ``linear_geovars``, ``tl`` and ``ad`` as
    :class:`~woof.hex.var.ufo.Operator`'s, the coefficients of every GeoVaL held in ``coef``."""

    has_linear = True
    optional_geovars = ()

    def __init__(self, op: ufo.Operator) -> None:
        self.op = op
        self.geovars = self.linear_geovars = tuple(dict.fromkeys(op.geovars))

    def set_trajectory(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> None:
        self.shape = {g: np.asarray(gv[g]).shape for g in self.linear_geovars}
        #: per simulated-variable column: (geovar, level index, coefficient) terms, each (nlocs,)
        self.terms: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        h = np.asarray(self.op.simulate(gv, obs), dtype=np.float64)
        self.ok = (h != MISSING) & np.isfinite(h)
        with np.errstate(all="ignore"):          # rows without a value have coefficients that are never used
            self._linearise({g: np.asarray(gv[g], dtype=np.float64) for g in self.linear_geovars}, obs, h)

    def _linearise(self, gv, obs, h) -> None:
        raise NotImplementedError

    def tl(self, dgv: Mapping[str, np.ndarray]) -> np.ndarray:
        nloc = self.ok.shape[0]
        rows = np.arange(nloc)
        dy = np.zeros((nloc, len(self.op.simulated)))
        for j, terms in self.terms.items():
            ok = self.ok[:, j]
            s = np.zeros(nloc)
            for g, lev, c in terms:
                a = np.asarray(dgv[g], dtype=np.float64)[rows, lev]
                ok = ok & (a != MISSING)
                s = s + np.where(ok, c, 0.0) * np.where(ok, a, 0.0)
            dy[:, j] = np.where(ok, s, MISSING)
        return dy

    def ad(self, dy: np.ndarray) -> dict[str, np.ndarray]:
        rows = np.arange(self.ok.shape[0])
        out = {g: np.zeros(s) for g, s in self.shape.items()}
        for j, terms in self.terms.items():
            y = np.asarray(dy[:, j], dtype=np.float64)
            ok = self.ok[:, j] & (y != MISSING)
            for g, lev, c in terms:              # one level per location: no two additions share an element
                out[g][rows, lev] += np.where(ok, c, 0.0) * np.where(ok, y, 0.0)
        return out


def _inside(o: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Where the weights move with the profile: the coordinate lies strictly within it."""

    return (o > np.minimum(v[:, 0], v[:, -1])) & (o < np.maximum(v[:, 0], v[:, -1]))


class FullVertInterp(_Full):
    def _linearise(self, gv, obs, h) -> None:
        op, rows = self.op, np.arange(obs.n_locs)
        wi, wf = op._weights(gv, obs)
        k = np.where(wi >= 0, wi, 0)
        p = gv[op.vertical_coordinate]
        o = obs.get_f64(op.observation_vertical_coordinate_group, op.observation_vertical_coordinate)
        v = p
        if op.log:
            o, v = np.log(o), np.log(p)
        v0, v1 = v[rows, k], v[rows, k + 1]
        move = _inside(o, v)
        dw0 = np.where(move, (v1 - o) / (v1 - v0) ** 2, 0.0)     # d(wf)/d(v0), d(wf)/d(v1)
        dw1 = np.where(move, (o - v0) / (v1 - v0) ** 2, 0.0)
        if op.log:
            dw0, dw1 = dw0 / p[rows, k], dw1 / p[rows, k + 1]
        scale = op._scaling(gv, obs, linear=False)
        s = np.ones(obs.n_locs) if scale is None else scale
        for var, j in zip(op.op_vars, op.op_index):
            f = gv[op.alias(var)]
            a, b = f[rows, k], f[rows, k + 1]
            g = op.alias(var)
            self.terms[j] = [(g, k, s * wf), (g, k + 1, s * (1.0 - wf)),
                             (op.vertical_coordinate, k, s * (a - b) * dw0),
                             (op.vertical_coordinate, k + 1, s * (a - b) * dw1)]
            if op.hofx_scaling_field and op.hofx_scaling_field_group == "GeoVaLs":
                self.terms[j].append((op.hofx_scaling_field, np.zeros(obs.n_locs, dtype=np.int64),
                                      a * wf + b * (1.0 - wf)))


class FullIdentity(_Full):
    def _linearise(self, gv, obs, h) -> None:
        n = obs.n_locs
        for var, j in zip(self.op.op_vars, self.op.op_index):
            g = self.op.alias(var)
            self.terms[j] = [(g, np.full(n, self.op._level(gv[g])), np.ones(n))]


class FullGnssroRefNCEP(_Full):
    def _linearise(self, gv, obs, h) -> None:
        op, rows = self.op, np.arange(obs.n_locs)
        obs_h, wi, wf = op._setup(gv, obs)
        k = np.where(wi >= 0, wi, 0)
        t, q, p, z = (gv[g] for g in (op.T, op.Q, op.P, op.Z))
        e = ufo.RV_OVER_RD - 1.0
        gt = t[rows, k] * wf + t[rows, k + 1] * (1.0 - wf)
        gq = q[rows, k] * wf + q[rows, k + 1] * (1.0 - wf)
        tw, qw, pw = t[rows, k], q[rows, k], p[rows, k]
        s = gt * (1.0 + e * gq / (1.0 - gq)) + tw * (1.0 + e * qw / (1.0 - qw))
        x = 2.0 * ufo.GRAV * (obs_h - z[rows, k]) / ufo.RD
        gp = pw * np.exp(-x / s)
        gps = gp * x / s ** 2                    # d(gp)/d(s)
        d = ufo.RD_OVER_RV + (1.0 - ufo.RD_OVER_RV) * gq
        n_a, n_b, n_c = op.n_a, op.n_b, op.n_c
        r = n_a / gt + n_b * gq / (gt ** 2 * d) + n_c * gq / (gt * d)          # refractivity / gp
        r_t = -n_a / gt ** 2 - 2.0 * n_b * gq / (gt ** 3 * d) - n_c * gq / (gt ** 2 * d)
        r_q = (n_b / gt ** 2 + n_c / gt) * ufo.RD_OVER_RV / d ** 2
        c_t = gp * r_t + r * gps * (1.0 + e * gq / (1.0 - gq))                 # to the interpolated T, q
        c_q = gp * r_q + r * gps * gt * e / (1.0 - gq) ** 2
        self.terms[op.op_index[0]] = [
            (op.T, k, c_t * wf + r * gps * (1.0 + e * qw / (1.0 - qw))), (op.T, k + 1, c_t * (1.0 - wf)),
            (op.Q, k, c_q * wf + r * gps * tw * e / (1.0 - qw) ** 2), (op.Q, k + 1, c_q * (1.0 - wf)),
            (op.P, k, r * gp / pw)]


class FullSfcCorrected(_Full):
    """The derivative of the binary64 UKMO correction (exact mode's binary32 roundings have none)."""

    def _linearise(self, gv, obs, h) -> None:
        op, n, rows = self.op, obs.n_locs, np.arange(obs.n_locs)
        power = (ufo.LCLR * ufo.RD) / ufo.GRAV
        obs_p = obs.get_f64("ObsValue", "stationPressure")
        obs_h = obs.get_f64("MetaData", op.station_altitude)
        ps, hs = gv["air_pressure_at_surface"][:, 0], gv[op.geovar_sfc_geomz][:, 0]
        p, tv = gv["air_pressure"], gv["virtual_temperature"]
        wi, wf = ufo.vert_interp_weights(np.full(n, 2000.0), gv[op.geovar_geomz])
        k = np.where(wi >= 0, wi, 0)
        p2 = p[rows, k] * wf + p[rows, k + 1] * (1.0 - wf)
        t2 = tv[rows, k] * wf + tv[rows, k + 1] * (1.0 - wf)
        dz = ufo.LCLR * (hs - obs_h)
        ts = t2 * (ps / p2) ** power
        po = ps * (1.0 + dz / ts) ** (1.0 / power)
        # hofx = obs_p - obs_p * ps / po + ps, and ps / po depends on ts only
        c_ts = -obs_p * (ps / po) * dz / (power * ts * (ts + dz))
        # a location the correction leaves alone gives the model's surface pressure
        done = ((obs_h != MISSING) & (obs_p != MISSING) & (hs != MISSING) & (ps != MISSING) & (p2 != MISSING)
                & np.isfinite(ts) & np.isfinite(po))
        c_ts = np.where(done, c_ts, 0.0)
        c_t2, c_p2 = c_ts * ts / t2, -c_ts * power * ts / p2
        zero = np.zeros(n, dtype=np.int64)
        self.terms[op.op_index[0]] = [
            ("air_pressure_at_surface", zero, 1.0 + np.where(done, c_ts * power * ts / ps, 0.0)),
            ("virtual_temperature", k, np.where(done, c_t2 * wf, 0.0)),
            ("virtual_temperature", k + 1, np.where(done, c_t2 * (1.0 - wf), 0.0)),
            ("air_pressure", k, np.where(done, c_p2 * wf, 0.0)),
            ("air_pressure", k + 1, np.where(done, c_p2 * (1.0 - wf), 0.0))]


FULL = {ufo.VertInterp: FullVertInterp, ufo.Identity: FullIdentity, ufo.GnssroRefNCEP: FullGnssroRefNCEP,
        ufo.SfcCorrected: FullSfcCorrected}


def full_operator(op: ufo.Operator) -> _Full:
    """The full linear form of a nonlinear operator."""

    if getattr(op, "mode", "correct") == "exact":
        raise ufo.OperatorRefusal("linearisation full has no MPAS-JEDI counterpart, so it does not run in mode exact")
    if type(op) not in FULL:
        raise ufo.OperatorRefusal(f"linearisation full: {type(op).__name__} has no full linear form "
                                  f"({', '.join(c.__name__ for c in FULL)} do)")
    return FULL[type(op)](op)


__all__ = ["FULL", "LINEARISATIONS", "FullLinearGetValues", "check_linearisation", "full_operator"]
