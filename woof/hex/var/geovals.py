"""GeoVaLs on hex: model fields to UFO's geophysical variables, interpolated to observation locations.

Ports of MPAS-JEDI 4.0.1 (Apache-2.0):

* ``VariableChange/Model2GeoVars`` (``mpasjedi_vc_model2geovars_mod.F90`` ``changevar``) for the
  variables the H2a operators ask for: the "identity" fields of ``geovars.yaml`` are copied from
  the state, ``virtual_temperature`` is ``tw_to_tv(T, q_to_w(sh))`` (``mpas2ufo_vars_mod``),
  ``geopotential_height`` and ``height_above_mean_sea_level`` are the mid-level heights
  ``0.5 (zgrid(k) + zgrid(k+1))`` (``mpas_geom_mod`` ``full_to_half_levels``),
  ``*_at_surface`` heights are ``zgrid(1)`` and ``wind_reduction_factor_at_10m`` is
  ``|v10| / |v(level 1)|`` (1 where the 10 m wind is zero);
* ``LinearVariableChange/Model2GeoVars`` (``mpasjedi_lvc_model2geovars_mod.F90`` ``multiply`` and
  ``multiplyAD``): identity fields copied when the increment has them (otherwise zero, as there),
  ``virtual_temperature`` through ``q_to_w_tl`` and ``tw_to_tv_tl`` about the trajectory;
* ``oops::GetValues``: each field interpolated with :class:`~woof.hex.var.interp.BarycentricInterpolator`
  and the levels reversed, so GeoVaLs are top-down (UFO's default; MPAS is bottom-up).

GeoVaLs are a dict ``name -> (nlocs, nlev)`` binary64 array, top-down; surface fields have one
level.  Model fields are (nCells, nVertLevels) bottom-up, or (nCells,).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from . import varchange as vc
from .geometry import HexVarGeometry
from .interp import MISSING, BarycentricInterpolator

#: geovars.yaml "mpas identity field" entries H2a uses (geovar -> state variable)
IDENTITY = {
    vc.P: vc.P, vc.T: vc.T, vc.UZ: vc.UZ, vc.UM: vc.UM, vc.QV: vc.QV, vc.SH: vc.SH, vc.PS: vc.PS,
    "eastward_wind_at_10m": "eastward_wind_at_10m", "northward_wind_at_10m": "northward_wind_at_10m",
    "air_temperature_at_2m": "air_temperature_at_2m",
    "skin_temperature_at_surface": "skin_temperature_at_surface",
    "water_vapor_mixing_ratio_wrt_dry_air_at_2m": "water_vapor_mixing_ratio_wrt_dry_air_at_2m",
    "land_sea_mask": "land_sea_mask",
}
Q2 = "water_vapor_mixing_ratio_wrt_dry_air_at_2m"   # MPAS q2 (mixing ratio wrt dry air), RdaSurface's 2 m humidity
XLAND = "land_sea_mask"                              # MPAS xland (1 land, 2 water), RdaSurface's land mask
TV = "virtual_temperature"
GPH = "geopotential_height"
GEOMZ = "height_above_mean_sea_level"
SFC_GPH = "geopotential_height_at_surface"
SFC_GEOMZ = "height_above_mean_sea_level_at_surface"
FACT10 = "wind_reduction_factor_at_10m"
DERIVED = (TV, GPH, GEOMZ, SFC_GPH, SFC_GEOMZ, FACT10)
#: GeoVaLs the linear variable change cannot change (geometry only): zero increments
GEOMETRIC = frozenset({GPH, GEOMZ, SFC_GPH, SFC_GEOMZ})

#: MPAS file fields -> state variables beyond :func:`~woof.hex.var.varchange.model_to_analysis`
MPAS_EXTRA = {"u10": "eastward_wind_at_10m", "v10": "northward_wind_at_10m", "t2m": "air_temperature_at_2m",
              "skintemp": "skin_temperature_at_surface", "q2": "water_vapor_mixing_ratio_wrt_dry_air_at_2m",
              "xland": "land_sea_mask"}


class GeoVaLsRefusal(ValueError):
    """A GeoVaL H2a does not port, or a state that lacks what one needs."""


def state_from_mpas(fields: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """MPAS fields (an ``mpasout``/restart, binary64) -> the MPAS-JEDI state variables H2a uses."""

    out = vc.model_to_analysis(fields)
    for mpas, name in MPAS_EXTRA.items():
        if mpas in fields:
            out[name] = np.asarray(fields[mpas], dtype=np.float64)
    return out


def tw_to_tv(t: np.ndarray, w: np.ndarray) -> np.ndarray:
    return t * (1.0 + (vc.RV / vc.RGAS - 1.0) * w)


def _need(state: Mapping[str, np.ndarray], name: str, geovar: str) -> np.ndarray:
    if name not in state:
        raise GeoVaLsRefusal(f"the state has no {name} (needed for the GeoVaL {geovar})")
    return np.asarray(state[name], dtype=np.float64)


def model_to_geovars(geom: HexVarGeometry, state: Mapping[str, np.ndarray], names: Iterable[str]) -> dict[str, np.ndarray]:
    """``Model2GeoVars::changeVar`` on the cells (bottom-up), for ``names``."""

    out: dict[str, np.ndarray] = {}
    for g in names:
        if g in out:
            continue
        if g in IDENTITY:
            out[g] = _need(state, IDENTITY[g], g)
        elif g == TV:
            out[g] = tw_to_tv(_need(state, vc.T, g), vc.q_to_w(_need(state, vc.SH, g)))
        elif g in (GPH, GEOMZ):
            out[g] = geom.zmid
        elif g in (SFC_GPH, SFC_GEOMZ):
            if geom.zgrid is None:
                raise GeoVaLsRefusal(f"{g} needs the geometry's zgrid")
            out[g] = np.asarray(geom.zgrid[:, 0], dtype=np.float64)
        elif g == FACT10:
            u10, v10 = _need(state, "eastward_wind_at_10m", g), _need(state, "northward_wind_at_10m", g)
            uu, vv = _need(state, vc.UZ, g)[:, 0], _need(state, vc.UM, g)[:, 0]
            f10 = np.sqrt(u10 ** 2 + v10 ** 2)
            f1 = np.sqrt(uu ** 2 + vv ** 2)
            with np.errstate(divide="ignore", invalid="ignore"):   # a calm lowest level: 1, not infinity
                out[g] = np.where((f10 > 0.0) & (f1 > 0.0), f10 / f1, 1.0)
        else:
            raise GeoVaLsRefusal(f"GeoVaL {g!r} is not ported (H2a: identity fields and {', '.join(DERIVED)})")
    return out


def neutral_10m_winds(geom: HexVarGeometry, fields: Mapping[str, np.ndarray], roughness) -> dict[str, np.ndarray]:
    """``u10`` and ``v10`` for a background without them (opt-in; MPAS-JEDI has no such fallback): the lowest
    level's cell wind times ``log(10 / z0) / log(z1 / z0)``, the neutral profile over ``roughness`` z0 (metres, a
    number or (nCells,))."""

    if geom.zgrid is None:
        raise GeoVaLsRefusal("neutral 10 m winds need the geometry's zgrid")
    z0 = np.broadcast_to(np.asarray(roughness, dtype=np.float64), (geom.n_cells,))
    z1 = geom.zmid[:, 0] - geom.zgrid[:, 0]
    if not np.all((z0 > 0.0) & (z0 < np.minimum(z1, 10.0))):
        raise GeoVaLsRefusal("neutral 10 m winds: the roughness must lie between 0 and both 10 m and the lowest level")
    f = np.log(10.0 / z0) / np.log(z1 / z0)
    return {"u10": np.asarray(fields["uReconstructZonal"], dtype=np.float64)[:, 0] * f,
            "v10": np.asarray(fields["uReconstructMeridional"], dtype=np.float64)[:, 0] * f}


def _to_geoval(interp: BarycentricInterpolator, field: np.ndarray) -> np.ndarray:
    v = interp.apply(field)
    return v[:, None] if v.ndim == 1 else v[:, ::-1].copy()


def _from_geoval_ad(interp: BarycentricInterpolator, gv: np.ndarray, surface: bool) -> np.ndarray:
    g = np.asarray(gv, dtype=np.float64)
    return interp.apply_ad(g[:, 0] if surface else g[:, ::-1])


def get_values(geom: HexVarGeometry, state: Mapping[str, np.ndarray], interp: BarycentricInterpolator,
               names: Iterable[str]) -> dict[str, np.ndarray]:
    """GeoVaLs (top-down, (nlocs, nlev)) of ``names`` from a state (``oops::GetValues::fillGeoVaLs``)."""

    cells = model_to_geovars(geom, state, names)
    return {g: _to_geoval(interp, f) for g, f in cells.items()}


class LinearGetValues:
    """``LinearVariableChange/Model2GeoVars`` then the interpolation, tangent linear and adjoint.

    ``x`` is an analysis increment (JEDI names, (nCells, nlev) bottom-up or (nCells,)); the
    GeoVaLs increments are top-down.  A GeoVaL taken from a variable the increment does not hold
    is zero, as in MPAS-JEDI, and so is a height GeoVaL."""

    def __init__(self, geom: HexVarGeometry, state: Mapping[str, np.ndarray], interp: BarycentricInterpolator,
                 names: Iterable[str]):
        self.interp = interp
        self.names = tuple(dict.fromkeys(names))
        bad = [g for g in self.names if g not in IDENTITY and g not in (TV,) and g not in GEOMETRIC]
        if bad:
            raise GeoVaLsRefusal(f"no linear GeoVaL for {bad}")
        self.n_levels = geom.n_levels
        if TV in self.names:
            self.t = _need(state, vc.T, TV)
            self.sh = _need(state, vc.SH, TV)
            self.w = vc.q_to_w(self.sh)

    def _surface(self, g: str) -> bool:
        return g in (vc.PS, SFC_GPH, SFC_GEOMZ) or g.endswith("_at_10m") or g.endswith("_at_2m") or g.endswith("_at_surface")

    def tl(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        nloc = self.interp.n_locs
        for g in self.names:
            surface = self._surface(g)
            if g == TV and (vc.T in dx or vc.SH in dx):        # an absent increment is zero
                cell = np.zeros_like(self.t)
                if vc.T in dx:
                    cell = cell + np.asarray(dx[vc.T], dtype=np.float64) * (1.0 + (vc.RV / vc.RGAS - 1.0) * self.w)
                if vc.SH in dx:
                    dw = vc.q_to_w_tl(np.asarray(dx[vc.SH], dtype=np.float64), self.sh)
                    cell = cell + self.t * (vc.RV / vc.RGAS - 1.0) * dw
                out[g] = _to_geoval(self.interp, cell)
            elif g in IDENTITY and IDENTITY[g] in dx:
                out[g] = _to_geoval(self.interp, dx[IDENTITY[g]])
            else:
                out[g] = np.zeros((nloc, 1 if surface else self.n_levels))
                out[g][~self.interp.valid] = MISSING
        return out

    def ad(self, dgv: Mapping[str, np.ndarray], keys: Iterable[str]) -> dict[str, np.ndarray]:
        """Adjoint into zeroed increment fields ``keys`` (the analysis variables)."""

        keys = tuple(keys)
        out: dict[str, np.ndarray] = {}
        for g in reversed(self.names):
            if g not in dgv or g in GEOMETRIC:
                continue
            surface = self._surface(g)
            if g == TV:
                cell = _from_geoval_ad(self.interp, dgv[g], surface)
                if vc.T in keys:
                    out[vc.T] = out.get(vc.T, 0.0) + cell * (1.0 + (vc.RV / vc.RGAS - 1.0) * self.w)
                if vc.SH in keys:
                    dw = self.t * (vc.RV / vc.RGAS - 1.0) * cell
                    out[vc.SH] = out.get(vc.SH, 0.0) + vc.q_to_w_ad(dw, self.sh)
            elif g in IDENTITY and IDENTITY[g] in keys:
                name = IDENTITY[g]
                out[name] = out.get(name, 0.0) + _from_geoval_ad(self.interp, dgv[g], surface)
        return out
