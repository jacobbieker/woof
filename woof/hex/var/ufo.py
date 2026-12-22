"""UFO observation operators on hex GeoVaLs, with tangent linears and adjoints.

Ports of UFO (JCSDA, Apache-2.0, the ``ufo`` commit MPAS-JEDI 4.0.1 pins, 28e9c14):

``VertInterp``
    ``operators/vertinterp/ufo_vertinterp_mod.F90`` and ``ufo_vertinterp_tlad_mod.F90`` with
    ``utils/vert_interp.F90`` (``vert_interp_weights``, ``vert_interp_apply[_tl|_ad]``): linear or
    log-linear (``automatic`` for a pressure coordinate) interpolation in a GeoVaL vertical
    coordinate, optionally scaled by a one-level GeoVaL (``hofx scaling field``).
``GnssroRefNCEP``
    ``operators/gnssro/RefNCEP/ufo_gnssro_refncep_mod.F90`` and ``_tlad_mod.F90``: refractivity
    from T, q and a hydrostatically extrapolated pressure at the geopotential height of the
    observation (``gnssro_mod_transform`` ``geometric2geop``).  The linear operator is UFO's
    (GSI's) Jacobian, which holds the pressure fixed rather than differentiating the
    extrapolation; it is kept in both modes (it is the operator MPAS-JEDI minimises with).
``SfcCorrected``
    ``operators/sfccorrected/EvalSurfacePressure.cc`` ``stationPressure_UKMO`` (nonlinear only:
    UFO has no linear operator, MPAS-JEDI pairs it with ``Identity``).
``Identity``
    ``operators/identity/ObsIdentity.cc`` and ``ObsIdentityTLAD.cc``: the GeoVaL at the level
    nearest the surface.

GeoVaLs are top-down (index 0 is the model top), ``(nlocs, nlev)`` binary64; H(x) is
``(nlocs, nvars)`` in the obs space's simulated-variable order (``ioda::ObsVector`` is
location-major).  Missing values are :data:`~woof.hex.var.interp.MISSING` (binary64) and
:data:`~woof.hex.var.interp.MISSING_F32`.

``mode="exact"`` reproduces UFO, including two quirks; ``mode="correct"`` (the default) fixes them:

* ``VertInterp``'s linear operator reads the scaling field as ``vals(0, :)``
  (``ufo_vertinterp_tlad_mod.F90``, ``settraj``), one element before each location's value, so
  the tangent linear scales location ``i`` by location ``i-1``'s factor and the first location by
  the word before the array (under glibc the block's size, zero as a real: ``malloc`` puts it there).
  Exact mode does the same (``tests/test_hex_var_h2e.py``); correct mode uses ``vals(1, :)``.  "Before" is
  the obs space's order in one MPI task's run; with more tasks UFO's neighbours, and its costs, differ.
* ``stationPressure_UKMO`` stores station height, station and model surface pressure, the
  corrected pressure and H(x) in binary32 (``std::vector<float>``).  Exact mode rounds where the
  C++ does; correct mode keeps binary64.

Exact mode also takes UFO's transcendentals where UFO does: ``log``/``exp``/``sin``/``pow`` from
the C library (:mod:`woof.core.host_libm`), and the log of a VertInterp profile from glibc's
libmvec where it loads (:func:`profile_log`), because the Release (``-O3``) build vectorises that
loop.  On glibc x86-64 that gives UFO's words; elsewhere a log-pressure VertInterp is a few ULP off.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .interp import MISSING, MISSING_F32
from .ioda import ObsSpace

MODES = ("correct", "exact")

#: mpas-jedi test/testinput/obsop_name_map.yaml (observation alias file)
ALIASES = {
    "airTemperature": "air_temperature", "windEastward": "eastward_wind", "windNorthward": "northward_wind",
    "specificHumidity": "water_vapor_mixing_ratio_wrt_moist_air", "relativeHumidity": "relative_humidity",
    "pressure": "air_pressure", "virtualTemperature": "virtual_temperature",
    "stationPressure": "air_pressure_at_surface", "surfacePressure": "air_pressure_at_surface",
}
PRESSURE_COORDS = ("air_pressure", "air_pressure_levels", "air_pressure_levels_minus_one")

# ufo_constants_mod.F90 (the C++ ufo::Constants have the same values)
GRAV = 9.80665
RD = 2.8705e2
RV = 4.6150e2
RD_OVER_RV = 0.62198
RV_OVER_RD = RV / RD
LCLR = 0.0065
SEMI_MAJOR = 6378.137e3
SEMI_MINOR = 6356.7523142e3
GRAV_POLAR = 9.8321849378
GRAV_EQUATOR = 9.7803253359
EARTH_OMEGA = 7.292115e-5
GRAV_CONSTANT = 3.986004418e14
FLATTENING = (SEMI_MAJOR - SEMI_MINOR) / SEMI_MAJOR
SOMIGLIANA = (SEMI_MINOR / SEMI_MAJOR) * (GRAV_POLAR / GRAV_EQUATOR) - 1.0
GRAV_RATIO = (EARTH_OMEGA * EARTH_OMEGA * SEMI_MAJOR * SEMI_MAJOR * SEMI_MINOR) / GRAV_CONSTANT
ECCENTRICITY = np.sqrt(SEMI_MAJOR * SEMI_MAJOR - SEMI_MINOR * SEMI_MINOR) / SEMI_MAJOR
DEG2RAD = np.arccos(-1.0) / 180.0


class OperatorRefusal(ValueError):
    """An operator option, or a linear operator, that H2a does not port."""


def _mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    return mode


def _math(mode: str):
    """Exact mode takes ``log``/``exp``/``sin``/``power`` from the C library
    (:mod:`woof.core.host_libm`, as UFO's scalar calls do); correct mode NumPy's."""

    if mode == "exact":
        from woof.core import host_libm
        return host_libm
    return np


def _libmvec_log():
    """glibc's ``_ZGVbN2v_log`` (libmvec, the 2-lane SSE log) called on one lane, or None.

    The lanes are independent, so the low lane of a call is the word a vectorised loop computes."""

    global _LIBMVEC_LOG
    if _LIBMVEC_LOG is None:
        import ctypes
        import platform

        fn = False
        if platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64"):
            try:
                fn = ctypes.CDLL("libmvec.so.1")._ZGVbN2v_log
                fn.restype, fn.argtypes = ctypes.c_double, [ctypes.c_double]
            except (OSError, AttributeError):
                fn = False
        _LIBMVEC_LOG = fn
    return _LIBMVEC_LOG or None


_LIBMVEC_LOG = None


def profile_log(vc: np.ndarray, mode: str) -> np.ndarray:
    """``log`` of a GeoVaL profile (nlocs, nlev) as ``ufo_vertinterp_simobs`` computes it.

    UFO's Release build (gfortran -O3) vectorises the level loop into libmvec's ``_ZGVbN2v_log``
    over level pairs from the top and calls ``log`` for an odd last level; that differs from the C
    library's ``log`` by up to a few ULP.  Exact mode does the same where libmvec is loadable
    (glibc on x86-64) and the C library's ``log`` elsewhere; correct mode is NumPy's ``log``."""

    vc = np.asarray(vc, dtype=np.float64)
    if mode != "exact":
        return np.log(vc)
    from woof.core import host_libm

    out = host_libm.log(vc)
    vlog = _libmvec_log()
    if vlog is not None:
        n = 2 * (vc.shape[1] // 2)
        out[:, :n] = np.vectorize(vlog, otypes=[np.float64])(vc[:, :n])
    return out


# ---------------------------------------------------------------------------------------------
# utils/vert_interp.F90, vectorised over locations (0-based indices; -1 = missing)
# ---------------------------------------------------------------------------------------------
def vert_interp_weights(obl: np.ndarray, vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``vert_interp_weights`` for each location: ``obl`` (nlocs,), ``vec`` (nlocs, nlev)."""

    obl = np.asarray(obl, dtype=np.float64)
    vec = np.asarray(vec, dtype=np.float64)
    nloc, nlev = vec.shape
    wi = np.zeros(nloc, dtype=np.int64)
    wf = np.zeros(nloc)
    inc = vec[:, 0] < vec[:, -1]
    o = obl[:, None]
    lo, hi = vec[:, :-1], vec[:, 1:]
    hit = np.where(inc[:, None], (o >= lo) & (o <= hi), (o >= hi) & (o <= lo))
    k = np.where(hit.any(axis=1), nlev - 2 - np.argmax(hit[:, ::-1], axis=1), 0)  # the last k that matches
    below = np.where(inc, obl < vec[:, 0], obl > vec[:, 0])
    above = np.where(inc, obl > vec[:, -1], obl < vec[:, -1])
    rows = np.arange(nloc)
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = (vec[rows, k + 1] - obl) / (vec[rows, k + 1] - vec[rows, k])
    wi[:] = np.where(below, 0, np.where(above, nlev - 2, k))
    wf[:] = np.where(below, 1.0, np.where(above, 0.0, inner))
    miss = obl == MISSING
    wi[miss] = -1
    wf[miss] = MISSING
    return wi, wf


def vert_interp_apply(fvec: np.ndarray, wi: np.ndarray, wf: np.ndarray) -> np.ndarray:
    """``vert_interp_apply``: f = fvec(wi) wf + fvec(wi+1) (1 - wf), missing in, missing out."""

    fvec = np.asarray(fvec, dtype=np.float64)
    rows = np.arange(fvec.shape[0])
    ok = wi >= 0
    k = np.where(ok, wi, 0)
    a, b = fvec[rows, k], fvec[rows, k + 1]
    out = a * wf + b * (1.0 - wf)
    return np.where(ok & (a != MISSING) & (b != MISSING), out, MISSING)


def vert_interp_apply_ad(fvec_ad: np.ndarray, f_ad: np.ndarray, wi: np.ndarray, wf: np.ndarray) -> None:
    """``vert_interp_apply_ad`` in place (every caller skips a missing ``f_ad``)."""

    rows = np.nonzero(wi >= 0)[0]
    k = wi[rows]
    fvec_ad[rows, k] = fvec_ad[rows, k] + f_ad[rows] * wf[rows]
    fvec_ad[rows, k + 1] = fvec_ad[rows, k + 1] + f_ad[rows] * (1.0 - wf[rows])


def geometric2geop(lat_deg: np.ndarray, z: np.ndarray, *, mode: str = "correct") -> np.ndarray:
    """``gnssro_mod_transform`` ``geometric2geop``: geometric height (m) to geopotential height (m)."""

    lat_deg = np.asarray(lat_deg, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    bad = (lat_deg == MISSING) | (z == MISSING)
    lat_deg = np.where(bad, 0.0, lat_deg)
    sino = _math(mode).sin(DEG2RAD * lat_deg) ** 2
    termg = GRAV_EQUATOR * ((1.0 + SOMIGLIANA * sino) / np.sqrt(1.0 - ECCENTRICITY * ECCENTRICITY * sino))
    termr = SEMI_MAJOR / (1.0 + FLATTENING + GRAV_RATIO - 2.0 * FLATTENING * sino)
    z = np.where(bad, 0.0, z)
    return np.where(bad, MISSING, (termg / GRAV) * ((termr * z) / (termr + z)))


# ---------------------------------------------------------------------------------------------
# operator base
# ---------------------------------------------------------------------------------------------
@dataclass
class Operator:
    """One UFO operator over the obs space's ``simulated`` variables (``variables`` picks a subset)."""

    simulated: Sequence[str]
    variables: Sequence[str] | None = None
    mode: str = "correct"
    aliases: Mapping[str, str] = field(default_factory=lambda: dict(ALIASES))

    def __post_init__(self) -> None:
        _mode(self.mode)
        self.simulated = tuple(self.simulated)
        ops = tuple(self.variables) if self.variables else self.simulated
        missing = [v for v in ops if v not in self.simulated]
        if missing:
            raise OperatorRefusal(f"operator variables {missing} are not simulated variables {self.simulated}")
        self.op_vars = ops
        self.op_index = tuple(self.simulated.index(v) for v in ops)

    def alias(self, v: str) -> str:
        return self.aliases.get(v, v)

    def _new_hofx(self, nloc: int) -> np.ndarray:
        return np.zeros((nloc, len(self.simulated)))

    # nonlinear: geovars, simulate(gv, obs); linear: linear_geovars, set_trajectory, tl, ad
    has_linear = True
    #: GeoVaLs the operator uses when the state has them (trajectory-only; absent ones are skipped)
    optional_geovars = ()


@dataclass
class VertInterp(Operator):
    """UFO ``VertInterp`` (``vertical coordinate`` default ``air_pressure``, observation coordinate
    ``MetaData/pressure``, ``interpolation method`` automatic/linear/log-linear)."""

    vertical_coordinate: str = "air_pressure"
    observation_vertical_coordinate: str = "pressure"
    observation_vertical_coordinate_group: str = "MetaData"
    interpolation_method: str = "automatic"
    hofx_scaling_field: str | None = None
    hofx_scaling_field_group: str = "GeoVaLs"

    def __post_init__(self) -> None:
        super().__post_init__()
        m = self.interpolation_method
        if m == "nearest-neighbor":
            raise OperatorRefusal("VertInterp nearest-neighbor is not ported (H2a)")
        if m not in ("automatic", "linear", "log-linear"):
            raise OperatorRefusal(f"VertInterp interpolation method {m!r}")
        self.log = m == "log-linear" or (m == "automatic" and self.vertical_coordinate in PRESSURE_COORDS)

    @property
    def geovars(self) -> tuple[str, ...]:
        g = [self.vertical_coordinate] + [self.alias(v) for v in self.op_vars]
        if self.hofx_scaling_field and self.hofx_scaling_field_group == "GeoVaLs":
            g.append(self.hofx_scaling_field)
        return tuple(dict.fromkeys(g))

    @property
    def linear_geovars(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.alias(v) for v in self.op_vars))

    def _weights(self, gv: Mapping[str, np.ndarray], obs: ObsSpace):
        vc = np.asarray(gv[self.vertical_coordinate], dtype=np.float64)
        ob = obs.get_f64(self.observation_vertical_coordinate_group, self.observation_vertical_coordinate)
        if self.log:
            with np.errstate(divide="ignore", invalid="ignore"):
                vc = np.where(vc != MISSING, profile_log(np.where(vc != MISSING, vc, 1.0), self.mode), MISSING)
                ob = np.where(ob != MISSING, _math(self.mode).log(np.where(ob != MISSING, ob, 1.0)), MISSING)
        return vert_interp_weights(ob, vc)

    def _scaling(self, gv: Mapping[str, np.ndarray], obs: ObsSpace, linear: bool) -> np.ndarray | None:
        if not self.hofx_scaling_field:
            return None
        if self.hofx_scaling_field_group != "GeoVaLs":
            return obs.get_f64(self.hofx_scaling_field_group, self.hofx_scaling_field)
        field = np.asarray(gv[self.hofx_scaling_field], dtype=np.float64)
        if linear and self.mode == "exact":
            # UFO's settraj reads vals(0, :) of an array that starts at 1: the word before each location's column,
            # which is the previous location's last level.  The first location's is the word before the array: under
            # glibc malloc the block's size, which as a real is about 1e-320, so its derivative is zero.
            before = np.concatenate([np.zeros(min(1, field.shape[0])), field[:-1, -1]])
            if np.any((before == MISSING) & (field[:, 0] != MISSING)):   # its own factor missing: no H(x) there
                raise OperatorRefusal("exact mode: UFO's linear VertInterp would scale a location by its neighbour's "
                                      "missing factor (vals(0, :)); use mode correct or an Identity linear operator")
            return before
        return field[:, 0]

    def simulate(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> np.ndarray:
        wi, wf = self._weights(gv, obs)
        hofx = self._new_hofx(obs.n_locs)
        for v, j in zip(self.op_vars, self.op_index):
            hofx[:, j] = vert_interp_apply(gv[self.alias(v)], wi, wf)
        scale = self._scaling(gv, obs, linear=False)
        if scale is not None:
            for j in self.op_index:                            # missing in, missing out
                ok = (hofx[:, j] != MISSING) & (scale != MISSING)
                hofx[:, j] = np.where(ok, hofx[:, j] * scale, MISSING)
        return hofx

    def set_trajectory(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> None:
        self._wi, self._wf = self._weights(gv, obs)
        self._scale = self._scaling(gv, obs, linear=True)
        self._nlev = {g: np.asarray(gv[g]).shape[1] for g in self.linear_geovars}

    def tl(self, dgv: Mapping[str, np.ndarray]) -> np.ndarray:
        dy = self._new_hofx(self._wi.shape[0])
        for v, j in zip(self.op_vars, self.op_index):
            dy[:, j] = vert_interp_apply(dgv[self.alias(v)], self._wi, self._wf)
            if self._scale is not None:
                ok = (dy[:, j] != MISSING) & (self._scale != MISSING)
                dy[:, j] = np.where(ok, dy[:, j] * self._scale, MISSING)
        return dy

    def ad(self, dy: np.ndarray) -> dict[str, np.ndarray]:
        nloc = self._wi.shape[0]
        out = {g: np.zeros((nloc, n)) for g, n in self._nlev.items()}
        for v, j in zip(self.op_vars, self.op_index):
            h = np.array(dy[:, j], dtype=np.float64)
            ok = h != MISSING
            if self._scale is not None:
                ok &= self._scale != MISSING
                h = np.where(ok, h * self._scale, h)
            vert_interp_apply_ad(out[self.alias(v)], np.where(ok, h, 0.0), np.where(ok, self._wi, -1), self._wf)
        return out


@dataclass
class Identity(Operator):
    """UFO ``Identity``: the GeoVaL at the level nearest the surface (the last, top-down)."""

    level_index_0_is_closest_to_surface: bool = False

    @property
    def geovars(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.alias(v) for v in self.op_vars))

    linear_geovars = geovars

    def _level(self, a: np.ndarray) -> int:
        return 0 if self.level_index_0_is_closest_to_surface else a.shape[1] - 1

    def simulate(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> np.ndarray:
        hofx = self._new_hofx(obs.n_locs)
        for v, j in zip(self.op_vars, self.op_index):
            a = np.asarray(gv[self.alias(v)], dtype=np.float64)
            hofx[:, j] = a[:, self._level(a)]
        return hofx

    def set_trajectory(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> None:
        self._shape = {g: np.asarray(gv[g]).shape for g in self.linear_geovars}

    def tl(self, dgv: Mapping[str, np.ndarray]) -> np.ndarray:
        nloc = next(iter(self._shape.values()))[0]
        dy = self._new_hofx(nloc)
        for v, j in zip(self.op_vars, self.op_index):
            a = np.asarray(dgv[self.alias(v)], dtype=np.float64)
            dy[:, j] = a[:, self._level(a)]
        return dy

    def ad(self, dy: np.ndarray) -> dict[str, np.ndarray]:
        out = {g: np.zeros(s) for g, s in self._shape.items()}
        for v, j in zip(self.op_vars, self.op_index):
            a = out[self.alias(v)]
            lev = self._level(a)
            a[:, lev] = a[:, lev] + np.where(dy[:, j] != MISSING, dy[:, j], 0.0)
        return out


@dataclass
class GnssroRefNCEP(Operator):
    """UFO ``GnssroRefNCEP`` (``obs options: use_compress``)."""

    use_compress: int = 0

    T = "air_temperature"
    Q = "water_vapor_mixing_ratio_wrt_moist_air"
    P = "air_pressure"
    Z = "geopotential_height"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.use_compress == 1:
            self.n_a, self.n_b, n_c = 0.776890, 3.75463e3, 0.712952
        else:
            self.n_a, self.n_b, n_c = 0.7760, 3.739e3, 0.704
        self.n_c = n_c - self.n_a

    geovars = (P, T, Q, Z)
    linear_geovars = (T, Q, P)

    def _setup(self, gv, obs):
        obs_h = geometric2geop(obs.get_f64("MetaData", "latitude"), obs.get_f64("MetaData", "height"), mode=self.mode)
        wi, wf = vert_interp_weights(obs_h, gv[self.Z])
        return obs_h, wi, wf

    def simulate(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> np.ndarray:
        obs_h, wi, wf = self._setup(gv, obs)
        rows = np.arange(obs.n_locs)
        t, q, p, z = (np.asarray(gv[k], dtype=np.float64) for k in (self.T, self.Q, self.P, self.Z))
        ges_t = vert_interp_apply(t, wi, wf)
        ges_q = vert_interp_apply(q, wi, wf)
        tw, qw, pw, zw = t[rows, wi], q[rows, wi], p[rows, wi], z[rows, wi]
        ges_tv = ges_t * (1.0 + (RV_OVER_RD - 1.0) * (ges_q / (1 - ges_q)))
        ges_tv0 = tw * (1.0 + (RV_OVER_RD - 1.0) * (qw / (1 - qw)))
        ges_p = pw / _math(self.mode).exp(2.0 * GRAV * (obs_h - zw) / (RD * (ges_tv + ges_tv0)))
        d = RD_OVER_RV + (1 - RD_OVER_RV) * ges_q
        refr1 = self.n_a * ges_p / ges_t
        refr2 = self.n_b * ges_p * ges_q / ((ges_t * ges_t) * d)
        refr3 = self.n_c * ges_p * ges_q / (ges_t * d)
        hofx = self._new_hofx(obs.n_locs)
        hofx[:, self.op_index[0]] = np.where(wi >= 0, refr1 + refr2 + refr3, MISSING)  # a missing height
        return hofx

    def set_trajectory(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> None:
        obs_h, wi, wf = self._setup(gv, obs)
        rows = np.arange(obs.n_locs)
        t, q, p, z = (np.asarray(gv[k], dtype=np.float64) for k in (self.T, self.Q, self.P, self.Z))
        ges_t = vert_interp_apply(t, wi, wf)
        ges_q = vert_interp_apply(q, wi, wf)
        tw, qw, pw, zw = t[rows, wi], q[rows, wi], p[rows, wi], z[rows, wi]
        tv = ges_t * (1.0 + (RV_OVER_RD - 1.0) * ges_q / (1.0 - ges_q))
        tv0 = tw * (1.0 + (RV_OVER_RD - 1.0) * qw / (1.0 - qw))
        ges_p = pw / _math(self.mode).exp(2.0 * GRAV * (obs_h - zw) / (RD * (tv + tv0)))
        d = (1 - RD_OVER_RV) * ges_q + RD_OVER_RV
        t2 = ges_t * ges_t
        t3 = t2 * ges_t
        n_a, n_b, n_c = self.n_a, self.n_b, self.n_c
        self.jac_t = (-(n_a * ges_p / t2) - n_b * 2.0 * ges_p * ges_q / (d * t3)
                      - n_c * ges_p * ges_q / (d * t2))
        self.jac_q = (n_b * ges_p / (t2 * (d * d)) * RD_OVER_RV
                      + n_c * ges_p / (ges_t * (d * d)) * RD_OVER_RV)
        self.jac_prs = n_a / ges_t + n_b * ges_q / (d * t2) + n_c * ges_q / (d * ges_t)
        self._wi, self._wf = wi, wf
        self._nlev = {g: np.asarray(gv[g]).shape[1] for g in self.linear_geovars}

    def tl(self, dgv: Mapping[str, np.ndarray]) -> np.ndarray:
        gt = vert_interp_apply(dgv[self.T], self._wi, self._wf)
        gq = vert_interp_apply(dgv[self.Q], self._wi, self._wf)
        gp = vert_interp_apply(dgv[self.P], self._wi, self._wf)
        dy = self._new_hofx(self._wi.shape[0])
        ok = (self._wi >= 0) & (gt != MISSING) & (gq != MISSING) & (gp != MISSING)
        dy[:, self.op_index[0]] = np.where(ok, self.jac_t * gt + self.jac_q * gq + self.jac_prs * gp, MISSING)
        return dy

    def ad(self, dy: np.ndarray) -> dict[str, np.ndarray]:
        nloc = self._wi.shape[0]
        out = {g: np.zeros((nloc, n)) for g, n in self._nlev.items()}
        h = np.asarray(dy[:, self.op_index[0]], dtype=np.float64)
        ok = h != MISSING
        h = np.where(ok, h, 0.0)
        wi = np.where(ok, self._wi, -1)
        vert_interp_apply_ad(out[self.T], 0.0 + h * self.jac_t, wi, self._wf)
        vert_interp_apply_ad(out[self.Q], 0.0 + h * self.jac_q, wi, self._wf)
        vert_interp_apply_ad(out[self.P], 0.0 + h * self.jac_prs, wi, self._wf)
        return out


@dataclass
class SfcCorrected(Operator):
    """UFO ``SfcCorrected`` for ``stationPressure`` with ``correction scheme to use: UKMO``.

    Nonlinear only (UFO's ``stationPressure_UKMO::TL`` throws); pair it with :class:`Identity`."""

    correction_scheme: str = "UKMO"
    geovar_geomz: str = "height_above_mean_sea_level"
    geovar_sfc_geomz: str = "height_above_mean_sea_level_at_surface"
    station_altitude: str = "stationElevation"
    has_linear = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.correction_scheme != "UKMO":
            raise OperatorRefusal(f"SfcCorrected scheme {self.correction_scheme!r} is not ported (H2a: UKMO)")
        if list(self.op_vars) != ["stationPressure"]:
            raise OperatorRefusal("SfcCorrected UKMO simulates stationPressure only")
        if "geopotential" in self.geovar_geomz or "geopotential" in self.geovar_sfc_geomz:
            raise OperatorRefusal("SfcCorrected with geopotential heights (Geopotential_to_Geometric_Height) is not ported")

    @property
    def geovars(self) -> tuple[str, ...]:
        return (self.geovar_geomz, self.geovar_sfc_geomz, "air_pressure", "virtual_temperature",
                "air_pressure_at_surface")

    linear_geovars: tuple = ()

    def simulate(self, gv: Mapping[str, np.ndarray], obs: ObsSpace) -> np.ndarray:
        exact = self.mode == "exact"
        f = (lambda a: np.asarray(a, dtype=np.float32)) if exact else (lambda a: np.asarray(a, dtype=np.float64))
        miss = MISSING_F32 if exact else MISSING

        def widen32(a):  # GeoVaLs::get(std::vector<float>): binary64 -> binary32, missing -> missing
            a = np.asarray(a, dtype=np.float64)
            return np.where(a == MISSING, MISSING_F32, a).astype(np.float32) if exact else a

        obs_h = obs.get("MetaData", self.station_altitude) if exact else obs.get_f64("MetaData", self.station_altitude)
        obs_p = obs.get("ObsValue", "stationPressure") if exact else obs.get_f64("ObsValue", "stationPressure")
        mhs = widen32(np.asarray(gv[self.geovar_sfc_geomz])[:, 0])
        mps = widen32(np.asarray(gv["air_pressure_at_surface"])[:, 0])
        z = np.asarray(gv[self.geovar_geomz], dtype=np.float64)
        p = np.asarray(gv["air_pressure"], dtype=np.float64)
        tv = np.asarray(gv["virtual_temperature"], dtype=np.float64)
        nloc = obs.n_locs
        power = (LCLR * RD) / GRAV
        wi, wf = vert_interp_weights(np.full(nloc, 2000.0), z)
        p2000 = vert_interp_apply(p, wi, wf)
        tv2000 = vert_interp_apply(tv, wi, wf)
        adjusted = np.full(nloc, miss, dtype=f(0.0).dtype)
        hofx = np.full(nloc, miss, dtype=f(0.0).dtype)
        first = (obs_h != miss) & (mps != miss) & (mhs != miss)
        second = first & (obs_p != miss) & (p2000 != float(miss)) & (tv2000 != float(miss))
        power_fn = _math(self.mode).power
        with np.errstate(all="ignore"):
            t_sfc = tv2000 * power_fn(mps.astype(np.float64) / p2000, power)
            dz = f(mhs - obs_h)                                  # float - float in exact mode
            t_obs = t_sfc + LCLR * dz.astype(np.float64)
            p_obs = mps.astype(np.float64) * power_fn(t_obs / t_sfc, 1.0 / power)
            num = f(obs_p * mps)                                 # float * float in exact mode
            adj = f(num.astype(np.float64) / p_obs)
        adjusted = np.where(second, adj, np.where(first, obs_p, adjusted))
        have = adjusted != miss
        with np.errstate(all="ignore"):
            h = f(f(obs_p - adjusted) + mps)
        hofx = np.where(have, h, mps)
        out = self._new_hofx(nloc)
        out[:, self.op_index[0]] = hofx.astype(np.float64)
        return out


OPERATORS = {"VertInterp": VertInterp, "Identity": Identity, "GnssroRefNCEP": GnssroRefNCEP,
             "SfcCorrected": SfcCorrected}


#: operators in modules that import this one (loaded on use, so there is no import cycle)
LAZY_OPERATORS = {"RdaSurface": "rda_surface"}


def operator_class(name: str):
    if name in OPERATORS:
        return OPERATORS[name]
    if name in LAZY_OPERATORS:
        import importlib
        return getattr(importlib.import_module(f".{LAZY_OPERATORS[name]}", __package__), name)
    raise OperatorRefusal(f"obs operator {name!r} is not ported (H2a: {', '.join((*OPERATORS, *LAZY_OPERATORS))})")


def make_operator(config: Mapping, simulated: Sequence[str], *, mode: str = "correct") -> Operator:
    """An operator from its YAML ``obs operator`` block (the keys MPAS-JEDI's ctests use)."""

    cfg = dict(config)
    name = cfg.pop("name")
    cls = operator_class(name)
    cfg.pop("observation alias file", None)
    variables = [v["name"] if isinstance(v, Mapping) else v for v in cfg.pop("variables", [])] or None
    kw: dict = {}
    keymap = {
        "vertical coordinate": "vertical_coordinate", "observation vertical coordinate": "observation_vertical_coordinate",
        "observation vertical coordinate group": "observation_vertical_coordinate_group",
        "interpolation method": "interpolation_method", "hofx scaling field": "hofx_scaling_field",
        "hofx scaling field group": "hofx_scaling_field_group", "correction scheme to use": "correction_scheme",
        "geovar_geomz": "geovar_geomz", "geovar_sfc_geomz": "geovar_sfc_geomz", "station_altitude": "station_altitude",
        "level index 0 is closest to surface": "level_index_0_is_closest_to_surface",
        "gross check sigma": "gross_check_sigma",
    }
    options = dict(cfg.pop("obs options", {}) or {})          # the caller's block stays as it was
    if name == "GnssroRefNCEP":
        kw["use_compress"] = int(options.pop("use_compress", 0))
    if options:
        raise OperatorRefusal(f"{name}: obs options {sorted(options)} are not ported")
    for key, value in cfg.items():
        if key not in keymap:
            raise OperatorRefusal(f"{name}: option {key!r} is not ported")
        kw[keymap[key]] = value
    return cls(simulated=tuple(simulated), variables=variables, mode=mode, **kw)
