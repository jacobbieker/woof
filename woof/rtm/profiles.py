"""CRTM atmospheres from woof model columns.

A :class:`Profiles` holds ``n`` columns on ``nlay`` layers ordered top of
atmosphere first, as CRTM wants them: interface pressures ``level_pressure_hpa``
(``n, nlay + 1``), layer pressure, temperature, water vapour (g/kg mass mixing
ratio) and ozone (ppmv), plus the surface CRTM needs for the infrared.

Three doors fill one:

* :func:`profiles_from_wrf_state` takes the WRF-named prognostic fields woof's
  state carries (``T`` perturbation potential temperature, ``P``/``PB``,
  ``QVAPOR``, ``PSFC``, ``P_TOP``, ``TSK``, ``U10``/``V10``, ``LANDMASK``,
  ``XICE``, ``SNOWC``, ``HGT``) at already-selected columns.
* :func:`profiles_from_hex_state` takes the MPAS-named fields of a hex
  (unstructured-mesh) state or history (``theta``, ``pressure``, ``qv``,
  ``surface_pressure``, ``skintemp``, ...) at already-selected cells.
* :func:`profiles_from_pressure_levels` takes isobaric analysis fields (a GFS
  or ERA5 background) and puts them on a terrain-following column from the
  surface to the top level, the surface value anchoring the bottom.

woof carries no ozone: unless the caller supplies it, ozone is the US Standard
Atmosphere (1976) profile below, an approximation that moves the 9.6 um band by
kelvins and the water-vapour and window bands by much less.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

#: Dry air over ozone molar mass, for kg/kg to ppmv.
_AIR_OVER_O3 = 28.9644 / 47.9982
#: Dry air over water vapour molar mass.
_EPSILON = 0.621970
_KAPPA = 287.04 / 1004.5

#: Approximate US Standard Atmosphere (1976) ozone, ppmv, against pressure in hPa.
#: Only shape and magnitude matter here (it feeds the 9.6 um band); the table is
#: not a substitute for a model or analysis ozone field.
_O3_STANDARD_HPA = np.array([0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0,
                             150.0, 200.0, 300.0, 500.0, 700.0, 1100.0])
_O3_STANDARD_PPMV = np.array([0.6, 1.2, 3.5, 5.0, 6.5, 7.8, 7.5, 6.0, 4.6, 3.0, 2.0, 1.0,
                              0.45, 0.25, 0.10, 0.06, 0.04, 0.03])


def standard_ozone_ppmv(pressure_hpa) -> np.ndarray:
    """The approximate US Standard Atmosphere ozone at these pressures (ppmv)."""

    lp = np.log(np.clip(np.asarray(pressure_hpa, dtype=float), _O3_STANDARD_HPA[0], _O3_STANDARD_HPA[-1]))
    return np.interp(lp, np.log(_O3_STANDARD_HPA), _O3_STANDARD_PPMV)


@dataclass
class Profiles:
    """``n`` CRTM columns, top of atmosphere first."""

    level_pressure_hpa: np.ndarray   # (n, nlay + 1)
    pressure_hpa: np.ndarray         # (n, nlay)
    temperature_k: np.ndarray        # (n, nlay)
    water_vapour_gkg: np.ndarray     # (n, nlay), mass mixing ratio
    ozone_ppmv: np.ndarray           # (n, nlay)
    land_fraction: np.ndarray        # (n,)
    water_fraction: np.ndarray
    snow_fraction: np.ndarray
    ice_fraction: np.ndarray
    skin_temperature_k: np.ndarray
    wind_speed_ms: np.ndarray
    wind_direction_deg: np.ndarray
    surface_altitude_m: np.ndarray

    def __post_init__(self) -> None:
        for f in fields(self):
            setattr(self, f.name, np.ascontiguousarray(getattr(self, f.name), dtype=np.float64))
        n, nlay = self.pressure_hpa.shape
        if self.level_pressure_hpa.shape != (n, nlay + 1):
            raise ValueError(f"level_pressure_hpa has shape {self.level_pressure_hpa.shape}, want {(n, nlay + 1)}")
        for name in ("temperature_k", "water_vapour_gkg", "ozone_ppmv"):
            if getattr(self, name).shape != (n, nlay):
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, want {(n, nlay)}")
        for f in fields(self)[5:]:
            if getattr(self, f.name).shape != (n,):
                raise ValueError(f"{f.name} has shape {getattr(self, f.name).shape}, want {(n,)}")
        if np.any(np.diff(self.level_pressure_hpa, axis=1) <= 0):
            raise ValueError("level pressures must increase strictly from the top of the atmosphere down")
        if np.any((self.pressure_hpa <= self.level_pressure_hpa[:, :-1]) |
                  (self.pressure_hpa >= self.level_pressure_hpa[:, 1:])):
            raise ValueError("each layer pressure must lie between its two interfaces")
        cover = self.land_fraction + self.water_fraction + self.snow_fraction + self.ice_fraction
        if np.any(np.abs(cover - 1.0) > 1e-6):
            raise ValueError("surface fractions must sum to 1 in every column")
        if not np.all(np.isfinite(self.temperature_k)) or np.any(self.temperature_k <= 0):
            raise ValueError("temperatures must be finite and positive")

    @property
    def count(self) -> int:
        return self.pressure_hpa.shape[0]

    @property
    def layers(self) -> int:
        return self.pressure_hpa.shape[1]

    def subset(self, index) -> "Profiles":
        return Profiles(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    def surface_array(self) -> np.ndarray:
        """``(n, 7)`` in the shim's order: land, water, snow, ice, skin T, wind speed, direction."""

        return np.stack([self.land_fraction, self.water_fraction, self.snow_fraction, self.ice_fraction,
                         self.skin_temperature_k, self.wind_speed_ms, self.wind_direction_deg], axis=1)


def _surface_fractions(landmask, xice, snowc):
    land = np.clip(np.asarray(landmask, dtype=float), 0.0, 1.0)
    ice = np.clip(np.asarray(xice, dtype=float), 0.0, 1.0)
    snow = np.clip(np.asarray(snowc, dtype=float), 0.0, 1.0)
    return dict(land_fraction=land * (1 - snow), snow_fraction=land * snow,
                water_fraction=(1 - land) * (1 - ice), ice_fraction=(1 - land) * ice)


def _wind(u10, v10):
    u = np.asarray(u10, dtype=float)
    v = np.asarray(v10, dtype=float)
    # Meteorological convention: the direction the wind blows from, clockwise from north.
    return np.hypot(u, v), np.mod(np.degrees(np.arctan2(-u, -v)), 360.0)


def _interfaces(pressure_hpa, top_hpa, surface_hpa):
    """Interface pressures (n, nlay + 1) for top-first layer pressures."""

    mid = 0.5 * (pressure_hpa[:, 1:] + pressure_hpa[:, :-1])
    return np.concatenate([np.asarray(top_hpa, dtype=float).reshape(-1, 1) * np.ones((len(mid), 1)), mid,
                           np.asarray(surface_hpa, dtype=float).reshape(-1, 1)], axis=1)


def profiles_from_wrf_state(state, *, ozone_ppmv=None, use_theta_m: bool = False) -> Profiles:
    """Columns from WRF-named fields, each ``(n, nz)`` bottom first (3-D) or ``(n,)``.

    ``state`` maps ``T`` (perturbation potential temperature, K), ``P`` and
    ``PB`` (Pa), ``QVAPOR`` (kg/kg), ``PSFC`` (Pa), ``P_TOP`` (Pa, scalar or
    ``(n,)``), ``TSK`` (K), ``U10``/``V10`` (m/s), ``LANDMASK``, ``XICE``,
    ``SNOWC`` (fractions) and ``HGT`` (m).  ``ozone_ppmv`` overrides the
    standard ozone, ``(n, nz)`` bottom first.

    ``use_theta_m`` says ``T + 300`` is WRF's moist potential temperature
    ``theta_m = theta * (1 + (Rv/Rd) * qv)`` (``use_theta_m = 1``, the WRF 4.x
    namelist default) rather than dry theta; then ``theta = (T + 300) / (1 +
    (Rv/Rd) * QVAPOR)`` with ``Rv/Rd = 461.6 / 287.04``.  woof's own state
    carries dry theta by default (``use_theta_m = 0`` in its config), so the
    default here is False; set it when the state came from a moist-theta run.
    Raises ``ValueError`` where ``PSFC`` is not above the lowest mass-level pressure.
    """

    missing = [k for k in ("T", "P", "PB", "QVAPOR", "PSFC", "P_TOP", "TSK", "U10", "V10",
                           "LANDMASK", "XICE", "SNOWC", "HGT") if k not in state]
    if missing:
        raise KeyError(f"WRF state lacks {missing}")
    p = (np.asarray(state["P"], dtype=float) + np.asarray(state["PB"], dtype=float))
    if p.ndim != 2:
        raise ValueError(f"P must be (n, nz), got {p.shape}")
    n = p.shape[0]
    theta = np.asarray(state["T"], dtype=float) + 300.0
    if use_theta_m:
        theta = theta / (1.0 + (461.6 / 287.04) * np.asarray(state["QVAPOR"], dtype=float))
    t = theta * (p / 1.0e5) ** _KAPPA
    q = np.maximum(np.asarray(state["QVAPOR"], dtype=float), 0.0) * 1000.0
    p_hpa = p[:, ::-1] / 100.0
    top = np.broadcast_to(np.asarray(state["P_TOP"], dtype=float).reshape(-1), (n,)) / 100.0
    surface = np.asarray(state["PSFC"], dtype=float).reshape(n) / 100.0
    bad = np.flatnonzero(surface <= p_hpa[:, -1])
    if bad.size:
        raise ValueError(f"PSFC must exceed the lowest mass-level pressure; columns {bad.tolist()} do not")
    o3 = (standard_ozone_ppmv(p_hpa) if ozone_ppmv is None
          else np.asarray(ozone_ppmv, dtype=float)[:, ::-1])
    speed, direction = _wind(state["U10"], state["V10"])
    return Profiles(level_pressure_hpa=_interfaces(p_hpa, top, surface),
                    pressure_hpa=p_hpa, temperature_k=t[:, ::-1], water_vapour_gkg=q[:, ::-1], ozone_ppmv=o3,
                    skin_temperature_k=np.asarray(state["TSK"], dtype=float).reshape(n),
                    wind_speed_ms=speed.reshape(n), wind_direction_deg=direction.reshape(n),
                    surface_altitude_m=np.asarray(state["HGT"], dtype=float).reshape(n),
                    **{k: v.reshape(n) for k, v in
                       _surface_fractions(state["LANDMASK"], state["XICE"], state["SNOWC"]).items()})


def profiles_from_hex_state(state, *, ozone_ppmv=None) -> Profiles:
    """Columns from a hex (MPAS-named) state, each ``(n, nz)`` bottom first (3-D) or ``(n,)``.

    ``state`` maps ``theta`` (dry potential temperature, K), ``pressure``
    (full pressure, Pa), ``qv`` (kg/kg), ``surface_pressure`` (Pa),
    ``skintemp`` (K), ``u10``/``v10`` (m/s), ``xland`` (MPAS: 1 land, 2
    water), ``xice`` and ``snowc`` (fractions) and ``ter`` (terrain height,
    m; a history's ``zgrid[:, 0]``).  The top interface lies half a layer
    above the top mass level (in pressure, kept positive), the bottom one
    at ``surface_pressure``.  ``ozone_ppmv`` overrides the standard ozone,
    ``(n, nz)`` bottom first.  Raises ``ValueError`` where the surface
    pressure is not above the lowest mass level's.
    """

    missing = [k for k in ("theta", "pressure", "qv", "surface_pressure", "skintemp", "u10", "v10",
                           "xland", "xice", "snowc", "ter") if k not in state]
    if missing:
        raise KeyError(f"hex state lacks {missing}")
    p = np.asarray(state["pressure"], dtype=float)
    if p.ndim != 2:
        raise ValueError(f"pressure must be (n, nz), got {p.shape}")
    n = p.shape[0]
    t = np.asarray(state["theta"], dtype=float) * (p / 1.0e5) ** _KAPPA
    q = np.maximum(np.asarray(state["qv"], dtype=float), 0.0) * 1000.0
    p_hpa = p[:, ::-1] / 100.0
    top = np.maximum(p_hpa[:, 0] - 0.5 * (p_hpa[:, 1] - p_hpa[:, 0]), 0.5 * p_hpa[:, 0])
    surface = np.asarray(state["surface_pressure"], dtype=float).reshape(n) / 100.0
    bad = np.flatnonzero(surface <= p_hpa[:, -1])
    if bad.size:
        raise ValueError(f"surface_pressure must exceed the lowest mass-level pressure; columns {bad.tolist()} do not")
    o3 = (standard_ozone_ppmv(p_hpa) if ozone_ppmv is None
          else np.asarray(ozone_ppmv, dtype=float)[:, ::-1])
    speed, direction = _wind(state["u10"], state["v10"])
    landmask = (np.asarray(state["xland"], dtype=float).reshape(n) < 1.5).astype(float)
    return Profiles(level_pressure_hpa=_interfaces(p_hpa, top, surface),
                    pressure_hpa=p_hpa, temperature_k=t[:, ::-1], water_vapour_gkg=q[:, ::-1], ozone_ppmv=o3,
                    skin_temperature_k=np.asarray(state["skintemp"], dtype=float).reshape(n),
                    wind_speed_ms=speed.reshape(n), wind_direction_deg=direction.reshape(n),
                    surface_altitude_m=np.asarray(state["ter"], dtype=float).reshape(n),
                    **{k: v.reshape(n) for k, v in
                       _surface_fractions(landmask, state["xice"], state["snowc"]).items()})


def profiles_from_pressure_levels(levels_hpa, temperature_k, specific_humidity, *, surface_pressure_pa,
                                  surface_temperature_k, surface_specific_humidity, skin_temperature_k,
                                  u10, v10, land_fraction, ice_fraction, snow_fraction, surface_altitude_m,
                                  ozone_mixing_ratio=None, layers: int = 60) -> Profiles:
    """Columns from an isobaric analysis on ``layers`` terrain-following layers.

    ``temperature_k``, ``specific_humidity`` (kg/kg) and ``ozone_mixing_ratio``
    (kg/kg, optional) are ``(n, nlev)`` on ``levels_hpa``.  The column runs
    from the top level to the surface pressure on layers equally spaced in
    sigma; between the lowest level above ground and the surface, values
    interpolate (in log pressure) to the 2 m temperature and humidity.
    Isobaric levels below the ground are ignored.
    """

    lev = np.asarray(levels_hpa, dtype=float)
    order = np.argsort(lev)
    lev = lev[order]
    t = np.asarray(temperature_k, dtype=float)[:, order]
    sh = np.asarray(specific_humidity, dtype=float)[:, order]
    o3 = None if ozone_mixing_ratio is None else np.asarray(ozone_mixing_ratio, dtype=float)[:, order]
    n = t.shape[0]
    ps = np.asarray(surface_pressure_pa, dtype=float).reshape(n) / 100.0
    top = lev[0]
    sigma_levels = np.linspace(0.0, 1.0, layers + 1)
    level_p = top + sigma_levels[None, :] * (ps[:, None] - top)
    layer_p = 0.5 * (level_p[:, 1:] + level_p[:, :-1])
    out_t = np.empty((n, layers))
    out_q = np.empty((n, layers))
    out_o3 = np.empty((n, layers))
    t2 = np.asarray(surface_temperature_k, dtype=float).reshape(n)
    q2 = np.asarray(surface_specific_humidity, dtype=float).reshape(n)
    for i in range(n):
        above = lev < ps[i]
        lp = np.log(np.append(lev[above], ps[i]))
        target = np.log(layer_p[i])
        out_t[i] = np.interp(target, lp, np.append(t[i, above], t2[i]))
        q_column = np.interp(target, lp, np.append(sh[i, above], q2[i]))
        out_q[i] = np.maximum(q_column, 0.0) / np.maximum(1.0 - q_column, 1e-6) * 1000.0
        if o3 is not None:
            out_o3[i] = np.interp(target, np.log(lev[above]), o3[i, above]) * 1.0e6 * _AIR_OVER_O3
    if o3 is None:
        out_o3 = standard_ozone_ppmv(layer_p)
    speed, direction = _wind(u10, v10)
    return Profiles(level_pressure_hpa=level_p, pressure_hpa=layer_p, temperature_k=out_t,
                    water_vapour_gkg=out_q, ozone_ppmv=out_o3,
                    skin_temperature_k=np.asarray(skin_temperature_k, dtype=float).reshape(n),
                    wind_speed_ms=speed.reshape(n), wind_direction_deg=direction.reshape(n),
                    surface_altitude_m=np.asarray(surface_altitude_m, dtype=float).reshape(n),
                    **{k: v.reshape(n) for k, v in
                       _surface_fractions(land_fraction, ice_fraction, snow_fraction).items()})


#: CRTM's cloud types (CRTM_Cloud_Define WATER_CLOUD ... HAIL_CLOUD), by woof's names.
CLOUD_TYPES = {"water": 1, "ice": 2, "rain": 3, "snow": 4, "graupel": 5, "hail": 6}
#: Effective radii (microns) used where the caller gives none.  CRTM has no defaults of its own;
#: these are woof's, inside the infrared range of CRTM v2.4.1's CloudCoeff.bin.
DEFAULT_EFFECTIVE_RADIUS_UM = {"water": 10.0, "ice": 30.0, "rain": 300.0, "snow": 600.0,
                               "graupel": 600.0, "hail": 1000.0}
GRAVITY = 9.80665


@dataclass
class Clouds:
    """The clouds of ``n`` CRTM columns, top of atmosphere first, one entry per cloud species.

    ``water_content_kgm2`` and ``effective_radius_um`` are ``(n, ncloud, nlay)``: the layer
    water path (kg m-2) and effective radius (microns) of each species in :attr:`types`
    (keys of :data:`CLOUD_TYPES`).  ``cloud_fraction`` is ``(n, nlay)``, shared by every
    species as CRTM's atmosphere holds it.
    """

    types: tuple
    water_content_kgm2: np.ndarray
    effective_radius_um: np.ndarray
    cloud_fraction: np.ndarray

    def __post_init__(self) -> None:
        self.types = tuple(str(t) for t in self.types)
        unknown = [t for t in self.types if t not in CLOUD_TYPES]
        if unknown or not self.types or len(set(self.types)) != len(self.types):
            raise ValueError(f"name each cloud type once from {sorted(CLOUD_TYPES)}: {list(self.types)}")
        for name in ("water_content_kgm2", "effective_radius_um", "cloud_fraction"):
            setattr(self, name, np.ascontiguousarray(getattr(self, name), dtype=np.float64))
        n, ncloud, nlay = self.water_content_kgm2.shape
        if ncloud != len(self.types) or self.effective_radius_um.shape != (n, ncloud, nlay):
            raise ValueError(f"water content {self.water_content_kgm2.shape} and effective radius "
                             f"{self.effective_radius_um.shape} must both be (n, {len(self.types)}, nlay)")
        if self.cloud_fraction.shape != (n, nlay):
            raise ValueError(f"cloud_fraction has shape {self.cloud_fraction.shape}, want {(n, nlay)}")
        for name in ("water_content_kgm2", "effective_radius_um"):
            value = getattr(self, name)
            if not np.all(np.isfinite(value)) or np.any(value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if not np.all(np.isfinite(self.cloud_fraction)) or np.any((self.cloud_fraction < 0) | (self.cloud_fraction > 1)):
            raise ValueError("cloud_fraction must lie in [0, 1]")

    @property
    def count(self) -> int:
        return self.water_content_kgm2.shape[0]

    @property
    def layers(self) -> int:
        return self.water_content_kgm2.shape[2]

    def subset(self, index) -> "Clouds":
        return Clouds(types=self.types, water_content_kgm2=self.water_content_kgm2[index],
                      effective_radius_um=self.effective_radius_um[index], cloud_fraction=self.cloud_fraction[index])


def take_columns(fields, index) -> dict:
    """``fields`` at the columns ``index`` (first axis), as host arrays.

    A field on a GPU (CuPy on CUDA, woof's facade on Metal: anything with ``.get()``) is
    gathered there, so only the selected columns cross to the host, word for word.
    """

    index = np.asarray(index, dtype=np.int64)
    out = {}
    for name, value in fields.items():
        if isinstance(value, np.ndarray) or not hasattr(value, "get"):
            array = np.asarray(value)
            out[name] = array[index] if array.ndim else array
            continue
        if value.ndim == 0:
            out[name] = np.asarray(value.get())
            continue
        from woof.backend import array_module  # noqa: PLC0415 - only a device field needs the backend

        xp = array_module()
        out[name] = np.asarray(xp.take(value, xp.asarray(index), axis=0).get())
    return out


def _layer_mass_kgm2(profiles: Profiles) -> np.ndarray:
    return np.diff(profiles.level_pressure_hpa, axis=1) * 100.0 / GRAVITY


def clouds_from_mixing_ratios(profiles: Profiles, mixing_ratios, *, effective_radius_um=None,
                              cloud_fraction=None) -> Clouds:
    """Clouds for ``profiles`` from hydrometeor mixing ratios, each ``(n, nz)`` bottom first.

    ``mixing_ratios`` maps cloud types (:data:`CLOUD_TYPES`) to kg/kg; each layer's water
    path is the mixing ratio times the layer's air mass ``dp / g`` (negative values count as
    zero).  ``effective_radius_um`` maps a type to microns (a scalar or ``(n, nz)`` bottom
    first); a type it does not name takes :data:`DEFAULT_EFFECTIVE_RADIUS_UM`.
    ``cloud_fraction`` is ``(n, nz)`` bottom first; None means overcast (1 in every layer).
    """

    types = tuple(mixing_ratios)
    n, nlay = profiles.count, profiles.layers
    mass = _layer_mass_kgm2(profiles)
    radii = dict(effective_radius_um or {})
    extra = sorted(set(radii) - set(types))
    if extra:
        raise ValueError(f"effective radii for {extra}, which have no mixing ratio")
    water = np.empty((n, len(types), nlay))
    reff = np.empty((n, len(types), nlay))
    for c, kind in enumerate(types):
        q = np.asarray(mixing_ratios[kind], dtype=float)
        if q.shape != (n, nlay):
            raise ValueError(f"{kind} mixing ratio has shape {q.shape}, want {(n, nlay)}")
        water[:, c] = np.maximum(q[:, ::-1], 0.0) * mass
        r = np.asarray(radii.get(kind, DEFAULT_EFFECTIVE_RADIUS_UM.get(kind, np.nan)), dtype=float)
        reff[:, c] = np.broadcast_to(r[:, ::-1] if r.ndim == 2 else r, (n, nlay))
    if cloud_fraction is None:
        fraction = np.ones((n, nlay))
    else:
        fraction = np.asarray(cloud_fraction, dtype=float)
        if fraction.shape != (n, nlay):
            raise ValueError(f"cloud_fraction has shape {fraction.shape}, want {(n, nlay)}")
        fraction = np.clip(fraction[:, ::-1], 0.0, 1.0)
    return Clouds(types=types, water_content_kgm2=water, effective_radius_um=reff, cloud_fraction=fraction)


def _clouds_from_named(state, profiles, species, radii, fraction_name, metres):
    present = {kind: name for kind, name in species.items() if name in state}
    if not present:
        raise KeyError(f"state carries none of {sorted(species.values())}")
    reff = {kind: np.asarray(state[radii[kind]], dtype=float) * metres
            for kind in present if kind in radii and radii[kind] in state}
    fraction = state.get(fraction_name)
    return clouds_from_mixing_ratios(profiles, {kind: state[name] for kind, name in present.items()},
                                     effective_radius_um=reff, cloud_fraction=fraction)


#: WRF names of each species' mixing ratio and effective radius (WRF's RE_* are in metres).
WRF_CLOUD_FIELDS = {"water": "QCLOUD", "ice": "QICE", "rain": "QRAIN", "snow": "QSNOW",
                    "graupel": "QGRAUP", "hail": "QHAIL"}
WRF_RADIUS_FIELDS = {"water": "RE_CLOUD", "ice": "RE_ICE", "snow": "RE_SNOW"}
#: MPAS names (``re_*`` in metres, as the radiation diagnostics write them).
HEX_CLOUD_FIELDS = {"water": "qc", "ice": "qi", "rain": "qr", "snow": "qs", "graupel": "qg", "hail": "qh"}
HEX_RADIUS_FIELDS = {"water": "re_cloud", "ice": "re_ice", "snow": "re_snow"}


def clouds_from_wrf_state(state, profiles: Profiles) -> Clouds:
    """Clouds from WRF-named fields (the columns of :func:`profiles_from_wrf_state`).

    Every species of :data:`WRF_CLOUD_FIELDS` the state carries becomes a cloud;
    ``RE_CLOUD``/``RE_ICE``/``RE_SNOW`` (m) give effective radii where present, and
    ``CLDFRA`` the cloud fraction (overcast without it).
    """

    return _clouds_from_named(state, profiles, WRF_CLOUD_FIELDS, WRF_RADIUS_FIELDS, "CLDFRA", 1.0e6)


def clouds_from_hex_state(state, profiles: Profiles) -> Clouds:
    """Clouds from MPAS-named fields (the columns of :func:`profiles_from_hex_state`).

    As :func:`clouds_from_wrf_state` with ``qc``/``qi``/``qr``/``qs``/``qg``/``qh``,
    ``re_cloud``/``re_ice``/``re_snow`` (m) and ``cldfrac``.
    """

    return _clouds_from_named(state, profiles, HEX_CLOUD_FIELDS, HEX_RADIUS_FIELDS, "cldfrac", 1.0e6)
