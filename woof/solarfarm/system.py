"""PV systems and the per-site PV power chain (non-WRF, opt-in).

:class:`PVSystem` describes one site; :func:`read_sites` reads a sites CSV;
:func:`simulate` turns a forecast's irradiance and weather series into DC and
AC power with the pvlib 0.13.1 transcriptions in :mod:`woof.solarfarm.pv`.
Every step is a pvlib function composed in a fixed, documented order
(tools/solar_pv/pvlib_reference.py composes the same pvlib functions in the same
order, and tests/test_solar_pv.py requires identical words).

Default systems (woof/solarfarm/data/pv_systems.v1.json) follow common
utility practice; nothing in them is a real site:

* ``single_axis`` (the default mount): horizontal N-S axis
  (axis_tilt 0, axis_azimuth 180), +/-60 deg rotation limit, backtracking,
  ground coverage ratio 0.35 - the typical 1-in-portrait utility tracker.
* ``fixed``: equator-facing (azimuth 180 north of the equator, 0 south of
  it), tilt = |lat| clipped to 20-30 deg, gcr 0.4.
* Both: DC/AC ratio 1.3 (ac_kw = dc_kw / 1.3 unless given); row centre
  1.5 m above ground; 2.0 m collector width (pitch = width / gcr); Perez 1990
  transposition; physical (Fresnel) IAM; SAPM open-rack glass/polymer cell
  temperature; PVWatts DC with gamma_pdc -0.37 %/C (PVWatts v8 "standard"
  module); PVWatts default losses (14.08 %, or 11.42 % with shading 0 when
  row shading is modelled, so it is not counted twice); PVWatts inverter
  with eta_inv_nom 0.96 and clipping at ac_kw; monofacial; no snow model;
  albedo from the forecast (0.25 if the forecast gives none).

The chain in :func:`simulate`, in order:

1. solar position: :func:`pv.ephemeris` (refraction at temp_air and
   pressure, 101325 Pa if not given), unless ``solar_position`` is passed;
2. dni_extra: :func:`pv.extra_radiation` (Spencer, 1366.1 W/m2) unless given;
3. dni/dhi: if either is missing, both from :func:`pv.erbs` on the true
   zenith (recorded in methods);
4. airmass: :func:`pv.relative_airmass` (Kasten-Young) on the apparent zenith;
5. orientation: fixed tilt/azimuth, or :func:`pv.singleaxis` on the apparent
   zenith with night-time (NaN) tilt/azimuth filled with axis_tilt /
   axis_azimuth (pvlib ModelChain's fill);
6. front POA: :func:`pv.get_total_irradiance` (apparent zenith) with the
   chosen transposition and albedo; aoi from :func:`pv.aoi`;
7. row shading (optional): beam shaded fraction from
   :func:`pv.shaded_fraction1d` (pitch/width = 1/gcr; fixed rows rotate
   about an axis at azimuth - 90), zero where the sun is down; the isotropic
   sky component times :func:`pv.sky_diffuse_passias` of
   :func:`pv.masking_angle_passias` is removed from the sky diffuse;
8. IAM on the beam (physical/ashrae/martin_ruiz); martin_ruiz also scales
   sky and ground diffuse by :func:`pv.iam_martin_ruiz_diffuse`
   (physical/ashrae leave diffuse unmodified, as pvlib ModelChain does);
9. snow (optional): :func:`pv.coverage_nrel` on the front poa_global,
   :func:`pv.dc_loss_nrel` scales the front effective irradiance;
10. bifacial (bifaciality > 0): poa_back from
    :func:`pv.infinite_sheds_irradiance` (haydavies, or isotropic when the
    transposition is isotropic; infinite sheds has no Perez), added as
    poa_back * bifaciality * (1 - 0.02 shade factor);
11. cell temperature from the front poa_global (SAPM, Faiman or PVsyst);
12. DC: :func:`pv.pvwatts_dc`, or CEC + single diode (lambertw) scaled from
    one module to dc_kw; then times (100 - losses) / 100;
13. AC: :func:`pv.inverter_pvwatts` with pdc0 = ac_kw / eta_inv_nom;
    clipping_w = max(eta * pdc - eta_inv_nom * pdc0, 0).

Zero-light domain guard: where GHI is exactly 0 and DNI and DHI are finite
(:func:`zero_light`), the plane-of-array irradiance from step 6 (and its
isotropic sky part, and poa_back in step 10) is set to exactly 0, so cell
temperature, DC and AC follow from zero light.  This is a guard on the
domain of the transposition, not a change to pvlib's physics: pvlib 0.13.1's
Perez divides by DHI, so with GHI = DHI = 0 it returns NaN plane-of-array
irradiance at every zenith (the sun just above the horizon at 89-90 deg is
where a model gives it), and that NaN reached the window means.  Hay-Davies
and isotropic already give 0 there, so the guard changes nothing for them.
tools/solar_pv/pvlib_reference.py applies the same guard to pvlib's output.

Any other NaN input gives NaN outputs (no fill).  ``times`` are the instants at which
the irradiance applies: a caller whose irradiance is an interval mean passes
the interval midpoints.
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from woof.solarfarm import pv

_DATA = Path(__file__).resolve().parent / "data" / "pv_systems.v1.json"


def load_defaults(path=_DATA):
    """The default-system templates (pv_systems.v1.json) as a dict."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("schema") != "woof.solarfarm.pv_systems.v1":
        raise ValueError(f"{path}: not a woof.solarfarm.pv_systems.v1 file")
    return doc


DEFAULTS = load_defaults()

MOUNTS = ("single_axis", "fixed")
TRANSPOSITIONS = ("perez", "haydavies", "isotropic")
IAMS = ("physical", "ashrae", "martin_ruiz", "none")
TEMPERATURE_MODELS = ("sapm", "faiman", "pvsyst")
DC_MODELS = ("pvwatts", "cec")
SNOW_MODELS = ("none", "nrel")


def _range(name, value, lo, hi, *, lo_open=False, hi_open=False):
    if value is None or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if (value < lo or (lo_open and value == lo)
            or value > hi or (hi_open and value == hi)):
        lb = "(" if lo_open else "["
        rb = ")" if hi_open else "]"
        raise ValueError(f"{name}={value} outside {lb}{lo}, {hi}{rb}")


def _choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name}={value!r} is not one of {choices}")


@dataclass(frozen=True)
class PVSystem:
    """One PV site.  ``None`` fields take the template default for the mount
    (pv_systems.v1.json; see the module docstring) in ``__post_init__``.

    Angles in degrees (pvlib conventions: azimuth clockwise from north,
    positive tracker rotation toward axis_azimuth + 90).  ``max_angle`` is a
    scalar (symmetric) or (min_angle, max_angle).  height_m is the row
    centre above ground; pitch_m defaults to collector_width_m / gcr.
    """

    id: str
    lat: float
    lon: float
    dc_kw: float
    ac_kw: float | None = None
    mount: str = "single_axis"
    tilt: float | None = None
    azimuth: float | None = None
    axis_tilt: float | None = None
    axis_azimuth: float | None = None
    max_angle: float | tuple | None = None
    backtrack: bool | None = None
    gcr: float | None = None
    cross_axis_tilt: float | None = None
    height_m: float | None = None
    pitch_m: float | None = None
    collector_width_m: float | None = None
    bifaciality: float | None = None
    albedo: float | None = None
    transposition: str | None = None
    iam: str | None = None
    temperature_model: str | None = None
    racking: str | None = None
    gamma_pdc: float | None = None
    losses_percent: float | None = None
    eta_inv_nom: float | None = None
    dc_model: str | None = None
    cec_module: str | None = None
    snow: str | None = None
    snow_num_strings: int | None = None
    row_shading: bool | None = None

    def __post_init__(self):
        common = DEFAULTS["common"]
        _choice("mount", self.mount, MOUNTS)
        mount = DEFAULTS["mounts"][self.mount]

        def fill(name, value):
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)

        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("id must be a non-empty string")
        _range("lat", self.lat, -90.0, 90.0)
        _range("lon", self.lon, -180.0, 180.0)
        _range("dc_kw", self.dc_kw, 0.0, 1e7, lo_open=True)
        fill("ac_kw", self.dc_kw / common["dc_ac_ratio"])
        _range("ac_kw", self.ac_kw, 0.0, 1e7, lo_open=True)
        if self.mount == "fixed":
            fill("tilt", min(max(abs(self.lat), mount["tilt_min"]),
                             mount["tilt_max"]))
            fill("azimuth", 180.0 if self.lat >= 0 else 0.0)
            fill("gcr", mount["gcr"])
            _range("tilt", self.tilt, 0.0, 90.0)
            _range("azimuth", self.azimuth, 0.0, 360.0, hi_open=True)
            for name in ("axis_tilt", "axis_azimuth", "max_angle", "backtrack"):
                if getattr(self, name) is not None:
                    raise ValueError(f"{name} applies to mount=single_axis only")
        else:
            for name in ("tilt", "azimuth"):
                if getattr(self, name) is not None:
                    raise ValueError(f"{name} applies to mount=fixed only")
            for name in ("axis_tilt", "axis_azimuth", "max_angle", "backtrack",
                         "gcr"):
                fill(name, mount[name])
            _range("axis_tilt", self.axis_tilt, -45.0, 45.0)
            _range("axis_azimuth", self.axis_azimuth, 0.0, 360.0, hi_open=True)
            if isinstance(self.max_angle, (tuple, list)):
                lo, hi = (float(v) for v in self.max_angle)
                _range("min_angle", lo, -90.0, 0.0)
                _range("max_angle", hi, 0.0, 90.0)
                if not lo < hi:
                    raise ValueError("min_angle must be below max_angle")
                object.__setattr__(self, "max_angle", (lo, hi))
            else:
                _range("max_angle", self.max_angle, 0.0, 90.0, lo_open=True)
            if not isinstance(self.backtrack, bool):
                raise ValueError("backtrack must be a bool")
        _range("gcr", self.gcr, 0.0, 1.0, lo_open=True, hi_open=True)
        for name in ("cross_axis_tilt", "height_m", "collector_width_m",
                     "bifaciality", "albedo", "transposition", "iam",
                     "temperature_model", "racking", "gamma_pdc",
                     "losses_percent", "eta_inv_nom", "dc_model", "cec_module",
                     "snow", "snow_num_strings", "row_shading"):
            if name in common:
                fill(name, common[name])
        _range("cross_axis_tilt", self.cross_axis_tilt, -45.0, 45.0)
        _range("height_m", self.height_m, 0.0, 20.0, lo_open=True)
        _range("collector_width_m", self.collector_width_m, 0.0, 20.0,
               lo_open=True)
        if self.pitch_m is None:
            object.__setattr__(self, "pitch_m", self.collector_width_m / self.gcr)
        _range("pitch_m", self.pitch_m, 0.0, 200.0, lo_open=True)
        if not math.isclose(self.collector_width_m / self.pitch_m, self.gcr,
                            rel_tol=1e-6):
            raise ValueError(
                f"collector_width_m / pitch_m = "
                f"{self.collector_width_m / self.pitch_m:.6g} but gcr = "
                f"{self.gcr}: give gcr with pitch_m, or with "
                f"collector_width_m, consistently")
        _range("bifaciality", self.bifaciality, 0.0, 1.0)
        if self.albedo is not None:
            _range("albedo", self.albedo, 0.0, 1.0)
        _choice("transposition", self.transposition, TRANSPOSITIONS)
        _choice("iam", self.iam, IAMS)
        _choice("temperature_model", self.temperature_model, TEMPERATURE_MODELS)
        if self.temperature_model == "sapm":
            _choice("racking", self.racking,
                    tuple(pv.TEMPERATURE_MODEL_PARAMETERS["sapm"]))
        _range("gamma_pdc", self.gamma_pdc, -0.02, 0.0)
        if self.losses_percent is not None:
            _range("losses_percent", self.losses_percent, 0.0, 100.0,
                   hi_open=True)
        _range("eta_inv_nom", self.eta_inv_nom, 0.5, 1.0)
        _choice("dc_model", self.dc_model, DC_MODELS)
        _choice("cec_module", self.cec_module, tuple(pv.CEC_MODULES))
        _choice("snow", self.snow, SNOW_MODELS)
        if (not isinstance(self.snow_num_strings, int)
                or isinstance(self.snow_num_strings, bool)
                or not 1 <= self.snow_num_strings <= 100):
            raise ValueError("snow_num_strings must be an integer in [1, 100]")
        if not isinstance(self.row_shading, bool):
            raise ValueError("row_shading must be a bool")

    @property
    def system_losses_percent(self):
        """losses_percent, or the PVWatts defaults (shading 0 when row
        shading is modelled)."""
        if self.losses_percent is not None:
            return self.losses_percent
        if self.row_shading:
            return pv.pvwatts_losses(shading=0)
        return pv.pvwatts_losses()


# ------------------------------------------------------------- CSV ---
_FLOAT = float


def _bool(text):
    t = text.strip().lower()
    if t in ("1", "true", "yes", "y"):
        return True
    if t in ("0", "false", "no", "n"):
        return False
    raise ValueError(f"not a boolean: {text!r}")


#: CSV column -> (PVSystem field, parser).  ``name`` is the site id;
#: ``min_angle`` with ``max_angle`` gives an asymmetric rotation limit.
CSV_COLUMNS = {
    "name": ("id", str),
    "lat": ("lat", _FLOAT),
    "lon": ("lon", _FLOAT),
    "dc_kw": ("dc_kw", _FLOAT),
    "ac_kw": ("ac_kw", _FLOAT),
    "mount": ("mount", str),
    "tilt": ("tilt", _FLOAT),
    "azimuth": ("azimuth", _FLOAT),
    "axis_tilt": ("axis_tilt", _FLOAT),
    "axis_azimuth": ("axis_azimuth", _FLOAT),
    "max_angle": ("max_angle", _FLOAT),
    "min_angle": (None, _FLOAT),
    "backtrack": ("backtrack", _bool),
    "gcr": ("gcr", _FLOAT),
    "cross_axis_tilt": ("cross_axis_tilt", _FLOAT),
    "height_m": ("height_m", _FLOAT),
    "pitch_m": ("pitch_m", _FLOAT),
    "collector_width_m": ("collector_width_m", _FLOAT),
    "bifaciality": ("bifaciality", _FLOAT),
    "albedo": ("albedo", _FLOAT),
    "transposition": ("transposition", str),
    "iam": ("iam", str),
    "temperature_model": ("temperature_model", str),
    "racking": ("racking", str),
    "gamma_pdc": ("gamma_pdc", _FLOAT),
    "losses_percent": ("losses_percent", _FLOAT),
    "eta_inv_nom": ("eta_inv_nom", _FLOAT),
    "dc_model": ("dc_model", str),
    "cec_module": ("cec_module", str),
    "snow": ("snow", str),
    "snow_num_strings": ("snow_num_strings", int),
    "row_shading": ("row_shading", _bool),
}
REQUIRED_COLUMNS = ("name", "lat", "lon", "dc_kw")


def read_sites(path):
    """Read a sites CSV into a list of :class:`PVSystem`.

    Header row required.  Required columns: name, lat, lon, dc_kw.  Every
    other column of :data:`CSV_COLUMNS` is optional; an empty cell takes the
    default (module docstring).  Unknown columns, duplicate names and
    out-of-range values are refused with the row number.
    """
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip() for h in (reader.fieldnames or [])]
        unknown = [h for h in header if h not in CSV_COLUMNS]
        if unknown:
            raise ValueError(f"{path}: unknown column(s) {unknown}; "
                             f"allowed: {sorted(CSV_COLUMNS)}")
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise ValueError(f"{path}: missing required column(s) {missing}")
        if len(set(header)) != len(header):
            raise ValueError(f"{path}: duplicate column names")
        reader.fieldnames = header
        systems, seen = [], set()
        for lineno, row in enumerate(reader, start=2):
            kwargs = {}
            min_angle = None
            try:
                for col, raw in row.items():
                    if col is None:
                        raise ValueError("more cells than header columns")
                    raw = (raw or "").strip()
                    if raw == "":
                        if col in REQUIRED_COLUMNS:
                            raise ValueError(f"{col} is required")
                        continue
                    field, parse = CSV_COLUMNS[col]
                    value = parse(raw)
                    if col == "min_angle":
                        min_angle = value
                    else:
                        kwargs[field] = value
                if min_angle is not None:
                    if "max_angle" not in kwargs:
                        raise ValueError("min_angle needs max_angle")
                    kwargs["max_angle"] = (min_angle, kwargs["max_angle"])
                system = PVSystem(**kwargs)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from None
            if system.id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate name {system.id!r}")
            seen.add(system.id)
            systems.append(system)
    if not systems:
        raise ValueError(f"{path}: no sites")
    return systems


# ----------------------------------------------------------- simulate ---
#: infinite_sheds defaults pvlib uses (shade_factor, transmission_factor).
BIFACIAL_SHADE_FACTOR = -0.02
BIFACIAL_TRANSMISSION_FACTOR = 0.0
#: Fallback albedo when neither the system nor the forecast gives one.
DEFAULT_ALBEDO = 0.25


def _series(name, value, n):
    if value is None:
        raise ValueError(f"{name} is required")
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.shape != (n,):
        raise ValueError(f"{name} has shape {arr.shape}, expected ({n},)")
    return arr


def zero_light(ghi, dni, dhi):
    """The zero-light domain guard's mask: GHI exactly 0 with finite DNI and
    DHI.  Where it holds, :func:`simulate` sets the plane-of-array
    irradiance (front, back and every component) to exactly 0, so DC and AC
    power are 0.  NaN GHI, DNI or DHI is not zero light and stays NaN."""
    ghi = np.asarray(ghi, dtype=np.float64)
    return (ghi == 0) & np.isfinite(dni) & np.isfinite(dhi)


def simulate(system, times, ghi, dni, dhi, temp_air, wind_speed, *,
             pressure=None, albedo=None, snowfall=None, dni_extra=None,
             solar_position=None, snow_state=None):
    """Run the PV chain (module docstring) for one :class:`PVSystem`.

    ``times``: 1-D ``datetime64`` UTC, the instants at which the irradiance
    applies (interval midpoints for interval means).  ``ghi``, ``dni``,
    ``dhi`` W/m2 (dni and/or dhi may be None: Erbs from ghi), ``temp_air``
    C, ``wind_speed`` m/s, ``pressure`` Pa, ``albedo`` (forecast surface
    albedo, used when system.albedo is None), ``snowfall`` cm per interval
    ending at each time (snow='nrel'), ``dni_extra`` W/m2,
    ``solar_position`` a dict with apparent_zenith, zenith, azimuth,
    ``snow_state`` the coverage carried from the previous window.

    Returns a dict of float64 arrays (plus 'methods', a dict of strings for
    receipts, and 'snow_state', the last snow coverage or None).
    """
    t = pv._utc_ns(times)
    n = t.size
    ghi = _series("ghi", ghi, n)
    temp_air = _series("temp_air", temp_air, n)
    wind_speed = _series("wind_speed", wind_speed, n)
    methods = {"library": "woof.solarfarm.pv (pvlib 0.13.1 transcription)"}

    if solar_position is None:
        p = 101325.0 if pressure is None else _series("pressure", pressure, n)
        sp = pv.ephemeris(t, system.lat, system.lon, pressure=p,
                          temperature=temp_air)
        methods["solar_position"] = (
            "ephemeris, refraction at temp_air and "
            + ("101325 Pa" if pressure is None else "the given pressure"))
    else:
        sp = {k: _series(k, solar_position[k], n)
              for k in ("apparent_zenith", "zenith", "azimuth")}
        methods["solar_position"] = "given by the caller"
    app_zen, zen, azi = sp["apparent_zenith"], sp["zenith"], sp["azimuth"]

    if dni_extra is None:
        dni_extra = pv.extra_radiation(t)
        methods["dni_extra"] = "spencer, solar constant 1366.1 W/m2"
    else:
        dni_extra = _series("dni_extra", dni_extra, n)
        methods["dni_extra"] = "given by the caller"

    if dni is None or dhi is None:
        split = pv.erbs(ghi, zen, t)
        dni, dhi = split["dni"], split["dhi"]
        methods["decomposition"] = "erbs (dni/dhi not given): dni, dhi from ghi"
    else:
        dni = _series("dni", dni, n)
        dhi = _series("dhi", dhi, n)
        methods["decomposition"] = "none (ghi, dni, dhi given)"

    airmass = pv.relative_airmass(app_zen)
    methods["airmass"] = "kastenyoung1989 on the apparent zenith"

    if system.mount == "fixed":
        surface_tilt = np.full(n, float(system.tilt))
        surface_azimuth = np.full(n, float(system.azimuth))
        rotation = surface_tilt
        row_axis_azimuth = (system.azimuth - 90.0) % 360.0
        row_axis_tilt = 0.0
        methods["orientation"] = (f"fixed tilt {system.tilt:g} azimuth "
                                  f"{system.azimuth:g}")
    else:
        track = pv.singleaxis(app_zen, azi, axis_tilt=system.axis_tilt,
                              axis_azimuth=system.axis_azimuth,
                              max_angle=system.max_angle,
                              backtrack=system.backtrack, gcr=system.gcr,
                              cross_axis_tilt=system.cross_axis_tilt)
        surface_tilt = np.where(np.isnan(track["surface_tilt"]),
                                system.axis_tilt, track["surface_tilt"])
        surface_azimuth = np.where(np.isnan(track["surface_azimuth"]),
                                   system.axis_azimuth,
                                   track["surface_azimuth"])
        rotation = np.where(np.isnan(track["tracker_theta"]), 0.0,
                            track["tracker_theta"])
        row_axis_azimuth = system.axis_azimuth
        row_axis_tilt = system.axis_tilt
        methods["orientation"] = (
            f"singleaxis axis_tilt {system.axis_tilt:g} axis_azimuth "
            f"{system.axis_azimuth:g} max_angle {system.max_angle} "
            f"backtrack {system.backtrack} gcr {system.gcr:g} cross_axis_tilt "
            f"{system.cross_axis_tilt:g}; night stow at the axis")

    if system.albedo is not None:
        alb = system.albedo
        methods["albedo"] = f"system {system.albedo:g}"
    elif albedo is not None:
        alb = _series("albedo", albedo, n)
        methods["albedo"] = "forecast surface albedo"
    else:
        alb = DEFAULT_ALBEDO
        methods["albedo"] = f"default {DEFAULT_ALBEDO:g} (none given)"

    poa = pv.get_total_irradiance(surface_tilt, surface_azimuth, app_zen, azi,
                                  dni, ghi, dhi, dni_extra=dni_extra,
                                  airmass=airmass, albedo=alb,
                                  model=system.transposition)
    aoi = pv.aoi(surface_tilt, surface_azimuth, app_zen, azi)
    methods["transposition"] = system.transposition + (
        " allsitescomposite1990" if system.transposition == "perez" else "")

    # Zero-light domain guard (module docstring): pvlib's Perez divides by
    # dhi, so GHI = DHI = 0 gives NaN plane-of-array irradiance (pvlib 0.13.1
    # does the same); with no light at all the POA is exactly 0.
    dark = zero_light(ghi, dni, dhi)
    poa = {k: np.where(dark, 0.0, v) for k, v in poa.items()}

    if system.transposition == "isotropic":
        sky_iso = poa["poa_sky_diffuse"]
    elif system.transposition == "haydavies":
        sky_iso = pv.haydavies(surface_tilt, surface_azimuth, dhi, dni,
                               dni_extra, app_zen, azi,
                               return_components=True)["isotropic"]
    else:
        sky_iso = pv.perez(surface_tilt, surface_azimuth, dhi, dni, dni_extra,
                           app_zen, azi, airmass,
                           return_components=True)["isotropic"]
    sky_iso = np.where(dark, 0.0, sky_iso)

    if system.row_shading:
        sf = pv.shaded_fraction1d(app_zen, azi, row_axis_azimuth, rotation,
                                  collector_width=system.collector_width_m,
                                  pitch=system.pitch_m, axis_tilt=row_axis_tilt,
                                  cross_axis_slope=system.cross_axis_tilt)
        sf = np.where(app_zen < 90, sf, 0.0)
        sky_loss = pv.sky_diffuse_passias(
            pv.masking_angle_passias(surface_tilt, system.gcr))
        direct = poa["poa_direct"] * (1 - sf)
        sky = poa["poa_sky_diffuse"] - sky_iso * sky_loss
        methods["row_shading"] = ("shaded_fraction1d (beam) + passias "
                                  "masking (isotropic sky)")
    else:
        sf = np.zeros(n)
        direct = poa["poa_direct"]
        sky = poa["poa_sky_diffuse"]
        methods["row_shading"] = "off"
    ground = poa["poa_ground_diffuse"]

    if system.iam == "physical":
        iam_b = pv.iam_physical(aoi)
        iam_s = iam_g = 1.0
    elif system.iam == "ashrae":
        iam_b = pv.iam_ashrae(aoi)
        iam_s = iam_g = 1.0
    elif system.iam == "martin_ruiz":
        iam_b = pv.iam_martin_ruiz(aoi)
        iam_s, iam_g = pv.iam_martin_ruiz_diffuse(surface_tilt)
    else:
        iam_b = iam_s = iam_g = 1.0
    methods["iam"] = system.iam + (
        " (beam and diffuse)" if system.iam == "martin_ruiz" else
        " (beam only)" if system.iam != "none" else "")

    front = direct * iam_b + sky * iam_s + ground * iam_g

    snow_coverage = None
    new_state = snow_state
    if system.snow == "nrel":
        if snowfall is None:
            raise ValueError("snow='nrel' needs snowfall (cm per interval)")
        snowfall = _series("snowfall", snowfall, n)
        snow_coverage = pv.coverage_nrel(
            snowfall, poa["poa_global"], temp_air, surface_tilt, t,
            initial_coverage=0 if snow_state is None else snow_state)
        snow_loss = pv.dc_loss_nrel(snow_coverage, system.snow_num_strings)
        front = front * (1 - snow_loss)
        new_state = float(snow_coverage[-1])
        methods["snow"] = (f"coverage_nrel + dc_loss_nrel "
                           f"({system.snow_num_strings} strings), front only")
    else:
        methods["snow"] = "none"

    if system.bifaciality > 0:
        model = "isotropic" if system.transposition == "isotropic" else "haydavies"
        sheds = pv.infinite_sheds_irradiance(
            surface_tilt, surface_azimuth, app_zen, azi, system.gcr,
            system.height_m, system.pitch_m, ghi, dhi, dni, alb, model=model,
            dni_extra=dni_extra, bifaciality=system.bifaciality,
            shade_factor=BIFACIAL_SHADE_FACTOR,
            transmission_factor=BIFACIAL_TRANSMISSION_FACTOR)
        poa_back = np.where(dark, 0.0, sheds["poa_back"])
        effects = (1 + BIFACIAL_SHADE_FACTOR) * (1 + BIFACIAL_TRANSMISSION_FACTOR)
        effective = front + poa_back * system.bifaciality * effects
        methods["bifacial"] = (f"infinite_sheds {model}, bifaciality "
                               f"{system.bifaciality:g}, shade factor "
                               f"{BIFACIAL_SHADE_FACTOR:g}")
    else:
        poa_back = np.zeros(n)
        effective = front
        methods["bifacial"] = "monofacial"

    if system.temperature_model == "sapm":
        prm = pv.TEMPERATURE_MODEL_PARAMETERS["sapm"][system.racking]
        temp_cell = pv.sapm_cell(poa["poa_global"], temp_air, wind_speed,
                                 prm["a"], prm["b"], prm["deltaT"])
        methods["cell_temperature"] = f"sapm {system.racking}"
    elif system.temperature_model == "faiman":
        temp_cell = pv.faiman(poa["poa_global"], temp_air, wind_speed)
        methods["cell_temperature"] = "faiman u0 25 u1 6.84"
    else:
        temp_cell = pv.pvsyst_cell(poa["poa_global"], temp_air, wind_speed)
        methods["cell_temperature"] = "pvsyst u_c 29 u_v 0"

    pdc0 = system.dc_kw * 1000.0
    if system.dc_model == "pvwatts":
        dc = pv.pvwatts_dc(effective, temp_cell, pdc0, system.gamma_pdc)
        methods["dc"] = f"pvwatts gamma_pdc {system.gamma_pdc:g}"
    else:
        mod = pv.CEC_MODULES[system.cec_module]
        il, i0, rs, rsh, nnsvth = pv.calcparams_cec(
            effective, temp_cell, mod["alpha_sc"], mod["a_ref"],
            mod["I_L_ref"], mod["I_o_ref"], mod["R_sh_ref"], mod["R_s"],
            mod["Adjust"])
        p_mp = pv.singlediode(il, i0, rs, rsh, nnsvth)["p_mp"]
        dc = p_mp * (pdc0 / (mod["I_mp_ref"] * mod["V_mp_ref"]))
        methods["dc"] = f"cec {system.cec_module} + singlediode lambertw"
    losses = system.system_losses_percent
    dc = dc * ((100 - losses) / 100.)
    methods["losses"] = f"{losses:.4f} %"

    pdc0_inv = system.ac_kw * 1000.0 / system.eta_inv_nom
    ac = pv.inverter_pvwatts(dc, pdc0_inv, eta_inv_nom=system.eta_inv_nom)
    pac0, unclipped = pv._inverter_pvwatts_parts(
        dc, pdc0_inv, eta_inv_nom=system.eta_inv_nom)
    clipping = np.maximum(unclipped - pac0, 0)
    methods["inverter"] = (f"pvwatts eta_inv_nom {system.eta_inv_nom:g}, "
                           f"clipping at {system.ac_kw:g} kW")

    return {
        "solar_zenith": app_zen,
        "solar_azimuth": azi,
        "surface_tilt": surface_tilt,
        "surface_azimuth": surface_azimuth,
        "aoi": aoi,
        "poa_global": poa["poa_global"],
        "poa_direct": poa["poa_direct"],
        "poa_sky_diffuse": poa["poa_sky_diffuse"],
        "poa_ground_diffuse": poa["poa_ground_diffuse"],
        "poa_back": poa_back,
        "shaded_fraction": sf,
        "snow_coverage": (np.zeros(n) if snow_coverage is None
                          else snow_coverage),
        "effective_irradiance": effective,
        "cell_temperature": temp_cell,
        "dc_w": dc,
        "ac_w": ac,
        "clipping_w": clipping,
        "methods": methods,
        "snow_state": new_state,
    }


def system_from_dict(d):
    """A :class:`PVSystem` from a plain dict of its fields (for receipts)."""
    names = {f.name for f in dataclasses.fields(PVSystem)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown PVSystem fields {sorted(unknown)}")
    return PVSystem(**d)
