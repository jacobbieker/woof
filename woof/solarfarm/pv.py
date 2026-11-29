"""Float64 NumPy PV conversion: pvlib 0.13.1 transcribed without pandas.

Every public function here is a transcription of the pvlib-python 0.13.1
function named in its docstring (BSD-3-Clause; licenses/solar-sources.md and
licenses/solar-pvlib-BSD-3-Clause.txt).  The NumPy code path is kept in
pvlib's operation order, so for the same float64 inputs the outputs are the
same words as pvlib's (tests/test_solar_pv.py checks every output against a
fixture written by tools/solar_pv/pvlib_reference.py with pvlib 0.13.1 itself).
pvlib is not a dependency: pandas containers are replaced by NumPy arrays
and ``datetime64`` times (UTC).  Angles are in degrees, irradiance in W/m2,
temperatures in C, like pvlib.

This is a non-WRF, opt-in addition: nothing in a forecast calls it unless a
caller does.

Library dependencies of the words (same as pvlib's):

* NumPy transcendental ufuncs (sin, cos, tan, arcsin, arccos, arctan,
  arctan2, exp, log, power).  Their last bit comes from the platform libm or
  NumPy's SIMD loops, so a fixture written on one platform is bit-exact on a
  platform with the same NumPy loops and libm; other platforms may differ by
  a few ULP in those elements (the arithmetic around them is IEEE-exact).
* ``scipy.special.lambertw`` for :func:`singlediode` (lambertw path) only,
  imported lazily; scipy is a woof dependency.
* :func:`calc_cross_axis_tilt` uses ``np.dot`` like pvlib (BLAS ``ddot``).
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "ephemeris", "extra_radiation", "relative_airmass", "clearsky_index",
    "clearness_index", "erbs",
    "aoi_projection", "aoi", "beam_component", "get_ground_diffuse",
    "isotropic", "haydavies", "perez", "poa_components", "get_sky_diffuse",
    "get_total_irradiance",
    "iam_physical", "iam_ashrae", "iam_martin_ruiz", "iam_martin_ruiz_diffuse",
    "TEMPERATURE_MODEL_PARAMETERS", "sapm_module", "sapm_cell_from_module",
    "sapm_cell", "faiman", "pvsyst_cell",
    "pvwatts_dc", "pvwatts_losses", "inverter_pvwatts",
    "calcparams_desoto", "calcparams_cec", "singlediode", "CEC_MODULES",
    "singleaxis", "calc_surface_orientation", "calc_axis_tilt",
    "calc_cross_axis_tilt",
    "masking_angle", "masking_angle_passias", "sky_diffuse_passias",
    "projected_solar_zenith_angle", "shaded_fraction1d",
    "vf_ground_sky_2d", "vf_ground_sky_2d_integ", "vf_row_sky_2d",
    "vf_row_sky_2d_integ", "vf_row_ground_2d", "vf_row_ground_2d_integ",
    "infinite_sheds_irradiance_poa", "infinite_sheds_irradiance",
    "fully_covered_nrel", "coverage_nrel", "dc_loss_nrel", "loss_townsend",
]


# ---------------------------------------------------------------- tools ---
def cosd(angle):
    """pvlib 0.13.1 tools.cosd."""
    res = np.cos(np.radians(angle))
    return res


def sind(angle):
    """pvlib 0.13.1 tools.sind."""
    res = np.sin(np.radians(angle))
    return res


def tand(angle):
    """pvlib 0.13.1 tools.tand."""
    res = np.tan(np.radians(angle))
    return res


def asind(number):
    """pvlib 0.13.1 tools.asind."""
    res = np.degrees(np.arcsin(number))
    return res


def acosd(number):
    """pvlib 0.13.1 tools.acosd."""
    res = np.degrees(np.arccos(number))
    return res


def _utc_ns(times):
    """``times`` as a 1-D ``datetime64[ns]`` array (naive = UTC)."""
    t = np.atleast_1d(np.asarray(times))
    if not np.issubdtype(t.dtype, np.datetime64):
        raise TypeError("times must be numpy datetime64 (UTC)")
    if t.ndim != 1:
        raise ValueError("times must be one-dimensional")
    return t.astype("datetime64[ns]")


def _calendar(times):
    """year, day of year, hour, minute, second, microsecond (pandas fields)."""
    t = _utc_ns(times)
    days = t.astype("datetime64[D]")
    years = days.astype("datetime64[Y]")
    year = years.astype(np.int64) + 1970
    doy = (days - years.astype("datetime64[D]")).astype(np.int64) + 1
    ns = (t - days.astype("datetime64[ns]")).astype(np.int64)
    hour = ns // 3_600_000_000_000
    minute = (ns // 60_000_000_000) % 60
    second = (ns // 1_000_000_000) % 60
    microsecond = (ns // 1000) % 1_000_000
    return year, doy, hour, minute, second, microsecond


def _doy(times):
    return _calendar(times)[1]


# --------------------------------------------------------- solar position ---
def ephemeris(times, latitude, longitude, pressure=101325.0, temperature=12.0):
    """Solar position (pvlib 0.13.1 solarposition.ephemeris).

    ``times`` are ``datetime64`` UTC instants: pass the time at which the
    irradiance applies (for interval means, the interval midpoint).
    ``pressure`` (Pa) and ``temperature`` (C) set the refraction and may be
    arrays matching ``times``.  Returns a dict of arrays: apparent_elevation,
    elevation, azimuth, apparent_zenith, zenith, solar_time (decimal hours).

    The eccentric-anomaly iteration stops on the maximum change over the
    whole batch (pvlib's loop), so a value can depend on the other times in
    the same call; call with the same batch to reproduce pvlib's words.
    """
    Latitude = latitude
    Longitude = -1 * longitude

    Abber = 20 / 3600.
    LatR = np.radians(Latitude)

    year, DayOfYear, hour, minute, second, microsecond = _calendar(times)
    DecHours = (hour + minute/60. + second/3600. +
                microsecond/3600.e6)

    UnivDate = np.array(DayOfYear)
    UnivHr = np.array(DecHours)

    Yr = np.array(year) - 1900
    YrBegin = 365 * Yr + np.floor((Yr - 1) / 4.) - 0.5

    Ezero = YrBegin + UnivDate
    T = Ezero / 36525.

    GMST0 = 6 / 24. + 38 / 1440. + (
        45.836 + 8640184.542 * T + 0.0929 * T ** 2) / 86400.
    GMST0 = 360 * (GMST0 - np.floor(GMST0))
    GMSTi = np.mod(GMST0 + 360 * (1.0027379093 * UnivHr / 24.), 360)

    LocAST = np.mod((360 + GMSTi - Longitude), 360)

    EpochDate = Ezero + UnivHr / 24.
    T1 = EpochDate / 36525.

    ObliquityR = np.radians(
        23.452294 - 0.0130125 * T1 - 1.64e-06 * T1 ** 2 + 5.03e-07 * T1 ** 3)
    MlPerigee = 281.22083 + 4.70684e-05 * EpochDate + 0.000453 * T1 ** 2 + (
        3e-06 * T1 ** 3)
    MeanAnom = np.mod((358.47583 + 0.985600267 * EpochDate - 0.00015 *
                       T1 ** 2 - 3e-06 * T1 ** 3), 360)
    Eccen = 0.01675104 - 4.18e-05 * T1 - 1.26e-07 * T1 ** 2
    EccenAnom = MeanAnom
    E = 0

    while np.max(abs(EccenAnom - E)) > 0.0001:
        E = EccenAnom
        EccenAnom = MeanAnom + np.degrees(Eccen)*np.sin(np.radians(E))

    TrueAnom = (
        2 * np.mod(np.degrees(np.arctan2(((1 + Eccen) / (1 - Eccen)) ** 0.5 *
                   np.tan(np.radians(EccenAnom) / 2.), 1)), 360))
    EcLon = np.mod(MlPerigee + TrueAnom, 360) - Abber
    EcLonR = np.radians(EcLon)
    DecR = np.arcsin(np.sin(ObliquityR)*np.sin(EcLonR))

    RtAscen = np.degrees(np.arctan2(np.cos(ObliquityR)*np.sin(EcLonR),
                                    np.cos(EcLonR)))

    HrAngle = LocAST - RtAscen
    HrAngleR = np.radians(HrAngle)
    HrAngle = HrAngle - (360 * (abs(HrAngle) > 180))

    SunAz = np.degrees(np.arctan2(-np.sin(HrAngleR),
                                  np.cos(LatR)*np.tan(DecR) -
                                  np.sin(LatR)*np.cos(HrAngleR)))
    SunAz[SunAz < 0] += 360

    SunEl = np.degrees(np.arcsin(
        np.cos(LatR) * np.cos(DecR) * np.cos(HrAngleR) +
        np.sin(LatR) * np.sin(DecR)))

    SolarTime = (180 + HrAngle) / 15.

    Elevation = SunEl
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        TanEl = np.tan(np.radians(Elevation))
        Refract = np.zeros_like(Elevation, dtype=np.float64)
        m = (Elevation > 5) & (Elevation <= 85)
        Refract[m] = (58.1/TanEl - 0.07/(TanEl**3) + 8.6e-05/(TanEl**5))[m]
        m = (Elevation > -0.575) & (Elevation <= 5)
        Refract[m] = (
            Elevation *
            (-518.2 + Elevation*(103.4 + Elevation*(-12.79 + Elevation*0.711))) +
            1735)[m]
        m = (Elevation > -1) & (Elevation <= -0.575)
        Refract[m] = (-20.774 / TanEl)[m]

    Refract = Refract * ((283/(273. + temperature)) * (pressure/101325.) / 3600.)

    ApparentSunEl = SunEl + Refract

    return {
        "apparent_elevation": ApparentSunEl,
        "elevation": SunEl,
        "azimuth": SunAz,
        "apparent_zenith": 90 - ApparentSunEl,
        "zenith": 90 - SunEl,
        "solar_time": SolarTime,
    }


def extra_radiation(datetime_or_doy, solar_constant=1366.1):
    """Extraterrestrial normal irradiance, Spencer (pvlib 0.13.1
    irradiance.get_extra_radiation, method='spencer').

    ``datetime_or_doy`` is ``datetime64`` (UTC) or a day of year (number or
    array).  Returns an array (a float for a scalar input).
    """
    x = np.asarray(datetime_or_doy)
    if np.issubdtype(x.dtype, np.datetime64):
        doy = _doy(x)
        scalar = x.ndim == 0
    else:
        doy = datetime_or_doy
        scalar = np.isscalar(datetime_or_doy)
    B = (2. * np.pi / 365.) * (doy - 1)
    RoverR0sqrd = (1.00011 + 0.034221 * np.cos(B) + 0.00128 * np.sin(B) +
                   0.000719 * np.cos(2 * B) + 7.7e-05 * np.sin(2 * B))
    Ea = solar_constant * RoverR0sqrd
    if scalar:
        Ea = np.asarray(Ea).item() if not np.isscalar(Ea) else Ea
    return Ea


def relative_airmass(zenith):
    """Relative (not pressure-corrected) airmass, Kasten & Young 1989
    (pvlib 0.13.1 atmosphere.get_relative_airmass, model='kastenyoung1989').
    NaN where zenith > 90."""
    z = np.where(zenith > 90, np.nan, zenith)
    zenith_rad = np.radians(z)
    am = (1.0 / (np.cos(zenith_rad) +
          0.50572*((6.07995 + (90 - z)) ** - 1.6364)))
    return am


def clearsky_index(ghi, ghi_clear, max_clearsky_index=2.0):
    """Clear-sky index ghi / ghi_clear (pvlib 0.13.1
    irradiance.clearsky_index): non-finite ratios -> 0, non-finite inputs ->
    NaN, clipped to [0, max_clearsky_index]."""
    with np.errstate(divide="ignore", invalid="ignore"):
        clearsky_index = ghi / ghi_clear
    clearsky_index = np.where(~np.isfinite(clearsky_index), 0,
                              clearsky_index)
    input_is_nan = ~np.isfinite(ghi) | ~np.isfinite(ghi_clear)
    clearsky_index = np.where(input_is_nan, np.nan, clearsky_index)
    clearsky_index = np.maximum(clearsky_index, 0)
    clearsky_index = np.minimum(clearsky_index, max_clearsky_index)
    return clearsky_index


def clearness_index(ghi, solar_zenith, extra_radiation, min_cos_zenith=0.065,
                    max_clearness_index=2.0):
    """pvlib 0.13.1 irradiance.clearness_index."""
    cos_zenith = cosd(solar_zenith)
    I0h = extra_radiation * np.maximum(cos_zenith, min_cos_zenith)
    kt = ghi / I0h
    kt = np.maximum(kt, 0)
    kt = np.minimum(kt, max_clearness_index)
    return kt


def erbs(ghi, zenith, datetime_or_doy, min_cos_zenith=0.065, max_zenith=87):
    """DNI and DHI from GHI, Erbs 1982 (pvlib 0.13.1 irradiance.erbs).
    Returns a dict with dni, dhi, kt."""
    dni_extra = extra_radiation(datetime_or_doy)
    kt = clearness_index(ghi, zenith, dni_extra, min_cos_zenith=min_cos_zenith,
                         max_clearness_index=1)
    df = 1 - 0.09*kt
    df = np.where((kt > 0.22) & (kt <= 0.8),
                  0.9511 - 0.1604*kt + 4.388*kt**2 -
                  16.638*kt**3 + 12.336*kt**4,
                  df)
    df = np.where(kt > 0.8, 0.165, df)
    dhi = df * ghi
    dni = (ghi - dhi) / cosd(zenith)
    bad_values = (zenith > max_zenith) | (ghi < 0) | (dni < 0)
    dni = np.where(bad_values, 0, dni)
    dhi = np.where(bad_values, ghi, dhi)
    return {"dni": dni, "dhi": dhi, "kt": kt}


# ------------------------------------------------------------ transposition ---
def aoi_projection(surface_tilt, surface_azimuth, solar_zenith, solar_azimuth):
    """Cosine of the angle of incidence, clipped to [-1, 1] (pvlib 0.13.1
    irradiance.aoi_projection)."""
    projection = (
        cosd(surface_tilt) * cosd(solar_zenith) +
        sind(surface_tilt) * sind(solar_zenith) *
        cosd(solar_azimuth - surface_azimuth))
    projection = np.clip(projection, -1, 1)
    return projection


def aoi(surface_tilt, surface_azimuth, solar_zenith, solar_azimuth):
    """Angle of incidence (deg) (pvlib 0.13.1 irradiance.aoi)."""
    projection = aoi_projection(surface_tilt, surface_azimuth,
                                solar_zenith, solar_azimuth)
    aoi_value = np.rad2deg(np.arccos(projection))
    return aoi_value


def beam_component(surface_tilt, surface_azimuth, solar_zenith, solar_azimuth,
                   dni):
    """In-plane beam irradiance (pvlib 0.13.1 irradiance.beam_component)."""
    beam = dni * aoi_projection(surface_tilt, surface_azimuth,
                                solar_zenith, solar_azimuth)
    beam = np.maximum(beam, 0)
    return beam


def get_ground_diffuse(surface_tilt, ghi, albedo=.25):
    """Ground-reflected in-plane diffuse (pvlib 0.13.1
    irradiance.get_ground_diffuse, surface_type=None)."""
    diffuse_irrad = ghi * albedo * (1 - np.cos(np.radians(surface_tilt))) * 0.5
    return diffuse_irrad


def isotropic(surface_tilt, dhi):
    """Isotropic sky diffuse (pvlib 0.13.1 irradiance.isotropic)."""
    sky_diffuse = dhi * (1 + cosd(surface_tilt)) * 0.5
    return sky_diffuse


def haydavies(surface_tilt, surface_azimuth, dhi, dni, dni_extra,
              solar_zenith=None, solar_azimuth=None, projection_ratio=None,
              return_components=False):
    """Hay & Davies sky diffuse (pvlib 0.13.1 irradiance.haydavies).  With
    ``return_components`` a dict of sky_diffuse, isotropic, circumsolar,
    horizon."""
    if projection_ratio is None:
        cos_tt = aoi_projection(surface_tilt, surface_azimuth,
                                solar_zenith, solar_azimuth)
        cos_tt = np.maximum(cos_tt, 0)  # GH 526
        cos_solar_zenith = cosd(solar_zenith)
        Rb = cos_tt / np.maximum(cos_solar_zenith, 0.01745)  # GH 432
    else:
        Rb = projection_ratio

    AI = dni / dni_extra

    term1 = 1 - AI
    term2 = 0.5 * (1 + cosd(surface_tilt))

    poa_isotropic = np.maximum(dhi * term1 * term2, 0)
    poa_circumsolar = np.maximum(dhi * (AI * Rb), 0)
    sky_diffuse = poa_isotropic + poa_circumsolar

    if return_components:
        return {
            "sky_diffuse": sky_diffuse,
            "isotropic": poa_isotropic,
            "circumsolar": poa_circumsolar,
            "horizon": np.where(np.isnan(poa_isotropic), np.nan, 0.),
        }
    return sky_diffuse


#: pvlib 0.13.1 irradiance._get_perez_coefficients('allsitescomposite1990').
_PEREZ_1990 = np.array([
    [-0.0080, 0.5880, -0.0620, -0.0600, 0.0720, -0.0220],
    [0.1300, 0.6830, -0.1510, -0.0190, 0.0660, -0.0290],
    [0.3300, 0.4870, -0.2210, 0.0550, -0.0640, -0.0260],
    [0.5680, 0.1870, -0.2950, 0.1090, -0.1520, -0.0140],
    [0.8730, -0.3920, -0.3620, 0.2260, -0.4620, 0.0010],
    [1.1320, -1.2370, -0.4120, 0.2880, -0.8230, 0.0560],
    [1.0600, -1.6000, -0.3590, 0.2640, -1.1270, 0.1310],
    [0.6780, -0.3270, -0.2500, 0.1560, -1.3770, 0.2510]])


def perez(surface_tilt, surface_azimuth, dhi, dni, dni_extra,
          solar_zenith, solar_azimuth, airmass,
          model='allsitescomposite1990', return_components=False):
    """Perez 1990 sky diffuse (pvlib 0.13.1 irradiance.perez); only the
    'allsitescomposite1990' (alias '1990') coefficient set is carried.  With
    ``return_components`` a dict of sky_diffuse, isotropic, circumsolar,
    horizon."""
    if model not in ("allsitescomposite1990", "1990"):
        raise ValueError(f"only the allsitescomposite1990 Perez set is "
                         f"carried, not {model!r}")
    kappa = 1.041  # for solar_zenith in radians
    z = np.radians(solar_zenith)  # convert to radians

    delta = dhi * airmass / dni_extra

    with np.errstate(invalid='ignore', divide='ignore'):
        eps = ((dhi + dni) / dhi + kappa * (z ** 3)) / (1 + kappa * (z ** 3))

    ebin = np.digitize(eps, (0., 1.065, 1.23, 1.5, 1.95, 2.8, 4.5, 6.2))
    ebin = np.array(ebin)  # GH 642
    ebin[np.isnan(eps)] = 0
    ebin -= 1

    F1c, F2c = _PEREZ_1990[:, 0:3], _PEREZ_1990[:, 3:7]

    nans = np.array([np.nan, np.nan, np.nan])
    F1c = np.vstack((F1c, nans))
    F2c = np.vstack((F2c, nans))

    F1 = (F1c[ebin, 0] + F1c[ebin, 1] * delta + F1c[ebin, 2] * z)
    F1 = np.maximum(F1, 0)

    F2 = (F2c[ebin, 0] + F2c[ebin, 1] * delta + F2c[ebin, 2] * z)

    A = aoi_projection(surface_tilt, surface_azimuth,
                       solar_zenith, solar_azimuth)
    A = np.maximum(A, 0)

    B = cosd(solar_zenith)
    B = np.maximum(B, cosd(85))

    term1 = 0.5 * (1 - F1) * (1 + cosd(surface_tilt))
    term2 = F1 * A / B
    term3 = F2 * sind(surface_tilt)

    sky_diffuse = np.maximum(dhi * (term1 + term2 + term3), 0)
    sky_diffuse = np.where(np.isnan(airmass), 0, sky_diffuse)

    if return_components:
        diffuse_components = {
            "sky_diffuse": sky_diffuse,
            "isotropic": dhi * term1,
            "circumsolar": dhi * term2,
            "horizon": dhi * term3,
        }
        mask = sky_diffuse == 0
        return {k: np.where(mask, 0, v) for k, v in diffuse_components.items()}
    return sky_diffuse


def poa_components(aoi, dni, poa_sky_diffuse, poa_ground_diffuse):
    """Plane-of-array totals (pvlib 0.13.1 irradiance.poa_components)."""
    poa_direct = np.maximum(dni * np.cos(np.radians(aoi)), 0)
    poa_diffuse = poa_sky_diffuse + poa_ground_diffuse
    poa_global = poa_direct + poa_diffuse
    return {
        "poa_global": poa_global,
        "poa_direct": poa_direct,
        "poa_diffuse": poa_diffuse,
        "poa_sky_diffuse": poa_sky_diffuse,
        "poa_ground_diffuse": poa_ground_diffuse,
    }


def get_sky_diffuse(surface_tilt, surface_azimuth, solar_zenith, solar_azimuth,
                    dni, ghi, dhi, dni_extra=None, airmass=None,
                    model='isotropic', model_perez='allsitescomposite1990'):
    """pvlib 0.13.1 irradiance.get_sky_diffuse for model isotropic,
    haydavies or perez."""
    model = model.lower()
    if dni_extra is None and model in {'haydavies', 'perez'}:
        raise ValueError(f'dni_extra is required for model {model}')
    if model == 'isotropic':
        sky = isotropic(surface_tilt, dhi)
    elif model == 'haydavies':
        sky = haydavies(surface_tilt, surface_azimuth, dhi, dni, dni_extra,
                        solar_zenith, solar_azimuth)
    elif model == 'perez':
        if airmass is None:
            airmass = relative_airmass(solar_zenith)
        sky = perez(surface_tilt, surface_azimuth, dhi, dni, dni_extra,
                    solar_zenith, solar_azimuth, airmass, model=model_perez)
    else:
        raise ValueError(f'invalid model selection {model}')
    return sky


def get_total_irradiance(surface_tilt, surface_azimuth, solar_zenith,
                         solar_azimuth, dni, ghi, dhi, dni_extra=None,
                         airmass=None, albedo=0.25, model='isotropic',
                         model_perez='allsitescomposite1990'):
    """Plane-of-array irradiance (pvlib 0.13.1
    irradiance.get_total_irradiance, surface_type=None); model is
    isotropic, haydavies or perez.  Returns the poa_components dict."""
    poa_sky_diffuse = get_sky_diffuse(
        surface_tilt, surface_azimuth, solar_zenith, solar_azimuth,
        dni, ghi, dhi, dni_extra=dni_extra, airmass=airmass, model=model,
        model_perez=model_perez)
    poa_ground_diffuse = get_ground_diffuse(surface_tilt, ghi, albedo)
    aoi_ = aoi(surface_tilt, surface_azimuth, solar_zenith, solar_azimuth)
    irrads = poa_components(aoi_, dni, poa_sky_diffuse, poa_ground_diffuse)
    return irrads


# ------------------------------------------------------------------- IAM ---
def iam_ashrae(aoi, b=0.05):
    """ASHRAE incidence-angle modifier (pvlib 0.13.1 iam.ashrae)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        iam = 1 - b * (1 / np.cos(np.radians(aoi)) - 1)
    aoi_gte_90 = np.full_like(aoi, False, dtype='bool')
    np.greater_equal(np.abs(aoi), 90, where=~np.isnan(aoi), out=aoi_gte_90)
    iam = np.where(aoi_gte_90, 0, iam)
    iam = np.maximum(0, iam)
    return iam


def iam_physical(aoi, n=1.526, K=4.0, L=0.002, *, n_ar=None):
    """Fresnel/Snell physical incidence-angle modifier (pvlib 0.13.1
    iam.physical)."""
    n1, n3 = 1, n
    if n_ar is None or np.allclose(n_ar, n1):
        n2 = n
    else:
        n2 = n_ar

    costheta = np.maximum(0, cosd(aoi))  # always >= 0
    sintheta = np.sqrt(1 - costheta**2)  # always >= 0
    n1costheta1 = n1 * costheta
    n2costheta1 = n2 * costheta

    sintheta = n1 / n2 * sintheta
    costheta = np.sqrt(1 - sintheta**2)
    n1costheta2 = n1 * costheta
    n2costheta2 = n2 * costheta

    with np.errstate(divide='ignore', invalid='ignore'):
        rho12_s = \
            ((n1costheta1 - n2costheta2) / (n1costheta1 + n2costheta2)) ** 2
        rho12_p = \
            ((n1costheta2 - n2costheta1) / (n1costheta2 + n2costheta1)) ** 2

    rho12_0 = ((n1 - n2) / (n1 + n2)) ** 2

    tau_s = 1 - rho12_s
    tau_p = 1 - rho12_p
    tau_0 = 1 - rho12_0

    if not np.allclose(n3, n2):  # AR coated glass
        n3costheta2 = n3 * costheta
        sintheta = n2 / n3 * sintheta
        costheta = np.sqrt(1 - sintheta**2)
        n2costheta3 = n2 * costheta
        n3costheta3 = n3 * costheta

        rho23_s = (
            (n2costheta2 - n3costheta3) / (n2costheta2 + n3costheta3)
        ) ** 2
        rho23_p = (
            (n2costheta3 - n3costheta2) / (n2costheta3 + n3costheta2)
        ) ** 2
        rho23_0 = ((n2 - n3) / (n2 + n3)) ** 2

        tau_s *= (1 - rho23_s) / (1 - rho23_s * rho12_s)
        tau_p *= (1 - rho23_p) / (1 - rho23_p * rho12_p)
        tau_0 *= (1 - rho23_0) / (1 - rho23_0 * rho12_0)

    with np.errstate(divide='ignore', invalid='ignore'):
        tau_s *= np.exp(-K * L / costheta)
        tau_p *= np.exp(-K * L / costheta)

    tau_0 *= np.exp(-K * L)

    iam = (tau_s + tau_p) / 2 / tau_0

    if np.isclose(n2, 1).any():
        iam = np.where(aoi >= 90, 0, iam)

    return iam


def iam_martin_ruiz(aoi, a_r=0.16):
    """Martin & Ruiz incidence-angle modifier (pvlib 0.13.1
    iam.martin_ruiz)."""
    aoi = np.asanyarray(aoi)
    a_r = np.asanyarray(a_r)
    if np.any(np.less_equal(a_r, 0)):
        raise ValueError("The parameter 'a_r' cannot be zero or negative.")
    with np.errstate(invalid='ignore'):
        iam = (1 - np.exp(-cosd(aoi) / a_r)) / (1 - np.exp(-1 / a_r))
        iam = np.where(np.abs(aoi) >= 90.0, 0.0, iam)
    return iam


def iam_martin_ruiz_diffuse(surface_tilt, a_r=0.16, c1=0.4244, c2=None):
    """Martin & Ruiz diffuse modifiers (iam_sky, iam_ground) (pvlib 0.13.1
    iam.martin_ruiz_diffuse)."""
    surface_tilt = np.asanyarray(surface_tilt)
    zeroang = 1e-06
    surface_tilt = np.where(surface_tilt == 0, zeroang, surface_tilt)
    surface_tilt = np.where(surface_tilt == 180, 180 - zeroang, surface_tilt)
    if c2 is None:
        c2 = 0.5 * a_r - 0.154
    beta = np.radians(surface_tilt)
    sin = np.sin
    pi = np.pi
    cos = np.cos
    with np.errstate(invalid='ignore'):
        sin_beta = np.where(surface_tilt < 90, sin(beta), sin(pi - beta))
        trig_term_sky = sin_beta + (pi - beta - sin_beta) / (1 + cos(beta))
        trig_term_gnd = sin_beta + (beta - sin_beta) / (1 - cos(beta))
    iam_sky = 1 - np.exp(-(c1 + c2 * trig_term_sky) * trig_term_sky / a_r)
    iam_gnd = 1 - np.exp(-(c1 + c2 * trig_term_gnd) * trig_term_gnd / a_r)
    return iam_sky, iam_gnd


# ------------------------------------------------------- cell temperature ---
#: pvlib 0.13.1 temperature.TEMPERATURE_MODEL_PARAMETERS.
TEMPERATURE_MODEL_PARAMETERS = {
    'sapm': {
        'open_rack_glass_glass': {'a': -3.47, 'b': -.0594, 'deltaT': 3},
        'close_mount_glass_glass': {'a': -2.98, 'b': -.0471, 'deltaT': 1},
        'open_rack_glass_polymer': {'a': -3.56, 'b': -.0750, 'deltaT': 3},
        'insulated_back_glass_polymer': {'a': -2.81, 'b': -.0455, 'deltaT': 0},
    },
    'pvsyst': {'freestanding': {'u_c': 29.0, 'u_v': 0},
               'insulated': {'u_c': 15.0, 'u_v': 0},
               'semi_integrated': {'u_c': 20.0, 'u_v': 0}},
}


def sapm_module(poa_global, temp_air, wind_speed, a, b):
    """SAPM back-of-module temperature (pvlib 0.13.1
    temperature.sapm_module)."""
    return poa_global * np.exp(a + b * wind_speed) + temp_air


def sapm_cell_from_module(module_temperature, poa_global, deltaT,
                          irrad_ref=1000.):
    """pvlib 0.13.1 temperature.sapm_cell_from_module."""
    return module_temperature + (poa_global / irrad_ref) * deltaT


def sapm_cell(poa_global, temp_air, wind_speed, a, b, deltaT, irrad_ref=1000.):
    """SAPM cell temperature (pvlib 0.13.1 temperature.sapm_cell)."""
    module_temperature = sapm_module(poa_global, temp_air, wind_speed, a, b)
    return sapm_cell_from_module(module_temperature, poa_global, deltaT,
                                 irrad_ref)


def faiman(poa_global, temp_air, wind_speed=1.0, u0=25.0, u1=6.84):
    """Faiman module temperature (pvlib 0.13.1 temperature.faiman)."""
    u0 = np.asanyarray(u0)
    u1 = np.asanyarray(u1)
    total_loss_factor = u0 + u1 * wind_speed
    heat_input = poa_global
    temp_difference = heat_input / total_loss_factor
    return temp_air + temp_difference


def pvsyst_cell(poa_global, temp_air, wind_speed=1.0, u_c=29.0, u_v=0.0,
                module_efficiency=0.1, alpha_absorption=0.9):
    """PVsyst cell temperature (pvlib 0.13.1 temperature.pvsyst_cell)."""
    total_loss_factor = u_c + u_v * wind_speed
    heat_input = poa_global * alpha_absorption * (1 - module_efficiency)
    temp_difference = heat_input / total_loss_factor
    return temp_air + temp_difference


# -------------------------------------------------------------- DC and AC ---
def pvwatts_dc(effective_irradiance, temp_cell, pdc0, gamma_pdc, temp_ref=25.):
    """PVWatts DC power (W) (pvlib 0.13.1 pvsystem.pvwatts_dc)."""
    pdc = (effective_irradiance * 0.001 * pdc0 *
           (1 + gamma_pdc * (temp_cell - temp_ref)))
    return pdc


def pvwatts_losses(soiling=2, shading=3, snow=0, mismatch=2, wiring=2,
                   connections=0.5, lid=1.5, nameplate_rating=1, age=0,
                   availability=3):
    """PVWatts system losses in percent (pvlib 0.13.1
    pvsystem.pvwatts_losses)."""
    params = [soiling, shading, snow, mismatch, wiring, connections, lid,
              nameplate_rating, age, availability]
    perf = 1
    for param in params:
        perf *= 1 - param/100
    losses = (1 - perf) * 100.
    return losses


def _inverter_pvwatts_parts(pdc, pdc0, eta_inv_nom=0.96, eta_inv_ref=0.9637):
    pdc = np.asarray(pdc)
    pac0 = eta_inv_nom * pdc0
    with np.errstate(divide="ignore", invalid="ignore"):
        zeta = pdc / pdc0
    eta = np.zeros_like(pdc, dtype=float)
    pdc_neq_0 = ~np.equal(pdc, 0)
    eta = eta_inv_nom / eta_inv_ref * (
        -0.0162 * zeta - np.divide(0.0059, zeta, out=eta, where=pdc_neq_0)
        + 0.9858)
    unclipped = eta * pdc
    return pac0, unclipped


def inverter_pvwatts(pdc, pdc0, eta_inv_nom=0.96, eta_inv_ref=0.9637):
    """PVWatts inverter AC power with clipping at eta_inv_nom * pdc0 (W)
    (pvlib 0.13.1 inverter.pvwatts).  ``pdc0`` is the inverter DC input
    limit, i.e. AC rating / eta_inv_nom."""
    pac0, power_ac = _inverter_pvwatts_parts(pdc, pdc0, eta_inv_nom,
                                             eta_inv_ref)
    power_ac = np.minimum(pac0, power_ac)
    power_ac = np.maximum(0, power_ac)     # GH 541
    return power_ac


#: Boltzmann constant in eV/K as pvlib 0.13.1 reads it from scipy.constants
#: (CODATA, exact SI value k / e).
_K_EV = 8.617333262145179e-05


def calcparams_desoto(effective_irradiance, temp_cell,
                      alpha_sc, a_ref, I_L_ref, I_o_ref, R_sh_ref, R_s,
                      EgRef=1.121, dEgdT=-0.0002677,
                      irrad_ref=1000, temp_ref=25):
    """De Soto single-diode parameters (pvlib 0.13.1
    pvsystem.calcparams_desoto).  Returns (IL, I0, Rs, Rsh, nNsVth)."""
    k = _K_EV
    Tref_K = temp_ref + 273.15
    Tcell_K = temp_cell + 273.15
    E_g = EgRef * (1 + dEgdT*(Tcell_K - Tref_K))
    nNsVth = a_ref * (Tcell_K / Tref_K)
    IL = effective_irradiance / irrad_ref * \
        (I_L_ref + alpha_sc * (Tcell_K - Tref_K))
    I0 = (I_o_ref * ((Tcell_K / Tref_K) ** 3) *
          (np.exp(EgRef / (k*(Tref_K)) - (E_g / (k*(Tcell_K))))))
    with np.errstate(divide='ignore'):
        Rsh = R_sh_ref * (irrad_ref / effective_irradiance)
    Rs = R_s
    out = (IL, I0, Rs, Rsh, nNsVth)
    if all(map(np.isscalar, (effective_irradiance, temp_cell))):
        return out
    return tuple(np.broadcast_arrays(*out))


def calcparams_cec(effective_irradiance, temp_cell,
                   alpha_sc, a_ref, I_L_ref, I_o_ref, R_sh_ref, R_s,
                   Adjust, EgRef=1.121, dEgdT=-0.0002677,
                   irrad_ref=1000, temp_ref=25):
    """CEC single-diode parameters (pvlib 0.13.1 pvsystem.calcparams_cec).
    Returns (IL, I0, Rs, Rsh, nNsVth)."""
    return calcparams_desoto(effective_irradiance, temp_cell,
                             alpha_sc*(1.0 - Adjust/100),
                             a_ref, I_L_ref, I_o_ref,
                             R_sh_ref, R_s,
                             EgRef=EgRef, dEgdT=dEgdT,
                             irrad_ref=irrad_ref, temp_ref=temp_ref)


#: Two CEC module rows from the SAM library pvlib 0.13.1 bundles
#: (sam-library-cec-modules-2019-03-05.csv; public California Energy
#: Commission listing, distributed with pvlib under BSD-3).  Values as pvlib's
#: ``retrieve_sam('CECMod')`` reads them.
CEC_MODULES = {
    "Canadian_Solar_Inc__CS6K_275M": {
        "alpha_sc": 0.00391, "a_ref": 1.560398, "I_L_ref": 9.312997,
        "I_o_ref": 2.028466e-10, "R_sh_ref": 831.965881, "R_s": 0.267742,
        "Adjust": -3.173301, "I_mp_ref": 8.8, "V_mp_ref": 31.3,
        "gamma_r": -0.431,
    },
    "Canadian_Solar_Inc__CS6U_330M": {
        "alpha_sc": 0.00338, "a_ref": 1.800676, "I_L_ref": 9.314524,
        "I_o_ref": 7.865522e-11, "R_sh_ref": 697.522217, "R_s": 0.338902,
        "Adjust": 4.027822, "I_mp_ref": 8.8, "V_mp_ref": 37.5,
        "gamma_r": -0.407,
    },
}


def _lambertw_v_from_i(current, photocurrent, saturation_current,
                       resistance_series, resistance_shunt, nNsVth):
    from scipy.special import lambertw
    output_is_scalar = all(map(np.isscalar,
                               (current, photocurrent, saturation_current,
                                resistance_series, resistance_shunt, nNsVth)))
    with np.errstate(divide='ignore'):
        conductance_shunt = 1. / resistance_shunt
    I, IL, I0, Rs, Gsh, a = \
        np.broadcast_arrays(current, photocurrent, saturation_current,
                            resistance_series, conductance_shunt, nNsVth)
    V = np.full_like(I, np.nan, dtype=np.float64)
    idx_p = 0. < Gsh
    idx_z = 0. == Gsh
    if np.any(idx_z):
        V[idx_z] = a[idx_z] * np.log1p((IL[idx_z] - I[idx_z]) / I0[idx_z]) - \
                   I[idx_z] * Rs[idx_z]
    if np.any(idx_p):
        I = I[idx_p]
        IL = IL[idx_p]
        I0 = I0[idx_p]
        Rs = Rs[idx_p]
        Gsh = Gsh[idx_p]
        a = a[idx_p]
        with np.errstate(over='ignore'):
            argW = I0 / (Gsh * a) * np.exp((-I + IL + I0) / (Gsh * a))
        lambertwterm = lambertw(argW).real
        idx_inf = np.isinf(lambertwterm)
        if np.any(idx_inf):
            logargW = (np.log(I0[idx_inf]) - np.log(Gsh[idx_inf]) -
                       np.log(a[idx_inf]) +
                       (-I[idx_inf] + IL[idx_inf] + I0[idx_inf]) /
                       (Gsh[idx_inf] * a[idx_inf]))
            w = logargW
            for _ in range(0, 3):
                w = w * (1. - np.log(w) + logargW) / (1. + w)
            lambertwterm[idx_inf] = w
        V[idx_p] = (IL + I0 - I) / Gsh - I * Rs - a * lambertwterm
    if output_is_scalar:
        return V.item()
    return V


def _lambertw_i_from_v(voltage, photocurrent, saturation_current,
                       resistance_series, resistance_shunt, nNsVth):
    from scipy.special import lambertw
    output_is_scalar = all(map(np.isscalar,
                               (voltage, photocurrent, saturation_current,
                                resistance_series, resistance_shunt, nNsVth)))
    with np.errstate(divide='ignore'):
        conductance_shunt = 1. / resistance_shunt
    V, IL, I0, Rs, Gsh, a = \
        np.broadcast_arrays(voltage, photocurrent, saturation_current,
                            resistance_series, conductance_shunt, nNsVth)
    I = np.full_like(V, np.nan, dtype=np.float64)           # noqa: E741
    idx_p = 0. < Rs
    idx_z = 0. == Rs
    if np.any(idx_z):
        I[idx_z] = IL[idx_z] - I0[idx_z] * np.expm1(V[idx_z] / a[idx_z]) - \
                   Gsh[idx_z] * V[idx_z]
    if np.any(idx_p):
        with np.errstate(over='ignore'):
            argW = Rs[idx_p] * I0[idx_p] / (
                        a[idx_p] * (Rs[idx_p] * Gsh[idx_p] + 1.)) * \
                   np.exp((Rs[idx_p] * (IL[idx_p] + I0[idx_p]) + V[idx_p]) /
                          (a[idx_p] * (Rs[idx_p] * Gsh[idx_p] + 1.)))
        lambertwterm = lambertw(argW).real
        I[idx_p] = (IL[idx_p] + I0[idx_p] - V[idx_p] * Gsh[idx_p]) / \
                   (Rs[idx_p] * Gsh[idx_p] + 1.) - (
                               a[idx_p] / Rs[idx_p]) * lambertwterm
    if output_is_scalar:
        return I.item()
    return I


def _pwr_optfcn(df, loc):
    current = _lambertw_i_from_v(df[loc], df['photocurrent'],
                                 df['saturation_current'],
                                 df['resistance_series'],
                                 df['resistance_shunt'], df['nNsVth'])
    return current * df[loc]


def _golden_sect_DataFrame(params, lower, upper, func, atol=1e-8):
    if np.any(upper - lower < 0.):
        raise ValueError('upper >= lower is required')
    phim1 = (np.sqrt(5) - 1) / 2
    df = params.copy()
    df['VH'] = upper
    df['VL'] = lower
    converged = False
    while not converged:
        phi = phim1 * (df['VH'] - df['VL'])
        df['V1'] = df['VL'] + phi
        df['V2'] = df['VH'] - phi
        df['f1'] = func(df, 'V1')
        df['f2'] = func(df, 'V2')
        df['SW_Flag'] = df['f1'] > df['f2']
        df['VL'] = df['V2']*df['SW_Flag'] + df['VL']*(~df['SW_Flag'])
        df['VH'] = df['V1']*~df['SW_Flag'] + df['VH']*(df['SW_Flag'])
        err = abs(df['V2'] - df['V1'])
        err = np.asarray(err)
        converged = np.all(err[~np.isnan(err)] < atol)
    df['max'] = 0.5 * (df['V1'] + df['V2'])
    func_result = func(df, 'max')
    x = np.where(np.isnan(func_result), np.nan, df['max'])
    if np.isscalar(df['max']):
        x = x.item()
    return func_result, x


def singlediode(photocurrent, saturation_current, resistance_series,
                resistance_shunt, nNsVth):
    """Single-diode key points by the Lambert W method (pvlib 0.13.1
    pvsystem.singlediode, method='lambertw', i.e.
    singlediode._lambertw).  Returns a dict of i_sc, v_oc, i_mp, v_mp, p_mp,
    i_x, i_xx.  Needs scipy (``scipy.special.lambertw``)."""
    params = {'photocurrent': photocurrent,
              'saturation_current': saturation_current,
              'resistance_series': resistance_series,
              'resistance_shunt': resistance_shunt, 'nNsVth': nNsVth}
    i_sc = _lambertw_i_from_v(0., **params)
    v_oc = _lambertw_v_from_i(0., **params)
    if isinstance(v_oc, np.ndarray):
        v_oc[(v_oc < 0) & (v_oc > -1e-12)] = 0.
    elif isinstance(v_oc, (float, int)):
        if v_oc < 0 and v_oc > -1e-12:
            v_oc = 0.
    p_mp, v_mp = _golden_sect_DataFrame(params, 0., v_oc * 1.14, _pwr_optfcn)
    i_mp = _lambertw_i_from_v(v_mp, **params)
    i_x = _lambertw_i_from_v(0.5 * v_oc, **params)
    i_xx = _lambertw_i_from_v(0.5 * (v_oc + v_mp), **params)
    return {"i_sc": i_sc, "v_oc": v_oc, "i_mp": i_mp, "v_mp": v_mp,
            "p_mp": p_mp, "i_x": i_x, "i_xx": i_xx}


# -------------------------------------------------------------- tracking ---
def projected_solar_zenith_angle(solar_zenith, solar_azimuth,
                                 axis_tilt, axis_azimuth):
    """Sun's zenith projected on the plane normal to a tracker axis (pvlib
    0.13.1 shading.projected_solar_zenith_angle)."""
    sind_solar_zenith = sind(solar_zenith)
    cosd_axis_azimuth = cosd(axis_azimuth)
    sind_axis_azimuth = sind(axis_azimuth)
    sind_axis_tilt = sind(axis_tilt)
    sx = sind_solar_zenith * sind(solar_azimuth)
    sy = sind_solar_zenith * cosd(solar_azimuth)
    sz = cosd(solar_zenith)
    sx_prime = sx * cosd_axis_azimuth - sy * sind_axis_azimuth
    sz_prime = (
        sx * sind_axis_azimuth * sind_axis_tilt
        + sy * sind_axis_tilt * cosd_axis_azimuth
        + sz * cosd(axis_tilt)
    )
    theta_T = np.degrees(np.arctan2(sx_prime, sz_prime))
    return theta_T


def calc_surface_orientation(tracker_theta, axis_tilt=0, axis_azimuth=0):
    """Surface tilt and azimuth of a rotated tracker (pvlib 0.13.1
    tracking.calc_surface_orientation).  Returns a dict."""
    with np.errstate(invalid='ignore', divide='ignore'):
        surface_tilt = acosd(cosd(tracker_theta) * cosd(axis_tilt))
        azimuth_delta = asind(np.clip(sind(tracker_theta) / sind(surface_tilt),
                                      a_min=-1, a_max=1))
        azimuth_delta = np.where(abs(tracker_theta) < 90,
                                 azimuth_delta,
                                 -azimuth_delta + np.sign(tracker_theta) * 180)
        azimuth_delta = np.where(sind(surface_tilt) != 0, azimuth_delta, 90)
        surface_azimuth = (axis_azimuth + azimuth_delta) % 360
    return {'surface_tilt': surface_tilt, 'surface_azimuth': surface_azimuth}


def singleaxis(apparent_zenith, solar_azimuth, axis_tilt=0, axis_azimuth=0,
               max_angle=90, backtrack=True, gcr=2.0/7.0, cross_axis_tilt=0):
    """Single-axis tracker rotation with optional backtracking on sloped
    (cross-axis) terrain (pvlib 0.13.1 tracking.singleaxis).  ``max_angle``
    is a scalar (symmetric) or (min_angle, max_angle).  Returns a dict of
    tracker_theta, aoi, surface_azimuth, surface_tilt; NaN where
    apparent_zenith > 90."""
    solar_azimuth = np.atleast_1d(solar_azimuth)
    apparent_zenith = np.atleast_1d(apparent_zenith)
    if solar_azimuth.ndim > 1 or apparent_zenith.ndim > 1:
        raise ValueError('Input dimensions must not exceed 1')

    omega_ideal = projected_solar_zenith_angle(
        axis_tilt=axis_tilt,
        axis_azimuth=axis_azimuth,
        solar_zenith=apparent_zenith,
        solar_azimuth=solar_azimuth,
    )
    zen_gt_90 = apparent_zenith > 90
    omega_ideal[zen_gt_90] = np.nan

    if backtrack:
        axes_distance = 1/(gcr * cosd(cross_axis_tilt))
        temp = np.abs(axes_distance * cosd(omega_ideal - cross_axis_tilt))
        with np.errstate(invalid='ignore'):
            omega_correction = np.degrees(
                -np.sign(omega_ideal)*np.arccos(temp))
        with np.errstate(invalid='ignore'):
            tracker_theta = omega_ideal + np.where(
                temp < 1, omega_correction,
                0)
    else:
        tracker_theta = omega_ideal

    if np.isscalar(max_angle):
        min_angle = -max_angle
    else:
        min_angle, max_angle = max_angle
    tracker_theta = np.clip(tracker_theta, min_angle, max_angle)

    surface = calc_surface_orientation(tracker_theta, axis_tilt, axis_azimuth)
    surface_tilt = surface['surface_tilt']
    surface_azimuth = surface['surface_azimuth']
    aoi_ = aoi(surface_tilt, surface_azimuth, apparent_zenith, solar_azimuth)

    out = {'tracker_theta': tracker_theta, 'aoi': aoi_,
           'surface_azimuth': surface_azimuth, 'surface_tilt': surface_tilt}
    return {k: np.where(zen_gt_90, np.nan, v) for k, v in out.items()}


def calc_axis_tilt(slope_azimuth, slope_tilt, axis_azimuth):
    """Tracker axis tilt on a slope (pvlib 0.13.1 tracking.calc_axis_tilt)."""
    delta_gamma = axis_azimuth - slope_azimuth
    tan_axis_tilt = cosd(delta_gamma) * tand(slope_tilt)
    return np.degrees(np.arctan(tan_axis_tilt))


def calc_cross_axis_tilt(slope_azimuth, slope_tilt, axis_azimuth, axis_tilt):
    """Cross-axis tilt of a slope for backtracking (pvlib 0.13.1
    tracking.calc_cross_axis_tilt); scalar inputs, ``np.dot`` like pvlib."""
    delta_gamma = axis_azimuth - slope_azimuth
    ba, bg, dg = axis_tilt, slope_tilt, delta_gamma
    cos_ba = cosd(ba)
    cos_bg = cosd(bg)
    sin_bg = sind(bg)
    sin_dg = sind(dg)
    vx = sin_dg * cos_ba * cos_bg
    vy = sind(ba)*sin_bg + cosd(dg)*cos_ba*cos_bg
    vz = -sin_dg*sin_bg*cos_ba
    v = (vx, vy, vz)
    vnorm = np.sqrt(np.dot(v, v))
    beta_c = np.arcsin(
        ((v[0]*cosd(dg) - v[1]*sind(dg)) * sind(ba) + v[2]*cosd(ba)) / vnorm)
    return np.degrees(beta_c)


# --------------------------------------------------------------- shading ---
def masking_angle(surface_tilt, gcr, slant_height):
    """Elevation angle below which a row's sky view is blocked by the row in
    front (pvlib 0.13.1 shading.masking_angle)."""
    numerator = gcr * (1 - slant_height) * sind(surface_tilt)
    denominator = 1 - gcr * (1 - slant_height) * cosd(surface_tilt)
    phi = np.arctan(numerator / denominator)
    return np.degrees(phi)


def masking_angle_passias(surface_tilt, gcr):
    """Masking angle averaged over the module slant height (pvlib 0.13.1
    shading.masking_angle_passias)."""
    beta = np.radians(np.array(surface_tilt))
    sin_b = np.sin(beta)
    cos_b = np.cos(beta)
    X = 1/gcr
    with np.errstate(divide='ignore', invalid='ignore'):  # ignore beta=0
        term1 = -X * sin_b * np.log(np.abs(2 * X * cos_b - (X**2 + 1))) / 2
        term2 = (X * cos_b - 1) * np.arctan((X * cos_b - 1) / (X * sin_b))
        term3 = (1 - X * cos_b) * np.arctan(cos_b / sin_b)
        term4 = X * np.log(X) * sin_b
    psi_avg = term1 + term2 + term3 + term4
    psi_avg = np.where(np.isfinite(psi_avg), psi_avg, 0)
    return np.degrees(psi_avg)


def sky_diffuse_passias(masking_angle):
    """Fraction of isotropic sky diffuse lost to row masking (pvlib 0.13.1
    shading.sky_diffuse_passias)."""
    return 1 - cosd(masking_angle/2)**2


def shaded_fraction1d(solar_zenith, solar_azimuth, axis_azimuth,
                      shaded_row_rotation, *, collector_width, pitch,
                      axis_tilt=0, surface_to_axis_offset=0,
                      cross_axis_slope=0, shading_row_rotation=None):
    """Beam-shaded fraction of a row's collector width (pvlib 0.13.1
    shading.shaded_fraction1d)."""
    if shading_row_rotation is None:
        shading_row_rotation = shaded_row_rotation
    projected_solar_zenith = projected_solar_zenith_angle(
        solar_zenith, solar_azimuth, axis_tilt, axis_azimuth)
    thetas_1_S_diff = shading_row_rotation - projected_solar_zenith
    thetas_2_S_diff = shaded_row_rotation - projected_solar_zenith
    thetaS_rotation_diff = projected_solar_zenith - cross_axis_slope
    cos_theta_2_S_diff_abs = np.abs(cosd(thetas_2_S_diff))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_asterisk = (
            0.5
            + np.abs(cosd(thetas_1_S_diff)) / cos_theta_2_S_diff_abs / 2
            + (
                np.sign(projected_solar_zenith)
                * surface_to_axis_offset
                / collector_width
                / cos_theta_2_S_diff_abs
                * (sind(thetas_2_S_diff) - sind(thetas_1_S_diff))
            )
            - (
                pitch
                / collector_width
                * cosd(thetaS_rotation_diff)
                / cos_theta_2_S_diff_abs
                / cosd(cross_axis_slope)
            )
        )
    return np.clip(t_asterisk, 0, 1)


# ------------------------------------------- bifacial (infinite sheds) ---
def _trapezoid(y, x, axis=0):
    """scipy 1.18 integrate.trapezoid for a 1-D ``x`` (as pvlib calls it)."""
    nd = y.ndim
    slice1 = [slice(None)]*nd
    slice2 = [slice(None)]*nd
    slice1[axis] = slice(1, None)
    slice2[axis] = slice(None, -1)
    d = x[1:] - x[:-1]
    slice3 = [None] * nd
    slice3[axis] = slice(None)
    d = d[tuple(slice3)]
    return np.sum(d * (y[tuple(slice1)] + y[tuple(slice2)]) / 2.0,
                  axis=axis, dtype=np.float64)


def _solar_projection_tangent(solar_zenith, solar_azimuth, surface_azimuth):
    rotation = solar_azimuth - surface_azimuth
    tan_phi = cosd(rotation) * tand(solar_zenith)
    return tan_phi


def _unshaded_ground_fraction(surface_tilt, surface_azimuth, solar_zenith,
                              solar_azimuth, gcr, max_zenith=87):
    tan_phi = _solar_projection_tangent(solar_zenith, solar_azimuth,
                                        surface_azimuth)
    f_gnd_beam = 1.0 - np.minimum(
        1.0, gcr * np.abs(cosd(surface_tilt) + sind(surface_tilt) * tan_phi))
    f_gnd_beam = np.where(solar_zenith > max_zenith, 0., f_gnd_beam)
    return f_gnd_beam


def vf_ground_sky_2d(rotation, gcr, x, pitch, height, max_rows=10):
    """Ground-to-sky view factor at points ``x`` (pvlib 0.13.1
    bifacial.utils.vf_ground_sky_2d)."""
    x = np.atleast_1d(x)[:, np.newaxis, np.newaxis]
    rotation = np.atleast_1d(rotation)[np.newaxis, :, np.newaxis]
    all_k = np.arange(-max_rows, max_rows + 1)
    width = gcr * pitch / 2.
    distance_to_row_centers = (all_k - x) * pitch
    dy = width * sind(rotation)
    dx = width * cosd(rotation)
    phi = np.empty((2, x.shape[0], rotation.shape[1], len(all_k)))
    a1 = height + dy
    np.add(distance_to_row_centers, dx, out=phi[0])
    np.arctan2(a1, phi[0], out=phi[0])
    a2 = height - dy
    np.subtract(distance_to_row_centers, dx, out=phi[1])
    np.arctan2(a2, phi[1], out=phi[1])
    phi.sort(axis=0)
    next_edge = phi[1, :, :, 1:]
    np.cos(next_edge, out=next_edge)
    prev_edge = phi[0, :, :, :-1]
    np.cos(prev_edge, out=prev_edge)
    np.subtract(next_edge, prev_edge, out=next_edge)
    np.clip(next_edge, a_min=0., a_max=None, out=next_edge)
    vf = np.sum(next_edge, axis=-1) / 2
    return vf


def vf_ground_sky_2d_integ(surface_tilt, gcr, height, pitch, max_rows=10,
                           npoints=100, vectorize=False):
    """Ground-to-sky view factor averaged over the ground between rows
    (pvlib 0.13.1 bifacial.utils.vf_ground_sky_2d_integ)."""
    z = np.linspace(0, 1, npoints)
    rotation = np.atleast_1d(surface_tilt)
    if vectorize:
        fz_sky = vf_ground_sky_2d(rotation, gcr, z, pitch, height, max_rows)
    else:
        fz_sky = np.zeros((npoints, len(rotation)))
        for k, r in enumerate(rotation):
            vf = vf_ground_sky_2d(r, gcr, z, pitch, height, max_rows)
            fz_sky[:, k] = vf[:, 0]  # remove spurious rotation dimension
    return _trapezoid(fz_sky, z, axis=0)


def _vf_poly(surface_tilt, gcr, x, delta):
    a = 1 / gcr
    c = cosd(surface_tilt)
    return np.sqrt(a*a + 2*delta*a*c*x + x*x)


def vf_row_sky_2d(surface_tilt, gcr, x):
    """Row-to-sky view factor at ``x`` up the slant (pvlib 0.13.1
    bifacial.utils.vf_row_sky_2d)."""
    p = _vf_poly(surface_tilt, gcr, 1 - x, -1)
    return 0.5*(1 + (1/gcr * cosd(surface_tilt) - (1 - x)) / p)


def vf_row_sky_2d_integ(surface_tilt, gcr, x0=0, x1=1):
    """pvlib 0.13.1 bifacial.utils.vf_row_sky_2d_integ."""
    u = np.abs(x1 - x0)
    p0 = _vf_poly(surface_tilt, gcr, 1 - x0, -1)
    p1 = _vf_poly(surface_tilt, gcr, 1 - x1, -1)
    with np.errstate(divide='ignore'):
        result = np.where(u < 1e-6,
                          vf_row_sky_2d(surface_tilt, gcr, x0),
                          0.5*(1 + 1/u * (p1 - p0)))
    return result


def vf_row_ground_2d(surface_tilt, gcr, x):
    """pvlib 0.13.1 bifacial.utils.vf_row_ground_2d."""
    p = _vf_poly(surface_tilt, gcr, x, 1)
    return 0.5 * (1 - (1/gcr * cosd(surface_tilt) + x)/p)


def vf_row_ground_2d_integ(surface_tilt, gcr, x0=0, x1=1):
    """pvlib 0.13.1 bifacial.utils.vf_row_ground_2d_integ."""
    u = np.abs(x1 - x0)
    p0 = _vf_poly(surface_tilt, gcr, x0, 1)
    p1 = _vf_poly(surface_tilt, gcr, x1, 1)
    with np.errstate(divide='ignore'):
        result = np.where(u < 1e-6,
                          vf_row_ground_2d(surface_tilt, gcr, x0),
                          0.5*(1 - 1/u * (p1 - p0)))
    return result


def _is_shaded_fraction(solar_zenith, solar_azimuth, surface_tilt,
                        surface_azimuth, gcr):
    tan_phi = _solar_projection_tangent(
        solar_zenith, solar_azimuth, surface_azimuth)
    x = gcr * (sind(surface_tilt) * tan_phi + cosd(surface_tilt))
    with np.errstate(divide="ignore"):
        f_x = 1 - 1. / x
    ao = aoi(surface_tilt, surface_azimuth, solar_zenith, solar_azimuth)
    f_x = np.where(ao < 90, f_x, 1.)
    f_x = np.where(x > 1., f_x, 0.)
    return f_x


def infinite_sheds_irradiance_poa(surface_tilt, surface_azimuth, solar_zenith,
                                  solar_azimuth, gcr, height, pitch, ghi, dhi,
                                  dni, albedo, model='isotropic',
                                  dni_extra=None, iam=1.0, npoints=100,
                                  vectorize=False):
    """One side of an infinite-sheds row (pvlib 0.13.1
    bifacial.infinite_sheds.get_irradiance_poa).  Returns a dict of
    poa_global, poa_direct, poa_diffuse, poa_ground_diffuse,
    poa_sky_diffuse, shaded_fraction."""
    if model == 'haydavies':
        if dni_extra is None:
            raise ValueError(f'must supply dni_extra for {model} model')
        sky_diffuse_comps_horizontal = haydavies(0, 180, dhi, dni, dni_extra,
                                                 solar_zenith, solar_azimuth,
                                                 return_components=True)
        circumsolar_horizontal = sky_diffuse_comps_horizontal['circumsolar']
        sky_diffuse_comps_normal = haydavies(solar_zenith, solar_azimuth, dhi,
                                             dni, dni_extra, solar_zenith,
                                             solar_azimuth,
                                             return_components=True)
        circumsolar_normal = sky_diffuse_comps_normal['circumsolar']
        dhi = dhi - circumsolar_horizontal
        dni = dni + circumsolar_normal
    elif model != 'isotropic':
        raise ValueError(f"infinite sheds supports isotropic or haydavies, "
                         f"not {model!r}")

    max_rows = np.ceil(height / (pitch * tand(5)))
    f_gnd_beam = _unshaded_ground_fraction(
        surface_tilt, surface_azimuth, solar_zenith, solar_azimuth, gcr)
    vf_gnd_sky = vf_ground_sky_2d_integ(
        surface_tilt, gcr, height, pitch, max_rows, npoints, vectorize)
    f_x = _is_shaded_fraction(solar_zenith, solar_azimuth, surface_tilt,
                              surface_azimuth, gcr)
    poa_sky_pv = dhi * vf_row_sky_2d_integ(surface_tilt, gcr, 0., 1.)
    ground_diffuse = albedo * (f_gnd_beam * (ghi - dhi) + vf_gnd_sky * dhi)
    poa_gnd_pv = ground_diffuse * vf_row_ground_2d_integ(surface_tilt, gcr,
                                                         0., 1.)
    poa_diffuse = poa_gnd_pv + poa_sky_pv
    poa_beam = np.atleast_1d(beam_component(
        surface_tilt, surface_azimuth, solar_zenith, solar_azimuth, dni))
    poa_direct = poa_beam * (1 - f_x) * iam  # direct only on the unshaded part
    poa_global = poa_direct + poa_diffuse
    return {
        'poa_global': poa_global, 'poa_direct': poa_direct,
        'poa_diffuse': poa_diffuse, 'poa_ground_diffuse': poa_gnd_pv,
        'poa_sky_diffuse': poa_sky_pv, 'shaded_fraction': f_x}


def infinite_sheds_irradiance(surface_tilt, surface_azimuth, solar_zenith,
                              solar_azimuth, gcr, height, pitch, ghi, dhi, dni,
                              albedo, model='isotropic', dni_extra=None,
                              iam_front=1.0, iam_back=1.0, bifaciality=0.8,
                              shade_factor=-0.02, transmission_factor=0,
                              npoints=100, vectorize=False):
    """Front and back irradiance of infinite sheds (pvlib 0.13.1
    bifacial.infinite_sheds.get_irradiance).  ``height`` (row centre above
    ground) and ``pitch`` share the collector width's unit.  Returns a dict
    with poa_front*, poa_back*, shaded_fraction_front/back and
    poa_global = poa_front + poa_back * bifaciality * effects."""
    backside_tilt = 180. - surface_tilt
    backside_sysaz = (180. + surface_azimuth) % 360.
    irrad_front = infinite_sheds_irradiance_poa(
        surface_tilt=surface_tilt, surface_azimuth=surface_azimuth,
        solar_zenith=solar_zenith, solar_azimuth=solar_azimuth,
        gcr=gcr, height=height, pitch=pitch, ghi=ghi, dhi=dhi, dni=dni,
        albedo=albedo, model=model, dni_extra=dni_extra, iam=iam_front,
        npoints=npoints, vectorize=vectorize)
    irrad_back = infinite_sheds_irradiance_poa(
        surface_tilt=backside_tilt, surface_azimuth=backside_sysaz,
        solar_zenith=solar_zenith, solar_azimuth=solar_azimuth,
        gcr=gcr, height=height, pitch=pitch, ghi=ghi, dhi=dhi, dni=dni,
        albedo=albedo, model=model, dni_extra=dni_extra, iam=iam_back,
        npoints=npoints, vectorize=vectorize)
    rename = {
        'poa_global': 'poa_{}', 'poa_direct': 'poa_{}_direct',
        'poa_diffuse': 'poa_{}_diffuse',
        'poa_sky_diffuse': 'poa_{}_sky_diffuse',
        'poa_ground_diffuse': 'poa_{}_ground_diffuse',
        'shaded_fraction': 'shaded_fraction_{}',
    }
    output = {}
    for side, irrad in (("front", irrad_front), ("back", irrad_back)):
        for old_key, new_key in rename.items():
            output[new_key.format(side)] = irrad[old_key]
    effects = (1 + shade_factor) * (1 + transmission_factor)
    output['poa_global'] = output['poa_front'] + \
        output['poa_back'] * bifaciality * effects
    return output


# ------------------------------------------------------------------ snow ---
def _time_delta_in_hours(times):
    """pvlib 0.13.1 snow._time_delta_in_hours: NaN first, then hours."""
    t = _utc_ns(times).astype(np.int64)
    out = np.full(t.shape, np.nan)
    floor_s, residual = np.divmod(np.diff(t), 1_000_000_000)
    out[1:] = (floor_s + residual / 1_000_000_000) / 3600
    return out


def _uniform_step_hours(times):
    """``to_offset(infer_freq(times)) / 1h`` for uniform spacing, else None.

    pandas.infer_freq needs at least 3 times (it raises otherwise; pvlib
    therefore raises for shorter series).  woof treats fewer than 3 times as
    irregular (first-step snow rate 0), an extension of pvlib's behaviour.
    Calendar frequencies (month starts, business days) are not inferred.
    """
    t = _utc_ns(times).astype(np.int64)
    if t.size < 3:
        return None
    d = np.diff(t)
    if d[0] <= 0 or np.any(d != d[0]):
        return None
    return d[0] / 3_600_000_000_000


def fully_covered_nrel(snowfall, times, snow_depth=None, threshold_snowfall=1.,
                       threshold_depth=1.):
    """Times at which the array is fully snow covered (pvlib 0.13.1
    snow.fully_covered_nrel).  ``snowfall`` is the snow (cm) in each
    interval ending at ``times``."""
    snowfall = np.asarray(snowfall, dtype=np.float64)
    timestep = _time_delta_in_hours(times)
    with np.errstate(divide="ignore", invalid="ignore"):
        hourly_snow_rate = snowfall / timestep
    step = _uniform_step_hours(times)
    if step is not None:
        hourly_snow_rate[0] = snowfall[0] / step
    else:
        hourly_snow_rate[0] = 0
    covered = (hourly_snow_rate > threshold_snowfall)
    if snow_depth is not None:
        covered = covered & (snow_depth >= threshold_depth)
    return covered


def _kahan_group_cumsum(values, labels):
    """pandas groupby(...).cumsum() for contiguous ascending labels
    (Kahan-compensated, NaN skipped), as pandas' group_cumsum."""
    out = np.empty_like(values)
    accum = {}
    comp = {}
    for i in range(values.size):
        lab = labels[i]
        val = values[i]
        if val == val:
            a = accum.get(lab, 0.0)
            c = comp.get(lab, 0.0)
            y = val - c
            t = a + y
            comp[lab] = t - a - y
            accum[lab] = t
            out[i] = t
        else:
            out[i] = np.nan
    return out


def coverage_nrel(snowfall, poa_irradiance, temp_air, surface_tilt, times,
                  snow_depth=None, initial_coverage=0, threshold_snowfall=1.,
                  threshold_depth=1., can_slide_coefficient=-80.,
                  slide_amount_coefficient=0.197):
    """Snow coverage fraction of the array (pvlib 0.13.1
    snow.coverage_nrel).  ``initial_coverage`` is the coverage carried in
    from the previous window (its last value), so a caller can chain
    windows; the first time's slide is zero, as in pvlib."""
    snowfall = np.asarray(snowfall, dtype=np.float64)
    poa_irradiance = np.asarray(poa_irradiance, dtype=np.float64)
    new_snowfall = fully_covered_nrel(snowfall, times, snow_depth,
                                      threshold_snowfall, threshold_depth)
    snow_coverage = np.full(poa_irradiance.shape, np.nan)
    can_slide = temp_air > poa_irradiance / can_slide_coefficient
    slide_amt = slide_amount_coefficient * sind(surface_tilt) * \
        _time_delta_in_hours(times)
    slide_amt = np.array(np.broadcast_to(slide_amt, poa_irradiance.shape),
                         dtype=np.float64)
    slide_amt[~can_slide] = 0.
    slide_amt[new_snowfall] = 0.
    slide_amt[0] = 0
    if snow_depth is not None:
        slide_amt[np.asarray(snow_depth) < threshold_depth] = 1.
    sliding_period_ID = np.cumsum(new_snowfall)
    cumulative_sliding = _kahan_group_cumsum(slide_amt, sliding_period_ID)
    snow_coverage[new_snowfall] = 1.0
    if np.isnan(snow_coverage[0]):
        snow_coverage[0] = initial_coverage
    for i in range(1, snow_coverage.size):  # ffill
        if np.isnan(snow_coverage[i]):
            snow_coverage[i] = snow_coverage[i - 1]
    snow_coverage = snow_coverage - cumulative_sliding
    return np.where(snow_coverage < 0, 0.0, snow_coverage)


def dc_loss_nrel(snow_coverage, num_strings):
    """DC loss fraction from snow coverage (pvlib 0.13.1
    snow.dc_loss_nrel)."""
    return np.ceil(snow_coverage * num_strings) / num_strings


def _townsend_effective_snow(snow_total, snow_events):
    snow_events_no_zeros = np.maximum(snow_events, 1)
    effective_snow = 0.5 * snow_total * (1 + 1 / snow_events_no_zeros)
    return np.where(snow_events > 0, effective_snow, 0)


def loss_townsend(snow_total, snow_events, surface_tilt, relative_humidity,
                  temp_air, poa_global, slant_height, lower_edge_height,
                  string_factor=1.0, angle_of_repose=40):
    """Monthly snow loss fraction, Townsend & Powers (pvlib 0.13.1
    snow.loss_townsend).  Inputs are 12 monthly values (cm, events, %,
    C, Wh/m2 monthly totals; slant/edge heights in m)."""
    snow_total_inches = snow_total / 2.54  # to inches
    relative_humidity_fraction = relative_humidity / 100.
    poa_global_kWh = poa_global / 1000.
    slant_height_inches = slant_height * 39.37
    lower_edge_height_inches = lower_edge_height * 39.37
    temp_air_kelvin = temp_air + 273.15
    C1 = 5.7e04
    C2 = 0.51
    snow_total_prev = np.roll(snow_total_inches, 1)
    snow_events_prev = np.roll(snow_events, 1)
    effective_snow = _townsend_effective_snow(snow_total_inches, snow_events)
    effective_snow_prev = _townsend_effective_snow(
        snow_total_prev,
        snow_events_prev
    )
    effective_snow_weighted = (
        1 / 3 * effective_snow_prev
        + 2 / 3 * effective_snow
    )
    lower_edge_distance = np.clip(
        lower_edge_height_inches**2 - effective_snow_weighted**2, a_min=0.1,
        a_max=None)
    gamma = (
        slant_height_inches
        * effective_snow_weighted
        * cosd(surface_tilt)
        / lower_edge_distance
        * 2
        * tand(angle_of_repose)
    )
    ground_interference_term = 1 - C2 * np.exp(-gamma)
    loss_fraction = (
        C1
        * effective_snow_weighted
        * cosd(surface_tilt)**2
        * ground_interference_term
        * relative_humidity_fraction
        / temp_air_kelvin**2
        / poa_global_kWh**0.67
        * string_factor
    )
    return np.clip(loss_fraction, 0, 1)
