"""CMAQ's in-line photolysis: sun, surface albedo, total ozone, cloud optics, two-stream light, rates.

Source: US EPA CMAQ, branch MPAS_CMAQ, CCTM/src/phot/inline (MIT licence, licenses/LICENSE-CMAQ-MIT.txt); tables
by tools/chem_cmaq/build_phot_tables.py, kernels in kernels/phot.cu.  Papers: Binkowski et al. 2007
(doi:10.1175/JAM2531.1), Toon et al. 1989 (doi:10.1029/JD094iD13p16287).  Word for word gfortran -O0's.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
F = np.float32
PI = F(3.14159265)
PI180 = F(PI / F(180.0))
AVO, MWAIR, RGASUNIV, GRAV = F(6.0221367e23), F(28.9628), F(8.314510), F(9.80622)
#: kg m-3 to molecules cm-3 (phot.F).
DENS_CONV = F(F(F(F(1.0e3) * AVO) / MWAIR) * F(1.0e-6))
#: 100 R / g (PHOT_MOD.F).
R_G = F(F(F(100.0) * F(F(F(1.0e3) * RGASUNIV) / MWAIR)) / GRAV)
STRAT_TEMP = F(225.0)
#: Columns a launch works on; the workspace takes 0.15 KB per column and level.
BATCH = 8192
D_SLOTS, F_SLOTS = 13, 14
NULL = np.uint64(0)


def _f(values):
    return np.asarray(values, np.float32)


@lru_cache(maxsize=None)
def _raw(name):
    return json.loads((HERE / "data" / name).read_text())


@lru_cache(maxsize=None)
def tables(folder="cracmm2"):
    """(sizes, adjust, floats, liquid and ice scalars) of the kernel, for one mechanism's rates."""
    m, o = _raw(f"phot_{folder}.json"), _raw("phot_optics.json")
    wl = _f(m["wavelength"])
    if m["wavelength"] != o["wavelength"]:
        raise ValueError(f"{folder}: cross sections and optics have different wavelengths")
    watt = [F(F(F(1.0e13) * F(F(6.62606876e-34) * F(299792458.0))) / w) for w in wl]
    rayleigh = []
    for w in wl:  # GETSRAY (Nicolet 1984)
        um = F(F(1.0e-3) * w)
        inv = F(F(1.0) / um)
        x = F(F(F(3.6772) + F(F(0.389) * um)) + F(F(0.09426) * inv)) if um <= F(0.55) else F(4.04)
        rayleigh.append(F(F(4.02e-28) * F(math.pow(float(inv), float(x)))))
    warm = _f(m["strat_temperature"])
    k = int(np.searchsorted(warm, STRAT_TEMP)) - 1
    y = F(F(STRAT_TEMP - warm[k]) / F(warm[k + 1] - warm[k]))
    strat = [F(F(row[k]) + F(F(F(row[k + 1]) - F(row[k])) * y)) for row in m["strat_o3"]]
    slope = [F(F(-5639.0) / w) for w in wl]
    mgly0 = [F(1.0) if w < F(380.41) else max(F(F(2.755e6) * F(math.exp(float(s)))), F(1.0e3)) for w, s in zip(wl, slope)]
    mglyk = [F(7.08021e-3) if w < F(380.41) else max(F(F(1.93e4) * F(math.exp(float(s)))), F(7.00590)) for w, s in zip(wl, slope)]
    liquid, ice = o["liquid"], o["ice"]
    floats = np.concatenate([np.ravel(_f(a)) for a in (
        m["temperature"], m["cross_section"], m["yield"], wl, F(1.0e7) / wl, m["solar"], watt, rayleigh, strat,
        mgly0, mglyk, *(liquid[n] for n in ("ext", "asy", "coa")), *(ice[n] for n in ("ext", "asy", "coa", "del")))])
    sizes = np.asarray([len(m["rates"]), len(m["temperature"][0]), len(wl), len(liquid["size"]), len(ice["size"]),
                        m["radical"], m["o3"], m["no2"]], np.int32)
    drop, flake = _f(liquid["size"]), _f(ice["size"])
    step, stride = F(drop[1] - drop[0]), F(flake[1] - flake[0])
    scalars = (F(drop.min() - step), F(F(1.0) / step), flake.min(), flake.max(), F(F(1.0) / stride))
    return sizes, np.asarray(m["adjust"], np.int32), floats, scalars


def surface_classes(scheme="modis", rows=None):
    """(classes, ice, ceiling) of cmaq_sky for a land-use scheme ("modis" or "usgs").

    ``rows``: categories the input has.  MODIS category 21 (lake), which CMAQ does not know, counts as water."""
    o = _raw("phot_optics.json")
    pairs = list(o[scheme])
    if scheme == "modis" and rows == 21:
        pairs.append([o["ocean"], 1.0])
    if rows is not None and rows != len(pairs):
        raise ValueError(f"land use has {rows} categories; {scheme} has {len(pairs)}")
    classes, ceiling = [], np.zeros(len(o["wavelength"]), np.float32)
    for ref, factor in pairs:
        s = o["surfaces"][ref]
        classes.append([float(ref == o["ocean"]), factor, s["season"], s["zenith"], s["snow"], *s["albedo"]])
        ceiling = np.maximum(ceiling, F(factor) * _f(s["albedo"]))
    floe = o["surfaces"][o["sea_ice"]]
    annual = _f(floe["albedo"])
    return _f(classes), np.concatenate([_f([floe["zenith"]]), annual, F(floe["snow"]) * annual]), ceiling


def _year_part(day):
    return F(F(day.timetuple().tm_yday) / F(366.0 if _leap(day.year) else 365.0))


def _leap(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def least_stratosphere(day, corrected=False):
    """Smallest share of the ozone column above the model top on a date (SEASONAL_STRAT_O3).

    The source turns 1000 Pa into 9.87 "mbar"; ``corrected`` takes 10."""
    o = _raw("phot_optics.json")["strat_minimum"]
    time, level, table = _f(o["time"]), _f(o["level"]), _f(o["fraction"])
    now = _year_part(day)
    if now < time[0]:
        early, late, t0, t1 = 11, 0, F(time[11] - F(1.0)), time[0]
    elif now > time[11]:
        early, late, t0, t1 = 11, 0, time[11], F(time[0] + F(1.0))
    else:
        early = next(i for i in range(11) if time[i] <= now <= time[i + 1])
        late, t0, t1 = early + 1, time[early], time[early + 1]
    rate, up, down = F(F(1.0) / F(t1 - t0)), F(t1 - now), F(now - t0)
    top = F(10.0) if corrected else F(F(9.86923267e-3) * F(1000.0))
    norm = F(rate / F(level[1] - level[0]))
    lower = F(level[1] - top) * (up * table[early, 0] + down * table[late, 0])
    upper = F(top - level[0]) * (up * table[early, 1] + down * table[late, 1])
    return (norm * (lower + upper)).min()


class TotalOzone:
    """CMAQ's total-ozone table (OMI_1979_to_2019.dat's layout), read once; O3TOTCOL's rule for dates."""

    def __init__(self, path):
        with open(path) as f:
            nlat, nlon = int(f.readline()[5:12]), int(f.readline()[5:12])
            f.readline()
            data = np.loadtxt(f, dtype=np.float64, usecols=range(nlon + 1), ndmin=2)
        if len(data) % nlat or len(data) < 2 * nlat:
            raise ValueError(f"{path}: {len(data)} rows of {nlat} latitudes")
        data = data.astype(np.float32).reshape(-1, nlat, nlon + 1)
        self.date, self.lat = data[:, -1, 0], data[-1, :, 1]
        self.lon = _f([F(F(-180.0) + F(F(F(360.0) / F(nlon - 1)) * F(i))) for i in range(nlon)])
        self.oz = np.concatenate([data[:, :, 2:], data[:, :, 2:3]], axis=2)

    def at(self, when, day_started=None):
        """(two maps, x1).  ``day_started``: the first call's time on that date, whose maps the source keeps."""
        def dated(t):
            days = F(366.0 if _leap(t.year) else 365.0)
            seconds = F(t.hour * 3600 + t.minute * 60 + t.second)
            part = F(F(t.timetuple().tm_yday) + F(seconds * F(1.0 / 86400.0)))
            date = F(F(t.year) + F(part * F(F(1.0) / days)))
            first, last = self.date.min(), self.date.max()
            if date >= last:
                moved = F(np.trunc(last) + F(date - np.trunc(date)))
                return F(moved - F(1.0)) if moved > last else moved
            if date <= first:
                moved = F(np.trunc(first) + F(date - np.trunc(date)))
                return F(moved + F(1.0)) if moved < first else moved
            if F(1994.899) <= date <= F(1996.557):  # no satellite
                return F(date - F(1.0)) if date <= F(1995.738) else F(date + F(1.0))
            return date
        key = dated(day_started or when)
        i = next(i for i in range(len(self.date) - 1) if self.date[i] <= key <= self.date[i + 1])
        x1 = F(F(dated(when) - self.date[i]) / F(self.date[i + 1] - self.date[i]))
        return self.oz[i:i + 2], x1


def kernel_source():
    kernels = HERE.parent / "core" / "kernels"
    return "\n".join(p.read_text() for p in (kernels / "glibc_flt64.cuh", kernels / "glibc_flt32.cuh",
                                             kernels / "glibc_trig_flt32.cuh", HERE / "kernels" / "phot.cu"))


@lru_cache(maxsize=None)
def _kernel(name):
    from .build import module
    return module("photolysis", kernel_source()).get_function(name)


@lru_cache(maxsize=None)
def _device_tables(folder):
    import cupy as cp
    sizes, adjust, floats, scalars = tables(folder)
    return cp.asarray(sizes), cp.asarray(adjust), cp.asarray(floats), scalars


def _launch(name, columns, args):
    _kernel(name)((-(-columns // 64),), (64,), args)


def _hours(start, middle, corrected):
    """Hour since the start day's 0 UTC, as UPDATE_SUN and as GET_ALBEDO round it.

    The source drops the start time's minutes; ``corrected`` keeps them and wraps the day."""
    if corrected:
        hour = F(middle.hour + middle.minute / 60.0 + (middle.second + middle.microsecond * 1.0e-6) / 3600.0)
        return hour, hour
    base, seconds = F(start.hour), F(int((middle - start).total_seconds()))
    return F(base + F(seconds * F(F(1.0) / F(3600.0)))), F(base + F(seconds / F(3600.0)))


def sky(*, start, now, seconds, lat, lon, landuse, snow, seaice, skin=None, scheme="modis", corrected=True):
    """Sun and surface for the step of ``seconds`` from ``now``: dict of coszen, albedo, water, seaice, day, year.

    ``landuse``: int32 category (1-based) per column or float32 (category, column) fractions.  ``seaice=None``
    freezes water colder than 271.36 K, which needs ``skin``."""
    import cupy as cp
    ncol = lat.shape[0]
    middle = now + timedelta(seconds=int(seconds) // 2)
    whole = landuse.dtype == np.int32
    classes, ice, ceiling = surface_classes(scheme, None if whole else landuse.shape[0])
    if whole and scheme == "modis":
        classes, ice, ceiling = surface_classes(scheme, 21)
    if seaice is None and skin is None:
        raise ValueError("without a sea-ice field CMAQ's albedo needs the skin temperature")
    nwl = len(ceiling)
    out = {"coszen": cp.empty(ncol, np.float32), "albedo": cp.empty((nwl, ncol), np.float32),
           "water": cp.empty(ncol, np.float32), "seaice": cp.empty(ncol, np.float32)}
    hour, albedo_hour = _hours(start, middle, corrected)
    leap = start.year % 4 == 0
    _launch("cmaq_sky", ncol, (
        lat, lon, landuse if whole else NULL, NULL if whole else landuse, snow, NULL if seaice is None else seaice,
        NULL if skin is None else skin, cp.asarray(classes), cp.asarray(ice), cp.asarray(ceiling), np.int32(len(classes)),
        np.int32(nwl), np.int32(ncol), F(now.year), F(now.timetuple().tm_yday), hour,
        F(middle.timetuple().tm_yday), albedo_hour, F(F(F(2.0) * PI) / F(366.0 if leap else 365.0)),
        out["coszen"], out["albedo"], out["water"], out["seaice"]))
    return {**out, "snow": snow, "year": F(now.year), "day": F(now.timetuple().tm_yday)}


def total_ozone(source, when, lat, lon, day_started=None):
    """Column ozone, DU: ``source`` is a number or a TotalOzone."""
    import cupy as cp
    ncol = lat.shape[0]
    if not isinstance(source, TotalOzone):
        return cp.full(ncol, F(source), np.float32)
    maps, x1 = source.at(when, day_started)
    column = cp.empty(ncol, np.float32)
    _launch("cmaq_total_ozone", ncol, (
        lat, lon, cp.asarray(source.lat), cp.asarray(source.lon), cp.asarray(np.ascontiguousarray(maps)),
        np.int32(len(source.lat)), np.int32(len(source.lon)), np.int32(ncol), x1, column))
    return column


SUBGRID = ("fraction", "cloud", "qc", "qi", "qr", "qg")


def rates(folder, light, *, now, height, column_ozone, temperature, density, zmid, ztop, ozone, no2, cloud,
          qc, qi, qr, qs, qg, aerosol=None, subgrid=None, corrected=True, lowest_layer=None,
          batch=BATCH):
    """(rates per minute [rate, level, column], light at the ground [wavelength, column], W m-2).

    ``light``: sky()'s dict.  Heights in m above ground, ``ozone`` and ``no2`` in ppm, water in kg/kg, ``aerosol``
    (3, wavelength, level, column) of extinction and scattering (1/m) and asymmetry factor.  ``subgrid``: convective
    cloud, SUBGRID's fields.  ``corrected=False`` is the source's reading of the cloud tables (phot.cu, cq_ice_class).
    ``lowest_layer``: the lowest layer dims the light too (default: as ``corrected``); the source leaves it out."""
    import cupy as cp
    sizes, adjust, floats, optics = _device_tables(folder)
    nj, nwl = (int(v) for v in tables(folder)[0][[0, 2]])
    shape = temperature.shape
    nlay, ncol = shape
    fields = dict(density=density, zmid=zmid, ztop=ztop, ozone=ozone, no2=no2, cloud=cloud, qc=qc, qi=qi, qr=qr, qs=qs, qg=qg)
    if subgrid is not None:
        fields.update({"subgrid " + k: subgrid[k] for k in SUBGRID[1:]})
    wanted = [("temperature", temperature, shape), *((k, a, shape) for k, a in fields.items()),
              ("height", height, (ncol,)), ("column_ozone", column_ozone, (ncol,))]
    if aerosol is not None:
        wanted.append(("aerosol", aerosol, (3, nwl, *shape)))
    if subgrid is not None:
        wanted.append(("subgrid fraction", subgrid["fraction"], (ncol,)))
    for label, a, want in wanted:
        if a.shape != want or a.dtype != np.float32 or not a.flags.c_contiguous:
            raise ValueError(f"{label} must be a contiguous float32 array of shape {want}")
    scalars = cp.asarray(_f([*optics, least_stratosphere(now, corrected), F(math.cos(F(F(85.0) * PI180))), DENS_CONV, R_G,
                             light["year"], light["day"]]))
    batch = min(int(batch), ncol)
    work = cp.empty(batch * D_SLOTS * (nlay + 1), cp.float64)
    profile = cp.empty(batch * F_SLOTS * (nlay + 1), cp.float32)
    out, ground = cp.empty((nj, *shape), np.float32), cp.empty((nwl, ncol), np.float32)
    part = cp.empty((nj, *shape), np.float32) if subgrid is not None else NULL
    for first in range(0, ncol, batch):
        count = min(batch, ncol - first)
        _launch("cmaq_photolysis", count, (
            sizes, adjust, floats, scalars, light["coszen"], light["albedo"], light["water"], light["seaice"],
            light["snow"], height, column_ozone, temperature, *(fields[k] for k in (
                "density", "zmid", "ztop", "ozone", "no2", "cloud", "qc", "qi", "qr", "qs", "qg")),
            NULL if aerosol is None else aerosol, *(subgrid[k] if subgrid is not None else NULL for k in SUBGRID),
            np.int32(nlay), np.int32(ncol), np.int32(first), np.int32(count), np.int32(batch),
            np.int32(bool(corrected)), np.int32(bool(corrected if lowest_layer is None else lowest_layer)), work, profile, out, part, ground))
    return out, ground
