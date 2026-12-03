"""Sector temporal profiles for annual anthropogenic inventories.

An annual inventory (``edgar-v81``: EDGAR v8.1's 2022 annual-mean flux
densities, :mod:`woof.chem_inventory_frames`) is constant in time.  Real
emissions are not: power plants follow demand, traffic has rush hours and
quiet Sundays, residential heating peaks in winter evenings.  This module
scales an annual-mean frame by a factor that varies with the month, the day
of the week and the hour of the LOCAL day, and averages to exactly 1 over a
local calendar year, so the inventory's annual total is kept.

The table (``woof/data/chem/temporal/edgar-temporal.v1.json``, written by
``tools/chem_temporal/make_edgar_temporal_profiles.py`` from published data
only) holds:

* ten sector groups (power, industry, road, other transport, residential,
  solvents, manure, agricultural soils, agricultural waste burning, waste),
  each with a monthly, a day-of-week and a per-weekday hourly profile in
  three latitude bands (north of 23.44 N, the tropics, south of 23.44 S).
  They are the emission-weighted means of the per-country EDGAR temporal
  profiles (Crippa et al. 2020, Sci. Data 7, 121) of the countries in the
  band;
* per inventory field (bc, oc, so2, co, nox, nh3, nmvoc, pm25, pm10) and
  band, each sector group's share of the band's 2022 emissions (EDGAR v8.1
  national totals).

EDGAR's TOTALS grids are not sector-resolved, so a field's factor is the
share-weighted composite over the sector groups,

    f(t) = sum_g share[field, band, g] * M_g(month) * W_g(weekday) * H_g(weekday, hour),

with the band of the point's latitude.  The shares are the band's, not the
grid cell's: a cell dominated by one power plant gets the band's mix of
sectors (docs/public/SMOKE-AND-AIR-QUALITY.md lists what else this misses).

Local time.  ``"edgar"`` (the default) takes each point's local time as UTC
plus its nominal time zone, ``round(lon / 15)`` whole hours: every point's
hour changes on the UTC hour, so a run rebuilds its frames once an hour.
``"edgar_solar"`` takes local mean solar time, UTC + lon / 15 hours exactly,
evaluated at the start of each UTC minute.  Neither models countries' civil
time zones or daylight saving time.

Exactness of the annual total.  For calendar month m of year y the monthly
factor is ``frac_m * days(y) / days(m, y)``; the weekday factor is divided by
its mean over the days of that month; each weekday's hourly profile has
mean 1.  So every local calendar month carries exactly ``frac_m`` of the
year, and the factor's mean over a local calendar year is 1 (to round-off),
leap years included.  Profiles are normalised at load, so the table's
6-digit rounding does not leak into the total.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

__all__ = ["TEMPORAL_ROOT", "PROFILE_CHOICES", "DEFAULT_PROFILES",
           "TemporalProfileError", "load_table", "TemporalProfiles"]

TEMPORAL_ROOT = Path(__file__).resolve().parent / "data" / "chem" / "temporal"

#: ``inventory_temporal_profiles`` values: the EDGAR sector profiles in
#: nominal-zone local time, the same in local mean solar time, or none (the
#: annual mean, constant in time).
PROFILE_CHOICES = ("edgar", "edgar_solar", "none")
DEFAULT_PROFILES = "edgar"

_TABLES = {"edgar": "edgar-temporal.v1.json", "edgar_solar": "edgar-temporal.v1.json"}
_LOCAL_TIME = {"edgar": "nominal_zone_utc_plus_round_lon_over_15_h",
               "edgar_solar": "mean_solar_utc_plus_lon_over_15_h"}
_BANDS = ("nh", "tropics", "sh")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class TemporalProfileError(ValueError):
    """A temporal profile cannot be applied; the message names why."""


_TABLE_CACHE: dict[str, tuple[dict, str]] = {}


def load_table(file_name: str = "edgar-temporal.v1.json") -> tuple[dict, str]:
    """``(document, sha256)`` of ``temporal/<file_name>``, checked."""
    cached = _TABLE_CACHE.get(file_name)
    if cached is not None:
        return cached
    path = TEMPORAL_ROOT / file_name
    raw = path.read_bytes()
    document = json.loads(raw.decode("utf-8"))
    if document.get("schema") != "woof.chem.temporal_profiles.v1":
        raise TemporalProfileError(f"temporal/{file_name}: unknown schema "
                                   f"{document.get('schema')!r}")
    sectors = document["sectors"]
    for name, sector in sectors.items():
        for band in _BANDS:
            profile = sector["profiles"][band]
            shapes = {"monthly": (12,), "weekly": (7,), "hourly": (7, 24)}
            for key, shape in shapes.items():
                values = np.asarray(profile[key], dtype=np.float64)
                if values.shape != shape or not np.all(np.isfinite(values)) \
                        or np.any(values < 0.0) or not np.all(
                            values.reshape(-1, shape[-1]).sum(axis=-1) > 0.0):
                    raise TemporalProfileError(
                        f"temporal/{file_name}: {name}/{band}/{key} must be "
                        f"{shape} finite, non-negative, with positive sums")
    for field, bands in document["shares"].items():
        for band in _BANDS:
            shares = bands[band]
            if set(shares) != set(sectors) or any(
                    not (v >= 0.0) for v in shares.values()) \
                    or sum(shares.values()) <= 0.0:
                raise TemporalProfileError(
                    f"temporal/{file_name}: shares of {field}/{band} must "
                    f"cover {sorted(sectors)} with non-negative values")
    cached = _TABLE_CACHE[file_name] = (document, hashlib.sha256(raw).hexdigest())
    return cached


def _utc_seconds(valid_time: datetime) -> float:
    if valid_time.tzinfo is None:
        valid_time = valid_time.replace(tzinfo=timezone.utc)
    return (valid_time - _EPOCH).total_seconds()


class TemporalProfiles:
    """The temporal factors of one set of points (degrees, any equal shapes,
    flattened).  ``choice`` is one of :data:`PROFILE_CHOICES`; ``"none"``
    gives no factor (:meth:`active` is False)."""

    def __init__(self, choice: str, latitude, longitude):
        if choice not in PROFILE_CHOICES:
            raise TemporalProfileError(
                f"inventory_temporal_profiles must be one of {PROFILE_CHOICES}, "
                f"got {choice!r}")
        self.choice = choice
        if choice == "none":
            return
        lat = np.asarray(latitude, dtype=np.float64).reshape(-1)
        lon = np.asarray(longitude, dtype=np.float64).reshape(-1)
        document, self.sha256 = load_table(_TABLES[choice])
        self.table = f"woof/data/chem/temporal/{_TABLES[choice]}"
        self.sectors = tuple(document["sectors"])
        tropic = float(document["bands"]["nh"]["lat_min"])
        self._band = np.where(lat >= tropic, 0, np.where(lat <= -tropic, 2, 1))
        wrapped = np.mod(lon + 180.0, 360.0) - 180.0
        hours = wrapped / 15.0
        if choice == "edgar":
            # np.round would send -7.5 to -8 and 7.5 to 8 (half to even
            # elsewhere); floor(x + 0.5) is one rule everywhere.
            hours = np.floor(hours + 0.5)
        self._offset_s = hours * 3600.0
        profile = [[document["sectors"][g]["profiles"][b] for b in _BANDS]
                   for g in self.sectors]
        monthly = np.array([[p["monthly"] for p in row] for row in profile])
        weekly = np.array([[p["weekly"] for p in row] for row in profile])
        hourly = np.array([[p["hourly"] for p in row] for row in profile])
        # (G, B, 12) fractions; (G, B, 7) mean 1; (G, B, 7, 24) mean 1 per day.
        self._monthly = monthly / monthly.sum(axis=-1, keepdims=True)
        self._weekly = 7.0 * weekly / weekly.sum(axis=-1, keepdims=True)
        self._hourly = 24.0 * hourly / hourly.sum(axis=-1, keepdims=True)
        self._shares = {}
        for field, bands in document["shares"].items():
            share = np.array([[bands[b][g] for b in _BANDS] for g in self.sectors])
            self._shares[field] = share / share.sum(axis=0, keepdims=True)
        self._cache: dict[str, tuple[int, np.ndarray]] = {}

    @property
    def active(self) -> bool:
        return self.choice != "none"

    def serves(self, field: str) -> bool:
        """Does ``field`` have sector shares (else it stays constant)?"""
        return self.active and field in self._shares

    def time_key(self, valid_time: datetime | None) -> int | None:
        """The UTC hour (nominal zones) or minute (solar time) the factors
        at ``valid_time`` are evaluated at; equal keys, equal factors."""
        if not self.active or valid_time is None:
            return None
        step = 3600 if self.choice == "edgar" else 60
        return int(np.floor(_utc_seconds(valid_time) / step)) * step

    def factor(self, field: str, valid_time: datetime) -> np.ndarray:
        """The flattened float64 factor of ``field`` at ``valid_time``
        (evaluated at :meth:`time_key`); 1 for a field without shares."""
        key = self.time_key(valid_time)
        if key is None:
            raise TemporalProfileError("no temporal factor without a profile "
                                       "and a valid time")
        cached = self._cache.get(field)
        if cached is not None and cached[0] == key:
            return cached[1]
        if field not in self._shares:
            values = np.ones(self._band.shape, dtype=np.float64)
        else:
            values = self.factor_at_seconds(field, float(key))
        values.setflags(write=False)
        self._cache[field] = (key, values)
        return values

    def factor_at_seconds(self, field: str, utc_seconds) -> np.ndarray:
        """The factor of ``field`` at UTC ``utc_seconds`` since 1970 (a
        scalar, or an array broadcasting against the points)."""
        local = np.asarray(utc_seconds, dtype=np.float64) + self._offset_s
        day = np.floor(local / 86400.0).astype(np.int64)
        hour = np.clip(((local - day * 86400.0) // 3600.0).astype(np.int64), 0, 23)
        weekday = (day + 3) % 7          # 1970-01-01 was a Thursday; Monday = 0
        months = day.astype("datetime64[D]").astype("datetime64[M]")
        month_index = months.astype(np.int64)
        month = month_index % 12
        year_start = months.astype("datetime64[Y]")
        days_in_year = ((year_start + np.timedelta64(1, "Y")).astype("datetime64[D]")
                        - year_start.astype("datetime64[D]")).astype(np.int64)
        days_in_month = ((months + np.timedelta64(1, "M")).astype("datetime64[D]")
                         - months.astype("datetime64[D]")).astype(np.int64)
        # The weekday factor's mean over each (year, month) present.
        unique, inverse = np.unique(month_index, return_inverse=True)
        week_mean = np.empty(self._weekly.shape[:2] + (unique.size,))
        for k, index in enumerate(unique):
            first = np.datetime64(int(index), "M").astype("datetime64[D]")
            ndays = int((np.datetime64(int(index) + 1, "M").astype("datetime64[D]")
                         - first).astype(np.int64))
            first_weekday = (int(first.astype(np.int64)) + 3) % 7
            count = np.bincount((first_weekday + np.arange(ndays)) % 7, minlength=7)
            week_mean[..., k] = self._weekly @ count / ndays
        band = np.broadcast_to(self._band, local.shape)
        inverse = inverse.reshape(local.shape)
        monthly = (self._monthly[:, band, month] * days_in_year / days_in_month)
        weekly = self._weekly[:, band, weekday] / week_mean[:, band, inverse]
        hourly = self._hourly[:, band, weekday, hour]
        share = self._shares[field][:, band]
        return np.sum(share * monthly * weekly * hourly, axis=0)

    def receipt(self, valid_time: datetime | None = None) -> dict | str:
        """What a forecast receipt records about the profiles in force."""
        if not self.active:
            return "annual_mean_constant"
        key = self.time_key(valid_time)
        return {
            "profiles": self.choice,
            "table": self.table,
            "table_sha256": self.sha256,
            "local_time": _LOCAL_TIME[self.choice],
            "civil_time_zones_and_dst": "not modelled",
            "sector_handling": ("composite of sector profiles weighted by "
                                "each field's latitude-band sector shares"),
            "evaluated_at": (None if key is None else
                             datetime.fromtimestamp(key, timezone.utc).isoformat()),
        }
