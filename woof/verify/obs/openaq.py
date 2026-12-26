"""OpenAQ archive observations for air-quality verification (opt-in).

Reads the anonymous OpenAQ S3 archive (``openaq-data-archive``, ``records/
csv.gz``), averages to hourly means, converts to the seam's air-quality
units, pairs the means with a model's lowest level and scores them.

Layout, confirmed against the live bucket::

    records/csv.gz/locationid=<id>/year=<yyyy>/month=<mm>/
        location-<id>-<yyyymmdd>.csv.gz

with the header ``location_id, sensors_id, location, datetime, lat, lon,
parameter, units, value``.  The archive has no quality-flag column, so the
only screens here are ours: empty, non-finite, negative and out-of-range
values are dropped and counted.  The day in the file name is the location's
*local* date, so the reader fetches one day either side of the window and
filters on the UTC timestamps.

Location discovery: the OpenAQ v3 API answers 401 without a key, so nothing
here calls it.  Callers pass location ids, optionally narrowed by a bbox
over a user-kept index (``id,lat,lon`` CSV) in the cache directory.

Nothing here downloads unless :func:`fetch_locations` is called.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from woof.obs.aq_table import VARIABLE_TABLE
from woof.verify.obs.stations import (
    AQ_GROSS_RANGE, BILINEAR, INTERPOLATIONS, StationPosition, sample_field,
)

BASE_URL = "https://openaq-data-archive.s3.amazonaws.com/"
CACHE_ENV = "WOOF_OPENAQ_CACHE"
NETWORK_ENV = "WOOF_OPENAQ_NETWORK"

#: OpenAQ parameter -> seam variable.  Seam units: ug m-3 for PM, ppb for
#: o3/no2/so2, ppm for co (``woof.obs.aq_table``).
SEAM_VARIABLE: Mapping[str, str] = {
    "pm25": "pm25_mass_concentration",
    "pm10": "pm10_mass_concentration",
    "o3": "ozone_mole_fraction",
    "no2": "no2_mole_fraction",
    "so2": "so2_mole_fraction",
    "co": "co_mole_fraction",
}
PARAMETERS = tuple(SEAM_VARIABLE)

#: Canonical unit per parameter (the seam unit, spelled as OpenAQ does).
CANONICAL_UNIT: Mapping[str, str] = {
    "pm25": "ug/m3", "pm10": "ug/m3", "o3": "ppb", "no2": "ppb",
    "so2": "ppb", "co": "ppm",
}

#: wrfout field at the lowest level and its factor into the canonical unit.
#: WRF-Chem stores gases in ppmv, so o3/no2/so2 scale by 1000 into ppb.
WRFOUT_FIELDS: Mapping[str, tuple[str, float]] = {
    "pm25": ("PM2_5_DRY", 1.0), "pm10": ("PM10", 1.0),
    "o3": ("o3", 1000.0), "no2": ("no2", 1000.0),
    "so2": ("so2", 1000.0), "co": ("co", 1.0),
}

#: Molar mass, g mol-1, for ug m-3 <-> mole fraction.
MOLAR_MASS: Mapping[str, float] = {
    "o3": 47.9982, "no2": 46.0055, "so2": 64.066, "co": 28.010}
GAS_CONSTANT = 8.314462618
#: Reference ambient state when no model T and p are supplied.
STANDARD_TEMPERATURE_K = 298.15
STANDARD_PRESSURE_PA = 101325.0

#: 24 h exceedance thresholds in canonical units.  WHO 2021 24 h guidelines
#: for PM; gases have none unless the caller sets one.
DEFAULT_THRESHOLDS: Mapping[str, float] = {"pm25": 15.0, "pm10": 45.0}
#: Fewest valid paired hours for a 24 h mean to count.
MIN_DAY_HOURS = 18

_UG_M3 = {"ug/m3", "µg/m³", "μg/m³", "ug/m³", "µg/m3", "μg/m3"}
_PPM = {"ppm"}
_PPB = {"ppb"}


class UnknownUnitError(ValueError):
    """A unit string this module does not convert."""


def archive_key(location_id: int | str, day: date) -> str:
    """S3 key of one location-day file."""
    lid = int(location_id)
    return (f"records/csv.gz/locationid={lid}/year={day:%Y}/month={day:%m}/"
            f"location-{lid}-{day:%Y%m%d}.csv.gz")


def cache_dir() -> Path:
    """Cache root: ``$WOOF_OPENAQ_CACHE`` or ``~/.cache/woof/openaq``."""
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "woof" / "openaq"


def http_fetch(key: str, *, timeout: float = 60.0) -> bytes | None:
    """Anonymous GET of one archive object; ``None`` on 404 (no such day)."""
    try:
        with urllib.request.urlopen(BASE_URL + key, timeout=timeout) as reply:
            return reply.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 404):
            return None
        raise


def _fetch_cached(key: str, fetcher: Callable[[str], bytes | None],
                  root: Path, *, remember_missing: bool) -> bytes | None:
    path = root / key
    marker = path.with_name(path.name + ".missing")
    if path.is_file():
        return path.read_bytes()
    if marker.is_file():
        return None
    payload = fetcher(key)
    if payload is None:
        if remember_missing:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(payload)
    tmp.replace(path)
    return payload


def convert_units(value: float, parameter: str, unit: str, *,
                  temperature_k: float = STANDARD_TEMPERATURE_K,
                  pressure_pa: float = STANDARD_PRESSURE_PA) -> float:
    """``value`` in ``unit`` into the parameter's canonical unit.

    PM must already be ug m-3.  Gases accept ppm, ppb and ug m-3; the last
    uses ``ppb = ug m-3 / M * R T / p * 1e3`` at the given T and p.  Any
    other unit is refused by name.
    """
    if parameter not in CANONICAL_UNIT:
        raise ValueError(f"unknown OpenAQ parameter {parameter!r}; "
                         f"expected one of {PARAMETERS}")
    u = unit.strip().lower()
    canonical = CANONICAL_UNIT[parameter]
    if parameter in ("pm25", "pm10"):
        if u in _UG_M3:
            return float(value)
        raise UnknownUnitError(
            f"unit {unit!r} for {parameter} is not ug/m3; refusing it")
    ppb = None
    if u in _PPB:
        ppb = float(value)
    elif u in _PPM:
        ppb = float(value) * 1000.0
    elif u in _UG_M3:
        if not (temperature_k > 0 and pressure_pa > 0):
            raise ValueError("temperature and pressure must be positive")
        ppb = (float(value) / MOLAR_MASS[parameter] * GAS_CONSTANT
               * temperature_k / pressure_pa * 1e3)
    else:
        raise UnknownUnitError(
            f"unit {unit!r} for {parameter} is not ppm, ppb or ug/m3; "
            f"refusing it")
    return ppb / 1000.0 if canonical == "ppm" else ppb


def _in_range(parameter: str, value: float) -> bool:
    row = VARIABLE_TABLE[SEAM_VARIABLE[parameter]]
    low, high = row[1], row[2]
    if parameter in ("pm25", "pm10"):
        low, high = AQ_GROSS_RANGE[SEAM_VARIABLE[parameter]]
    return low <= value <= high


def _parse_time(text: str) -> datetime:
    parsed = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed
    return parsed.astimezone(timezone.utc).replace(tzinfo=None)


@dataclass(frozen=True)
class HourlySeries:
    """Hourly means of one parameter at one location, canonical unit, UTC.

    ``times`` are the hour labels (see :func:`read_hourly`).
    """

    location_id: str
    parameter: str
    latitude: float
    longitude: float
    times: tuple[datetime, ...]
    values: tuple[float, ...]
    unit: str = ""


@dataclass
class ReadReport:
    """Counts of everything the reader saw and dropped."""

    files: int = 0
    missing_days: int = 0
    rows: int = 0
    dropped_unparsed: int = 0
    dropped_negative: int = 0
    dropped_out_of_range: int = 0
    dropped_other_parameter: int = 0
    dropped_outside_window: int = 0
    units_seen: dict = field(default_factory=dict)


def parse_day_file(payload: bytes) -> list[dict[str, str]]:
    """Rows of one gzipped day file, as dicts keyed by the header."""
    text = gzip.decompress(payload).decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def read_hourly(
        location_ids: Iterable[int | str], start: datetime, end: datetime, *,
        parameters: Sequence[str] = ("pm25",),
        label: str = "ending",
        fetcher: Callable[[str], bytes | None] | None = None,
        cache: str | Path | None = None,
        ambient: Callable[[str, datetime], tuple[float, float]] | None = None,
        report: ReadReport | None = None,
        ) -> list[HourlySeries]:
    """Hourly means for ``location_ids`` over ``[start, end]`` (naive UTC).

    Values that are empty, non-finite, negative or outside the seam range
    are dropped and counted in ``report``.  Units convert before averaging;
    ``ambient(location_id, hour) -> (T_k, p_pa)`` supplies the model state
    for ug m-3 -> ppb, else 25 C and 1013.25 hPa.

    Label convention: ``"ending"`` (default) labels a reading at time ``t``
    with ``ceil(t)`` to the hour, so a reading in ``(H-1h, H]`` belongs to
    ``H`` and matches a model valid time ``H``; OpenAQ hourly records are
    stamped at the end of the averaging hour.  ``"beginning"`` uses
    ``floor(t)``.  Hours outside ``[start, end]`` are dropped.
    """
    if label not in ("ending", "beginning"):
        raise ValueError("label must be 'ending' or 'beginning'")
    for name in parameters:
        if name not in SEAM_VARIABLE:
            raise ValueError(f"unknown OpenAQ parameter {name!r}; "
                             f"expected one of {PARAMETERS}")
    wanted = set(parameters)
    fetch = fetcher or http_fetch
    root = Path(cache) if cache is not None else cache_dir()
    report = report if report is not None else ReadReport()
    today = datetime.now(timezone.utc).date()
    sums: dict[tuple[str, str, datetime], list[float]] = {}
    where: dict[tuple[str, str], tuple[float, float]] = {}
    first = start.date() - timedelta(days=1)
    last = end.date() + timedelta(days=1)
    for lid in dict.fromkeys(str(int(x)) for x in location_ids):
        day = first
        while day <= last:
            key = archive_key(lid, day)
            payload = _fetch_cached(
                key, fetch, root,
                remember_missing=day < today - timedelta(days=3))
            day += timedelta(days=1)
            if payload is None:
                report.missing_days += 1
                continue
            report.files += 1
            for row in parse_day_file(payload):
                report.rows += 1
                parameter = row.get("parameter", "").strip().lower()
                if parameter not in wanted:
                    report.dropped_other_parameter += 1
                    continue
                try:
                    value = float(row["value"])
                    stamp = _parse_time(row["datetime"])
                    lat, lon = float(row["lat"]), float(row["lon"])
                except (KeyError, ValueError):
                    report.dropped_unparsed += 1
                    continue
                if not math.isfinite(value) or not (
                        math.isfinite(lat) and math.isfinite(lon)):
                    report.dropped_unparsed += 1
                    continue
                if value < 0.0:
                    report.dropped_negative += 1
                    continue
                unit = row.get("units", "")
                report.units_seen[(parameter, unit)] = (
                    report.units_seen.get((parameter, unit), 0) + 1)
                hour = stamp.replace(minute=0, second=0, microsecond=0)
                if label == "ending" and stamp != hour:
                    hour += timedelta(hours=1)
                if not start <= hour <= end:
                    report.dropped_outside_window += 1
                    continue
                t_k, p_pa = (ambient(lid, hour) if ambient is not None
                             else (STANDARD_TEMPERATURE_K,
                                   STANDARD_PRESSURE_PA))
                converted = convert_units(
                    value, parameter, unit, temperature_k=t_k,
                    pressure_pa=p_pa)
                if not _in_range(parameter, converted):
                    report.dropped_out_of_range += 1
                    continue
                sums.setdefault((lid, parameter, hour), []).append(converted)
                where[(lid, parameter)] = (lat, lon)
    series: dict[tuple[str, str], list[tuple[datetime, float]]] = {}
    for (lid, parameter, hour), values in sums.items():
        series.setdefault((lid, parameter), []).append(
            (hour, float(np.mean(values))))
    out = []
    for (lid, parameter), items in sorted(series.items()):
        items.sort()
        lat, lon = where[(lid, parameter)]
        out.append(HourlySeries(
            lid, parameter, lat, lon, tuple(t for t, _ in items),
            tuple(v for _, v in items), CANONICAL_UNIT[parameter]))
    return out


# --- location discovery -----------------------------------------------------

def locations_index_path() -> Path:
    return cache_dir() / "locations.csv"


def select_locations(
        bbox: tuple[float, float, float, float] | None = None, *,
        ids: Iterable[int | str] | None = None,
        index: str | Path | None = None) -> list[str]:
    """Location ids, from explicit ``ids`` and/or a bbox over the index.

    ``bbox`` is ``(south, west, north, east)`` degrees.  The index is a CSV
    with columns ``id,lat,lon`` the user keeps in the cache directory
    (default ``locations.csv``); it is never shipped.  With neither argument
    nothing is selected, and the call refuses.
    """
    chosen = [str(int(x)) for x in (ids or ())]
    if bbox is not None:
        south, west, north, east = bbox
        path = Path(index) if index is not None else locations_index_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"bbox discovery needs a locations index CSV (id,lat,lon) "
                f"at {path}; OpenAQ's v3 API needs a key, so there is no "
                f"built-in listing")
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                lat, lon = float(row["lat"]), float(row["lon"])
                inside_lon = (west <= lon <= east if west <= east
                              else lon >= west or lon <= east)
                if south <= lat <= north and inside_lon:
                    chosen.append(str(int(row["id"])))
    if not chosen:
        raise ValueError("no locations selected: pass ids and/or a bbox")
    return list(dict.fromkeys(chosen))


# --- matching and scoring ---------------------------------------------------

@dataclass(frozen=True)
class Pair:
    location_id: str
    parameter: str
    time: datetime
    observed: float
    modelled: float


def read_model_lowest_level(path: str | Path, parameter: str) -> np.ndarray:
    """Lowest-level (k = 0) wrfout field in the canonical unit."""
    from woof.verify import field_metrics

    name, factor = WRFOUT_FIELDS[parameter]
    field_3d = field_metrics.read_frame_field(path, name)
    return (field_3d[0] if field_3d.ndim == 3 else field_3d) * factor


def match_to_model(
        series: Iterable[HourlySeries],
        model_field: Callable[[str, datetime], np.ndarray | None],
        locate: Callable[[float, float], tuple[float, float]], *,
        method: str = BILINEAR) -> list[Pair]:
    """Pair observations with the model at the same hour.

    ``model_field(parameter, hour)`` returns the 2-D lowest-level field in
    canonical units (or ``None`` if the run has no frame at that hour);
    ``locate(lat, lon)`` returns fractional grid ``(x, y)``, from the
    science core's projection.  Points outside the grid are skipped.
    ``method`` is ``"nearest"`` or ``"bilinear"``.
    """
    if method not in INTERPOLATIONS:
        raise ValueError(f"unknown interpolation {method!r}; "
                         f"expected {INTERPOLATIONS}")
    pairs: list[Pair] = []
    cache: dict[tuple[str, datetime], np.ndarray | None] = {}
    for item in series:
        x, y = locate(item.latitude, item.longitude)
        position = StationPosition(item.location_id, x, y)
        for hour, value in zip(item.times, item.values):
            key = (item.parameter, hour)
            if key not in cache:
                cache[key] = model_field(item.parameter, hour)
            grid = cache[key]
            if grid is None:
                continue
            ny, nx = grid.shape
            if not (0.0 <= x <= nx - 1 and 0.0 <= y <= ny - 1):
                break
            pairs.append(Pair(item.location_id, item.parameter, hour, value,
                              sample_field(grid, position, method=method)))
    return pairs


@dataclass(frozen=True)
class Exceedance:
    threshold: float
    hits: int
    misses: int
    false_alarms: int
    correct_negatives: int
    #: P(model exceeds | obs exceeds); NaN with no observed exceedance.
    hit_rate: float
    #: false_alarms / (hits + false_alarms); NaN with no forecast exceedance.
    false_alarm_ratio: float


@dataclass(frozen=True)
class ParameterScore:
    parameter: str
    unit: str
    n: int
    station_count: int
    bias: float
    mae: float
    rmse: float
    correlation: float
    exceedance: Exceedance | None

    def record(self) -> dict[str, object]:
        out = {k: getattr(self, k) for k in (
            "parameter", "unit", "n", "station_count", "bias", "mae", "rmse",
            "correlation")}
        out["exceedance"] = (None if self.exceedance is None
                             else dict(vars(self.exceedance)))
        return out


def _daily_means(pairs: Sequence[Pair], label: str = "ending"
                 ) -> list[tuple[float, float]]:
    if label not in ("ending", "beginning"):
        raise ValueError("label must be 'ending' or 'beginning'")
    days: dict[tuple[str, date], list[Pair]] = {}
    for pair in pairs:
        # UTC day of the hour: under the hour-ending label a label at 00:00
        # is the previous day's last hour; under hour-beginning it is the
        # day's first.
        stamp = pair.time - timedelta(hours=1 if label == "ending" else 0)
        days.setdefault((pair.location_id, stamp.date()), []).append(pair)
    return [(float(np.mean([p.observed for p in group])),
             float(np.mean([p.modelled for p in group])))
            for group in days.values() if len(group) >= MIN_DAY_HOURS]


def exceedance(pairs: Sequence[Pair], threshold: float, *,
               label: str = "ending") -> Exceedance:
    """Contingency of 24 h means against ``threshold`` (UTC days).

    A (location, day) counts only with at least :data:`MIN_DAY_HOURS` paired
    hours.  Exceeding means strictly above the threshold.  ``label`` is the
    hour-label convention the series were read with (:func:`read_hourly`).
    """
    hits = misses = false_alarms = negatives = 0
    for observed, modelled in _daily_means(pairs, label):
        o, m = observed > threshold, modelled > threshold
        hits += o and m
        misses += o and not m
        false_alarms += m and not o
        negatives += not o and not m
    nan = float("nan")
    return Exceedance(
        threshold, hits, misses, false_alarms, negatives,
        hits / (hits + misses) if hits + misses else nan,
        false_alarms / (hits + false_alarms) if hits + false_alarms else nan)


def score_pairs(pairs: Iterable[Pair], *,
                thresholds: Mapping[str, float] | None = None,
                label: str = "ending") -> dict[str, ParameterScore]:
    """Bias (model - obs), MAE, RMSE, Pearson r and 24 h exceedance.

    ``thresholds`` maps parameter -> canonical-unit threshold and replaces
    :data:`DEFAULT_THRESHOLDS` entirely when given.  Parameters without a
    threshold report ``exceedance=None``.  ``label`` must be the one the
    series were read with, so the 24 h days are the right UTC days.
    """
    limits = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    by_parameter: dict[str, list[Pair]] = {}
    for pair in pairs:
        by_parameter.setdefault(pair.parameter, []).append(pair)
    scores = {}
    for parameter, group in sorted(by_parameter.items()):
        obs = np.array([p.observed for p in group])
        mod = np.array([p.modelled for p in group])
        resid = mod - obs
        if len(group) > 1 and obs.std() > 0 and mod.std() > 0:
            corr = float(np.corrcoef(obs, mod)[0, 1])
        else:
            corr = float("nan")
        scores[parameter] = ParameterScore(
            parameter, CANONICAL_UNIT[parameter], len(group),
            len({p.location_id for p in group}), float(resid.mean()),
            float(np.abs(resid).mean()), float(np.sqrt((resid ** 2).mean())),
            corr,
            exceedance(group, limits[parameter], label=label)
            if parameter in limits
            else None)
    return scores


__all__ = [
    "BASE_URL", "CACHE_ENV", "CANONICAL_UNIT", "DEFAULT_THRESHOLDS",
    "Exceedance", "HourlySeries", "NETWORK_ENV", "PARAMETERS", "Pair",
    "ParameterScore", "ReadReport", "UnknownUnitError", "archive_key",
    "cache_dir", "convert_units", "exceedance", "http_fetch", "match_to_model",
    "parse_day_file", "read_hourly", "read_model_lowest_level", "score_pairs",
    "select_locations",
]
