"""PurpleAir PM2.5 observations for air-quality verification (opt-in).

Reads PurpleAir sensor history through the PurpleAir API, averages to hourly
means, screens the A/B channels, optionally applies the US EPA humidity
correction and hands :class:`~woof.verify.obs.openaq.HourlySeries` (parameter
``pm25``, seam variable ``pm25_mass_concentration``, ug m-3) to the same
``match_to_model`` / ``score_pairs`` that score the OpenAQ archive.

Access route (checked 2026-12-03 against api.purpleair.com, the PurpleAir
community API pricing and use-guideline pages and the PurpleAir Terms of
Service page):

* ``GET https://api.purpleair.com/v1/sensors/<sensor_index>/history`` and
  ``GET https://api.purpleair.com/v1/sensors`` (bbox query) with a **read
  key** in the ``X-API-Key`` header.  Keys come from develop.purpleair.com.
  There is no anonymous access.
* Billing is in points: ``base cost + field cost * rows``; a new key starts
  with one million points, more are sold per USD (100k to 1M points per USD,
  by volume).  This module asks for three fields (``pm2.5_cf_1_a``,
  ``pm2.5_cf_1_b``, ``humidity``, 1 point each, so about 3 points per row),
  so one sensor-year of hourly rows is about 26k points.  Raw responses are cached so a window is paid for once.
  History is one sensor per request; a 60 minute average is limited to about
  two weeks per request, so longer windows are chunked.
* Terms (summary, not legal advice; the full Terms of Service control):
  attribution is required (see PurpleAir's Attribution Guide); the raw data is
  not to be redistributed, and public or commercial use of results may need
  PurpleAir's written permission.  Therefore nothing from this module is ever
  committed to the repository, the cache is kept outside it, and any result
  you publish must carry the PurpleAir attribution and be cleared against
  the terms first.

Nothing is read from the network unless ``WOOF_PURPLEAIR_NETWORK=1`` is set
and a key is found.  The key is read **only** from ``$PURPLEAIR_API_KEY`` or
from the first line of ``~/.config/woof/purpleair.key`` (``$XDG_CONFIG_HOME``
is honoured; ``$WOOF_PURPLEAIR_KEY_FILE`` overrides the path).  Without either
the call refuses, naming both places.  The key never enters the cache or any
error message.

Channel agreement (Barkjohn et al. 2021, AMT 14, 4617, section 2.2): a pair
of A and B channel PM2.5 (cf_1) values is dropped when it differs by more
than 5 ug m-3 **and** by more than 61 % (percent difference
``|A-B| * 2 / (A+B)``); it is kept when either difference is small.  The paper
applied this to 24 h means; here it is applied to the hourly means, which is
stricter on noisy hours, and the thresholds are parameters.

Humidity correction (``correction=``), applied to the A/B mean of PM2.5 cf_1
(``PAcf_1``) and the sensor relative humidity in percent:

* ``"epa2021"``: Barkjohn et al. 2021, AMT 14, 4617, Eq. 10:
  ``PM2.5 = 0.524 * PAcf_1 - 0.0862 * RH + 5.75``.
* ``"epa_extended"`` (default): the EPA AirNow Fire and Smoke Map two-piece
  version of Barkjohn et al. 2022, Sensors 22, 9669, as given in the EPA
  presentation "AirNow Fire and Smoke Map: Extension of the US-Wide
  Correction for PurpleAir Sensors" (coefficients taken from the EPA slides,
  which round the low branch): ``0.52 * PAcf_1 - 0.086 * RH + 5.75`` for
  ``PAcf_1 <= 343`` and ``0.46 * PAcf_1 + 3.93e-4 * PAcf_1**2 + 2.97`` above.
  The branches are not continuous at 343 (about 184 - 0.086 RH against 207);
  the EPA chose the break to fall between AQI bins.  The slides' three-piece
  cf_atm form with blending is not implemented.
* ``"none"``: raw PA cf_1, A/B mean.

The corrections are fitted to cf_1 data of PurpleAir PA-II sensors
(Plantower PMS5003) in the United States; they are not validated elsewhere.
A corrected value below zero (low PM, high RH) is clipped to 0 and counted.
Default is corrected because raw PurpleAir over-reads, especially when humid
or smoky, which would bias the model score.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from woof.verify.obs.openaq import (
    CANONICAL_UNIT, HourlySeries, Pair, convert_units, match_to_model,
    score_pairs,
)
from woof.verify.obs.stations import AQ_GROSS_RANGE

BASE_URL = "https://api.purpleair.com/v1/"
CACHE_ENV = "WOOF_PURPLEAIR_CACHE"
NETWORK_ENV = "WOOF_PURPLEAIR_NETWORK"
KEY_ENV = "PURPLEAIR_API_KEY"
KEY_FILE_ENV = "WOOF_PURPLEAIR_KEY_FILE"

SEAM_VARIABLE = "pm25_mass_concentration"
PARAMETER = "pm25"
#: History fields requested (PA cf_1 channels and sensor RH).
HISTORY_FIELDS = ("pm2.5_cf_1_a", "pm2.5_cf_1_b", "humidity")

#: Server-side averages we accept (minutes) and the chunk of days one
#: request spans (60 min: about two weeks per PurpleAir; the shorter ones are
#: conservative assumptions).
CHUNK_DAYS: Mapping[int, int] = {10: 3, 30: 7, 60: 14}

#: Barkjohn et al. 2021 channel screen: drop when both exceeded.
AB_ABSOLUTE = 5.0
AB_RELATIVE = 0.61

CORRECTIONS = ("none", "epa2021", "epa_extended")
EXTENDED_BREAK = 343.0


class MissingKeyError(RuntimeError):
    """No PurpleAir read key is configured."""


def cache_dir() -> Path:
    """Cache root: ``$WOOF_PURPLEAIR_CACHE`` or ``~/.cache/woof/purpleair``."""
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "woof" / "purpleair"


def key_file_path() -> Path:
    override = os.environ.get(KEY_FILE_ENV)
    if override:
        return Path(override)
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "woof" / "purpleair.key"


def read_key() -> str:
    """The read key from ``$PURPLEAIR_API_KEY`` or the key file, else refuse."""
    key = os.environ.get(KEY_ENV, "").strip()
    if key:
        return key
    path = key_file_path()
    if path.is_file():
        lines = path.read_text().strip().splitlines()
        if lines and lines[0].strip():
            return lines[0].strip()
    raise MissingKeyError(
        f"no PurpleAir read key: set ${KEY_ENV} or put the key on the first "
        f"line of {path} (override the path with ${KEY_FILE_ENV}); get a "
        f"read key at develop.purpleair.com. The key is never read from the "
        f"repository.")


#: ``fetcher(path, params) -> parsed JSON dict or None`` (None: no such sensor).
Fetcher = Callable[[str, Mapping[str, str]], "dict | None"]


def http_fetch(path: str, params: Mapping[str, str], *,
               timeout: float = 60.0) -> dict | None:
    """GET one API path with the read key; ``None`` on 404."""
    key = read_key()
    if os.environ.get(NETWORK_ENV) != "1":
        raise RuntimeError(
            f"PurpleAir network access is opt-in: set {NETWORK_ENV}=1 (it "
            f"spends API points)")
    url = BASE_URL + path + "?" + urllib.parse.urlencode(sorted(params.items()))
    request = urllib.request.Request(url, headers={"X-API-Key": key})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        if exc.code == 402:
            raise RuntimeError(
                "PurpleAir refused the request: out of API points (402)"
            ) from None
        raise RuntimeError(f"PurpleAir API error {exc.code} for {path}"
                           ) from None


def _cached(path: str, params: Mapping[str, str], fetcher: Fetcher,
            root: Path, *, store: bool = True) -> dict | None:
    digest = hashlib.sha1(
        (path + "?" + urllib.parse.urlencode(sorted(params.items()))
         ).encode()).hexdigest()
    target = root / path.replace("/", "_") / f"{digest}.json"
    if target.is_file():
        return json.loads(target.read_text())
    payload = fetcher(path, params)
    if payload is None or not store:
        return payload
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    tmp.write_text(json.dumps(payload))
    tmp.replace(target)
    return payload


def _rows(payload: Mapping, wanted: Sequence[str]
          ) -> list[dict[str, object]]:
    names = list(payload.get("fields", ()))
    index = {name: i for i, name in enumerate(names)}
    missing = [w for w in wanted if w not in index]
    if missing:
        raise ValueError(f"PurpleAir response lacks fields {missing}")
    return [{w: row[index[w]] for w in wanted}
            for row in payload.get("data", ())]


# --- sensor discovery -------------------------------------------------------

def select_sensors(
        bbox: tuple[float, float, float, float] | None = None, *,
        ids: Iterable[int | str] | None = None,
        fetcher: Fetcher | None = None, cache: str | Path | None = None,
        outdoor_only: bool = True, max_age_s: int = 3600 * 24 * 7,
        ) -> dict[str, tuple[float, float]]:
    """Sensor index -> (lat, lon), from explicit ``ids`` and/or a bbox query.

    ``bbox`` is ``(south, west, north, east)`` degrees and costs one
    ``/v1/sensors`` request; ``max_age_s`` keeps sensors that reported that
    recently (the API's ``max_age``, relative to now: for a past window pass
    ``max_age_s=0`` to drop the filter, else sensors since retired are missed).  Explicit ``ids`` are returned with
    their positions looked up one by one.  With neither argument, refuses.
    """
    fetch = fetcher or http_fetch
    root = Path(cache) if cache is not None else cache_dir()
    found: dict[str, tuple[float, float]] = {}
    if bbox is not None:
        south, west, north, east = bbox
        params = {"fields": "latitude,longitude", "nwlng": repr(west),
                  "nwlat": repr(north), "selng": repr(east),
                  "selat": repr(south), "max_age": str(int(max_age_s))}
        if outdoor_only:
            params["location_type"] = "0"
        payload = _cached("sensors", params, fetch, root)
        for row in _rows(payload or {}, ("sensor_index", "latitude",
                                         "longitude")):
            lat, lon = row["latitude"], row["longitude"]
            if lat is None or lon is None:
                continue
            found[str(int(row["sensor_index"]))] = (float(lat), float(lon))
    for sensor in ids or ():
        sid = str(int(sensor))
        if sid in found:
            continue
        payload = _cached(f"sensors/{sid}", {"fields": "latitude,longitude"},
                          fetch, root)
        if payload is None:
            raise ValueError(f"PurpleAir has no sensor {sid}")
        sensor_data = payload.get("sensor", {})
        found[sid] = (float(sensor_data["latitude"]),
                      float(sensor_data["longitude"]))
    if not found:
        raise ValueError("no sensors selected: pass ids and/or a bbox")
    return found


# --- correction and screens -------------------------------------------------

def ab_agree(a: float, b: float, *, absolute: float = AB_ABSOLUTE,
             relative: float = AB_RELATIVE) -> bool:
    """True when the channels agree: within ``absolute`` ug m-3 or ``relative``
    (inclusive).

    The relative difference is ``|a-b| * 2 / (a+b)``; with ``a + b == 0`` the
    channels are equal.  Dropped only when both thresholds are exceeded.
    """
    diff = abs(a - b)
    if diff <= absolute:
        return True
    total = a + b
    return total > 0 and diff * 2.0 / total <= relative


def correct_pm25(pa_cf1: float, humidity: float,
                 method: str = "epa_extended") -> float:
    """EPA PurpleAir correction of A/B-mean PM2.5 cf_1 (ug m-3), RH in %."""
    if method == "none":
        return float(pa_cf1)
    if method == "epa2021":
        return 0.524 * pa_cf1 - 0.0862 * humidity + 5.75
    if method == "epa_extended":
        if pa_cf1 <= EXTENDED_BREAK:
            return 0.52 * pa_cf1 - 0.086 * humidity + 5.75
        return 0.46 * pa_cf1 + 3.93e-4 * pa_cf1 ** 2 + 2.97
    raise ValueError(f"unknown correction {method!r}; expected {CORRECTIONS}")


@dataclass
class ReadReport:
    """Counts of everything the reader saw and dropped."""

    requests: int = 0
    missing_sensors: int = 0
    rows: int = 0
    dropped_missing: int = 0
    dropped_negative: int = 0
    dropped_bad_humidity: int = 0
    dropped_outside_window: int = 0
    dropped_ab_disagree: int = 0
    dropped_out_of_range: int = 0
    clipped_negative_corrected: int = 0
    hours: int = 0


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def read_hourly(
        sensors: Mapping[str, tuple[float, float]] | Iterable[int | str],
        start: datetime, end: datetime, *,
        correction: str = "epa_extended", average_minutes: int = 60,
        label: str = "ending", stamp: str = "start",
        ab_absolute: float = AB_ABSOLUTE, ab_relative: float = AB_RELATIVE,
        fetcher: Fetcher | None = None, cache: str | Path | None = None,
        report: ReadReport | None = None) -> list[HourlySeries]:
    """Hourly PM2.5 (ug m-3) for ``sensors`` over ``[start, end]`` (naive UTC).

    ``sensors`` is a ``{sensor_index: (lat, lon)}`` mapping (for example from
    :func:`select_sensors`) or plain indexes, whose positions are then looked
    up.  Per hour the A, B and RH rows are averaged, the channels screened
    (:func:`ab_agree`), the A/B mean corrected (``correction``) and the
    result gross-range screened against the seam range.

    ``average_minutes`` is the server-side average (10, 30 or 60).  ``stamp``
    says what PurpleAir's row time means: ``"start"`` (default; an assumption
    taken from the API's averaging, not verified against live data) or
    ``"end"`` of the averaging period; use 10 minute rows to make the choice
    immaterial.  ``label`` is as in the OpenAQ reader: ``"ending"`` labels a
    row with the hour its period ends in (a period in ``(H-1h, H]`` is ``H``,
    matching model valid time ``H``), ``"beginning"`` the hour it starts in.
    Hours outside ``[start, end]`` are dropped.
    """
    if correction not in CORRECTIONS:
        raise ValueError(f"unknown correction {correction!r}; expected "
                         f"{CORRECTIONS}")
    if label not in ("ending", "beginning"):
        raise ValueError("label must be 'ending' or 'beginning'")
    if stamp not in ("start", "end"):
        raise ValueError("stamp must be 'start' or 'end'")
    if average_minutes not in CHUNK_DAYS:
        raise ValueError(f"average_minutes must be one of {tuple(CHUNK_DAYS)}")
    fetch = fetcher or http_fetch
    root = Path(cache) if cache is not None else cache_dir()
    report = report if report is not None else ReadReport()
    if isinstance(sensors, Mapping):
        positions = {str(int(k)): (float(v[0]), float(v[1]))
                     for k, v in sensors.items()}
    else:
        positions = select_sensors(ids=sensors, fetcher=fetch, cache=root)
    period = timedelta(minutes=average_minutes)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    low, high = AQ_GROSS_RANGE[SEAM_VARIABLE]
    out = []
    for sid, (lat, lon) in positions.items():
        buckets: dict[datetime, tuple[list, list, list]] = {}
        seen: set = set()
        chunk = timedelta(days=CHUNK_DAYS[average_minutes])
        cursor = start - period
        step = int(chunk.total_seconds())
        while cursor < end + period:
            # Calendar-aligned edges so shifted windows reuse cached chunks.
            edge = (int(cursor.replace(tzinfo=timezone.utc).timestamp())
                    // step + 1) * step
            stop = min(datetime.fromtimestamp(edge, timezone.utc).replace(
                tzinfo=None), end + period)
            params = {
                "fields": ",".join(HISTORY_FIELDS),
                "average": str(average_minutes),
                "start_timestamp": str(int(cursor.replace(
                    tzinfo=timezone.utc).timestamp())),
                "end_timestamp": str(int(stop.replace(
                    tzinfo=timezone.utc).timestamp()))}
            payload = _cached(f"sensors/{sid}/history", params, fetch, root,
                              store=stop < now - timedelta(days=1))
            report.requests += 1
            cursor = stop
            if payload is None:
                report.missing_sensors += 1
                break
            for row in _rows_with_time(payload):
                if row["time_stamp"] in seen:
                    continue
                seen.add(row["time_stamp"])
                report.rows += 1
                stamped = datetime.fromtimestamp(
                    row["time_stamp"], timezone.utc).replace(tzinfo=None)
                first = stamped if stamp == "start" else stamped - period
                last = first + period
                if label == "ending":
                    hour = last.replace(minute=0, second=0, microsecond=0)
                    if last != hour:
                        hour += timedelta(hours=1)
                else:
                    hour = first.replace(minute=0, second=0, microsecond=0)
                if not start <= hour <= end:
                    report.dropped_outside_window += 1
                    continue
                a = _finite(row["pm2.5_cf_1_a"])
                b = _finite(row["pm2.5_cf_1_b"])
                rh = _finite(row["humidity"])
                if a is None or b is None:
                    report.dropped_missing += 1
                    continue
                if a < 0.0 or b < 0.0:
                    report.dropped_negative += 1
                    continue
                if correction != "none" and rh is None:
                    report.dropped_missing += 1
                    continue
                if rh is not None and not 0.0 <= rh <= 100.0:
                    if correction != "none":
                        report.dropped_bad_humidity += 1
                        continue
                    rh = None
                lists = buckets.setdefault(hour, ([], [], []))
                lists[0].append(a)
                lists[1].append(b)
                if rh is not None:
                    lists[2].append(rh)
        times, values = [], []
        for hour in sorted(buckets):
            a_list, b_list, rh_list = buckets[hour]
            a = float(np.mean(a_list))
            b = float(np.mean(b_list))
            if not ab_agree(a, b, absolute=ab_absolute, relative=ab_relative):
                report.dropped_ab_disagree += 1
                continue
            pa = 0.5 * (a + b)
            if correction == "none":
                value = pa
            elif not rh_list:
                report.dropped_missing += 1
                continue
            else:
                value = correct_pm25(pa, float(np.mean(rh_list)), correction)
                if value < 0.0:
                    report.clipped_negative_corrected += 1
                    value = 0.0
            value = convert_units(value, PARAMETER, "ug/m3")
            if not low <= value <= high:
                report.dropped_out_of_range += 1
                continue
            times.append(hour)
            values.append(value)
        report.hours += len(times)
        if times:
            out.append(HourlySeries(sid, PARAMETER, lat, lon, tuple(times),
                                    tuple(values), CANONICAL_UNIT[PARAMETER]))
    return out


def _rows_with_time(payload: Mapping) -> list[dict[str, object]]:
    return _rows(payload, ("time_stamp",) + HISTORY_FIELDS)


__all__ = [
    "AB_ABSOLUTE", "AB_RELATIVE", "BASE_URL", "CACHE_ENV", "CORRECTIONS",
    "HISTORY_FIELDS", "KEY_ENV", "KEY_FILE_ENV", "MissingKeyError",
    "NETWORK_ENV", "Pair", "ReadReport", "SEAM_VARIABLE", "ab_agree",
    "cache_dir", "correct_pm25", "http_fetch", "key_file_path",
    "match_to_model", "read_hourly", "read_key", "score_pairs",
    "select_sensors",
]
