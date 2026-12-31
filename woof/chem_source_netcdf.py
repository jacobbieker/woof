"""Table-driven hourly extensive fields from regular NetCDF latitude/longitude.

Rust decodes, normalizes declared no-fire sentinels, masks and remaps. Python
resolves hours and manages the cache. Cell masses never divide by model area;
map factors select partition resolution only. Receipts retain excluded mass.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import tempfile
import threading
import time
from urllib.parse import urljoin, urlparse
from urllib.error import HTTPError

from woof import netcdf_bridge, obs_regrid_bridge as remap


class EmissionSourceError(ValueError):
    """A source contract cannot supply a trustworthy hourly emission frame."""


def file_sha256(path):
    path = Path(path)
    if path.is_dir():
        # A data-store day held as its member files (an ADS zip's NetCDFs):
        # the digest of their names and digests, in name order.
        digest = sha256()
        for member in sorted(path.iterdir()):
            if member.is_file():
                digest.update(f"{member.name}\0{file_sha256(member)}\n".encode())
        return digest.hexdigest()
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(value for key, value in attrs if key == "href" and value)


def _period_s(row):
    """Seconds one source file covers (the row's ``time.cadence_s``): 3600
    for RAVE's hourly files, 86400 for GBBEPx's daily ones."""
    period = int((getattr(row, "time", None) or {}).get("cadence_s", 3600) or 3600)
    if period < 3600 or period % 3600:
        raise EmissionSourceError(
            f"{getattr(row, 'name', 'source')}: cadence_s {period} is not a whole number "
            "of hours; the fire clock asks for hourly frames")
    return period


def parse_listing(text, description, period_s=3600):
    """Match full basenames, keeping the newest creation of each observed hour.

    A file covering ``period_s`` seconds (a daily file) serves every hour it
    covers: its period's start is parsed from the name and each of its
    hours maps to it.
    """
    parser = _Links()
    parser.feed(text)
    pattern = re.compile(description["pattern"])
    found = {}
    for href in parser.links:
        if urlparse(href).scheme or "/" in href or "\\" in href:
            continue
        match = pattern.fullmatch(href)
        if not match:
            continue
        hour = datetime.strptime(match["hour"], description["hour_format"]).replace(tzinfo=timezone.utc)
        creation = match["creation"]
        if hour not in found or creation > found[hour][0]:
            found[hour] = (creation, href)
    hours = {}
    for start, (_creation, href) in sorted(found.items()):
        for offset in range(0, int(period_s), 3600):
            hours[start + timedelta(seconds=offset)] = href
    return dict(sorted(hours.items()))


def _hour(hour):
    if hour.tzinfo is None:
        hour = hour.replace(tzinfo=timezone.utc)
    hour = hour.astimezone(timezone.utc)
    if hour.minute or hour.second or hour.microsecond:
        raise EmissionSourceError("emission hour must start on an hour boundary; otherwise a whole-hour mass would be assigned to the wrong interval")
    return hour


def _is_data_store(row):
    return (row.grid.get("listing") or {}).get("kind") == "data_store"


def data_store_listing(row, month, *, now=None):
    """The days a data-store source (GFAS on the ADS) serves in ``month``.

    A data store has no file index: a day is posted once ``latency_s``
    after it starts (and from the archive's ``first_day``), its file named
    by ``name_format``; every hour of the day maps to it, as a daily
    listing does (:func:`parse_listing`).
    """
    description = row.grid["listing"]
    period = _period_s(row)
    latency = timedelta(seconds=float((row.time or {}).get("latency_s", 0) or 0))
    now = _hour((now or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0))
    first = _hour(month).replace(day=1, hour=0)
    following = (first + timedelta(days=32)).replace(day=1)
    archive = datetime.fromisoformat(description["first_day"]).replace(tzinfo=timezone.utc)
    day = max(first, archive)
    entries = {}
    while day < following and day + latency <= now:
        name = day.strftime(description["name_format"])
        for offset in range(period // 3600):
            entries[day + timedelta(hours=offset)] = name
        day += timedelta(seconds=period)
    return f"{description['api_url']}#{description['dataset']}", entries


def data_store_key(row):
    """The data-store token for ``row``: ``$<key_env>`` or the declared
    credential file (~/.adsapirc); refused, with the remedy, when neither
    holds one.  Never read from or written to the repository."""
    import os

    from woof import cds_credentials
    from woof.data_store_fetch import load_credentials

    env = row.grid["listing"].get("key_env", "ADS_API_KEY")
    key = os.environ.get(env, "").strip()
    if key:
        return key, f"${env}"
    credential = load_credentials()[row.credential]
    path = Path.home() / credential.location
    key = cds_credentials._profile(path).get("key", "").strip() if path.is_file() else ""
    if key:
        return key, f"~/{credential.location}"
    raise EmissionSourceError(
        f"{row.name} needs a {credential.display_name}, and neither ${env} nor "
        f"~/{credential.location} holds one, so its fire emissions cannot be "
        f"downloaded.  Next: set {env} to the token from {credential.obtain_url}, "
        f"or {credential.remedy[0].lower()}{credential.remedy[1:]}  Without a key, "
        "run the default fire source: chem_sources = \"gbbepx\".")


def data_store_fetch(row, hour, cache, *, client_factory=None):
    """Download (once) the data-store day holding ``hour``; ``(dir, receipt)``.

    The day is requested as the row's fixed request plus its variables and
    date, and kept as a directory of the NetCDF members the store returns
    (one file, or a zip's files), pinned by :func:`file_sha256`.
    """
    import shutil
    import zipfile

    hour = _hour(hour)
    _url, entries = data_store_listing(row, hour)
    name = resolve_hour(row, hour, entries)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name
    receipt_path = cache / (name + ".receipt.json")
    if target.is_dir() and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        if receipt["sha256"] != file_sha256(target):
            raise EmissionSourceError(f"{name}: cached bytes differ from the first-fetch sha256; changed emissions cannot reuse this frame identity")
        return target, receipt
    description = row.grid["listing"]
    day = period_start(hour, _period_s(row))
    request = dict(description.get("request") or {})
    request["variable"] = sorted({spec["request"] for spec in row.variables.values()})
    request["date"] = [f"{day:%Y-%m-%d}/{day:%Y-%m-%d}"]
    key, location = data_store_key(row)
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        part = Path(scratch) / "download"
        try:
            factory = client_factory
            if factory is None:
                import cdsapi
                factory = cdsapi.Client
            client = factory(url=description["api_url"], key=key, quiet=True, progress=False)
            client.retrieve(description["dataset"], request).download(str(part))
        except Exception as error:
            # The store's refusal, typed and said without the key, as the
            # CAMS chemistry fetch says it (woof.data_store_fetch._refusal).
            from types import SimpleNamespace

            from woof.data_store_fetch import _refusal
            site = description["api_url"].rsplit("/api", 1)[0]
            raise _refusal(error, SimpleNamespace(acquisition=dict(
                dataset_page=description["dataset_page"], site=site)), key, location) from None
        staged = Path(scratch) / name
        staged.mkdir()
        if zipfile.is_zipfile(part):
            with zipfile.ZipFile(part) as archive:
                leaves = [Path(m).name for m in archive.namelist() if Path(m).name.endswith(".nc")]
                if len(set(leaves)) != len(leaves):
                    raise EmissionSourceError(f"{row.name}: the data store's zip for {day:%Y-%m-%d} holds two NetCDFs of one name; which is which cannot be told")
                for member in archive.namelist():
                    leaf = Path(member).name
                    if leaf.endswith(".nc"):
                        with archive.open(member) as src, (staged / leaf).open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                if not leaves:
                    raise EmissionSourceError(f"{row.name}: the data store's zip for {day:%Y-%m-%d} holds no NetCDF ({', '.join(archive.namelist()[:5])}); nothing was cached")
        else:
            with part.open("rb") as stream:
                magic = stream.read(4)
            if magic[:3] != b"CDF" and magic != b"\x89HDF":
                raise EmissionSourceError(f"{row.name}: the data store returned a {magic!r}... payload for {day:%Y-%m-%d}, not NetCDF (the row asks for data_format netcdf); nothing was cached")
            part.replace(staged / "data.nc")
        with _datasets(staged) as datasets:
            for member in datasets:
                if row.grid["time_coordinate"] in member.variables:
                    _check_hour(member, row, hour)
        receipt = dict(sha256=file_sha256(staged), dataset=description["dataset"],
                       api_url=description["api_url"], request=request,
                       fetched_utc=datetime.now(timezone.utc).isoformat())
        staged_receipt = Path(scratch) / "receipt.json"
        staged_receipt.write_text(json.dumps(receipt, sort_keys=True) + "\n")
        # Publish: a day directory without its receipt is an interrupted
        # earlier fetch and is replaced; one with a receipt was published by
        # a concurrent fetch of the same day, whose bytes are used.
        if target.exists():
            if receipt_path.is_file():
                return data_store_fetch(row, hour, cache, client_factory=client_factory)
            shutil.rmtree(target)
        staged.replace(target)
        staged_receipt.replace(receipt_path)
    return target, receipt


def _members(path):
    path = Path(path)
    return sorted(p for p in path.iterdir() if p.suffix == ".nc") if path.is_dir() else [path]


class _datasets:
    """Every NetCDF member of ``path`` (a file, or a data-store day's directory) open."""

    def __init__(self, path):
        self.paths = _members(path)

    def __enter__(self):
        from contextlib import ExitStack

        self._stack = ExitStack()
        return [self._stack.enter_context(netcdf_bridge.open_dataset(p)) for p in self.paths]

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)


def _holding(datasets, name):
    for dataset in datasets:
        if name in dataset.variables:
            return dataset
    raise EmissionSourceError(f"{name}: no member file holds this variable; the source row names a field the file lacks")


def listing(row, hour, cache, *, refresh=False):
    """Cache publisher indexes for the table's TTL, using the engine transport."""
    from woof.fetch_routes import _download_object
    if _is_data_store(row):
        return data_store_listing(row, hour)
    description = row.grid["listing"]
    url = _hour(hour).strftime(description["url"])
    if urlparse(url).scheme != "https":
        raise EmissionSourceError("emission listing requires HTTPS; unverified transport could substitute source filenames")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (sha256(url.encode()).hexdigest() + ".html")
    if refresh or not path.exists() or time.time()-path.stat().st_mtime > description["cache_s"]:
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            staged = Path(scratch) / "index.html"
            try:
                _download_object(url, staged, magic="")
            except HTTPError as error:
                if error.code == 404:
                    return url, {}
                raise
            parse_listing(staged.read_text(encoding="utf-8"), description, _period_s(row))
            staged.replace(path)
    return url, parse_listing(path.read_text(encoding="utf-8"), description, _period_s(row))


def newest_posted_hour(row, cache, *, now=None):
    """Inspect the current and preceding month across a month boundary."""
    now = _hour((now or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0))
    previous = now.replace(day=1) - timedelta(days=1)
    hours = []
    for month in (now, previous):
        _, entries = listing(row, month, cache, refresh=True)
        hours.extend(entries)
    return max(hours) if hours else None


def resolve_hour(row, hour, entries):
    hour = _hour(hour)
    if hour not in entries:
        newest = max(entries).isoformat() if entries else "none"
        raise EmissionSourceError(f"{row.name}: missing observed_hourly file for {hour.isoformat()}; newest posted hour in this index is {newest}; using another hour would invent emissions")
    return entries[hour]


def fetch_hour(row, hour, cache):
    """Resolve the unpredictable creation stamp, download and pin first bytes."""
    from woof.fetch_routes import _download_object
    if _is_data_store(row):
        return data_store_fetch(row, hour, cache)
    hour = _hour(hour)
    base, entries = listing(row, hour, cache)
    if hour not in entries:
        base, entries = listing(row, hour, cache, refresh=True)
    name = resolve_hour(row, hour, entries)
    path = Path(cache) / name
    receipt_path = path.with_suffix(path.suffix + ".receipt.json")
    if path.is_file() and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        if receipt["sha256"] != file_sha256(path):
            raise EmissionSourceError(f"{name}: cached bytes differ from the first-fetch sha256; changed emissions cannot reuse this frame identity")
        return path, receipt
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        staged = Path(scratch) / name
        receipt = _download_object(urljoin(base, name), staged, magic="")
        with netcdf_bridge.open_dataset(staged) as dataset:
            _check_hour(dataset, row, hour)
        staged.replace(path)
    receipt_path.write_text(json.dumps(receipt, sort_keys=True) + "\n")
    return path, receipt


def period_start(hour, period_s):
    """The start of the UTC period of ``period_s`` seconds ``hour`` lies in."""
    hour = _hour(hour)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    seconds = int((hour - epoch).total_seconds())
    return epoch + timedelta(seconds=seconds - seconds % int(period_s))


def _check_hour(dataset, row, hour):
    period = _period_s(row)
    stamp = dataset.variables[row.grid["time_coordinate"]].times()[0]
    if period == 3600:
        if _hour(stamp) != hour:
            raise EmissionSourceError("NetCDF time differs from the requested emission hour; filename-only identity would apply mass in the wrong interval")
        return
    # A multi-hour file stamps one instant inside its period (GBBEPx: noon
    # of its day); it serves the hour asked for when both lie in one period.
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    start = period_start(hour, period)
    if not (start <= stamp.astimezone(timezone.utc) < start + timedelta(seconds=period)):
        raise EmissionSourceError("NetCDF time lies outside the period of the requested emission hour; filename-only identity would apply mass in the wrong interval")


def _regular_axis(axis, name):
    """A 1-D coordinate axis as exact equal steps from its first value."""
    import numpy as np

    axis = np.asarray(axis, dtype=np.float64)
    if axis.size < 2:
        raise EmissionSourceError(f"{name}: a source axis needs at least two centres")
    step = (axis[-1] - axis[0]) / (axis.size - 1)
    exact = axis[0] + step * np.arange(axis.size)
    if not step > 0 or float(np.max(np.abs(axis - exact))) > 1e-3 * abs(step):
        raise EmissionSourceError(f"{name}: the axis is not equally spaced and increasing; cell sums would land in wrong cells")
    return exact


def _seam_opposite(lon_axis, model_lon):
    """A global longitude axis restarted on the far side of the model.

    A domain across the axis seam (the date line of a -180..180 grid)
    would span the whole axis and lose the reach window (:func:`_window`),
    carrying every global cell through the remap plan.  The axis instead
    starts at the first centre past the model's mean longitude + 180 and
    continues in equal steps (so beyond 180); fields are rolled to match.
    Returns the axis and the roll (0 for a regional axis).
    """
    import numpy as np

    step = float(lon_axis[1] - lon_axis[0])
    if abs(step * lon_axis.size - 360.0) > 0.5 * step:
        return lon_axis, 0
    rad = np.radians(np.asarray(model_lon, dtype=np.float64))
    centre = float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())))
    seam = (centre + 180.0 - lon_axis[0]) % 360.0
    roll = int(np.ceil(seam / step - 1e-9)) % lon_axis.size
    return lon_axis[0] + step * (roll + np.arange(lon_axis.size)), roll


#: The sphere source cell areas are measured on (the authalic radius).
CELL_AREA_EARTH_RADIUS_M = 6371007.2


def cell_area_m2(latitude, longitude):
    """Areas of the cells of a regular latitude/longitude grid of centres
    (2-D, south-to-north rows, equal spacing), bounded half-way between
    centres and clipped at the poles: R^2 dlon (sin(north) - sin(south))."""
    import numpy as np

    lat = np.asarray(latitude, dtype=np.float64)[:, 0]
    lon = np.asarray(longitude, dtype=np.float64)[0, :]
    if lat.size < 2 or lon.size < 2:
        raise EmissionSourceError("a flux-density source needs at least two rows and columns to size its cells")
    dlat = float(np.median(np.diff(lat)))
    dlon = float(np.median(np.diff(lon)))
    if dlat <= 0 or dlon <= 0:
        raise EmissionSourceError("a flux-density source grid must run south to north and west to east")
    south = np.radians(np.clip(lat - 0.5 * dlat, -90.0, 90.0))
    north = np.radians(np.clip(lat + 0.5 * dlat, -90.0, 90.0))
    band = CELL_AREA_EARTH_RADIUS_M ** 2 * np.radians(dlon) * (np.sin(north) - np.sin(south))
    return np.repeat(band[:, None], lon.size, axis=1)


#: Remap plans by (row, source grid, window, destination grid, split, bound).
#: A run ingests one file per hour on one fixed source grid and one model
#: grid, so the plan is built once and every later hour only applies it;
#: rebuilding it cost 5 s (3 km) to 13 s (750 m) per hour on test host A.
_PLAN_CACHE: dict = {}
_PLAN_CACHE_LIMIT = 4
_PLAN_CACHE_LOCK = threading.Lock()     # two threads evicting at once: KeyError, or a dict changed while iterated


def _window(source_lat, source_lon, latitude, longitude, max_distance_m):
    """Row and column slices of the regular source grid that can reach the model.

    The source is an axis-aligned latitude/longitude grid, so the cells whose
    sub-points can land within ``max_distance_m`` of a model cell lie inside
    the model's latitude and longitude bounds widened by that distance plus
    two source spacings.  Everything outside is counted as unreachable mass
    in the receipt instead of being carried through the plan: a RAVE file is
    6240 x 2610 cells, a regional model sees a few thousand of them, and an
    unwindowed 750 m plan held 16 M x 25 destination indices (3.3 GB) for
    every hour.  Returns ``None`` (no windowing) when the grid is not
    axis-aligned or the model spans 180 degrees or more of the source's
    longitude convention.
    """
    import numpy as np

    lat = np.asarray(source_lat, dtype=np.float64)
    lon = np.asarray(source_lon, dtype=np.float64)
    if lat.ndim != 2 or lat.shape != lon.shape or min(lat.shape) < 2:
        return None
    column_lat = lat[:, 0]
    row_lon = lon[0, :]
    if not (np.all(lat == column_lat[:, None]) and np.all(lon == row_lon[None, :])):
        return None
    spacing = max(abs(float(column_lat[1] - column_lat[0])),
                  abs(float(row_lon[1] - row_lon[0])))
    margin_lat = float(np.degrees(max_distance_m / 6371229.0)) + 2.0 * spacing
    dest_lat = np.asarray(latitude, dtype=np.float64)
    dest_lon = np.asarray(longitude, dtype=np.float64)
    lat_lo = float(dest_lat.min()) - margin_lat
    lat_hi = float(dest_lat.max()) + margin_lat
    coslat = max(float(np.cos(np.radians(min(89.0, max(abs(lat_lo), abs(lat_hi)))))), 1e-3)
    margin_lon = margin_lat / coslat
    # Model longitudes in the source's own convention (RAVE: 0..360 east),
    # unwrapped around the middle of the source's longitude span so a model
    # edge just west of the first source column stays west of it.
    centre = 0.5 * (float(row_lon.min()) + float(row_lon.max()))
    shifted = (dest_lon - centre + 180.0) % 360.0 - 180.0 + centre
    lon_lo = float(shifted.min()) - margin_lon
    lon_hi = float(shifted.max()) + margin_lon
    if lon_hi - lon_lo >= 180.0:
        return None
    rows = np.nonzero((column_lat >= lat_lo) & (column_lat <= lat_hi))[0]
    cols = np.nonzero((row_lon >= lon_lo) & (row_lon <= lon_hi))[0]
    if rows.size == 0 or cols.size == 0:
        return (slice(0, 0), slice(0, 0))
    return (slice(int(rows.min()), int(rows.max()) + 1),
            slice(int(cols.min()), int(cols.max()) + 1))


def _plan(row, source_lat, source_lon, window, latitude, longitude,
          max_distance_m, n):
    import numpy as np

    digest = sha256()
    for array in (source_lat, source_lon, latitude, longitude):
        array = np.ascontiguousarray(array, dtype=np.float64)
        digest.update(repr(array.shape).encode())
        digest.update(array.tobytes())
    key = (getattr(row, "name", None), row.remap, digest.hexdigest(),
           None if window is None else (window[0].start, window[0].stop,
                                        window[1].start, window[1].stop),
           int(n), float(max_distance_m))
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        plan = remap.build_plan(
            method=row.remap, source_latitude=source_lat,
            source_longitude=source_lon, destination_latitude=latitude,
            destination_longitude=longitude, max_distance_m=max_distance_m,
            split_n=n)
        with _PLAN_CACHE_LOCK:
            if len(_PLAN_CACHE) >= _PLAN_CACHE_LIMIT:
                _PLAN_CACHE.pop(next(iter(_PLAN_CACHE)))
            _PLAN_CACHE[key] = plan
    return plan


def ingest(row, path, fields, *, latitude, longitude, map_factors, dx_m,
           max_distance_m, valid_hour=None):
    """Return per-model-cell extensive fields and receipts, all in float64.

    Partition n = ceil(R * source_spacing_rad * max(map_factor) / dx).
    The angular spacing upper-bounds zonal spacing, including high latitude.
    Every split point keeps its original source's mask.  The finite source
    total includes masked quantities and the cells outside the model's reach
    window (:func:`_window`), which the receipt books as unreachable; NaNs
    have no known mass to count.  A variable whose row entry says
    ``"aggregation": "touch"`` (fire radiative power) gives every model cell a
    source cell reaches that cell's whole value instead of a 1/n^2 share
    (``woof.obs_regrid_bridge.SUM_AGGREGATIONS``).  ``path`` may be a
    data-store day's directory of member NetCDFs (:func:`data_store_fetch`);
    each variable is read from the member holding it.
    """
    import numpy as np

    if row.kind != "emission" or row.format != "netcdf" or row.remap not in ("cell_sum", "cell_sum_split"):
        raise EmissionSourceError("this ingest requires extensive NetCDF emission rows with a cell-sum remap; averaging would change cell mass")
    if getattr(map_factors, "shape", None) != getattr(latitude, "shape", None):
        raise EmissionSourceError("model map factors must fill the mass-point grid; otherwise partition spacing would describe another domain")
    fields = tuple(fields)
    if not fields or len(set(fields)) != len(fields):
        raise EmissionSourceError("requested emission fields must be nonempty and unique; duplicated fields would double-book mass")
    outputs, receipts = {}, {}
    digest = file_sha256(path)
    with _datasets(path) as datasets:
        coordinates = _holding(datasets, row.grid["latitude"])
        full_lat = np.asarray(coordinates.variables[row.grid["latitude"]][:], dtype=np.float64)
        full_lon = np.asarray(coordinates.variables[row.grid["longitude"]][:], dtype=np.float64)
        for member in datasets:
            # Every member of a data-store day shares the grid and the day,
            # or its fields would land mirrored or on the wrong day.
            if row.grid["latitude"] in member.variables and not (
                    np.array_equal(np.asarray(member.variables[row.grid["latitude"]][:], dtype=np.float64), full_lat)
                    and np.array_equal(np.asarray(member.variables[row.grid["longitude"]][:], dtype=np.float64), full_lon)):
                raise EmissionSourceError("the member files of this source day carry different grids; their fields would be placed on the wrong cells")
            if valid_hour is not None and row.grid["time_coordinate"] in member.variables:
                _check_hour(member, row, _hour(valid_hour))
        roll, flip = 0, False
        if full_lat.ndim == 1 and full_lon.ndim == 1:
            # A regular grid stored as 1-D axes (GBBEPx, GFAS): its cell
            # centres, rebuilt exactly from the first centre and the mean
            # spacing (float32 axes drift by ~1e-5 deg, which the split
            # remap reads as an irregular grid); a real irregularity is
            # refused.  A north-to-south axis (GFAS) is read south first.
            flip = full_lat.size > 1 and full_lat[1] < full_lat[0]
            full_lat = _regular_axis(full_lat[::-1] if flip else full_lat, row.grid["latitude"])
            full_lon = _regular_axis(full_lon, row.grid["longitude"])
            full_lon, roll = _seam_opposite(full_lon, longitude)
            full_lat, full_lon = np.meshgrid(full_lat, full_lon, indexing="ij")

        def orient(array):
            # Global 1-D grids are read with their longitude seam rolled to
            # the far side of the model (_seam_opposite), and south first;
            # fields alike.
            if flip:
                array = array[..., ::-1, :]
            return np.roll(array, -roll, axis=-1) if roll else array
        n = remap.emission_split(full_lat, full_lon, dx_m, map_factors) if row.remap == "cell_sum_split" else 1
        window = _window(full_lat, full_lon, latitude, longitude, max_distance_m)

        def take(array):
            array = np.asarray(array)
            return np.ascontiguousarray(array if window is None else array[window])

        source_lat = take(full_lat)
        source_lon = take(full_lon)
        plan = None
        if source_lat.size:
            plan = _plan(row, source_lat, source_lon, window, latitude,
                         longitude, max_distance_m, n)
        area = None
        held = {}
        weights = {spec.get("mass_weighted_by") for spec in
                   (row.variables[field] for field in fields)} - {None}

        def read(name):
            """Source-cell values of ``name`` on the oriented full grid (the
            weighting fields held for the fields they weight)."""
            nonlocal area
            if name in held:
                return held[name]
            spec = row.variables[name]
            variable = _holding(datasets, spec["selector"]).variables[spec["selector"]]
            if getattr(variable, "units", None) != spec["units"]:
                raise EmissionSourceError(f"{name}: file units differ from the row; the emitted quantity would have the wrong scale")
            variable.set_auto_mask(False)
            values = variable.read_transformed(cache=False)
            if values.ndim == 3 and values.shape[0] == 1:
                values = values[0]
            values = orient(values)
            if values.shape != full_lat.shape:
                raise EmissionSourceError(f"{name}: emission field does not fill the coordinate grid; mass would be assigned to wrong cells")
            values = remap.emission_values(values, spec.get("no_fire_sentinel"))
            scale = spec.get("flux_seconds") or spec.get("area_integral_scale")
            if scale:
                # A density per square metre (a flux in kg m-2 s-1, a fire
                # power in W m-2) made the row's extensive quantity per
                # source cell: x cell area x flux_seconds (or the declared
                # area_integral_scale) before the cell sum.
                if area is None:
                    area = cell_area_m2(full_lat, full_lon)
                values = values * area * float(scale)
            if name in weights:
                held[name] = values
            return values

        def remapped(values, spec):
            full_total = float(values[np.isfinite(values)].sum(dtype=np.float64))
            values = take(values)
            window_total = float(values[np.isfinite(values)].sum(dtype=np.float64))
            aggregation = spec.get("aggregation", "partition")
            if plan is None:
                out = np.zeros(latitude.shape, dtype=np.float64)
                out_valid = np.ones(latitude.shape, dtype=bool)
                totals = {"total_source_mass": 0.0, "total_remapped_mass": 0.0,
                          "unreachable_mass": 0.0, "masked_mass": 0.0}
                used = 0.0
            else:
                index, _reachable, used = plan
                rules = []
                for rule in spec.get("masks", ()):
                    mask = _holding(datasets, rule["selector"]).variables[rule["selector"]][:]
                    if mask.ndim == 3 and mask.shape[0] == 1:
                        mask = mask[0]
                    rules.append((take(orient(mask)), rule.get("minimum", float("-inf")),
                                  rule.get("maximum", float("inf")),
                                  rule.get("nonzero_only", False)))
                valid = remap.mask_ranges(values, rules)
                out, out_valid, totals = remap.apply_sum_plan(
                    source_index=index, values=values, valid=valid,
                    destination_shape=latitude.shape, split_n=n,
                    aggregation=aggregation)
                totals = dict(totals)
            totals["total_source_mass"] = full_total
            totals["unreachable_mass"] += full_total - window_total
            return out, out_valid, totals, used, aggregation

        weight_out = {}
        for field in fields:
            spec = row.variables[field]
            weight = spec.get("mass_weighted_by")
            if weight:
                # An intensive per-fire quantity (GFAS plume heights): the
                # model cell's emission-mass-weighted mean, sum(m h)/sum(m)
                # over the source cells it receives mass from, so a cell
                # several fires reach sees their mass-weighted height, and
                # one with no fire mass sees zero.
                mass = read(weight)
                values = read(field)
                known = np.isfinite(mass) & np.isfinite(values)
                product = np.where(known, mass * values, 0.0)
                out, out_valid, totals, used, aggregation = remapped(product, spec)
                # The weight counts only mass whose value is known, so a
                # fire without a height does not pull the mean towards 0.
                if (weight, field) not in weight_out:
                    weight_out[(weight, field)] = remapped(
                        np.where(known, mass, 0.0), row.variables[weight])[0]
                denominator = weight_out[(weight, field)]
                out = np.divide(out, denominator, out=np.zeros_like(out), where=denominator > 0)
                units = f"{spec['units']} ({weight}-mass-weighted mean)"
            else:
                out, out_valid, totals, used, aggregation = remapped(read(field), spec)
                units = spec.get("mass_units", spec["units"])
            outputs[field] = out
            receipts[field] = dict(
                totals, source_sha256=digest,
                units=units,
                cadence_s=row.time["cadence_s"], split_n=n,
                aggregation=aggregation,
                window=None if window is None else [
                    window[0].start, window[0].stop, window[1].start,
                    window[1].stop],
                max_used_distance_m=used, valid=out_valid)
    return outputs, receipts
