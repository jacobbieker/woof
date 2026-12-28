"""Training archive for the calibrated ensemble products: forecast against station report.

``python -m woof.ensemble.calibration archive ROOT [ROOT ...] --out DIR`` reads
the raw product frames of finished ensemble trees (``ROOT/<domain>/
ensemble-manifest.json``) and the land surface reports of the WIS2 archive
(:mod:`woof.obs.wis2`), and keeps one file per field, ``DIR/<field>.npz``, of
matched ``mean``, ``spread`` (ddof 1, as the product stores it) and
``observation``. That file is what ``fit --field <field>=DIR/<field>.npz``
takes. Running it again over more runs adds to the files: a row is one
(product file, station, valid time), kept once. A file's rows of one domain
all carry the same height screen (column ``height_limit``, metres, NaN for
none): a run that would screen them differently, or add to a file that does
not record it, is refused, naming the file and
the domain, before anything is read or written.

Matching, per frame:

* each station takes the grid point nearest to it (no interpolation); a station
  farther than 0.75 grid lengths from every point is outside the domain;
* for each field, the station's report nearest the valid time within the
  tolerance (default 10 minutes) that has the value, the earlier one of two
  equally near;
* ``temperature2``, ``dewpoint2`` and ``wind10`` against the report's 2 m
  temperature, dewpoint and 10 m speed (K, K, m/s), with the reader's own
  quality screens;
* ``u10`` and ``v10`` against the report's speed and direction turned to the
  grid's axes, which needs the domain's COSALPHA and SINALPHA
  (``--grid DOMAIN=wrfinput_or_wrfout``);
* with that grid file's HGT, a station more than ``--max-height-difference``
  metres from the model terrain at its point is left out. Without it no height
  screen is applied.

Frames are read in windows of ``--window-hours`` (default 24), so a long period
holds one window of reports and frames at a time; the pairs are those of one
read. Each window reads the store's whole time and position columns again.

The archive holds station identifiers and observations. Keep it outside any
source tree.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

SCHEMA = "woof-ensemble-calibration.training.v1"
FIELDS = ("temperature2", "dewpoint2", "wind10", "u10", "v10")
UNITS = {"temperature2": "K", "dewpoint2": "K", "wind10": "m s-1", "u10": "m s-1", "v10": "m s-1"}
COLUMNS = ("mean", "spread", "observation", "members", "valid_time", "station", "domain", "source_sha256",
           "height_limit")
NEAREST_GRID_LENGTHS = 0.75
EARTH_RADIUS_M = 6.370e6  # WRF's


def _time(text):
    return dt.datetime.strptime(str(text).replace("T", "_")[:19], "%Y-%m-%d_%H:%M:%S")


def _unit_vectors(latitude, longitude):
    latitude, longitude = np.radians(np.asarray(latitude, float)), np.radians(np.asarray(longitude, float))
    return np.stack([np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude),
                     np.sin(latitude)], axis=-1)


def _spacing_chord(points):
    """The grid spacing on the unit sphere: the larger of the two median neighbour distances."""
    if min(points.shape[:2]) < 2:
        raise ValueError("station matching needs a grid of at least 2 x 2 points")
    return max(float(np.median(np.linalg.norm(np.diff(points, axis=axis), axis=-1))) for axis in (0, 1))


def nearest_points(latitude, longitude, station_latitude, station_longitude):
    """Flat grid index nearest each station, -1 where the station is outside the grid."""
    from scipy.spatial import cKDTree
    points = _unit_vectors(latitude, longitude)
    spacing = _spacing_chord(points)
    distance, index = cKDTree(points.reshape(-1, 3)).query(_unit_vectors(station_latitude, station_longitude))
    return np.where(distance <= NEAREST_GRID_LENGTHS * spacing, index, -1)


def station_box(latitude, longitude):
    """(south, north, west, east) holding every station :func:`nearest_points` could accept.

    The padding is the matching distance of this grid, widened in longitude by
    the latitude. Continuous across the date line (woof.obs.wis2.in_box).
    """
    latitude, longitude = np.asarray(latitude, float), np.asarray(longitude, float)
    chord = NEAREST_GRID_LENGTHS * _spacing_chord(_unit_vectors(latitude, longitude))
    reach = 2.0 * math.asin(min(1.0, chord / 2.0))
    pad = math.degrees(reach) + 1e-6
    south, north = float(latitude.min()) - pad, float(latitude.max()) + pad
    lon = np.radians(longitude)
    centre = math.degrees(math.atan2(float(np.sin(lon).mean()), float(np.cos(lon).mean())))
    if south <= -90.0 or north >= 90.0:  # a circle round the pole holds every longitude
        return max(south, -90.0), min(north, 90.0), centre - 180.0, centre + 180.0
    relative = (longitude - centre + 180.0) % 360.0 - 180.0
    widest = math.radians(float(np.abs(latitude).max()))
    pad_longitude = math.degrees(math.asin(min(1.0, math.sin(reach) / math.cos(widest)))) + 1e-6
    return south, north, centre + float(relative.min()) - pad_longitude, centre + float(relative.max()) + pad_longitude


def observed(report, field, cos_alpha=1.0, sin_alpha=0.0):
    """The report's value of a product field; NaN where the report lacks it."""
    if field == "temperature2":
        return float(report.t[0])
    if field == "dewpoint2":
        return float(report.td[0])
    speed = float(report.spd[0])
    if field == "wind10":
        return speed
    direction = math.radians(float(report.wdir[0]))  # the direction the wind comes from
    east, north = -speed * math.sin(direction), -speed * math.cos(direction)
    # WRF turns grid to earth with U = u cos a - v sin a, V = v cos a + u sin a; this is its inverse.
    if field == "u10":
        return east * cos_alpha + north * sin_alpha
    return north * cos_alpha - east * sin_alpha


def read_grid(path, latitude, longitude):
    """(HGT, COSALPHA, SINALPHA) of a domain's wrfinput or wrfout, checked against the product grid."""
    import netCDF4
    from woof.io.netcdf_serialization import netcdf4_session
    out = {}
    with netcdf4_session(), netCDF4.Dataset(path) as dataset:
        dataset.set_auto_mask(False)
        for name in ("XLAT", "XLONG", "HGT", "COSALPHA", "SINALPHA"):
            if name not in dataset.variables:
                raise ValueError(f"grid file {path} has no {name}")
            array = np.asarray(dataset.variables[name][:], float)
            out[name] = array[0] if array.ndim == 3 else array
    if (out["XLAT"].shape != latitude.shape or not np.allclose(out["XLAT"], latitude, atol=1e-3)
            or not np.allclose((out["XLONG"] - longitude + 180.0) % 360.0, 180.0, atol=1e-3)):
        raise ValueError(f"grid file {path} is on another grid than the products")
    return out["HGT"], out["COSALPHA"], out["SINALPHA"]


def list_frames(roots, fields):
    """Every complete raw product file under the roots, without its field arrays."""
    import netCDF4
    from woof.io.netcdf_serialization import netcdf4_session
    for root in map(Path, roots):
        manifests = sorted(root.glob("*/ensemble-manifest.json"))
        if not manifests:
            raise ValueError(f"{root} has no <domain>/ensemble-manifest.json")
        for manifest in manifests:
            for frame in json.loads(manifest.read_text(encoding="utf-8")).get("frames", ()):
                if frame.get("status") != "complete":
                    continue
                for relative in frame.get("products", ()):
                    if not str(relative).endswith(".nc"):
                        continue
                    path = root / relative
                    with netcdf4_session(), netCDF4.Dataset(path) as dataset:
                        dataset.set_auto_mask(False)
                        present = []
                        for field in fields:
                            if f"{field}_mean" not in dataset.variables or f"{field}_spread" not in dataset.variables:
                                continue
                            units = dataset.variables[f"{field}_mean"].units
                            if units != UNITS[field]:
                                raise ValueError(f"{path} stores {field} in {units}, not {UNITS[field]}")
                            present.append(field)
                        entry = {"path": path, "domain": manifest.parent.name, "present": tuple(present),
                                 "valid_time": _time(dataset.getncattr("valid_time")),
                                 "box": station_box(dataset.variables["XLAT"][:], dataset.variables["XLONG"][:])}
                    yield entry


def read_frame(entry):
    """The arrays of one :func:`list_frames` entry."""
    import netCDF4
    from woof.io.netcdf_serialization import netcdf4_session
    from woof.ensemble.calibration import _sha256
    with netcdf4_session(), netCDF4.Dataset(entry["path"]) as dataset:
        dataset.set_auto_mask(False)
        array = lambda name: np.asarray(dataset.variables[name][:], float)  # noqa: E731
        return {"domain": entry["domain"], "valid_time": entry["valid_time"], "sha256": _sha256(entry["path"]),
                "members": int(dataset.getncattr("ensemble_members")),
                "latitude": array("XLAT"), "longitude": array("XLONG"),
                "fields": {field: (array(f"{field}_mean"), array(f"{field}_spread")) for field in entry["present"]}}


def windows(entries, hours):
    """``entries`` in time order, cut where a window would span more than ``hours``."""
    span = dt.timedelta(hours=float(hours))
    batch = []
    for entry in sorted(entries, key=lambda entry: entry["valid_time"]):
        if batch and entry["valid_time"] - batch[0]["valid_time"] > span:
            yield batch
            batch = []
        batch.append(entry)
    if batch:
        yield batch


def land_reports(root, times, box, tolerance, counts):
    """{valid time: per station, its reports within the tolerance, nearest first}."""
    from woof.obs.wis2 import read_reports
    reports, found = read_reports(root, min(times) - tolerance, max(times) + tolerance, box, families=("land",))
    counts.update(found)
    stamped = sorted(reports, key=lambda report: (report.station, report.time))
    stamps = np.array([report.time for report in stamped], "datetime64[s]").astype(np.int64)
    out = {}
    for time in times:
        gaps = np.abs(stamps - np.datetime64(time, "s").astype(np.int64))
        best = {}
        for n in np.flatnonzero(gaps <= tolerance.total_seconds()):
            best.setdefault(stamped[n].station, []).append((int(gaps[n]), int(n)))
        out[time] = [[stamped[n] for _, n in sorted(best[station])] for station in sorted(best)]
    return out


def match_frame(frame, stations, *, grid=None, max_height_difference=100.0, counts=None):
    """{field: {column: list}} of one frame's matched pairs; ``stations`` as :func:`land_reports` gives them."""
    counts = Counter() if counts is None else counts
    rows = {field: {column: [] for column in COLUMNS} for field in frame["fields"]}
    if not stations:
        return rows
    index = nearest_points(frame["latitude"], frame["longitude"],
                           [reports[0].lat for reports in stations], [reports[0].lon for reports in stations])
    limit = math.nan if grid is None else float(max_height_difference)
    for reports, point in zip(stations, index):
        if point < 0:
            counts["outside_domain"] += 1
            continue
        cos_alpha = sin_alpha = None
        if grid is not None:
            height, cos_alpha, sin_alpha = (array.ravel()[point] for array in grid)
            screened = [report for report in reports
                        if abs(float(report.elev) - height) <= max_height_difference]  # NaN elevation fails
            if not screened:
                counts["height_difference"] += 1
                continue
        else:
            screened = reports
        for field, (mean, spread) in frame["fields"].items():
            if field in ("u10", "v10") and cos_alpha is None:
                continue
            mean_here, spread_here = mean.ravel()[point], spread.ravel()[point]
            if not (math.isfinite(mean_here) and math.isfinite(spread_here)):
                counts[f"{field}_no_forecast_value"] += 1
                continue
            for report in screened:
                value = (observed(report, field, cos_alpha, sin_alpha) if field in ("u10", "v10")
                         else observed(report, field))
                if math.isfinite(value):
                    break
            else:
                counts[f"{field}_not_reported"] += 1
                continue
            if report is not reports[0]:
                counts[f"{field}_from_a_farther_report"] += 1
            for column, item in zip(COLUMNS, (mean_here, spread_here, value, frame["members"],
                                              np.datetime64(frame["valid_time"], "s"), report.station,
                                              frame["domain"], frame["sha256"], limit)):
                rows[field][column].append(item)
    return rows


def _columns(rows):
    types = {"mean": np.float64, "spread": np.float64, "observation": np.float64, "members": np.int32,
             "valid_time": "datetime64[s]", "station": str, "domain": str, "source_sha256": str,
             "height_limit": np.float64}
    return {column: np.asarray(rows[column], dtype=types[column]) for column in COLUMNS}


def _read_pairs(path):
    """A file's columns. One written without ``height_limit`` cannot say how it was screened."""
    with np.load(path, allow_pickle=False) as data:
        if "height_limit" not in data.files:
            raise ValueError(f"{path} was written before the height screen of each pair was recorded, so its "
                             "pairs cannot be told apart. Next: use a new --out")
        return {column: data[column] for column in COLUMNS}


def _screen_name(limit):
    return "no height screen" if math.isnan(limit) else f"a {limit:g} m height screen"


def refuse_mixed_screens(out, entries, fields, grid_files, max_height_difference):
    """Refuse a run whose height screen differs from that of pairs already in ``out``, by name."""
    problems = []
    for field in fields:
        path = Path(out) / f"{field}.npz"
        if not path.exists():
            continue
        old = _read_pairs(path)
        for domain in sorted({entry["domain"] for entry in entries if field in entry["present"]}):
            if domain not in grid_files and field in ("u10", "v10"):
                continue  # nothing is added without a grid file
            limit = float(max_height_difference) if domain in grid_files else math.nan
            have = old["height_limit"][old["domain"] == domain]
            other = have[~((have == limit) | (np.isnan(have) & math.isnan(limit)))]
            if other.size:
                problems.append(f"{path} holds {other.size} {domain} pairs added with "
                                f"{_screen_name(float(other[0]))}; this run has {_screen_name(limit)}")
    if problems:
        raise ValueError("; ".join(problems) + ". Next: use a new --out, or repeat the earlier "
                         "--grid and --max-height-difference")


def append_pairs(path, rows):
    """Merge matched rows into ``path``; a (source, station, valid time) already there is kept. Returns (added, total)."""
    path = Path(path)
    new = _columns(rows)
    old = _read_pairs(path) if path.exists() else None
    merged = new if old is None else {column: np.concatenate([old[column], new[column]]) for column in COLUMNS}
    seen, keep = set(), []
    for n, key in enumerate(zip(merged["source_sha256"].tolist(), merged["station"].tolist(),
                                merged["valid_time"].astype(np.int64).tolist())):
        if key not in seen:
            seen.add(key)
            keep.append(n)
    merged = {column: merged[column][keep] for column in COLUMNS}
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as handle:
        np.savez_compressed(handle, **merged)
    partial.replace(path)
    return len(keep) - (0 if old is None else len(old["mean"])), len(keep)


def build_archive(roots, out, *, fields=FIELDS, grid_files=None, tolerance_minutes=10.0,
                  max_height_difference=100.0, store=None, snapshot=None, window_hours=24.0):
    """Match the roots' product frames with land reports and append to ``out``; returns the receipt.

    ``store`` is an opened WIS2 root group; left out, the archive is opened (at ``snapshot`` when given).
    """
    unknown = [field for field in fields if field not in FIELDS]
    if unknown:
        raise ValueError(f"no station observation is matched to {unknown}; fields are {', '.join(FIELDS)}")
    if not tolerance_minutes >= 0 or not max_height_difference >= 0:
        raise ValueError("the tolerance and the height difference cannot be negative")
    if not window_hours >= 0:
        raise ValueError("the read window cannot be negative")
    grid_files = dict(grid_files or {})
    frames = list(list_frames(roots, fields))
    if not frames:
        raise ValueError("the trees list no complete product frame")
    unused = sorted(set(grid_files) - {frame["domain"] for frame in frames})
    if unused:
        raise ValueError(f"--grid names {unused}, which no product frame has")
    refuse_mixed_screens(out, frames, fields, grid_files, max_height_difference)
    if store is None:
        from woof.obs.wis2 import open_store
        store, snapshot = open_store(snapshot=snapshot)
    tolerance = dt.timedelta(minutes=float(tolerance_minutes))
    counts = Counter()
    groups = {}
    for frame in frames:
        groups.setdefault((frame["domain"], frame["box"]), []).append(frame)
    collected = {field: [] for field in fields}
    skipped = {}
    grids = {}
    reads = 0
    for (domain, box), members in groups.items():
        for window in windows(members, window_hours):
            reports = land_reports(store, sorted({entry["valid_time"] for entry in window}), box, tolerance, counts)
            reads += 1
            for entry in window:
                frame = read_frame(entry)
                grid = None
                if domain in grid_files:
                    # Every distinct grid is checked against the file: two roots may share a domain name.
                    key = (domain, frame["latitude"].tobytes(), frame["longitude"].tobytes())
                    if key not in grids:
                        grids[key] = read_grid(grid_files[domain], frame["latitude"], frame["longitude"])
                    grid = grids[key]
                for field in ("u10", "v10"):
                    if field in frame["fields"] and grid is None:
                        skipped[f"{domain} {field}"] = "no --grid file to turn the wind to the grid's axes"
                matched = match_frame(frame, reports[frame["valid_time"]], grid=grid,
                                      max_height_difference=max_height_difference, counts=counts)
                for field, rows in matched.items():
                    if rows["mean"]:
                        collected[field].append(_columns(rows))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    totals = {}
    for field, parts in collected.items():
        if parts:
            rows = {column: np.concatenate([part[column] for part in parts]) for column in COLUMNS}
            added, total = append_pairs(out / f"{field}.npz", rows)
            totals[field] = {"added": added, "pairs": total}
    receipt = {"schema": SCHEMA, "roots": [str(root) for root in roots], "frames": len(frames),
               "fields": totals, "skipped": skipped, "tolerance_minutes": float(tolerance_minutes),
               "max_height_difference_m": float(max_height_difference),
               "height_screened_domains": sorted({key[0] for key in grids}), "reads": reads,
               "wis2_snapshot": snapshot, "report_counts": dict(sorted(counts.items()))}
    (out / "archive.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt
