"""Training archive for the calibrated ensemble products: forecast against station report.

``python -m woof.ensemble.calibration archive ROOT [ROOT ...] --out DIR`` reads
the raw product frames of finished ensemble trees (``ROOT/<domain>/
ensemble-manifest.json``) and the land surface reports of the WIS2 archive
(:mod:`woof.obs.wis2`), and keeps one file per field, ``DIR/<field>.npz``, of
matched ``mean``, ``spread`` (ddof 1, as the product stores it) and
``observation``. That file is what ``fit --field <field>=DIR/<field>.npz``
takes. Running it again over more runs adds to the files: a row is one
(product file, station, valid time), kept once.

Matching, per frame:

* each station takes the grid point nearest to it (no interpolation); a station
  farther than 0.75 grid lengths from every point is outside the domain;
* the report nearest the valid time within the tolerance (default 10 minutes),
  the earlier one of two equally near;
* ``temperature2``, ``dewpoint2`` and ``wind10`` against the report's 2 m
  temperature, dewpoint and 10 m speed (K, K, m/s), with the reader's own
  quality screens;
* ``u10`` and ``v10`` against the report's speed and direction turned to the
  grid's axes, which needs the domain's COSALPHA and SINALPHA
  (``--grid DOMAIN=wrfinput_or_wrfout``);
* with that grid file's HGT, a station more than ``--max-height-difference``
  metres from the model terrain at its point is left out. Without it no height
  screen is applied.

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
COLUMNS = ("mean", "spread", "observation", "members", "valid_time", "station", "domain", "source_sha256")
NEAREST_GRID_LENGTHS = 0.75
EARTH_RADIUS_M = 6.370e6  # WRF's


def _time(text):
    return dt.datetime.strptime(str(text).replace("T", "_")[:19], "%Y-%m-%d_%H:%M:%S")


def _unit_vectors(latitude, longitude):
    latitude, longitude = np.radians(np.asarray(latitude, float)), np.radians(np.asarray(longitude, float))
    return np.stack([np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude),
                     np.sin(latitude)], axis=-1)


def nearest_points(latitude, longitude, station_latitude, station_longitude):
    """Flat grid index nearest each station, -1 where the station is outside the grid."""
    from scipy.spatial import cKDTree
    if min(latitude.shape) < 2:
        raise ValueError("station matching needs a grid of at least 2 x 2 points")
    points = _unit_vectors(latitude, longitude)
    spacing = max(float(np.median(np.linalg.norm(np.diff(points, axis=axis), axis=-1))) for axis in (0, 1))
    distance, index = cKDTree(points.reshape(-1, 3)).query(_unit_vectors(station_latitude, station_longitude))
    return np.where(distance <= NEAREST_GRID_LENGTHS * spacing, index, -1)


def station_box(latitude, longitude):
    """(south, north, west, east) of a grid, continuous across the date line (woof.obs.wis2.in_box)."""
    lon = np.radians(np.asarray(longitude, float))
    centre = math.degrees(math.atan2(float(np.sin(lon).mean()), float(np.cos(lon).mean())))
    relative = (np.asarray(longitude, float) - centre + 180.0) % 360.0 - 180.0
    return (float(latitude.min()) - 0.5, float(latitude.max()) + 0.5,
            centre + float(relative.min()) - 0.5, centre + float(relative.max()) + 0.5)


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
    out = {}
    with netCDF4.Dataset(path) as dataset:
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


def read_frames(roots, fields):
    """Every complete raw product frame under the roots, with the fields it has."""
    import netCDF4
    from woof.ensemble.calibration import _sha256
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
                    with netCDF4.Dataset(path) as dataset:
                        dataset.set_auto_mask(False)
                        values = {}
                        for field in fields:
                            if f"{field}_mean" not in dataset.variables or f"{field}_spread" not in dataset.variables:
                                continue
                            units = dataset.variables[f"{field}_mean"].units
                            if units != UNITS[field]:
                                raise ValueError(f"{path} stores {field} in {units}, not {UNITS[field]}")
                            values[field] = (np.asarray(dataset.variables[f"{field}_mean"][:], float),
                                             np.asarray(dataset.variables[f"{field}_spread"][:], float))
                        row = {"domain": manifest.parent.name, "sha256": _sha256(path),
                               "valid_time": _time(dataset.getncattr("valid_time")),
                               "members": int(dataset.getncattr("ensemble_members")),
                               "latitude": np.asarray(dataset.variables["XLAT"][:], float),
                               "longitude": np.asarray(dataset.variables["XLONG"][:], float), "fields": values}
                    yield row


def land_reports(root, times, box, tolerance, counts):
    """{valid time: the nearest report of each station}, one archive read over the whole period."""
    from woof.obs.wis2 import read_reports
    reports, found = read_reports(root, min(times) - tolerance, max(times) + tolerance, box, families=("land",))
    counts.update(found)
    stamped = sorted(reports, key=lambda report: (report.station, report.time))
    out = {}
    for time in times:
        target = np.datetime64(time, "s")
        best = {}
        for report in stamped:
            gap = abs((np.datetime64(report.time, "s") - target) / np.timedelta64(1, "s"))
            if gap <= tolerance.total_seconds() and (report.station not in best or gap < best[report.station][0]):
                best[report.station] = (gap, report)
        out[time] = [report for _, (_, report) in sorted(best.items())]
    return out


def match_frame(frame, reports, *, grid=None, max_height_difference=100.0, counts=None):
    """{field: {column: list}} of one frame's matched pairs."""
    counts = Counter() if counts is None else counts
    rows = {field: {column: [] for column in COLUMNS} for field in frame["fields"]}
    if not reports:
        return rows
    index = nearest_points(frame["latitude"], frame["longitude"],
                           [report.lat for report in reports], [report.lon for report in reports])
    for report, point in zip(reports, index):
        if point < 0:
            counts["outside_domain"] += 1
            continue
        cos_alpha = sin_alpha = None
        if grid is not None:
            height, cos_alpha, sin_alpha = (array.ravel()[point] for array in grid)
            if not abs(float(report.elev) - height) <= max_height_difference:  # NaN elevation fails
                counts["height_difference"] += 1
                continue
        for field, (mean, spread) in frame["fields"].items():
            if field in ("u10", "v10"):
                if cos_alpha is None:
                    continue
                value = observed(report, field, cos_alpha, sin_alpha)
            else:
                value = observed(report, field)
            mean_here, spread_here = mean.ravel()[point], spread.ravel()[point]
            if not (math.isfinite(value) and math.isfinite(mean_here) and math.isfinite(spread_here)):
                continue
            for column, item in zip(COLUMNS, (mean_here, spread_here, value, frame["members"],
                                              np.datetime64(frame["valid_time"], "s"), report.station,
                                              frame["domain"], frame["sha256"])):
                rows[field][column].append(item)
    return rows


def _columns(rows):
    types = {"mean": np.float64, "spread": np.float64, "observation": np.float64, "members": np.int32,
             "valid_time": "datetime64[s]", "station": str, "domain": str, "source_sha256": str}
    return {column: np.asarray(rows[column], dtype=types[column]) for column in COLUMNS}


def append_pairs(path, rows):
    """Merge matched rows into ``path``; a (source, station, valid time) already there is kept. Returns (added, total)."""
    path = Path(path)
    new = _columns(rows)
    old = None
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            old = {column: data[column] for column in COLUMNS}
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
                  max_height_difference=100.0, store=None, snapshot=None):
    """Match the roots' product frames with land reports and append to ``out``; returns the receipt.

    ``store`` is an opened WIS2 root group; left out, the archive is opened (at ``snapshot`` when given).
    """
    unknown = [field for field in fields if field not in FIELDS]
    if unknown:
        raise ValueError(f"no station observation is matched to {unknown}; fields are {', '.join(FIELDS)}")
    if not tolerance_minutes >= 0 or not max_height_difference >= 0:
        raise ValueError("the tolerance and the height difference cannot be negative")
    grid_files = dict(grid_files or {})
    frames = list(read_frames(roots, fields))
    if not frames:
        raise ValueError("the trees list no complete product frame")
    unused = sorted(set(grid_files) - {frame["domain"] for frame in frames})
    if unused:
        raise ValueError(f"--grid names {unused}, which no product frame has")
    if store is None:
        from woof.obs.wis2 import open_store
        store, snapshot = open_store(snapshot=snapshot)
    tolerance = dt.timedelta(minutes=float(tolerance_minutes))
    counts = Counter()
    groups = {}
    for frame in frames:
        groups.setdefault((frame["domain"], station_box(frame["latitude"], frame["longitude"])), []).append(frame)
    collected = {field: {column: [] for column in COLUMNS} for field in fields}
    skipped = {}
    grids = {}
    for (domain, box), members in groups.items():
        reports = land_reports(store, sorted({frame["valid_time"] for frame in members}), box, tolerance, counts)
        for frame in members:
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
                for column in COLUMNS:
                    collected[field][column] += rows[column]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    totals = {}
    for field, rows in collected.items():
        if rows["mean"]:
            added, total = append_pairs(out / f"{field}.npz", rows)
            totals[field] = {"added": added, "pairs": total}
    receipt = {"schema": SCHEMA, "roots": [str(root) for root in roots], "frames": len(frames),
               "fields": totals, "skipped": skipped, "tolerance_minutes": float(tolerance_minutes),
               "max_height_difference_m": float(max_height_difference),
               "height_screened_domains": sorted({key[0] for key in grids}),
               "wis2_snapshot": snapshot, "report_counts": dict(sorted(counts.items()))}
    (out / "archive.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt
