#!/usr/bin/env python3
"""A coupled run's SST cold wake along a storm track (X1 / H1; any hex run with an SST in its history).

    python components/hex/tools/coupled_ocean_wake.py --run RUN_DIR --track TRACK.csv \
        [--cells OCEAN_INIT.nc] [--box 8 31 -98 -60] [--start 2022-09-24_00] [--end 2022-09-28_19] \
        [--at 2022-09-29_00] [--near-km 200] [--far-km 500] [--basin storm|box] [--grid GRID.nc] [--json out.json]

``TRACK.csv``: one fix per line, ``YYYYMMDDHH,lat,lon`` (degrees, east positive), e.g. converted from an
NHC b-deck (not shipped). The fixes from ``--start`` to ``--end`` are interpolated to hourly points. Each
water cell in the ``--box`` (``--cells``: an ocean init with the X1 cell map, the coupled cells only; else
the history's ``xland == 2`` cells) gets its SST change between the first history after the start and the
history at ``--at``; cells within ``--near-km`` of the track are on track, cells farther than ``--far-km``
are the off-track reference in the same box. Prints (and writes) the on-track mean, minimum and
right-of-track mean, the off-track mean and spread, the on-minus-off difference and its standard error, and
the storm's own centre (the diag ``mslp`` minimum in the box) for context.

The off-track reference is the storm's own basin (``--basin storm``, the default): the box's water cells
joined to an on-track cell by a chain of water cells in the box that share an edge of the mesh (the mesh's
``cellsOnCell``, from the history or ``--grid``). Land therefore separates basins, as in the IHO's *Limits of
Oceans and Seas* (S-23), where the Atlantic and the Pacific meet along the Central American coast. For an
Atlantic storm in the default box this drops the East Pacific cells south of Mexico and Central America
(the box's south-west corner), whose SST changes under a different atmosphere and a shallow thermocline,
not the storm. ``--basin box`` keeps every water cell in the box (the reference before this rule). The
output records the rule, the cells it kept and dropped, and the whole-box difference beside the basin's.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

R_EARTH_KM = 6371.229


def _time(text: str) -> datetime:
    text = text.replace("_", "").replace("-", "").replace(":", "").replace(".", "")
    return datetime.strptime(text[:10], "%Y%m%d%H")


def read_track(path, start: datetime, end: datetime) -> np.ndarray:
    """Hourly (lat, lon) from the CSV's fixes between ``start`` and ``end``."""
    fixes = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t, lat, lon = line.split(",")[:3]
        fixes.append((_time(t.strip()), float(lat), float(lon)))
    fixes.sort()
    points = []
    t = start
    while t <= end:
        for (t0, a0, o0), (t1, a1, o1) in zip(fixes, fixes[1:]):
            if t0 <= t <= t1:
                w = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                points.append((a0 + w * (a1 - a0), o0 + w * (o1 - o0)))
                break
        t += timedelta(hours=1)
    if not points:
        raise SystemExit("no track fixes between --start and --end")
    return np.asarray(points)


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def distance_km(lat, lon, plat, plon) -> np.ndarray:
    """Great-circle distance (km) from each cell to each point: (ncells, npoints)."""
    dot = np.clip(_xyz(lat, lon) @ _xyz(plat, plon).T, -1.0, 1.0)
    return R_EARTH_KM * np.arccos(dot)


def _histories(run: Path):
    files = sorted(glob.glob(str(run / "history.*.nc")))
    if not files:
        raise SystemExit(f"no history.*.nc in {run}")
    return [(datetime.strptime(Path(f).name[8:21], "%Y-%m-%d_%H"), f) for f in files]


BASIN_RULES = {
    "storm": "the box's water cells joined to an on-track cell through water cells in the box that share a mesh "
             "edge (cellsOnCell): land separates basins (IHO S-23)",
    "box": "every water cell in the box",
}


def storm_basin(cells_on_cell, n_edges_on_cell, members, seeds) -> np.ndarray:
    """Which ``members`` (mesh cell indices) are joined to a ``seeds`` cell through members sharing an edge.

    ``cells_on_cell`` is MPAS's 1-based neighbour table (0: no neighbour), ``n_edges_on_cell`` its row lengths.
    Returns a boolean over ``members``."""
    members = np.asarray(members, dtype=np.int64)
    coc = np.asarray(cells_on_cell, dtype=np.int64) - 1
    nedges = np.asarray(n_edges_on_cell, dtype=np.int64)
    slot = np.full(coc.shape[0], -1, dtype=np.int64)
    slot[members] = np.arange(members.size)
    keep = np.zeros(members.size, dtype=bool)
    stack = [int(c) for c in np.asarray(seeds, dtype=np.int64) if slot[c] >= 0]
    keep[[slot[c] for c in stack]] = True
    while stack:
        c = stack.pop()
        for n in coc[c, :nedges[c]]:
            if n >= 0 and slot[n] >= 0 and not keep[slot[n]]:
                keep[slot[n]] = True
                stack.append(int(n))
    return keep


def _difference(on, off):
    diff = float(on.mean() - off.mean()) if on.size and off.size else math.nan
    se = float(math.sqrt(on.var(ddof=1) / on.size + off.var(ddof=1) / off.size)) if on.size > 1 and off.size > 1 \
        else math.nan
    return diff, se


def wake(run, track, *, cells_init=None, box=(8.0, 31.0, -98.0, -60.0), start="2022-09-24_00",
         end="2022-09-28_19", at="2022-09-29_00", near_km=200.0, far_km=500.0, grid=None, basin="storm") -> dict:
    if basin not in BASIN_RULES:
        raise SystemExit(f"--basin {basin}: not one of {', '.join(BASIN_RULES)}")
    import netCDF4
    run = Path(run)
    start_t, end_t, at_t = _time(start), _time(end), _time(at)
    hist = _histories(run)
    ref_file = next(f for t, f in hist if t > start_t)
    end_file = next((f for t, f in hist if t == at_t), None)
    if end_file is None:
        raise SystemExit(f"no history at {at} in {run}")
    with netCDF4.Dataset(ref_file) as d0, netCDF4.Dataset(end_file) as d1:
        sst0 = np.asarray(d0["sst"][0], dtype=np.float64)
        sst1 = np.asarray(d1["sst"][0], dtype=np.float64)
        water = np.asarray(d1["xland"][0]) >= 1.5
        lat = lon = coc = nedges = None
        for d in (d0, d1):
            if "latCell" in d.variables:
                lat, lon = np.degrees(np.asarray(d["latCell"][:])), np.degrees(np.asarray(d["lonCell"][:]))
            if "cellsOnCell" in d.variables and "nEdgesOnCell" in d.variables:
                coc, nedges = np.asarray(d["cellsOnCell"][:]), np.asarray(d["nEdgesOnCell"][:])
    if (lat is None or (basin == "storm" and coc is None)) and grid is not None:
        with netCDF4.Dataset(grid) as g:
            if lat is None:
                lat, lon = np.degrees(np.asarray(g["latCell"][:])), np.degrees(np.asarray(g["lonCell"][:]))
            if basin == "storm" and coc is None and "cellsOnCell" in g.variables and "nEdgesOnCell" in g.variables:
                coc, nedges = np.asarray(g["cellsOnCell"][:]), np.asarray(g["nEdgesOnCell"][:])
    if lat is None:
        raise SystemExit("the history has no latCell/lonCell: pass --grid")
    if basin == "storm" and coc is None:
        raise SystemExit("--basin storm needs the mesh's cellsOnCell and nEdgesOnCell: pass --grid (or --basin box)")
    if basin == "storm" and coc.shape[0] != lat.size:
        raise SystemExit(f"the mesh's cellsOnCell has {coc.shape[0]} cells but the history has {lat.size}: "
                         "--grid must be the run's mesh")
    lon = (lon + 180.0) % 360.0 - 180.0
    coupled = water.copy()
    if cells_init is not None:
        with netCDF4.Dataset(cells_init) as d:
            coupled[:] = False
            coupled[np.asarray(d["woofAtmosphereCell"][:], dtype=np.int64)] = True
            coupled &= water
    inbox = (lat >= box[0]) & (lat <= box[1]) & (lon >= box[2]) & (lon <= box[3]) & coupled
    pts = read_track(track, start_t, end_t)
    dist = distance_km(lat[inbox], lon[inbox], pts[:, 0], pts[:, 1])
    dmin = dist.min(axis=1)
    near, far = dmin <= near_km, dmin > far_km
    dsst = (sst1 - sst0)[inbox]
    # right of the track: the side the storm's motion has on its right (the nearest hourly point's heading)
    k = dist.argmin(axis=1)
    k1 = np.clip(k + 1, 1, len(pts) - 1)
    heading = _xyz(pts[k1, 0], pts[k1, 1]) - _xyz(pts[k1 - 1, 0], pts[k1 - 1, 1])
    up = _xyz(pts[k, 0], pts[k, 1])
    side = np.einsum("ij,ij->i", np.cross(heading, up), _xyz(lat[inbox], lon[inbox]) - up)
    right = near & (side > 0)
    left = near & (side <= 0)
    cells = np.flatnonzero(inbox)
    in_basin = storm_basin(coc, nedges, cells, cells[near]) if basin == "storm" else np.ones(cells.size, bool)
    box_diff, box_se = _difference(dsst[near], dsst[far])
    far_box = far
    far = far & in_basin
    on, off = dsst[near], dsst[far]
    diff, se = _difference(on, off)
    out = {
        "run": str(run), "reference": Path(ref_file).name, "at": Path(end_file).name, "box": list(box),
        "track_points": int(len(pts)), "near_km": near_km, "far_km": far_km,
        "basin": basin, "basin_rule": BASIN_RULES[basin],
        "basin_cells": int(in_basin.sum()), "box_cells": int(cells.size),
        "off_track_cells_outside_basin": int((far_box & ~in_basin).sum()),
        "on_track_cells": int(on.size), "off_track_cells": int(off.size),
        "on_track_mean_k": float(on.mean()) if on.size else math.nan,
        "on_track_min_k": float(on.min()) if on.size else math.nan,
        "on_track_right_mean_k": float(dsst[right].mean()) if right.any() else math.nan,
        "on_track_left_mean_k": float(dsst[left].mean()) if left.any() else math.nan,
        "off_track_mean_k": float(off.mean()) if off.size else math.nan,
        "off_track_std_k": float(off.std(ddof=1)) if off.size > 1 else math.nan,
        "off_track_p05_k": float(np.percentile(off, 5)) if off.size else math.nan,
        "on_minus_off_k": diff, "on_minus_off_se_k": se,
        "box_off_track_mean_k": float(dsst[far_box].mean()) if far_box.any() else math.nan,
        "box_on_minus_off_k": box_diff, "box_on_minus_off_se_k": box_se,
        "cells_cooled_1k": int((dsst <= -1.0).sum()), "cells_cooled_05k": int((dsst <= -0.5).sum()),
    }
    out["centres"] = storm_centres(run, box, start_t, at_t, lat, lon)
    return out


def storm_centres(run: Path, box, start_t, end_t, lat, lon) -> list:
    """The diag ``mslp`` minimum in the box every 6 h (the model storm's centre), for context."""
    import netCDF4
    inbox = (lat >= box[0]) & (lat <= box[1]) & (lon >= box[2]) & (lon <= box[3])
    out = []
    for f in sorted(glob.glob(str(run / "diag.*.nc"))):
        t = datetime.strptime(Path(f).name[5:18], "%Y-%m-%d_%H")
        if t < start_t or t > end_t or t.hour % 6:
            continue
        with netCDF4.Dataset(f) as d:
            if "mslp" not in d.variables:
                continue
            p = np.asarray(d["mslp"][0], dtype=np.float64)
        i = np.flatnonzero(inbox)[int(np.argmin(p[inbox]))]
        out.append({"time": t.strftime("%Y%m%d%H"), "lat": round(float(lat[i]), 2), "lon": round(float(lon[i]), 2),
                    "mslp_hpa": round(float(p[i]) / 100.0, 1)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--track", required=True, type=Path)
    ap.add_argument("--cells", type=Path, default=None)
    ap.add_argument("--grid", type=Path, default=None, help="latCell/lonCell when the history lacks them")
    ap.add_argument("--box", type=float, nargs=4, default=(8.0, 31.0, -98.0, -60.0),
                    metavar=("LAT0", "LAT1", "LON0", "LON1"))
    ap.add_argument("--start", default="2022-09-24_00")
    ap.add_argument("--end", default="2022-09-28_19")
    ap.add_argument("--at", default="2022-09-29_00")
    ap.add_argument("--near-km", type=float, default=200.0)
    ap.add_argument("--far-km", type=float, default=500.0)
    ap.add_argument("--basin", choices=tuple(BASIN_RULES), default="storm",
                    help="off-track reference: the storm's own basin (default) or the whole box")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    out = wake(a.run, a.track, cells_init=a.cells, box=tuple(a.box), start=a.start, end=a.end, at=a.at,
               near_km=a.near_km, far_km=a.far_km, grid=a.grid, basin=a.basin)
    text = json.dumps(out, indent=1)
    print(text)
    if a.json:
        a.json.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
