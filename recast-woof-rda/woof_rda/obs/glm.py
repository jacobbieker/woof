"""GOES GLM lightning for the 4dvar engine over any area GLM sees (fork; "RDA anywhere", item A7).

``woof rda build-glm`` writes the file the engine's lightning term reads (``goes<N>_glm_fed_<t0>.npz``: the GLM
term's ``bin_start_epoch``, ``fed_5min_10km``, ``lat_centers``, ``lon_centers``, the schema of
:func:`woof_rda.obs.mtg.build_li`) from the GLM L2 LCFA flashes of GOES-East or GOES-West.  The flashes are read
from the Source Cooperative ``bkr/geo`` point store of each satellite (``goes<N>_l2_points``, groups
``glm_lcfa*``, materialised from NOAA Open Data; anonymous, read-only, a local mirror through
``$WOOF_GEO_ROOT``).  These point stores sit outside ``bkr/geo/virtualized/``: the user allowed them for GLM
only (2026-12-15), because ``virtualized/`` has no GLM product; every other GOES product still comes only from
``virtualized/``.  Only good-quality flashes (``flash_quality_flag`` 0) count.  A flash lights every 10 km
cell within the radius of a disc of its ``flash_area`` (and always its centroid's cell), once per 5-minute bin:
the MTG LI builder's flash extent density, with GLM's area in place of LI's footprint.

``bkr/obs`` also has ``goes_glm_grid_{east,west}`` (0.1 degree, 5-minute GLM grids), but only over CONUS
(20-55N, 130-60W) and only from autumn 2026, so this builder reads the full-disk flashes instead.

Without ``--satellite`` the GLMs that see the area's centre within :data:`GLM_MAX_ZENITH_DEG` are tried
nearest-nadir first; one with no file in the window gives way to the next.  An area no GLM sees is refused by
name: there MTG LI (``woof rda build-mtg li``) may see it, and over east Asia and the west Pacific the only
geostationary lightning imager is FY-4's LMI, which has no store in ``bkr`` (no lightning term there).  The
satellite of each slot is the one operational at t0 (GOES-19 East from 2025-04-07, GOES-16 before; GOES-18 West
from 2023-01-04, GOES-17 before), as in :mod:`woof_rda.obs.geo_wv`.

Under the any-area recipes (``mtg_li_lightning: true``) the engine reads an MTG LI file when one is in the
directory and this file otherwise; under upstream's CONUS recipes (``goes_glm_lightning: true``) it reads this
file directly.
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..errors import MissingDataError, RefusedInputError
from .mtg import FED_BIN_S, _ChunkedSorted, fed_grid, flash_extent_density

#: GLM's field of view is 16 x 16 degrees (8 degrees either side of nadir); 8 degrees off nadir is 66.9 degrees
#: of zenith on the ground, the circle inside that square.  Coverage and the builder use it as GLM's limb.
GLM_MAX_NADIR_DEG = 8.0
GLM_MAX_ZENITH_DEG = 66.9
GLM_GROUP_PREFIX = "glm_lcfa"
#: LCFA files are 20 s long; a flash's offset from its file's ``time_offset_reference`` runs from -5 to 20 s.
FILE_SPAN_S = 20.0
FLASH_LEAD_S = 5.0
_NAT = np.iinfo(np.int64).min


@dataclass(frozen=True)
class Glm:
    """One GLM the builder can read."""

    key: str
    label: str
    sub_lon: float


GLMS: Tuple[Glm, ...] = (
    Glm("goes-east", "GOES-East GLM", -75.2),
    Glm("goes-west", "GOES-West GLM", -137.2),
)
GLM_KEYS = tuple(g.key for g in GLMS)


def glm(key: str) -> Glm:
    for g in GLMS:
        if g.key == key:
            return g
    raise RefusedInputError(f"INVALID --satellite {key!r}: one of {', '.join(GLM_KEYS)}")


def satellite_number(g: Glm, t0: dt.datetime) -> int:
    """The GOES satellite of ``g``'s slot at ``t0`` (module docstring)."""
    from .geo_wv import _GOES_EAST_19, _GOES_WEST_18

    if g.key == "goes-east":
        return 19 if t0 >= _GOES_EAST_19 else 16
    return 18 if t0 >= _GOES_WEST_18 else 17


def rank(area) -> List[Tuple[float, Glm]]:
    """The GLMs that see ``area``'s centre within :data:`GLM_MAX_ZENITH_DEG`, nearest nadir first."""
    from ..coverage import satellite_zenith_deg

    out = []
    for g in GLMS:
        z = satellite_zenith_deg(area.center_lat, area.center_lon, g.sub_lon)
        if z <= GLM_MAX_ZENITH_DEG:
            out.append((round(z, 1), g))
    return sorted(out, key=lambda zg: zg[0])


def _not_seen(area) -> str:
    """Why no GLM sees ``area``, naming the lightning sensors that do or would (module docstring)."""
    from ..coverage import _limb_zenith, satellite_zenith_deg

    zen = ", ".join(f"{g.label} {satellite_zenith_deg(area.center_lat, area.center_lon, g.sub_lon):.1f}"
                    for g in GLMS)
    msg = (f"NO GOES GLM sees {area.spec} (zenith at its centre: {zen} deg; GLM's limit "
           f"{GLM_MAX_ZENITH_DEG} deg)")
    if satellite_zenith_deg(area.center_lat, area.center_lon, 0.0) <= _limb_zenith():
        return msg + "; MTG LI sees it: `woof rda build-mtg li`"
    if abs(area.center_lat) > 60.0:
        return msg + "; no geostationary lightning imager sees the polar regions"
    return (msg + "; over east Asia and the west Pacific the only geostationary lightning imager is FY-4's LMI, "
            "which has no store in bkr, so the 4dvar engine has no lightning term there (see `woof rda coverage`)")


# ------------------------------------------------------------------------------------------------- LCFA flashes
def _decode(arr: Any, raw: np.ndarray) -> np.ndarray:
    """CF unpacking of one LCFA array as stored: ``_Unsigned`` integers, ``scale_factor``/``add_offset`` and an
    integer ``_FillValue`` (NaN)."""
    attrs = dict(getattr(arr, "attrs", {}) or {})
    a = np.asarray(raw)
    fill = attrs.get("_FillValue")
    unsigned = str(attrs.get("_Unsigned", "")).lower() == "true" and a.dtype.kind == "i"
    u = a.view(a.dtype.str.replace("i", "u")) if unsigned else a
    bad = np.zeros(a.shape, bool)
    if a.dtype.kind in "iu" and isinstance(fill, (int, float, np.integer, np.floating)) and float(fill).is_integer():
        bad = (a == int(fill)) | (u == int(fill))        # the fill as stored (-1) or as its unsigned value (65535)
    a = u
    out = a.astype(np.float64) * float(attrs.get("scale_factor", 1.0)) + float(attrs.get("add_offset", 0.0))
    out[bad] = np.nan
    return out


def _area_km2(arr: Any, raw: np.ndarray) -> np.ndarray:
    v = _decode(arr, raw)
    units = str(dict(getattr(arr, "attrs", {}) or {}).get("units", "km2")).strip()
    if units == "m2":
        return v * 1.0e-6
    if units != "km2":
        raise MissingDataError(f"GLM flash_area units {units!r}: expected m2 or km2")
    return v


def partitions(t_start: dt.datetime, t_end: dt.datetime) -> List[str]:
    """The store's 6-hour partition keys (``YYYY-MM-DDTHH``) that hold LCFA files starting in the window."""
    first = (t_start - dt.timedelta(seconds=FILE_SPAN_S + FLASH_LEAD_S)).astimezone(dt.timezone.utc)
    t = first.replace(hour=first.hour // 6 * 6, minute=0, second=0, microsecond=0)
    out = []
    while t < t_end + dt.timedelta(seconds=FLASH_LEAD_S):
        out.append(f"{t:%Y-%m-%dT%H}")
        t += dt.timedelta(hours=6)
    return out


def _groups_for(root_group: Any, t_start: dt.datetime, t_end: dt.datetime) -> List[Any]:
    """The ``glm_lcfa*`` groups whose ``partitions_written`` touch the window (all of them when a group does not
    say)."""
    want = set(partitions(t_start, t_end))
    out = []
    for name, g in sorted(root_group.groups(), key=lambda kv: kv[0]):
        if not name.startswith(GLM_GROUP_PREFIX):
            continue
        written = dict(g.attrs).get("partitions_written")
        if isinstance(written, str):
            written = [written]
        if written is None or want & {str(p).split("#")[0] for p in written}:
            out.append(g)
    return out


def _open_points(sat: int, root: Optional[str]):
    """The root group of ``goes<sat>_l2_points`` in bkr/geo, through woof's reader (which owns the icechunk and
    zarr imports)."""
    from woof.obs import geo_icechunk as gi

    root = root or gi.default_root()
    name = f"goes{sat}_l2_points"
    try:
        icechunk, zarr = gi._require()
        repo = icechunk.Repository.open(gi._storage(name, "", root))
        return zarr.open_group(repo.readonly_session("main").store, mode="r")
    except Exception as exc:
        raise MissingDataError(f"{name}: cannot open ({str(exc).splitlines()[0]})") from exc


def read_glm_flashes(t_start: dt.datetime, t_end: dt.datetime, bounds_wesn: Tuple[float, float, float, float],
                     groups: Sequence[Any]) -> Dict[str, Any]:
    """The good-quality LCFA flashes in [t_start, t_end) inside the box: unix ``time``, ``lat``, ``lon`` and
    ``footprint_km2`` (GLM's ``flash_area``), with ``n_files`` (LCFA files in the window).  ``bounds_wesn`` may
    have E > 180 (an area across the 180th meridian, as ``W, E + 360``); longitudes come back in [W, W + 360)."""
    w, e, s, n = bounds_wesn
    t0_ns = (t_start.timestamp() - FILE_SPAN_S - FLASH_LEAD_S) * 1e9
    t1_ns = (t_end.timestamp() + FLASH_LEAD_S) * 1e9
    out: Dict[str, List[np.ndarray]] = {k: [] for k in ("time", "lat", "lon", "footprint_km2")}
    n_files = 0
    for g in groups:
        ref = np.asarray(g["time_offset_reference"][:], np.int64)
        files = np.flatnonzero((ref != _NAT) & (ref >= t0_ns) & (ref < t1_ns))
        n_files += int(files.size)
        if files.size == 0:
            continue
        ffi = _ChunkedSorted(g["flash_file_index"])
        for run in np.split(files, np.flatnonzero(np.diff(files) != 1) + 1):
            lo, hi = bisect.bisect_left(ffi, int(run[0])), bisect.bisect_right(ffi, int(run[-1]))
            if hi <= lo:
                continue
            fi = np.asarray(g["flash_file_index"][lo:hi], np.int64)
            off = _decode(g["flash_time_offset_of_first_event"], g["flash_time_offset_of_first_event"][lo:hi])
            t = ref[fi] / 1e9 + off
            lat = np.asarray(g["flash_lat"][lo:hi], np.float64)
            lon = np.asarray(g["flash_lon"][lo:hi], np.float64)
            lon = np.where(lon < w, lon + 360.0, lon)
            area = _area_km2(g["flash_area"], g["flash_area"][lo:hi])
            q = np.asarray(g["flash_quality_flag"][lo:hi])
            ok = ((q == 0) & np.isfinite(t) & np.isfinite(lat) & np.isfinite(lon)
                  & (t >= t_start.timestamp()) & (t < t_end.timestamp())
                  & (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e))
            for k, v in (("time", t), ("lat", lat), ("lon", lon), ("footprint_km2", np.nan_to_num(area, nan=0.0))):
                out[k].append(v[ok])
    res: Dict[str, Any] = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}
    order = np.lexsort((res["lon"], res["lat"], res["time"]))     # deterministic whatever the group order
    res = {k: v[order] for k, v in res.items()}
    if len(res["time"]) > 1:            # a partition rewritten into a second group must not count its flashes twice
        keep = np.ones(len(res["time"]), bool)
        keep[1:] = ((np.diff(res["time"]) != 0) | (np.diff(res["lat"]) != 0) | (np.diff(res["lon"]) != 0))
        res = {k: v[keep] for k, v in res.items()}
    res["n_files"] = n_files
    return res


def build_fed(t0: dt.datetime, bounds_wesn, window_min: int, out: Path, *, groups: Sequence[Any], source: str,
              label: str, extra: Optional[Dict[str, Any]] = None) -> Path:
    """The flash extent density of the window ``[t0 - window_min, t0 + 5 min)`` in 5-minute bins, written to
    ``out`` (module docstring).  Refuses when the store has no LCFA file in the window."""
    t_start = t0 - dt.timedelta(minutes=int(window_min))
    t_end = t0 + dt.timedelta(minutes=5)
    first = math.floor(t_start.timestamp() / FED_BIN_S) * FED_BIN_S
    bin_starts = np.arange(first, t_end.timestamp(), FED_BIN_S)
    flashes = read_glm_flashes(dt.datetime.fromtimestamp(first, dt.timezone.utc), t_end, bounds_wesn, groups)
    if flashes["n_files"] == 0:
        raise MissingDataError(f"no {label} LCFA file between {t_start:%Y-%m-%dT%H:%MZ} and {t_end:%H:%MZ}")
    lat_c, lon_c = fed_grid(bounds_wesn)
    fed = flash_extent_density(flashes, bin_starts, lat_c, lon_c)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, bin_start_epoch=bin_starts, fed_5min_10km=fed, lat_centers=lat_c, lon_centers=lon_c,
                        n_flashes=np.int64(len(flashes["time"])), n_files=np.int64(flashes["n_files"]),
                        source=np.array(source), **(extra or {}))
    print(f"[{label}] {flashes['n_files']} LCFA files, {len(flashes['time'])} flashes, {len(bin_starts)} bins of "
          f"{FED_BIN_S:.0f} s, {int((fed > 0).sum())} lit cell-bins -> {out}")
    return out


def build_glm(t0: dt.datetime, bounds_wesn, window_min: int, out_dir: Path, *, area=None,
              satellite: Optional[str] = None, root: Optional[str] = None,
              opener: Optional[Callable[[int, dt.datetime, dt.datetime], Sequence[Any]]] = None) -> Path:
    """The GLM file of ``satellite`` or, without it, of the nearest-nadir GLM with files in the window (module
    docstring).  ``opener(sat, t_start, t_end)`` returns the ``glm_lcfa*`` groups to read (tests)."""
    if satellite is not None:
        order: List[Tuple[Optional[float], Glm]] = [(None, glm(satellite))]
    else:
        order = list(rank(area))
        if not order:
            raise MissingDataError(_not_seen(area))
    t_start = t0 - dt.timedelta(minutes=int(window_min) + 5)
    t_end = t0 + dt.timedelta(minutes=5)

    def _open(sat: int, a: dt.datetime, b: dt.datetime) -> Sequence[Any]:
        return _groups_for(_open_points(sat, root), a, b)

    opener = opener or _open
    failed = []
    for zen, g in order:
        sat = satellite_number(g, t0)
        tag = f"goes{sat}"
        try:
            groups = opener(sat, t_start, t_end)
            if not groups:
                raise MissingDataError(f"goes{sat}_l2_points has no {GLM_GROUP_PREFIX} partition for "
                                       f"{', '.join(partitions(t_start, t_end))}")
            return build_fed(t0, bounds_wesn, window_min, out_dir / f"{tag}_glm_fed_{t0:%Y%m%dT%H%MZ}.npz",
                             groups=groups, label=f"glm {tag}",
                             source=f"{g.label} ({tag}) L2 LCFA via bkr/geo goes{sat}_l2_points",
                             extra={"satellite": np.array(tag), "sub_lon": np.float64(g.sub_lon)})
        except MissingDataError as exc:
            failed.append(f"{g.label} ({tag}{'' if zen is None else f', zenith {zen} deg'}): {exc}")
    raise MissingDataError("NO GLM FLASHES: " + "; ".join(failed))


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .. import area as rda_area
    from .mtg import _utc

    ap = argparse.ArgumentParser(prog="woof rda build-glm", description=__doc__.split("\n\n")[0])
    ap.add_argument("--t0", required=True, help="analysis time (UTC ISO)")
    ap.add_argument("--bounds", default=None, help="W,E,S,N")
    ap.add_argument("--area", default=None, help="the run's --area instead of --bounds (woof_rda.area)")
    ap.add_argument("--satellite", default=None, choices=GLM_KEYS,
                    help="the GLM (default: the nearest-nadir one with files in the window)")
    ap.add_argument("--window-min", type=int, default=60)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", default=None, help="bkr/geo root (default: $WOOF_GEO_ROOT or the public bucket)")
    args = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    w, e, s, n = rda_area.builder_bounds(args.bounds, args.area, wraps=True)
    area = rda_area.parse(args.area) if args.area else rda_area.parse(f"box:{w},{e - 360.0 if e > 180.0 else e},{s},{n}")
    build_glm(_utc(args.t0), (w, e, s, n), args.window_min, args.out_dir, area=area, satellite=args.satellite,
              root=args.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
