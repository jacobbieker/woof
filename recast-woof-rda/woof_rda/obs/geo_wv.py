"""Geostationary clear-sky water vapour for the 4dvar engine from any satellite (fork; "RDA anywhere", item A3).

``woof rda build-geo-wv`` writes the file the engine's MTG FCI water-vapour term reads (``mtg_fci_clear_wv``,
:func:`woof_rda.engines.fourdvar.runner._load_fci_wv_closest`) from whichever geostationary imager sees the area
best: GOES-East or GOES-West ABI, Himawari AHI, GK-2A AMI, MTG FCI or Meteosat SEVIRI, read from the Source
Cooperative ``bkr/geo`` stores through :mod:`woof.obs.geo_icechunk`.  Each imager gives its upper (6.2-6.3 um) and
lower (7.3 um) water-vapour bands and a window band (10.3-10.5 um; SEVIRI's is 10.8 um), every scan in the window,
as ``geo_wv_<satellite>_<t0>.npz`` with the FCI file's arrays (``slots``, ``slot_epoch``, ``lat``, ``lon``,
``tb_wv63``, ``tb_wv73``, ``tb_ir105``, ``box_mask``, ``clear_sky_mask``, ``source``) and the imager's name and
sub-satellite longitude.  The term is a proxy (``Tb = mean over a layer of (T - a ln RH) + bias``, the bias fitted
per run), so an imager's calibration offset is absorbed; its default ``a`` and layers are ABI's 6.2 and 7.3 um,
which AHI and AMI share.  ``woof rda build-mtg fit-wv`` fits them for any of these files.

Without ``--satellite`` the imagers that see the area's centre within the limb
(:data:`woof.obs.imager_scene.LIMB_ZENITH_DEG`) are tried nearest-nadir first; one with no scan in the window (a
store that does not cover the date) gives way to the next, and when none has one the builder refuses, naming each
imager and why.  The satellite of each family is the one operational at t0 (GOES-19 East from 2025-04-07, GOES-16
before; GOES-18 West from 2023-01-04, GOES-17 before; Himawari-9 from 2022-12-13, Himawari-8 before; SEVIRI from
``msg_3000m`` from 2025, the 0-degree archive before).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..errors import MissingDataError, RefusedInputError

from .mtg import CLEAR_IR105_MIN_K as CLEAR_WINDOW_MIN_K   # the window channel's cold-cloud screen (K)


@dataclass(frozen=True)
class Imager:
    """One geostationary water-vapour imager the builder can read."""

    key: str
    label: str
    sub_lon: float
    repeat_min: int
    bands: Tuple[str, str, str]           # upper WV, lower WV, window (woof.obs.imager_scene wavelengths, nm)


IMAGERS: Tuple[Imager, ...] = (
    Imager("goes-east", "GOES-East ABI", -75.2, 10, ("6200", "7330", "10400")),
    Imager("goes-west", "GOES-West ABI", -137.2, 10, ("6200", "7330", "10400")),
    Imager("himawari", "Himawari AHI", 140.7, 10, ("6200", "7330", "10400")),
    Imager("gk2a", "GK-2A AMI", 128.2, 10, ("6200", "7330", "10400")),
    Imager("mtg-fci", "MTG FCI", 0.0, 10, ("6200", "7330", "10400")),
    Imager("seviri", "Meteosat SEVIRI", 0.0, 15, ("6200", "7330", "11200")),
)
IMAGER_KEYS = tuple(im.key for im in IMAGERS)

_GOES_EAST_19 = dt.datetime(2025, 4, 7, tzinfo=dt.timezone.utc)
_GOES_WEST_18 = dt.datetime(2023, 1, 4, tzinfo=dt.timezone.utc)
_HIMAWARI_9 = dt.datetime(2022, 12, 13, tzinfo=dt.timezone.utc)
_SEVIRI_MSG = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)


def imager(key: str) -> Imager:
    for im in IMAGERS:
        if im.key == key:
            return im
    raise RefusedInputError(f"INVALID --satellite {key!r}: one of {', '.join(IMAGER_KEYS)}")


def satellite_at(im: Imager, t0: dt.datetime) -> Tuple[str, Callable]:
    """The file tag and the scene reader ``(when, bbox, root) -> ImagerScene`` of ``im`` at ``t0``."""
    from woof.obs import geo_icechunk as gi

    if im.key in ("goes-east", "goes-west"):
        sat = (19 if t0 >= _GOES_EAST_19 else 16) if im.key == "goes-east" else (18 if t0 >= _GOES_WEST_18 else 17)
        return f"goes{sat}", lambda when, bbox, root: gi.read_goes_scene(sat, when, channels=im.bands, bbox=bbox,
                                                                          root=root)
    if im.key == "himawari":
        sat = 9 if t0 >= _HIMAWARI_9 else 8
        return f"himawari{sat}", lambda when, bbox, root: gi.read_himawari_scene(sat, when, channels=im.bands,
                                                                                  bbox=bbox, root=root)
    if im.key == "gk2a":
        return "gk2a", lambda when, bbox, root: gi.read_gk2a_scene(when, channels=im.bands, bbox=bbox, root=root)
    if im.key == "mtg-fci":
        return "fci", lambda when, bbox, root: gi.read_fci_scene(when, channels=im.bands, bbox=bbox, root=root)
    service = "msg" if t0 >= _SEVIRI_MSG else "odegree"
    return "seviri", lambda when, bbox, root: gi.read_meteosat_scene(service, when, channels=im.bands, bbox=bbox,
                                                                      root=root)


def rank(area) -> List[Tuple[float, Imager]]:
    """The imagers that see ``area``'s centre within the limb, nearest nadir first (zenith in degrees)."""
    from ..coverage import _limb_zenith, satellite_zenith_deg

    limb = _limb_zenith()
    out = []
    for im in IMAGERS:
        z = satellite_zenith_deg(area.center_lat, area.center_lon, im.sub_lon)
        if z <= limb:
            out.append((round(z, 1), im))
    return sorted(out, key=lambda zi: zi[0])


def _scene_band(sc, nm: str) -> np.ndarray:
    for key, value in sc.values.items():
        if str(key) == nm or str(int(key)) == nm:
            return np.asarray(value, np.float32)
    raise MissingDataError(f"scene has no band {nm} (has {sorted(map(str, sc.values))})")


def _in_box(lat, lon, bounds_wesn) -> np.ndarray:
    w, e, s, n = bounds_wesn
    inside = (lat >= s) & (lat <= n)
    if w <= e:
        return inside & (lon >= w) & (lon <= e)
    return inside & ((lon >= w) | (lon <= e))


def build_scans(t0: dt.datetime, bounds_wesn, window_min: int, out: Path, *, read_scene: Callable,
                bands: Sequence[str], repeat_min: int, source: str, label: str,
                extra: Optional[Dict[str, np.ndarray]] = None) -> Path:
    """Every scan from ``t0 - window_min`` to ``t0`` on the imager's repeat cycle, written to ``out`` (module
    docstring).  ``bounds_wesn`` may have W > E (an area across the 180th meridian).  A scan's time is the
    reader's, so the last can lie a few minutes after t0; the engine takes the scan nearest t0."""
    w, e, s, n = bounds_wesn
    last = t0.replace(minute=(t0.minute // repeat_min) * repeat_min, second=0, microsecond=0)
    times = []
    t = last
    while t >= t0 - dt.timedelta(minutes=int(window_min)):
        times.append(t)
        t -= dt.timedelta(minutes=repeat_min)
    times.reverse()
    scenes, why = [], []
    for when in times:
        try:
            scenes.append(read_scene(when, (w, s, e, n)))
        except Exception as exc:          # a missing scan is a gap, not a failure
            msg = " ".join(str(exc).split())[:200]
            why.append(msg)
            print(f"[{label}] {when:%H:%MZ}: no scene ({msg})", file=sys.stderr)
    if not scenes:
        raise MissingDataError(f"no {label} scene between {times[0]:%Y-%m-%dT%H:%MZ} and {times[-1]:%H:%MZ}"
                               + (f" ({why[-1]})" if why else ""))
    shape = np.shape(scenes[0].lat)
    seen, uniq = set(), []
    for sc in scenes:                     # the reader returns the nearest scan, so two slots may get the same one
        if np.shape(sc.lat) == shape and sc.time not in seen:
            seen.add(sc.time)
            uniq.append(sc)
    scenes = uniq

    def _ep(sc) -> float:
        t = sc.time if sc.time.tzinfo else sc.time.replace(tzinfo=dt.timezone.utc)
        return t.timestamp()

    lat = np.asarray(scenes[0].lat, np.float64)
    lon = np.asarray(scenes[0].lon, np.float64)
    hi, lo, win = (np.stack([_scene_band(sc, nm) for sc in scenes]) for nm in bands)
    box = _in_box(lat, lon, bounds_wesn)
    clear = np.isfinite(hi) & np.isfinite(lo) & np.isfinite(win) & (win >= CLEAR_WINDOW_MIN_K)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, slots=np.array([f"{sc.time:%H:%M}Z" for sc in scenes]),
                        slot_epoch=np.array([_ep(sc) for sc in scenes]), lat=lat, lon=lon,
                        tb_wv63=hi, tb_wv73=lo, tb_ir105=win, box_mask=box.astype(np.uint8),
                        clear_sky_mask=clear.astype(np.uint8), source=np.array(source), **(extra or {}))
    print(f"[{label}] {len(scenes)} scans, {int(clear.sum())} clear pixel-scans -> {out}")
    return out


def build_geo_wv(t0: dt.datetime, bounds_wesn, window_min: int, out_dir: Path, *, area=None,
                 satellite: Optional[str] = None, root: Optional[str] = None,
                 reader: Optional[Callable] = None) -> Path:
    """The water-vapour file of the imager ``satellite`` or, without it, of the best imager that has scans
    (module docstring).  ``reader(im, t0)`` stands in for :func:`satellite_at` (tests)."""
    reader = reader or satellite_at
    if satellite is not None:
        order = [(None, imager(satellite))]
    else:
        order = rank(area)
        if not order:
            raise MissingDataError(f"NO GEOSTATIONARY WATER-VAPOUR IMAGER sees {area.spec} within the limb "
                                   "(see `woof rda coverage`)")
    failed = []
    for zen, im in order:
        tag, read = reader(im, t0)
        out = out_dir / f"geo_wv_{tag}_{t0:%Y%m%dT%H%MZ}.npz"
        try:
            return build_scans(t0, bounds_wesn, window_min, out,
                               read_scene=lambda when, bbox, read=read: read(when, bbox, root),
                               bands=im.bands, repeat_min=im.repeat_min, label=f"geo-wv {tag}",
                               source=f"{im.label} ({tag}) L1 via bkr/geo",
                               extra={"satellite": np.array(tag), "sub_lon": np.float64(im.sub_lon)})
        except MissingDataError as exc:
            failed.append(f"{im.label} ({tag}{'' if zen is None else f', zenith {zen} deg'}): {exc}")
    raise MissingDataError("NO GEOSTATIONARY WATER-VAPOUR SCAN: " + "; ".join(failed))


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .. import area as rda_area
    from .mtg import _utc

    ap = argparse.ArgumentParser(prog="woof rda build-geo-wv", description=__doc__.split("\n\n")[0])
    ap.add_argument("--t0", required=True, help="analysis time (UTC ISO)")
    ap.add_argument("--bounds", default=None, help="W,E,S,N")
    ap.add_argument("--area", default=None, help="the run's --area instead of --bounds (woof_rda.area)")
    ap.add_argument("--satellite", default=None, choices=IMAGER_KEYS,
                    help="the imager (default: the nearest-nadir one with scans)")
    ap.add_argument("--window-min", type=int, default=60)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", default=None, help="bkr/geo root (default: $WOOF_GEO_ROOT or the public bucket)")
    args = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    w, e, s, n = rda_area.builder_bounds(args.bounds, args.area, wraps=True)
    if e > 180.0:                         # across the 180th meridian: the readers take W > E
        e -= 360.0
    area = rda_area.parse(args.area) if args.area else rda_area.parse(f"box:{w},{e},{s},{n}")
    build_geo_wv(_utc(args.t0), (w, e, s, n), args.window_min, args.out_dir, area=area, satellite=args.satellite,
                 root=args.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
