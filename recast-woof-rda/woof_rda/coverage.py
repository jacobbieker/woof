"""``woof rda coverage``: what WOOF-RDA can assimilate over an area, before a run (fork; "RDA anywhere", item A1).

The report is geometry only, and reads no data: which engine can run the area on this tree, which backgrounds
the any-area recipe admits, which geostationary imagers and lightning sensors see it (satellite zenith angle at
the area's centre and bounding-box corners against :data:`woof.obs.imager_scene.LIMB_ZENITH_DEG`), and whether
the engine has a builder for each.  Whether a store holds data at the date is the builders' to say: they refuse
by name when it does not.  Given ``--start``, the report also says which background ``--background auto`` takes on
that date and which conventional-observation source (the WIS2 archive or NCEP GDAS PrepBUFR) serves it, from the
sources' known date windows (item A6; still no data read).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from typing import Any, Dict, List, Optional, Sequence

from . import area as rda_area
from . import backgrounds as rda_backgrounds
from . import regions
from .backgrounds import FORK_BACKGROUNDS
from .configs import CONFIGS_DIR, FORK_RECIPES
from .errors import RefusedInputError
from .obs.glm import GLM_MAX_ZENITH_DEG

#: Geostationary radius (km) and the earth radius of the zenith angle (km).
GEO_RADIUS_KM = 42164.0
EARTH_RADIUS_KM = 6378.137

#: Geostationary sensors with a store in ``bkr/geo`` (or none), their sub-satellite longitude and how the 4dvar
#: engine takes them on this tree.  ``builder`` None: the engine has no term or builder for it yet.
GEO_WV_BUILDER = "woof rda build-geo-wv (+ build-mtg fit-wv)"
GLM_BUILDER = "woof rda build-glm"
GEO_SENSORS = (
    {"sensor": "MTG FCI water vapour", "kind": "wv", "sub_lon": 0.0, "store": "bkr/geo mtg_*",
     "builder": "woof rda build-mtg fci-wv or build-geo-wv (+ build-mtg fit-wv)"},
    {"sensor": "MTG LI lightning", "kind": "lightning", "sub_lon": 0.0, "store": "bkr/geo mtg_li_l2",
     "builder": "woof rda build-mtg li"},
    {"sensor": "GOES-East ABI water vapour", "kind": "wv", "sub_lon": -75.2, "store": "bkr/geo virtualized/goes1x_radf",
     "builder": GEO_WV_BUILDER},
    {"sensor": "GOES-West ABI water vapour", "kind": "wv", "sub_lon": -137.2,
     "store": "bkr/geo virtualized/goes1x_radf", "builder": GEO_WV_BUILDER},
    {"sensor": "GOES-East GLM lightning", "kind": "lightning", "sub_lon": -75.2,
     "store": "bkr/geo goes16/19_l2_points glm_lcfa", "builder": GLM_BUILDER, "max_zenith_deg": GLM_MAX_ZENITH_DEG},
    {"sensor": "GOES-West GLM lightning", "kind": "lightning", "sub_lon": -137.2,
     "store": "bkr/geo goes17/18_l2_points glm_lcfa", "builder": GLM_BUILDER, "max_zenith_deg": GLM_MAX_ZENITH_DEG},
    # FY-4A/B LMI (east Asia, west Pacific): no store in bkr, so no lightning term there; refused by name
    {"sensor": "FY-4 LMI lightning", "kind": "lightning", "sub_lon": 105.0, "store": None, "builder": None},
    {"sensor": "Meteosat SEVIRI water vapour", "kind": "wv", "sub_lon": 0.0,
     "store": "bkr/geo msg_3000m, odegree_3000m",
     "builder": GEO_WV_BUILDER},
    {"sensor": "Meteosat IODC SEVIRI water vapour", "kind": "wv", "sub_lon": 45.5, "store": "bkr/geo iodc_*",
     "builder": None},
    {"sensor": "Himawari AHI water vapour", "kind": "wv", "sub_lon": 140.7,
     "store": "bkr/geo virtualized/himawari*_isatss", "builder": GEO_WV_BUILDER},
    {"sensor": "GK-2A AMI water vapour", "kind": "wv", "sub_lon": 128.2, "store": "bkr/geo virtualized/gk2a_ami_fd",
     "builder": GEO_WV_BUILDER},
)


#: The WIS2 archive's first window (bkr/obs/wis2.icechunk: every group's ``partitions_written`` ledger starts at
#: wis2_20261027T1200Z, the 12-hour partition from 2026-10-27 00Z, and its newest partition was about 10 hours old;
#: read 2026-12-15).  A cycle less than WIS2_LAG_HOURS old may not be archived yet.
WIS2_FIRST = dt.datetime(2026, 10, 27, 0, tzinfo=dt.timezone.utc)
WIS2_LAG_HOURS = 24.0
#: NCEP GDAS PrepBUFR (`woof rda build-prepbufr`, plan item A4): NSF NCAR GDEX d337000 holds it from May 1997.
PREPBUFR_FIRST = dt.datetime(1997, 5, 1, 0, tzinfo=dt.timezone.utc)
PREPBUFR_MODULE = "woof_rda.obs.prepbufr_obs"


def _prepbufr_builder() -> bool:
    """`woof rda build-prepbufr` is on this tree (plan item A4)."""
    import importlib.util

    try:
        return importlib.util.find_spec(PREPBUFR_MODULE) is not None
    except (ImportError, ValueError):
        return False


def conventional_obs_by_date(start: dt.datetime, now: Optional[dt.datetime] = None,
                             prepbufr_builder: Optional[bool] = None) -> Dict[str, Any]:
    """Which conventional-observation source serves a cycle at ``start``: WIS2 where its archive holds the date,
    else GDAS PrepBUFR (the any-area recipes read WIS2 first when both exist)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    have_pb = _prepbufr_builder() if prepbufr_builder is None else bool(prepbufr_builder)
    if start < WIS2_FIRST:
        wis2 = (f"not archived: the WIS2 archive starts {WIS2_FIRST:%Y-%m-%dT%HZ}")
    elif start > now - dt.timedelta(hours=WIS2_LAG_HOURS):
        wis2 = f"maybe not archived yet: the archive lands in 12-hour partitions, up to about {WIS2_LAG_HOURS:g} h late"
    else:
        wis2 = "available (woof rda build-wis2 --area ... --t0 ...)"
    if start < PREPBUFR_FIRST:
        pb = f"not archived: GDAS PrepBUFR starts {PREPBUFR_FIRST:%Y-%m-%d}"
    elif not have_pb:
        pb = "archived, but `woof rda build-prepbufr` (plan item A4, PR #1294) is not on this tree"
    else:
        pb = "available (woof rda build-prepbufr --area ... --t0 ...; NOMADS, NOAA Open Data or NSF NCAR GDEX)"
    use = "wis2" if wis2.startswith("available") else ("prepbufr" if pb.startswith("available") else None)
    return {"wis2": wis2, "gdas_prepbufr": pb, "use": use}


def background_by_date(recipe: str, start: dt.datetime, spinup_hours: float,
                       now: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """What ``woof rda run --background auto`` takes at ``start`` with ``recipe`` (its admitted backgrounds, window
    and forecast length) and ``spinup_hours``, or why it refuses."""
    import yaml

    cfg = yaml.safe_load((CONFIGS_DIR / recipe).read_text(encoding="utf-8")) or {}
    model = cfg.get("model") or {}
    admitted = [str(cfg.get("background", ""))] + [str(b) for b in (cfg.get("backgrounds") or [])]
    try:
        choice = rda_backgrounds.choose_auto(
            start, admitted=admitted, window_minutes=float(model.get("window_minutes", 15)),
            spinup_hours=spinup_hours, forecast_hours=float(model.get("free_forecast_hours", 0)), now=now)
    except RefusedInputError as exc:
        return {"auto": None, "refusal": str(exc)}
    rec = choice.as_record()
    extra = "".join(f" {a}" for a in rec["regional_args"])
    rec["build"] = (f"woof hex regional --source {choice.source_row}{extra} ... (an init valid at "
                    f"{rec['init_valid']}), "
                    f"then woof rda run --background auto")
    if not rec["init_on_the_hour"]:
        rec["build"] += ("; that init time is not on a source step: pick --start (or --spinup-hours) so the "
                         "spin-up starts on the hour, or --spinup-hours 0")
    return {"auto": rec, "refusal": None}


def satellite_zenith_deg(lat: float, lon: float, sub_lon: float) -> float:
    """The zenith angle of a geostationary satellite at sub_lon seen from (lat, lon); above 90 below the horizon."""
    cos_g = math.cos(math.radians(lat)) * math.cos(math.radians(lon - sub_lon))
    sin_g = math.sqrt(max(0.0, 1.0 - cos_g * cos_g))
    return math.degrees(math.atan2(GEO_RADIUS_KM * sin_g, GEO_RADIUS_KM * cos_g - EARTH_RADIUS_KM))


def _probe_points(area: rda_area.Area) -> List[tuple]:
    if area.kind == "global":
        return [(lat, lon) for lat in (-60.0, 0.0, 60.0) for lon in range(-180, 180, 45)]
    w, e, s, n = area.bounds_wesn()
    if area.full_longitude:
        return [(lat, float(lon)) for lat in (s, n) if abs(lat) < 90.0 for lon in range(-180, 180, 30)]
    mid_lon = area.center_lon if area.kind != "circle" else rda_area._wrap(w + ((e - w) % 360.0) / 2.0)
    mid_lat = (s + n) / 2.0
    return [(area.center_lat, area.center_lon), (s, w), (s, e), (n, w), (n, e),
            (s, mid_lon), (n, mid_lon), (mid_lat, w), (mid_lat, e)]


def _limb_zenith() -> float:
    from woof.obs.imager_scene import LIMB_ZENITH_DEG

    return float(LIMB_ZENITH_DEG)


def report(area: rda_area.Area, start: Optional[dt.datetime] = None, *,
           spinup_hours: float = rda_backgrounds.DEFAULT_SPINUP_HOURS,
           now: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """The coverage report of one area (module docstring)."""
    limb = _limb_zenith()
    out: Dict[str, Any] = {"area": area.as_receipt(), "start": start.strftime("%Y-%m-%dT%H:%M:%SZ") if start else None}
    why = area.regional_refusal("spherical")
    key = regions.AREA_SPHERICAL_RECIPE if area.needs_spherical else regions.AREA_REGION
    engines: Dict[str, Any] = {"4dvar": {"runs": why is None, "recipe": FORK_RECIPES[("4dvar", key)],
                                         "recipe_radio_occultation": FORK_RECIPES[("4dvar", f"{key}_ro")],
                                         "recipe_composite_radar": FORK_RECIPES[("4dvar", f"{key}_radar")],
                                         "recipe_radio_occultation_composite_radar":
                                             FORK_RECIPES[("4dvar", f"{key}_ro_radar")],
                                         "reason": why}}
    if area.kind == "global":  # the single-device global 4D-Var (woof_rda.global_run), not the regional engine
        from .global_run import coverage_row

        engines["4dvar"] = coverage_row()
    fast: Dict[str, Any] = {"runs": False, "reason": None, "radars": []}
    if why is not None:
        fast["reason"] = why
    else:
        try:
            regions.assert_area_in_region(area, regions.CONUS)
        except RefusedInputError as exc:
            # fork (A9): outside the lower 48 the fork's any-WSR-88D recipe runs where a Level II site sees the area
            from .obs.nexrad_sites import ALL_SITES, find_covering_radars_for_box

            w, e, s, n = area.bounds_wesn()
            fast["radars"] = [r[0] for r in find_covering_radars_for_box(w, e, s, n, max_range_km=230.0,
                                                                         sites=ALL_SITES)]
            fast["runs"] = bool(fast["radars"])
            if fast["runs"]:
                fast["recipe"] = FORK_RECIPES[("fast", regions.NEXRAD_REGION)]
            else:
                fast["reason"] = ("the fast engine assimilates radar first and runs only where a WSR-88D covers the "
                                  "area: the lower 48 on its CONUS recipe, or Alaska, Hawaii, Puerto Rico, Guam, "
                                  f"Korea and Okinawa on {FORK_RECIPES[('fast', regions.NEXRAD_REGION)]} ({exc})")
        else:
            from .obs.nexrad_sites import find_covering_radars_for_box

            w, e, s, n = area.bounds_wesn()
            fast["radars"] = [r[0] for r in find_covering_radars_for_box(w, e, s, n, max_range_km=230.0)]
            fast["runs"] = bool(fast["radars"])
            if not fast["radars"]:
                fast["reason"] = "no WSR-88D within 230 km of the area"
    engines["fast"] = fast
    out["engines"] = engines
    out["backgrounds"] = {
        "admitted": list(FORK_BACKGROUNDS),
        "note": ("every admitted background is global; build the init with `woof hex regional --source ...`. "
                 "For ifs prefer --source ifs-gfs-top: the 13-level IFS open data stops at 50 hPa and fails some "
                 "starts. --background auto picks by date (ifs-0p1 > ifs-gfs-top > gfs > era5; --start shows "
                 "which)"),
    }
    sensors = []
    pts = _probe_points(area)
    for row in GEO_SENSORS:
        zen = [satellite_zenith_deg(lat, lon, row["sub_lon"]) for lat, lon in pts]
        seen = sum(1 for z in zen if z <= row.get("max_zenith_deg", limb))
        if seen == 0:
            status = "not seen"
        elif row["store"] is None:
            status = "seen; no store in bkr (refused by name)"
        elif row["builder"] is None:
            status = "seen; no engine term or builder on this tree"
        else:
            status = "available" if seen == len(zen) else "available over part of the area"
        sensors.append({"sensor": row["sensor"], "kind": row["kind"], "sub_lon": row["sub_lon"],
                        "min_zenith_deg": round(min(zen), 1), "max_zenith_deg": round(max(zen), 1),
                        "status": status, "store": row["store"], "builder": row["builder"]})
    out["satellite"] = sensors
    for kind in ("wv", "lightning"):
        if not any(r["kind"] == kind and r["status"] != "not seen" and r["store"] for r in sensors):
            out.setdefault("missing", []).append(
                f"no geostationary {'water-vapour imager' if kind == 'wv' else 'lightning sensor'} sees this area")
    out["in_situ"] = {
        "wis2": "global: SYNOP, METAR, ship, buoy, scatterometer, TEMP, PILOT, profiler, aircraft, AMV and "
                "radio occultation (woof rda build-wis2 --area ...)",
        "gdas": "global, every date since 1997: NCEP GDAS PrepBUFR (surface, ship, buoy, sonde, aircraft, AMV) and "
                "GNSS-RO (woof rda build-prepbufr --area ...; NOMADS, NOAA Open Data or NSF NCAR GDEX)",
    }
    if area.kind == "global":
        out["in_situ"]["wis2"] = ("not read by the global 4D-Var: it assimilates GDAS prepbufr (radiosondes, "
                                  "aircraft, surface, satellite winds) and GPS-RO refractivity (--raw-dir / --obs-dir)")
        for r in sensors:
            if r["status"] != "not seen":
                r["status"] = "seen; the global 4D-Var has no term for it"
        out.pop("missing", None)
    if fast.get("recipe"):
        out["radar"] = f"NEXRAD (fast engine, {fast['recipe']} from ifs, ifs-0p1 or gfs)"
    else:
        out["radar"] = ("NEXRAD (fast engine, CONUS recipe)" if fast["radars"]
                        else "none: outside the NEXRAD footprint RDA runs without radar")
    # fork ("RDA anywhere" A10): 2-D radar composites for the 4dvar engine (woof_rda.obs.composite)
    comps = [] if area.kind == "global" else _composite_rows(area)
    out["radar_composites"] = comps
    held = [r for r in comps if r["grid_fraction"] > 0.0]
    if held:
        out["radar"] = ((out["radar"] + "; " if fast["radars"] else "")
                        + "4dvar --composite-radar: " + ", ".join(f"{r['source']} ({r['status']})" for r in held))
    elif area.kind != "global" and not fast["radars"]:
        out["radar"] += "; no radar composite (bkr/precipradar holds European composites only: OPERA, Nordic, UK)"
    if start is not None:
        out["by_date"] = {"spinup_hours": spinup_hours,
                          "background": background_by_date(engines["4dvar"]["recipe"], start, spinup_hours, now),
                          "conventional_obs": conventional_obs_by_date(start, now)}
    return out


def _composite_rows(area: rda_area.Area) -> List[Dict[str, Any]]:
    from .obs.composite import coverage_rows

    w, e, s, n = area.bounds_wesn()
    if area.full_longitude:
        w, e = -180.0, 180.0
    elif e < w:                      # across the 180th meridian
        e += 360.0
    return coverage_rows((w, e, s, n))


def _text(rep: Dict[str, Any]) -> str:
    a = rep["area"]
    lines = [f"Area {a['spec']}  bounds W,E,S,N {','.join(f'{v:g}' for v in a['bounds_wesn'])}"
             + (f"  start {rep['start']}" if rep["start"] else "")]
    for eng, row in rep["engines"].items():
        ok = "runs" if row["runs"] else "REFUSED"
        lines.append(f"  engine {eng:6s} {ok}" + (f": {row['reason']}" if row.get("reason") else "")
                     + (f" ({len(row['radars'])} radars)" if row.get("radars") else ""))
    lines.append(f"  backgrounds {', '.join(rep['backgrounds']['admitted'])}: {rep['backgrounds']['note']}")
    for need in rep["engines"]["4dvar"].get("needs", []):
        lines.append(f"    needs: {need}")
    for r in rep["engines"]["4dvar"].get("memory_estimates", []):
        lines.append(f"      {r['mesh']:18s} {r['cells']:>9,} cells  {r['backend']:4s} about {r['need_gib']:,.1f} GiB")
    for r in rep["satellite"]:
        lines.append(f"  {r['sensor']:36s} zenith {r['min_zenith_deg']:5.1f}-{r['max_zenith_deg']:5.1f}  {r['status']}"
                     + (f"  [{r['builder']}]" if r["builder"] and r["status"] != "not seen" else ""))
    lines.append(f"  in situ: {rep['in_situ']['wis2']}")
    lines.append(f"  in situ: {rep['in_situ']['gdas']}")
    lines.append(f"  radar: {rep['radar']}")
    for r in rep.get("radar_composites", []):
        if r["grid_fraction"] > 0.0:
            lines.append(f"    composite {r['source']:7s} {r['status']}; archive {r['archive']}; {r['operator']}  "
                         f"[{r['builder']}]")
    by = rep.get("by_date")
    if by:
        bg = by["background"]
        if bg["auto"]:
            a = bg["auto"]
            lines.append(f"  on {rep['start']} (spin-up {by['spinup_hours']:g} h, any-area recipe) --background "
                         f"auto takes "
                         f"{a['source_row']} (background {a['background']}): {a['build']}")
            for p in a["passed_over"]:
                lines.append(f"    not {p['source_row']}: {p['reason']}")
        else:
            lines.append(f"  on {rep['start']} --background auto refuses: {bg['refusal']}")
        ob = by["conventional_obs"]
        lines.append(f"  conventional obs on {rep['start']}: "
                     + (f"use {ob['use']}" if ob["use"] else "none available")
                     + f"; WIS2 {ob['wis2']}; GDAS PrepBUFR {ob['gdas_prepbufr']}")
    for m in rep.get("missing", []):
        lines.append(f"  missing: {m}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="woof rda coverage", description=__doc__.split("\n\n")[0])
    ap.add_argument("--area", required=True,
                    help="box:W,E,S,N, circle:LAT,LON,RADIUS_KM, cap:N|S,LAT or global (woof_rda.area)")
    ap.add_argument("--start", default=None,
                    help="the analysis time (UTC ISO): the report then says which background --background auto "
                         "takes and which conventional observations (WIS2 or GDAS PrepBUFR) serve that date")
    ap.add_argument("--spinup-hours", type=float, default=rda_backgrounds.DEFAULT_SPINUP_HOURS, metavar="H",
                    help="the run's spin-up for the background by date (default %(default)g, the correct-mode "
                         "default; 0 for a cold start)")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    start = None
    if args.start:
        try:
            start = dt.datetime.fromisoformat(args.start.replace("Z", "+00:00"))
        except ValueError as exc:
            raise RefusedInputError(f"INVALID --start {args.start!r}: expected a UTC ISO time") from exc
        start = start.astimezone(dt.timezone.utc) if start.tzinfo else start.replace(tzinfo=dt.timezone.utc)
    rep = report(rda_area.parse(args.area), start, spinup_hours=args.spinup_hours)
    print(json.dumps(rep, indent=2) if args.as_json else _text(rep))
    return 0
