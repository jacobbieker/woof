"""WIS2 in-situ and satellite-wind observations for the 4dvar engine (fork; reconciliation plan, full WIS2).

Outside the United States RDA has no ASOS feed and no radar, so its conventional observations come from the WIS2
Global Cache archive (Source Cooperative ``bkr/obs/wis2.icechunk``), read and quality-controlled by
:mod:`woof.obs.wis2` (the store's own flags, gross bounds, TEMP part merging, duplicate and correction handling).
``woof rda build-wis2`` writes them in the files the engine's loaders already read:

``surface_dense_wis2_<t0>.npz``
    SYNOP and METAR (``land``), ship and buoy (``ocean``) and scatterometer 10 m winds (``scat``): ``lat``,
    ``lon``, ``epoch``, ``station``, ``T2m_k``, ``qv2m``, ``u10``, ``v10`` (NaN where a report has no such value),
    ``elev_m``, ``psfc_pa``, ``family``, ``in_da_window`` and ``split_withheld``.
``raob_wis2_<t0>.npz``
    TEMP and PILOT soundings (``sonde``) and wind profilers (``profiler``), one row per level: ``lat``, ``lon``,
    ``pressure_pa``, ``z_msl``, ``u``, ``v``, ``T_k``, ``Td_k``, ``epoch``, ``station``, ``family``.
``acars_wis2_<t0>.npz``
    Aircraft (``aircraft``) and atmospheric motion vectors (``amv``, winds only): the same columns, ``z_m`` for
    ``z_msl``, and ``in_da_window``.

AMVs and scatterometer winds are thinned to one per ``--thin-km`` (25 km; :func:`woof.obs.wis2.thin_satellite_winds`).
A level with a pressure and no height takes the ICAO standard-atmosphere height of its pressure and the reverse
(a profiler or a PILOT level by height); the engine interpolates in log pressure on the background's column.
``ro_wis2_<t0>.npz``
    GNSS radio occultation refractivity (``ro``), one row per level: ``lat``, ``lon`` (the level's tangent
    point), ``z_msl``, ``refractivity_n``, ``epoch``, ``station``, ``profile``, ``family`` and ``split_withheld``
    (the holdout hashes the profile, one occultation).  The 4dvar engine assimilates it with a recipe that sets
    ``observations.gnss_ro`` (:mod:`woof_rda.engines.fourdvar.gnss_ro_gpu`); before "RDA anywhere" item A4 it was
    counted, not written.  Profiles come from ``--ro-window-min`` before t0 (180 by default: RO is sparse).

Holdout: as RDA's ASOS builder (``build_cycle_obs``), a station whose salted SHA-256 (of its bare id, so a WMO station is withheld in every family alike) falls in the
lowest 20% is withheld.  Surface rows carry ``split_withheld`` (the engine reads only 0); withheld soundings and aircraft go to
``verif/`` under the output directory, which the engine never reads.  Only observations at or before t0 are
written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..errors import MissingDataError, RefusedInputError
from .build_cycle_obs import HOLDOUT_SALT

SURFACE_FAMILIES = ("land", "ocean", "scat")
SOUNDING_FAMILIES = ("sonde", "profiler")
AIRCRAFT_FAMILIES = ("aircraft", "amv")
ALL_FAMILIES = SURFACE_FAMILIES + SOUNDING_FAMILIES + AIRCRAFT_FAMILIES + ("ro",)
HOLDOUT_PCT = 20


def is_holdout(station: str) -> bool:
    """RDA's ASOS holdout rule (``build_cycle_obs.fetch_and_build_surface_obs``), on the WIS2 station id."""
    h = hashlib.sha256(f"{HOLDOUT_SALT}{station}".encode("utf-8")).hexdigest()
    return (int(h[:8], 16) % 10000) < HOLDOUT_PCT * 100


def _bare(station: str) -> str:
    """The station id without its family prefix, so one WMO station is withheld (or not) in every family."""
    return str(station).split(":", 1)[-1]


def _es_pa(t_k: np.ndarray) -> np.ndarray:
    tc = np.asarray(t_k, np.float64) - 273.15
    return 611.2 * np.exp(17.67 * tc / (tc + 243.5))


def qv_from(t_k, td_k, rh_pct, p_pa) -> np.ndarray:
    """Specific humidity (kg/kg) from the dewpoint, else from relative humidity and temperature."""
    t_k, td_k, rh_pct, p_pa = (np.asarray(x, np.float64) for x in (t_k, td_k, rh_pct, p_pa))
    e = np.where(np.isfinite(td_k), _es_pa(td_k), np.clip(rh_pct, 0.0, 100.0) / 100.0 * _es_pa(t_k))
    return 0.622 * e / np.maximum(p_pa - 0.378 * e, 1.0)


def dewpoint_from_rh(t_k, rh_pct) -> np.ndarray:
    e = np.clip(np.asarray(rh_pct, np.float64), 0.1, 100.0) / 100.0 * _es_pa(t_k)
    x = np.log(e / 611.2)
    return 273.15 + 243.5 * x / (17.67 - x)


def station_pressure(p_pa, elev_m) -> np.ndarray:
    """The report's pressure, else the standard atmosphere's at the station's elevation."""
    p_pa = np.asarray(p_pa, np.float64)
    std = 101325.0 * (1.0 - 2.25577e-5 * np.clip(np.nan_to_num(np.asarray(elev_m, np.float64)), -500.0, 9000.0)) ** 5.25588
    return np.where(np.isfinite(p_pa), p_pa, std)


def _epoch(t) -> np.ndarray:
    return np.asarray(t, "datetime64[s]").astype(np.int64).astype(np.float64)


def _isa(fill_p: np.ndarray, fill_z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    from woof.obs.wis2 import isa_altitude_m, isa_pressure

    p, z = np.asarray(fill_p, np.float64).copy(), np.asarray(fill_z, np.float64).copy()
    need_z = np.isfinite(p) & ~np.isfinite(z)
    if need_z.any():
        z[need_z] = isa_altitude_m(p[need_z])
    need_p = np.isfinite(z) & ~np.isfinite(p)
    if need_p.any():
        p[need_p] = isa_pressure(z[need_p])
    return p, z


def surface_rows(reports: Iterable[Any], t_beg_ep: float, t0_ep: float) -> Dict[str, np.ndarray]:
    from woof.obs.wis2 import wind_components

    cols: Dict[str, List[Any]] = {k: [] for k in ("lat", "lon", "epoch", "station", "T2m_k", "qv2m", "u10", "v10",
                                                   "elev_m", "psfc_pa", "family")}
    for r in reports:
        if r.family not in SURFACE_FAMILIES:
            continue
        ep = float(_epoch(r.time))
        if not (t_beg_ep <= ep <= t0_ep):
            continue
        p = float(station_pressure(r.p[:1], r.elev)[0])
        t = float(r.t[0])
        q = float(qv_from(r.t[:1], r.td[:1], r.rh[:1], [p])[0])   # NaN only with no dewpoint and no T/RH pair
        u, v = wind_components(r.spd[:1], r.wdir[:1])
        for k, val in (("lat", r.lat), ("lon", r.lon), ("epoch", ep), ("station", f"{r.family}:{r.station}"),
                       ("T2m_k", t), ("qv2m", q), ("u10", float(u[0])), ("v10", float(v[0])), ("elev_m", r.elev),
                       ("psfc_pa", p), ("family", r.family)):
            cols[k].append(val)
    out = {k: np.asarray(v, dtype=object if k in ("station", "family") else np.float64) for k, v in cols.items()}
    out["split_withheld"] = np.array([is_holdout(_bare(s)) for s in out["station"]], dtype=np.int8)
    out["in_da_window"] = np.ones(len(out["lat"]), dtype=np.int8)
    return out


def level_rows(reports: Iterable[Any], families: Sequence[str], t_beg_ep: float, t0_ep: float
               ) -> Dict[str, np.ndarray]:
    """One row per level of the families' reports with a level time in [t_beg, t0]."""
    from woof.obs.wis2 import wind_components

    parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("lat", "lon", "pressure_pa", "z_msl", "u", "v", "T_k",
                                                           "Td_k", "epoch", "station", "family")}
    for r in reports:
        if r.family not in families:
            continue
        ep = _epoch(r.level_time)
        keep = (ep >= t_beg_ep) & (ep <= t0_ep)
        if not keep.any():
            continue
        p, z = _isa(r.p, r.z)
        u, v = wind_components(r.spd, r.wdir)
        td = np.where(np.isfinite(r.td), r.td, np.where(np.isfinite(r.rh), dewpoint_from_rh(r.t, r.rh), np.nan))
        n = int(keep.sum())
        for k, val in (("lat", r.level_lat), ("lon", r.level_lon), ("pressure_pa", p), ("z_msl", z), ("u", u),
                       ("v", v), ("T_k", r.t), ("Td_k", td), ("epoch", ep)):
            parts[k].append(np.asarray(val, np.float64)[keep])
        parts["station"].append(np.full(n, f"{r.family}:{r.station}", dtype=object))
        parts["family"].append(np.full(n, r.family, dtype=object))
    return {k: (np.concatenate(v) if v else np.zeros(0, dtype=object if k in ("station", "family") else np.float64))
            for k, v in parts.items()}


RO_COLUMNS = ("lat", "lon", "z_msl", "refractivity_n", "epoch", "station", "profile", "family")


def ro_rows(reports: Iterable[Any], t_beg_ep: float, t0_ep: float) -> Dict[str, np.ndarray]:
    """One row per refractivity level of the occultations with a time in [t_beg, t0]."""
    parts: Dict[str, List[np.ndarray]] = {k: [] for k in RO_COLUMNS}
    for r in reports:
        if r.family != "ro":
            continue
        ep = float(_epoch(r.time))
        if not (t_beg_ep <= ep <= t0_ep):
            continue
        n_val = np.asarray(r.extras.get("refractivity", ()), np.float64)
        n = len(n_val)
        if n == 0:
            continue
        prof = f"ro:{r.station}@{int(ep)}"
        llat = r.level_lat if r.level_lat is not None else np.full(n, r.lat)
        llon = r.level_lon if r.level_lon is not None else np.full(n, r.lon)
        for k, val in (("lat", llat), ("lon", llon), ("z_msl", r.z), ("refractivity_n", n_val),
                       ("epoch", np.full(n, ep))):
            parts[k].append(np.asarray(val, np.float64))
        for k, val in (("station", f"ro:{r.station}"), ("profile", prof), ("family", "ro")):
            parts[k].append(np.full(n, val, dtype=object))
    out = {k: (np.concatenate(v) if v else np.zeros(0, dtype=object if k in ("station", "profile", "family")
                                                     else np.float64)) for k, v in parts.items()}
    out["split_withheld"] = np.array([is_holdout(p) for p in out["profile"]], dtype=np.int8)
    return out


def _split(rows: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    w = np.array([is_holdout(_bare(s)) for s in rows["station"]], dtype=bool)
    return {k: v[~w] for k, v in rows.items()}, {k: v[w] for k, v in rows.items()}


def build_wis2(t0: dt.datetime, bounds_wesn: Tuple[float, float, float, float], out_dir: Path, *,
               window_min: int = 60, upper_window_min: int = 90, families: Sequence[str] = ALL_FAMILIES,
               thin_km: float = 25.0, root=None, snapshot: Optional[str] = None,
               ro_window_min: int = 180) -> Dict[str, Any]:
    from woof.obs import wis2

    bad = [f for f in families if f not in ALL_FAMILIES]
    if bad:
        raise RefusedInputError(f"INVALID --families {bad}: expected some of {list(ALL_FAMILIES)}")
    snapshot_id = snapshot
    if root is None:
        try:
            root, snapshot_id = wis2.open_store(snapshot=snapshot)
        except wis2.Wis2Error as exc:
            raise MissingDataError(str(exc)) from exc
    w, e, s, n = bounds_wesn
    t0_ep = t0.timestamp()
    start = t0 - dt.timedelta(minutes=max(int(window_min), int(upper_window_min)))
    # radio occultation is read over its own, longer window, apart, so the other families' reads, thinning and
    # counts stay as they were before A4
    reports, counts = wis2.read_reports(root, start, t0, (s, n, w, e), tuple(f for f in families if f != "ro"))
    counts = Counter(counts)
    reports = wis2.thin_satellite_winds(reports, float(thin_km), counts)
    if "ro" in families:
        ro_reports, ro_counts = wis2.read_reports(root, t0 - dt.timedelta(minutes=int(ro_window_min)), t0,
                                                  (s, n, w, e), ("ro",))
        counts.update(ro_counts)
        reports = reports + list(ro_reports)
    t_sfc = t0_ep - 60.0 * int(window_min)
    t_up = t0_ep - 60.0 * int(upper_window_min)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{t0:%Y%m%dT%H%MZ}"
    written: Dict[str, Any] = {}

    sfc = surface_rows(reports, t_sfc, t0_ep)
    if len(sfc["lat"]):
        p = out_dir / f"surface_dense_wis2_{tag}.npz"
        np.savez_compressed(p, **sfc)
        written["surface"] = {"path": str(p), "rows": int(len(sfc["lat"])),
                              "withheld": int(sfc["split_withheld"].sum()),
                              **{f: int(np.sum(sfc["family"] == f)) for f in SURFACE_FAMILIES}}
    for key, fams, stem, zkey in (("soundings", SOUNDING_FAMILIES, "raob", "z_msl"),
                                  ("aircraft", AIRCRAFT_FAMILIES, "acars", "z_m")):
        rows = level_rows(reports, fams, t_up, t0_ep)
        if not len(rows["lat"]):
            continue
        rows[zkey] = rows.pop("z_msl")
        if stem == "acars":
            rows["in_da_window"] = np.ones(len(rows["lat"]), dtype=np.int8)
        train, held = _split(rows)
        p = out_dir / f"{stem}_wis2_{tag}.npz"
        np.savez_compressed(p, **train)
        (out_dir / "verif").mkdir(exist_ok=True)
        np.savez_compressed(out_dir / "verif" / f"{stem}_wis2_{tag}.npz", **held)
        written[key] = {"path": str(p), "rows": int(len(train["lat"])), "withheld_rows": int(len(held["lat"])),
                        **{f: int(np.sum(train["family"] == f)) for f in fams}}
    ro = ro_rows(reports, t0_ep - 60.0 * int(ro_window_min), t0_ep)
    if len(ro["lat"]):
        p = out_dir / f"ro_wis2_{tag}.npz"
        np.savez_compressed(p, **ro)
        written["ro"] = {"path": str(p), "rows": int(len(ro["lat"])), "profiles": int(len(set(ro["profile"]))),
                         "withheld_rows": int(ro["split_withheld"].sum())}
    receipt = {"schema": "woof-rda.wis2-build/v1", "store": f"s3://{wis2.BUCKET}/{wis2.PREFIX}",
               "snapshot": snapshot_id, "t0": t0.isoformat(), "bounds_wesn": list(bounds_wesn),
               "window_min": int(window_min), "upper_window_min": int(upper_window_min),
               "ro_window_min": int(ro_window_min), "families": list(families),
               "thin_km": float(thin_km),
               "holdout_pct": HOLDOUT_PCT, "written": written, "qc": {k: int(v) for k, v in sorted(counts.items())}}
    (out_dir / f"wis2_{tag}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[wis2] {json.dumps({k: v.get('rows') for k, v in written.items()})} -> {out_dir}")
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .mtg import _utc

    ap = argparse.ArgumentParser(prog="woof rda build-wis2", description=__doc__.split("\n\n")[0])
    ap.add_argument("--t0", required=True, help="analysis time (UTC ISO)")
    ap.add_argument("--bounds", default=None, help="W,E,S,N")
    ap.add_argument("--area", default=None, help="the run's --area instead of --bounds (woof_rda.area)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--window-min", type=int, default=60, help="surface reports from t0 - this (minutes)")
    ap.add_argument("--upper-window-min", type=int, default=90, help="sounding/aircraft levels from t0 - this")
    ap.add_argument("--ro-window-min", type=int, default=180, help="radio occultation profiles from t0 - this")
    ap.add_argument("--families", default=",".join(ALL_FAMILIES), help=f"comma list of {','.join(ALL_FAMILIES)}")
    ap.add_argument("--thin-km", type=float, default=25.0,
                    help="thin AMVs and scatterometer winds to one per this many km (woof.obs.wis2; 0 = all)")
    ap.add_argument("--snapshot", default=None, help="the store snapshot to read (default: main)")
    args = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    fams = tuple(f.strip() for f in args.families.split(",") if f.strip())
    from ..area import builder_bounds

    build_wis2(_utc(args.t0), builder_bounds(args.bounds, args.area, wraps=True), args.out_dir, window_min=args.window_min,
               upper_window_min=args.upper_window_min, families=fams, thin_km=args.thin_km, snapshot=args.snapshot,
               ro_window_min=args.ro_window_min)
    return 0


if __name__ == "__main__":
    sys.exit(main())
