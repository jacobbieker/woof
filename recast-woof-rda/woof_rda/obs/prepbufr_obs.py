"""NCEP GDAS PrepBUFR and GNSS-RO BUFR for the 4dvar engine (fork; "RDA anywhere" item A4).

The WIS2 archive (``woof rda build-wis2``) starts in 2026, and the open ocean has few reports in it.  NCEP's
global data assimilation (GDAS) keeps every cycle's quality-controlled conventional observations (PrepBUFR) and
its radio occultation (``gpsro`` BUFR) for decades, and the global 4D-Var already reads both
(:mod:`woof_rda.engines.global_4dvar.obs_ingest`, its own BUFR bitstream reader; PrepBUFR quality marks above 3
are dropped there).  ``woof rda build-prepbufr`` writes them in the files the 4dvar engine reads, with the WIS2
builder's schemas (:mod:`woof_rda.obs.wis2_obs`), names and holdout:

``surface_dense_prepbufr_<t0>.npz``  ADPSFC and SFCSHP (land stations, ships and buoys)
``raob_prepbufr_<t0>.npz``           ADPUPA levels (radiosondes, PILOT, dropsondes, profilers)
``acars_prepbufr_<t0>.npz``          AIRCFT/AIRCAR (aircraft) and SATWND (AMVs, thinned like WIS2's)
``ro_gdas_<t0>.npz``                 GNSS-RO refractivity against height above mean sea level

A GDAS cycle at HH holds the observations from HH-3 h to HH+3 h; the builder reads each cycle its windows touch.
The files come, in this order, from NOMADS (the last few days), the NOAA Open Data Dissemination bucket
(``noaa-gfs-bdp-pds``, January 2021 to mid 2022, with gaps) and NSF NCAR GDEX (``d337000`` PrepBUFR and
``d735000`` GNSS-RO, daily tar files of the four cycles, 1997 onwards; about 100-220 MB a day), or from
``--raw-dir`` (files named as any of those sources name them).  ``--cache-dir`` keeps what was fetched.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..errors import MissingDataError, RefusedInputError
from .wis2_obs import HOLDOUT_PCT, RO_COLUMNS, _bare, _split, is_holdout

KINDS = ("prepbufr", "gpsro")
SOURCES = ("nomads", "nodd", "gdex")
NOMADS = "https://{host}/pub/data/nccf/com/obsproc/prod/gdas.{d}/gdas.t{h}z.{name}"
NOMADS_NAMES = {"prepbufr": "prepbufr.nr", "gpsro": "gpsro.tm00.bufr_d.nr"}
NODD = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gdas.{d}/{h}/atmos/gdas.t{h}z.{name}"
GDEX = {"prepbufr": "https://data.gdex.ucar.edu/d337000/tarfiles/{y}/prepbufr.{d}.nr.tar.gz",
        "gpsro": "https://data.gdex.ucar.edu/d735000/gpsro/{y}/gpsro.{d}.tar.gz"}
GDEX_MEMBERS = {"prepbufr": "prepbufr.gdas.{d}.t{h}z.nr", "gpsro": "gdas.gpsro.t{h}z.{d}.bufr"}
#: PrepBUFR family ids of obs_ingest.decode_prepbufr.
FAM_RAOB, FAM_AIRCRAFT, FAM_SFC, FAM_SATWND = 0, 1, 2, 3
AMV_THIN_LAYER_PA = 5000.0
TIMEOUT_S = 120


def gdas_cycles(start: dt.datetime, end: dt.datetime) -> List[dt.datetime]:
    """The GDAS cycles whose [HH-3 h, HH+3 h) dump windows meet [start, end]."""
    c = (start + dt.timedelta(hours=3)).replace(minute=0, second=0, microsecond=0)
    c -= dt.timedelta(hours=c.hour % 6)
    out = []
    while c - dt.timedelta(hours=3) <= end:
        out.append(c)
        c += dt.timedelta(hours=6)
    return out


def _names(kind: str, cyc: dt.datetime) -> Tuple[str, ...]:
    d, h = f"{cyc:%Y%m%d}", f"{cyc:%H}"
    return (f"gdas.{d}.t{h}z.{NOMADS_NAMES[kind]}", GDEX_MEMBERS[kind].format(d=d, h=h))


def _get(url: str, dest: Path, why: Optional[List[str]] = None) -> bool:
    """Download ``url`` to ``dest``; on failure, says so on stderr with the reason and adds the reason to ``why``."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        tmp.unlink(missing_ok=True)
        reason = f"{type(exc).__name__}: {exc}"
        print(f"build-prepbufr: could not fetch {dest.name} from {url}: {reason}", file=sys.stderr, flush=True)
        if why is not None:
            why.append(reason)
        return False
    tmp.replace(dest)
    return True


def fetch(kind: str, cyc: dt.datetime, cache_dir: Path, raw_dir: Optional[Path] = None,
          sources: Sequence[str] = SOURCES, tried: Optional[List[str]] = None) -> Optional[Path]:
    """One cycle's file: from ``raw_dir`` or ``cache_dir`` if there, else the first source that has it."""
    tried = [] if tried is None else tried
    names = _names(kind, cyc)
    for base in (raw_dir, cache_dir):
        if base is not None:
            for n in names:
                if (Path(base) / n).is_file():
                    return Path(base) / n
    cache_dir.mkdir(parents=True, exist_ok=True)
    d, h = f"{cyc:%Y%m%d}", f"{cyc:%H}"
    dest = cache_dir / names[0]
    for src in sources:
        if src == "nomads":
            from woof import nomads_governor
            hosts = list(dict.fromkeys(
                (nomads_governor.nomads_host(), nomads_governor.LEGACY_NOMADS_HOST)))
            for host in hosts:
                url = NOMADS.format(host=host, d=d, h=h, name=NOMADS_NAMES[kind])
                why: List[str] = []
                if _get(url, dest, why):
                    return dest
                tried.append(f"{src} {url}" + (f": {why[0]}" if why else ""))
            continue
        elif src == "nodd":
            url = NODD.format(d=d, h=h, name=NOMADS_NAMES[kind])
            why = []
            if _get(url, dest, why):
                return dest
            tried.append(f"{src} {url}" + (f": {why[0]}" if why else ""))
            continue
        elif src == "gdex":
            url = GDEX[kind].format(y=f"{cyc:%Y}", d=d)
            tar = cache_dir / Path(url).name
            why = []
            if not tar.is_file() and not _get(url, tar, why):
                tried.append(f"{src} {url}" + (f": {why[0]}" if why else ""))
                continue
            try:
                with tarfile.open(tar, "r:gz") as tf:
                    for m in tf:
                        if m.isfile() and Path(m.name).name.endswith(".nr" if kind == "prepbufr" else ".bufr"):
                            f = tf.extractfile(m)
                            if f is not None:
                                (cache_dir / Path(m.name).name).write_bytes(f.read())
            except (tarfile.TarError, OSError, EOFError):
                tar.unlink(missing_ok=True)
                tried.append(f"gdex {url}: unreadable tar")
                continue
            if (cache_dir / names[1]).is_file():
                return cache_dir / names[1]
            tried.append(f"gdex {url}: no member {names[1]}")
            continue
        else:
            raise RefusedInputError(f"INVALID --sources entry {src!r}: expected some of {list(SOURCES)}")
    return None


def _in_box(lat: np.ndarray, lon: np.ndarray, bounds_wesn) -> np.ndarray:
    w, e, s, n = bounds_wesn
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    return (lat >= s) & (lat <= n) & (((lon - w) % 360.0) <= (e - w))


def _td_from_qv(qv: np.ndarray, p_pa: np.ndarray) -> np.ndarray:
    qv, p = np.asarray(qv, np.float64), np.asarray(p_pa, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.clip(qv, 1e-7, 0.05) * p / (0.622 + 0.378 * np.clip(qv, 1e-7, 0.05))
        x = np.log(e / 611.2)
        td = 273.15 + 243.5 * x / (17.67 - x)
    return np.where(np.isfinite(qv) & np.isfinite(p), td, np.nan)


def _lon180(lon) -> np.ndarray:
    return ((np.asarray(lon, np.float64) + 180.0) % 360.0) - 180.0


def _thin_amv(lat, lon, p, thin_km: float) -> np.ndarray:
    """Keep the first AMV per ``thin_km`` box and 50 hPa layer (woof.obs.wis2.thin_satellite_winds' boxes)."""
    if not thin_km or len(lat) == 0:
        return np.arange(len(lat))
    step = thin_km / 111.2
    row = np.floor((np.asarray(lat) + 90.0) / step).astype(np.int64)
    edge = np.maximum(np.abs(row * step - 90.0), np.abs((row + 1) * step - 90.0))
    ring = np.maximum(1, np.floor(360.0 * np.cos(np.radians(np.minimum(89.9, edge))) / step)).astype(np.int64)
    col = np.floor(((np.asarray(lon) + 180.0) % 360.0) / 360.0 * ring).astype(np.int64)
    layer = np.floor(np.nan_to_num(np.asarray(p, np.float64)) / AMV_THIN_LAYER_PA).astype(np.int64)
    _, first = np.unique(np.stack([row, col, layer], axis=1), axis=0, return_index=True)
    return np.sort(first)


def _cat(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def build_prepbufr(t0: dt.datetime, bounds_wesn, out_dir: Path, *, window_min: int = 60, upper_window_min: int = 90,
                   ro_window_min: int = 180, kinds: Sequence[str] = KINDS, thin_km: float = 25.0,
                   cache_dir: Optional[Path] = None, raw_dir: Optional[Path] = None,
                   sources: Sequence[str] = SOURCES) -> Dict[str, Any]:
    from woof.obs.wis2 import isa_altitude_m, isa_pressure

    from ..engines.global_4dvar import obs_ingest as oi

    bad = [k for k in kinds if k not in KINDS]
    if bad:
        raise RefusedInputError(f"INVALID --kinds {bad}: expected some of {list(KINDS)}")
    cache_dir = Path(cache_dir) if cache_dir is not None else out_dir / "gdas_raw"
    t0_ep = t0.timestamp()
    spans = {"prepbufr": max(int(window_min), int(upper_window_min)), "gpsro": int(ro_window_min)}
    lib = oi._compile_helper()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{t0:%Y%m%dT%H%MZ}"
    written: Dict[str, Any] = {}
    files: Dict[str, List[str]] = {}
    missing: List[str] = []
    decoded: Dict[str, List[Any]] = {k: [] for k in kinds}
    for kind in kinds:
        start = t0 - dt.timedelta(minutes=spans[kind])
        for cyc in gdas_cycles(start, t0):
            tried: List[str] = []
            path = fetch(kind, cyc, cache_dir, raw_dir, sources, tried)
            if path is None:
                missing.append(f"{kind} {cyc:%Y-%m-%dT%HZ} (tried {'; '.join(tried) or 'nothing'})")
                continue
            files.setdefault(kind, []).append(str(path))
            lo, hi = start.timestamp(), t0_ep
            if kind == "prepbufr":
                by_fam, _ = oi.decode_prepbufr(lib, path, lo, hi)
                decoded[kind].append(by_fam)
            else:
                d, _ = oi.decode_gpsro(lib, path, lo, hi)
                decoded[kind].append(d)
    if not files:
        raise MissingDataError(f"NO GDAS FILES for {t0:%Y-%m-%dT%H:%MZ}: {'; '.join(missing)}")
    none = [k for k in kinds if not files.get(k)]
    if none:
        # fork: a kind with no file at all used to leave only the summary's "missing" note (a 2019 GDEX
        # PrepBUFR fetch that failed wrote the RO file alone); it is refused by name, with each try's reason
        raise MissingDataError(f"NO GDAS {', '.join(none)} FILE for {t0:%Y-%m-%dT%H:%MZ}: "
                               + "; ".join(m for m in missing if m.split(" ", 1)[0] in none)
                               + " (fetch it by hand into --raw-dir, or pass --kinds without it)")

    if decoded.get("prepbufr"):
        fam = {f: _cat([b[f] for b in decoded["prepbufr"]]) for f in (FAM_RAOB, FAM_AIRCRAFT, FAM_SFC, FAM_SATWND)}
        # surface: ADPSFC and SFCSHP in [t0 - window, t0]
        s = fam[FAM_SFC]
        m = _in_box(s["lat"], s["lon"], bounds_wesn) & (s["epoch"] >= t0_ep - 60.0 * window_min) & (s["epoch"] <= t0_ep)
        if m.any():
            st = np.asarray([f"sfc:{x}" for x in s["station"][m]], dtype=object)
            p = np.where(np.isfinite(s["p_pa"][m]), s["p_pa"][m], np.nan).astype(np.float64)
            sfc = {"lat": s["lat"][m].astype(np.float64), "lon": _lon180(s["lon"][m]),
                   "epoch": s["epoch"][m].astype(np.float64), "station": st,
                   "T2m_k": s["T_k"][m].astype(np.float64), "qv2m": s["qv"][m].astype(np.float64),
                   "u10": s["u"][m].astype(np.float64), "v10": s["v"][m].astype(np.float64),
                   "elev_m": s["elev_m"][m].astype(np.float64), "psfc_pa": p,
                   "family": np.full(int(m.sum()), "sfc", dtype=object)}
            sfc["split_withheld"] = np.array([is_holdout(_bare(x)) for x in st], dtype=np.int8)
            sfc["in_da_window"] = np.ones(int(m.sum()), dtype=np.int8)
            path = out_dir / f"surface_dense_prepbufr_{tag}.npz"
            np.savez_compressed(path, **sfc)
            written["surface"] = {"path": str(path), "rows": int(m.sum()), "withheld": int(sfc["split_withheld"].sum())}
        t_up = t0_ep - 60.0 * upper_window_min
        for key, stem, groups, zkey in (("soundings", "raob", ((FAM_RAOB, "sonde"),), "z_msl"),
                                        ("aircraft", "acars", ((FAM_AIRCRAFT, "aircraft"), (FAM_SATWND, "amv")), "z_m")):
            parts = []
            for fid, family in groups:
                d = fam[fid]
                m = _in_box(d["lat"], d["lon"], bounds_wesn) & (d["epoch"] >= t_up) & (d["epoch"] <= t0_ep)
                idx = np.flatnonzero(m)
                if family == "amv":
                    idx = idx[_thin_amv(d["lat"][idx], d["lon"][idx], d["p_pa"][idx], thin_km)]
                if idx.size == 0:
                    continue
                p = d["p_pa"][idx].astype(np.float64)
                z = d["z_m"][idx].astype(np.float64)
                need_z = np.isfinite(p) & ~np.isfinite(z)
                if need_z.any():
                    z[need_z] = isa_altitude_m(p[need_z])
                need_p = np.isfinite(z) & ~np.isfinite(p)
                if need_p.any():
                    p[need_p] = isa_pressure(z[need_p])
                parts.append({"lat": d["lat"][idx].astype(np.float64), "lon": _lon180(d["lon"][idx]),
                              "pressure_pa": p, zkey: z, "u": d["u"][idx].astype(np.float64),
                              "v": d["v"][idx].astype(np.float64), "T_k": d["T_k"][idx].astype(np.float64),
                              "Td_k": _td_from_qv(d["qv"][idx], p), "epoch": d["epoch"][idx].astype(np.float64),
                              "station": np.asarray([f"{family}:{x}" for x in d["station"][idx]], dtype=object),
                              "family": np.full(idx.size, family, dtype=object)})
            if not parts:
                continue
            rows = _cat(parts)
            if stem == "acars":
                rows["in_da_window"] = np.ones(len(rows["lat"]), dtype=np.int8)
            train, held = _split(rows)
            path = out_dir / f"{stem}_prepbufr_{tag}.npz"
            np.savez_compressed(path, **train)
            (out_dir / "verif").mkdir(exist_ok=True)
            np.savez_compressed(out_dir / "verif" / f"{stem}_prepbufr_{tag}.npz", **held)
            written[key] = {"path": str(path), "rows": int(len(train["lat"])), "withheld_rows": int(len(held["lat"])),
                            **{f: int(np.sum(train["family"] == f)) for _, f in groups}}

    if decoded.get("gpsro"):
        r = _cat(decoded["gpsro"])
        m = _in_box(r["lat"], r["lon"], bounds_wesn) & (r["epoch"] <= t0_ep)
        if m.any():
            prof = np.asarray([f"ro:{x}@{int(e)}" for x, e in zip(r["station"][m], r["epoch"][m])], dtype=object)
            ro = {"lat": r["lat"][m].astype(np.float64), "lon": _lon180(r["lon"][m]),
                  "z_msl": r["z_m"][m].astype(np.float64), "refractivity_n": r["N_obs"][m].astype(np.float64),
                  "epoch": r["epoch"][m].astype(np.float64),
                  "station": np.asarray([f"ro:{x}" for x in r["station"][m]], dtype=object), "profile": prof,
                  "family": np.full(int(m.sum()), "ro", dtype=object)}
            assert tuple(k for k in ro) == RO_COLUMNS
            ro["split_withheld"] = np.array([is_holdout(p) for p in prof], dtype=np.int8)
            path = out_dir / f"ro_gdas_{tag}.npz"
            np.savez_compressed(path, **ro)
            written["ro"] = {"path": str(path), "rows": int(m.sum()), "profiles": int(len(set(prof))),
                             "withheld_rows": int(ro["split_withheld"].sum())}

    receipt = {"schema": "woof-rda.prepbufr-build/v1", "t0": t0.isoformat(), "bounds_wesn": list(bounds_wesn),
               "window_min": int(window_min), "upper_window_min": int(upper_window_min),
               "ro_window_min": int(ro_window_min), "kinds": list(kinds), "thin_km": float(thin_km),
               "holdout_pct": HOLDOUT_PCT, "files": files, "missing": missing, "written": written}
    (out_dir / f"prepbufr_{tag}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[prepbufr] {json.dumps({k: v.get('rows') for k, v in written.items()})} -> {out_dir}"
          + (f" (missing: {'; '.join(missing)})" if missing else ""))
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    from ..area import builder_bounds
    from .mtg import _utc

    ap = argparse.ArgumentParser(prog="woof rda build-prepbufr", description=__doc__.split("\n\n")[0])
    ap.add_argument("--t0", required=True, help="analysis time (UTC ISO)")
    ap.add_argument("--bounds", default=None, help="W,E,S,N")
    ap.add_argument("--area", default=None, help="the run's --area instead of --bounds (woof_rda.area)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--kinds", default=",".join(KINDS), help="comma list of prepbufr,gpsro")
    ap.add_argument("--window-min", type=int, default=60, help="surface reports from t0 - this (minutes)")
    ap.add_argument("--upper-window-min", type=int, default=90, help="sounding/aircraft levels from t0 - this")
    ap.add_argument("--ro-window-min", type=int, default=180, help="radio occultation profiles from t0 - this")
    ap.add_argument("--thin-km", type=float, default=25.0, help="thin AMVs to one per this many km and 50 hPa")
    ap.add_argument("--sources", default=",".join(SOURCES), help="comma list, in order, of nomads,nodd,gdex")
    ap.add_argument("--raw-dir", type=Path, default=None, help="read GDAS files from here first")
    ap.add_argument("--cache-dir", type=Path, default=None, help="keep fetched files here (default OUT/gdas_raw)")
    args = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    split = lambda s: tuple(x.strip() for x in s.split(",") if x.strip())  # noqa: E731
    build_prepbufr(_utc(args.t0), builder_bounds(args.bounds, args.area, wraps=True), args.out_dir,
                   window_min=args.window_min, upper_window_min=args.upper_window_min,
                   ro_window_min=args.ro_window_min, kinds=split(args.kinds), thin_km=args.thin_km,
                   cache_dir=args.cache_dir, raw_dir=args.raw_dir, sources=split(args.sources))
    return 0


if __name__ == "__main__":
    sys.exit(main())
