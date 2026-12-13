# WOOF-OPTIN: gsi_lightning
# Copyright: calls a port of NOAA-EMC/GSI src/GSD/gsdcloud (LGPL-3.0); see ../LICENSE and ../NOTICE.md.
"""Heating windows from lightning flashes, for ``[radar_heating]``.

Writes, for a prepared root and each window end, the product the radar
latent-heating door reads (:func:`woof.da.radar_tten.read_window_host`):
``<out>/<YYYYmmddTHHMMZ>/ref.f32`` (float32 ``(nz, ny, nx)``) and
``ref.json`` (``gpuwm-obs.radar-tten-ref.v1``, READY, the data digest and
the grid identity :func:`woof.da.forecast_heating.grid_for_prepared` gives,
the same function the door checks against).  On a prepared TREE
(``hierarchy-head/domains/dNN``) each domain gets its own
``<out>/dNN/<stamp>/``; the tree runner reads ``<windows>/dNN``.

The field is GSI's lightning proxy with no radar
(:func:`woof_gsi_lightning.adapter.proxy_reflectivity`): no coverage
(-99999) everywhere except lit columns between 750 m and 12 km.  The
receipt sets ``cone_filled: true``.  GSI merges the proxy AFTER
``build_missing_REFcone`` (``gsdcloudanalysis.F90:688-699``; the RRFS
stand-alone ``gsdcloudanalysis_ref2tten.f90`` does the same), so the door
builds the tendency from this field without running its cone fill again;
on all-no-coverage radar the cone fill changes nothing, so this is GSI's
order exactly.

    WOOF_ENABLE_GSI_LIGHTNING=1 python optional/gsi_lightning/tools/lightning_ref_windows.py \\
        --prepared PREPARED_ROOT --flashes 'LI-2-LFL/*.nc' --out WINDOWS \\
        --start 2026-02-09T12:00Z --window-minutes 10 --windows 1

This module imports default WOOF code; default WOOF code never imports it.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .adapter import height_agl_from_z_w, proxy_reflectivity

SCHEMA = "gpuwm-obs.radar-tten-ref.v1"
SOURCE_ID = "gsi_lightning:convert_lghtn2ref"
GSI_COMMIT = "f5be29ce1ac3a1c89f88f4e67f4153e2092c982b"
HIERARCHY = "hierarchy-head"

ASSUMPTIONS = (
    "counts are flashes per model mass cell (nearest centre, aggregate 1) in "
    "[end - before, end + after); GSI's preprocessor counts NLDN CG strokes "
    "per analysis cell in (-10, +10) min of the analysis time",
    "flashes are used as strokes, times scale (default 1); MTG LI/GLM total "
    "flashes and NLDN CG strokes are different units; --scale-from PRODUCT takes "
    "woof.obs.lightning_calibration's fitted scale (receipt: scale_basis)",
    "h_bk is the mid-layer height above ground from the prepared start state's "
    "interface heights (GSI: hypsometric, from the background p, T, q)",
    "no radar: every column without lightning is no coverage (-99999); the "
    "field is the post-cone-fill reflectivity (cone_filled), as GSI merges it",
)


def _utc(value) -> datetime:
    if isinstance(value, datetime):
        when = value
    else:
        text = str(value).strip().replace("Z", "+00:00")
        when = datetime.fromisoformat(text)
    if when.tzinfo is not None:
        when = when.astimezone(timezone.utc).replace(tzinfo=None)
    return when


def domain_dirs(prepared_root) -> dict[str, Path]:
    """``{"d01": dir}`` for a single-domain root, ``{"dNN": dir, ...}`` for a
    prepared tree's ``hierarchy-head/domains/dNN``."""
    root = Path(prepared_root)
    domains = root / HIERARCHY / "domains"
    if domains.is_dir():
        found = {p.name: p for p in sorted(domains.iterdir())
                 if p.is_dir() and p.name.startswith("d") and p.name[1:].isdigit()}
        if not found:
            raise ValueError(f"{domains} holds no dNN domain directories")
        return found
    return {"d01": root}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_window(directory: Path, ref: np.ndarray, *, identity: str, end: datetime,
                 grid_name: str, extra: dict) -> Path:
    """Write ``ref.f32`` and its READY receipt under ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    data = directory / "ref.f32"
    tmp = data.with_name(data.name + f".tmp{os.getpid()}")
    np.ascontiguousarray(ref, dtype="<f4").tofile(tmp)
    tmp.replace(data)
    receipt = {
        "schema": SCHEMA, "status": "READY",
        "shape": [int(v) for v in ref.shape],
        "data": {"file": data.name, "bytes": data.stat().st_size, "sha256": _sha256(data)},
        "grid": {"identity_sha256": identity, "name": grid_name},
        "window": {"end": end.strftime("%Y-%m-%dT%H:%M:%SZ")},
        "cone_filled": True,
        **extra,
    }
    path = directory / "ref.json"
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return data


def windows_for_domain(domain_dir, flashes, ends, out_dir, *, before_minutes=10.0,
                       after_minutes=10.0, season=1, scale=1.0, sources=(),
                       scale_basis: str = "caller") -> list[dict]:
    """Write one window per end in ``ends`` for one prepared domain; return
    a row per window."""
    from woof.da.forecast_heating import grid_for_prepared
    from woof.obs.lightning import WrfGrid, grid_flashes

    grid = grid_for_prepared(domain_dir)
    identity = grid.identity_sha256()
    height = height_agl_from_z_w(grid.z_w)
    wrf_grid = WrfGrid(np.asarray(grid.lat, dtype=np.float64),
                       np.asarray(grid.lon, dtype=np.float64),
                       float(grid.dx_m), float(grid.dy_m), str(domain_dir))
    names = [f"{_utc(e):%Y%m%dT%H%MZ}" for e in ends]
    if len(set(names)) != len(names):
        raise ValueError("window ends must fall on distinct minutes (each window is a directory named "
                         "by its end minute); use a whole-minute --window-minutes")
    rows = []
    for end in ends:
        end = _utc(end)
        start = end - timedelta(minutes=float(before_minutes))
        stop = end + timedelta(minutes=float(after_minutes))
        # GSI's conversion reads the per-cell count, never the rate, so the rate unit is moot here; an
        # explicit unit keeps a generic CSV table (no product) usable.
        counted = grid_flashes(flashes, wrf_grid, np.datetime64(start, "ms"),
                               np.datetime64(stop, "ms"), reference_area_km2=9.0, reference_seconds=600.0)
        ref, proxy = proxy_reflectivity(counted.count, height, scale=scale, season=season)
        extra = {
            "source": {"id": SOURCE_ID, "lead_class": "observed", "kind": "lightning_proxy",
                       "gsi": {"repository": "NOAA-EMC/GSI", "commit": GSI_COMMIT,
                               "files": ["src/GSD/gsdcloud/convert_lghtn2ref.f90",
                                         "src/GSD/gsdcloud/read_Lightning_cld.f90"],
                               "licence": "LGPL-3.0 (opt-in gsi_lightning)"},
                       "flash_files": [str(s) for s in sources]},
            "flashes": {"start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "end_exclusive": stop.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "in_window": counted.flashes_in_window,
                        "on_grid": counted.flashes_on_grid},
            "counts": {"echo_cells": int(np.count_nonzero(ref >= 0.001)),
                       "no_coverage_cells": int(np.count_nonzero(ref <= -99999.0)),
                       **proxy},
            "scale_basis": scale_basis,
            "assumptions": list(ASSUMPTIONS),
        }
        path = write_window(Path(out_dir) / f"{end:%Y%m%dT%H%MZ}", ref, identity=identity,
                            end=end, grid_name=grid.name, extra=extra)
        rows.append({"end": end.strftime("%Y-%m-%dT%H:%M:%SZ"), "path": str(path),
                     "lit_cells": proxy["lit_cells"], "max_dbz": proxy["max_dbz"],
                     "flashes_on_grid": counted.flashes_on_grid})
    return rows


def window_ends(start, window_minutes: float, windows: int) -> list[datetime]:
    """The door's window ends: ``start + n * window_minutes``, n = 1..windows
    (``RadarHeatingConfig.window_end_minutes``)."""
    start = _utc(start)
    return [start + timedelta(minutes=float(window_minutes) * n) for n in range(1, int(windows) + 1)]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lightning_ref_windows",
        description="GSI's lightning reflectivity proxy (convert_lghtn2ref, LGPL-3.0 opt-in) as "
                    "[radar_heating] windows for a prepared root (single domain or tree)")
    p.add_argument("--prepared", required=True, type=Path,
                   help="the prepared root the forecast runs (woof prep --output-root)")
    p.add_argument("--flashes", action="append", required=True,
                   help="flash file or glob (MTG LI-2-LFL .nc, or time,lat,lon CSV); repeatable")
    p.add_argument("--out", required=True, type=Path,
                   help="the windows root: the [radar_heating] windows value")
    p.add_argument("--start", required=True,
                   help="the leg start (UTC): the run start, or the restart time with anchor = 'restart'")
    p.add_argument("--window-minutes", type=float, default=15.0)
    p.add_argument("--windows", type=int, default=4,
                   help="window count: active_minutes / window_minutes")
    p.add_argument("--before-minutes", type=float, default=10.0,
                   help="flashes from this long before each window end (GSI: 10)")
    p.add_argument("--after-minutes", type=float, default=10.0,
                   help="to this long after it, exclusive (GSI: 10; 0 in real time)")
    p.add_argument("--domains", default=None,
                   help="comma-separated dNN to write (default: every domain of the root)")
    scale = p.add_mutually_exclusive_group()
    scale.add_argument("--scale", type=float, default=None,
                       help="multiply flash counts before the stroke table (default 1: none)")
    scale.add_argument("--scale-from", default=None, metavar="PRODUCT",
                       help="use the flash-to-stroke scale fitted for PRODUCT (glm) in "
                            "woof.obs.lightning_calibration; refused for a product with none (mtg-li-lfl)")
    p.add_argument("--season", type=int, choices=(1, 2), default=1,
                   help="1 summer (GSI's hard-wired value), 2 winter (not GSI's product)")
    p.add_argument("--min-confidence", type=float, default=None,
                   help="drop LI flashes whose flash_filter_confidence is below this")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from woof.obs.lightning import read_flashes

    scale, scale_basis = (1.0 if args.scale is None else args.scale), "explicit" if args.scale is not None \
        else "default (no calibration)"
    if args.scale_from is not None:
        from woof.obs.lightning_calibration import resolve_stroke_scale

        try:
            fitted = resolve_stroke_scale(args.scale_from)
        except ValueError as error:
            print(f"lightning_ref_windows: {error}", file=sys.stderr)
            return 2
        scale = fitted.value
        scale_basis = (f"woof.obs.lightning_calibration {fitted.product}: {fitted.method}; "
                       f"cases {', '.join(fitted.cases)}")

    paths = sorted({p for pattern in args.flashes for p in glob.glob(pattern)})
    if not paths:
        print("lightning_ref_windows: no flash files match", file=sys.stderr)
        return 2
    flashes = read_flashes(paths, min_confidence=args.min_confidence)
    domains = domain_dirs(args.prepared)
    tree = (Path(args.prepared) / HIERARCHY / "domains").is_dir()
    if args.domains:
        wanted = [d.strip() for d in args.domains.split(",") if d.strip()]
        missing = sorted(set(wanted) - set(domains))
        if missing:
            print(f"lightning_ref_windows: {missing} not in {sorted(domains)}", file=sys.stderr)
            return 2
        domains = {k: v for k, v in domains.items() if k in wanted}
    ends = window_ends(args.start, args.window_minutes, args.windows)
    report = {"windows_root": str(args.out), "layout": "tree" if tree else "single",
              "flash_files": len(paths), "flashes_read": len(flashes), "scale": scale,
              "scale_basis": scale_basis, "domains": {}}
    for label, directory in domains.items():
        out = Path(args.out) / label if tree else Path(args.out)
        report["domains"][label] = windows_for_domain(
            directory, flashes, ends, out, before_minutes=args.before_minutes,
            after_minutes=args.after_minutes, season=args.season, scale=scale,
            sources=paths, scale_basis=scale_basis)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
