#!/usr/bin/env python3
"""Build and verify mesh_receipt.json from a WOOF-HEX-A regional work directory."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from typing import Optional
import netCDF4 as nc

#: The boundary span the receipt asks for without --min-lbc-files (upstream: 4 hourly files), and the fewest files.
LBC_SPAN_HOURS = 3.0
LBC_MIN_FILES = 3


def default_min_lbc_files(lbc_files: list) -> int:
    """Fork: the files needed to span :data:`LBC_SPAN_HOURS` at the interval of ``lbc.YYYY-MM-DD_HH.MM.SS.nc``
    names (their smallest step), and at least :data:`LBC_MIN_FILES`: 4 hourly (upstream's fixed default),
    3 three-hourly (GDEX GFS, ifs-gfs-top).  Fewer than two parsable names keep upstream's 4."""
    import datetime as dt
    import math

    times = []
    for name in lbc_files:
        try:
            times.append(dt.datetime.strptime(str(name)[4:-3], "%Y-%m-%d_%H.%M.%S"))
        except ValueError:
            continue
    times = sorted(set(times))
    if len(times) < 2:
        return 4
    step_h = min((b - a).total_seconds() for a, b in zip(times, times[1:])) / 3600.0
    return max(LBC_MIN_FILES, int(math.ceil(LBC_SPAN_HOURS / step_h - 1e-9)) + 1)


def resolve_recorded(recorded: str, work_dir: Path, mesh_dir: Path, size: Optional[int] = None) -> Path:
    """The file a hex stage recorded in mesh-rows.json, found under the work folder first.

    The stages record absolute paths. A work folder moved or copied after its stages ran (to another machine or
    another disk) still holds its files, at a new place: the recorded path then names nothing, or the old copy. The
    longest tail of the recorded path that names a file under ``work_dir`` (or its ``mesh`` folder) is that file in
    the folder given; a size recorded with the row (``grid_bytes``, ``static_bytes``) must match. A relative record is
    read against the work folder and its mesh folder. The recorded path, as recorded, is the fallback (a file kept
    outside the work folder, such as a shared mesh cache)."""
    p = Path(recorded)
    if p.is_absolute():
        parts = p.parts[1:]
        tails = [Path(*parts[i:]) for i in range(len(parts))]
    else:
        tails = [p]
    for tail in tails:
        for base in (work_dir, mesh_dir):
            c = base / tail
            if c.is_file() and (size is None or c.stat().st_size == int(size)):
                return p if p.is_file() and c.samefile(p) else c
    return p


def main() -> int:
    from woof_rda.errors import RefusedInputError
    class _MRArgParser(argparse.ArgumentParser):
        def error(self, message: str) -> None:
            raise RefusedInputError(f"INVALID ARGUMENT: {message}")
    ap = _MRArgParser(description="Write verified mesh_receipt.json from WOOF-HEX-A regional outputs")
    ap.add_argument("--work-dir", type=Path, required=True, help="WOOF-HEX-A regional work directory")
    ap.add_argument("--lbc-dir", type=Path, default=None, help="Override LBC directory (default: work-dir/mesh/*.lbc)")
    ap.add_argument("--dt-s", type=float, default=18.0, help="Timestep seconds (default: 18)")
    ap.add_argument("--min-lbc-files", type=int, default=None,
                    help="Minimum LBC files required (default: enough to span 3 h at the files' interval, and at "
                         "least 3: 4 hourly files, 3 three-hourly files)")
    ap.add_argument("--wait-s", type=float, default=900.0,
                    help="Seconds to wait for the boundary files the series announces (lbc-series.json)")
    ap.add_argument("--out", type=Path, required=True, help="Output mesh_receipt.json path")
    args = ap.parse_args()

    mesh_dir = args.work_dir / "mesh"
    rows_p = mesh_dir / "mesh-rows.json"
    if not rows_p.is_file():
        print(f"ERROR: missing {rows_p}", file=sys.stderr)
        return 4
    rows = json.loads(rows_p.read_text(encoding="utf-8")).get("rows", [])
    cull_rows = [r for r in rows if r.get("kind") == "generated-cull" or str(r.get("name", "")).startswith("q")]
    if not cull_rows:
        print(f"ERROR: no generated-cull row in {rows_p}", file=sys.stderr)
        return 3
    row = cull_rows[0]
    row_name = str(row["name"])
    grid_cands = sorted(mesh_dir.glob("*-cull.grid.nc"))
    static_cands = sorted(mesh_dir.glob("*-cull.static.nc"))
    if not row.get("grid") and not grid_cands:
        print(f"ERROR: missing *-cull.grid.nc in {mesh_dir}", file=sys.stderr)
        return 4
    if not row.get("static") and not static_cands:
        print(f"ERROR: missing *-cull.static.nc in {mesh_dir}", file=sys.stderr)
        return 4
    grid_nc = (resolve_recorded(row["grid"], args.work_dir, mesh_dir, row.get("grid_bytes")) if row.get("grid")
               else grid_cands[0])
    static_nc = (resolve_recorded(row["static"], args.work_dir, mesh_dir, row.get("static_bytes")) if row.get("static")
                 else static_cands[0])
    for role, rec_p, got in (("grid_nc", row.get("grid"), grid_nc), ("static_nc", row.get("static"), static_nc)):
        if rec_p and Path(rec_p) != got:
            print(f"{role}: recorded {rec_p}, read from {got} (the work folder moved after its stages ran)")
    init_nc = args.work_dir / "init" / "init.nc"
    if args.lbc_dir is not None:
        lbc_dir = args.lbc_dir
    else:
        cands = sorted(mesh_dir.glob("*-cull.lbc"))
        if not cands:
            print(f"ERROR: no *-cull.lbc directory under {mesh_dir}", file=sys.stderr)
            return 4
        lbc_dir = cands[0]

    for role, p in (("grid_nc", grid_nc), ("static_nc", static_nc), ("init_nc", init_nc)):
        if not p.is_file():
            print(f"ERROR: missing {role}: {p}", file=sys.stderr)
            return 4
    series_p = lbc_dir / "lbc-series.json"
    if series_p.is_file():
        # the boundary producer can still be writing when the stage returns: wait for every announced hour
        wanted = [f"lbc.{t.replace(':', '.')}.nc" for t in json.loads(series_p.read_text(encoding="utf-8"))
                  .get("valid_times", [])]
        deadline = time.monotonic() + max(0.0, float(args.wait_s))
        missing = [n for n in wanted if not (lbc_dir / (n + ".ready.json")).is_file()]
        while missing and time.monotonic() < deadline:
            time.sleep(2.0)
            missing = [n for n in wanted if not (lbc_dir / (n + ".ready.json")).is_file()]
        if missing:
            print(f"ERROR: {len(missing)} of {len(wanted)} boundary files the series announces are not ready "
                  f"after {args.wait_s:.0f} s: {', '.join(missing)}", file=sys.stderr)
            return 4
    lbc_files = sorted(p.name for p in lbc_dir.glob("lbc.*.nc"))
    need = args.min_lbc_files if args.min_lbc_files is not None else default_min_lbc_files(lbc_files)
    if len(lbc_files) < need:
        print(f"ERROR: found {len(lbc_files)} LBC files in {lbc_dir}, need >= {need}", file=sys.stderr)
        return 4

    with nc.Dataset(str(init_nc), "r") as ds:
        nCells = len(ds.dimensions["nCells"])
        nEdges = len(ds.dimensions["nEdges"])
        nVert = len(ds.dimensions["nVertLevels"])
        raw_x = ds["xtime"][0]
        xtime = (raw_x.tobytes().decode("ascii", errors="ignore") if hasattr(raw_x, "tobytes") else "".join(str(c) for c in raw_x)).split("\x00")[0].strip()

    rec = {
        "schema": "woof-rda-mesh-receipt/1",
        "mesh_row": row_name,
        "mesh_rows_json": str(rows_p.resolve()),
        "grid_nc": str(grid_nc.resolve()),
        "static_nc": str(static_nc.resolve()),
        "init_nc": str(init_nc.resolve()),
        "init_xtime": xtime,
        "lbc_dir": str(lbc_dir.resolve()),
        "lbc_files": lbc_files,
        "nCells": nCells,
        "nEdges": nEdges,
        "nVertLevels": nVert,
        "dt_s": float(args.dt_s),
    }
    # fork (plan item R3): the start and boundary sources the regional door used, which a fork background checks
    from woof_rda.backgrounds import work_dir_sources
    rec.update(work_dir_sources(args.work_dir))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}: row={row_name} nCells={nCells} nVert={nVert} xtime={xtime} lbcs={len(lbc_files)}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
