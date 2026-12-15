"""Which ECMWF open-data starts have a pressure ladder that stops below a model top.

For each cycle in a date range the row's own 0 h index (``init-sources.v1.json``: the primary product's index
template, first mirror) is read, no GRIB is downloaded, and the cycle's pressure levels are compared with the top of
each model vertical grid (standard-atmosphere pressure at the lid; the real column is within a few percent of it).
A ladder whose highest level sits below the lid leaves the init extrapolating above it.

    python tools/probe_ifs_open_data_top.py --source ifs-0p1 --start 2026-10-20 --end 2026-12-14
    python tools/probe_ifs_open_data_top.py --source ifs --start 2024-03-01 --end 2026-12-14 --step-days 7

Measured 2026-12-15 (GCS mirror, 12Z): ifs-0p1 carries 10 hPa from its first cycle on (14 levels), above the hrrrv5
lid (25.9 km, about 22 hPa) and the 30 km global lid (about 12 hPa); the 0.25-degree ifs/oper ladder tops at 50 hPa
until about 2026-05 and holds 9 levels before 2024-03-08.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import urllib.error
import urllib.request
from pathlib import Path

TABLE = Path(__file__).resolve().parents[1] / "woof" / "hex" / "data" / "init-sources.v1.json"
#: model tops (m): hrrrv5's L59 producer grid and the global rows' lid
TOPS_M = {"hrrrv5 (L59)": 25878.7, "global 30 km": 30000.0}


def standard_pressure_hpa(height_m: float) -> float:
    """ICAO standard-atmosphere pressure (hPa) at a geometric height up to 32 km."""
    if height_m <= 11000.0:
        return 1013.25 * (1.0 - 2.25577e-5 * height_m) ** 5.25588
    p11 = 226.32
    if height_m <= 20000.0:
        return p11 * math.exp(-(height_m - 11000.0) / 6341.62)
    p20 = p11 * math.exp(-9000.0 / 6341.62)
    return p20 * (1.0 + 4.6159e-6 * (height_m - 20000.0)) ** -34.1632


def ladder_covers(levels_hpa, top_m: float) -> bool:
    """True when the ladder's highest level is at or above the lid, so nothing above it is extrapolated."""
    return bool(levels_hpa) and min(levels_hpa) <= standard_pressure_hpa(top_m)


def index_template(source: str) -> str:
    row = next(r for r in json.loads(TABLE.read_text())["sources"] if r["id"] == source)
    product = next(p for p in row["products"] if p["role"] == "primary")
    return product["index"]["url"][0]


def pressure_levels(template: str, cycle: dt.datetime):
    url = template.format(yyyymmdd=f"{cycle:%Y%m%d}", hh=f"{cycle:%H}")
    try:
        with urllib.request.urlopen(url, timeout=30) as reply:
            lines = reply.read().decode().splitlines()
    except urllib.error.HTTPError as error:
        return f"HTTP {error.code}"
    return sorted({int(r["levelist"]) for r in map(json.loads, filter(str.strip, lines)) if r.get("levtype") == "pl"})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, help="init-sources row (ifs, ifs-0p1, ifs-gfs-top)")
    ap.add_argument("--start", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--end", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--step-days", type=int, default=1)
    ap.add_argument("--hours", default="0,6,12,18")
    args = ap.parse_args(argv)
    template = index_template(args.source)
    day, last = args.start, None
    while day <= args.end:
        for hour in (int(h) for h in args.hours.split(",")):
            levels = pressure_levels(template, dt.datetime(day.year, day.month, day.day, hour))
            verdict = levels if isinstance(levels, str) else {name: "covered" if ladder_covers(levels, top)
                                                                else "EXTRAPOLATES" for name, top in TOPS_M.items()}
            state = (str(levels), json.dumps(verdict))
            if state != last:
                print(f"{day} {hour:02d}Z  levels={levels}  {verdict}")
                last = state
        day += dt.timedelta(days=args.step_days)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
