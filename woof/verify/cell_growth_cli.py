"""``woof cell-growth``: the opt-in convective cell growth diagnostic (see :mod:`woof.verify.cell_growth`).

* ``woof cell-growth model WRFOUT... --out CELLS.json`` -- track cells in the run, regress lifetime-maximum
  depth on width plus environment (all, narrow and wide cells).
* ``woof cell-growth score WRFOUT... (--radar STORE | --radar-npz NPZ) [--radar-eth NPZ] --out SCORE.json`` --
  the same over radar cells on the model grid (environment from the run), then the model-against-radar scores:
  width-depth slope and the mid-level RH slope of narrow cells.  The ``bkr`` stores hold 2-D composites only,
  so the radar depth needs ``--radar-eth`` (or an ``eth`` array in ``--radar-npz``); without it the scores refuse.

Exit 0 on success, 2 on a refusal (message on stderr).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from woof.verify import cell_growth as cg
from woof.verify.cell_growth_io import RADAR_STORES

_DEPTH = {"eth": "eth_km", "cloud": "cloud_depth_km"}
_WIDTH = {"cell": "width_km", "updraft": "updraft_width_km"}


def _clean(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    return obj


def _config(args) -> cg.CellGrowthConfig:
    return cg.CellGrowthConfig(cell_dbz=args.cell_dbz, echo_top_dbz=args.echo_top_dbz, connectivity=args.connectivity,
                               narrow_km=args.narrow_km, wide_km=args.wide_km)


def _load_npz(path, key, nt):
    with np.load(path) as data:
        if key not in data:
            return None
        arr = np.asarray(data[key], np.float64)
    if arr.ndim != 3 or arr.shape[0] != nt:
        raise ValueError(f"{path}:{key} must be (time, y, x) with {nt} times, got {arr.shape}")
    return list(arr)


def _write(out: Path, doc) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(doc), indent=1) + "\n")


def _summary(label, result) -> None:
    fits = result["fits"]
    print(f"{label}: {result['cells']} cells, {len(result['tracks'])} tracks, {fits['complete_tracks']} complete")
    for part in ("all", "narrow", "wide"):
        f = fits[part]
        if "refused" in f:
            print(f"  {part}: refused ({f['refused']})")
        else:
            coef = ", ".join(f"{k} {v['b']:+.3g}" for k, v in f["coef"].items())
            print(f"  {part}: n {f['n']} r2 {f['r2']:.3f} | {coef}")


def _model(args) -> int:
    from woof.verify.cell_growth_io import read_wrf
    cfg = _config(args)
    frames, times, _, _ = read_wrf(args.wrfout, echo_top_dbz=cfg.echo_top_dbz)
    if not math.isfinite(frames.dt_s):
        raise ValueError("need at least two timed frames to track")
    result = cg.diagnose(frames, cfg, depth=_DEPTH[args.depth], width=_WIDTH[args.width])
    _write(args.out, result)
    _summary("model", result)
    return 0


def _score(args) -> int:
    from woof.verify import cell_growth_io as io
    if args.depth != "eth":
        raise ValueError("score compares 10 dBZ echo tops; radar has no cloud depth (drop --depth cloud)")
    cfg = _config(args)
    frames, times, lat, lon = io.read_wrf(args.wrfout, echo_top_dbz=cfg.echo_top_dbz)
    if not math.isfinite(frames.dt_s):
        raise ValueError("need at least two timed frames to track")
    nt = len(frames.zc)
    if args.radar_npz is not None:
        radar_zc = _load_npz(args.radar_npz, "zc", nt)
        if radar_zc is None:
            raise ValueError(f"{args.radar_npz} has no 'zc' array")
        radar_eth = _load_npz(args.radar_npz, "eth", nt)
        source = Path(args.radar_npz).name
    else:
        if lat is None:
            raise ValueError("the WRF files carry no XLAT/XLONG to put the radar on")
        radar_zc = io.read_bkr_radar(args.radar, times, lat, lon, frames.dx, tolerance_s=args.tolerance_s)
        radar_eth = None
        source = io.RADAR_STORES[args.radar][0]
    if args.radar_eth is not None:
        radar_eth = _load_npz(args.radar_eth, "eth", nt)
        if radar_eth is None:
            raise ValueError(f"{args.radar_eth} has no 'eth' array")
    model = cg.diagnose(frames, cfg, depth=_DEPTH[args.depth], width="width_km")
    radar = cg.diagnose(io.radar_frames(frames, radar_zc, radar_eth, source=source), cfg, depth="eth_km",
                        width="width_km")
    doc = {"schema": cg.SCHEMA + ".score", "model": model, "radar": radar,
           "score": cg.score(model["fits"], radar["fits"])}
    _write(args.out, doc)
    _summary("model", model)
    _summary("radar", radar)
    for name, s in doc["score"].items():
        print(f"{name}: " + (f"refused ({s['refused']})" if "refused" in s else
                             f"model {s['model']:+.3g} radar {s['radar']:+.3g} diff {s['diff']:+.3g} z {s['z']:+.2f}"))
    return 0


def _common(p) -> None:
    p.add_argument("wrfout", nargs="+", type=Path, metavar="WRFOUT", help="WRF history files, in time order")
    p.add_argument("--out", type=Path, required=True, metavar="JSON", help="the result file to write")
    p.add_argument("--depth", choices=sorted(_DEPTH), default="eth",
                   help="model depth: 10 dBZ echo top (default) or cloud top minus MU LCL")
    p.add_argument("--cell-dbz", type=float, default=cg.CellGrowthConfig.cell_dbz,
                   help="a cell is a connected area whose column-maximum reflectivity reaches this (default: %(default)s dBZ)")
    p.add_argument("--echo-top-dbz", type=float, default=cg.CellGrowthConfig.echo_top_dbz,
                   help="the echo top is the greatest height that reaches this (default: %(default)s dBZ)")
    p.add_argument("--connectivity", type=int, choices=(4, 8), default=cg.CellGrowthConfig.connectivity,
                   help="4 joins cells through edges only, 8 also through corners (default: %(default)s)")
    p.add_argument("--narrow-km", type=float, default=cg.CellGrowthConfig.narrow_km,
                   help="a cell narrower than this counts as narrow (default: %(default)s km)")
    p.add_argument("--wide-km", type=float, default=cg.CellGrowthConfig.wide_km,
                   help="a cell wider than this counts as wide (default: %(default)s km)")


def _guard(func):
    def run(args):
        try:
            return func(args)
        except (ValueError, OSError, RuntimeError) as error:
            print(f"woof cell-growth: {error}", file=sys.stderr)
            return 2
    return run


def register_cli(subparsers) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "cell-growth", help="track convective cells; regress max depth on width + environment; score against radar")
    commands = parser.add_subparsers(dest="cell_growth_command", required=True)
    model = commands.add_parser("model", help="cell diagnostic over a run's history files")
    _common(model)
    model.add_argument("--width", choices=sorted(_WIDTH), default="updraft",
                       help="width predictor: cloud-base updraft (default) or reflectivity-cell diameter")
    model.set_defaults(func=_guard(_model))
    sc = commands.add_parser("score", help="model against radar: width-depth slope, narrow-cell RH sensitivity")
    _common(sc)
    src = sc.add_mutually_exclusive_group(required=True)
    src.add_argument("--radar", choices=sorted(RADAR_STORES),
                     help="source.coop bkr composite store")
    src.add_argument("--radar-npz", type=Path, metavar="NPZ",
                     help="radar already on the model grid: zc (time, y, x) dBZ, optional eth (m ASL)")
    sc.add_argument("--radar-eth", type=Path, metavar="NPZ", help="radar echo tops on the model grid: eth (time, y, x), m ASL")
    sc.add_argument("--tolerance-s", type=float, default=300.0, help="radar scan to model time match (s)")
    sc.set_defaults(func=_guard(_score))
    return parser


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="woof")
    register_cli(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
