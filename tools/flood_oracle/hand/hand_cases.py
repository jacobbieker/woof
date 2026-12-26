"""Synthetic cases for the EF5 HAND oracle (tools/flood_oracle/hand/build_hand.sh).

``write OUT_DIR`` writes one directory per case for ``hand_harness`` (the CREST oracle's synthetic grids from
tools/flood_oracle/crest/crest_cases.py, per-cell parameters and discharge fields); ``pack BUILD_DIR FIXTURE_DIR``
reads the dumps back and writes one compressed ``.npz`` per case to ``tests/fixtures/flood/hand/``.  The grids are
a tilted valley (16 x 16 plane draining to a channel column), a random branching basin (ESRI codes, three hillslope cells lowered below their channel) and two basins
side by side whose eastern half has a channel threshold no cell reaches, so some flow paths meet no channel cell.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "crest"))
import crest_cases  # noqa: E402

KW_PARAMS = crest_cases.KW_PARAMS
SI_PARAMS = ("alpha", "beta")
NODE_DTYPE = np.dtype([("x", "<i8"), ("y", "<i8"), ("downstream", "<i8"), ("fac", "<i8"), ("channel", "<i8"),
                       ("channel_index", "<i8"), ("elevation", "<f4"), ("elevation_channel", "<f4"),
                       ("elev_diff", "<f4"), ("alpha", "<f4"), ("beta", "<f4")])
FLOWS = 6
#: name -> (grid, channel threshold west of the middle column, east of it)
CASES = {
    "plane16": ("plane16", 10.0, 10.0),
    "branch": ("branch", 6.0, 6.0),
    "two_basins": ("two_basins", 9.0, 1.0e9),
}


def grid_inputs(grid):
    """The CREST oracle's grid; in the branching basin three hillslope cells sit below their channel (HAND < 0)."""
    g = crest_cases.grid_inputs(grid)
    if grid == "branch":
        dem = g["dem"]
        rows, cols = np.nonzero((dem != np.float32(crest_cases.NODATA)) & (dem > np.float32(9.0)))
        for y, x in list(zip(rows, cols))[:3]:
            dem[y, x] = np.float32(2.5)
    return g


def _params(shape, th_west, th_east, seed):
    rng = np.random.default_rng(seed)
    u = lambda lo, hi: rng.uniform(lo, hi, shape)  # noqa: E731
    nx = shape[1]
    th = np.where(np.arange(nx)[None, :] < nx // 2, th_west, th_east) * np.ones(shape)
    r = {"under": u(1, 12), "leaki": u(0.02, 0.4), "th": th, "isu": u(0, 5), "alpha": u(0.5, 3),
         "beta": u(0.4, 0.8), "alpha0": u(0.5, 3)}
    si = {"alpha": u(0.05, 2.0), "beta": u(0.2, 0.9)}
    si["beta"][0, :3] = (0.0, 1.0, 1.5)
    stack = [r[k] for k in KW_PARAMS] + [si[k] for k in SI_PARAMS]
    return np.stack(stack, axis=-1).astype(np.float32)


def _discharge(shape, seed):
    """Six fields (m3/s): none, moderate, large, signed with zeros, tiny, and moderate with NaN cells."""
    rng = np.random.default_rng(seed)
    out = np.zeros((FLOWS,) + shape, np.float32)
    out[1] = rng.uniform(0.0, 50.0, shape)
    out[2] = rng.uniform(100.0, 5000.0, shape)
    out[3] = rng.uniform(-5.0, 20.0, shape)
    out[3][rng.uniform(size=shape) < 0.15] = 0.0
    out[4] = 10.0 ** rng.uniform(-6.0, -2.0, shape)
    out[5] = rng.uniform(0.0, 80.0, shape)
    out[5][rng.uniform(size=shape) < 0.2] = np.nan
    return out


def write(out_dir):
    out_dir = Path(out_dir)
    for i, (name, (grid, th_west, th_east)) in enumerate(CASES.items()):
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        g = grid_inputs(grid)
        crest_cases._asc(d / "dem.asc", g["dem"], g["cell_size"])
        crest_cases._asc(d / "ddm.asc", g["ddm"], g["cell_size"], integer=True)
        crest_cases._asc(d / "fam.asc", g["fam"], g["cell_size"], integer=True)
        shape = g["dem"].shape
        _params(shape, th_west, th_east, 300 + i).tofile(d / "params.bin")
        _discharge(shape, 400 + i).tofile(d / "discharge.bin")
        lines = [f"flows {FLOWS}", f"esriddm {'true' if g['esri'] else 'false'}",
                 f"selffam {'true' if g['self_fam'] else 'false'}"]
        lines += [f"outlet {x} {y}" for x, y in g["outlets"]]
        (d / "case.txt").write_text("\n".join(lines) + "\n")


def pack(build_dir, fixture_dir):
    build_dir, fixture_dir = Path(build_dir), Path(fixture_dir)
    fixture_dir.mkdir(parents=True, exist_ok=True)
    for name, (grid, _w, _e) in CASES.items():
        d = build_dir / "cases" / name
        nodes = np.fromfile(d / "nodes.bin", NODE_DTYPE)
        n = len(nodes)
        depth = np.fromfile(d / "depth.bin", np.float32)
        if depth.size != FLOWS * n:
            raise RuntimeError(f"{name}: {depth.size} depth words dumped, {FLOWS * n} expected")
        g = grid_inputs(grid)
        shape = g["dem"].shape
        out = dict(dem=g["dem"], ddm=g["ddm"], fam=g["fam"], outlets=g["outlets"],
                   cell_size=np.float64(g["cell_size"]), esri=np.bool_(g["esri"]), self_fam=np.bool_(g["self_fam"]),
                   params=np.fromfile(d / "params.bin", np.float32).reshape(*shape, -1),
                   discharge=np.fromfile(d / "discharge.bin", np.float32).reshape(FLOWS, *shape),
                   depth=depth.reshape(FLOWS, n))
        for field in NODE_DTYPE.names:
            out[f"node_{field}"] = nodes[field]
        np.savez_compressed(fixture_dir / f"{name}.npz", **out)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "write":
        write(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "pack":
        pack(sys.argv[2], sys.argv[3])
    else:
        sys.exit("usage: hand_cases.py write OUT_DIR | pack BUILD_DIR FIXTURE_DIR")
