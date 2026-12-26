"""Synthetic cases for the EF5 CREST oracle (tools/flood_oracle/crest/build_crest.sh).

``write OUT_DIR`` writes one directory per case for ``crest_harness`` (ESRI ASCII DEM, drainage directions and
flow accumulation, per-cell parameters, forcing); ``pack BUILD_DIR FIXTURE_DIR`` reads the harness dumps back and
writes one compressed ``.npz`` per case to ``tests/fixtures/flood/crest/``.  Every input is generated here from a
fixed seed: a 16 x 16 tilted plane draining to a channel column (simple EF5 direction codes), a random branching
basin with cells outside it (ESRI codes), and two independent basins side by side (self-inclusive accumulation).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

NODATA = -9999.0
#: EF5's FLOW_DIR (Defines.h): code -> (dx, dy), rows growing southward.
SIMPLE = {1: (1, 0), 2: (1, -1), 3: (0, -1), 4: (-1, -1), 5: (-1, 0), 6: (-1, 1), 7: (0, 1), 8: (1, 1)}
#: ESRI codes as EF5's ReclassifyDDM maps them.
ESRI_OF_SIMPLE = {1: 1, 8: 2, 7: 4, 6: 8, 5: 16, 4: 32, 3: 64, 2: 128}
CREST_PARAMS = ("wm", "b", "im", "ke", "fc", "iwu")
KW_PARAMS = ("under", "leaki", "th", "isu", "alpha", "beta", "alpha0")
LR_PARAMS = ("coem", "river", "under", "leako", "leaki", "th", "iso", "isu")

NODE_DTYPE = np.dtype([("x", "<i8"), ("y", "<i8"), ("downstream", "<i8"), ("fac", "<i8"), ("channel", "<i8"),
                       ("slope", "<f4"), ("hor_len", "<f4"), ("area", "<f4"), ("contrib_area", "<f4")])
WB_DTYPE = np.dtype([("sm", "<f4"), ("excess_overland", "<f8"), ("excess_interflow", "<f8"), ("act_et", "<f8"),
                     ("sm_percent", "<f4"), ("fast_flow", "<f4"), ("slow_flow", "<f4")])
KW_DTYPE = np.dtype([("fast_flow", "<f4"), ("slow_flow", "<f4"), ("discharge", "<f4"), ("pq", "<f4"),
                     ("po", "<f4"), ("ir", "<f4"), ("target0", "<i8"), ("target1", "<i8"), ("amount0", "<f8"),
                     ("amount1", "<f8"), ("nex_time", "<f8")])
LR_DTYPE = np.dtype([("fast_flow", "<f4"), ("slow_flow", "<f4"), ("discharge", "<f4"), ("res_overland", "<f8"),
                     ("res_interflow", "<f8"),
                     ("ov_target0", "<i8"), ("ov_amount0", "<f8"), ("ov_target1", "<i8"), ("ov_amount1", "<f8"),
                     ("ov_nex_time", "<f8"),
                     ("if_target0", "<i8"), ("if_amount0", "<f8"), ("if_target1", "<i8"), ("if_amount1", "<f8"),
                     ("if_nex_time", "<f8")])


def _accumulation(ddm, valid, *, self_inclusive):
    """Upstream cell counts along simple-coded directions (cells leaving ``valid`` end their path)."""
    ny, nx = ddm.shape
    fam = np.zeros((ny, nx), np.int64)
    for y in range(ny):
        for x in range(nx):
            if not valid[y, x]:
                continue
            cx, cy, seen = x, y, 0
            while True:
                dx, dy = SIMPLE[int(ddm[cy, cx])]
                cx, cy = cx + dx, cy + dy
                if not (0 <= cx < nx and 0 <= cy < ny) or not valid[cy, cx]:
                    break
                fam[cy, cx] += 1
                seen += 1
                if seen > ny * nx:
                    raise RuntimeError("cycle in the drainage directions")
    return fam + (1 if self_inclusive else 0)


def _plane16():
    ny = nx = 16
    ddm = np.zeros((ny, nx), np.int64)
    dem = np.zeros((ny, nx), np.float64)
    for y in range(ny):
        for x in range(nx):
            if x == 8:
                ddm[y, x] = 7
            elif x < 8:
                ddm[y, x] = 8 if (y % 2 and y < ny - 1) else 1
            else:
                ddm[y, x] = 6 if (y % 2 and y < ny - 1) else 5
            dem[y, x] = 20.0 + 0.62 * (ny - 1 - y) + 2.9 * abs(x - 8) + 0.13 * ((7 * x + 3 * y) % 5)
    valid = np.ones((ny, nx), bool)
    return dict(dem=dem, ddm=ddm, valid=valid, outlets=[(8, 14)], cell_size=500.0, esri=False, self_fam=False)


def _grow(ny, nx, outlets, fraction, seed):
    """Random D8 trees grown from the outlets over ``fraction`` of the grid; each outlet drains south."""
    rng = np.random.default_rng(seed)
    ddm = np.zeros((ny, nx), np.int64)
    dem = np.full((ny, nx), np.nan)
    owner = np.full((ny, nx), -1)
    frontier = []
    for b, (x, y) in enumerate(outlets):
        ddm[y, x] = 7
        dem[y, x] = 5.3 + 0.7 * b
        owner[y, x] = b
        frontier.append((x, y))
    target = int(fraction * ny * nx)
    while frontier and np.count_nonzero(owner >= 0) < target:
        k = int(rng.integers(len(frontier)))
        px, py = frontier[k]
        options = []
        for code, (dx, dy) in SIMPLE.items():
            cx, cy = px - dx, py - dy  # a neighbour that would flow into (px, py) along ``code``
            if 0 <= cx < nx and 0 <= cy < ny and owner[cy, cx] < 0:
                options.append((cx, cy, code))
        if not options:
            frontier.pop(k)
            continue
        cx, cy, code = options[int(rng.integers(len(options)))]
        ddm[cy, cx] = code
        owner[cy, cx] = owner[py, px]
        dem[cy, cx] = dem[py, px] + float(rng.uniform(0.2, 2.6))
        frontier.append((cx, cy))
    return ddm, dem, owner >= 0


def _branch():
    ny, nx = 12, 10
    ddm, dem, valid = _grow(ny, nx, [(4, ny - 1)], 0.88, 11)
    return dict(dem=dem, ddm=ddm, valid=valid, outlets=[(4, ny - 1)], cell_size=250.0, esri=True, self_fam=False)


def _two_basins():
    ny, nx = 10, 12
    outlets = [(2, ny - 1), (9, ny - 1)]
    ddm, dem, valid = _grow(ny, nx, outlets, 0.95, 23)
    return dict(dem=dem, ddm=ddm, valid=valid, outlets=outlets, cell_size=1000.0, esri=False, self_fam=True)


GRIDS = {"plane16": _plane16, "branch": _branch, "two_basins": _two_basins}
#: name -> (grid, routing, dt_seconds, steps, channel threshold)
CASES = {
    "plane16_kw": ("plane16", "kw", 3600, 36, 10.0),
    "plane16_lr": ("plane16", "lr", 3600, 36, 10.0),
    "branch_kw": ("branch", "kw", 1800, 48, 6.0),
    "branch_lr": ("branch", "lr", 1800, 48, 6.0),
    "two_basins_kw": ("two_basins", "kw", 900, 48, 9.0),
    "two_basins_lr": ("two_basins", "lr", 900, 48, 9.0),
}


def _params(shape, routing, threshold, seed):
    rng = np.random.default_rng(seed)
    u = lambda lo, hi: rng.uniform(lo, hi, shape)  # noqa: E731
    wb = {"wm": u(80, 200), "b": u(0.05, 1.5), "im": u(0, 15), "ke": u(0.6, 1.1), "fc": u(0.5, 30),
          "iwu": u(20, 95)}
    # EF5's InitializeParameters clamps and substitutions, one cell each
    wb["b"][0, 1] = -0.5
    wb["im"][0, 2] = -3.0
    wb["im"][1, 2] = 130.0
    wb["fc"][1, 3] = -1.0
    wb["iwu"][2, 3] = 120.0
    if routing == "kw":
        r = {"under": u(1, 12), "leaki": u(0.02, 0.4), "th": np.full(shape, threshold), "isu": u(0, 5),
             "alpha": u(0.5, 3), "beta": u(0.4, 0.8), "alpha0": u(0.5, 3)}
        r["leaki"][2, 1] = 1.5
        names = KW_PARAMS
    else:
        r = {"coem": u(100, 1500), "river": u(50, 600), "under": u(1, 30), "leako": u(0.05, 0.5),
             "leaki": u(0.01, 0.2), "th": np.full(shape, threshold), "iso": u(0, 2), "isu": u(0, 2)}
        r["leako"][2, 1] = 1.4
        r["leaki"][3, 1] = -0.2
        names = LR_PARAMS
    stack = [wb[k] for k in CREST_PARAMS] + [r[k] for k in names]
    return np.stack(stack, axis=-1).astype(np.float32)


def _forcing(shape, steps, seed):
    rng = np.random.default_rng(seed)
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    pattern = 0.5 + 0.5 * np.sin(0.7 * xx + 0.3 * yy) ** 2
    out = np.zeros((steps, 2, ny, nx), np.float32)
    for s in range(steps):
        phase = s / steps
        if phase < 0.15 or 0.7 < phase < 0.8:
            amp = 0.0
        elif phase < 0.45:
            amp = 25.0 * np.sin(np.pi * (phase - 0.15) / 0.3)
        else:
            amp = float(rng.uniform(0.0, 0.3))  # drizzle near the PET
        out[s, 0] = amp * pattern * rng.uniform(0.8, 1.2, shape)
        out[s, 1] = 0.05 + 0.35 * max(np.sin(2 * np.pi * s / 24.0), 0.0) * rng.uniform(0.9, 1.1, shape)
    return out


def _asc(path, values, cell_size, *, integer=False):
    ny, nx = values.shape
    lines = [f"ncols {nx}", f"nrows {ny}", "xllcorner 0", "yllcorner 0", f"cellsize {cell_size!r}",
             f"NODATA_value {NODATA!r}"]
    for row in values:
        if integer:
            lines.append(" ".join(str(int(v)) for v in row))
        else:
            lines.append(" ".join(repr(float(np.float32(v))) for v in row))
    path.write_text("\n".join(lines) + "\n")


def grid_inputs(grid):
    """The case grid's DEM (float32), drainage codes as written, accumulation and metadata."""
    g = GRIDS[grid]()
    valid = g["valid"]
    fam = _accumulation(g["ddm"], valid, self_inclusive=g["self_fam"])
    codes = g["ddm"].copy()
    if g["esri"]:
        codes = np.vectorize(lambda c: ESRI_OF_SIMPLE.get(int(c), 0))(codes)
    dem = np.where(valid, g["dem"], NODATA).astype(np.float32)
    ddm = np.where(valid, codes, int(NODATA)).astype(np.float32)
    famf = np.where(valid, fam, int(NODATA)).astype(np.float32)
    return dict(dem=dem, ddm=ddm, fam=famf, outlets=np.array(g["outlets"], np.int64),
                cell_size=float(g["cell_size"]), esri=bool(g["esri"]), self_fam=bool(g["self_fam"]))


def write(out_dir):
    out_dir = Path(out_dir)
    for i, (name, (grid, routing, dt, steps, threshold)) in enumerate(CASES.items()):
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        g = grid_inputs(grid)
        _asc(d / "dem.asc", g["dem"], g["cell_size"])
        _asc(d / "ddm.asc", g["ddm"], g["cell_size"], integer=True)
        _asc(d / "fam.asc", g["fam"], g["cell_size"], integer=True)
        shape = g["dem"].shape
        _params(shape, routing, threshold, 100 + i).tofile(d / "params.bin")
        _forcing(shape, steps, 200 + i).tofile(d / "forcing.bin")
        lines = [f"routing {routing}", f"steps {steps}", f"dt_seconds {dt}",
                 f"esriddm {'true' if g['esri'] else 'false'}", f"selffam {'true' if g['self_fam'] else 'false'}"]
        lines += [f"outlet {x} {y}" for x, y in g["outlets"]]
        (d / "case.txt").write_text("\n".join(lines) + "\n")


def pack(build_dir, fixture_dir):
    build_dir, fixture_dir = Path(build_dir), Path(fixture_dir)
    fixture_dir.mkdir(parents=True, exist_ok=True)
    for name, (grid, routing, dt, steps, _threshold) in CASES.items():
        d = build_dir / "cases" / name
        nodes = np.fromfile(d / "nodes.bin", NODE_DTYPE)
        n = len(nodes)
        route = KW_DTYPE if routing == "kw" else LR_DTYPE
        step = np.dtype([("wb", WB_DTYPE, (n,)), ("route", route, (n,))])
        raw = np.fromfile(d / "steps.bin", step)
        if raw.shape != (steps,):
            raise RuntimeError(f"{name}: {raw.shape[0]} steps dumped, {steps} expected")
        g = grid_inputs(grid)
        shape = g["dem"].shape
        params = np.fromfile(d / "params.bin", np.float32).reshape(*shape, -1)
        forcing = np.fromfile(d / "forcing.bin", np.float32).reshape(steps, 2, *shape)
        out = dict(dem=g["dem"], ddm=g["ddm"], fam=g["fam"], outlets=g["outlets"],
                   cell_size=np.float64(g["cell_size"]), esri=np.bool_(g["esri"]), self_fam=np.bool_(g["self_fam"]),
                   routing=np.str_(routing), dt_seconds=np.int64(dt), params=params, forcing=forcing)
        for field in NODE_DTYPE.names:
            out[f"node_{field}"] = nodes[field]
        for field in WB_DTYPE.names:
            out[f"wb_{field}"] = raw["wb"][field]
        for field in route.names:
            out[f"route_{field}"] = raw["route"][field]
        np.savez_compressed(fixture_dir / f"{name}.npz", **out)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "write":
        write(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "pack":
        pack(sys.argv[2], sys.argv[3])
    else:
        sys.exit("usage: crest_cases.py write OUT_DIR | pack BUILD_DIR FIXTURE_DIR")
