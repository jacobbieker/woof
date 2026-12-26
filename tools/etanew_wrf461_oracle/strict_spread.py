#!/usr/bin/env python3
"""How far the Eta Ferrier port moves when its input moves by one rounding step.

usage: GPUWM_WRF_EXACT=1 strict_spread.py COLUMNS_INPUTS_CSV OUT_NPZ [SEEDS]

Runs the oracle columns once as they are, then SEEDS times (default 8) with
theta, qv, qt and p, and before each later step the carried theta, qv and qt,
moved by -1, 0 or +1 binary32 step at random.  Saves, per output field, the
largest relative change at each (step, column, level).  The scheme branches
on thresholds (EPSQ = 1e-12 for condensate), so a cell on one can change by
its whole value: tests/test_etanew_mp95_oracle_gpu.py reads the result to
tell such a cell from a loss of accuracy.
"""

from __future__ import annotations

import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_port import read_inputs  # noqa: E402

CARRIED = ("th", "qv", "qt", "f_ice", "f_rain", "f_rimef")
LEVEL_FIELDS = CARRIED + ("qc", "qr", "qs")
SURFACE_FIELDS = ("rainnc", "rainncv", "sr")


def _moved(rng, a):
    way = rng.integers(-1, 2, a.shape)
    to = np.where(way > 0, np.inf, -np.inf).astype(np.float32)
    return np.where((way == 0) | (a == 0), a, np.nextafter(a, to))


def run(cols, seed=None):
    """Every output of every step, as arrays (step, column, level)."""
    import woof.core.etanew as eta  # first: on Metal, woof provides cupy
    import cupy as cp

    rng = np.random.default_rng(seed)
    index = {ic: j for j, ic in enumerate(cols)}
    first = next(iter(cols.values()))
    nz, nsteps = first["p"].size, first["nsteps"]
    out = {n: np.zeros((nsteps, len(cols), nz if n in LEVEL_FIELDS else 1), np.float32)
           for n in LEVEL_FIELDS + SURFACE_FIELDS}
    by_dt = OrderedDict()
    for ic, meta in cols.items():
        by_dt.setdefault(float(meta["dt"]), []).append(ic)

    def device(a):
        return cp.asarray(np.ascontiguousarray(a), cp.float32)

    for dt, ids in by_dt.items():
        setup = eta.etanew_init(np.float32(dt))
        at = [index[ic] for ic in ids]

        def stack(name):
            a = np.stack([cols[i][name] for i in ids], axis=1)
            return device(_moved(rng, a) if seed is not None and name in ("th", "qv", "qt", "p") else a)
        f = {n: stack(n) for n in CARRIED}
        p, pii, dz8w, rho = (stack(n) for n in ("p", "pi", "dz8w", "rho"))
        for n in ("qc", "qr", "qs"):
            f[n] = cp.zeros((nz, len(ids)), cp.float32)
        s = {"rainnc": device(np.array([cols[i]["rainnc"] for i in ids], np.float32)),
             "rainncv": cp.zeros(len(ids), cp.float32), "sr": cp.zeros(len(ids), cp.float32)}
        for step in range(nsteps):
            if seed is not None and step:
                for n in ("th", "qv", "qt"):
                    f[n] = device(_moved(rng, cp.asnumpy(f[n])))
            eta.launch_column(setup, f["th"], f["qv"], f["qt"], f["qc"], f["qr"], f["qs"], f["f_ice"], f["f_rain"],
                              f["f_rimef"], p, pii, rho, dz8w, s["rainnc"], s["rainncv"], s["sr"], np.float32(dt))
            for n, a in f.items():
                out[n][step, at] = cp.asnumpy(a).T
            for n, a in s.items():
                out[n][step, at, 0] = cp.asnumpy(a)
    return out


def relative(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    top = np.maximum(np.abs(a), np.abs(b))
    return np.abs(a - b) / np.where(top > 0, top, 1.0)


def main(argv):
    if len(argv) not in (3, 4):
        sys.exit(__doc__)
    cols = read_inputs(Path(argv[1]))
    still = run(cols)
    spread = {n: np.zeros(a.shape) for n, a in still.items()}
    for seed in range(int(argv[3]) if len(argv) == 4 else 8):
        for n, a in run(cols, seed).items():
            np.maximum(spread[n], relative(a, still[n]), out=spread[n])
    np.savez(argv[2], columns=np.array(list(cols)), **spread)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
