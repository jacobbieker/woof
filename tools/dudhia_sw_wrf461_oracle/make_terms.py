#!/usr/bin/env python3
"""Aerosol and eclipse inputs for the Dudhia shortwave column oracle.

    make_terms.py BUILD_DIR [--zero]

Reads build.sh's ``dudhia-inputs.npz`` from BUILD_DIR and writes, for the
same columns, the two SWRAD inputs the base oracle leaves out:

    float32 pm2_5_dry, pm2_5_water   each (nz, ncol), k = 1 lowest
    float32 obscur[ncol]

to ``dudhia-terms.bin`` (stream, little-endian, run_swrad_terms.F90 reads
it) and ``dudhia-terms.npz``.  ``--zero`` writes every word as +0 instead
(``dudhia-terms-zero.bin``), which build_terms.sh uses to show that SWRAD
with zero aerosol and obscur = 0 returns the base oracle's words.

Column groups (column index modulo 4): 0 aerosol only, 1 eclipse only,
2 both, 3 neither.  Aerosol profiles decay with height from a surface
concentration (ug m-3) drawn from {0, 3, 25, 120, 900, 6000}; the largest
drive TRANS0 below 1.  One column carries negative words (WRF does not
clamp pm2_5).  Obscuration words include 0, 1 (SOLTOP = 0, the eclipse
return), the float32 just below 1, and 0.25, 0.5, 0.9 and uniform draws.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SEED = 20261222
SURFACE = (0.0, 3.0, 25.0, 120.0, 900.0, 6000.0)
OBSCUR = (0.0, 1.0, float(np.nextafter(np.float32(1), np.float32(0))),
          0.25, 0.5, 0.9)


def build(inputs, rng):
    nz, ncol = inputs["t"].shape
    dz = inputs["dz8w"].astype(np.float64)
    height = np.cumsum(dz, axis=0) - 0.5 * dz
    dry = np.zeros((nz, ncol))
    water = np.zeros((nz, ncol))
    obscur = np.zeros(ncol)
    for c in range(ncol):
        group = c % 4
        if group in (0, 2):
            surface = SURFACE[(c // 4) % len(SURFACE)]
            scale = rng.uniform(800.0, 3000.0)
            dry[:, c] = surface * np.exp(-height[:, c] / scale)
            water[:, c] = dry[:, c] * rng.uniform(0.0, 1.5)
        if group in (1, 2):
            k = (c // 4) % (len(OBSCUR) + 2)
            obscur[c] = OBSCUR[k] if k < len(OBSCUR) else rng.uniform()
    neg = 8
    dry[::3, neg] = -dry[::3, neg] - 1.0
    water[1::3, neg] = -water[1::3, neg] - 0.5
    return {"pm2_5_dry": dry.astype(np.float32),
            "pm2_5_water": water.astype(np.float32),
            "obscur": obscur.astype(np.float32)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build_dir", type=Path)
    ap.add_argument("--zero", action="store_true")
    args = ap.parse_args()
    inputs = dict(np.load(args.build_dir / "dudhia-inputs.npz"))
    terms = build(inputs, np.random.default_rng(SEED))
    if args.zero:
        terms = {k: np.zeros_like(v) for k, v in terms.items()}
    stem = "dudhia-terms-zero" if args.zero else "dudhia-terms"
    with open(args.build_dir / f"{stem}.bin", "wb") as fh:
        for name in ("pm2_5_dry", "pm2_5_water", "obscur"):
            terms[name].astype("<f4").tofile(fh)
    if not args.zero:
        np.savez_compressed(args.build_dir / f"{stem}.npz", **terms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
