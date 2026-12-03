#!/usr/bin/env python3
"""Write the v4.8.1 NTU oracle's column batches.

The columns are tools/ntu_wrf461_oracle/make_columns.py's regimes and
variants, in its batch format.  Every batch is a restart batch: NTU_INIT
calls AERO_CONST and leaves the columns' own aerosol tracers, so no batch
reaches INIT_AEROSOL's unfilled top-level read (tools/ntu_wrf471_oracle/
README.md); the cold-start path is unchanged from v4.8.0 to v4.8.1.

usage: make_batches.py OUTDIR [--nz 40]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ntu_wrf461_oracle"))
from make_columns import REGIMES, make_column, write_batch  # noqa: E402

#: name, (regime, variant) members, ccnty, dt, steps, seed
BATCHES = (
    ("A", [(r, v) for r in REGIMES for v in range(8)], 2, 20.0, 3, 1),
    ("B", [(r, v) for r in REGIMES for v in range(8)], 2, 60.0, 3, 2),
    ("C", [(r, v) for r in REGIMES[:4] for v in (1, 2)], 1, 12.0, 2, 3),
    ("D", [(r, v) for r in REGIMES[4:] for v in (1, 2)], 3, 30.0, 2, 4),
    ("E", [(r, v) for r in REGIMES for v in (2,)], 4, 20.0, 2, 5),
    ("L", [(r, v) for r in REGIMES for v in (0, 3)], 2, 30.0, 12, 6),
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--nz", type=int, default=40)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, members, ccnty, dt, steps, seed in BATCHES:
        rng = np.random.default_rng(seed)
        cols = [make_column(r, v, args.nz, rng) for r, v in members]
        write_batch(args.outdir / f"ntu_batch_{name}.bin", cols, args.nz, steps,
                    ccnty, 1, dt)
        meta[name] = dict(columns=[f"{r}/v{v}" for r, v in members], ccnty=ccnty,
                          restart=1, dt=dt, steps=steps, nz=args.nz, seed=seed)
    (args.outdir / "ntu_batches.json").write_text(json.dumps(meta, indent=1) + "\n")
    print({k: len(v["columns"]) for k, v in meta.items()})


if __name__ == "__main__":
    main()
