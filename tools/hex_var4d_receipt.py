"""Receipt for the hex 4D-Var window: the time and memory of its trajectory, tangent linear and adjoint.

Runs :class:`woof.hex.var.window.HexWindowModel` over a window from MPAS files and reports, per repeat, the
forward run, one TL and one AD over every slot, the device memory in use and its peak after each AD (growth
from one repeat to the next is memory the reverse does not release), and the window's dot product.

    python -m tools.hex_var4d_receipt --grid GRID.nc --background MPASOUT.nc [--dt 1200 --hours 2 --slot 3600]
        [--repeats 3] [--mode exact|fast] [--record FILE | --compare FILE] [--out receipt.json]

``--record FILE`` stores the trajectory's step states, a TL start, forcings and the TL and AD they give;
``--compare FILE`` runs the TL and AD from FILE's TL start and forcings and reports, for the trajectory, the
TL and the AD, each array's largest difference over its largest value.  Each run is about its own trajectory:
the TL reruns the forward step by step and cannot be put on stored states, and an AD about states the TL did
not pass through is not its transpose.  On Metal set WOOF_VAR4D_METAL=1.  The core has no host backend, so there
is no CPU row.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

FIELDS = ("theta", "rho", "qv", "u", "w", "qc", "qr", "qi", "qs", "qg", "pressure_p", "pressure_base",
          "surface_pressure", "uReconstructZonal", "uReconstructMeridional", "u10", "v10")


def _memory(cp, reset=False) -> dict:
    """Bytes in use and the peak since the last reset (MLX's counts on Metal, the pool's on CUDA)."""
    if getattr(cp, "__woof_facade__", False):
        import mlx.core as mx

        if reset:
            mx.reset_peak_memory()
        return {"in_use": int(mx.get_active_memory()), "peak": int(mx.get_peak_memory())}
    pool = cp.get_default_memory_pool()
    if not hasattr(pool, "used_bytes"):
        return {}
    if reset:
        pool.free_all_blocks()
    return {"in_use": int(pool.used_bytes()), "peak": int(pool.total_bytes())}


def _worst(np, a, b):
    """[largest |a - b| over the largest |b|, words that differ, words]."""
    return [float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300), int((a != b).sum()), int(b.size)]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--background", type=Path, required=True)
    p.add_argument("--dt", type=float, default=1200.0)
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--slot", type=int, default=3600, help="seconds between slots")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--mode", default="exact", choices=("exact", "fast"))
    p.add_argument("--record", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    want = "strict" if a.mode == "exact" else "fast"
    # both: the hex engine writes its own choice over the engine's at the first compile
    os.environ["WOOF_HEX_NUMERICS"] = os.environ["GPUWM_NUMERICS"] = want
    import woof  # noqa: F401  (installs the backend's cupy)
    import cupy as cp
    import numpy as np
    from netCDF4 import Dataset

    from woof import backend, numerics
    from woof.hex.var import window as W
    from woof.hex.var.fgat import Slots
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.threedvar import state_from_background

    geom = HexVarGeometry.from_mpas_file(a.grid)
    with Dataset(a.background) as ds:
        fields = {k: np.asarray(ds[k][0], dtype=np.float64) for k in FIELDS if k in ds.variables}
    model = W.HexWindowModel(geom, a.grid, a.background, Slots(0, int(a.hours * 3600), a.slot), dt=a.dt)
    state = state_from_background(fields)
    ref = np.load(a.compare) if a.compare else None
    rows = []
    for _ in range(a.repeats + 1):   # the first builds the kernels
        _memory(cp, reset=True)
        t0 = time.perf_counter()
        run = model.run(fields, state)
        t1 = time.perf_counter()
        if ref is not None:
            g0 = {k: ref[f"g0/{k}"] for k in W.PROGNOSTIC}
            f = [{k: ref[f"forcing/{n}/{k}"] for k in W.PROGNOSTIC} for n in range(run.nslots)]
        else:
            rng = np.random.default_rng(3)
            size = {k: np.abs(run.steps[0][k]).max() for k in W.PROGNOSTIC}
            g0 = {k: 1e-3 * size[k] * rng.standard_normal(run.steps[0][k].shape) for k in W.PROGNOSTIC}
            f = [{k: rng.standard_normal(g0[k].shape) / max(size[k], 1e-30) for k in W.PROGNOSTIC}
                 for _ in range(run.nslots)]
        t2 = time.perf_counter()
        tl = run.tl(g0, run.nslots)
        t3 = time.perf_counter()
        ad = run.ad(f)
        t4 = time.perf_counter()
        lhs = sum(float(np.vdot(tl[n][k], f[n][k])) for n in range(run.nslots) for k in W.PROGNOSTIC)
        rhs = sum(float(np.vdot(g0[k], ad[k])) for k in W.PROGNOSTIC)
        rows.append({"forward_s": t1 - t0, "tl_s": t3 - t2, "ad_s": t4 - t3, "memory": _memory(cp),
                     "dot_relative_error": abs(lhs - rhs) / max(abs(lhs), abs(rhs))})
        print(json.dumps(rows[-1]), flush=True)
    if numerics.mode() != want:
        raise SystemExit(f"asked for {want} numerics, ran {numerics.mode()}")
    steps = len(run.steps) - 1
    rec = {"backend": backend.active(), "numerics": numerics.mode(), "cells": geom.n_cells, "levels": geom.n_levels,
           "steps": steps, "state_bytes": sum(v.nbytes for v in run.steps[0].values()), "repeats": rows}
    if a.record:
        np.savez(a.record, **{f"step/{s}/{k}": v for s, g in enumerate(run.steps) for k, v in g.items()},
                 **{f"g0/{k}": v for k, v in g0.items()}, **{f"ad/{k}": v for k, v in ad.items()},
                 **{f"{what}/{n}/{k}": g[n][k] for what, g in (("forcing", f), ("tl", tl))
                    for n in range(run.nslots) for k in W.PROGNOSTIC})
    if ref is not None:
        rec["forward"] = {f"{s}/{k}": _worst(np, np.asarray(g[k], dtype=np.float64), ref[f"step/{s}/{k}"])
                          for s, g in enumerate(run.steps) for k in W.PROGNOSTIC}
        rec["tl"] = {f"{n}/{k}": _worst(np, tl[n][k], ref[f"tl/{n}/{k}"])
                     for n in range(run.nslots) for k in W.PROGNOSTIC}
        rec["ad"] = {k: _worst(np, ad[k], ref[f"ad/{k}"]) for k in W.PROGNOSTIC}
    text = json.dumps(rec, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
