"""The hex 4D-Var window's TL and AD on two GPUs about one shared trajectory.

Two GPUs' binary32 forwards round differently (``powf``, the damping profile's sine), and the monotonic limiter's
branches follow the forward, so TL and AD about each GPU's own trajectory differ by far more than their own rounding:
a change of one rounding in the start fields moves the scalars' TL and AD by tenths.  This compares them on identical
inputs instead: one GPU records the arrays of every forward launch, the other runs with them.

    python -m tools.hex_var4d_replay record --grid GRID.nc --background MPASOUT.nc --file F.npz [--steps 1] [--dt 1200]
    python -m tools.hex_var4d_replay replay --grid GRID.nc --background MPASOUT.nc --file F.npz [--out receipt.json]

``replay`` gives every forward launch, in the TL and in the AD, the recording's arrays before it and after it.  It
lists the kernels whose output differs on those identical inputs, and compares the TL and the AD with the
recording's (the limit is 1e-12 of each field's largest value).  Hydrometeors and humidity below 1e-30 are set to
zero at the start, as one GPU flushes subnormals where another keeps them.  Strict numerics.  On Metal set
WOOF_VAR4D_METAL=1.  A recording takes about 90 MB a step on 2,562 cells x 6 levels.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

from tools.hex_var4d_receipt import FIELDS, _worst

SCALARS = ("qv", "qc", "qr", "qi", "qs", "qg")
LIMIT = 1e-12


class Launches:
    """Wraps the observed cache's kernels: records each launch's arrays, or puts a recording's in their place."""

    def __init__(self, cp, np, ref=None) -> None:
        self.cp, self.np, self.ref = cp, np, ref
        self.want = json.loads(str(ref["log"])) if ref is not None else None
        self.phase, self.log, self.blobs = None, {"tl": [], "ad": []}, {}
        self.written = {f"{r['name']} {i}" for rows in (self.want or {}).values() for r in rows
                        for i in r["post"] if r["post"][i] != r["pre"][i]}
        self.start(None)

    def start(self, phase) -> None:
        """Count launches from 0 in ``phase`` ("tl", "ad", or None: neither recorded nor replayed)."""
        self.phase, self.count = phase, 0
        self.reset, self.differ = collections.Counter(), {}

    def _arrays(self, args) -> dict:
        cp, np = self.cp, self.np
        return {str(i): np.ascontiguousarray(cp.asnumpy(a)) for i, a in enumerate(args)
                if isinstance(a, cp.ndarray) and a.dtype in (cp.float32, cp.float64) and a.size}

    def _key(self, v) -> str:
        h = hashlib.sha1(v.tobytes()).hexdigest()
        if self.ref is None and h not in self.blobs:
            self.blobs[h] = v.copy()
        return h

    def _put(self, args, have, want, on_change) -> None:
        for i, h in want.items():
            if self._key(have[i]) != h:
                v = self.ref["b" + h]
                on_change(i, have[i], v)
                args[int(i)][...] = self.cp.asarray(v)

    def __call__(self, kernel, name, grid, block, args, kw):
        if self.phase is None:
            return kernel(grid, block, args, **kw)
        n, self.count = self.count, self.count + 1
        pre = self._arrays(args)
        if self.ref is None:
            before = {i: self._key(v) for i, v in pre.items()}
            res = kernel(grid, block, args, **kw)
            self.log[self.phase].append({"name": name, "pre": before,
                                         "post": {i: self._key(v) for i, v in self._arrays(args).items()}})
            return res
        row = self.want[self.phase][n]
        if row["name"] != name:
            raise SystemExit(f"{self.phase} launch {n} is {name}, the recording's is {row['name']}")

        def reset(i, _have, _want):
            if f"{name} {i}" not in self.written:   # an input (an output's old words do not matter)
                self.reset[f"{name} {i}"] += 1

        def differ(i, have, want):
            worst = self.differ.setdefault(f"{name} {i}", [0.0, 0, 0])
            r = _worst(self.np, have.astype(self.np.float64), want.astype(self.np.float64))
            self.differ[f"{name} {i}"] = [max(worst[0], r[0]), worst[1] + r[1], worst[2] + r[2]]

        self._put(args, pre, row["pre"], reset)
        res = kernel(grid, block, args, **kw)
        self._put(args, self._arrays(args), row["post"], differ)
        return res


def watch(engine, launches) -> None:
    """Route the kernels of every observing cache made from here on through ``launches``."""
    plain = engine.ObservingKernelCache._observe

    def observe(self, kernel_key, kernel, name="", module_key=""):
        class Watched:
            def __call__(_self, grid, block, args, **kw):
                return launches(kernel, str(name or kernel_key), grid, block, args, kw)

            def __getattr__(_self, item):
                return getattr(kernel, item)

        return plain(self, kernel_key, Watched(), name, module_key)

    engine.ObservingKernelCache._observe = observe


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("what", choices=("record", "replay"))
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--background", type=Path, required=True)
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--dt", type=int, default=1200)
    p.add_argument("--steps", type=int, default=1, help="of the recording")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    os.environ["WOOF_HEX_NUMERICS"] = os.environ["GPUWM_NUMERICS"] = "strict"
    import woof  # noqa: F401  (installs the backend's cupy)
    import cupy as cp
    import numpy as np
    from netCDF4 import Dataset

    from woof import backend, numerics
    from woof.hex.ad.compiled import engine
    from woof.hex.var import window as W
    from woof.hex.var.fgat import Slots
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.threedvar import state_from_background

    ref = np.load(a.file) if a.what == "replay" else None
    if ref is not None:
        a.steps, a.dt = int(ref["steps"]), int(ref["dt"])
    launches = Launches(cp, np, ref)
    watch(engine, launches)
    geom = HexVarGeometry.from_mpas_file(a.grid)
    with Dataset(a.background) as ds:
        fields = {k: np.asarray(ds[k][0], dtype=np.float64) for k in FIELDS if k in ds.variables}
    for k in set(SCALARS) & set(fields):
        fields[k] = np.where(np.abs(fields[k]) < 1e-30, 0.0, fields[k])
    window = a.steps * a.dt
    model = W.HexWindowModel(geom, a.grid, a.background, Slots(0, window, window), dt=float(a.dt))
    run = model.run(fields, state_from_background(fields))
    if ref is None:
        rng, s0 = np.random.default_rng(3), run.steps[0]
        size = {k: max(float(np.abs(s0[k]).max()), 1e-30) for k in W.PROGNOSTIC}
        g0 = {k: 1e-3 * size[k] * rng.standard_normal(s0[k].shape) for k in W.PROGNOSTIC}
        f = {k: rng.standard_normal(s0[k].shape) / size[k] for k in W.PROGNOSTIC}
    else:
        # the reverse restarts every step from the stored states
        run.steps = [{k: ref[f"step/{s}/{k}"] for k in own} for s, own in enumerate(run.steps)]
        g0, f = ({k: ref[f"{what}/{k}"] for k in W.PROGNOSTIC} for what in ("g0", "f"))
    rec = {"what": a.what, "backend": backend.active(), "numerics": numerics.mode(), "cells": geom.n_cells,
           "levels": geom.n_levels, "steps": a.steps}
    if ref is not None:   # a launch's tangent is taken before the launch: one run puts static arrays in place
        launches.start("tl")
        run.tl(g0, 2)
        rec["static_arrays_reset"] = dict(launches.reset)
    launches.start("tl")
    tl = run.tl(g0, 2)[1]
    seen = {"tl": (launches.count, dict(launches.reset), dict(launches.differ))}
    launches.start("ad")
    ad = run.ad([{}, f])
    seen["ad"] = (launches.count, dict(launches.reset), dict(launches.differ))
    launches.start(None)
    lhs, rhs = (sum(float(np.vdot(x[k], y[k])) for k in W.PROGNOSTIC) for x, y in ((tl, f), (g0, ad)))
    rec["dot_relative_error"] = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
    rec["launches"] = {k: v[0] for k, v in seen.items()}
    if ref is None:
        np.savez(a.file, log=np.array(json.dumps(launches.log)), steps=a.steps, dt=a.dt,
                 **{"b" + h: v for h, v in launches.blobs.items()},
                 **{f"step/{s}/{k}": v for s, g in enumerate(run.steps) for k, v in g.items()},
                 **{f"{what}/{k}": x[k] for what, x in (("g0", g0), ("f", f), ("tl", tl), ("ad", ad)) for k in x})
        rec["megabytes"] = a.file.stat().st_size / 1e6
    else:
        rec["inputs_reset"] = {k: v[1] for k, v in seen.items()}   # empty: every input was the recording's already
        rec["forward_differs"] = {k: v[2] for k, v in seen.items()}
        rec["tl"] = {k: _worst(np, tl[k], ref[f"tl/{k}"]) for k in W.PROGNOSTIC}
        rec["ad"] = {k: _worst(np, ad[k], ref[f"ad/{k}"]) for k in W.PROGNOSTIC}
        rec["within_limit"] = all(v[0] < LIMIT for what in ("tl", "ad") for v in rec[what].values()) \
            and not any(rec["inputs_reset"].values())
    text = json.dumps(rec, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
