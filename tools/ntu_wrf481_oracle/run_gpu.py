#!/usr/bin/env python3
"""Run a make_batches.py batch through WOOF's mp_physics=56 launchers.

Writes run_ntu481.F90's output layout (``--version wrf_481``, the default)
or run_ntu.F90's (``--version wrf_480``, the v4.8.0 control): the five
aerosol tracers after NTU_INIT, then per step TH and fields 6..33, the nine
surface fields and, for wrf_481, re_cloud, re_ice, re_snow and DBZM.

usage: run_gpu.py BATCH.bin OUT.bin [--version V] [--has-req N] [--diag N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ntu_wrf461_oracle.run_gpu import ENGINE, MASS, OUT  # noqa: E402

SURFACE = ("rainnc", "rainncv", "snownc", "snowncv", "graupelnc",
           "graupelncv", "hailnc", "hailncv", "sr")
DIAGNOSTICS = ("re_cloud", "re_ice", "re_snow", "dbzm")


def read_batch(path):
    raw = np.fromfile(path, dtype="<i4", count=8)
    _, ncol, nz, nsteps, ccnty, restart = (int(x) for x in raw[:6])
    with open(path, "rb") as f:
        f.seek(32)
        dt = float(np.fromfile(f, dtype="<f4", count=1)[0])
        host = {n: np.fromfile(f, dtype="<f4", count=nz * ncol).reshape(nz, 1, ncol)
                for n in MASS}
        for n in ("W", "PHB", "PH"):
            host[n] = np.fromfile(f, dtype="<f4", count=(nz + 1) * ncol).reshape(nz + 1, 1, ncol)
        for n in ("RAINNC", "SNOWNC", "GRAPNC", "HAILNC", "XLAND"):
            host[n] = np.fromfile(f, dtype="<f4", count=ncol).reshape(1, ncol)
    return dict(ncol=ncol, nz=nz, nsteps=nsteps, ccnty=ccnty,
                restart=bool(restart), dt=dt), host


def run(batch, out, version="wrf_481", has_req=True, diag=True):
    import cupy as cp
    from woof.core import ntu
    meta, host = read_batch(batch)
    nz, ncol = meta["nz"], meta["ncol"]
    dev = {n: cp.asarray(np.ascontiguousarray(v)) for n, v in host.items()}
    zeros3 = cp.zeros((nz, 1, ncol), dtype=cp.float32)
    ntu.launch_init(dev["PHB"], dev["PH"], dev["P"], zeros3, dev["ALT"],
                    dev["QV"], [dev[n] for n in ("QDCN", "QTCN", "QCCN", "QRCN", "QNIN")],
                    ccnty=meta["ccnty"], restart=meta["restart"], version=version)
    fields = {ENGINE[n]: dev[n] for n in ENGINE}
    fields["w"] = dev["W"]
    fields["rho_dry"] = 1.0 / dev["ALT"]        # only a default run's kernel reads it
    z2 = lambda: cp.zeros((1, ncol), dtype=cp.float32)  # noqa: E731
    surface = dict(rainnc=dev["RAINNC"], rainncv=z2(), snownc=dev["SNOWNC"],
                   snowncv=z2(), graupelnc=dev["GRAPNC"], graupelncv=z2(),
                   hailnc=dev["HAILNC"], hailncv=z2(), sr=z2())
    extra = {}
    if version in ntu.DIAGNOSTIC_GENERATIONS:
        # run_ntu481.F90 starts its output arrays at zero.
        diagnostics = {n: cp.zeros((nz, 1, ncol), dtype=cp.float32) for n in DIAGNOSTICS}
        extra = dict(diagnostics=diagnostics, has_req=has_req, diagflag=diag,
                     do_radar_ref=1)
    with open(out, "wb") as fo:
        for n in ("QDCN", "QTCN", "QCCN", "QRCN", "QNIN"):
            cp.asnumpy(dev[n]).astype("<f4").tofile(fo)
        for _ in range(meta["nsteps"]):
            ntu.launch(fields, surface, meta["dt"], ccnty=meta["ccnty"],
                       version=version, **extra)
            for n in OUT:
                cp.asnumpy(dev[n]).astype("<f4").tofile(fo)
            for n in SURFACE:
                cp.asnumpy(surface[n]).astype("<f4").tofile(fo)
            if extra:
                for n in DIAGNOSTICS:
                    cp.asnumpy(extra["diagnostics"][n]).astype("<f4").tofile(fo)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("batch")
    ap.add_argument("out")
    ap.add_argument("--version", default="wrf_481")
    ap.add_argument("--has-req", type=int, default=1)
    ap.add_argument("--diag", type=int, default=1)
    a = ap.parse_args(argv)
    run(a.batch, a.out, a.version, bool(a.has_req), bool(a.diag))


if __name__ == "__main__":
    main()
