"""multi_inc's speedup on a case-sized synthetic domain (docs/var.md, "Multi-incremental"):
one inner iteration's model cost (P3a's binary64 window: the TL over the window, then
the AD) at high resolution against the thinned grid's.

``python tests/_var4d_mi_speed.py [NZ]`` (CUDA; pb): a dry periodic ridge case of 99x99
mass points (``e_we = 100``, which thins by 3 to 34, 33 mass points) and ``NZ`` levels
(default 256, the case's), ``dx`` 3 km with ``time_step`` 18 s (6 dx) against 9 km with
54 s (the driver's rule, which divides the bin here), over a 1080 s window of two 540 s
bins (60 steps against 20).  Each grid: the window built and run (the nonlinear
trajectory), then ``REPEAT`` timed TL + AD passes; prints ``RESULT {json}`` with the
seconds per pass, the ratio, and the device memory high-water mark.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time

# the window's strict diagnostics (p_perturbation on the state), as tests/test_var_outer4d.py's STRICT
for _k in ("GPUWM_WRF_EXACT", "WOOF_WRF_EXACT_DIAGNOSTICS", "WOOF_WRF_EXACT_ADVECTION", "GPUWM_WRF_EXACT_DIFFUSION",
           "GPUWM_WRF_EXACT_BIGSTEP"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

import woof  # noqa: F401,E402  (installs the backend's cupy)
import cupy as cp  # noqa: E402
from tilestream import harness as H  # noqa: E402

if cp.__name__ != "cupy" or getattr(cp, "__woof_facade__", False):   # the host backend (a smoke run)
    import woof.core.resident_admission as RA

    RA.device_free_bytes = lambda: None

from woof.core import dycore as D  # noqa: E402
from woof.da.var import transfer4d as t4  # noqa: E402
from woof.da.var import window4d as w4  # noqa: E402
from woof.grad.wrfplus import window as W  # noqa: E402

BIN, NSLOTS, REPEAT = 540, 3, 2


def _sync():
    if hasattr(cp, "cuda"):
        cp.cuda.Stream.null.synchronize()


def run(n: int, nz: int, dx: float, dt: float) -> dict:
    sps = int(BIN // dt)
    cfg = H.make_config(n, n, nz, dx=dx, dy=dx, dt=dt, h_sca_adv_order=5, terrain_opt=1)
    jj, ii = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ridge = 600.0 * np.exp(-(((ii - n / 2) / (n / 6)) ** 2 + ((jj - n / 2) / (n / 6)) ** 2))
    state = H.make_state(cfg, 1, geography=dataclasses.replace(H.neutral_geography(cfg), terrain=ridge))
    D.step(state, cfg)
    pool = cp.get_default_memory_pool() if hasattr(cp, "get_default_memory_pool") else None
    if pool is not None:
        pool.free_all_blocks()
    t = time.perf_counter()
    win = W.Window(state, cfg, sps * (NSLOTS - 1), dtype=np.float64, checkpoint_every=sps)
    model = w4.WindowModel(win, sps)
    _sync()
    build = time.perf_counter() - t
    rng = np.random.default_rng(1)
    shape = tuple(win._start["thp"].shape)[::-1]
    shapes = {k: tuple(win._start[w].shape)[::-1] for k, w in
              {"u_2": "u", "v_2": "v", "w_2": "w", "t_2": "thp", "mu_2": "mup", "ph_2": "php", "p": "p_pert"}.items()}
    g0 = {k: 0.1 * rng.standard_normal(s) for k, s in shapes.items()}
    g0["qv"] = np.zeros(shape)
    passes = []
    for _ in range(REPEAT):
        t = time.perf_counter()
        gs = model.tl(g0, NSLOTS)
        model.ad(gs)
        _sync()
        passes.append(time.perf_counter() - t)
    assert set(t4.TL_KEYS) <= set(gs[0])
    return {"n": n, "nz": nz, "dx": dx, "dt": dt, "steps": win.nsteps, "build_s": build, "tl_ad_s": min(passes),
            "pool_bytes": int(pool.total_bytes()) if pool is not None else None}


if __name__ == "__main__":
    nz = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    lo = run(33, nz, 9000.0, 54.0)
    hi = run(99, nz, 3000.0, 18.0)
    print("RESULT " + json.dumps({"hi": hi, "lo": lo, "tl_ad_speedup": hi["tl_ad_s"] / lo["tl_ad_s"],
                                  "build_speedup": hi["build_s"] / lo["build_s"]}))
