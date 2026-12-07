"""The TEMPO twin's record kernel on columns whose branches diverge inside one warp (woof.ad.tempo_gfs).

Breakage these tests prevent: on the RTX A6000 (sm_86, NVRTC 13.4) tempo_gfs_ad_record stopped with
CUDA_ERROR_ILLEGAL_ADDRESS once two columns in the same warp took different branches (a mixed-phase column
beside a warm one).  compute-sanitizer: "Invalid __local__ write of size 4" at cloud_fallspeed's
``*ktop_sedi = 1``.  The column's local address sat in a uniform register that a diverged path's
__noinline__ callee reloaded, so the store went to 0x..00000c.  The record kernels now launch one column
per warp (runtime.AD_RECORD_BLOCK).  The synthetic case below faulted on that card before the fix.  The fault is
a ptxas code-generation bug (NVRTC 12.9 and 13.4.92, ptxas -O1..-O3; -O0 clean), not undefined behaviour in the
twin: tools/ad_tempo_gfs/record_divergence_repro.py reproduces it and checks the SASS signature.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_record_kernels_launch_one_column_per_warp():
    from woof.ad.tempo_gfs import runtime as R
    assert R.AD_RECORD_BLOCK == 1
    seen = []
    tw = R.TempoGfsTwin.__new__(R.TempoGfsTwin)
    tw.rt = type("Rt", (), {"blob": 0})()
    tw._kern_record = lambda grid, block, args: seen.append(("record", grid, block))
    tw._kern_radii = lambda grid, block, args: seen.append(("radii", grid, block))
    for land in (None, 0):
        tw._launch_record(None, 55, 70, 0, 0, 37, 0, 0, 0, 0, np.uint64(0), land)
    assert seen == [("record", (37,), (1,)), ("radii", (37,), (1,))]


_CHILD = r'''
import numpy as np, cupy as cp
from woof.core.tempo_runtime import TempoRuntime
from woof.tempo_assets import ensure_tempo_tables
from woof.ad.tempo_gfs import runtime as R
from tools.ad_tempo_gfs.record_divergence_repro import synthetic_column as column

nz = 55
rng = np.random.default_rng(0)
cols = [column(nz, r, rng) for r in ["mixed", "warm", "cold", "warm"] * 2]
host = {k: np.stack([c[k] for c in cols], 1) for k in R.IN_FIELDS}
rt = TempoRuntime(table_dir=ensure_tempo_tables(), hailaware=False, nz_max=nz, version="v3.2.5",
                  precision="auto", host_constants="gfs")
tw = R.TempoGfsTwin(rt, nz)
ctx = R.ctx_for(rt, R.gfs_v17_config(), 360.0)
ncol = len(cols)
fields = {k: cp.ascontiguousarray(cp.asarray(v)) for k, v in host.items()}
y_all = cp.asnumpy(tw.record(fields, ctx, np.arange(ncol, dtype=np.int32), keep=False)["yout"])
rec = tw.record(fields, ctx, np.arange(ncol, dtype=np.int32))
assert np.array_equal(cp.asnumpy(rec["yout"]), y_all)
rs = np.random.default_rng(3)
x = cp.asarray(rs.standard_normal((rec["nin"], ncol)) * 1e-6)
yb = cp.asarray(rs.standard_normal((rec["nout"], ncol)))
lhs = float(cp.sum(tw.tl(rec, x) * yb))
rhs = float(cp.sum(x * tw.adj(rec, yb)))
assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs)), (lhs, rhs)
for c in range(ncol):
    one = {k: cp.ascontiguousarray(cp.asarray(v[:, c:c + 1])) for k, v in host.items()}
    y1 = cp.asnumpy(tw.record(one, ctx, np.arange(1, dtype=np.int32), keep=False)["yout"])
    assert np.array_equal(y1[:, 0], y_all[:, c]), c
# a tile whose columns never diverge (eight copies of one column) records the same words in the old 32-wide launch
same = {k: cp.ascontiguousarray(cp.asarray(np.repeat(v[:, :1], ncol, 1))) for k, v in host.items()}
y_one = cp.asnumpy(tw.record(same, ctx, np.arange(ncol, dtype=np.int32), keep=False)["yout"])
R.AD_RECORD_BLOCK = 32
y_wide = cp.asnumpy(tw.record(same, ctx, np.arange(ncol, dtype=np.int32), keep=False)["yout"])
R.AD_RECORD_BLOCK = 1
assert np.array_equal(y_one, y_wide)
assert np.array_equal(y_one[:, 0], y_all[:, 0])
cp.cuda.Device().synchronize()
props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
print("RECORD_OK", ncol, props["name"].decode(), "sm_%d%d" % (props["major"], props["minor"]),
      "nvrtc", cp.cuda.nvrtc.getVersion())
'''


def test_diverging_columns_record_in_one_launch():
    """Mixed-phase, warm and cold columns side by side: the record runs (count-only and kept, pruned tape), the
    tape passes its dot test, and every column's outputs are word-identical to the column recorded alone.  A child
    process runs it, since an illegal address leaves the CUDA context unusable."""
    from woof import backend
    if backend.active() != "cuda":
        pytest.skip("CUDA only: the Metal path for this twin is refused by name (f64 atomicAdd)")
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    env = dict(os.environ, GPUWM_NUMERICS="strict", PYTHONPATH=os.pathsep.join(
        [str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    r = subprocess.run([sys.executable, "-c", _CHILD], env=env, capture_output=True, text=True, timeout=3600)
    tail = (r.stdout + r.stderr)[-4000:]
    assert "ILLEGAL_ADDRESS" not in tail and "IllegalAddress" not in tail, tail
    assert r.returncode == 0 and "RECORD_OK 8" in r.stdout, tail
    # the fault was seen on sm_86 with NVRTC 13.4; say which card and compiler this pass ran on
    print(r.stdout.strip().splitlines()[-1])
