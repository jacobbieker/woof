# SPDX-License-Identifier: Apache-2.0
"""Repro of the ptxas fault behind woof.ad.tempo_gfs.runtime.AD_RECORD_BLOCK: tempo_gfs_ad_record with two columns
whose branches diverge inside one warp.

  python tools/ad_tempo_gfs/record_divergence_repro.py [--block 2] [--ptxas PTXAS [-O 3]]

The twin's source comes from woof.ad.tempo_gfs.generate and is compiled at the runtime's own options.  Two synthetic
columns (mixed-phase, then warm; no case data) are recorded in one launch, ``--block`` threads per block, in a child
process, since an illegal address leaves the CUDA context unusable.  The last line printed is
``FAULT`` or ``CLEAN``, with the card, the compiler and the block.

* Default: NVRTC compiles straight to this card's cubin, as the runtime does.
* ``--ptxas``: NVRTC compiles to PTX, and the named ptxas assembles it at ``-O``.  The script then checks the
  signature in the SASS (nvdisasm beside that ptxas).  The kernel copies the stack pointer into a uniform register
  (``R2UR URn, R1``).  tempo_main_column derives &ktop_sedi from URn and keeps it there across the warp-divergent
  ``tempo_any(l_qc)`` scan.  cloud_fallspeed, which ptxas lets clobber URn because the value is dead by the time it
  is called, reloads URn (``ULDC.64 URn, c[0x0][0x118]``).  Uniform registers are one per warp.  A lane that
  reaches cloud_fallspeed first overwrites the address that a lane still in the scan then passes, and the
  callee's ``*ktop_sedi = 1`` faults at local ``lo(c[0x0][0x118]) + 0xc``.

Findings on pb, an RTX A6000 (sm_86) with driver 620.70.06, 2026-12-06.  The fault needs two diverging columns in
one warp; block 1 is clean and word-identical.
* It faults with NVRTC 13.4.92 and NVRTC 12.9 cubins, and with driver-JIT PTX.
* It faults at ptxas 13.4.92 -O1, -O2 and -O3.  -O0 is clean (no uniform stack-pointer copy).
* Rewriting every ``call.uni`` in the PTX to ``call`` gives a byte-identical cubin, which still faults.
* compute-sanitizer racecheck, synccheck and initcheck report nothing up to the fault.  memcheck reports only the
  ``Invalid __local__ write`` in cloud_fallspeed.
* The PTX passes ``%SP + 12``, which is right.  So the bug is in ptxas code generation, not in the source.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def synthetic_column(nz: int, regime: str, rng):
    """One TEMPO call's inputs (t p w dz qv qc qr qi qs qg ni nr) for a warm, mixed-phase or cold column."""
    import numpy as np
    z_edges = np.concatenate([[0.0], np.cumsum(np.linspace(40.0, 900.0, nz))])
    zc = 0.5 * (z_edges[1:] + z_edges[:-1])
    t = np.maximum({"warm": 300.0, "mixed": 278.0, "cold": 250.0}[regime] - 0.0065 * zc, 200.0)
    p = 100000.0 * np.exp(-zc / 8000.0)
    f = {"t": t, "p": p, "dz": np.diff(z_edges), "w": np.zeros(nz)}
    f["qv"] = 0.0038 * np.exp(17.27 * (t - 273.15) / (t - 35.86)) * 1.0e5 / p * rng.uniform(0.85, 1.05, nz)
    warm = t > 273.15
    cloud = (zc > 500.0) & (zc < 6000.0)
    f["qc"] = np.where(cloud & (t > 250.0), 4.0e-4 * rng.uniform(0.5, 1.5, nz), 0.0)
    f["qr"] = np.where(warm & cloud, 5.0e-5, 1.0e-9)
    f["nr"] = np.where(warm & cloud, 1.5e3, 0.0)
    ice = (~warm) & cloud & (regime != "warm")
    f["qi"] = np.where(ice, 1.0e-4, 0.0)
    f["ni"] = np.where(ice, 2.0e5, 0.0)
    f["qs"] = np.where(ice, 1.0e-4, 0.0)
    f["qg"] = np.where(ice, 2.0e-6, 0.0)
    return f


def _signature(cubin: Path, nvdisasm: Path) -> str:
    """The uniform-register clobber in the SASS: the kernel's stack-pointer copy and cloud_fallspeed's reloads."""
    sass = subprocess.run([str(nvdisasm), "-c", str(cubin)], capture_output=True, text=True, check=True).stdout
    funcs = re.split(r"\n(?=\$?tempo_gfs_ad_record\$?\S*:\s*\n)", sass)
    entry = next((f for f in funcs if f.startswith("tempo_gfs_ad_record:")), "")
    fall = next((f for f in funcs if "cloud_fallspeed" in f.split("\n", 1)[0]), "")
    m = re.search(r"R2UR (UR\d+), R1 ;", entry)
    if not m:
        return "no uniform stack-pointer copy at the record kernel's entry"
    hits = len(re.findall(rf"ULDC\.64 {m.group(1)}, c\[0x0\]\[0x118\]", fall))
    return f"entry R2UR {m.group(1)}, R1; cloud_fallspeed reloads {m.group(1)} {hits} times"


_CHILD = r'''
import os, sys
import numpy as np
import cupy as cp
sys.path.insert(0, os.environ["REPRO_ROOT"])
from tools.ad_tempo_gfs.record_divergence_repro import synthetic_column
from woof.core.tempo_runtime import TempoRuntime
from woof.tempo_assets import ensure_tempo_tables
from woof.ad.tempo_gfs import runtime as R
cubin = os.environ.get("REPRO_CUBIN")
seen_opts = []
_raw = cp.RawModule
def _load(*a, **k):
    if "tempo_gfs_ad_record" in k.get("code", ""):
        seen_opts.append(tuple(k.get("options", ())))
        if cubin:
            return _raw(path=cubin)
    return _raw(*a, **k)
cp.RawModule = _load
nz = 55
rng = np.random.default_rng(0)
cols = [synthetic_column(nz, r, rng) for r in ("mixed", "warm")]
host = {k: np.stack([c[k] for c in cols], 1) for k in R.IN_FIELDS}
rt = TempoRuntime(table_dir=ensure_tempo_tables(), hailaware=False, nz_max=nz, version="v3.2.5",
                  precision="auto", host_constants="gfs")
tw = R.TempoGfsTwin(rt, nz)
if os.environ.get("REPRO_SOURCE"):
    open(os.environ["REPRO_SOURCE"], "w").write(tw.source)
    open(os.environ["REPRO_SOURCE"] + ".opts", "w").write(repr(seen_opts[-1]))  # the runtime's own NVRTC options
    sys.exit(0)
props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
print("CARD", props["name"].decode(), "sm_%d%d" % (props["major"], props["minor"]), "nvrtc", cp.cuda.nvrtc.getVersion(),
      flush=True)
R.AD_RECORD_BLOCK = int(os.environ["REPRO_BLOCK"])
fields = {k: cp.ascontiguousarray(cp.asarray(v)) for k, v in host.items()}
tw.record(fields, R.ctx_for(rt, R.gfs_v17_config(), 360.0), np.arange(len(cols), dtype=np.int32), keep=False)
cp.cuda.Device().synchronize()
'''


_PTX = r'''
import ast, sys
from cupy.cuda import compiler
src, out, opts = sys.argv[1], sys.argv[2], ast.literal_eval(sys.argv[3])
ptx = compiler.compile_using_nvrtc(open(src).read(), options=opts)[0]
open(out, "wb").write(ptx if isinstance(ptx, bytes) else ptx.encode())
'''


def _child(env: dict, **extra) -> subprocess.CompletedProcess:
    e = dict(env, **{k: str(v) for k, v in extra.items()})
    return subprocess.run([sys.executable, "-c", _CHILD], env=e, capture_output=True, text=True, timeout=3600)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--block", type=int, default=2, help="threads per block of the record launch (1 is the fix)")
    ap.add_argument("--ptxas", type=Path, help="assemble NVRTC's PTX with this ptxas instead of NVRTC's own")
    ap.add_argument("-O", dest="opt", type=int, default=3, help="ptxas optimisation level with --ptxas")
    a = ap.parse_args(argv)
    env = dict(os.environ, GPUWM_NUMERICS="strict", REPRO_ROOT=str(ROOT),
               PYTHONPATH=os.pathsep.join([str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    how = "nvrtc cubin"
    with tempfile.TemporaryDirectory() as tmp:
        if a.ptxas:
            src = Path(tmp) / "twin.cu"
            r = _child(env, REPRO_SOURCE=src, REPRO_BLOCK=a.block)
            if r.returncode:
                print(r.stderr[-2000:])
                return 2
            # CuPy's NVRTC call at the options the runtime passed (captured by the child); CUPY_COMPILE_WITH_PTX
            # makes it stop at PTX
            ptx_path = Path(tmp) / "twin.ptx"
            opts = Path(str(src) + ".opts").read_text()
            subprocess.run([sys.executable, "-c", _PTX, str(src), str(ptx_path), opts],
                           env=dict(env, CUPY_COMPILE_WITH_PTX="1"), check=True)
            import cupy as cp
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            sm = f"{props['major']}{props['minor']}"
            cubin = Path(tmp) / "twin.cubin"
            subprocess.run([str(a.ptxas), f"-arch=sm_{sm}", f"-O{a.opt}", str(ptx_path), "-o", str(cubin)],
                           check=True)
            nvdisasm = a.ptxas.with_name("nvdisasm")
            if nvdisasm.exists():
                print("SASS", _signature(cubin, nvdisasm))
            env["REPRO_CUBIN"] = str(cubin)
            ver = subprocess.run([str(a.ptxas), "--version"], capture_output=True, text=True).stdout.strip().splitlines()
            how = f"ptxas -O{a.opt} ({ver[-1] if ver else a.ptxas})"
        r = _child(env, REPRO_BLOCK=a.block)
    out = r.stdout + r.stderr
    card = next((ln for ln in r.stdout.splitlines() if ln.startswith("CARD")), "CARD ?")
    fault = "ILLEGAL_ADDRESS" in out or "IllegalAddress" in out
    if r.returncode and not fault:
        print(out[-3000:])
        return 2
    print("FAULT" if fault else "CLEAN", f"block {a.block};", how + ";", card[5:])
    return 1 if fault else 0


if __name__ == "__main__":
    sys.exit(main())
