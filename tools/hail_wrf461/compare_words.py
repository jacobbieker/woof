"""HAILCAST forecast kernel against its Fortran oracle, word for word.

The word-level companion of compare_gpu.py (which grades a tolerance).  It
runs on any woof backend (CUDA through CuPy, Metal through woof's facade),
so the same oracle files grade both:

  python tools/hail_wrf461/compare_words.py inputs DIR
      writes DIR/synthetic.bin (256 idealised columns, 64 levels; float32
      profiles built on the host, so every backend and the oracle read the
      same words) and DIR/real.bin (the 94 real storm columns of
      tests/data/oracles/hailcast/real_columns.npz), in oracle.py's input
      layout: ncol, nz, then per column 11 profiles (nz each), ht, wdur.

  python tools/hail_wrf461/compare_words.py compare INPUT REFERENCE \\
      --form wrf_481 [--expect same|differ] [--receipt OUT.json]
      runs woof.core.hail.HAILCAST_KERNELS[form] on INPUT and compares its
      five embryo diameters with REFERENCE (the oracle's output for INPUT,
      tools/hail_wrf461/oracle.py --form ... built with gfortran) word for
      word.  --expect same fails on any differing word; --expect differ (a
      discrimination arm: another generation's kernel against this oracle)
      fails if every word agrees.  --icefactor-divisor 5 runs the wrf_481
      kernel with its one 4.8.1 change undone (the icefactor divisor 7. put
      back to 4.6.1's 5., compiled from the mutated unit): against the 4.6.1
      oracle it must agree word for word, which shows the divisor is the
      only difference the kernel carries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _write(path: Path, profiles: np.ndarray, ht: np.ndarray, dur: np.ndarray) -> None:
    """profiles (11, ncol, nz) float32 -> oracle.py's stream layout."""
    nvar, n, nz = profiles.shape
    assert nvar == 11
    with path.open("wb") as f:
        f.write(struct.pack("ii", n, nz))
        for c in range(n):
            f.write(np.ascontiguousarray(profiles[:, c, :], np.float32).tobytes())
            f.write(struct.pack("ff", float(ht[c]), float(dur[c])))


def _read(path: Path):
    raw = path.read_bytes()
    n, nz = struct.unpack("ii", raw[:8])
    rec = 11 * nz + 2
    body = np.frombuffer(raw[8:], np.float32).reshape(n, rec)
    profiles = body[:, :11 * nz].reshape(n, 11, nz).transpose(1, 0, 2)
    return np.ascontiguousarray(profiles), body[:, -2].copy(), body[:, -1].copy()


def synthetic() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """compare_gpu.py's idealised family, evaluated on the host in float32."""
    n, nz = 256, 64
    f = np.float32
    out = np.zeros((11, n, nz), f)
    c = np.arange(n)
    surface = f(286) + (c % 16).astype(f) * f(1.4)
    peak = f(12) + (c // 16).astype(f) * f(2.2)
    z = f(100) + np.arange(nz, dtype=f) * f(240)
    for i in range(n):
        t = (surface[i] - f(.0065) * z).astype(f)
        p = (f(100000) * np.exp(-z / f(8200))).astype(f)
        sat = (f(611.2) * np.exp(f(17.67) * (t - f(273.155)) / (t - f(29.655)))).astype(f)
        out[0, i], out[1, i], out[2, i] = t, z, p
        out[3, i] = p / (f(287) * t)
        out[4, i] = f(.62197) * sat / (p - sat) * f(.95)
        out[5, i] = np.where(z > 5000, f(.0003), f(0))
        out[6, i] = np.where((z > 1500) & (z < 10000), f(.003), f(0))
        out[7, i] = np.where(z < 6000, f(.001), f(0))
        out[8, i] = np.where(z > 6000, f(.0005), f(0))
        out[9, i] = np.where(z > 3000, f(.001), f(0))
        out[10, i] = peak[i] * np.exp(-((z - f(6000)) / f(4000)) ** 2)
    ht = np.zeros(n, f)
    dur = (f(1000) + (c % 5).astype(f) * f(250)).astype(f)
    return out, ht, dur


def inputs(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _write(directory / "synthetic.bin", *synthetic())
    fx = np.load(ROOT / "tests/data/oracles/hailcast/real_columns.npz")
    _write(directory / "real.bin", fx["profiles"].astype(np.float32),
           fx["ht"].astype(np.float32), fx["wdur"].astype(np.float32))
    for name in ("synthetic.bin", "real.bin"):
        print(name, hashlib.sha256((directory / name).read_bytes()).hexdigest())


ICEFACTOR_481 = "lake_div(((242.155f-tca(k))),7.f)"


def _kernel(form: str, divisor: int | None):
    from woof.core.hail import HAILCAST_KERNELS
    from woof.core.kernels import get_kernel
    if divisor is None:
        return get_kernel("hail", HAILCAST_KERNELS[form])
    import hashlib as _h
    from woof import backend
    from woof.core import kernels
    assert form == "wrf_481", "--icefactor-divisor mutates the wrf_481 kernel"
    source = kernels.module_source("hail")
    assert source.count(ICEFACTOR_481) == 1
    source = source.replace(ICEFACTOR_481, ICEFACTOR_481.replace("7.f", f"{divisor}.f"))
    key = "hail:icefactor-divisor:" + _h.sha256(source.encode()).hexdigest()[:16]
    if backend.active() == "cuda":
        module = kernels.compile_noftz_module("hail", source, key)
    else:
        module = kernels._translated_module("hail", source, key=key)
    return module.get_function(HAILCAST_KERNELS[form])


def run_kernel(form: str, profiles: np.ndarray, ht: np.ndarray, dur: np.ndarray,
               divisor: int | None = None) -> np.ndarray:
    """(ncol, 5) embryo diameters (mm) from the forecast kernel of ``form``."""
    import cupy as cp
    _, n, nz = profiles.shape
    columns = [cp.asarray(np.ascontiguousarray(profiles[v].T)) for v in range(11)]
    outputs = [cp.zeros(n, dtype=cp.float32) for _ in range(9)]
    from woof.core.hail import HAILCAST_BLOCK, hailcast_threads, workspace_shape
    # the upstream 1.2.0 stone models keep their level arrays in a global
    # workspace, one slice per launched thread (woof.core.hail.launch_hailcast)
    workspace = cp.zeros(workspace_shape(nz, n), dtype=cp.float32)
    _kernel(form, divisor)(
        (hailcast_threads(n) // HAILCAST_BLOCK,), (HAILCAST_BLOCK,),
        (*columns, cp.asarray(ht), cp.asarray(dur), *outputs,
         np.int32(n), np.int32(1), np.int32(nz), workspace))
    return np.stack([cp.asnumpy(o) for o in outputs[:5]], 1)


def compare(input_path: Path, reference: Path, form: str, expect: str,
            receipt_path: Path | None = None, divisor: int | None = None) -> dict:
    from woof.core.fp32_ulp import fp32_ulp_distance
    profiles, ht, dur = _read(input_path)
    n = profiles.shape[1]
    want = np.fromfile(reference, np.float32).reshape(n, 5)
    got = run_kernel(form, profiles, ht, dur, divisor)
    same = got.view(np.uint32) == want.view(np.uint32)
    ulp = np.asarray(fp32_ulp_distance(got, want))
    receipt = {
        "form": form,
        "icefactor_divisor": divisor,
        "backend": os.environ.get("WOOF_BACKEND", "cuda") or "cuda",
        "exact_mode": os.environ.get("GPUWM_WRF_EXACT", "0") == "1",
        "input": input_path.name,
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "kernel_sha256": hashlib.sha256(got.tobytes()).hexdigest(),
        "columns": int(n),
        "words": int(got.size),
        "different_words": int((~same).sum()),
        "max_ulp": int(ulp.max()),
        "max_abs_mm": float(np.max(np.abs(got - want))),
        "landed_reference": int((want.max(1) > 0).sum()),
        "landed_kernel": int((got.max(1) > 0).sum()),
        "expect": expect,
    }
    print(json.dumps(receipt, indent=2), flush=True)
    if receipt_path is not None:
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    if expect == "same":
        assert receipt["different_words"] == 0, "kernel words differ from the oracle"
    else:
        assert receipt["different_words"] > 0, "discrimination arm saw no difference"
    return receipt


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("directory", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("input", type=Path)
    c.add_argument("reference", type=Path)
    c.add_argument("--form", required=True)
    c.add_argument("--expect", choices=("same", "differ"), default="same")
    c.add_argument("--receipt", type=Path)
    c.add_argument("--icefactor-divisor", type=int)
    a = p.parse_args()
    if a.cmd == "inputs":
        inputs(a.directory)
        return
    compare(a.input, a.reference, a.form, a.expect, a.receipt, a.icefactor_divisor)


if __name__ == "__main__":
    main()
