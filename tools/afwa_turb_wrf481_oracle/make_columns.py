#!/usr/bin/env python3
"""Deterministic synthetic columns for the AFWA turbulence oracle (no data from any case).

``columns()`` makes the columns and ``write`` hands them to the Fortran oracle (run_turb.F90).  The committed
fixture/columns.bin is the authority the tests read (``read_columns``): numpy's exp and power differ by an ulp
between hosts, so regenerating the columns elsewhere need not give the oracle's words.  ``columns.bin`` is
little endian int32 (nc, nl), then float32 C-contiguous: the (nl, nc) fields u v t p z d11 d22 d12, then ht (nc).
``z`` is the mid-level height above sea level and ``ht`` the terrain, so WRF's zagl is ``z - ht``.

The columns span the branches: calm and jet winds, inversions and superadiabatic layers under 1500 m, surface
pressures from 1035 to 700 hPa (every trapped-wave pressure bin), a coarse column whose second level is already
above 1500 m, low-topped columns (the 12.7 km layer top extrapolates above the highest level), zero deformation
(WRF's diff_opt = 0 tensors), and one column with a level at exactly 1500 m AGL (WRF's mountain-wave lapse divides
by zero between it and the 1500 m top).

    make_columns.py OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np

NL, NC = 44, 48


def columns(seed=23, nl=NL, nc=NC):
    rng = np.random.default_rng(seed)
    f = np.float32
    ht = rng.uniform(0.0, 2600.0, nc).astype(f)
    ht[:4] = 0.0
    top = np.full(nc, 20000.0)
    top[40:44] = rng.uniform(10500.0, 12400.0, 4)
    eta = np.linspace(0.0, 1.0, nl + 1)[:, None] ** 1.6
    zw = ht[None, :] + (top[None, :] - ht[None, :]) * eta
    z = (0.5 * (zw[:-1] + zw[1:])).astype(f)
    # a coarse column: the second level is above 1500 m AGL
    z[:, 44] = (ht[44] + np.linspace(400.0, 19000.0, nl)).astype(f)
    # a level at exactly 1500 m AGL
    ht[45] = 0.0
    z[:, 45] = np.linspace(30.0, 19000.0, nl).astype(f)
    z[np.argmin(np.abs(z[:, 45] - 1500.0)), 45] = f(1500.0)
    z[:, 45] = np.sort(z[:, 45])
    agl = z - ht[None, :]
    t_sfc = rng.uniform(255.0, 308.0, nc)
    lapse = rng.uniform(4.0e-3, 9.8e-3, nc)
    t = t_sfc[None, :] - lapse[None, :] * agl
    # low-level inversions and superadiabatic layers
    inv = rng.uniform(-6.0, 9.0, nc)
    t += inv[None, :] * np.clip(agl / 800.0, 0.0, 1.0) * (agl < 1600.0)
    t += (inv[None, :] * (agl >= 1600.0))
    t = np.clip(t, 200.0, None).astype(f)
    psfc = np.linspace(103500.0, 70000.0, nc)
    rng.shuffle(psfc)
    p = (psfc[None, :] * np.exp(-agl / 8200.0)).astype(f)
    u = rng.normal(8.0, 12.0, (nl, nc)) + 30.0 * np.exp(-((agl - 10500.0) / 2500.0) ** 2) * rng.uniform(0, 1.5, nc)
    v = rng.normal(-2.0, 10.0, (nl, nc))
    calm = slice(4, 8)
    u[:, calm] *= 0.05
    v[:, calm] *= 0.05
    u, v = u.astype(f), v.astype(f)
    scale = rng.uniform(2.0e-5, 1.2e-3, nc)
    d11 = (rng.normal(0.0, 1.0, (nl, nc)) * scale).astype(f)
    d22 = (rng.normal(0.0, 1.0, (nl, nc)) * scale).astype(f)
    d12 = (rng.normal(0.0, 1.0, (nl, nc)) * scale).astype(f)
    for d in (d11, d22, d12):
        d[:, 8:12] = 0.0
    return dict(u=u, v=v, t=t, p=p, z=z, d11=d11, d22=d22, d12=d12, ht=ht)


ORDER = ("u", "v", "t", "p", "z", "d11", "d22", "d12")


def write(path, cols):
    nl, nc = cols["u"].shape
    with open(path, "wb") as out:
        out.write(np.array([nc, nl], "<i4").tobytes())
        for name in ORDER:
            out.write(np.ascontiguousarray(cols[name], "<f4").tobytes())
        out.write(np.ascontiguousarray(cols["ht"], "<f4").tobytes())


def read_columns(path):
    """columns.bin as written by ``write``."""
    words = Path(path).read_bytes()
    nc, nl = (int(x) for x in np.frombuffer(words[:8], "<i4"))
    body = np.frombuffer(words[8:], "<f4")
    if body.size != (len(ORDER) * nl + 1) * nc:
        raise ValueError(f"{path}: {body.size} words for nl={nl}, nc={nc}")
    cols = {name: body[i * nl * nc:(i + 1) * nl * nc].reshape(nl, nc).copy() for i, name in enumerate(ORDER)}
    cols["ht"] = body[len(ORDER) * nl * nc:].copy()
    return cols


def read_oracle(path, nc):
    """oracle.bin: float32 turb (7, nc), then llturb, llturblgt, llturbmdt, llturbsvr (nc each)."""
    words = np.fromfile(path, "<f4")
    if words.size != 11 * nc:
        raise ValueError(f"{path}: {words.size} words, expected {11 * nc}")
    return dict(turb=words[:7 * nc].reshape(7, nc), llturb=words[7 * nc:8 * nc], llturblgt=words[8 * nc:9 * nc],
                llturbmdt=words[9 * nc:10 * nc], llturbsvr=words[10 * nc:])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    write(out / "columns.bin", columns())
