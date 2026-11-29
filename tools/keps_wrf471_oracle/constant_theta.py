#!/usr/bin/env python3
"""Write KEPS entry states whose columns reach boulac_length's linear branch.

The real captures replayed by this lane come from a forecast whose theta
profiles never hold an exactly constant layer where a sinking parcel stops,
so they cannot tell WRF 4.7.1's downward length sign from 4.8.1's (P2,
wrf-model/WRF PR 2431).  Each column written here has three levels of
exactly equal theta at a random height and TKE that sinks parcels into
them, and a dissipation small enough (1e-9) that every level takes the
dissipation repair that reads the BouLac length (module_bl_keps.F
thetaphi_alphabeta).  The file is the entry part of a native capture
(header, MASS, p8w, SURFACE, STATE, pblh, as replay.read_capture reads it);
the single-call harness from native_replay.py reads it and appends WRF's
exit words, so the output is a capture like the real ones.

    python constant_theta.py OUT.bin [--seed 2431] [--control]

``--control`` writes columns where no two adjacent levels share a theta
word, so the linear branch is never reached.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

F = np.float32
#: The real captures' header words: dt = 60 s, WRF's cp and g.
DT, CP, G = F(60.0), F(1004.5), F(9.81)


def columns(ny=4, nx=16, nz=30, seed=2431, constant=True):
    rng = np.random.default_rng(seed)
    shape = (nz, ny, nx)
    dz = np.full(shape, F(100.0), dtype=F)
    lapse = rng.uniform(0.002, 0.008, shape).astype(F)
    th = (F(295.0) + np.cumsum(lapse * dz, axis=0, dtype=F)).astype(F)
    if constant:
        k0 = rng.integers(3, nz - 10, (ny, nx))
        for j in range(ny):
            for i in range(nx):
                k = int(k0[j, i])
                th[k:k + 3, j, i] = th[k, j, i]
                th[k + 3:, j, i] = (th[k + 3:, j, i] - (th[k + 3, j, i] - th[k, j, i])
                                    + F(0.3)).astype(F)
    else:
        assert np.all(th[1:] != th[:-1])
    z_face = np.concatenate([np.zeros((1, ny, nx)), np.cumsum(dz, axis=0, dtype=np.float64)])
    p8w = (100000.0 * np.exp(-z_face / 8000.0)).astype(F)
    p = (F(0.5) * (p8w[:-1] + p8w[1:])).astype(F)
    pi = ((p / F(100000.0)) ** F(0.2857)).astype(F)
    rho = (p / (F(287.04) * th * pi)).astype(F)
    mass = {
        "u": rng.uniform(-10.0, 10.0, shape).astype(F),
        "v": rng.uniform(-10.0, 10.0, shape).astype(F),
        "th": th, "qv": np.full(shape, F(0.006), dtype=F),
        "qc": np.zeros(shape, F), "rho": rho, "dz8w": dz, "pi": pi,
        "rthraten": np.zeros(shape, F),
    }
    surface = {
        "ust": rng.uniform(0.05, 0.6, (ny, nx)).astype(F),
        "hfx": rng.uniform(-20.0, 120.0, (ny, nx)).astype(F),
        "qfx": rng.uniform(0.0, 5.0e-5, (ny, nx)).astype(F),
        "br": rng.uniform(-0.2, 0.2, (ny, nx)).astype(F),
        "znt": np.full((ny, nx), F(0.1), dtype=F),
        # Nonzero, so z/L = br*psim*psim/psih is never WRF's neutral 0/0.
        "psim": rng.uniform(0.2, 1.0, (ny, nx)).astype(F),
        "psih": rng.uniform(0.2, 1.0, (ny, nx)).astype(F),
    }
    state = {name: np.full(shape, F(1.0e-4), dtype=F) for name in
             ("tke_pbl", "diss_pbl", "tpe_pbl", "pr_pbl", "tke_adv", "diss_adv", "tpe_adv")}
    state["tke_pbl"] = rng.uniform(0.05, 3.0, shape).astype(F)
    state["diss_pbl"] = np.full(shape, F(1.0e-9), dtype=F)
    state["pr_pbl"] = np.ones(shape, F)
    pblh = np.full((ny, nx), F(800.0), dtype=F)
    return mass, p8w, surface, state, pblh


def write(path: Path, *, seed: int, constant: bool, itimestep: int = 3) -> None:
    mass, p8w, surface, state, pblh = columns(seed=seed, constant=constant)
    nz, ny, nx = mass["th"].shape
    parts = [struct.pack("<4i", nz, ny, nx, itimestep), struct.pack("<3f", DT, CP, G)]
    order = ("u", "v", "th", "qv", "qc", "rho", "dz8w", "pi", "rthraten")
    parts += [mass[name].astype("<f4").tobytes() for name in order]
    parts.append(p8w.astype("<f4").tobytes())
    parts += [surface[name].astype("<f4").tobytes()
              for name in ("ust", "hfx", "qfx", "br", "znt", "psim", "psih")]
    parts += [state[name].astype("<f4").tobytes()
              for name in ("tke_pbl", "diss_pbl", "tpe_pbl", "pr_pbl",
                           "tke_adv", "diss_adv", "tpe_adv")]
    parts.append(pblh.astype("<f4").tobytes())
    path.write_bytes(b"".join(parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=2431)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    write(args.out, seed=args.seed, constant=not args.control)
