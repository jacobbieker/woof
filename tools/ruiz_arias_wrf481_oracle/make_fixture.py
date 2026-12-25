"""The oracle's columns, and the npz the test reads.

    python3 make_fixture.py inputs OUT_DIR        -> OUT_DIR/inputs.bin
    python3 make_fixture.py pack OUT_DIR NPZ      -> NPZ (inputs + WRF outputs)

Three solar constants (perihelion, mean, aphelion of radconst's range) and,
per constant, 2048 columns: the sun's cosine over night, the 1e-3 day edge
(both float32 neighbours), the 1e-4 DNI floor and the whole day range;
SWDOWN from zero through values above the top-of-atmosphere flux (kt > 1);
terrain from below sea level to 5 km.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

N = 2048
SOLCON = np.array([1412.9, 1367.0, 1321.6], dtype=np.float32)


def columns(seed: int, solcon: np.float32):
    rng = np.random.default_rng(seed)
    f4 = np.float32
    edge = f4(1.0e-3)
    special = np.array([-1.0, -0.2, 0.0, 1.0e-5, 1.0e-4, 5.0e-4,
                        np.nextafter(edge, f4(0)), edge,
                        np.nextafter(edge, f4(1)), 1.1e-3, 2.0e-3, 0.01,
                        0.05, 0.5, 0.999, 1.0], dtype=f4)
    cosz = np.concatenate([
        special,
        rng.uniform(-0.3, 0.0, 64).astype(f4),
        rng.uniform(0.0, 0.02, 256).astype(f4),
        rng.uniform(0.0, 1.0, N - 64 - 256 - special.size).astype(f4)])
    toa = np.maximum(solcon * np.maximum(cosz, f4(0)), f4(1))
    kt = rng.uniform(0.0, 1.15, N).astype(f4)
    swdown = (kt * toa).astype(f4)
    swdown[:special.size] = np.float32(500.0)
    swdown[rng.choice(N, 64, replace=False)] = f4(0.0)
    ht = rng.uniform(-50.0, 5000.0, N).astype(f4)
    return cosz, swdown, ht


def inputs(out: str) -> None:
    cz, sw, ht = zip(*(columns(k, s) for k, s in enumerate(SOLCON)))
    with open(Path(out) / "inputs.bin", "wb") as f:
        np.array([N, SOLCON.size], dtype=np.int32).tofile(f)
        SOLCON.tofile(f)
        for group in (cz, sw, ht):
            np.stack(group).astype(np.float32).tofile(f)


def pack(out: str, npz: str) -> None:
    raw = np.fromfile(Path(out) / "inputs.bin", dtype=np.float32)
    g = SOLCON.size
    body = raw[2 + g:].reshape(3, g, N)
    result = np.fromfile(Path(out) / "outputs.bin", dtype=np.float32)
    result = result.reshape(3, g, N)
    np.savez_compressed(npz, solcon=SOLCON, coszen=body[0], swdown=body[1],
                        ht=body[2], swddir=result[0], swddni=result[1],
                        swddif=result[2])


if __name__ == "__main__":
    {"inputs": inputs, "pack": pack}[sys.argv[1]](*sys.argv[2:])
