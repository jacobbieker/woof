"""Writes tests/data/oracles/cr_trig64/cases.npz: arguments and their correctly rounded binary64 sin, cos,
atan and asin, graded with mpmath at 240 bits (round to nearest, ties to even: mpmath's float()).

asin: 2048 uniform in [-1, 1], 1024 random admissible bit patterns, CORE-MATH asin.c's hard-case table
(its ``db``) with each neighbour, and the edges; sin: 2048 uniform in [-pi, pi], 512 in [-2^20, 2^20];
cos: 2048 in [-2.1, 3.15]; atan: 2048 in [-50, 50] and 512 log-uniform in [1e-300, 1e300] of both signs.

    python tools/uwpbl_wrf471_oracle/libm64/cr_trig64_cases.py   (needs mpmath)
"""
from pathlib import Path
import re

import mpmath
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "tests/data/oracles/cr_trig64/cases.npz"


def hard_asin() -> np.ndarray:
    src = (Path(__file__).parent / "upstream" / "asin.c").read_text()
    db = src[src.index("db[][3]"):]
    hard = np.array([float.fromhex(t) for t in re.findall(r"\{(0x[0-9a-fp.+-]+),", db[:db.index("};")])])
    return np.concatenate([hard, -hard, np.nextafter(hard, 2), np.nextafter(hard, -2)])


def args() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261221)
    bits = rng.integers(0, 1 << 63, 1 << 14, dtype=np.uint64).view(np.float64)
    edges = np.array([0.0, -0.0, 1.0, -1.0, 5e-324, -5e-324, 2.2250738585072014e-308, 1e-300, 0.5, -0.5,
                      np.nextafter(1, 0), np.nextafter(-1, 0), float.fromhex('0x1p-27'), float.fromhex('0x1.fffffffffffffp-28')])
    logu = 10.0 ** rng.uniform(-300, 300, 256)
    return {
        "asin": np.concatenate([rng.uniform(-1, 1, 2048), bits[np.abs(bits) <= 1][:1024], hard_asin(), edges]),
        "sin": np.concatenate([rng.uniform(-np.pi, np.pi, 2048), rng.uniform(-2.0**20, 2.0**20, 512), edges[:10]]),
        "cos": np.concatenate([rng.uniform(-2.1, 3.15, 2048), edges[:10]]),
        "atan": np.concatenate([rng.uniform(-50, 50, 2048), logu, -logu, edges[:10]]),
    }


def main() -> None:
    mpmath.mp.prec = 240
    out = {}
    for name, x in args().items():
        f = getattr(mpmath, name)
        out[f"{name}_x"] = x.view(np.uint64)
        # mpmath has no signed zero: f(+-0) is +-0 (cos(+-0) = 1)
        want = [float(v) if v == 0 and name != "cos" else float(f(mpmath.mpf(float(v)))) for v in x]
        out[f"{name}_expected"] = np.array(want).view(np.uint64)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(OUT, {k: v.size for k, v in out.items()})


if __name__ == "__main__":
    main()
