"""Write the synthetic cases the GOCART background oracle runs.

    python tools/chem_wrf481_oracle/gocart_bg/make_cases.py OUT_DIR

Each OUT_DIR/caseN/ gets dims.txt, znu.f32, ht.f32 and wrf_gocart_backg,
the file prep_chem_sources writes as <prefix>-gocartBG.bin
(src/wrf_fim_utils.f90, use_gocart_bg = 1): Fortran unformatted
sequential records DMS(nx_s, ny_s), EROD(nx_s, ny_s, 3), lev(55),
H2O2(nx_s, ny_s, 55), OH(...), NO3(...) on WRF's staggered extent
(ide x jde), big-endian with 4-byte record markers as WRF's gfortran
build reads it.  The values are synthetic (seeded): no GEOS-Chem or GMI
data is used or redistributed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CASES = {
    # ide, jde, kde, p_top, lowest sigma, terrain range (m)
    "case1": (9, 8, 21, 5000.0, 0.9925, (0.0, 3500.0)),
    # Lowest GOCART level above the model's lowest levels: the
    # interpolation extrapolates from levels 1 and 2 below it.
    "case2": (7, 6, 31, 10000.0, 0.95, (-40.0, 5200.0)),
    "case3": (6, 5, 41, 2000.0, 0.9925, (0.0, 800.0)),
}


def record(array: np.ndarray) -> bytes:
    body = np.ascontiguousarray(array, dtype=">f4").tobytes()
    marker = np.asarray([len(body)], dtype=">i4").tobytes()
    return marker + body + marker


def make(out: Path, name: str, ide, jde, kde, p_top, bottom, terrain):
    rng = np.random.default_rng(sum(map(ord, name)))
    case = out / name
    case.mkdir(parents=True, exist_ok=True)
    (case / "dims.txt").write_text(f"{ide} {jde} {kde} {p_top:.1f} 100000.0\n")
    znw = (np.linspace(1.0, 0.0, kde) ** 1.4).astype(np.float32)
    znu = (np.float32(0.5) * (znw[:-1] + znw[1:])).astype(np.float32)
    znu.tofile(case / "znu.f32")
    low, high = terrain
    ht = rng.uniform(low, high, (jde - 1, ide - 1)).astype(np.float32)
    ht.tofile(case / "ht.f32")
    lev = np.geomspace(bottom, 1.5e-5, 55).astype(np.float32)
    sigma = lev.astype(np.float64)[:, None, None]
    shape = (55, jde, ide)

    def noise():
        return rng.uniform(0.5, 1.5, shape)

    h2o2 = (1.0e-9 * sigma ** 0.8 * noise()).astype(np.float32)
    oh = (3.0e-13 * (1.0 + 4.0 * (1.0 - sigma)) * noise()).astype(np.float32)
    no3 = (2.0e-12 * np.exp(-((sigma - 0.6) / 0.3) ** 2) * noise()).astype(np.float32)
    dms = rng.uniform(0.0, 5.0, (jde, ide)).astype(np.float32)
    erod = rng.uniform(0.0, 1.0e-9, (3, jde, ide)).astype(np.float32)
    blob = b"".join(record(a) for a in (dms, erod, lev, h2o2, oh, no3))
    (case / "wrf_gocart_backg").write_bytes(blob)


def main(out: str) -> None:
    for name, spec in CASES.items():
        make(Path(out), name, *spec)


if __name__ == "__main__":
    main(sys.argv[1])
