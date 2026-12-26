# WOOF-OPTIN: gsi_lightning
"""Write the oracle's case inputs (``<fixtures>/<season>/<case>/input.bin``).

    python optional/gsi_lightning/oracle/convert/make_cases.py FIXTURE_ROOT

Deterministic (fixed seeds).  The layout is ``run_convert.F90``'s.  Each case
is written for both drivers: ``summer`` (GSI's routine unchanged, season = 1
hard-wired) and ``winter`` (the same file with that one assignment set to 2).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

MISS = -99999.0


def _heights(nlon, nlat, nsig, rng, *, top=20000.0, jitter=0.03):
    """Mid-layer heights above ground, float32 (nlon, nlat, nsig): a
    stretched column (dense near the ground), each column scaled a little."""
    eta = np.linspace(0.0, 1.0, nsig + 1)
    z_w = top * (0.35 * eta + 0.65 * eta ** 2.2)
    mid = 0.5 * (z_w[1:] + z_w[:-1])
    scale = 1.0 + jitter * rng.standard_normal((nlon, nlat, 1))
    return (mid[None, None, :] * scale).astype(np.float32)


def _write(path: Path, ref, hbk, light_in, istart=1, jstart=1):
    nlon, nlat, nsig = ref.shape
    light_in = np.asarray(light_in, dtype=np.float64).reshape(-1, 3)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "input.bin", "wb") as out:
        np.asarray([nlon, nlat, nsig, light_in.shape[0], istart, jstart], "<i4").tofile(out)
        np.asarray(ref, "<f8").ravel(order="F").tofile(out)
        np.asarray(hbk, "<f4").ravel(order="F").tofile(out)
        light_in.astype("<f8").ravel(order="C").tofile(out)   # light_in(3, n): x,y,v per report


def _reports(cells, values):
    """GSI's light_in rows: 1-based analysis indices of interior cells."""
    return [(float(i), float(j), float(v)) for (i, j), v in zip(cells, values)]


def cases():
    out = {}
    # 1. no radar, counts 1..40 and zero over the interior
    rng = np.random.default_rng(1)
    nlon, nlat, nsig = 14, 12, 50
    ref = np.full((nlon, nlat, nsig), MISS)
    hbk = _heights(nlon, nlat, nsig, rng)
    cells = [(i, j) for i in range(1, nlon - 1) for j in range(1, nlat - 1)]
    values = rng.integers(0, 41, size=len(cells))
    out["no_radar_counts"] = (ref, hbk, _reports(cells, values), 1, 1)

    # 2. low and fractional rates around the 0.1 gate (0.1 is lit: as
    #    binary32 it is 0.100000001, above the binary64 0.1)
    rng = np.random.default_rng(2)
    nlon, nlat, nsig = 10, 6, 40
    ref = np.full((nlon, nlat, nsig), MISS)
    hbk = _heights(nlon, nlat, nsig, rng)
    low = [0.0, 0.05, 0.09999999, 0.1, 0.10000001, 0.5, 0.99, 1.0, 1.5, 1.9999,
           2.0, 2.5, 3.7, 7.25, 9.99, 0.0999, 0.2, 0.3, 0.75, 1.25,
           0.01, 0.11, 0.6, 0.9, 1.01, 1.99, 2.01, 4.5, 5.5, 6.0, 8.0, 0.15]
    cells = [(i, j) for i in range(1, nlon - 1) for j in range(1, nlat - 1)]
    out["low_rates"] = (ref, hbk, _reports(cells, low[:len(cells)]), 1, 1)

    # 3. high rates: the 30-stroke clamp, the preprocessor's 1000 cap and beyond
    rng = np.random.default_rng(3)
    nlon, nlat, nsig = 9, 6, 45
    ref = np.full((nlon, nlat, nsig), MISS)
    hbk = _heights(nlon, nlat, nsig, rng)
    high = [29.0, 29.9, 30.0, 30.5, 31.0, 45.0, 100.0, 999.0, 1000.0, 1.0e6,
            2.0e9, 50.0, 60.0, 70.0, 80.0, 90.0, 28.0, 27.0, 26.0, 25.0,
            24.0, 23.0, 22.0, 21.0, 20.0, 19.0, 18.0, 17.0]
    cells = [(i, j) for i in range(1, nlon - 1) for j in range(1, nlat - 1)]
    out["high_rates"] = (ref, hbk, _reports(cells, high[:len(cells)]), 1, 1)

    # 4. merged with radar: echo, observed no echo (-99), no coverage
    rng = np.random.default_rng(4)
    nlon, nlat, nsig = 12, 10, 50
    hbk = _heights(nlon, nlat, nsig, rng)
    ref = rng.uniform(-10.0, 60.0, (nlon, nlat, nsig))
    ref[rng.random(ref.shape) < 0.25] = -99.0
    ref[rng.random(ref.shape) < 0.25] = MISS
    cells = [(i, j) for i in range(1, nlon - 1) for j in range(1, nlat - 1)]
    values = rng.integers(0, 35, size=len(cells))
    out["merge_with_radar"] = (ref, hbk, _reports(cells, values), 1, 1)

    # 5. heights on and next to every profile level and both band edges
    rng = np.random.default_rng(5)
    levels = np.asarray([0.2, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75,
                         3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5,
                         9, 10, 11, 12, 13, 14, 15, 16], dtype=np.float32).astype(np.float64) * 1000.0
    column = np.sort(np.concatenate([
        levels, np.nextafter(levels.astype(np.float32), np.float32(0)),
        np.nextafter(levels.astype(np.float32), np.float32(1e9)),
        [0.0, 10.0, 499.9, 749.99, 6999.99, 7000.0, 11999.99, 12000.0, 16000.0, 17000.0]]))
    column = column.astype(np.float32)
    nlon, nlat, nsig = 6, 5, column.size
    hbk = np.broadcast_to(column, (nlon, nlat, nsig)).copy()
    ref = np.full((nlon, nlat, nsig), MISS)
    cells = [(i, j) for i in range(1, nlon - 1) for j in range(1, nlat - 1)]
    values = [1, 5, 12, 30, 2, 8, 17, 25, 3, 11, 20, 29][:len(cells)]
    out["level_edges"] = (ref, hbk, _reports(cells, values), 1, 1)

    # 6. a subdomain (istart, jstart != 1), reports on the halo ring, a
    #    repeated cell (the last report wins) and lit interior edges
    rng = np.random.default_rng(6)
    nlon, nlat, nsig = 11, 9, 35
    istart, jstart = 4, 7          # GSI: ib = jstart, jb = istart
    ib, jb = jstart, istart
    hbk = _heights(nlon, nlat, nsig, rng)
    ref = np.full((nlon, nlat, nsig), MISS)
    reports = []
    for ii in range(1, nlon + 1):          # every halo'd cell, ring included
        for jj in range(1, nlat + 1):
            x, y = ii + ib - 2, jj + jb - 2
            reports.append((x + 0.4, y + 0.0, float(rng.integers(0, 33))))
    reports.append((2 + ib - 2, 2 + jb - 2, 3.0))
    reports.append((2 + ib - 2, 2 + jb - 2, 27.0))
    out["subdomain_halo"] = (ref, hbk, reports, istart, jstart)

    # 7. nothing lit, and no reports at all
    rng = np.random.default_rng(7)
    nlon, nlat, nsig = 7, 6, 20
    hbk = _heights(nlon, nlat, nsig, rng)
    ref = rng.uniform(-30.0, 50.0, (nlon, nlat, nsig))
    out["no_reports"] = (ref, hbk, [], 1, 1)
    out["zero_reports"] = (np.full((nlon, nlat, nsig), MISS), hbk,
                           _reports([(i, j) for i in range(1, nlon - 1) for j in range(1, nlat - 1)],
                                    [0.0] * ((nlon - 2) * (nlat - 2))), 1, 1)

    # 8. a shallow grid (12 km top) and a deep one (30 km), high terrain-
    #    like jitter
    rng = np.random.default_rng(8)
    nlon, nlat, nsig = 8, 7, 30
    ref = np.full((nlon, nlat, nsig), MISS)
    hbk = _heights(nlon, nlat, nsig, rng, top=12000.0, jitter=0.15)
    cells = [(i, j) for i in range(1, nlon - 1) for j in range(1, nlat - 1)]
    out["shallow_top"] = (ref, hbk, _reports(cells, rng.integers(1, 31, len(cells))), 1, 1)
    rng = np.random.default_rng(9)
    nlon, nlat, nsig = 8, 7, 90
    ref = np.full((nlon, nlat, nsig), MISS)
    hbk = _heights(nlon, nlat, nsig, rng, top=30000.0, jitter=0.15)
    out["deep_top"] = (ref, hbk, _reports(cells, rng.integers(1, 31, len(cells))), 1, 1)
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0])
    for season in ("summer", "winter"):
        for name, (ref, hbk, reports, istart, jstart) in cases().items():
            _write(root / season / name, ref, hbk, reports, istart, jstart)
    print(f"wrote {len(cases())} cases x 2 seasons under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
