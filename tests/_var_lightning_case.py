"""The synthetic lightning case of the WRFDA lightning gates (tests/test_var_lightning.py).

Reports at fixed fractional grid positions of the WRFDA tutorial first guess (90x60x41, 2008-02-05), with
flash rates in every ``wmax`` bin, one below ``min_flashrate`` and a range of ``rh_indicator`` values.  The
level table is the domain-mean mass-level height of the first guess and woof's default ``w`` profile.  No
site data: positions are grid fractions.  ``python tests/_var_lightning_case.py FG OUT [DATE]`` writes the
3D-Var file the oracle runs read (tools/wrfda_oracle/run_lightning.sh); ``python
tests/_var_lightning_case.py --fgat FG OUTDIR [last|slots]`` the FGAT/4D-Var files ``ob01.lightning`` ..
``ob07.lightning`` (``last``: all twelve reports in slot 7; ``slots``: four each in slots 1, 4 and 7).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

#: (x, y) in WRFDA's 1-based mass-grid coordinates, flash rate, rh_indicator.
POINTS = (
    (20.3, 15.6, 45.0, 7), (30.7, 22.2, 25.0, 3), (41.1, 31.4, 15.0, 0), (52.6, 40.9, 5.0, 2),
    (60.2, 18.3, 33.5, 5), (70.8, 45.5, 12.0, -1), (25.5, 48.1, 1.0, 4), (45.9, 12.7, 22.5, 6),
    (65.4, 30.0, 8.0, 1), (35.2, 38.8, 40.0, 0), (78.3, 22.6, 18.0, 2), (14.6, 33.3, 28.0, 3),
)


def level_table(xb: dict, nlevels: int | None = None):
    from woof.da.var.lightning_wrfda import default_w_profile

    h = np.asarray(xb["h"], dtype=np.float64)
    nl = h.shape[2] if nlevels is None else nlevels
    height = np.array([float(np.round(h[:, :, k].mean(), 3)) for k in range(nl)])
    coff = np.round(default_w_profile(height), 3)
    return height, coff


def reports(fg, date: str = "2008-02-05_12:00:00", points=POINTS):
    """The case's :class:`~woof.da.var.lightning_wrfda.LightningFile` on ``fg`` (a path or FirstGuess)."""
    from woof.da.var.analysis import FirstGuess, read_first_guess, wrftoxb
    from woof.da.var.lightning_wrfda import LightningFile, LightningReport

    f = fg if isinstance(fg, FirstGuess) else read_first_guess(fg)
    xb, _ = wrftoxb(f)
    lat, lon = np.asarray(f.fields["XLAT"]), np.asarray(f.fields["XLONG"])
    height, coff = level_table(xb)
    out = []
    for n, (x, y, rate, rh) in enumerate(points):
        i, j = int(x) - 1, int(y) - 1
        fx, fy = x - int(x), y - int(y)
        # bilinear lat/lon between the four mass points: llxy lands close to (x, y)
        la = (1 - fy) * ((1 - fx) * lat[i, j] + fx * lat[i + 1, j]) + fy * ((1 - fx) * lat[i, j + 1] + fx * lat[i + 1, j + 1])
        lo = (1 - fy) * ((1 - fx) * lon[i, j] + fx * lon[i + 1, j]) + fy * ((1 - fx) * lon[i, j + 1] + fx * lon[i + 1, j + 1])
        out.append(LightningReport(date=date, lat=round(float(la), 3), lon=round(float(lo), 3), flashrate=rate,
                                   rh_indicator=rh, id=f"L{n:04d}"))
    return LightningFile(height, coff, out)


def write(fg, path, date: str = "2008-02-05_12:00:00", points=POINTS) -> Path:
    from woof.da.var.lightning_wrfda import write_ob_lightning

    f = reports(fg, date, points)
    return write_ob_lightning(path, f.height, f.coff, f.reports, info=["synthetic woof test case"])


#: The FGAT/4D-Var cases (2008-02-05 12-18Z, hourly slots): slot -> the POINTS it holds.
FGAT_CASES = {"last": {7: POINTS}, "slots": {1: POINTS[0:4], 4: POINTS[4:8], 7: POINTS[8:12]}}


def write_fgat(fg, outdir, case: str = "slots", nslots: int = 7) -> list:
    """``ob01.lightning`` .. ``obNN.lightning`` of ``FGAT_CASES[case]`` (empty slots: ``TOTAL = 0``)."""
    from woof.da.var.lightning_wrfda import write_ob_lightning

    out = []
    for n in range(1, nslots + 1):
        date = f"2008-02-05_{11 + n}:00:00"
        f = reports(fg, date, POINTS)
        pts = FGAT_CASES[case].get(n, ())
        rs = reports(fg, date, pts).reports if pts else []
        out.append(write_ob_lightning(Path(outdir) / f"ob{n:02d}.lightning", f.height, f.coff, rs,
                                      info=["synthetic woof test case"]))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--fgat":
        write_fgat(sys.argv[2], sys.argv[3], *(sys.argv[4:5] or []))
    else:
        write(sys.argv[1], sys.argv[2], *(sys.argv[3:4] or []))
