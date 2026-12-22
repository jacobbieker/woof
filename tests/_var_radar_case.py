"""The synthetic radar case of the WRFDA radar gates (tests/test_var_radar.py).

Four radars at fixed grid fractions of the WRFDA tutorial first guess (90x60x41, 2008-02-05), each with
super-observation columns on every second mass point around it.  A radial velocity is the first guess's own
plus noise; some are missing, some marked echo-free (-999.99), a few far enough off to fail
``max_error_rv``, and each column has a level below the model's lowest and one above its top.  The
reflectivities span rain to echo-free.  No site data.

``python tests/_var_radar_case.py FG OUT [DATE]`` writes ``OUT/ob.radar``; ``--fgat FG OUT DATE1 DATE2 ..``
one ``obNN.radar`` per date (the radars shared out over the slots); ``--single FG OUT DATE`` one level.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

#: (x, y) in WRFDA's 1-based mass-grid coordinates and the antenna height (m).
RADARS = ((22.4, 17.7, 210.0), (45.6, 30.2, 35.5), (66.3, 41.8, 480.0), (57.1, 14.4, 120.0))
HEIGHTS = np.array([-50.0, 600.0, 1100.0, 1900.0, 3100.0, 4600.0, 6400.0, 8800.0, 11200.0, 40000.0])
MISSING_R = -888888.0


def _latlon(f, x, y):
    lat, lon = np.asarray(f.fields["XLAT"]), np.asarray(f.fields["XLONG"])
    i, j = int(x) - 1, int(y) - 1
    a, b = x - int(x), y - int(y)
    return tuple(round(float((1 - b) * ((1 - a) * v[i, j] + a * v[i + 1, j])
                             + b * ((1 - a) * v[i, j + 1] + a * v[i + 1, j + 1])), 3) for v in (lat, lon))


def sites(fg, date: str = "2008-02-05_12:00:00", *, radars=RADARS, radius: int = 7, seed: int = 20080205,
          noise: float = 2.0):
    """The case's radars on ``fg`` (a path or a FirstGuess read with its hydrometeors)."""
    from woof.da.var import radar_wrfda as rw
    from woof.da.var.analysis import FirstGuess, read_first_guess, wrftoxb
    from woof.da.var.obs_wrfda import LambertWRFDA

    f = fg if isinstance(fg, FirstGuess) else read_first_guess(fg, hydrometeors=True)
    xb = rw.radar_background(f, wrftoxb(f)[0])
    nx, ny, _ = xb["t"].shape
    rng = np.random.default_rng(seed)
    out = []
    for n, (x, y, elv) in enumerate(radars):
        la, lo = _latlon(f, x, y)
        s = rw.RadarSite(name=f"TEST{n + 1}", lat=la, lon=lo, elv=elv, date=date)
        for i in range(int(x) - radius, int(x) + radius + 1, 2):
            for j in range(int(y) - radius, int(y) + radius + 1, 2):
                px, py = i + 0.37, j + 0.61
                if not (1 <= px < nx and 1 <= py < ny):
                    continue
                m = HEIGHTS.size
                a, b = _latlon(f, px, py)
                zero = np.zeros(m, dtype=np.int64)
                err = np.round(rng.uniform(1.0, 3.0, m), 3)
                err[rng.random(m) < 0.05] = 0.0   # read as 1.0
                rf = np.round(rng.uniform(-10.0, 62.0, m), 3)
                s.reports.append(rw.RadarReport(date=date, lat=a, lon=b, elv=elv, height=HEIGHTS.copy(),
                                                rv=np.zeros(m), rv_qc=zero.copy(), rv_error=err, rf=rf,
                                                rf_qc=zero.copy(), rf_error=np.round(rng.uniform(1.0, 4.0, m), 3)))
        out.append(s)
    proj = LambertWRFDA.from_attributes(f.attrs)
    obs = rw.radar_obs(out, proj, time_window_min=date[:11] + "00:00:00", time_window_max=date[:11] + "23:59:00")
    iv = rw.innovations(obs, xb, options=rw.RadarOptions(check_max_iv=False)).types["radar"]
    # the reports are all kept, in order: the innovation of rv = 0 is minus the first guess's Vr
    vr = -iv.fields["rv"].inv
    k = 0
    for s in out:
        for r in s.reports:
            m = r.levels
            r.rv = np.round(vr[k:k + m] + rng.normal(0.0, noise, m), 3)
            u = rng.random(m)
            r.rv[u < 0.03] += 60.0   # fails max_error_rv
            for v, w, q in ((r.rv, u > 0.95, r.rv_qc), (r.rf, rng.random(m) > 0.9, r.rf_qc)):
                v[w] = MISSING_R
                q[w] = -88
            echo_free = rng.random(m) < 0.15
            r.rf[echo_free], r.rf_qc[echo_free] = -999.99, 0
            r.rv[(u > 0.9) & (u <= 0.95)] = -999.99
            k += m
    assert k == vr.size
    return out


def write(fg, out, date: str = "2008-02-05_12:00:00", name: str = "ob.radar", **kw) -> Path:
    from woof.da.var.radar_wrfda import write_ob_radar

    Path(out).mkdir(parents=True, exist_ok=True)
    return write_ob_radar(Path(out) / name, sites(fg, date, **kw))


def write_single(fg, out, date: str) -> Path:
    from woof.da.var.radar_wrfda import write_ob_radar

    s = sites(fg, date, radars=RADARS[1:2], radius=2, noise=0.0)
    r = s[0].reports[-1]
    for v in ("height", "rv", "rv_qc", "rv_error", "rf", "rf_qc", "rf_error"):
        setattr(r, v, getattr(r, v)[3:4].copy())
    r.rv_qc[:], r.rv_error[:] = 0, 1.5
    s[0].reports = [r]
    f = _with_vr(fg, s, date, 4.0)
    Path(out).mkdir(parents=True, exist_ok=True)
    return write_ob_radar(Path(out) / "ob.radar", f)


def _with_vr(fg, s, date, dv):
    """``s`` with its one level ``dv`` m/s above the first guess's radial velocity."""
    from woof.da.var import radar_wrfda as rw
    from woof.da.var.analysis import read_first_guess, wrftoxb
    from woof.da.var.obs_wrfda import LambertWRFDA

    f = read_first_guess(fg, hydrometeors=True)
    s[0].reports[0].rv = np.zeros(1)
    obs = rw.radar_obs(s, LambertWRFDA.from_attributes(f.attrs), time_window_min=date[:11] + "00:00:00",
                       time_window_max=date[:11] + "23:59:00")
    iv = rw.innovations(obs, rw.radar_background(f, wrftoxb(f)[0]), options=rw.RadarOptions(check_max_iv=False))
    s[0].reports[0].rv = np.round(dv - iv.types["radar"].fields["rv"].inv, 3)
    return s


def write_fgat(fg, out, dates) -> list:
    """One file per slot: slot ``n`` has radar ``n mod 4``."""
    return [write(fg, out, d, f"ob{n + 1:02d}.radar", radars=(RADARS[n % 4],), seed=n) for n, d in enumerate(dates)]


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--fgat":
        print(*write_fgat(a[1], a[2], a[3:]), sep="\n")
    elif a[0] == "--single":
        print(write_single(a[1], a[2], a[3]))
    else:
        print(write(*a))
