"""Synthetic SEVIRI-like clear-sky scenes for the 4D.6.A2 radiance gate (WRFDA FGAT and 4D-Var).

Writes, into OUT:

- ``pixelsNN.txt`` (NN = 01..07): the pixels of ``seviriNN.bufr`` for
  ``seviri_bufr`` (tools/wrfda_oracle/seviri_bufr.f90), the first one a
  dummy that WRFDA's reader never reads (it skips the first message);
- ``scenes.npz``: the same pixels, without the dummies, for woof (``bufr`` file number,
  time, latitude, longitude, zenith, clear fraction, 12 brightness
  temperatures) - the gate builds woof's records from it.

The scenes are on the tutorial case's grid (2008-02-05 12-18Z, seven
hourly first guesses ``fg01`` .. ``fg07`` in FG): random positions over
the domain's bounding box (so some fall outside the Lambert domain), one
scene per file, and the cases WRFDA's binning and screens decide:

- file 1 also has a scene at 11:59 (before the window: dropped), file 3 one
  at 14:30 (slot 4 by its time, though in file 3), file 7 one at 17:45:30
  (slot 7, the seconds dropped) and one at 18:00 (the window's end: dropped);
- a few pixels above 65 degrees zenith and a few below 70 % clear (the reader
  drops both).

Brightness temperatures are woof's CRTM ``H(x_b)`` of the slot's first guess
(``seviri_m10``, CRTM channels 4-11; BUFR's 1-3 and 12 missing) plus 0.6 K,
a moist signal in the water-vapour channels that moves east slot by slot,
and 0.4 K of noise, rounded to the BUFR's 0.01 K.  Synthetic: no observed
data, no site.

usage: python seviri_scene.py FG OUT [--seed 11] [--n 400]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

T0 = datetime(2008, 2, 5, 12, tzinfo=timezone.utc)
#: (file, minutes after 12Z, seconds, pixels as a fraction of --n)
SCENES = [(1, 0, 0, 1.0), (1, -1, 0, 0.02), (2, 60, 0, 1.0), (3, 120, 0, 1.0), (3, 150, 0, 0.1),
          (4, 180, 0, 1.0), (5, 240, 0, 1.0), (6, 300, 0, 1.0), (7, 345, 30, 1.0), (7, 360, 0, 0.02)]
CHANNELS = list(range(4, 12))   # CRTM's SEVIRI IR channels, BUFR TMBRST 4..11
MISSING = 1.0e10


def slot_of(minutes: float) -> int:
    """The 0-based slot of a time ``minutes`` after 12Z (seven slots; edges at 30, 90, ... 330)."""
    if minutes < 30:
        return 0
    if minutes >= 330:
        return 6
    return int((minutes - 30) // 60) + 1


def main() -> None:
    from woof.da.var import radiance as rad
    from woof.da.var.analysis import read_first_guess, wrftoxb
    from woof.da.var.obs_wrfda import LambertWRFDA
    from woof.rtm.crtm import ClearSkyOperator

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("fg", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    fgs = [read_first_guess(a.fg / f"fg0{n}") for n in range(1, 8)]
    proj = LambertWRFDA.from_attributes(fgs[0].attrs)
    lat, lon = fgs[0]["XLAT"], fgs[0]["XLONG"]
    xbs = [wrftoxb(f)[0] for f in fgs]
    sfcs = [rad.read_surface(f.path) for f in fgs]
    rows = {k: [] for k in ("bufr", "minutes", "second", "lat", "lon", "satzen", "clear", "tb")}
    with ClearSkyOperator(["seviri_m10"]) as op:
        for file, minutes, second, frac in SCENES:
            n = max(3, int(round(frac * a.n)))
            la = rng.uniform(lat.min(), lat.max(), n).round(5)
            lo = rng.uniform(lon.min(), lon.max(), n).round(5)
            zen = rng.uniform(15.0, 64.0, n).round(2)
            zen[rng.uniform(size=n) < 0.02] = 68.5
            clear = np.where(rng.uniform(size=n) < 0.03, 50.0, 100.0)
            s = slot_of(minutes)
            tb = np.full((n, 12), 250.0)
            rec = rad.RadianceObs(sensor="seviri_m10", channels=CHANNELS, bt=np.zeros((n, 8)), lat=la, lon=lo,
                                  sensor_zenith=np.minimum(zen, 64.0), sensor_azimuth=0.0, sensor_scan=0.0,
                                  solar_zenith=0.0, solar_azimuth=0.0, time=T0 + timedelta(minutes=minutes))
            loc = rad.locate(proj, la, lo)
            inside = np.flatnonzero(loc["inside"])
            if inside.size:
                sub = rec.subset(inside)
                term, _ = rad.radiance_term([sub], xbs[s], sfcs[s], proj, op,
                                            settings=rad.RadianceQC(thinning=False))
                hx = term.batches[0].hx
                band = np.abs(lo[inside] - (-120.0 + 8.0 * s)) < 6.0
                signal = 0.6 + 0.4 * rng.standard_normal((inside.size, 8))
                signal[:, 1:3] += np.where(band, -0.8, 0.0)[:, None]   # 6.2 and 7.3 um: a moist band
                tb[inside, 3:11] = hx + signal
            tb[:, :3] = MISSING
            tb[:, 11] = MISSING
            tb = np.where(tb < MISSING, tb.round(2), tb)
            for k, v in (("bufr", file), ("minutes", minutes), ("second", second)):
                rows[k].append(np.full(n, v))
            for k, v in (("lat", la), ("lon", lo), ("satzen", zen), ("clear", clear), ("tb", tb)):
                rows[k].append(v)
    cat = {k: np.concatenate(v) for k, v in rows.items()}
    np.savez(a.out / "scenes.npz", **cat)
    for file in range(1, 8):
        sel = np.flatnonzero(cat["bufr"] == file)
        with open(a.out / f"pixels{file:02d}.txt", "w") as f:
            for k in np.r_[sel[:1], sel]:   # the dummy: a copy of the first pixel, never read
                t = T0 + timedelta(minutes=float(cat["minutes"][k]), seconds=float(cat["second"][k]))
                f.write(f"{t.year} {t.month} {t.day} {t.hour} {t.minute} {t.second} {cat['lat'][k]:.5f} "
                        f"{cat['lon'][k]:.5f} {cat['satzen'][k]:.2f} 0.00 {cat['clear'][k]:.0f}\n")
                f.write(" ".join(f"{v:.2f}" if v < MISSING else "1e10" for v in cat["tb"][k]) + "\n")
    print(f"{cat['lat'].size} pixels in 7 files: {a.out}")


if __name__ == "__main__":
    main()
