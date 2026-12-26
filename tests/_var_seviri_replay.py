"""The 4D.6.A2 radiance lanes' woof side (tests/test_var_fgat_radiance_wrfda.py, tests/_var4d_l1.py):
the synthetic SEVIRI scene's records and WRFDA's ``H(x_b)`` and K-matrix replayed from its dump.

A lane directory is ``tools/wrfda_oracle/run_fgat.sh da`` or ``run_4dvar.sh``'s with ``SEVIRI``
set (``seviri_setup.sh``): ``scenes.npz`` (``seviri_scene.py``), ``woof_iv.bin`` with the
radiance records (``woof_dump_rad``), ``namelist.input`` and, with VarBC, ``VARBC.in``.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

T0 = datetime(2008, 2, 5, 12, tzinfo=timezone.utc)
SENSOR = "seviri_m10"
CHANNELS = list(range(4, 12))   # CRTM's SEVIRI IR channels; WRFDA's 1..8
#: The reader's cloud-mask screen (da_read_obs_bufrseviri.inc): the clear percentage.
CLEAR_MIN = 70.0


class ReplayCRTM:
    """WRFDA's ``H(x_b)`` and K-matrix for the pixels it kept, by latitude and longitude.

    ``simulate`` has :class:`woof.rtm.crtm.ClearSkyOperator`'s signature; a pixel
    WRFDA did not keep (woof binned, screened or thinned differently) fails.
    ``profiles`` records what woof gave CRTM, pixel by pixel, for the profile check.
    """

    def __init__(self, dump: dict):
        r = "rad1%"
        self.lat, self.lon = dump[r + "lat"], dump[r + "lon"]
        self.ichan = [int(c) for c in dump[r + "ichan"]]
        self.tb = dump[r + "tb_xb"].T                                   # (n, nchan)
        self.kt = np.transpose(dump[r + "t_jacobian"], (2, 0, 1))       # (n, nchan, nlev), top first
        self.kq = np.transpose(dump[r + "q_jacobian"], (2, 0, 1))
        self.kps = dump[r + "ps_jacobian"].T
        self.seen: dict = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def index(self, lat, lon) -> np.ndarray:
        d = np.abs(self.lat[None, :] - np.asarray(lat)[:, None]) + np.abs(self.lon[None, :] - np.asarray(lon)[:, None])
        k = np.argmin(d, axis=1)
        far = d[np.arange(k.size), k] > 1e-6
        assert not far.any(), f"{int(far.sum())} pixels woof kept are not WRFDA's, e.g. {lat[far][:3]}, {lon[far][:3]}"
        return k

    def simulate(self, sensor, profiles, geometry, time, channels=None, jacobian=True):
        assert sensor == SENSOR and jacobian
        k = self.index(geometry["latitude"], geometry["longitude"])
        c = [self.ichan.index(ch - 3) for ch in channels]               # CRTM 4..11 -> WRFDA 1..8
        for m, kk in enumerate(k):
            self.seen[int(kk)] = (profiles.temperature_k[m], profiles.water_vapour_gkg[m], profiles.pressure_hpa[m])
        nz = profiles.temperature_k.shape[1]   # WRFDA allocates nlevels = kme (one more than CRTM's layers)
        return SimpleNamespace(brightness_temperature=self.tb[k][:, c], k_temperature=self.kt[k][:, c, :nz],
                               k_water_vapour=self.kq[k][:, c, :nz], k_surface_pressure=self.kps[k][:, c])


def records(d: Path) -> list:
    """woof's records of the scene: one per BUFR scene time, in file order, as the reader
    keeps them (its cloud-mask screen; woof screens the zenith and the domain itself)."""
    from woof.da.var import radiance as rad

    s = np.load(d / "scenes.npz")
    key = np.stack([s["bufr"], s["minutes"], s["second"]], axis=1)
    out = []
    starts = np.flatnonzero(np.r_[True, np.any(key[1:] != key[:-1], axis=1)])
    for a, b in zip(starts, np.r_[starts[1:], key.shape[0]]):
        sel = np.arange(a, b)[s["clear"][a:b] >= CLEAR_MIN]
        zen = s["satzen"][sel]
        out.append(rad.RadianceObs(
            sensor=SENSOR, channels=CHANNELS, bt=s["tb"][sel][:, 3:11], lat=s["lat"][sel], lon=s["lon"][sel],
            sensor_zenith=zen, sensor_azimuth=0.0, sensor_scan=np.floor(zen + 0.5) + 1.0, solar_zenith=0.0,
            solar_azimuth=0.0, time=T0 + timedelta(minutes=float(s["minutes"][a]), seconds=float(s["second"][a]))))
    return out


def qc_settings(d: Path):
    from woof.da.var import radiance as rad

    thin = re.search(r"thinning_mesh\s*=\s*([\d.]+)", (d / "namelist.input").read_text()) \
        if (d / "namelist.input").is_file() else None
    return rad.RadianceQC(thinning=True, thinning_mesh_km=float(thin.group(1)) if thin else 120.0,
                          use_channels={"seviri": CHANNELS})


def varbc_from_lane(d: Path):
    from woof.da.var import varbc as vbc

    if not (d / "VARBC.in").is_file():
        return None
    # WRFDA's own grad_jp (woof's default is Jp's exact gradient: woof/da/var/varbc.py's notes)
    return vbc.VarBC.from_file(d / "VARBC.in", [SENSOR], settings=vbc.VarBCSettings(jp_form="wrfda_exact"))
