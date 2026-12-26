"""Readers for the cell growth diagnostic: WRF history files and the source.coop ``bkr`` radar composites.

Model fields come out of :mod:`woof.netcdf_bridge` (the Rust decoder), never a Python NetCDF library.  Radar
composites are read anonymously from the Source Cooperative Icechunk stores and put on the model grid by
averaging, in linear Z, every radar pixel whose nearest model cell is that cell.  The ``bkr`` stores carry
2-D composites only (no volumes, no echo-top product): radar echo tops come from a file the caller supplies.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from woof.verify.cell_growth import KAPPA, Frames, ModelColumns, echo_top_height, rain_rate_to_dbz

#: name -> (store prefix, variable, kind); kind "dbz" is reflectivity, "rate" rain rate (mm/h, Marshall-Palmer).
#: The reflectivity stores write "no echo" as NaN (OPERA and met.no do not separate it from "no data" in the
#: value), so NaN there is read as no echo; restrict the model domain to radar coverage.  MRMS writes 0 for no
#: rain and negative codes for no data.
RADAR_STORES = {
    "mrms": ("bkr/mrms/mrms.icechunk", "precipitation_rate", "rate"),
    "opera": ("bkr/precipradar/opera_dbz.icechunk", "base_reflectivity", "dbz"),
    "norway": ("bkr/precipradar/norway_radar.icechunk", "radar_reflectivity", "dbz"),
}
_WRF_TIME = "%Y-%m-%d_%H:%M:%S"


class CellGrowthInputError(RuntimeError):
    """An input cannot be read for the diagnostic."""


# --------------------------------------------------------------------------- WRF
def _wrf_time(row) -> datetime:
    row = np.asarray(row)
    text = b"".join(row.tolist()).decode("ascii") if row.dtype.kind == "S" else "".join(str(c) for c in row.tolist())
    return datetime.strptime(text, _WRF_TIME).replace(tzinfo=timezone.utc)


def read_wrf(paths, *, echo_top_dbz=10.0) -> tuple[Frames, list, np.ndarray, np.ndarray]:
    """Frames from WRF history files (every Time record of every file, in the order given).

    Needs REFL_10CM (``do_radar_ref = 1``), W, P, PB, T, QVAPOR, PH, PHB; QCLOUD, QICE, U, V when present.
    Returns the frames (echo tops at ``echo_top_dbz``), their valid times, and XLAT, XLONG of the mass grid."""
    from woof.netcdf_bridge import Dataset
    from woof.io.netcdf_serialization import netcdf4_session
    need = ("REFL_10CM", "W", "P", "PB", "T", "QVAPOR", "PH", "PHB")
    zc, model, times, eth = [], [], [], []
    lat = lon = None
    dx = dy = None
    for path in paths:
        with netcdf4_session(), Dataset(path) as ds:
            ds.set_auto_mask(False)
            v = ds.variables
            missing = [n for n in need if n not in v]
            if missing:
                raise CellGrowthInputError(f"{path}: missing {', '.join(missing)} (REFL_10CM needs do_radar_ref = 1)")
            opt = [n for n in ("QCLOUD", "QICE", "U", "V", "XLAT", "XLONG", "Times") if n in v]
            ds.prefetch(list(need) + opt)
            dx, dy = float(ds.getncattr("DX")), float(ds.getncattr("DY"))
            nt = v["T"].shape[0]
            for k in range(nt):
                def f(name):
                    return np.asarray(v[name][k], np.float64)
                ph = (f("PH") + f("PHB")) / 9.81
                z = 0.5 * (ph[1:] + ph[:-1])
                w = f("W")
                p = f("P") + f("PB")
                theta = f("T") + 300.0
                qcond = sum(f(n) for n in ("QCLOUD", "QICE") if n in v) if ("QCLOUD" in v or "QICE" in v) else None
                u = 0.5 * (f("U")[..., 1:] + f("U")[..., :-1]) if "U" in v else None
                vv = 0.5 * (f("V")[:, 1:] + f("V")[:, :-1]) if "V" in v else None
                d3 = f("REFL_10CM")
                eth.append(echo_top_height(d3, z, echo_top_dbz))
                zc.append(d3.max(axis=0))
                model.append(ModelColumns(p=p, t=theta * (p / 1.0e5) ** KAPPA, qv=f("QVAPOR"), z=z,
                                          w=0.5 * (w[1:] + w[:-1]), qcond=qcond, u=u, v=vv))
                times.append(_wrf_time(v["Times"][k]) if "Times" in v else None)
                if lat is None and "XLAT" in v:
                    lat, lon = f("XLAT"), f("XLONG")
    if not zc:
        raise CellGrowthInputError("no WRF frames read")
    dt = (times[1] - times[0]).total_seconds() if len(times) > 1 and times[0] and times[1] else math.nan
    frames = Frames(zc=zc, dx=dx, dy=dy, dt_s=dt, eth=eth, model=model,
                    meta={"source": "wrf", "files": [str(Path(p).name) for p in paths]})
    return frames, times, lat, lon


# --------------------------------------------------------------------------- radar
def _unit(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def regrid_mean_z(dbz_src, lat_src, lon_src, lat_dst, lon_dst, max_km) -> np.ndarray:
    """Average radar dBZ onto a target grid in linear Z: each finite source pixel goes to its nearest target cell
    when that cell is within ``max_km``; -inf (no echo) counts as Z = 0; cells with no pixel are NaN."""
    from scipy.spatial import cKDTree
    src = np.asarray(dbz_src, np.float64).ravel()
    ok = ~np.isnan(src)
    pts = _unit(np.asarray(lat_src, np.float64).ravel()[ok], np.asarray(lon_src, np.float64).ravel()[ok])
    tree = cKDTree(_unit(np.asarray(lat_dst, np.float64).ravel(), np.asarray(lon_dst, np.float64).ravel()))
    dist, idx = tree.query(pts, distance_upper_bound=max_km / 6371.0)
    hit = np.isfinite(dist)
    z = np.where(np.isneginf(src[ok]), 0.0, 10.0 ** (np.where(np.isneginf(src[ok]), 0.0, src[ok]) / 10.0))
    n = np.bincount(idx[hit], minlength=tree.n)
    s = np.bincount(idx[hit], weights=z[hit], minlength=tree.n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(n > 0, 10.0 * np.log10(s / np.maximum(n, 1)), np.nan)
    return out.reshape(np.shape(lat_dst))


def read_bkr_radar(store: str, times, lat_dst, lon_dst, dx_m, *, tolerance_s=300, snapshot=None) -> list:
    """Composite dBZ on the model grid for each valid time, from a ``bkr`` store named in :data:`RADAR_STORES`.
    A time with no radar scan within ``tolerance_s`` is an all-NaN frame."""
    import zarr
    from woof.obs.snow_ice_verif import _icechunk_store
    if store not in RADAR_STORES:
        raise CellGrowthInputError(f"radar store must be one of {', '.join(RADAR_STORES)}")
    prefix, var, kind = RADAR_STORES[store]
    g = zarr.open_group(_icechunk_store(prefix, snapshot), mode="r")
    rt = g["time"][:].astype("datetime64[s]").astype(np.int64)
    lat, lon = np.asarray(g["latitude"][:], np.float64), np.asarray(g["longitude"][:], np.float64)
    lon_dst = np.asarray(lon_dst, np.float64)
    s, n = float(np.min(lat_dst)) - 0.5, float(np.max(lat_dst)) + 0.5
    w, e = float(np.min(lon_dst)) - 0.5, float(np.max(lon_dst)) + 0.5
    if lat.ndim == 1:
        lon_w = np.where((lon > 180.0) & (w < 0), lon - 360.0, lon)
        iy = np.nonzero((lat >= s) & (lat <= n))[0]
        ix = np.nonzero((lon_w >= w) & (lon_w <= e))[0]
        if iy.size == 0 or ix.size == 0:
            raise CellGrowthInputError(f"{store} does not cover the model domain")
        win = (slice(iy.min(), iy.max() + 1), slice(ix.min(), ix.max() + 1))
        la2, lo2 = np.meshgrid(lat[win[0]], lon_w[win[1]], indexing="ij")
    else:
        inside = (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)
        if not inside.any():
            raise CellGrowthInputError(f"{store} does not cover the model domain")
        yy, xx = np.nonzero(inside)
        win = (slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
        la2, lo2 = lat[win], lon[win]
    out = []
    for when in times:
        target = int(np.datetime64(when.astimezone(timezone.utc).replace(tzinfo=None), "s").astype(np.int64))
        k = int(np.argmin(np.abs(rt - target)))
        if abs(int(rt[k]) - target) > tolerance_s:
            out.append(np.full(np.shape(lat_dst), np.nan))
            continue
        raw = np.asarray(g[var][(k,) + win], np.float64)
        dbz = rain_rate_to_dbz(raw) if kind == "rate" else np.where(np.isnan(raw), -np.inf, raw)
        out.append(regrid_mean_z(dbz, la2, lo2, lat_dst, lon_dst, max_km=0.75 * dx_m / 1e3))
    return out


def radar_frames(model: Frames, radar_zc, radar_eth=None, *, source="radar") -> Frames:
    """Radar series on the model grid: cells from the radar composite, echo tops from ``radar_eth`` (m ASL or
    None), environment from the model state at the same times (updraft and cloud fields are not used)."""
    env = [ModelColumns(p=m.p, t=m.t, qv=m.qv, z=m.z, u=m.u, v=m.v) for m in model.model]
    return Frames(zc=list(radar_zc), dx=model.dx, dy=model.dy, dt_s=model.dt_s,
                  eth=None if radar_eth is None else list(radar_eth), model=env, meta={"source": source})
