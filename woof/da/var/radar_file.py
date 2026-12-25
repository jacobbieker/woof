"""WRFDA's ``ob.radar`` from woof's radar grid file and from NOAA's MRMS 3-D reflectivity mosaic (EXPERIMENTAL).

WRFDA reads super-observations: columns of radial velocity and reflectivity.  Gridded data has one value per
model cell, far more than the analysis can treat as independent, so both sources are averaged over blocks of
``cells`` x ``cells`` model columns here:

* :func:`grid_sites`: a ``gpuwm-obs.radar-grid`` file (``woof obs radar grid``) on the first guess's own grid
  (checked).  Each radar's velocities are one radar in the file, on the model's levels; the merged
  reflectivity, with its clear-air cells, is one more (``MERGED``) without velocity;
* :func:`mosaic_sites`: the mosaic's 33 altitudes (0.5 to 19 km above sea level) as one radar without
  velocity (``MRMS``).

A level needs observations in ``min_fraction`` of its block.  Reflectivity is averaged as ``Z``, an
echo-free cell counting as zero; a level whose mean is below ``min_dbz`` is written as WRFDA's echo-free
-999.99.  A velocity's error is the block's RMS error: neighbouring cells share theirs, so averaging does
not reduce it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .radar_wrfda import RadarReport, RadarSite

__all__ = ["MRMS_LEVELS_KM", "NULL_ECHO", "grid_sites", "mosaic_sites", "read_mosaic"]

_KM = [0.5 + 0.25 * n for n in range(11)] + [3.5 + 0.5 * n for n in range(12)] + [10.0 + n for n in range(10)]
#: The mosaic's altitudes, km above mean sea level.
MRMS_LEVELS_KM = tuple(_KM)
#: WRFDA's echo-free reflectivity (``radar_non_precip_rf``).
NULL_ECHO = -999.99
MISSING = -888888.0
QC_MISSING = -88


class _Blocks:
    """``cells`` x ``cells`` blocks of the grid, ``edge`` points from its sides."""

    def __init__(self, grid, cells: int, edge: int):
        if cells < 1 or edge < 0:
            raise ValueError(f"cells {cells} must be at least 1 and edge {edge} at least 0")
        self.cells, self.edge = int(cells), int(edge)
        self.ny, self.nx = (grid.ny - 2 * edge) // cells, (grid.nx - 2 * edge) // cells
        if self.ny < 1 or self.nx < 1:
            raise ValueError(f"no {cells}x{cells} block fits a {grid.ny}x{grid.nx} grid {edge} points from its edges")
        self.n = self.ny * self.nx
        c = edge + cells * np.arange(max(self.ny, self.nx)) + (cells - 1) // 2
        jj, ii = np.meshgrid(c[:self.ny], c[:self.nx], indexing="ij")
        self.lat, self.lon = np.asarray(grid.lat)[jj, ii].ravel(), np.asarray(grid.lon)[jj, ii].ravel()

    def of(self, j, i):
        """The block of each cell, -1 outside them."""
        jb, ib = (np.asarray(j) - self.edge) // self.cells, (np.asarray(i) - self.edge) // self.cells
        ok = (jb >= 0) & (jb < self.ny) & (ib >= 0) & (ib < self.nx)
        return np.where(ok, jb * self.nx + ib, -1)

    def count(self, grid, lat, lon):
        """The cells each block would hold if the mosaic went on past its edges."""
        x, y = grid.mass_index(lat, lon)
        pad = []
        for axis in (0, 1):
            step = np.median(np.hypot(np.diff(x, axis=axis), np.diff(y, axis=axis)))
            pad.append((int(np.ceil(1.5 * self.cells / step)) + 1,) * 2)
        x, y = grid.mass_index(*(np.pad(a, pad, mode="reflect", reflect_type="odd") for a in (lat, lon)))
        block = self.of(np.floor(y + 0.5).astype(np.int64), np.floor(x + 0.5).astype(np.int64))
        return np.bincount(block[block >= 0], minlength=self.n).astype(np.float64)

    def sum(self, block, values, where):
        """``values`` ``(nlev, ...)`` summed per block where ``where``, ``(nlev, n)``."""
        out = np.zeros((len(where), self.n))
        for k, w in enumerate(where):
            w = w & (block >= 0)
            v = np.broadcast_to(values[k], w.shape)[w]
            out[k] = np.bincount(block[w], weights=v.astype(np.float64), minlength=self.n)
        return out


def _need(count, fraction: float):
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"min_fraction {fraction} must be above 0 and at most 1")
    return np.maximum(1.0, np.ceil(fraction * count - 1e-9))


def _columns(blocks, date, height, have, *, rv=None, rv_error=None, rf=None, rf_error=None) -> list:
    """One report per block with a level in ``have`` ``(nlev, n)``."""
    out = []
    for b in np.flatnonzero(have.any(axis=0)):
        k = np.flatnonzero(have[:, b])

        def column(v, e):
            if v is None:
                return np.full(k.size, MISSING), np.full(k.size, QC_MISSING), np.full(k.size, MISSING)
            return v[k, b], np.zeros(k.size, dtype=np.int64), np.broadcast_to(e, v.shape)[k, b]

        (v, vq, ve), (f, fq, fe) = column(rv, rv_error), column(rf, rf_error)
        out.append(RadarReport(date=date, lat=float(blocks.lat[b]), lon=float(blocks.lon[b]),
                               height=np.broadcast_to(height, have.shape)[k, b].copy(), rv=v, rv_qc=vq, rv_error=ve,
                               rf=f, rf_qc=fq, rf_error=fe))
    return out


def _mean_dbz(blocks, block, dbz, echo, clear, fraction, size, min_dbz):
    """``(dBZ, observed)`` of each block and level from the cells with an echo and those seen echo-free."""
    z = np.where(echo, 10.0 ** (0.1 * np.where(echo, dbz, 0.0)), 0.0)
    n = blocks.sum(block, np.ones_like(z), echo | clear)
    total = blocks.sum(block, z, echo)
    have = n >= _need(size, fraction)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = 10.0 * np.log10(np.where(have, total / np.maximum(n, 1.0), 0.0))
    return np.where(mean >= min_dbz, mean, NULL_ECHO), have


def grid_sites(source, grid, date: str, *, cells: int = 3, edge: int = 1, min_fraction: float = 0.5,
               min_dbz: float = 0.0, velocity: bool = True, reflectivity: bool = True,
               max_minutes: float = 10.0) -> list:
    """The radars of a radar grid file (path or document) made on ``grid``
    (:class:`~woof.obs.target_grid.TargetGrid`, the first guess's; another grid is refused).

    A volume that starts more than ``max_minutes`` from ``date`` is refused."""
    from woof.da.obs_radar import read_document
    from woof.obs.lightning import _utc64

    doc = read_document(source, expected_grid=grid)
    at = np.datetime64(date.replace("_", "T"))
    for info in doc["radars"]:
        minutes = float((_utc64(info["valid_time"]) - at) / np.timedelta64(1, "s")) / 60.0
        if abs(minutes) > max_minutes:
            raise ValueError(f"radar {info['id']}'s volume of {info['valid_time']} is {abs(minutes):.0f} minutes from "
                             f"{date} (at most {max_minutes:g})")
    var = doc["variables"]
    blocks = _Blocks(grid, cells, edge)
    z = 0.5 * (grid.z_w[:-1] + grid.z_w[1:])
    block = blocks.of(*np.indices((grid.ny, grid.nx)))
    size = float(cells * cells)
    sites = []
    for r, info in enumerate(doc["radars"] if velocity else ()):
        j0, j1, i0, i1 = doc["radar_windows"][r]
        win = np.s_[:, :j1 - j0 + 1, :i1 - i0 + 1]
        use = var["vr_mask"][r][win] == 1
        b, h = block[j0:j1 + 1, i0:i1 + 1], z[:, j0:j1 + 1, i0:i1 + 1]
        n = blocks.sum(b, np.ones_like(h), use)
        have = n >= _need(size, min_fraction)
        n = np.maximum(n, 1.0)
        vr, err2 = var["vr_obs"][r][win].astype(np.float64), var["vr_err"][r][win].astype(np.float64) ** 2
        reports = _columns(blocks, date, blocks.sum(b, h, use) / n, have, rv=blocks.sum(b, vr, use) / n,
                           rv_error=np.sqrt(blocks.sum(b, err2, use) / n))
        if reports:
            sites.append(RadarSite(name=info["id"], lat=info["lat_deg"], lon=info["lon_deg"], elv=info["alt_m"],
                                   date=date, reports=reports))
    if reflectivity:
        echo = var["z_mask"] == 1
        clear = (var["z0_mask"] == 1) & ~echo if "z0_mask" in var else np.zeros_like(echo)
        dbz, have = _mean_dbz(blocks, block, var["z_obs"].astype(np.float64), echo, clear, min_fraction, size, min_dbz)
        seen = echo | clear
        n = np.maximum(blocks.sum(block, np.ones_like(z), seen), 1.0)
        err = np.where(echo, var["z_err"], var["z0_err"] if "z0_err" in var else 0.0).astype(np.float64)
        reports = _columns(blocks, date, blocks.sum(block, z, seen) / n, have, rf=dbz,
                           rf_error=np.sqrt(blocks.sum(block, err ** 2, seen) / n))
        if reports:
            sites.append(_reflectivity_only("MERGED", grid, date, reports))
    return sites


def _reflectivity_only(name, grid, date, reports) -> RadarSite:
    # no velocity: the position only has to be on the map; WRFDA's level1 cloud base counts from the elevation
    j, i = grid.ny // 2, grid.nx // 2
    return RadarSite(name=name, lat=float(grid.lat[j, i]), lon=float(grid.lon[j, i]),
                     elv=round(float(np.mean(grid.terrain_m)), 1), date=date,
                     reports=reports)


def mosaic_sites(dbz, observed, lat, lon, grid, date: str, *, heights_km=MRMS_LEVELS_KM, cells: int = 3, edge: int = 1,
                 min_fraction: float = 0.5, min_dbz: float = 0.0, error_dbz: float = 5.0,
                 no_echo_dbz: float = -35.0) -> list:
    """The mosaic ``dbz`` ``(nlev, nlat, nlon)`` as one radar, ``MRMS``.

    ``observed`` is False without radar coverage; ``no_echo_dbz`` or less is echo-free.  Levels below the
    ground of the block's centre are left out.  ``lat`` and ``lon`` ``(nlat, nlon)`` place the cells on ``grid``.
    """
    dbz = np.asarray(dbz, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    if dbz.shape != observed.shape or dbz.shape != (len(heights_km),) + np.shape(lat):
        raise ValueError(f"mosaic {dbz.shape}, mask {observed.shape}, {len(heights_km)} heights, cells {np.shape(lat)}")
    blocks = _Blocks(grid, cells, edge)
    x, y = grid.mass_index(lat, lon)
    block = blocks.of(np.floor(y + 0.5).astype(np.int64), np.floor(x + 0.5).astype(np.int64))
    size = blocks.count(grid, lat, lon)
    echo = observed & (dbz > no_echo_dbz)
    mean, have = _mean_dbz(blocks, block, dbz, echo, observed & ~echo, min_fraction, size, min_dbz)
    height = 1000.0 * np.asarray(heights_km, dtype=np.float64)[:, None]
    c = blocks.edge + blocks.cells * np.arange(max(blocks.ny, blocks.nx)) + (blocks.cells - 1) // 2
    ground = grid.terrain_m[np.ix_(c[:blocks.ny], c[:blocks.nx])].ravel()
    have &= height > ground
    reports = _columns(blocks, date, height, have, rf=mean, rf_error=np.float64(error_dbz))
    return [_reflectivity_only("MRMS", grid, date, reports)] if reports else []


def read_mosaic(root, valid_time: str, bbox: str, *, window_seconds: int = 240, offline: bool = False,
                binary=None) -> dict:
    """The 33 levels nearest ``valid_time`` from NOAA's public archive, cached under ``root``.

    Returns ``dbz``, ``observed`` (``(33, nlat, nlon)``), ``lat``, ``lon`` and ``frames`` (each level's archive
    object and time).  Fetch and decode are ``rw_mrms``'s (:mod:`woof.obs.mrms_fetch`); levels from different
    volumes are refused.
    """
    from woof.obs.mrms_fetch import MrmsArchiveUnavailable, MrmsCompositeCache
    from woof.obs.obspack import read_geo_pack, read_grid_pack

    dbz, observed, frames, geometry = [], [], [], None
    for km in MRMS_LEVELS_KM:
        product = f"MergedReflectivityQC_{km:05.2f}"
        cache = MrmsCompositeCache(Path(root) / product, bbox=bbox, window_seconds=window_seconds, product=product,
                                   offline=offline, binary=binary)
        try:
            frame = cache.ensure(valid_time)
        except MrmsArchiveUnavailable as exc:
            if "no decoded quantity metadata" in str(exc):
                raise ValueError(f"this rw_mrms is older than the 3-D mosaic products ({product}): rebuild it from "
                                 "tools/rustwx (cargo build --release -p rw-obs --bin rw_mrms)") from exc
            raise
        pack = read_grid_pack(frame.pack_path)
        lat, lon = read_geo_pack(cache.geometry_path)
        if geometry is None:
            geometry = lat, lon
        elif not (np.array_equal(lat, geometry[0]) and np.array_equal(lon, geometry[1])):
            raise ValueError(f"{product}: its cells are not the other levels'")
        dbz.append(np.asarray(pack.array("values"), dtype=np.float32))
        observed.append(np.asarray(pack.array("valid"), dtype=bool))
        frames.append(frame.record())
    times = [np.datetime64(f["valid_time"]) for f in frames]
    if max(times) - min(times) > np.timedelta64(60, "s"):
        raise ValueError(f"the levels nearest {valid_time} span {max(times) - min(times)}: not one mosaic")
    return {"dbz": np.stack(dbz), "observed": np.stack(observed), "lat": geometry[0], "lon": geometry[1],
            "frames": frames}
