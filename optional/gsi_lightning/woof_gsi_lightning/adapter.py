# WOOF-OPTIN: gsi_lightning
# Copyright: calls a port of NOAA-EMC/GSI src/GSD/gsdcloud (LGPL-3.0); see ../LICENSE and ../NOTICE.md.
"""WOOF lightning counts -> GSI's lightning input -> a reflectivity proxy.

GSI's input, as its driver passes it
------------------------------------
On the regional RAP/HRRR/RRFS analyses (``i_gsdcldanal_type`` 1, 3, 6, 7)
``read_obs`` reads lightning with ``read_lightning_grid``: reports already
gridded onto the ANALYSIS GRID by the preprocessor (rrfs_utl
``lightning.fd/process_Lightning.f90``), one per cell with at least one
stroke, ``XOB``/``YOB`` the cell's 1-based indices / 10 and the value the
count.  The preprocessor counts NLDN cloud-to-ground STROKES whose time is
within ``(trange_start, trange_end)`` minutes of the analysis time (its
namelist: -10 to +10, a 20-minute window centred on the analysis), assigns
each stroke to the nearest mass point (``int(XC + 0.5)``) and caps a cell
at 1000.  ``read_Lightning2cld`` puts each report on the halo'd subdomain
array, ``gsdcloudanalysis`` then calls ``convert_lghtn2ref`` on
``ref_mos_3d_tten`` -- the reflectivity the radar tendency is built from --
after ``build_missing_REFcone`` (cone-of-silence fill and the no-coverage
boundary layer) has run on the radar part, and before ``radar_ref2tten``.
``ref_mos_3d_tten`` starts as no coverage (``miss_obs_real = -99999``)
everywhere; without radar it stays that, except where the proxy writes.

So the proxy is a stroke count per model cell over a 20-minute window,
mapped through a 30-entry table (season fixed to summer) to a column
maximum of 30.1-43.7 dBZ, and spread over 750 m to 12 km above the ground
with one of three tabulated shapes.  Columns with no lightning are untouched:
no coverage, never "observed no echo" (no lightning is not evidence of no
echo), and so are a lit column's levels below 750 m and from 12 km up.

The adapter's assumptions (stated in every window receipt)
---------------------------------------------------------
* ``counts`` are flashes per MODEL mass cell, one cell per flash (WOOF's
  :func:`woof.obs.lightning.grid_flashes` with ``aggregate = 1``).  An
  aggregated count would read a block's flashes as one cell's.
* MTG LI (and GLM) count total-lightning FLASHES; NLDN, which built the
  table, counted cloud-to-ground STROKES.  The two are not the same unit
  (a CG flash has several strokes; IC flashes have none in NLDN's CG
  count) and detection efficiencies differ.  ``scale`` (default 1.0, no
  change) multiplies the count before the table; nothing calibrates it.
* The table was tuned on 13 km RAP cells (Hu 2008); on a 3 km or 1 km grid
  each cell sees fewer strokes, so the same storm maps to a lower maximum.
  GSI applies it unchanged on HRRR's 3 km grid, and so does this adapter.
* ``h_bk`` is the mid-layer height above the ground from the model's
  interface heights, ``0.5 (z_w[k] + z_w[k+1]) - z_w[0]``, rounded to
  binary32.  GSI computes it hypsometrically from the background's
  pressure, temperature and humidity (``BackgroundCld``); both are the
  layer-centre geopotential height above the terrain.
* The window is GSI's 20 minutes centred on the window end by default;
  :mod:`woof_gsi_lightning.windows` takes other bounds (a real-time cycle
  has no flashes after the window end).
* GSI hard-wires ``season = 1``; ``season = 2`` (the winter table and
  profiles, 500 m to 7 km) is available and is not GSI's product.
"""

from __future__ import annotations

import numpy as np

from .convert import MISS_OBS_REAL, convert_lghtn2ref, read_lightning2cld

__all__ = ["PREPROCESSOR_CAP", "height_agl_from_z_w", "lightning_reports",
           "proxy_reflectivity", "proxy_from_lightning_grid"]

#: ``process_Lightning.f90``: a cell's count is capped at 1000 before it is
#: written (it never matters: the table saturates at 30).
PREPROCESSOR_CAP = 1000.0


def height_agl_from_z_w(z_w) -> np.ndarray:
    """Mid-layer height above the ground, float32 ``(nz, ny, nx)``, from
    interface heights ``z_w`` ``(nz + 1, ny, nx)`` (MSL, ``z_w[0]`` the
    surface; :class:`woof.obs.target_grid.TargetGrid`'s ``z_w``)."""
    z_w = np.asarray(z_w, dtype=np.float64)
    return (0.5 * (z_w[1:] + z_w[:-1]) - z_w[0][None]).astype(np.float32)


def lightning_reports(counts, *, scale: float = 1.0) -> np.ndarray:
    """GSI's ``light_in`` rows ``(x, y, value)`` for a ``(ny, nx)`` count
    field: one report per cell with a positive count, ``x``/``y`` the
    1-based cell indices, the value capped at :data:`PREPROCESSOR_CAP`
    (the preprocessor's output, ``read_lightning_grid``'s input)."""
    counts = np.asarray(counts, dtype=np.float64) * float(scale)
    if counts.ndim != 2:
        raise ValueError("counts are (ny, nx)")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("counts must be finite and non-negative")
    jj, ii = np.nonzero(counts > 0)
    values = np.minimum(counts[jj, ii], PREPROCESSOR_CAP)
    return np.stack([ii + 1.0, jj + 1.0, values], axis=1)


def proxy_reflectivity(counts, height_agl_m, *, scale: float = 1.0,
                       season: int = 1, radar=None) -> tuple[np.ndarray, dict]:
    """``(ref, receipt)``: GSI's lightning reflectivity on model levels.

    ``counts`` ``(ny, nx)`` flashes per cell; ``height_agl_m`` ``(nz, ny,
    nx)`` mid-layer heights above the ground.  ``radar`` (optional, ``(nz,
    ny, nx)`` in NOAA's convention, ALREADY through the cone fill) is what
    the proxy is merged into with ``max``; absent, it is no coverage
    everywhere, GSI's no-radar case.  ``ref`` is float32 ``(nz, ny, nx)``:
    proxy dBZ where defined, the radar value or -99999 elsewhere.

    The arrays go through GSI's own path: the reports are placed by
    :func:`read_lightning2cld` on a one-point-halo array (one PE,
    ``istart = jstart = 1``), :func:`convert_lghtn2ref` runs on the halo'd
    arrays, and the halo is cut off.  The result is rounded to binary32
    (the window file's type); rounding is monotonic, so this equals GSI's
    binary64 ``max`` rounded.
    """
    counts = np.asarray(counts)
    height = np.asarray(height_agl_m, dtype=np.float32)
    if height.ndim != 3 or height.shape[1:] != counts.shape:
        raise ValueError(f"heights {height.shape} are not (nz,) + counts {counts.shape}")
    nz, ny, nx = height.shape
    reports = lightning_reports(counts, scale=scale)
    nlon, nlat = nx + 2, ny + 2
    lightning = read_lightning2cld(reports, nlon, nlat)
    # h_bk (nlon, nlat, nsig) with a halo: the routine never reads the ring,
    # filled from the edge so it holds heights.
    hbk = np.ascontiguousarray(np.pad(height.transpose(2, 1, 0), ((1, 1), (1, 1), (0, 0)),
                                      mode="edge"))
    ref = np.full((nlon, nlat, nz), MISS_OBS_REAL, dtype=np.float64)
    if radar is not None:
        radar = np.asarray(radar, dtype=np.float32)
        if radar.shape != height.shape:
            raise ValueError(f"radar {radar.shape} is not {height.shape}")
        ref[1:-1, 1:-1, :] = radar.transpose(2, 1, 0).astype(np.float64)
    convert_lghtn2ref(ref, lightning, hbk, season=season)
    out = np.ascontiguousarray(ref[1:-1, 1:-1, :].transpose(2, 1, 0)).astype(np.float32)
    # the converter reads the binary32 grid widened to binary64, so count what it counts
    lit = int((lightning[1:-1, 1:-1].astype(np.float64) > 0.1).sum())
    receipt = {
        "lit_cells": lit,
        "reports": int(reports.shape[0]),
        "max_count": float(reports[:, 2].max()) if reports.size else 0.0,
        "proxy_points": int(np.count_nonzero(
            out > (np.float32(MISS_OBS_REAL) if radar is None else radar))),
        "max_dbz": float(out.max(initial=MISS_OBS_REAL)),
        "season": int(season),
        "scale": float(scale),
        "merged_into_radar": radar is not None,
    }
    return out, receipt


def proxy_from_lightning_grid(grid, height_agl_m, **kwargs):
    """:func:`proxy_reflectivity` from a :class:`woof.obs.lightning.LightningGrid`.

    Reads its raw per-cell ``count``, never ``rate``: the rate is
    block-aggregated (``--aggregate``) and rescaled to Fierro's units, and
    GSI's table reads strokes per analysis cell."""
    return proxy_reflectivity(grid.count, height_agl_m, **kwargs)
