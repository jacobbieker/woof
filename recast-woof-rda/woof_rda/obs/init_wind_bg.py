"""The dealiasing first guess from the run's own hex init (fork; "RDA anywhere" item A9).

Upstream's observation builder unfolds Doppler velocities against a 3-D HRRR wind field (``try_build_hrrr_wind_bg``)
and, where HRRR is missing, against a VAD profile fitted to the volumes themselves (``fit_vad_background``).  HRRR
covers the contiguous United States only, so at the WSR-88Ds outside it (Alaska, Hawaii, Puerto Rico, Guam, Korea,
Okinawa) the builder would always fall back to the single-column VAD.  ``woof rda build-obs --mesh-receipt R``
instead takes the winds of the init the run itself starts from (the mesh receipt's ``init_nc``, written by
``woof hex regional --source gfs|ifs|...``): its cell winds are put on a 0.10 degree latitude/longitude grid over the
box plus 1.5 degrees (HRRR's layout) at fixed heights above sea level, and the builder uses that grid exactly as it
uses HRRR's.  The VAD stays the fallback when no init is given.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import netCDF4 as nc
import numpy as np

from .radar_3d_obs_builder import WindBackground3D

#: Heights (m above sea level) of the first-guess grid: every 250 m from 0 to 16 km.
Z_LEVELS_M = np.arange(0.0, 16000.0 + 1.0, 250.0, dtype=np.float32)
#: Grid step and margin around the box (degrees), as the HRRR first guess.
GRID_STEP_DEG = 0.10
GRID_PAD_DEG = 1.5
#: The farthest a column inside the box may lie from its nearest cell (degrees of arc) before the init is said not
#: to cover the box (the hex regional meshes' coarsest cells are 12-15 km across).
MAX_COVER_ARC_DEG = 0.25


def reconstruct_cell_uv_np(ds: nc.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Zonal and meridional wind at the cell centres of an MPAS file (``uReconstructZonal``/``Meridional`` when
    present, else reconstructed from the edge normal winds with ``coeffs_reconstruct``)."""
    if "uReconstructZonal" in ds.variables and "uReconstructMeridional" in ds.variables:
        return (
            np.asarray(ds["uReconstructZonal"][0], dtype=np.float32),
            np.asarray(ds["uReconstructMeridional"][0], dtype=np.float32),
        )
    u = np.asarray(ds["u"][0], dtype=np.float64)
    eoc = np.asarray(ds["edgesOnCell"][:], dtype=np.int64) - 1
    neoc = np.asarray(ds["nEdgesOnCell"][:], dtype=np.int64)
    cr = np.asarray(ds["coeffs_reconstruct"][:], dtype=np.float64)
    lat = np.asarray(ds["latCell"][:], dtype=np.float64)
    lon = np.asarray(ds["lonCell"][:], dtype=np.float64)
    nc_n, nz = lat.shape[0], u.shape[1]
    ux = np.zeros((nc_n, nz), dtype=np.float64)
    uy = np.zeros((nc_n, nz), dtype=np.float64)
    uz = np.zeros((nc_n, nz), dtype=np.float64)
    for j in range(eoc.shape[1]):
        m = (j < neoc) & (eoc[:, j] >= 0)
        ei = np.where(m, eoc[:, j], 0)
        ue = u[ei] * m[:, None]
        ux += cr[:, j, 0:1] * ue
        uy += cr[:, j, 1:2] * ue
        uz += cr[:, j, 2:3] * ue
    slat, clat = np.sin(lat)[:, None], np.cos(lat)[:, None]
    slon, clon = np.sin(lon)[:, None], np.cos(lon)[:, None]
    return (
        (-slon * ux + clon * uy).astype(np.float32),
        (-slat * clon * ux - slat * slon * uy + clat * uz).astype(np.float32),
    )


def _read_xtime(ds: nc.Dataset) -> str:
    if "xtime" not in ds.variables:
        return "unknown"
    raw = ds["xtime"][0]
    text = raw.tobytes().decode("ascii", "ignore") if hasattr(raw, "tobytes") else "".join(str(c) for c in raw)
    return text.split("\x00")[0].strip() or "unknown"


def wind_bg_from_init(init_nc: Path, bounds_wesn: Tuple[float, float, float, float],
                      z_levels_m: Sequence[float] = Z_LEVELS_M) -> WindBackground3D:
    """The first-guess wind grid of ``init_nc`` over ``bounds_wesn`` (W, E, S, N with W < E; module docstring).

    Each grid column takes the nearest cell (great-circle, on unit vectors) and interpolates its winds linearly in
    height between the cell's layer midpoints (held constant below the lowest and above the highest).  Raises
    ValueError when a column inside the box lies more than :data:`MAX_COVER_ARC_DEG` from every cell (the init's
    mesh does not cover the box); the margin around it takes the nearest cell whatever the distance."""
    from scipy.spatial import cKDTree

    from ..engines.fourdvar.global_vr_support import latlon_to_unit_xyz

    west, east, south, north = (float(v) for v in bounds_wesn)
    if not (west < east and south < north):
        raise ValueError(f"wind_bg_from_init: bounds {bounds_wesn} need W < E and S < N")
    with nc.Dataset(str(init_nc), "r") as ds:
        u3, v3 = reconstruct_cell_uv_np(ds)
        lat_c = np.degrees(np.asarray(ds["latCell"][:], dtype=np.float64))
        lon_c = np.degrees(np.asarray(ds["lonCell"][:], dtype=np.float64))
        zgrid = np.asarray(ds["zgrid"][:], dtype=np.float64)
        xtime = _read_xtime(ds)
    z_mid = 0.5 * (zgrid[:, :-1] + zgrid[:, 1:])
    reg_lats = np.arange(south - GRID_PAD_DEG, north + GRID_PAD_DEG + 0.01, GRID_STEP_DEG, dtype=np.float32)
    reg_lons = np.arange(west - GRID_PAD_DEG, east + GRID_PAD_DEG + 0.01, GRID_STEP_DEG, dtype=np.float32)
    gla, glo = np.meshgrid(reg_lats.astype(np.float64), reg_lons.astype(np.float64), indexing="ij")
    tree = cKDTree(latlon_to_unit_xyz(lat_c, lon_c).reshape(-1, 3))
    chord, nn = tree.query(latlon_to_unit_xyz(gla.ravel(), glo.ravel()).reshape(-1, 3))
    arc = np.degrees(2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0)))
    in_box = ((gla.ravel() >= south) & (gla.ravel() <= north) & (glo.ravel() >= west) & (glo.ravel() <= east))
    if np.any(in_box) and float(arc[in_box].max()) > MAX_COVER_ARC_DEG:
        raise ValueError(f"the init {Path(init_nc).name} does not cover the box {bounds_wesn}: a column lies "
                         f"{float(arc[in_box].max()):.2f} degrees from its nearest cell")
    zl = np.asarray(z_levels_m, dtype=np.float64)
    cells, inverse = np.unique(nn, return_inverse=True)
    zc = z_mid[cells]                                   # (n_cells, nz), increasing upward
    uc, vc = u3[cells].astype(np.float64), v3[cells].astype(np.float64)
    nz = zc.shape[1]
    rows = np.arange(cells.size)
    u_cell = np.empty((zl.size, cells.size), dtype=np.float64)
    v_cell = np.empty((zl.size, cells.size), dtype=np.float64)
    for k, z in enumerate(zl):
        hi = np.clip(np.sum(zc < z, axis=1), 1, nz - 1)
        lo = hi - 1
        w = np.clip((z - zc[rows, lo]) / np.maximum(zc[rows, hi] - zc[rows, lo], 1e-6), 0.0, 1.0)
        u_cell[k] = uc[rows, lo] * (1.0 - w) + uc[rows, hi] * w
        v_cell[k] = vc[rows, lo] * (1.0 - w) + vc[rows, hi] * w
    shape = (zl.size, reg_lats.size, reg_lons.size)
    return WindBackground3D(z_levels_m=zl.astype(np.float32), lats=reg_lats, lons=reg_lons,
                            u_grid=u_cell[:, inverse].astype(np.float32).reshape(shape),
                            v_grid=v_cell[:, inverse].astype(np.float32).reshape(shape),
                            source=f"hex_init_{xtime}_3D")


def build_init_wind_bg(init_nc: Path, bounds_wesn: Tuple[float, float, float, float], raw_dir: Path) -> Path:
    """:func:`wind_bg_from_init` saved where the builder's workers read a first guess (an npz under ``raw_dir``)."""
    bg = wind_bg_from_init(init_nc, bounds_wesn)
    path = Path(raw_dir) / f"{bg.source}_wind_bg_3d.npz".replace(":", "").replace(" ", "_")
    bg.save_npz(path)
    return path
