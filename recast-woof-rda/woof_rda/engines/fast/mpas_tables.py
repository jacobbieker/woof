#!/usr/bin/env python3
"""Host (NumPy) tables of the fast engine's MPAS geometry and regional synoptic block.

No CuPy: these run on a machine without it. ``MpasGpuGeometry.from_mpas_nc`` and
``SynopticCoarseB`` upload exactly these arrays."""
from __future__ import annotations

import math

import numpy as np

#: MpasGpuGeometry's array fields; the others are scalars or already host arrays.
DEVICE_FIELDS = (
    "cellsOnCell",
    "nEdgesOnCell",
    "invSqrtDeg",
    "areaCell",
    "bdyWeight",
    "edgeFluxCos",
    "edgeFluxSin",
    "edgeCosArea",
    "edgeSinArea",
    "fCoriolis",
    "dz",
    "invDz",
    "z_frac",
    "z_mid",
    "z_agl",
)


REACH_CELL_KM = 3.0          # the recipes' passes are counted on cells of this width


def fine_cell_km(area_m2, total=None) -> float:
    """Width (km, between the middles of neighbours) of a mesh's fine cells: a tenth of the cells are narrower. Read from
    counts in steps of 10 m, so that a mesh split over cards (``total`` sums an array over them) gives the same number, and
    rounded to 250 m: the 3 km mesh of 35,879 cells measures 3.02, the 1.5 km mesh of 129,565 cells 1.50. 5 km stands for all
    coarser meshes."""
    area = np.asarray(area_m2.get() if hasattr(area_m2, "get") else area_m2, dtype=np.float64)
    width = np.sqrt(area * 2.0 / np.sqrt(3.0)) / 1000.0
    n = np.bincount(np.minimum((width * 100.0).astype(np.int64), 500), minlength=501).astype(np.float64)
    n = np.cumsum(np.asarray(total(n)) if total is not None else n)
    return max(0.25, round((np.searchsorted(n, 0.1 * n[-1]) + 0.5) / 100.0 / 0.25) * 0.25)


def passes_for_cells(scales, cell_km: float):
    """The recipe's (weight, passes along, passes up) with the passes along that reach as far in km on finer cells. A pass
    moves a value by about one cell, so reach grows with the root of the passes: on 2.25 km cells the recipe's numbers
    covered 56 % of the area they cover on 3 km cells. Meshes of 3 km and coarser keep the recipe's own numbers."""
    f = (REACH_CELL_KM / float(cell_km)) ** 2
    if f <= 1.0:
        return scales
    return tuple((w, int(round(kh * f)), kv) for w, kh, kv in scales)


def mpas_geometry_tables(init_nc_path: str) -> dict:
    """Every field of ``MpasGpuGeometry`` as NumPy arrays and ints, by field name."""
    import netCDF4 as nc
    with nc.Dataset(init_nc_path, "r") as ds:
        nCells = int(len(ds.dimensions["nCells"]))
        nVert = int(len(ds.dimensions["nVertLevels"]))
        coc = np.asarray(ds["cellsOnCell"][:], dtype=np.int32) - 1
        eoc = np.asarray(ds["edgesOnCell"][:], dtype=np.int32) - 1
        neoc = np.asarray(ds["nEdgesOnCell"][:], dtype=np.int32)
        coe = np.asarray(ds["cellsOnEdge"][:], dtype=np.int32) - 1
        dv = np.asarray(ds["dvEdge"][:], dtype=np.float64)
        ang = np.asarray(ds["angleEdge"][:], dtype=np.float64)
        area = np.asarray(ds["areaCell"][:], dtype=np.float64)
        lat = np.asarray(ds["latCell"][:], dtype=np.float64)
        lon = np.asarray(ds["lonCell"][:], dtype=np.float64)
        zgrid = np.asarray(ds["zgrid"][:], dtype=np.float64)
        if zgrid.ndim == 3:
            zgrid = zgrid[0]
        bdy = np.asarray(ds["bdyMaskCell"][:], dtype=np.int32) if "bdyMaskCell" in ds.variables else np.zeros(nCells, dtype=np.int32)
        land = np.asarray(ds["landmask"][:]).reshape(-1).astype(np.int8) if "landmask" in ds.variables else None

    lat_deg = np.degrees(lat) if np.max(np.abs(lat)) <= 3.2 else lat
    lon_deg = np.degrees(lon) if np.max(np.abs(lon)) <= 6.5 else lon
    lon_deg = np.where(lon_deg > 180.0, lon_deg - 360.0, lon_deg)
    lat_rad = np.radians(lat_deg)
    f_cor = (2.0 * 7.292115e-5 * np.sin(lat_rad)).astype(np.float32)

    maxEdges = int(coc.shape[1])
    valid = np.zeros_like(coc, dtype=bool)
    for j in range(maxEdges):
        valid[:, j] = (j < neoc) & (coc[:, j] >= 0) & (coc[:, j] < nCells) & (eoc[:, j] >= 0)
    coc_clean = np.where(valid, coc, -1).astype(np.int32)

    # Both the symmetric filter and the two reverse gathers require
    # exactly one opposite slot for each live directed edge.
    for j in range(maxEdges):
        rows = np.flatnonzero(valid[:, j])
        peers = coc_clean[rows, j]
        if np.any(np.sum(coc_clean[peers] == rows[:, None], axis=1) != 1):
            raise ValueError("Expected one reciprocal cellsOnCell entry per interior edge")

    has_open = np.any((np.arange(maxEdges)[None, :] < neoc[:, None]) & (~valid), axis=1)
    bdy_w = np.where(bdy == 0, 1.0, np.clip((5.0 - bdy) / 5.0, 0.0, 1.0)).astype(np.float32)
    bdy_w = np.where(has_open | (bdy >= 5), 0.0, bdy_w).astype(np.float32)

    deg = np.zeros(nCells, dtype=np.float64)
    for j in range(maxEdges):
        m = valid[:, j]
        nb = np.where(m, coc_clean[:, j], 0)
        deg += np.where(m & (bdy_w[nb] > 0.0), 1.0, 0.0)
    inv_sqrt_deg = (1.0 / np.sqrt(np.maximum(1.0, deg))).astype(np.float32)

    flux_cos = np.zeros((nCells, maxEdges), dtype=np.float32)
    flux_sin = np.zeros((nCells, maxEdges), dtype=np.float32)
    cell_idx = np.arange(nCells, dtype=np.int32)
    for j in range(maxEdges):
        m = valid[:, j]
        ei = np.where(m, eoc[:, j], 0)
        sgn = np.where(coe[ei, 0] == cell_idx, 1.0, -1.0)
        fac = np.where(m, sgn * dv[ei] * 0.5 / np.maximum(1.0, area), 0.0)
        flux_cos[:, j] = (fac * np.cos(ang[ei])).astype(np.float32)
        flux_sin[:, j] = (fac * np.sin(ang[ei])).astype(np.float32)

    dz = np.maximum(10.0, zgrid[:, 1:] - zgrid[:, :-1]).astype(np.float32)
    # CFL-safe vertical advection spacing (lowest hrrrv5 levels have dz=17.9m; 450m keeps vertical CFL < 0.5 for dt=30s)
    dz_adv = np.maximum(450.0, dz).astype(np.float32)
    z_mid = (0.5 * (zgrid[:, 1:] + zgrid[:, :-1])).astype(np.float32)
    ter = zgrid[:, 0:1].astype(np.float32)
    z_agl = np.maximum(0.0, z_mid - ter).astype(np.float32)
    z_frac = ((z_mid - z_mid[:, 0:1]) / np.maximum(1.0, z_mid[:, -1:] - z_mid[:, 0:1])).astype(np.float32)
    return dict(
        nCells=nCells,
        nVert=nVert,
        maxEdges=maxEdges,
        cellsOnCell=coc_clean,
        nEdgesOnCell=neoc,
        invSqrtDeg=inv_sqrt_deg,
        areaCell=area.astype(np.float32),
        bdyWeight=bdy_w,
        edgeFluxCos=flux_cos,
        edgeFluxSin=flux_sin,
        edgeCosArea=(-flux_cos).astype(np.float32),
        edgeSinArea=(-flux_sin).astype(np.float32),
        fCoriolis=f_cor,
        dz=dz,
        invDz=(1.0 / dz_adv).astype(np.float32),
        z_frac=z_frac,
        z_mid=z_mid,
        z_agl=z_agl,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        z_mid_np=z_mid,
        z_agl_np=z_agl,
        land_np=land,
    )


def regional_synoptic_tables(geom, *, dx_km: float = 25.0, corr_km: float = 240.0) -> dict:
    """``SynopticCoarseB``'s coarse grid: its size, the three binary32 Gaussian
    matrices and the bilinear cell-to-grid reads. ``geom`` gives ``nVert``,
    ``lat_deg`` and ``lon_deg``."""
    nz = int(geom.nVert)
    lat_min = float(np.min(geom.lat_deg)) - 0.3
    lat_max = float(np.max(geom.lat_deg)) + 0.3
    lon_min = float(np.min(geom.lon_deg)) - 0.3
    lon_max = float(np.max(geom.lon_deg)) + 0.3
    dlat = dx_km / 111.32
    dlon = dx_km / (111.32 * math.cos(math.radians(float(np.mean(geom.lat_deg)))))
    ny = int(math.ceil((lat_max - lat_min) / dlat)) + 1
    nx = int(math.ceil((lon_max - lon_min) / dlon)) + 1

    def _gauss_mat(n: int, sigma_pts: float) -> np.ndarray:
        idx = np.arange(n, dtype=np.float64)
        d2 = (idx[:, None] - idx[None, :]) ** 2
        K = np.exp(-0.5 * d2 / max(1e-6, sigma_pts ** 2))
        # Symmetrically normalize: D^{-1/2} K D^{-1/2} is STRICTLY symmetric positive definite!
        row_sum = np.sqrt(np.sum(K, axis=1))
        S = K / (row_sum[:, None] * row_sum[None, :])
        # L1-normalize so a smooth synoptic increment v_syn=1 maps to ~1.0*sigma_syn (NOT 80x!)
        mean_l1 = float(np.mean(np.sum(S, axis=1)))
        return (S / max(1e-12, mean_l1)).astype(np.float32)

    sigma_h_pts = corr_km / dx_km / math.sqrt(2.0)  # B = B^{1/2} B^{1/2} has exact Gaussian length scale L = corr_km!
    sigma_v_pts = 4.5 / math.sqrt(2.0)            # ~4.5 model levels (~1.5-2.5 km vertical correlation)
    fy = (geom.lat_deg - lat_min) / dlat
    fx = (geom.lon_deg - lon_min) / dlon
    iy0 = np.clip(np.floor(fy).astype(np.int32), 0, ny - 2)
    ix0 = np.clip(np.floor(fx).astype(np.int32), 0, nx - 2)
    return dict(
        ny=ny,
        nx=nx,
        Gy=_gauss_mat(ny, sigma_h_pts),
        Gx=_gauss_mat(nx, sigma_h_pts),
        Gz=_gauss_mat(nz, sigma_v_pts),
        iy0=iy0,
        ix0=ix0,
        wy1=np.clip(fy - iy0, 0.0, 1.0).astype(np.float32),
        wx1=np.clip(fx - ix0, 0.0, 1.0).astype(np.float32),
    )
