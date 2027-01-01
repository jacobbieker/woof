"""The IFS subgrid-orography (SSO) fields from terrain: standard deviation, anisotropy, orientation, slope.

The IFS orographic drag (Lott and Miller 1997; OpenIFS ``GWDRAG``, :mod:`woof.core.ifs_gwd`) reads four
fields per grid box, defined by Baines and Palmer (1990) and the IFS Documentation (CY48R1, Part IV,
"Subgrid-scale orographic drag", the orography section) from high-resolution terrain ``h`` within the box:

* ``hstd`` (mu, m): the standard deviation of ``h`` about the box mean;
* from the gradient covariances over the box, ``K = (<h_x^2> + <h_y^2>) / 2``,
  ``L = (<h_x^2> - <h_y^2>) / 2`` and ``M = <h_x h_y>`` (``x`` east, ``y`` north, in metres):
  ``theta = atan2(M, L) / 2`` (rad, the principal axis's angle from east, in (-pi/2, pi/2]),
  ``gamma = sqrt((K - sqrt(L^2 + M^2)) / (K + sqrt(L^2 + M^2)))`` (anisotropy, 0 for a ridge, 1 isotropic),
  ``sig = sqrt(K + sqrt(L^2 + M^2))`` (the mean slope along the principal axis).

:func:`sso_from_samples` is that definition over any assignment of terrain samples to boxes;
:func:`latlon_gradients` gives ``h_x``, ``h_y`` on a regular latitude-longitude grid (centred
differences, one-sided at the edges); :func:`sso_for_boxes` reads WPS_GEOG's 30-arc-second terrain
(``topo_gmted2010_30s``) in a square box of side ``dx`` about each cell centre.  A box without terrain
(all water or missing) gets ``hstd = sig = 0`` (no drag: GWDRAG acts above 50 m), ``gamma = 1``,
``theta = 0``.  Flat boxes likewise (``K = 0``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: The IFS Earth radius (YOMCST RA, m).
RA = 6371229.0
TOPO_DATASET = "topo_gmted2010_30s"


def sso_from_samples(h, hx, hy, cell, ncell):
    """The four fields per box from samples ``h`` (m) and their gradients ``hx``, ``hy`` (east and north,
    m/m), each sample in box ``cell`` (0..ncell-1; negative: none).  NaN samples are left out."""
    h, hx, hy = (np.asarray(a, np.float64).ravel() for a in (h, hx, hy))
    cell = np.asarray(cell).ravel()
    ok = (cell >= 0) & np.isfinite(h) & np.isfinite(hx) & np.isfinite(hy)
    c, h, hx, hy = cell[ok].astype(np.int64), h[ok], hx[ok], hy[ok]
    n = np.bincount(c, minlength=ncell).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.bincount(c, h, ncell) / n
        var = np.bincount(c, (h - mean[c]) ** 2, ncell) / n
        xx = np.bincount(c, hx * hx, ncell) / n
        yy = np.bincount(c, hy * hy, ncell) / n
        xy = np.bincount(c, hx * hy, ncell) / n
    empty = n == 0
    var, xx, yy, xy = (np.where(empty, 0.0, a) for a in (var, xx, yy, xy))
    k = 0.5 * (xx + yy)
    l = 0.5 * (xx - yy)
    r = np.hypot(l, xy)
    flat = k <= 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = np.sqrt(np.clip((k - r) / (k + r), 0.0, 1.0))
    gamma = np.where(flat, 1.0, gamma)
    theta = np.where(flat, 0.0, 0.5 * np.arctan2(xy, l))
    # atan2 gives (-pi, pi], halved (-pi/2, pi/2]
    return {"hstd": np.sqrt(var), "gamma": gamma, "theta": theta, "sig": np.sqrt(k + r)}


def latlon_gradients(h, lat_deg, dlat_deg, dlon_deg):
    """``h_x`` (east) and ``h_y`` (north) in m/m of ``h`` (ny, nx) on a regular grid, rows at latitudes
    ``lat_deg`` (ny,) south to north or north to south, spacings in degrees (``dlat_deg`` signed as the
    rows run)."""
    h = np.asarray(h, np.float64)
    lat = np.deg2rad(np.asarray(lat_deg, np.float64))
    dy = RA * np.deg2rad(dlat_deg)
    dx = RA * np.deg2rad(dlon_deg) * np.cos(lat)[:, None]
    hy = np.gradient(h, axis=0) / dy
    hx = np.gradient(h, axis=1) / dx
    return hx, hy


def _dataset(geog):
    from woof.static.geog import GeogDataset
    path = Path(geog).expanduser()
    if (path / TOPO_DATASET / "index").is_file():
        path = path / TOPO_DATASET
    return GeogDataset(path)


def sso_for_boxes(geog, lat, lon, dx):
    """The four fields for cells centred at ``lat``, ``lon`` (degrees) with grid length ``dx`` (m, scalar
    or per cell), from the 30-arc-second terrain under ``geog`` (a WPS_GEOG root or the dataset
    directory itself).  Each box is the square of side ``dx`` about the centre, in latitude and
    longitude at the centre's latitude."""
    ds = _dataset(geog)
    lat = np.atleast_1d(np.asarray(lat, np.float64))
    lon = np.atleast_1d(np.asarray(lon, np.float64))
    dxs = np.broadcast_to(np.asarray(dx, np.float64), lat.shape)
    idx = ds.index
    out = {k: np.zeros(lat.size) for k in ("hstd", "gamma", "theta", "sig")}
    for i, (la, lo, d) in enumerate(zip(lat, lon, dxs)):
        half_lat = np.rad2deg(0.5 * d / RA)
        half_lon = half_lat / max(np.cos(np.deg2rad(la)), 1e-6)
        x0, y0 = ds.latlon_to_xy(la - half_lat, lo - half_lon)
        x1, y1 = ds.latlon_to_xy(la + half_lat, lo + half_lon)
        ya, yb = sorted((float(y0), float(y1)))
        xa, xb = float(x0), float(x1)
        # one sample of margin each side for the centred differences
        i0, i1 = int(np.floor(xa)) - 1, int(np.ceil(xb)) + 1
        j0, j1 = int(np.floor(ya)) - 1, int(np.ceil(yb)) + 1
        win = ds.read_window(i0, i1, j0, j1)
        h = win.values()
        ys = np.arange(win.y0, win.y1 + 1, dtype=np.float64)
        xs = np.arange(win.x0, win.x0 + h.shape[1], dtype=np.float64)
        rows_lat, _ = ds.xy_to_latlon(np.full(ys.shape, xs[0]), ys)
        hx, hy = latlon_gradients(h, rows_lat, idx.dy, idx.dx)
        inside = ((ys[:, None] >= ya) & (ys[:, None] <= yb) & (xs[None, :] >= xa) & (xs[None, :] <= xb))
        f = sso_from_samples(h[inside], hx[inside], hy[inside], np.zeros(int(inside.sum()), np.int64), 1)
        for k in out:
            out[k][i] = f[k][0]
    return out


def build_ifs_sso_fields(grid, geog_root) -> dict[str, np.ndarray]:
    """``IFS_HSTD``, ``IFS_GAMMA``, ``IFS_THETA`` and ``IFS_SIG`` (ny, nx) on a projected WRF grid's mass points:
    every 30-arc-second terrain sample is assigned to the grid box it falls in (the grid's own ``latlon_to_ij``),
    its east and north gradients from the 30" neighbours, and :func:`sso_from_samples` forms the four fields.
    Water and missing samples are left out.  A domain spanning more than 180 degrees of longitude is refused."""
    ds = _dataset(geog_root)
    lat, lon = grid.latlon_mass()
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    ny, nx = lat.shape
    # half a box of margin round the outer mass points
    pad_lat = np.rad2deg(float(grid.dx) / RA)
    lon_c = np.mod(lon - lon[ny // 2, nx // 2] + 180.0, 360.0) - 180.0 + lon[ny // 2, nx // 2]
    if float(lon_c.max() - lon_c.min()) > 180.0:
        raise ValueError("ifs_gwd: the IFS subgrid-orography statics are built for domains spanning at most 180 "
                         "degrees of longitude; this one spans more")
    pad_lon = pad_lat / max(float(np.cos(np.deg2rad(np.abs(lat).max()))), 1e-3)
    x0, y0 = ds.latlon_to_xy(lat.min() - pad_lat, lon_c.min() - pad_lon)
    x1, y1 = ds.latlon_to_xy(lat.max() + pad_lat, lon_c.max() + pad_lon)
    ya, yb = sorted((float(y0), float(y1)))
    i0, j0 = int(np.floor(float(x0))) - 1, int(np.floor(ya)) - 1
    ncols = int(round((float(lon_c.max() - lon_c.min()) + 2 * pad_lon) / ds.index.dx)) + 3
    win = ds.read_window(i0, i0 + ncols, j0, int(np.ceil(yb)) + 1)
    h = win.values()
    ys = np.arange(win.y0, win.y0 + h.shape[0], dtype=np.float64)
    xs = np.arange(win.x0, win.x0 + h.shape[1], dtype=np.float64)
    rows_lat, _ = ds.xy_to_latlon(np.full(ys.shape, xs[0]), ys)
    _, cols_lon = ds.xy_to_latlon(xs, np.full(xs.shape, ys[0]))
    hx, hy = latlon_gradients(h, rows_lat, ds.index.dy, ds.index.dx)
    glat = np.broadcast_to(rows_lat[:, None], h.shape)
    glon = np.broadcast_to(cols_lon[None, :], h.shape)
    gi, gj = grid.latlon_to_ij(glat.ravel(), glon.ravel())
    ci = np.rint(np.asarray(gi, np.float64)).astype(np.int64) - 1
    cj = np.rint(np.asarray(gj, np.float64)).astype(np.int64) - 1
    inside = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
    cell = np.where(inside, cj * nx + ci, -1)
    f = sso_from_samples(h, hx, hy, cell, ny * nx)
    return {"IFS_HSTD": f["hstd"].reshape(ny, nx), "IFS_GAMMA": f["gamma"].reshape(ny, nx),
            "IFS_THETA": f["theta"].reshape(ny, nx), "IFS_SIG": f["sig"].reshape(ny, nx)}
