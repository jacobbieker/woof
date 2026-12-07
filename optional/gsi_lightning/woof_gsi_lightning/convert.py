# WOOF-OPTIN: gsi_lightning
# Copyright: a port of NOAA-EMC/GSI src/GSD/gsdcloud (LGPL-3.0); see ../LICENSE and ../NOTICE.md.
"""``convert_lghtn2ref`` and ``read_Lightning2cld``, ported statement by statement.

Source: NOAA-EMC/GSI at ``f5be29ce1ac3a1c89f88f4e67f4153e2092c982b``,
``src/GSD/gsdcloud/convert_lghtn2ref.f90`` (Ming Hu, GSD/AMB, 2008) and
``src/GSD/gsdcloud/read_Lightning_cld.f90``, under LGPL-3.0.  Graded bitwise
against those files compiled unchanged with gfortran ``-O0
-ffp-contract=off`` (``oracle/convert``).

Arrays keep GSI's index order, ``(nlon, nlat[, nsig])`` as numpy
``[i, j, k]`` with 0-based indices for Fortran's 1-based ones, so each loop
below reads against its Fortran line.  GSI's arrays carry a one-point halo
(``lon2 = nlon + 2``): the routine loops over ``2 .. nlon-1`` and
``2 .. nlat-1`` and never touches the outer ring.

Precision, as gfortran compiles the Fortran:

* ``r_kind`` is binary64 and ``r_single`` binary32 (``gsd_kinds``);
* the two seasonal tables, the four-by-two profile tables and ``newlvlAll``
  are ``DATA`` with DEFAULT-real (binary32) literals stored into binary64
  arrays, so every entry is the binary32 value widened (``32.81`` is
  ``32.8100013732910156``);
* ``newlvlAll`` is then multiplied by ``1000.0_r_kind`` in place;
* ``lightning`` and ``h_bk`` are binary32, widened where they meet binary64.

Two properties of the Fortran that the port keeps and states:

* ``season = 1`` (summer) is hard-wired.  The winter branch is unreachable
  in GSI; :func:`convert_lghtn2ref` takes ``season`` so the winter tables
  can be graded against the routine with that one assignment changed, and
  defaults to GSI's 1.
* ``newlvlAll`` has the SAVE attribute (it is initialised by DATA) and is
  scaled by 1000 on every call, so a second call in one process reads
  levels 1000 times higher and adds nothing.  GSI calls it once per
  analysis.  This port computes the first call's levels on every call; the
  oracle runs each case in its own process.

The loop order is kept where it decides a value (``ilvl``: the last
matching ``k`` wins; the intervals are disjoint, so there is one) and is
vectorised elsewhere: every numpy operation here is the one IEEE binary64
operation the Fortran statement performs, with no fused multiply-add.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "MISS_OBS_REAL", "NEWLVL_KM", "REFPROFILE_SUMMER", "REFPROFILE_WINTER",
    "TABLE_SUMMER", "TABLE_WINTER", "convert_lghtn2ref", "newlvl_all",
    "read_lightning2cld",
]

#: ``gsdcloudanalysis.F90:205``: the no-coverage fill of ``ref_mos_3d``.
MISS_OBS_REAL = -99999.0


def _f32(values):
    """DATA of default-real literals into a real(r_kind) array."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


#: ``table_lghtn2ref_winter`` (``:58-61``): maximum reflectivity, dBZ, for
#: 1 .. 30 strokes in a grid cell.
TABLE_WINTER = _f32([
    32.81, 33.98, 34.93, 36.26, 36.72, 37.07, 37.93, 38.79, 39.65, 40.10,
    40.42, 41.42, 41.90, 42.04, 42.19, 42.45, 42.90, 43.20, 43.50, 43.80,
    44.10, 44.66, 44.84, 45.56, 45.64, 45.80, 45.95, 46.11, 46.32, 46.50])

#: ``table_lghtn2ref_summer`` (``:65-68``).
TABLE_SUMMER = _f32([
    30.13, 31.61, 32.78, 33.86, 34.68, 35.34, 36.13, 36.15, 37.02, 37.04,
    37.74, 38.00, 38.56, 38.85, 39.10, 39.37, 39.78, 39.98, 40.64, 41.33,
    41.50, 41.65, 41.85, 42.08, 42.77, 43.03, 43.26, 43.53, 43.74, 43.73])

#: ``newlvlAll`` as written (``:73-75``), km.
NEWLVL_KM = (0.2, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75,
             3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5,
             9, 10, 11, 12, 13, 14, 15, 16)
MAXLVL = 31

#: ``refprofile_winter(:, 1..4)`` (``:81-108``): the profile shape, a
#: fraction of the column maximum, for maxima 30-35, 35-40, 40-45, 45-50 dBZ.
REFPROFILE_WINTER = _f32([
    [0.966, 0.958, 0.977, 0.989, 0.998, 1.000, 0.997, 0.992, 0.981, 0.962,
     0.933, 0.898, 0.826, 0.752, 0.687, 0.626, 0.578, 0.547, 0.522, 0.526,
     0.519, 0.501, 0.482, 0.464, 0.437, 0.430, 0.454, 0.539, 0.662, 0.742,
     0.793],
    [0.947, 0.953, 0.980, 0.994, 1.000, 0.996, 0.987, 0.974, 0.956, 0.928,
     0.891, 0.848, 0.761, 0.679, 0.613, 0.559, 0.522, 0.491, 0.473, 0.462,
     0.451, 0.433, 0.415, 0.403, 0.382, 0.380, 0.406, 0.482, 0.603, 0.707,
     0.723],
    [0.937, 0.955, 0.986, 1.000, 0.997, 0.995, 0.988, 0.978, 0.957, 0.920,
     0.871, 0.824, 0.735, 0.654, 0.584, 0.518, 0.465, 0.442, 0.435, 0.412,
     0.398, 0.385, 0.376, 0.360, 0.340, 0.350, 0.377, 0.446, 0.551, 0.625,
     0.656],
    [0.900, 0.949, 0.982, 0.995, 1.000, 0.998, 0.983, 0.954, 0.914, 0.874,
     0.834, 0.793, 0.721, 0.664, 0.612, 0.565, 0.530, 0.496, 0.460, 0.431,
     0.402, 0.383, 0.370, 0.354, 0.335, 0.321, 0.347, 0.342, 0.441, 0.510,
     0.548]]).T   # (maxlvl, 4), Fortran's refprofile_winter(k, mref)

#: ``refprofile_summer(:, 1..4)`` (``:112-139``).
REFPROFILE_SUMMER = _f32([
    [0.870, 0.885, 0.914, 0.931, 0.943, 0.954, 0.967, 0.975, 0.982, 0.989,
     0.995, 1.000, 0.998, 0.973, 0.918, 0.850, 0.791, 0.735, 0.690, 0.657,
     0.625, 0.596, 0.569, 0.544, 0.510, 0.479, 0.461, 0.460, 0.477, 0.522,
     0.570],
    [0.871, 0.895, 0.924, 0.948, 0.961, 0.971, 0.978, 0.983, 0.988, 0.992,
     0.997, 1.000, 0.995, 0.966, 0.913, 0.848, 0.781, 0.719, 0.660, 0.611,
     0.576, 0.542, 0.523, 0.513, 0.481, 0.448, 0.416, 0.402, 0.417, 0.448,
     0.491],
    [0.875, 0.895, 0.914, 0.936, 0.942, 0.951, 0.964, 0.979, 0.990, 0.998,
     1.000, 0.992, 0.961, 0.905, 0.834, 0.772, 0.722, 0.666, 0.618, 0.579,
     0.545, 0.518, 0.509, 0.483, 0.419, 0.398, 0.392, 0.403, 0.423, 0.480,
     0.440],
    [0.926, 0.920, 0.948, 0.975, 0.988, 0.989, 0.995, 0.997, 1.000, 1.000,
     0.997, 0.991, 0.970, 0.939, 0.887, 0.833, 0.788, 0.741, 0.694, 0.655,
     0.611, 0.571, 0.551, 0.537, 0.507, 0.470, 0.432, 0.410, 0.420, 0.405,
     0.410]]).T


def newlvl_all() -> np.ndarray:
    """``newlvlAll`` after the first call's ``DO k: newlvlAll(k) *
    1000.0_r_kind`` (``:166-168``), metres, binary64."""
    return _f32(NEWLVL_KM) * np.float64(1000.0)


def convert_lghtn2ref(ref_mos_3d, lightning, h_bk, *, season: int = 1):
    """``convert_lghtn2ref(mype, nlon, nlat, nsig, ref_mos_3d, lightning, h_bk)``.

    ``ref_mos_3d``
        float64 ``(nlon, nlat, nsig)``, modified in place and returned:
        ``max(ref, proxy)`` where the proxy is defined.
    ``lightning``
        float32 ``(nlon, nlat)``: strokes in each analysis grid cell
        (``read_Lightning2cld``'s output; -9999 where no report).
    ``h_bk``
        float32 ``(nlon, nlat, nsig)``: mid-layer height above the ground, m
        (``BackgroundCld``'s ``hbk``).
    ``season``
        1 summer (GSI's hard-wired value), 2 winter.

    A cell counts when ``lightning > 0.1``; ``min(30, int(lightning))``
    strokes (at least 1) pick the column maximum from the season's table,
    ``int((dbz - 30) / 5) + 1`` (at most 4) picks the profile, and every
    level with ``lowest <= h < highest`` (summer 750 m to 12 km, winter
    500 m to 7 km) takes the profile linearly interpolated in height,
    times the maximum, if that exceeds what is there.
    """
    ref = np.asarray(ref_mos_3d)
    if ref.dtype != np.float64 or ref.ndim != 3:
        raise TypeError("ref_mos_3d is real(r_kind) (nlon, nlat, nsig): float64, 3-D")
    nlon, nlat, nsig = ref.shape
    light = np.asarray(lightning)
    hbk = np.asarray(h_bk)
    if light.dtype != np.float32 or light.shape != (nlon, nlat):
        raise TypeError(f"lightning is real(r_single) {(nlon, nlat)}")
    if hbk.dtype != np.float32 or hbk.shape != (nlon, nlat, nsig):
        raise TypeError(f"h_bk is real(r_single) {(nlon, nlat, nsig)}")
    if season not in (1, 2):
        raise ValueError("season is 1 (summer) or 2 (winter)")
    inner = (slice(1, nlon - 1), slice(1, nlat - 1))
    rate = light[inner].astype(np.float64)
    if not np.all(np.isfinite(rate)) or np.any(rate >= 2.0 ** 31):
        # int() of a binary32 outside the integer range is undefined in
        # Fortran and differs by machine (x86 gives -huge, arm saturates).
        raise ValueError("lightning holds a value int() cannot convert portably")

    # map lightning strokes to maximum reflectivity (:149-163)
    dbz_lightning = np.full((nlon, nlat), -9999.0, dtype=np.float64)
    lit = rate > np.float64(0.1)
    num = np.maximum(1, np.minimum(30, np.trunc(rate).astype(np.int64)))
    table = TABLE_WINTER if season == 2 else TABLE_SUMMER
    inner_dbz = dbz_lightning[inner]
    inner_dbz[lit] = table[num[lit] - 1]

    # vertical reflectivity distribution (:166-197)
    newlvl = newlvl_all()
    if season == 2:
        profiles, lowest, highest = REFPROFILE_WINTER, newlvl[1], np.float64(7000.0)
    else:
        profiles, lowest, highest = REFPROFILE_SUMMER, newlvl[2], np.float64(12000.0)
    # Every column with dbz_lightning > 30 at once; each line is the
    # Fortran statement's one binary64 operation, elementwise.
    ii, jj = np.nonzero(dbz_lightning > np.float64(30))
    if ii.size == 0:
        return ref
    dbz = dbz_lightning[ii, jj]                                   # (n,)
    # mref = min(4, int((dbz - 30) / 5) + 1); int() truncates, dbz > 30
    mref = np.minimum(4, np.trunc((dbz - np.float64(30.0)) / np.float64(5.0))
                      .astype(np.int64) + 1)
    tempprofile = profiles[:, mref - 1].T * dbz[:, None]          # (n, maxlvl)
    height = hbk[ii, jj, :].astype(np.float64)                    # (n, nsig)
    inside = (height >= lowest) & (height < highest)
    # ilvl: the k (1..maxlvl-1) with newlvlAll(k) <= h < newlvlAll(k+1).
    # The Fortran loop keeps the last match; the intervals are disjoint and
    # [lowest, highest) lies inside [newlvlAll(1), newlvlAll(maxlvl)), so
    # there is exactly one, the one searchsorted finds.
    ilvl = np.searchsorted(newlvl, height, side="right") - 1
    ilvl = np.where(inside, ilvl, 0)
    upref = np.take_along_axis(tempprofile, ilvl + 1, axis=1)
    downref = np.take_along_axis(tempprofile, ilvl, axis=1)
    wght = (height - newlvl[ilvl]) / (newlvl[ilvl + 1] - newlvl[ilvl])
    tempref = (np.float64(1.0) - wght) * downref + wght * upref
    column = ref[ii, jj, :]
    ref[ii, jj, :] = np.where(inside, np.maximum(column, tempref), column)
    return ref


def read_lightning2cld(observations, nlon: int, nlat: int, *, istart: int = 1,
                       jstart: int = 1, lightning=None):
    """``read_Lightning2cld``: place gridded lightning reports on the halo'd
    subdomain array.

    ``observations`` is GSI's ``light_in(nreal, numlight)`` as rows
    ``(x, y, value)``: ``x``/``y`` the 1-based analysis-grid indices
    (``read_lightning_grid`` stores ``XOB * 10`` and ``YOB * 10``), ``value``
    the stroke count.  ``nlon``/``nlat`` are the halo'd subdomain extents
    (``lon2``, ``lat2``); ``istart``/``jstart`` are GSI's per-PE starts
    (``ib = jstart``, ``jb = istart``: the Fortran swaps them), 1 for one
    PE.  ``lightning`` defaults to the driver's fill, -9999
    (``gsdcloudanalysis.F90:367``).

    Each report lands at ``ii = int(x + 0.001) - ib + 2``,
    ``jj = int(y + 0.001) - jb + 2`` and replaces what is there.  GSI only
    prints when an index is outside the array and then writes out of
    bounds; this port refuses instead.
    """
    if lightning is None:
        lightning = np.full((nlon, nlat), np.float32(-9999.0), dtype=np.float32)
    ib, jb = int(jstart), int(istart)
    light_in = np.asarray(observations, dtype=np.float64).reshape(-1, 3)
    for x, y, value in light_in:
        ii = int(x + np.float64(0.001)) - ib + 2
        jj = int(y + np.float64(0.001)) - jb + 2
        if not (1 <= ii <= nlon and 1 <= jj <= nlat):
            raise IndexError(f"lightning report at ii={ii}, jj={jj} is outside "
                             f"the {nlon} x {nlat} subdomain")
        lightning[ii - 1, jj - 1] = np.float32(value)
    return lightning
