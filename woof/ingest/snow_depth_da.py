"""Snow-depth data assimilation at the start (opt-in): a 2-D optimal interpolation of SYNOP snow depth.

Why
---
woof's DA (LETKF, var, radar, radiances) and WOOF-RDA analyse no snow.  The start's pack is the
forcing's, the IMS cover pass's (:mod:`woof.ingest.snow_cover`) or SNODAS's over CONUS
(:mod:`woof.ingest.snow_analysis`); outside CONUS nothing pulls the depth towards the stations
that measure it.  This is the snow analysis operational centres run (ECMWF, CMC, NCEP's UFS land
DA): a 2-D optimal interpolation of in-situ snow depth onto the background.  WRF/WRFDA has no
equivalent, so this is a non-WRF opt-in written from the papers, with no oracle.

Method (Brasnett 1999, J. Appl. Meteor. 38, 726-740; parameters of de Rosnay et al. 2014,
Surv. Geophys. 35, 1135-1159, ECMWF's operational snow OI)
-------------------------------------------------------------------------------------------
* Analysis variable: snow depth (m) on land cells (no water, lake or sea ice).
* Observations: WIS2 SYNOP snow depth (BUFR 013013) in Source Cooperative
  ``bkr/obs/wis2_land.icechunk``, read in place by
  :func:`woof.obs.snow_ice_verif.read_wis2_snow`; per station the report nearest the valid time
  within +-:data:`PARAMS` ``window_h``.  SNOTEL is not assimilated: it stays the independent
  verification set.
* Background-error correlation: ``(1 + r/L) exp(-r/L)`` (second-order autoregressive, L = 55 km)
  times ``exp(-(dz/h)^2)`` (h = 800 m) times a Gaspari-Cohn (1999) taper that reaches zero at
  250 km (ECMWF's search radius).  Each factor is positive definite, so is the product, and it is
  compactly supported.
* sigma_b = 3 cm, sigma_o = 4 cm.
* Quality control: depth outside [0, 15] m; station-model elevation difference over 1500 m;
  first guess ``|o - b| > 5 sqrt(sigma_o^2 + sigma_b^2) + 0.5 max(o, b)`` (the relative term is
  woof's own, so a real pack where the forcing has none is not rejected); a station farther from the domain's
  nearest land cell than that cell's spacing (or 10 km) is outside the domain.
* Solve, dual form over every accepted observation (the exact OI, not a nearest-50 local one):
  ``w = (sigma_b^2 C_oo + sigma_o^2 I)^-1 (o - H b)``; the increment at a cell is
  ``sigma_b^2 sum_j C(cell, obs_j) w_j``.  ``H`` is the nearest land cell.  ``C_oo`` is sparse
  (the taper) and factorised directly (SuperLU), so the analysis is deterministic.  Pure float64
  numpy/scipy on the host at preparation time, as the SNODAS and IMS passes are: the same words on
  a CUDA and a Metal host.
* After: depth = max(0, background + increment).  Snow water keeps the background's density where
  the background is at least 1 cm deep, else the start's 200 kg m-3 rule (5:1, real.exe and
  :mod:`woof.ingest.snow_analysis`).

Switches (each off by default)
------------------------------
* WRF route: ``WOOF_SNOW_DA=oi``, in ``preprocess_land_surface_soil`` after the IMS, SNODAS and
  sea-ice passes.
* Hex: ``woof hex init --snow-da oi`` (``WOOF_HEX_SNOW_DA``), after the IMS and SNODAS passes.
* A cycled WRF leg: ``woof run --wrfinput DIR --snow-da oi`` (:func:`wrf_door`), on the state the
  WRF-input door read, before the forecast.  ``WOOF_SNOW_DA`` does not reach this door.
* Any other cycled run (or a WOOF-RDA surface step): ``woof obs snowda apply FILE --valid T`` on the
  wrfinput / wrfvar_output or MPAS init/restart/analysis it starts from.

Both variables are in the prepared-start key (:mod:`woof.ingest.surface_start_env`).  An
observation store that cannot be read leaves the start unchanged and says why; it never stops a
preparation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

#: Choices; the first is the default.
CHOICES = ("off", "oi")
ENV = "WOOF_SNOW_DA"
HEX_ENV = "WOOF_HEX_SNOW_DA"

#: The analysis parameters (sources in the module docstring).  Keys are part of the receipt.
PARAMS = {
    "sigma_b_m": 0.03,          # background-error standard deviation (de Rosnay et al. 2014)
    "sigma_o_m": 0.04,          # SYNOP observation-error standard deviation (de Rosnay et al. 2014)
    "length_m": 55.0e3,         # SOAR horizontal length scale (Brasnett 1999; de Rosnay et al. 2014)
    "height_m": 800.0,          # Gaussian vertical scale (Brasnett 1999)
    "cutoff_m": 250.0e3,        # Gaspari-Cohn taper zero; ECMWF's search radius
    "window_h": 3.0,            # +- hours around the valid time, nearest report per station
    "max_depth_m": 15.0,        # gross check
    "max_dz_m": 1500.0,         # station-model elevation check (Brasnett 1999)
    "first_guess_factor": 5.0,  # |o-b| > factor * sqrt(so^2 + sb^2) + relative * max(o, b) is rejected
    "first_guess_relative": 0.5,  # woof's own: the tolerance grows with the pack
    "min_in_domain_m": 10.0e3,  # a station within max(cell spacing, this) of a land cell is in the domain
    "density_min_depth_m": 0.01,  # background density kept at or above this depth
    "new_snow_density_kg_m3": 200.0,  # the start's 5:1 rule
}
EARTH_RADIUS_M = 6371000.0
SOURCE = "bkr/obs/wis2_land.icechunk (WIS2 SYNOP snow_depth, BUFR 013013)"
METHOD = "2-D OI of snow depth (Brasnett 1999; ECMWF parameters, de Rosnay et al. 2014); not WRF, written from papers"


def choice(explicit: str | None = None, *, env: str = ENV, flag: str = ENV) -> tuple[str, str]:
    """``(choice, chosen_by)``: the explicit value, else the environment, else off."""

    if explicit is not None:
        value, by = str(explicit).strip().lower(), flag
    elif os.environ.get(env, "").strip():
        value, by = os.environ[env].strip().lower(), env
    else:
        return CHOICES[0], "default"
    if value not in CHOICES:
        raise ValueError(f"{by}={value!r} must be one of {', '.join(CHOICES)}")
    return value, by


def params_digest(params=None) -> str:
    text = json.dumps(params or PARAMS, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _note(message: str, *, warning: bool = False) -> None:
    print(("warning: " if warning else "note: ") + "snow DA: " + message, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- correlation
def gaspari_cohn(r, c):
    """Gaspari and Cohn (1999) eq. 4.10: the fifth-order compact taper, 1 at 0 and 0 from ``2c``."""

    z = np.abs(np.asarray(r, dtype=np.float64)) / float(c)
    out = np.zeros_like(z)
    near = z <= 1.0
    far = (z > 1.0) & (z < 2.0)
    a = z[near]
    out[near] = -0.25 * a**5 + 0.5 * a**4 + 0.625 * a**3 - 5.0 / 3.0 * a**2 + 1.0
    b = z[far]
    out[far] = (b**5 / 12.0 - 0.5 * b**4 + 0.625 * b**3 + 5.0 / 3.0 * b**2 - 5.0 * b + 4.0
                - 2.0 / (3.0 * b))
    return out


def correlation(r_m, dz_m, params=None):
    """Background-error correlation at great-circle distance ``r_m`` and height difference ``dz_m``."""

    p = params or PARAMS
    r = np.asarray(r_m, dtype=np.float64)
    x = r / p["length_m"]
    soar = (1.0 + x) * np.exp(-x)
    vertical = np.exp(-(np.asarray(dz_m, dtype=np.float64) / p["height_m"]) ** 2)
    return soar * vertical * gaspari_cohn(r, 0.5 * p["cutoff_m"])


def _unit(lat_deg, lon_deg):
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _arc_m(chord):
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.clip(np.asarray(chord, dtype=np.float64) / 2.0, 0.0, 1.0))


def _chord(arc_m: float) -> float:
    return 2.0 * math.sin(min(float(arc_m) / (2.0 * EARTH_RADIUS_M), math.pi / 2.0))


# --------------------------------------------------------------------------- analysis
def analyse(*, lat, lon, elev, land, depth_b, obs, spacing_m=0.0, params=None):
    """The OI on one field: ``(depth_a, increment, receipt)``.

    ``lat``/``lon``/``elev``/``land``/``depth_b`` are per cell (any shape, flattened).  ``obs`` has
    equal-length ``lat``, ``lon``, ``elev`` (m) and ``depth`` (m).  Cells off ``land`` are never
    changed.  ``spacing_m`` is one cell spacing or one per cell.
    """

    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    p = params or PARAMS
    shape = np.shape(depth_b)
    lat = np.asarray(lat, dtype=np.float64).ravel()
    lon = np.asarray(lon, dtype=np.float64).ravel()
    elev = np.asarray(elev, dtype=np.float64).ravel()
    land = np.asarray(land, dtype=bool).ravel()
    b = np.asarray(depth_b, dtype=np.float64).ravel()
    spacing = np.broadcast_to(np.asarray(spacing_m, dtype=np.float64), lat.shape)
    o_lat = np.asarray(obs["lat"], dtype=np.float64).ravel()
    o_lon = np.asarray(obs["lon"], dtype=np.float64).ravel()
    o_elev = np.asarray(obs["elev"], dtype=np.float64).ravel()
    o = np.asarray(obs["depth"], dtype=np.float64).ravel()
    counts = {"observations": int(o.size)}
    increment = np.zeros_like(b)
    receipt = {"method": METHOD, "params": dict(p), "params_sha256": params_digest(p), "counts": counts}
    land_idx = np.flatnonzero(land)
    if land_idx.size == 0 or o.size == 0:
        counts["used"] = 0
        receipt["analysis"] = "none: no land cell" if land_idx.size == 0 else "none: no observation"
        return b.reshape(shape).copy(), increment.reshape(shape), receipt
    cells = _unit(lat[land_idx], lon[land_idx])
    tree = cKDTree(cells)
    located = np.isfinite(o_lat) & np.isfinite(o_lon) & (np.abs(o_lat) <= 90.0)
    points = _unit(np.where(located, o_lat, 0.0), np.where(located, o_lon, 0.0))
    near_chord, near = tree.query(points, k=1)
    near_cell = land_idx[near]
    near_m = _arc_m(near_chord)
    gross = ~np.isfinite(o) | (o < 0.0) | (o > p["max_depth_m"]) | ~located
    outside = ~gross & (near_m > np.maximum(spacing[near_cell], p["min_in_domain_m"]))
    no_elev = ~gross & ~outside & ~np.isfinite(o_elev)
    dz_bad = ~gross & ~outside & ~no_elev & (np.abs(o_elev - elev[near_cell]) > p["max_dz_m"])
    innovation = o - b[near_cell]
    sb2, so2 = p["sigma_b_m"] ** 2, p["sigma_o_m"] ** 2
    # The first-guess tolerance grows with the pack (woof's own choice): a fixed 5 sigma (25 cm)
    # would reject every real pack over 25 cm where the forcing has none, the case this exists for.
    tolerance = (p["first_guess_factor"] * math.sqrt(sb2 + so2)
                 + p["first_guess_relative"] * np.maximum(np.where(np.isfinite(o), o, 0.0), b[near_cell]))
    fg_bad = ~gross & ~outside & ~no_elev & ~dz_bad & (np.abs(innovation) > tolerance)
    keep = ~(gross | outside | no_elev | dz_bad | fg_bad)
    counts.update(rejected_gross=int(gross.sum()), outside_domain=int(outside.sum()),
                  rejected_no_elevation=int(no_elev.sum()), rejected_elevation=int(dz_bad.sum()),
                  rejected_first_guess=int(fg_bad.sum()), used=int(keep.sum()))
    if not keep.any():
        receipt["analysis"] = "none: no observation passed quality control"
        return b.reshape(shape).copy(), increment.reshape(shape), receipt
    pk, ek, dk = points[keep], o_elev[keep], innovation[keep]
    n = pk.shape[0]
    reach = _chord(p["cutoff_m"])
    obs_tree = cKDTree(pk)
    pairs = obs_tree.query_pairs(reach, output_type="ndarray")
    i, j = (pairs[:, 0], pairs[:, 1]) if pairs.size else (np.zeros(0, int), np.zeros(0, int))
    cij = sb2 * correlation(_arc_m(np.linalg.norm(pk[i] - pk[j], axis=1)), ek[i] - ek[j], p)
    rows = np.concatenate([np.arange(n), i, j])
    cols = np.concatenate([np.arange(n), j, i])
    vals = np.concatenate([np.full(n, sb2 + so2), cij, cij])
    matrix = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    if n > 20000:
        _note(f"{n} observations: the sparse factorisation may need several GB", warning=True)
    weights = splu(matrix, permc_spec="MMD_AT_PLUS_A").solve(dk)
    # The cell side: each observation adds to the land cells within the cutoff, observations in
    # their fixed order, so the sum order (and the words) never depends on chunking or threads.
    hits = tree.query_ball_point(pk, reach)
    for k in range(n):
        local = np.asarray(sorted(hits[k]), dtype=np.int64)
        if local.size == 0:
            continue
        cell = land_idx[local]
        r = _arc_m(np.linalg.norm(cells[local] - pk[k], axis=1))
        increment[cell] += sb2 * correlation(r, elev[cell] - ek[k], p) * weights[k]
    depth_a = b.copy()
    depth_a[land_idx] = np.maximum(0.0, b[land_idx] + increment[land_idx])
    touched = land & (increment != 0.0)
    counts["cells_changed"] = int(np.count_nonzero(depth_a[touched] != b[touched]))
    receipt.update(
        analysis="oi",
        mean_innovation_m=round(float(dk.mean()), 4),
        mean_abs_innovation_m=round(float(np.abs(dk).mean()), 4),
        max_abs_increment_m=round(float(np.abs(increment).max()), 4),
        land_cells=int(land_idx.size),
    )
    return depth_a.reshape(shape), increment.reshape(shape), receipt


def water_from_depth(depth_a, depth_b, swe_b, params=None):
    """Snow water (kg m-2) for the analysed depth: the background's density, else 200 kg m-3."""

    p = params or PARAMS
    da = np.asarray(depth_a, dtype=np.float64)
    db = np.asarray(depth_b, dtype=np.float64)
    wb = np.asarray(swe_b, dtype=np.float64)
    dense = (db >= p["density_min_depth_m"]) & (wb > 0.0)
    density = np.where(dense, wb / np.where(dense, db, 1.0), p["new_snow_density_kg_m3"])
    out = da * density
    return np.where(da == db, wb, out)


# --------------------------------------------------------------------------- observations
def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _bbox(lat, lon, margin_deg: float):
    lat = np.asarray(lat, dtype=np.float64)
    lon = ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0
    south = max(-90.0, float(lat.min()) - margin_deg)
    north = min(90.0, float(lat.max()) + margin_deg)
    # 250 km spans more degrees of longitude towards the poles.
    widest = min(89.0, max(abs(south), abs(north)))
    lon_margin = margin_deg / max(math.cos(math.radians(widest)), 1e-6)
    west, east = float(lon.min()) - lon_margin, float(lon.max()) + lon_margin
    if west < -180.0 or east > 180.0 or east - west > 300.0 or south <= -90.0 or north >= 90.0:
        west, east = -180.0, 180.0
    return south, north, west, east


def nearest_per_station(wis2: dict, valid_time: datetime) -> dict:
    """One report per station: the finite snow depth nearest ``valid_time`` (earlier wins a tie)."""

    depth = np.asarray(wis2["snow_depth"], dtype=np.float64)
    ok = np.isfinite(depth)
    # A station is its id and place: a missing or placeholder id must not merge distinct stations.
    sid = np.char.add(np.char.add(np.asarray(wis2["station_id"]).astype(str)[ok], "@"),
                      np.char.add(np.round(np.asarray(wis2["lat"], np.float64)[ok], 3).astype(str),
                                  np.char.add(",", np.round(np.asarray(wis2["lon"], np.float64)[ok], 3).astype(str))))
    when = np.asarray(wis2["time"]).astype("datetime64[s]")[ok]
    target = np.datetime64(_utc(valid_time).replace(tzinfo=None), "s")
    offset = (when - target).astype(np.int64)
    order = np.lexsort((offset, np.abs(offset), sid))
    first = np.ones(order.size, dtype=bool)
    first[1:] = sid[order][1:] != sid[order][:-1]
    pick = np.flatnonzero(ok)[order[first]]
    return {"station_id": np.asarray(wis2["station_id"])[pick], "lat": np.asarray(wis2["lat"])[pick],
            "lon": np.asarray(wis2["lon"])[pick], "elev": np.asarray(wis2["elev"])[pick],
            "depth": depth[pick], "time": np.asarray(wis2["time"])[pick]}


def observe(valid_time: datetime, lat, lon, *, params=None, reader=None):
    """SYNOP snow depth around ``valid_time`` over the domain: ``(obs, identity)`` or ``(None, reason)``."""

    p = params or PARAMS
    valid = _utc(valid_time)
    window = timedelta(hours=float(p["window_h"]))
    margin = math.degrees(p["cutoff_m"] / EARTH_RADIUS_M)
    box = _bbox(lat, lon, margin)
    if reader is None:
        from woof.obs.snow_ice_verif import read_wis2_snow as reader
    try:
        wis2 = reader(valid - window, valid + window, box)
    except Exception as error:  # noqa: BLE001 - any store failure leaves the start as it was
        return None, f"{SOURCE}: {type(error).__name__}: {error}"
    obs = nearest_per_station(wis2, valid)
    identity = {"source": SOURCE, "window": [f"{valid - window:%Y-%m-%dT%H:%MZ}", f"{valid + window:%Y-%m-%dT%H:%MZ}"],
                "bbox_south_north_west_east": [round(v, 3) for v in box], "stations": int(obs["depth"].size)}
    return obs, identity


def coverage() -> tuple[datetime, datetime] | None:
    """First and last snow-depth report in the store (reads its time and snow_depth columns)."""

    import xarray as xr

    from woof.obs.snow_ice_verif import WIS2_LAND, _icechunk_store

    ds = xr.open_zarr(_icechunk_store(WIS2_LAND, None), consolidated=False)
    times = ds["time"].values.astype("datetime64[s]")
    times = times[np.isfinite(ds["snow_depth"].values)]
    if not times.size:
        return None
    return tuple(datetime.fromisoformat(str(t)).replace(tzinfo=timezone.utc) for t in (times.min(), times.max()))


def _coverage_note(valid_time: datetime, window_h: float) -> str:
    try:
        span = coverage()
    except Exception as error:  # noqa: BLE001 - this only words a warning
        return f"the store's coverage could not be read ({type(error).__name__})"
    if span is None:
        return "the store holds no snow depth at all"
    first, last = span
    text = f"the store's snow depth runs {first:%Y-%m-%dT%H:%MZ} to {last:%Y-%m-%dT%H:%MZ}"
    window = timedelta(hours=float(window_h))
    if _utc(valid_time) - window > last:
        text += ", STALE: it ends before this start (refresh the store)"
    elif _utc(valid_time) + window < first:
        text += ", and begins after this start"
    return text


# --------------------------------------------------------------------------- seams
def run(*, lat, lon, elev, land, snow, snowh, valid_time, spacing_m=0.0, chosen_by="", params=None,
        reader=None):
    """Observe and analyse: ``(snow, snowh, receipt, changed)``; the inputs when nothing changed."""

    obs, identity = observe(valid_time, np.asarray(lat)[np.asarray(land, bool)] if np.any(land) else lat,
                            np.asarray(lon)[np.asarray(land, bool)] if np.any(land) else lon,
                            params=params, reader=reader)
    if obs is not None and not obs["depth"].size:
        # Named, never a quiet no-op: an empty window is either a domain with no station or a
        # store that does not reach the valid time.
        reason = (f"no SYNOP snow-depth report within +-{(params or PARAMS)['window_h']:g} h of "
                  f"{_utc(valid_time):%Y-%m-%dT%H:%MZ} over the domain")
        if reader is None:
            reason += f"; {_coverage_note(valid_time, (params or PARAMS)['window_h'])}"
        _note(f"{reason}; the start's snow stays", warning=True)
        return snow, snowh, {"choice": "oi", "chosen_by": chosen_by, **identity,
                             "analysis": f"none: {reason}"}, None
    if obs is None:
        _note(f"{identity}; the start's snow stays", warning=True)
        return snow, snowh, {"choice": "oi", "chosen_by": chosen_by, "analysis": f"none: {identity}"}, None
    depth_b = np.asarray(snowh, dtype=np.float64)
    swe_b = np.asarray(snow, dtype=np.float64)
    depth_a, increment, receipt = analyse(lat=lat, lon=lon, elev=elev, land=land, depth_b=depth_b, obs=obs,
                                          spacing_m=spacing_m, params=params)
    receipt = {"choice": "oi", "chosen_by": chosen_by, **identity, **receipt}
    if receipt.get("analysis") != "oi":
        _note(f"{receipt['analysis']}; the start's snow stays")
        return snow, snowh, receipt, None
    swe_a = water_from_depth(depth_a, depth_b, swe_b, params)
    changed = (depth_a != depth_b)
    land_b = np.asarray(land, bool).reshape(depth_b.shape)
    receipt["swe_mean_before_kg_m2"] = round(float(swe_b[land_b].mean()), 3)
    receipt["swe_mean_after_kg_m2"] = round(float(swe_a[land_b].mean()), 3)
    _note(f"{receipt['counts']['used']} of {receipt['counts']['observations']} SYNOP depth(s) used; "
          f"{receipt['counts']['cells_changed']} land cell(s) changed, max |increment| "
          f"{receipt['max_abs_increment_m']} m")
    return swe_a, depth_a, receipt, changed


def apply_snow_da(fields, *, context, landmask=None, lake_mask=None, terrain=None, sea_ice=None, reader=None):
    """The WRF-route seam (``preprocess_land_surface_soil``): ``(fields, receipt)``.

    Off unless ``WOOF_SNOW_DA=oi``; ``fields`` is returned as is when off or when nothing can be
    read or analysed (the receipt says why).
    """

    chosen, by = choice()
    if chosen == "off":
        return fields, {"analysis": "off", "chosen_by": by}
    if context is None:
        return fields, {"analysis": "none: this route passed no domain context", "chosen_by": by}
    from woof.ingest.snow_analysis import _cell_spacing_m
    from woof.ingest.soil import _host

    lat = np.asarray(context.latitude, dtype=np.float64)
    lon = np.asarray(context.longitude, dtype=np.float64)
    height = terrain if terrain is not None else fields.get("HGT", fields.get("HGT_M"))
    if height is None:
        return fields, {"analysis": "none: no model terrain at the seam", "chosen_by": by}
    elev = _host(height).reshape(lat.shape)
    if "SNOW" in fields:
        snow = _host(fields["SNOW"]).astype(np.float64)
    elif "SNOW_EC" in fields:
        snow = 1000.0 * _host(fields["SNOW_EC"]).astype(np.float64)
    else:
        snow = np.zeros(lat.shape)
    depth = _host(fields["SNOWH"]).astype(np.float64) if "SNOWH" in fields else snow * 5.0 / 1000.0
    land_source = landmask if landmask is not None else fields.get("LANDMASK", fields.get("LANDSEA"))
    land = np.ones(lat.shape, bool) if land_source is None else _host(land_source) >= 0.5
    if lake_mask is not None:
        land &= ~_host(lake_mask).astype(bool)
    ice = sea_ice if sea_ice is not None else fields.get("XICE", fields.get("SEAICE"))
    if ice is not None:
        land &= ~(_host(ice) >= 0.5)
    spacing = _cell_spacing_m(lat, lon)
    new_snow, new_depth, receipt, changed = run(
        lat=lat, lon=lon, elev=elev, land=land, snow=snow, snowh=depth, valid_time=context.valid_time,
        spacing_m=spacing, chosen_by=by, reader=reader)
    if changed is None:
        return fields, receipt
    out = dict(fields)
    out["SNOW"] = new_snow
    out["SNOWH"] = new_depth
    return out, receipt


def resolve_hex_choice(explicit: str | None) -> tuple[str, str]:
    return choice(explicit, env=HEX_ENV, flag="--snow-da")


def overlay_mesh(*, lat_deg, lon_deg, elev, spacing_m, land, snow, snowh, snowc, valid_time,
                 chosen_by="--snow-da", reader=None, cap_kg_m2=2000.0, cover_threshold_kg_m2=10.0):
    """The OI on a hex mesh's land cells, then the init's cap and ``snowc`` on the cells it changed."""

    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = ((np.asarray(lon_deg, dtype=np.float64) + 180.0) % 360.0) - 180.0
    new_snow, new_depth, receipt, changed = run(
        lat=lat, lon=lon, elev=elev, land=land, snow=snow, snowh=snowh, valid_time=valid_time,
        spacing_m=spacing_m, chosen_by=chosen_by, reader=reader)
    if changed is None:
        return snow, snowh, snowc, receipt
    over = changed & (new_snow > cap_kg_m2)
    new_depth = np.where(over, new_depth * cap_kg_m2 / np.where(over, new_snow, 1.0), new_depth)
    new_snow = np.where(changed, np.minimum(new_snow, cap_kg_m2), new_snow)
    out_snow, out_snowh, out_snowc = (np.array(a, copy=True) for a in (snow, snowh, snowc))
    out_snow[changed] = new_snow[changed]
    out_snowh[changed] = new_depth[changed]
    out_snowc[changed] = (out_snow[changed] >= cover_threshold_kg_m2).astype(out_snowc.dtype)
    receipt["cells_capped"] = int(np.count_nonzero(over))
    return out_snow, out_snowh, out_snowc, receipt


# --------------------------------------------------------------------------- the WRF cycle door
#: What the WRF-input door keeps in the run's prepared inputs: the analysed planes and the receipt,
#: so that ``--restart`` resumes the same start whatever the live store holds by then.
WRF_SAVED = "snow-da.npz"
_LAYERED = ("ISNOW", "SNEQV", "isnowxy", "sneqvxy")


def _digest(*arrays) -> str:
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _wrf_domain(raw, valid_time, *, reader=None) -> tuple[dict, dict]:
    """One domain's ``(changed planes, receipt)`` from the state the WRF-input door read."""

    from woof.ingest.snow_analysis import _cell_spacing_m

    layered = sorted(set(_LAYERED) & set(raw))
    if layered:
        raise ValueError(f"--snow-da oi: the input holds a layered Noah-MP snow state ({', '.join(layered)}) "
                         "and this analysis changes SNOW/SNOWH only; use it on a real.exe or WRFDA wrfinput")
    missing = sorted({"XLAT", "XLONG", "HGT", "LANDMASK", "SNOW", "SNOWH"} - set(raw))
    if missing:
        raise ValueError(f"--snow-da oi: the input carries no {', '.join(missing)}, which the snow analysis needs")
    lat, lon = (np.asarray(raw[name], np.float64) for name in ("XLAT", "XLONG"))
    land = np.asarray(raw["LANDMASK"]) >= 0.5
    for name in ("XICE", "SEAICE", "LAKEMASK"):
        if name in raw:
            land &= np.asarray(raw[name]) < 0.5
    snow, snowh, receipt, changed = run(
        lat=lat, lon=lon, elev=np.asarray(raw["HGT"], np.float64), land=land,
        snow=np.asarray(raw["SNOW"], np.float64), snowh=np.asarray(raw["SNOWH"], np.float64),
        valid_time=valid_time, spacing_m=_cell_spacing_m(lat, lon), chosen_by="--snow-da", reader=reader)
    planes = {}
    if changed is not None:
        for name, values in (("SNOW", snow), ("SNOWH", snowh)):
            planes[name] = np.array(raw[name], copy=True)
            planes[name][changed] = values[changed]
        if "SNOWC" in raw:
            # The init's snow-cover rule (10 kg m-2), as apply_file.
            planes["SNOWC"] = np.array(raw["SNOWC"], copy=True)
            planes["SNOWC"][changed] = snow[changed] >= 10.0
    return planes, receipt


def saved_above(checkpoint):
    """:data:`WRF_SAVED` of the run that wrote ``checkpoint``: the nearest ``input/`` above it."""

    from pathlib import Path

    for folder in Path(checkpoint).resolve().parents:
        found = folder / "input" / WRF_SAVED
        if found.is_file():
            return found
    return None


def wrf_door(raw_by_id: dict, valid_times: dict, *, saved=None, reader=None) -> tuple[dict, dict, dict]:
    """``woof run --wrfinput --snow-da oi``: ``(planes by domain, receipt, arrays to keep)``.

    ``raw_by_id`` maps a domain id to the WRF-named planes the door read; nothing in it is
    changed.  ``saved`` is an earlier :data:`WRF_SAVED` of the same run (a resume): its planes
    are reused and no observation is read; a different background under them is refused.
    """

    backgrounds = {gid: _digest(raw["SNOW"], raw["SNOWH"]) for gid, raw in raw_by_id.items()
                   if "SNOW" in raw and "SNOWH" in raw}
    if saved is not None:
        with np.load(saved) as data:
            receipt = json.loads(str(data["receipt"]))
            planes = {gid: {name: np.array(data[f"d{gid:02d}/{name}"])
                            for name in receipt["domains"][f"d{gid:02d}"]["planes"]} for gid in raw_by_id}
        for gid in raw_by_id:
            if receipt["domains"][f"d{gid:02d}"]["background_sha256"] != backgrounds.get(gid):
                raise ValueError(f"--snow-da oi: d{gid:02d}'s input snow is not the one {saved} was analysed "
                                 "from; a resume continues the run that wrote it")
    else:
        planes, domains = {}, {}
        for gid, raw in sorted(raw_by_id.items()):
            planes[gid], one = _wrf_domain(raw, valid_times[gid], reader=reader)
            domains[f"d{gid:02d}"] = {
                **one, "valid_time": f"{_utc(valid_times[gid]):%Y-%m-%dT%H:%MZ}",
                "background_sha256": backgrounds[gid], "planes": sorted(planes[gid]),
                "analysed_sha256": _digest(*[planes[gid][n] for n in sorted(planes[gid])])}
        receipt = {"choice": "oi", "chosen_by": "--snow-da", "domains": domains}
    arrays = {f"d{gid:02d}/{name}": value for gid, fields in planes.items() for name, value in fields.items()}
    arrays["receipt"] = np.array(json.dumps(receipt, sort_keys=True))
    return planes, receipt, arrays


# --------------------------------------------------------------------------- a file, between cycles
def apply_file(path, valid_time=None, *, reader=None) -> dict:
    """Analyse the snow of a wrfinput/wrfvar_output or an MPAS init/restart/analysis file in place.

    The step a cycled run (or a WOOF-RDA surface step) runs on the file its next cycle starts from.
    Returns the receipt; the file is rewritten only when the analysis changed a cell.
    """

    from netCDF4 import Dataset

    with Dataset(path, "r+") as ds:
        names = set(ds.variables)

        def plane(name):
            values = np.asarray(ds.variables[name][:], dtype=np.float64)
            return values[0] if ds.variables[name].dimensions[:1] == ("Time",) else values

        def put(name, values):
            variable = ds.variables[name]
            if variable.dimensions[:1] == ("Time",):
                variable[0, ...] = values
            else:
                variable[...] = values

        layered = sorted(names & {"ISNOW", "SNEQV", "isnowxy", "sneqvxy"})
        if layered:
            raise ValueError(f"{path}: holds a layered Noah-MP snow state ({', '.join(layered)}); this step "
                             "analyses SNOW/SNOWH only, so run it on the init (wrfinput / MPAS init) instead")
        if {"latCell", "lonCell", "snow", "snowh", "landmask", "ter"} <= names:
            kind = "mpas"
            if valid_time is None:
                text = str(ds.getncattr("config_start_time")) if "config_start_time" in ds.ncattrs() else ""
                if "xtime" in names:
                    from netCDF4 import chartostring

                    raw = ds.variables["xtime"]
                    raw.set_auto_chartostring(False)
                    text = str(chartostring(np.asarray(raw[0]))).strip("\x00 ") or text
                valid_time = datetime.strptime(text.strip(), "%Y-%m-%d_%H:%M:%S")
            from woof.hex.observed_snow_start import cell_spacing_m

            lat = np.degrees(np.asarray(ds.variables["latCell"][:], dtype=np.float64))
            lon = np.degrees(np.asarray(ds.variables["lonCell"][:], dtype=np.float64))
            spacing = (cell_spacing_m(ds.variables["areaCell"][:], float(getattr(ds, "sphere_radius", 1.0)))
                       if "areaCell" in names else 0.0)
            land = plane("landmask") == 1
            if "xice" in names:
                land &= plane("xice") < 0.5
            snowc = plane("snowc") if "snowc" in names else np.zeros_like(lat)
            snow, snowh, snowc, receipt = overlay_mesh(
                lat_deg=lat, lon_deg=lon, elev=plane("ter"), spacing_m=spacing, land=land, snow=plane("snow"),
                snowh=plane("snowh"), snowc=snowc, valid_time=valid_time, chosen_by="woof obs snowda apply",
                reader=reader)
            written = (("snow", snow), ("snowh", snowh)) + ((("snowc", snowc),) if "snowc" in names else ())
        elif {"XLAT", "XLONG", "SNOW", "SNOWH", "HGT", "LANDMASK"} <= names:
            kind = "wrf"
            if valid_time is None:
                if "Times" in names:
                    from netCDF4 import chartostring

                    raw = ds.variables["Times"]
                    raw.set_auto_chartostring(False)
                    text = str(chartostring(np.asarray(raw[0]))).strip("\x00 ")
                else:
                    text = str(ds.getncattr("START_DATE"))
                valid_time = datetime.strptime(text.strip(), "%Y-%m-%d_%H:%M:%S")
            from woof.ingest.snow_analysis import _cell_spacing_m

            lat, lon = plane("XLAT"), plane("XLONG")
            land = plane("LANDMASK") >= 0.5
            if "XICE" in names:
                land &= plane("XICE") < 0.5
            if "LAKEMASK" in names:
                land &= plane("LAKEMASK") < 0.5
            snow, snowh, receipt, changed = run(
                lat=lat, lon=lon, elev=plane("HGT"), land=land, snow=plane("SNOW"), snowh=plane("SNOWH"),
                valid_time=valid_time, spacing_m=_cell_spacing_m(lat, lon), chosen_by="woof obs snowda apply",
                reader=reader)
            written = ("SNOW", snow), ("SNOWH", snowh)
            if changed is not None and "SNOWC" in names:
                # The init's snow-cover rule (10 kg m-2), as the hex path applies it.
                written += (("SNOWC", np.where(changed, (snow >= 10.0).astype(np.float64), plane("SNOWC"))),)
        else:
            raise ValueError(f"{path}: neither a WRF (XLAT, XLONG, SNOW, SNOWH, HGT, LANDMASK) nor an MPAS "
                             "(latCell, lonCell, snow, snowh, landmask, ter) file")
        receipt = {"file": str(path), "kind": kind, "valid_time": f"{_utc(valid_time):%Y-%m-%dT%H:%MZ}", **receipt}
        if receipt.get("analysis") == "oi":
            for name, values in written:
                put(name, values)
    return receipt


def _cli(args) -> int:
    try:
        valid = datetime.fromisoformat(args.valid.replace("Z", "+00:00")) if args.valid else None
        receipt = apply_file(args.file, valid)
    except (ValueError, OSError, KeyError) as error:
        print(f"woof obs snowda apply: {error}", file=sys.stderr)
        return 1
    text = json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    return 0


def register_cli(obs_sub) -> None:
    """``woof obs snowda apply FILE``: the snow-depth OI on a model file, in place (a cycled run's surface step)."""

    import argparse  # noqa: F401 - the subparser API

    top = obs_sub.add_parser("snowda", help="snow-depth data assimilation (2-D OI of SYNOP snow depth; opt-in)")
    sub = top.add_subparsers(dest="snowda_command", required=True)
    a = sub.add_parser("apply", help="analyse a wrfinput/wrfvar_output or MPAS init/restart file's snow in place")
    a.add_argument("file", help="the NetCDF file the next cycle starts from")
    a.add_argument("--valid", help="valid time, ISO 8601 UTC (default: the file's own)")
    a.add_argument("--out", help="write the JSON receipt here (default stdout)")
    a.set_defaults(func=_cli)


__all__ = ["CHOICES", "ENV", "HEX_ENV", "PARAMS", "analyse", "apply_file", "apply_snow_da", "choice", "correlation",
           "gaspari_cohn", "nearest_per_station", "observe", "overlay_mesh", "register_cli", "resolve_hex_choice", "run",
           "water_from_depth"]
