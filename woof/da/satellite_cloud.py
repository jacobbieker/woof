"""Geostationary infrared cloud analysis: clearing and cloud-top building (EXPERIMENTAL).

Lightning marks active storms. Clear-sky radiances constrain the air
between them. Neither tells the model where a storm's cloud is absent or
present without lightning. This is a deliberately simple, clean-room cloud
analysis from one window channel (10.8/11.2 um) for regions with no radar.

* **Clearing.** The column is cloud-free in the observation when the window
  brightness temperature is within ``clear_margin_k`` of the model's skin
  temperature. Where the model nonetheless holds condensate above the
  boundary layer, that condensate is removed: cloud, ice, snow, graupel,
  hail and rain. Vapour above ``rh_clear`` is lowered to it. Inside the
  boundary layer (``keep_below_m`` above ground) nothing changes, because
  shallow cumulus under thin-cloud screening is a common false clear.
* **Building.** The observation sees an opaque cold top when the window
  brightness temperature is colder than ``build_colder_than_k`` (default
  -20 C). Where the model has no ice there, a cloud-top layer is added:
  - The top is the lowest model level at or colder than the observed
    temperature (the first crossing from the ground, so the warm lower
    stratosphere above it is never used). The layer covers the levels at or
    below that top whose temperature is within ``build_depth_k`` of it.
  - A clear column is never built, and a state with no ``QICE`` is not
    built at all (the receipt says so).
  - It is saturated over liquid.
  - It gets ``build_qi_gkg`` of cloud ice.
  It only marks the cloud top that the model lacks. It does not build an
  updraft. Convective cores come from lightning (:mod:`woof.da.lightning`)
  and the analysis that follows.

Parallax is corrected before the pixels are put on the grid. A cold
pixel's cloud top height is estimated from the background column, and the
pixel moves that height times tan(view zenith) toward the sub-satellite
point. For SEVIRI at 30S, a 12 km top moves about 8-9 km.

Every threshold here is a stated assumption. None has been tuned against
observations. This is the kind of operator that needs a scored case before
it is trusted, and its receipt says so.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

HYDROMETEORS = ("QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP", "QHAIL")
_R_EARTH_M = 6370000.0


@dataclass(frozen=True)
class CloudConfig:
    window_nm: int = 11200            # the scene band read (SEVIRI 10.8 um is mosaic 11200)
    clear_margin_k: float = 4.0
    keep_below_m: float = 1500.0
    rh_clear: float = 0.90
    clear_max_condensate_gkg: float = 0.0   # clear when the model's condensate exceeds this
    build: bool = True
    build_colder_than_k: float = 253.15
    build_depth_k: float = 15.0
    build_qi_gkg: float = 0.1
    build_if_model_ice_below_gkg: float = 0.01
    max_view_zenith_deg: float = 70.0

    def record(self) -> dict:
        return {"method": "ir-window-cloud-clearing-building", "calibration": "UNCALIBRATED", **asdict(self)}


def _destination(lat, lon, bearing_rad, distance_m):
    lat1, lon1 = np.radians(lat), np.radians(lon)
    d = distance_m / _R_EARTH_M
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(bearing_rad))
    lon2 = lon1 + np.arctan2(np.sin(bearing_rad) * np.sin(d) * np.cos(lat1),
                             np.cos(d) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), (np.degrees(lon2) + 180.0) % 360.0 - 180.0


def _bearing(lat, lon, lat_to, lon_to):
    lat1, lat2 = np.radians(lat), np.radians(lat_to)
    dl = np.radians(lon_to - lon)
    return np.arctan2(np.sin(dl) * np.cos(lat2), np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dl))


def cloud_top_level(temperature, bt):
    """Per column, the lowest level at or colder than ``bt`` (the first crossing from the ground).

    ``temperature`` is ``(nz, ...)`` bottom first, ``bt`` broadcasts against
    ``temperature[0]``.  A stratospheric level warmer than ``bt`` above the
    crossing is never chosen.  A column that never reaches ``bt`` takes its
    coldest level.
    """
    colder = temperature <= bt[None]
    first = np.argmax(colder, axis=0)
    return np.where(colder.any(axis=0), first, np.argmin(temperature, axis=0))


def scene_to_grid(scene, state, cfg: CloudConfig = CloudConfig()):
    """Window BT on the state's mass grid (K, NaN where no pixel), parallax-corrected for cold pixels.

    Each cell takes the mean of the pixels that fall in it; a cell finer than
    the imager with no pixel takes the nearest pixel's value.
    """
    from scipy.spatial import cKDTree
    from woof.obs.lightning import WrfGrid, _unit_vectors, cell_index

    bt = np.asarray(scene.values[cfg.window_nm], dtype=np.float64)
    lat, lon = np.asarray(scene.lat, dtype=np.float64), np.asarray(scene.lon, dtype=np.float64)
    vza = np.asarray(scene.view_zenith, dtype=np.float64)
    pidx = np.asarray(scene.platform_index)
    # a pixel with no attributed platform (-1) has no sub-satellite point to correct toward: dropped
    ok = (np.isfinite(bt) & np.isfinite(lat) & np.isfinite(lon) & (vza < cfg.max_view_zenith_deg)
          & (pidx >= 0))
    bt, lat, lon, vza, pidx = bt[ok], lat[ok], lon[ok], vza[ok], pidx[ok]

    # cloud-top height from the background column nearest each pixel (cold pixels only)
    ny, nx = state.lat.shape
    tree = cKDTree(_unit_vectors(state.lat.ravel(), state.lon.ravel()))
    _, flat = tree.query(_unit_vectors(lat, lon))
    jj, ii = flat // nx, flat % nx
    surface = (state.skin_temperature if state.skin_temperature is not None
               else state.temperature[0])[jj, ii]
    cold = bt < surface - cfg.clear_margin_k
    top = np.zeros_like(bt)
    if cold.any():
        tcol = state.temperature[:, jj[cold], ii[cold]]      # (nz, n)
        zcol = state.height[:, jj[cold], ii[cold]]
        k = cloud_top_level(tcol, bt[cold])
        top[cold] = zcol[k, np.arange(k.size)] - state.terrain[jj[cold], ii[cold]]
    # each pixel moves toward its own platform's sub-satellite point (a mosaic holds several)
    sub_lons = np.array([float(p.sub_longitude_deg) for p in scene.platforms] or [0.0])
    bearing = _bearing(lat, lon, 0.0, sub_lons[pidx])
    shift = np.maximum(top, 0.0) * np.tan(np.radians(vza))
    plat, plon = _destination(lat, lon, bearing, shift)

    if not state.dx_m > 0:
        raise ValueError("the state carries no grid spacing (DX)")
    grid = WrfGrid(state.lat, state.lon, state.dx_m, state.dy_m or state.dx_m)
    j, i = cell_index(grid, plat, plon)
    on = j >= 0
    sums = np.zeros((ny, nx))
    counts = np.zeros((ny, nx))
    np.add.at(sums, (j[on], i[on]), bt[on])
    np.add.at(counts, (j[on], i[on]), 1.0)
    out = np.where(counts > 0, sums / np.maximum(counts, 1.0), np.nan)
    empty = counts == 0
    if empty.any() and on.any():
        ptree = cKDTree(_unit_vectors(plat, plon))
        dist, near = ptree.query(_unit_vectors(state.lat[empty], state.lon[empty]))
        close = dist * _R_EARTH_M < 4000.0   # a 3 km imager pixel covers a sub-km cell
        vals = np.full(near.shape, np.nan)
        vals[close] = bt[near[close]]
        out[empty] = vals
    return out


def cloud_increments(state, bt_window, cfg: CloudConfig = CloudConfig()):
    """Increments (WRF names, kg/kg) and a receipt from the window BT on the grid."""
    from woof.da.lightning import saturation_mixing_ratio

    nz, ny, nx = state.qv.shape
    if bt_window.shape != (ny, nx):
        raise ValueError("window brightness temperature is not on the state's grid")
    qs = saturation_mixing_ratio(state.temperature, state.pressure)
    agl = state.height - state.terrain[None]
    seen = np.isfinite(bt_window)
    tsk = state.skin_temperature if state.skin_temperature is not None else state.temperature[0]
    clear = seen & (bt_window >= tsk - cfg.clear_margin_k)
    inc = {"QVAPOR": np.zeros_like(state.qv)}
    condensate = sum(state.hydrometeors.values()) if state.hydrometeors else np.zeros_like(state.qv)
    above = agl >= cfg.keep_below_m
    clear3 = clear[None] & above & (condensate * 1000.0 > cfg.clear_max_condensate_gkg)
    for name in HYDROMETEORS:
        if name in state.hydrometeors:
            inc[name] = np.where(clear3, -state.hydrometeors[name], 0.0)
    moist = clear[None] & above & (state.qv > cfg.rh_clear * qs)
    inc["QVAPOR"] += np.where(moist, cfg.rh_clear * qs - state.qv, 0.0)

    built = np.zeros((ny, nx), dtype=bool)
    build_note = "off"
    if cfg.build and "QICE" not in state.hydrometeors:
        build_note = "skipped: the state carries no QICE"
    elif cfg.build:
        build_note = "on"
        cold = seen & ~clear & (bt_window < cfg.build_colder_than_k)
        ice = sum(state.hydrometeors.get(n, 0.0) for n in ("QICE", "QSNOW", "QGRAUP"))
        ice = ice if isinstance(ice, np.ndarray) else np.zeros_like(state.qv)
        bt_safe = np.where(np.isfinite(bt_window), bt_window, -np.inf)
        k_top = cloud_top_level(state.temperature, bt_safe)          # (ny, nx)
        level = np.arange(nz)[:, None, None]
        band = (cold[None] & (level <= k_top[None])
                & (state.temperature <= bt_window[None] + cfg.build_depth_k))
        lacking = band & (ice * 1000.0 < cfg.build_if_model_ice_below_gkg)
        inc["QVAPOR"] += np.where(lacking & (state.qv < qs), qs - state.qv, 0.0)
        inc["QICE"] = inc.get("QICE", np.zeros_like(state.qv)) + np.where(
            lacking, cfg.build_qi_gkg / 1000.0, 0.0)
        built = lacking.any(axis=0)
    receipt = {
        "config": cfg.record(),
        "observed_columns": int(seen.sum()),
        "clear_columns": int(clear.sum()),
        "cleared_columns": int(clear3.any(axis=0).sum()),
        "removed_condensate_gkg_max": float(-min((v.min(initial=0.0) for k, v in inc.items() if k != "QVAPOR"),
                                                 default=0.0) * 1000.0),
        "built_columns": int(built.sum()),
        "build": build_note,
        "valid_time": str(state.time) + "Z",
    }
    return {k: v for k, v in inc.items() if np.any(v)}, receipt
