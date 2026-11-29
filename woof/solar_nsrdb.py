"""Irradiance verification against NREL's NSRDB, read from the public Icechunk store.

Store: ``s3://bkr/nsrdb/<store>.icechunk`` on https://data.source.coop (anonymous,
us-west-2, path style). It is a *virtual* store: the chunks are byte ranges into NREL's
HDF5 files in ``s3://nrel-pds-nsrdb/`` (anonymous). The default ``store`` is
``goes_full_disc_v4`` (GOES PSM v4, 2 km, 10 min, 2018-01-01..2025-12-31); ``msg_v4``,
``himawari8`` ... share the layout. Layout: root arrays over ``(time, gid)`` with chunks
``(2000, 500)``; ``time`` is float64 seconds since 1970 UTC with NaN on pad rows and a
boolean ``valid`` mask; ``latitude``/``longitude`` over ``gid``. A year with a different
chunk shape sits in a ``layout_*`` subgroup with its own ``time``/``valid``; those are read
too. Only the chunks a request touches are fetched.

Timestamp convention. NREL's NSRDB documentation states that timestamps are the
*midpoint* of the time interval (OSTI 1797378, "Evaluation of clear-sky and satellite-derived
irradiance data"; Sengupta et al. 2018, doi:10.1016/j.rser.2018.03.003 describe the satellite
product as an interval average, not an instantaneous sample), e.g. for the 30 min product a
10:00 stamp covers 09:45-10:15. NREL's GOES v4 download page lists the 10 min product but
states no convention of its own, so for the 10 min v4 files the midpoint reading (the ``:00``
stamp covers -5..+5 min) is an inference and has not been checked against the files. The
fetched series therefore carries ``time_semantics = "instant"`` (the nominal stamp, no
shift applied) and the attribute ``nsrdb_timestamp_convention``. ``score`` takes
``obs_time_offset`` to shift the observations if a different convention is wanted.

Series contract ``woof-solar.series.v1`` (model and observations): xarray/NetCDF with dims
``(time, site)``; coords ``time`` (datetime64[ns], UTC), ``site`` (string id),
``latitude``, ``longitude`` (over ``site``); variables in W m-2: ``ghi``, ``dni``, ``dhi``,
optional ``ghi_clear``, ``dni_clear``, ``dhi_clear``, ``air_temperature`` (degC),
``wind_speed`` (m s-1), ``power_ac`` (W); attribute ``time_semantics`` is ``"instant"`` or
``"interval_mean_ending"`` (the value at ``t`` is the mean over ``(t - dt, t]``).

Scoring rule (``score``): daylight only (cos zenith of the sun >= ``daylight_min_zenith_cos``
at the model time, or the window midpoint for interval means). ``mode="instant"`` matches
each model time to the observation at that exact time, or the nearest within ``tolerance``
(default exact). ``mode="interval_mean"`` averages the observations over each model window
``(t - dt, t]`` (``dt`` = model cadence) and needs at least ``min_coverage`` of the
expected samples. Without ``mode`` it follows the model's ``time_semantics``; a mode that
contradicts it is refused. Smart persistence (clear-sky index of the last daylight
observation at or before ``persistence_issue_time`` held constant, times the clear-sky
series) is only scored when the issue time is given or in ``model.attrs['init_time']``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import xarray as xr

SCHEMA = "woof-solar.series.v1"
SCORE_SCHEMA = "woof-solar.score.v1"
DEFAULT_STORE = "goes_full_disc_v4"
BUCKET = "bkr"
ENDPOINT = "https://data.source.coop"
REGION = "us-west-2"
SOURCE_URL = "s3://nrel-pds-nsrdb/"
CACHE_DIR = Path(os.environ.get("WOOF_NSRDB_CACHE", "~/.cache/woof/nsrdb")).expanduser()
NSRDB_VARIABLES = {
    "ghi": "global_horizontal_irradiance",
    "dni": "direct_normal_irradiance",
    "dhi": "diffuse_horizontal_irradiance",
    "ghi_clear": "clear_sky_global_horizontal_irradiance",
    "dni_clear": "clear_sky_direct_normal_irradiance",
    "dhi_clear": "clear_sky_diffuse_horizontal_irradiance",
    "air_temperature": "air_temperature",
    "wind_speed": "wind_speed",
}
DEFAULT_VARIABLES = tuple(NSRDB_VARIABLES)
UNITS = {"air_temperature": "degC", "wind_speed": "m s-1", "power_ac": "W"}
SERIES_VARIABLES = (*DEFAULT_VARIABLES, "power_ac")
CLEAR_OF = {"ghi": "ghi_clear", "dni": "dni_clear", "dhi": "dhi_clear"}
SCORED = ("ghi", "dni", "dhi", "power_ac")


class NsrdbError(ValueError):
    pass


# --------------------------------------------------------------------------- store access
def open_group(store=DEFAULT_STORE, *, local=None):
    """Read-only zarr group of the NSRDB store; ``local`` is a local Icechunk repo directory."""
    import icechunk
    import zarr

    if local is not None:
        repo = icechunk.Repository.open(icechunk.local_filesystem_storage(str(local)))
    else:
        storage = icechunk.s3_storage(bucket=BUCKET, prefix=f"nsrdb/{store}.icechunk",
                                      endpoint_url=ENDPOINT, anonymous=True, region=REGION,
                                      force_path_style=True)
        creds = icechunk.containers_credentials({SOURCE_URL: icechunk.s3_anonymous_credentials()})
        repo = icechunk.Repository.open(storage, authorize_virtual_chunk_access=creds)
    return zarr.open_group(repo.readonly_session("main").store, mode="r")


def _haversine_km(lat0, lon0, lat, lon):
    p0, p = math.radians(lat0), np.radians(lat.astype(np.float64))
    dl = np.radians(lon.astype(np.float64) - lon0)
    a = np.sin((p - p0) / 2) ** 2 + math.cos(p0) * np.cos(p) * np.sin(dl / 2) ** 2
    return 12742.0 * np.arcsin(np.sqrt(np.minimum(a, 1.0)))


def _gid_table(group, store, cache):
    n = group["latitude"].shape[0]
    head = np.asarray(group["latitude"][:4]), np.asarray(group["longitude"][-4:])
    finger = hashlib.sha256(json.dumps([store, n, head[0].tolist(), head[1].tolist()]).encode()).hexdigest()[:16]
    path = Path(cache) / f"{store}-gids.npz"
    if path.exists():
        with np.load(path) as z:
            if str(z["fingerprint"]) == finger:
                return z["lat"], z["lon"], z["gid"]
    step = 1_000_000
    lat = np.concatenate([np.asarray(group["latitude"][i:i + step]) for i in range(0, n, step)])
    lon = np.concatenate([np.asarray(group["longitude"][i:i + step]) for i in range(0, n, step)])
    gid = np.asarray(group["gid"][:]) if "gid" in group else np.arange(n)
    Path(cache).mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, lat=lat, lon=lon, gid=gid, fingerprint=np.array(finger))
    tmp.replace(path)
    return lat, lon, gid


def nearest_gids(lats, lons, store=DEFAULT_STORE, *, max_km=5.0, local=None, cache=None, group=None):
    """Nearest NSRDB pixel per site (great circle). Returns dict of arrays: index (position in
    the gid axis), gid, latitude, longitude, distance_km. Refuses a site farther than max_km."""
    lats, lons = np.atleast_1d(np.asarray(lats, float)), np.atleast_1d(np.asarray(lons, float))
    if lats.shape != lons.shape:
        raise NsrdbError("lats and lons must have the same shape")
    if np.any(np.abs(lats) > 90) or np.any(np.abs(lons) > 360):
        raise NsrdbError("site latitude/longitude out of range")
    group = group if group is not None else open_group(store, local=local)
    lat, lon, gid = _gid_table(group, store, CACHE_DIR if cache is None else cache)
    idx, dist = [], []
    for la, lo in zip(lats, lons):
        d = _haversine_km(la, lo, lat, lon)
        k = int(np.nanargmin(d))
        idx.append(k)
        dist.append(float(d[k]))
    idx, dist = np.array(idx), np.array(dist)
    far = np.flatnonzero(dist > max_km)
    if far.size:
        raise NsrdbError(f"site(s) {far.tolist()} are farther than {max_km} km from any {store} pixel "
                         f"(nearest {dist[far].round(1).tolist()} km)")
    return {"index": idx, "gid": gid[idx], "latitude": lat[idx], "longitude": lon[idx], "distance_km": dist}


def _groups(root):
    yield root
    for name in sorted(k for k, _ in root.groups() if k.startswith("layout_")):
        yield root[name]


def fetch_series(sites, start, end, variables=DEFAULT_VARIABLES, store=DEFAULT_STORE, *,
                 max_km=5.0, local=None, cache=None):
    """Observation Dataset (time, site) in the woof-solar.series.v1 contract.

    ``sites``: mapping name -> (lat, lon) or a sequence of (name, lat, lon). ``start``/``end``
    are UTC datetime64-like, inclusive (a date-only ``end`` string covers that whole day).
    Only valid (non-pad) rows inside the range are read."""
    items = list(sites.items()) if hasattr(sites, "items") else [(s[0], (s[1], s[2])) for s in sites]
    names = [str(n) for n, _ in items]
    if len(set(names)) != len(names) or not names:
        raise NsrdbError("site names must be unique and non-empty")
    unknown = [v for v in variables if v not in NSRDB_VARIABLES]
    if unknown:
        raise NsrdbError(f"unknown variables {unknown}; known: {sorted(NSRDB_VARIABLES)}")
    t0, t1 = _parse_time(start), _parse_time(end, end_of_day=True)
    if t1 < t0:
        raise NsrdbError("end is before start")
    root = open_group(store, local=local)
    near = nearest_gids([la for _, (la, _) in items], [lo for _, (_, lo) in items], store,
                        max_km=max_km, group=root, cache=cache)
    uniq, inverse = np.unique(near["index"], return_inverse=True)
    times, cols = [], {v: [] for v in variables}
    for g in _groups(root):
        t, valid = np.asarray(g["time"][:], float), np.asarray(g["valid"][:], bool)
        ok = valid & np.isfinite(t)
        sec = np.where(ok, t, np.nan)
        keep = ok & (sec >= t0.astype("datetime64[s]").astype(float)) & (sec <= t1.astype("datetime64[s]").astype(float))
        rows = np.flatnonzero(keep)
        if rows.size == 0:
            continue
        for a, b in _runs(rows):
            times.append(sec[a:b])
            for v in variables:
                name = NSRDB_VARIABLES[v]
                if name in g:
                    block = np.asarray(g[name].oindex[a:b, uniq], dtype=np.float32)
                else:
                    block = np.full((b - a, uniq.size), np.nan, np.float32)
                cols[v].append(block[:, inverse])
    if not times:
        raise NsrdbError(f"no valid rows of {store} between {t0} and {t1}")
    tt = np.concatenate(times)
    order = np.argsort(tt, kind="stable")
    tt = tt[order]
    if np.any(np.diff(tt) == 0):
        raise NsrdbError(f"{store}: duplicate time rows")
    ds = xr.Dataset(
        {v: (("time", "site"), np.concatenate(cols[v])[order],
             {"units": UNITS.get(v, "W m-2"), "nsrdb_name": NSRDB_VARIABLES[v]}) for v in variables},
        coords={"time": (tt * 1e9).astype("int64").astype("datetime64[ns]"),
                "site": np.array(names, dtype=object),
                "latitude": ("site", np.array([la for _, (la, _) in items])),
                "longitude": ("site", np.array([lo for _, (_, lo) in items])),
                "nsrdb_gid": ("site", near["gid"]),
                "pixel_latitude": ("site", near["latitude"]),
                "pixel_longitude": ("site", near["longitude"]),
                "pixel_distance_km": ("site", near["distance_km"])},
        attrs={"schema": SCHEMA, "time_semantics": "instant", "source": f"NREL NSRDB {store} via {BUCKET}/nsrdb",
               "nsrdb_timestamp_convention": "interval_midpoint_per_NREL_docs_unverified_for_v4_10min; no shift applied"})
    return validate_series(ds)


def _runs(rows):
    cut = np.flatnonzero(np.diff(rows) != 1) + 1
    for part in np.split(rows, cut):
        yield int(part[0]), int(part[-1]) + 1


def _parse_time(x, end_of_day=False):
    if isinstance(x, str) and end_of_day and len(x) == 10:
        return np.datetime64(x, "D").astype("datetime64[s]") + np.timedelta64(86399, "s")
    return np.datetime64(x, "s")


# --------------------------------------------------------------------------- contract
def validate_series(ds):
    """Raise NsrdbError unless ``ds`` satisfies woof-solar.series.v1; returns ds."""
    bad = []
    if set(ds.dims) != {"time", "site"}:
        bad.append(f"dims must be (time, site), got {tuple(ds.dims)}")
    for c in ("time", "site", "latitude", "longitude"):
        if c not in ds.coords:
            bad.append(f"missing coord {c}")
    if "time" in ds.coords:
        t = ds["time"]
        if t.dtype != np.dtype("datetime64[ns]"):
            bad.append("time must be datetime64[ns] (UTC)")
        elif t.size > 1 and not np.all(np.diff(t.values).astype("int64") > 0):
            bad.append("time must be strictly increasing")
    if "site" in ds.coords:
        if len(set(ds["site"].values.tolist())) != ds.sizes.get("site", 0):
            bad.append("site ids must be unique")
        if not all(isinstance(s, str) for s in ds["site"].values.tolist()):
            bad.append("site ids must be strings")
    if ds.attrs.get("time_semantics") not in ("instant", "interval_mean_ending"):
        bad.append("attrs['time_semantics'] must be 'instant' or 'interval_mean_ending'")
    present = [v for v in ds.data_vars if v in SERIES_VARIABLES]
    if not present:
        bad.append(f"no contract variable present ({SERIES_VARIABLES})")
    for v in ds.data_vars:
        if v not in SERIES_VARIABLES:
            bad.append(f"unknown variable {v}")
        elif ds[v].dims != ("time", "site"):
            bad.append(f"{v} dims must be (time, site)")
    if bad:
        raise NsrdbError("not a woof-solar.series.v1 dataset: " + "; ".join(bad))
    return ds


# --------------------------------------------------------------------------- solar geometry
def cos_zenith(time, lat, lon):
    """cos(solar zenith), NOAA general solar position equations (no refraction).
    ``time`` datetime64 array (T,), lat/lon degrees (S,); returns (T, S)."""
    t = np.asarray(time, "datetime64[ns]")
    day = t.astype("datetime64[D]")
    hours = (t - day).astype("timedelta64[ns]").astype(np.float64) / 3.6e12
    doy = (day - day.astype("datetime64[Y]")).astype(np.float64) + 1.0
    year = day.astype("datetime64[Y]").astype(int) + 1970
    ndays = np.where((year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0)), 366.0, 365.0)
    g = 2 * np.pi / ndays * (doy - 1 + (hours - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    lat, lon = np.radians(np.asarray(lat, float))[None, :], np.asarray(lon, float)[None, :]
    tst = hours[:, None] * 60 + eqt[:, None] + 4 * lon
    ha = np.radians(tst / 4 - 180)
    return np.sin(lat) * np.sin(decl)[:, None] + np.cos(lat) * np.cos(decl)[:, None] * np.cos(ha)


# --------------------------------------------------------------------------- scoring
def _metrics(m, o, t_step_ok=None):
    n = int(m.size)
    if n == 0:
        return {"n": 0}
    e = m - o
    mo = float(o.mean())
    out = {"n": n, "mean_obs": mo, "mean_model": float(m.mean()), "bias": float(e.mean()),
           "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean()))}
    for k in ("bias", "mae", "rmse"):
        out["n" + k] = out[k] / mo if mo > 0 else None
    out["corr"] = float(np.corrcoef(m, o)[0, 1]) if n > 2 and m.std() > 0 and o.std() > 0 else None
    return out


def _ramp(diffs):
    return None if diffs.size == 0 else float(np.sqrt((diffs ** 2).mean()))


def _align(mt, ot, ov, mode, dt, tolerance, min_coverage):
    """Observations ov (To, S) aligned to model times mt: returns (To_aligned (Tm, S), ok (Tm,))."""
    if mode == "instant":
        pos = np.searchsorted(ot, mt)
        lo, hi = np.clip(pos - 1, 0, ot.size - 1), np.clip(pos, 0, ot.size - 1)
        pick = np.where(np.abs(ot[lo] - mt) <= np.abs(ot[hi] - mt), lo, hi)
        ok = np.abs(ot[pick] - mt) <= tolerance
        return ov[pick], ok
    odt = np.median(np.diff(ot)) if ot.size > 1 else dt
    expected = max(int(round(dt / odt)), 1)
    need = max(int(math.ceil(min_coverage * expected)), 1)
    lo, hi = np.searchsorted(ot, mt - dt, side="right"), np.searchsorted(ot, mt, side="right")
    fin = np.isfinite(ov)
    cs = np.vstack([np.zeros((1, ov.shape[1])), np.cumsum(np.where(fin, ov, 0.0), axis=0)])
    cn = np.vstack([np.zeros((1, ov.shape[1]), int), np.cumsum(fin, axis=0)])
    cnt, tot = cn[hi] - cn[lo], cs[hi] - cs[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt >= need, tot / np.maximum(cnt, 1), np.nan)
    return mean, np.ones(mt.size, bool)


def score(model, obs, *, mode=None, tolerance="0s", daylight_min_zenith_cos=0.1, min_coverage=0.5,
          variables=None, persistence_issue_time=None, obs_time_offset="0s"):
    """Verify ``model`` against ``obs`` (both woof-solar.series.v1). Tidy JSON-able dict."""
    validate_series(model)
    validate_series(obs)
    sem = model.attrs["time_semantics"]
    implied = "instant" if sem == "instant" else "interval_mean"
    mode = mode or implied
    if mode not in ("instant", "interval_mean"):
        raise NsrdbError("mode must be 'instant' or 'interval_mean'")
    if mode != implied:
        raise NsrdbError(f"mode={mode!r} contradicts the model's time_semantics={sem!r}")
    sites = [s for s in model["site"].values.tolist() if s in set(obs["site"].values.tolist())]
    if not sites:
        raise NsrdbError("model and obs share no site ids")
    model, obs = model.sel(site=sites), obs.sel(site=sites)
    mt = model["time"].values
    if mt.size < 1 or (mode == "interval_mean" and mt.size < 2):
        raise NsrdbError("interval_mean needs at least two model times to know the window")
    ref = mt[0].astype("datetime64[ns]")
    sec = lambda a: (np.asarray(a, "datetime64[ns]") - ref).astype("int64") / 1e9  # noqa: E731
    mts = sec(mt)
    ots = sec(obs["time"].values + np.timedelta64(int(pd_seconds(obs_time_offset) * 1e9), "ns"))
    dt = float(np.median(np.diff(mts))) if mts.size > 1 else 0.0
    tol = pd_seconds(tolerance)
    cosz_t = mt if mode == "instant" else mt - np.timedelta64(int(dt * 1e9 / 2), "ns")
    cz = cos_zenith(cosz_t, model["latitude"].values, model["longitude"].values)
    day = cz >= daylight_min_zenith_cos
    names = variables or [v for v in SCORED if v in model and v in obs]
    if not names:
        raise NsrdbError("no shared scored variable")
    issue = persistence_issue_time or model.attrs.get("init_time")
    issue_s = float(sec(np.datetime64(issue, "ns"))) if issue is not None else None
    result = {"schema": SCORE_SCHEMA, "mode": mode, "daylight_min_zenith_cos": daylight_min_zenith_cos,
              "tolerance_s": tol, "min_coverage": min_coverage, "n_sites": len(sites), "sites": sites,
              "time_start": str(mt[0]), "time_end": str(mt[-1]), "model_dt_s": dt, "variables": {}}
    for v in names:
        mv = model[v].values.astype(float)
        ov, ok = _align(mts, ots, obs[v].values.astype(float), mode, dt, tol, min_coverage)
        use = day & ok[:, None] & np.isfinite(mv) & np.isfinite(ov)
        entry = {"pooled": _metrics(mv[use], ov[use]), "by_site": {}}
        # ramps: consecutive model steps both scored
        pair = use[1:] & use[:-1] & (np.diff(mts) == dt)[:, None]
        dm, do = np.diff(mv, axis=0), np.diff(ov, axis=0)
        entry["pooled"]["ramp_rmse"] = _ramp((dm - do)[pair])
        entry["pooled"]["ramp_rmse_obs"] = _ramp(do[pair])
        persist = None
        if v in CLEAR_OF and issue_s is not None:
            persist = _persistence(v, model, obs, mts, ots, mode, dt, tol, min_coverage, issue_s, day)
        for j, s in enumerate(sites):
            u = use[:, j]
            m = _metrics(mv[u, j], ov[u, j])
            p = pair[:, j]
            m["ramp_rmse"] = _ramp((dm - do)[p, j])
            m["ramp_rmse_obs"] = _ramp(do[p, j])
            entry["by_site"][s] = m
        if persist is not None:
            pf, pu = persist
            u = use & pu
            both = {"n": int(u.sum())}
            if both["n"]:
                rm = float(np.sqrt(((mv[u] - ov[u]) ** 2).mean()))
                rp = float(np.sqrt(((pf[u] - ov[u]) ** 2).mean()))
                both.update(rmse_model=rm, rmse_persistence=rp, skill=(1 - rm / rp) if rp > 0 else None)
            entry["pooled"]["smart_persistence"] = both
        elif v in CLEAR_OF:
            entry["pooled"]["smart_persistence"] = None
        result["variables"][v] = entry
    return _jsonable(result)


def _persistence(v, model, obs, mts, ots, mode, dt, tol, min_cov, issue_s, day):
    ck = CLEAR_OF[v]
    if ck not in obs:
        return None
    ov_t, oc_t = obs[v].values.astype(float), obs[ck].values.astype(float)
    cl_m, _ = _align(mts, ots, oc_t, mode, dt, tol, min_cov)
    cz = cos_zenith(obs["time"].values, obs["latitude"].values, obs["longitude"].values)
    kt = np.where((oc_t > 20) & (cz >= 0.1), ov_t / np.where(oc_t > 0, oc_t, np.nan), np.nan)
    before = np.flatnonzero(ots <= issue_s)
    pf = np.full(cl_m.shape, np.nan)
    if before.size:
        for j in range(kt.shape[1]):
            good = before[np.isfinite(kt[before, j])]
            if good.size and issue_s - ots[good[-1]] <= 3 * 3600:
                pf[:, j] = kt[good[-1], j] * cl_m[:, j]
    pu = (mts > issue_s)[:, None] & np.isfinite(pf)
    return pf, pu


def pd_seconds(x):
    return float(_td(x).astype('timedelta64[ns]').astype('int64')) / 1e9


def _td(x):
    if isinstance(x, (int, float)):
        return np.timedelta64(int(x * 1e9), "ns")
    if isinstance(x, np.timedelta64):
        return x
    num = "".join(c for c in x if c in "0123456789.-")
    unit = x[len(num):].strip() or "s"
    scale = {"s": 1, "min": 60, "m": 60, "h": 3600}[unit]
    return np.timedelta64(int(float(num) * scale * 1e9), "ns")


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


# --------------------------------------------------------------------------- CLI
def read_sites(path):
    import csv
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"name", "lat", "lon"} <= set(rows[0]):
        raise NsrdbError("sites CSV needs columns name,lat,lon")
    return {r["name"].strip(): (float(r["lat"]), float(r["lon"])) for r in rows}


def cli_nsrdb(args):
    ds = fetch_series(read_sites(args.sites), args.start, args.end, store=args.store)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(args.out)
    print(f"{args.out}: {ds.sizes['time']} times x {ds.sizes['site']} sites")
    return 0


def cli_score(args):
    model, obs = xr.load_dataset(args.model), xr.load_dataset(args.obs)
    for d in (model, obs):
        d["site"] = d["site"].astype(object)
    res = score(model, obs, mode=args.mode)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(args.out)
    return 0
