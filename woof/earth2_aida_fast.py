"""AIDA's CPU stages, threaded or moved to the GPU, with word-identical results (``WOOF_AIDA_HOST=fast``).

AIDA (WindBorne's weathermesh-5c, through Earth2Studio) spends most of an analysis outside its
network: it packs the observations, prepares the background and turns the decoder's output into
physical units in single-threaded numpy. :func:`install` replaces those stages in the pinned runtime:

* each source's reports are packed by the runtime's own functions, one thread per source; GPS-RO
  profiles are grouped by one stable sort instead of a dictionary;
* the background's normalization, level interpolation, clamp and fp16 rounding run on the GPU. They
  are single fp32 operations, which round alike in numpy and on CUDA (see :func:`divide`). ``log`` and
  ``exp`` of humidity do not, and stay in numpy;
* the analysis is made physical on the GPU, where the wrapper returns it anyway.

CUDA only, as AIDA itself is. Loaded into the Earth2Studio interpreter by file path, like
``healda_torch.py``: it imports nothing from woof. The replaced functions follow weathermesh-5c 0.1.0
(WindBorne Systems, Apache-2.0) and Earth2Studio 1.0.0 (NVIDIA, Apache-2.0).
"""
from __future__ import annotations

import functools
import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import torch

RUNTIME_VERSION = "0.1.0"
WORKERS = min(16, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 8)


def divide(values, by):
    """True fp32 division: CUDA turns ``tensor / number`` into a product with the reciprocal."""
    return values / torch.tensor(float(by), dtype=torch.float32, device=values.device)


# ---------------------------------------------------------------- observations

def cached_surface_value(plain):
    """``_surface_value`` (decimal rounding through text) once per distinct value."""
    kept = functools.lru_cache(maxsize=1 << 20)(plain)

    def value(v, *, scale=1, offset=0, digits=1):
        # NaN never equals itself, and 0.0 == -0.0 although their texts differ
        return (kept if v == v and v != 0 else plain)(v, scale=scale, offset=offset, digits=digits)
    return value


def pack_gpsro(fields, times, hours):
    """``weathermesh5c.observations._gpsro``: profiles on 300 altitudes, grouped by a stable sort."""
    from weathermesh5c.ingest.process import _fit_bending_angle, _fit_refractivity, _nearest
    from weathermesh5c.ingest.sources import SOURCES
    dtype = SOURCES["gpsro"].dtype
    identifiers = np.asarray(fields["profile_id"])
    altitude = np.arange(0, 30_000, 100)
    order = np.argsort(identifiers, kind="stable")
    cuts = np.flatnonzero(np.diff(identifiers[order])) + 1
    groups = sorted(np.split(order, cuts), key=lambda rows: rows[0]) if len(order) else []
    height = np.asarray(fields["elev"])
    r_all = _fit_refractivity(height, np.asarray(fields["gps_refractivity"]).copy())
    b_all = _fit_bending_angle(height, np.asarray(fields["gps"]).copy())
    lat_all, lon_all = np.asarray(fields["lat"]), np.asarray(fields["lon"])
    lon_all = np.where(lon_all > 180, lon_all - 360, lon_all)
    good = (np.isfinite(height) & np.isfinite(r_all) & np.isfinite(b_all)
            & np.isfinite(lat_all) & np.isfinite(lon_all))
    good &= ~((height >= 0) & (height <= 30_000) & ((np.abs(r_all) > 5) | (np.abs(b_all) > 4.5)))
    confidence = np.asarray(fields["confidence"]) if "confidence" in fields else None
    relative_all = (times - hours) / np.timedelta64(1, "h")
    kept_hours, rows_out, columns = [], [], []
    for rows in groups:
        first = rows[0]
        if confidence is not None and (not np.isfinite(confidence[first]) or int(confidence[first]) == 0):
            continue
        chosen = rows[good[rows]]
        if chosen.size < 2:
            continue
        chosen = chosen[np.argsort(height[chosen])]
        h, r, b, lat, lon = (np.asarray(v[chosen], dtype=np.float16)
                             for v in (height, r_all, b_all, lat_all, lon_all))
        columns.append((np.interp(altitude, h, r, left=np.nan, right=np.nan),
                        np.interp(altitude, h, b, left=np.nan, right=np.nan),
                        _nearest(altitude, h, lat), _nearest(altitude, h, lon)))
        rows_out.append(float(relative_all[first]))
        kept_hours.append(hours[first])
    if not columns:
        return []
    r, b, lat, lon = (np.stack(part) for part in zip(*columns))
    latdec, latint = np.modf(lat)
    londec, lonint = np.modf(lon)
    relative = np.broadcast_to(np.asarray(rows_out)[:, None], r.shape)
    raw = np.stack((relative, latint, latdec, lonint, londec, np.nan_to_num(r), np.nan_to_num(b),
                    np.isfinite(r) & np.isfinite(b)), axis=-1).astype(dtype)
    kept_hours = np.asarray(kept_hours)
    return [(datetime.fromtimestamp(int(hour.astype("datetime64[s]").astype(np.int64)), timezone.utc),
             raw[kept_hours == hour]) for hour in np.unique(kept_hours)]


def pack_frames(runtime, sources, frames, outer, pool):
    """``[_pack(runtime, source, frame)]`` with each source, and each hour's deduplication, on a thread."""
    import pandas as pd
    from earth2studio.models.da import aida as wrapper
    from weathermesh5c.ingest.storage import _deduplicate
    from weathermesh5c.observations import pack_observations

    def cut(source, frame):
        if frame is None or frame.empty or source not in runtime.observation_sources:
            return []
        if not isinstance(frame, pd.DataFrame):
            attrs = frame.attrs
            frame = frame.to_pandas(arrow_type=True)
            frame.attrs = attrs
        return [(hour, values) for hour, values in
                sorted(pack_observations(source, wrapper._reports(source, frame)), key=lambda item: item[0])
                if len(values)]

    def unique(item):
        return item[0], _deduplicate(item[1], np.zeros(len(item[1])))[0]

    cuts = [outer.submit(cut, source, frame) for source, frame in zip(sources, frames, strict=True)]
    return [list(pool.map(unique, job.result())) for job in cuts]


# ------------------------------------------------------------------ background

def background_fields(runtime, x, sst):
    """The checks and selection of Earth2Studio's ``_backgrounds``; yields (columns, sst plane)."""
    from earth2studio.models.px import weathermesh5c as px
    px.handshake_nonempty(x)
    xs, ss = px._inputs(runtime)
    px._validate(x, xs)
    px._validate(sst, ss)
    if x.dims[:-4] != sst.dims[:-4] or any(not np.array_equal(x[d], sst[d]) for d in x.dims[:-4]):
        raise ValueError("IFS and SST leading coordinates must match")
    if not np.array_equal(x.lead_time, sst.lead_time):
        raise ValueError("IFS and SST valid times must match")
    lat, lon = runtime.input_latitudes, runtime.input_longitudes
    # A contiguous selection is a view; xarray's pointwise one copies gigabytes
    n, m = len(lat), len(lon)
    if np.array_equal(x.lat.values[:n], lat) and np.array_equal(x.lon.values[:m], lon):
        selected = x.isel(lat=slice(0, n), lon=slice(0, m))
    else:
        selected = x.sel(lat=lat, lon=lon)
    data = selected.e2s.as_numpy().values
    data = data.reshape(-1, len(runtime.input_variables), n, m)
    oceans = sst.e2s.as_numpy().values.reshape(-1, sst.sizes["lat"], sst.sizes["lon"])
    for index, values in enumerate(data):
        yield dict(zip(runtime.input_variables, values)), oceans[index]


def prepare_background(runtime, columns, ocean, sst_lat, sst_lon, pool, clamp=13.0):
    """``build_background`` on the runtime's device: (lat, lon, channel) float16."""
    from weathermesh5c import inference as wm
    from weathermesh5c.background import prepare as p
    device = runtime.device
    sst_job = pool.submit(runtime.prepare_sst, ocean, sst_lat, sst_lon)
    norms = p._norms()

    def plane(values):
        return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(device)

    # Humidity is interpolated in the logarithm, whose rounding is numpy's
    q = {level: np.asarray(columns[f"q{level}"], dtype=np.float32) for level in wm.OPEN_LEVELS}
    missing = [level for level in p.MODEL_LEVELS if level not in q]
    humidity = {level: pool.submit(p._interpolate_level, q, level, logarithmic_values=True) for level in missing}
    channels = []
    for name, parameter in wm.PRESSURE_INPUTS.items():
        levels = {level: plane(columns[f"{name}{level}"]) for level in wm.OPEN_LEVELS}
        norm = norms[parameter]
        for target in missing:
            if parameter == "133_q":
                levels[target] = plane(humidity[target].result())
                continue
            known = sorted(levels)
            upper = known[int(np.searchsorted(known, target))]
            lower = known[int(np.searchsorted(known, target)) - 1]
            weight = float(np.float32(math.log(target / lower) / math.log(upper / lower)))
            levels[target] = levels[lower] + (levels[upper] - levels[lower]) * weight
        half = {}
        for level in p.MODEL_LEVELS:
            index = norms["levels"].index(level)
            half[level] = divide(levels[level] - float(norm["mean"][index]), norm["std"][index]).half()
        for level in p.ENCODER_LEVELS:
            if level in half:
                channels.append(half[level].clamp(-clamp, clamp))
                continue
            above = int(np.searchsorted(p.MODEL_LEVELS, level))
            lower, upper = p.MODEL_LEVELS[above - 1], p.MODEL_LEVELS[above]
            weight = (level - lower) / (upper - lower)
            value = (half[lower].float() * (1 - weight)).half() + (half[upper].float() * weight).half()
            channels.append(value.clamp(-clamp, clamp))
    surface = {parameter: plane(columns[name]) for name, parameter in wm.SURFACE_INPUTS.items()}

    def normal(values, norm):
        return divide(values - float(norm["mean"]), norm["std"])

    for variable in (*p.CORE_SURFACE_VARS, *p.EXTRA_SURFACE_VARS):
        channels.append(normal(surface[variable], norms[variable]).clamp(-clamp, clamp).half())
    oisst = plane(sst_job.result())
    candidate = torch.where(torch.isfinite(oisst), oisst, surface["skt"])
    sea = torch.where(surface["lsm"] < 0.5, candidate, torch.nan)
    channels.append(torch.nan_to_num(normal(sea, norms["034_sstk"]), nan=0.0).clamp(-clamp, clamp).half())
    channels.extend(torch.zeros_like(channels[-1]) for _ in range(4))
    background = torch.stack(channels, dim=-1)
    if background.shape[-1] != p.BACKGROUND_CHANNELS or not bool(torch.isfinite(background).all()):
        raise ValueError("Prepared background has a wrong channel count or non-finite values")
    return background


# ---------------------------------------------------------------------- output

@torch.inference_mode()
def decode(runtime, latent, *, pressure=True):
    """``Inference.decode`` on the device: (frame, variable, lat, lon) float32."""
    from weathermesh5c import inference as wm
    from weathermesh5c.ensemble import decode_products_for_transfer
    means = torch.from_numpy(runtime._transform.global_means).to(runtime.device)
    scales = torch.from_numpy(runtime._transform.global_standard_deviations).to(runtime.device)
    frames = []
    for frame in latent:
        with runtime._autocast():
            decoded = decode_products_for_transfer(
                runtime._model, frame.unsqueeze(0).to(runtime.device).clone(), include_pressure=pressure)
        raw = decoded.surface[0].float()
        count = raw.shape[-1]
        rain = wm.SURFACE_VARIABLES.index("tp:sum:3h")
        physical = raw * scales[-count:] + means[-count:]
        winds = [torch.sqrt(torch.square(physical[..., i]) + torch.square(physical[..., i + 1])) for i in (0, 5)]
        physical[..., rain] = divide(raw[..., rain] + 0.0, 1000.0)
        parts = [torch.cat((physical, torch.stack(winds, dim=-1)), dim=-1)]
        if pressure:
            levels = decoded.pressure[0].float()
            n = levels.shape[-1]
            if n != len(means) - count:
                raise ValueError(f"Pressure product has {n} channels; expected {len(means) - count}")
            parts.insert(0, (levels + 0.0) * scales[:n] + means[:n])
        out = torch.cat(parts, dim=-1).permute(2, 0, 1).contiguous()
        if not bool(torch.isfinite(out).all()):
            raise ValueError("Forecast contains non-finite values")
        frames.append(out)
    return torch.stack(frames)


def _decode(runtime, latent, layout, variables, seed=0, position=0):
    from earth2studio.models.px import weathermesh5c as px
    from weathermesh5c.inference import SURFACE_VARIABLES
    pressure = any(name in runtime.pressure_variables for name in variables)
    available = runtime.variables if pressure else SURFACE_VARIABLES
    values = decode(runtime, latent, pressure=pressure)
    index = [available.index(v) for v in variables]
    if index != list(range(values.shape[1])):
        values = values[:, index]
    y = px.from_torch(values.reshape(layout.shape), layout)
    coordinates = {dim: y[dim].values.copy() for dim in y.dims[:-3]}
    return y, px._State(latent, seed, position, coordinates)


# --------------------------------------------------------------------- install

def _latent(self, background, sst, frames):
    """``AIDA._latent`` with the stages above. ``wrapper._prepare_packed`` is looked up per call: woof's
    runner replaces it off the hour (``_aida_windows``)."""
    from earth2studio.models.da import aida as wrapper
    runtime, steps, values = self._runtime, self.assimilation_steps, []
    # Tasks that wait for others sit in ``outer`` (one worker each); ``pool`` runs only leaf tasks
    with (ThreadPoolExecutor(1 + len(wrapper.SOURCES)) as outer, ThreadPoolExecutor(WORKERS) as pool):
        packed_job = outer.submit(pack_frames, runtime, wrapper.SOURCES, frames, outer, pool)
        prepared = [prepare_background(runtime, columns, ocean, sst.lat.values, sst.lon.values, pool)
                    for columns, ocean in background_fields(runtime, background, sst)]
        packed = packed_job.result()
        seed = self._seed + self._position
        with self._sampling(seed):
            for fields, time in zip(prepared, wrapper._times(background), strict=True):
                analysis = time + timedelta(hours=3 * steps)
                cycles = {hour: {source: wrapper._prepare_packed(runtime, source, hours, analysis + timedelta(hours=hour),
                                                                self.max_observations)
                                 for source, hours in zip(wrapper.SOURCES, packed, strict=True)}
                          for hour in range(-3 * (steps - 1), 1, 3)}
                values.append(runtime.assimilate(fields, analysis, cycles))
    self._position += 1
    return torch.cat(values), seed


def install(device):
    """Swap the replacements into the imported Earth2Studio and weathermesh-5c; returns the receipt's record."""
    from importlib.metadata import version
    if device != "cuda":
        raise RuntimeError(f"WOOF_AIDA_HOST=fast: AIDA and its fast CPU stages run only on CUDA, not on {device}")
    installed = version("weathermesh-5c")
    if installed != RUNTIME_VERSION:
        raise RuntimeError(f"WOOF_AIDA_HOST=fast replaces parts of weathermesh-5c {RUNTIME_VERSION}; the installed "
                           f"runtime is {installed}. Unset WOOF_AIDA_HOST to use its own stages")
    from earth2studio.models.da import aida as wrapper
    from weathermesh5c import observations
    if observations._gpsro is not pack_gpsro:
        observations._surface_value = cached_surface_value(observations._surface_value)
        observations._gpsro = pack_gpsro
    wrapper.AIDA._latent = _latent
    wrapper._decode = _decode
    return {"host_stages": "fast", "runtime": installed}
