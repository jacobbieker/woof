"""MTG observations for the 4dvar engine (fork; reconciliation plan item R5, user decisions D3 and D5).

Outside the Americas GOES sees nothing, so the 4dvar engine's two satellite terms take Meteosat Third Generation
instead.  Both builders read the Source Cooperative ``bkr/geo`` Icechunk stores (anonymous, read-only; a local
mirror through ``$WOOF_GEO_ROOT``) and write the npz files the engine's loaders read:

``li``
    MTG Lightning Imager L2 flashes (LI-2-LFL, store ``mtg_li_l2``, group ``lfl``) as flash extent density on a
    10 km grid in 5-minute bins: the GLM term's file (``bin_start_epoch``, ``fed_5min_10km``, ``lat_centers``,
    ``lon_centers``), written as ``mtg_li_fed_<t0>.npz``.  LFL gives each flash one radiance-weighted centroid
    and a footprint (a count of LI pixels, :func:`footprint_km2`), not a shape, so a flash lights every cell within
    the radius of a disc of its footprint's area (and always its centroid's cell), once per bin.  No confidence
    filter by default: ``flash_filter_confidence`` is 0 for most flashes in the store (``--min-confidence``).

``fci-wv``
    MTG FCI clear-sky water-vapour brightness temperatures (store ``mtg_2000m`` through
    :func:`woof.obs.geo_icechunk.read_fci_scene`): WV 6.3 and 7.3 micron with the 10.5 micron window, every
    FCI repeat cycle in the window, written as ``mtg_fci_wv_<t0>.npz`` (``slots``, ``slot_epoch``, ``lat``,
    ``lon``, ``tb_wv63``, ``tb_wv73``, ``tb_ir105``, ``box_mask``, ``clear_sky_mask``).  The clear-sky mask here
    removes only cold cloud (10.5 micron at or above :data:`CLEAR_IR105_MIN_K`); the engine's loader also
    screens against the background (see ``runner._load_fci_wv_closest``).

``fit-wv``
    The FCI proxy's coefficients.  The engine's water-vapour term is a proxy, not radiative transfer (D5: no CRTM
    inside RDA): ``Tb = mean over a pressure layer of (T - a ln RH) + bias``.  Upstream fitted ``a`` and the
    layers for GOES ABI; this fits them for FCI from an FCI file and a background on the run's mesh: for each
    channel and each candidate layer it solves ``Tb_obs - mean(T) = -a mean(ln RH) + b`` by least squares over
    the clear pixels and keeps the layer with the smallest residual.
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import json
import math

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..errors import MissingDataError, RefusedInputError

LI_STORE = "mtg_li_l2"
#: LI L2 times are seconds since 2000-01-01 00:00 UTC.
LI_EPOCH_UNIX = 946684800.0
FED_BIN_S = 300.0
FED_CELL_KM = 10.0
FCI_REPEAT_MIN = 10
FCI_CHANNELS = ("6200", "7330", "10400")          # FCI WV 6.3, WV 7.3 and IR 10.5 (woof.obs.geo_icechunk names)
CLEAR_IR105_MIN_K = 250.0
KM_PER_DEG = 111.195
#: LI's pixel at the sub-satellite point (km); LFL's ``flash_footprint`` counts pixels (no units in the files;
#: its values run 1 to a few hundred), so a footprint's area is pixels x this squared, stretched by the view angle.
LI_PIXEL_KM_SSP = 4.5
MTG_SUB_LON = 0.0
_RE_KM, _GEO_R_KM = 6371.0, 42164.0


def footprint_km2(pixels: np.ndarray, lat: np.ndarray, lon: np.ndarray, sub_lon: float = MTG_SUB_LON) -> np.ndarray:
    """LI footprint pixels as km2: the nadir pixel area over the cosine of the satellite zenith angle."""
    cos_g = np.cos(np.radians(lat)) * np.cos(np.radians(lon - sub_lon))
    sin_g = np.sqrt(np.clip(1.0 - cos_g * cos_g, 0.0, 1.0))
    vza = np.arctan2(sin_g, cos_g - _RE_KM / _GEO_R_KM)
    return np.asarray(pixels, np.float64) * LI_PIXEL_KM_SSP ** 2 / np.maximum(0.2, np.cos(vza))


def _utc(s: str) -> dt.datetime:
    """ISO times, and the LI store's compact ``YYYYMMDDhhmmss``."""
    s = s.strip()
    if len(s) == 14 and s.isdigit():
        return dt.datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def _bounds(s: str) -> Tuple[float, float, float, float]:
    try:
        w, e, so, n = (float(v) for v in s.split(","))
    except Exception as exc:
        raise RefusedInputError(f"INVALID --bounds {s!r}: expected W,E,S,N") from exc
    if not (w < e and so < n):
        raise RefusedInputError(f"INVALID --bounds {s!r}: expected W < E and S < N")
    return w, e, so, n


# ----------------------------------------------------------------------------------------------------- LI flashes
def _open_li_group(group: str, root: Optional[str] = None):
    try:
        import icechunk
        import zarr
    except ImportError:
        raise MissingDataError("the MTG builders need icechunk and zarr (pip install icechunk zarr)") from None
    from woof.obs import geo_icechunk as gi

    root = root or gi.default_root()
    if root.startswith("s3://"):
        bucket, _, prefix = root[len("s3://"):].partition("/")
        storage = icechunk.s3_storage(bucket=bucket, prefix=f"{prefix}/{LI_STORE}.icechunk".lstrip("/"),
                                      region=gi.REGION, anonymous=True)
    else:
        storage = icechunk.local_filesystem_storage(str(Path(root) / f"{LI_STORE}.icechunk"))
    try:
        repo = icechunk.Repository.open(storage)
        return zarr.open_group(repo.readonly_session("main").store, mode="r")[group]
    except Exception as exc:
        raise MissingDataError(f"{LI_STORE}/{group}: cannot open ({str(exc).splitlines()[0]})") from exc


class _ChunkedSorted:
    """Bisect a long, non-decreasing 1-D zarr array reading only the chunks it touches."""

    def __init__(self, arr):
        self.arr = arr
        self.n = int(arr.shape[0])
        self.cs = int(arr.chunks[0])
        self.cache: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        c = i // self.cs
        if c not in self.cache:
            self.cache[c] = np.asarray(self.arr[c * self.cs:min(self.n, (c + 1) * self.cs)])
        return self.cache[c][i - c * self.cs]


def read_li_flashes(t_start: dt.datetime, t_end: dt.datetime, bounds_wesn: Tuple[float, float, float, float], *,
                    min_confidence: Optional[float] = None, root: Optional[str] = None,
                    group=None) -> Dict[str, np.ndarray]:
    """The LFL flashes in [t_start, t_end) inside the box: unix ``time``, ``lat``, ``lon``, ``footprint_km2``."""
    g = group if group is not None else _open_li_group("lfl", root)
    starts = [str(x) for x in g["time_coverage_start"][:]]      # zarr v3 strings (StringDType) as str
    ends = [str(x) for x in g["time_coverage_end"][:]]
    files = [i for i, (a, b) in enumerate(zip(starts, ends))
             if a and b and _utc(a) < t_end and _utc(b) > t_start]
    ffi = _ChunkedSorted(g["flash_file_index"])
    w, e, s, n = bounds_wesn
    out: Dict[str, List[np.ndarray]] = {k: [] for k in ("time", "lat", "lon", "footprint_km2")}
    for f in files:
        lo, hi = bisect.bisect_left(ffi, f), bisect.bisect_right(ffi, f)
        if hi <= lo:
            continue
        t = np.asarray(g["flash_time"][lo:hi], np.float64) + LI_EPOCH_UNIX
        raw_lat = np.asarray(g["latitude"][lo:hi])
        raw_lon = np.asarray(g["longitude"][lo:hi])
        lat = raw_lat.astype(np.float64) * float(g["latitude"].attrs.get("scale_factor", 1.0))
        lon = raw_lon.astype(np.float64) * float(g["longitude"].attrs.get("scale_factor", 1.0))
        ok = ((t >= t_start.timestamp()) & (t < t_end.timestamp()) & (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)
              & (raw_lat != g["latitude"].attrs.get("_FillValue", -32767))
              & (raw_lon != g["longitude"].attrs.get("_FillValue", -32767)))
        if min_confidence is not None:
            raw_c = np.asarray(g["flash_filter_confidence"][lo:hi])
            conf = raw_c.astype(np.float64) * float(g["flash_filter_confidence"].attrs.get("scale_factor", 1.0))
            ok &= (conf >= float(min_confidence)) & (raw_c != g["flash_filter_confidence"].attrs.get("_FillValue", 255))
        foot = footprint_km2(np.asarray(g["flash_footprint"][lo:hi]), lat, lon)
        for k, v in (("time", t), ("lat", lat), ("lon", lon), ("footprint_km2", foot)):
            out[k].append(v[ok])
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


def fed_grid(bounds_wesn: Tuple[float, float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """The 10 km FED grid's cell centres over the box (latitude and longitude spacing in degrees)."""
    w, e, s, n = bounds_wesn
    dlat = FED_CELL_KM / KM_PER_DEG
    dlon = dlat / max(0.2, math.cos(math.radians(0.5 * (s + n))))
    return np.arange(s + 0.5 * dlat, n, dlat), np.arange(w + 0.5 * dlon, e, dlon)


def flash_extent_density(flashes: Dict[str, np.ndarray], bin_starts: np.ndarray, lat_c: np.ndarray,
                         lon_c: np.ndarray) -> np.ndarray:
    """(n_bins, ny, nx) flashes lighting each cell in each bin (module docstring)."""
    nb, ny, nx = len(bin_starts), len(lat_c), len(lon_c)
    fed = np.zeros((nb, ny, nx), np.float32)
    if ny == 0 or nx == 0:
        return fed
    dlat = float(lat_c[1] - lat_c[0]) if ny > 1 else FED_CELL_KM / KM_PER_DEG
    dlon = float(lon_c[1] - lon_c[0]) if nx > 1 else dlat
    for t, la, lo, fp in zip(flashes["time"], flashes["lat"], flashes["lon"], flashes["footprint_km2"]):
        b = int(np.searchsorted(bin_starts, t, side="right")) - 1
        if b < 0 or t >= bin_starts[b] + FED_BIN_S:
            continue
        iy = int(round((la - lat_c[0]) / dlat))
        ix = int(round((lo - lon_c[0]) / dlon))
        r_km = math.sqrt(max(0.0, float(fp)) / math.pi)
        coslat = max(0.2, math.cos(math.radians(la)))
        ry = int(math.ceil(r_km / (dlat * KM_PER_DEG)))
        rx = int(math.ceil(r_km / (dlon * KM_PER_DEG * coslat)))
        y0, y1 = max(0, iy - ry), min(ny, iy + ry + 1)
        x0, x1 = max(0, ix - rx), min(nx, ix + rx + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        dy = (lat_c[y0:y1, None] - la) * KM_PER_DEG
        dx = (lon_c[None, x0:x1] - lo) * KM_PER_DEG * coslat
        lit = (dy * dy + dx * dx) <= r_km * r_km
        if 0 <= iy < ny and 0 <= ix < nx:
            lit[iy - y0, ix - x0] = True
        fed[b, y0:y1, x0:x1] += lit
    return fed


def build_li(t0: dt.datetime, bounds_wesn, window_min: int, out_dir: Path, *, min_confidence: Optional[float] = None,
             root: Optional[str] = None, group=None) -> Path:
    t_start = t0 - dt.timedelta(minutes=int(window_min))
    t_end = t0 + dt.timedelta(minutes=5)
    first = math.floor(t_start.timestamp() / FED_BIN_S) * FED_BIN_S
    bin_starts = np.arange(first, t_end.timestamp(), FED_BIN_S)
    flashes = read_li_flashes(dt.datetime.fromtimestamp(first, dt.timezone.utc), t_end, bounds_wesn,
                              min_confidence=min_confidence, root=root, group=group)
    lat_c, lon_c = fed_grid(bounds_wesn)
    fed = flash_extent_density(flashes, bin_starts, lat_c, lon_c)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"mtg_li_fed_{t0:%Y%m%dT%H%MZ}.npz"
    np.savez_compressed(out, bin_start_epoch=bin_starts, fed_5min_10km=fed, lat_centers=lat_c, lon_centers=lon_c,
                        n_flashes=np.int64(len(flashes["time"])), source=np.array("MTG-I1 LI-2-LFL (bkr/geo)"))
    print(f"[mtg li] {len(flashes['time'])} flashes, {len(bin_starts)} bins of {FED_BIN_S:.0f} s, "
          f"{int((fed > 0).sum())} lit cell-bins -> {out}")
    return out


# --------------------------------------------------------------------------------------------- FCI water vapour
def build_fci_wv(t0: dt.datetime, bounds_wesn, window_min: int, out_dir: Path, *, root: Optional[str] = None,
                 read_scene=None) -> Path:
    """Every FCI repeat cycle from ``t0 - window_min`` to ``t0`` (module docstring).  A scan's time is its
    midpoint, so the last can lie a few minutes after t0; the engine takes the scan nearest t0."""
    if read_scene is None:
        from woof.obs.geo_icechunk import read_fci_scene

        def read_scene(when, bbox):
            return read_fci_scene(when, channels=FCI_CHANNELS, bbox=bbox, root=root)

    w, e, s, n = bounds_wesn
    last = t0.replace(minute=(t0.minute // FCI_REPEAT_MIN) * FCI_REPEAT_MIN, second=0, microsecond=0)
    times = []
    t = last
    while t >= t0 - dt.timedelta(minutes=int(window_min)):
        times.append(t)
        t -= dt.timedelta(minutes=FCI_REPEAT_MIN)
    times.reverse()
    scenes, kept = [], []
    for when in times:
        try:
            scenes.append(read_scene(when, (w, s, e, n)))
            kept.append(when)
        except Exception as exc:          # a missing scan is a gap, not a failure
            print(f"[mtg fci] {when:%H:%MZ}: no scene ({' '.join(str(exc).split())[:200]})", file=sys.stderr)
    if not scenes:
        raise MissingDataError(f"no FCI scene between {times[0]:%Y-%m-%dT%H:%MZ} and {times[-1]:%H:%MZ}")
    shape = np.shape(scenes[0].lat)
    seen, uniq = set(), []
    for sc in scenes:                     # the reader returns the nearest scan, so two slots may get the same one
        if np.shape(sc.lat) == shape and sc.time not in seen:
            seen.add(sc.time)
            uniq.append(sc)
    scenes = uniq

    def band(sc, nm):
        for key, value in sc.values.items():
            if str(key) == nm or str(int(key)) == nm:
                return np.asarray(value, np.float32)
        raise MissingDataError(f"FCI scene has no band {nm} (has {sorted(map(str, sc.values))})")

    def _ep(sc) -> float:
        t = sc.time if sc.time.tzinfo else sc.time.replace(tzinfo=dt.timezone.utc)
        return t.timestamp()

    lat = np.asarray(scenes[0].lat, np.float64)
    lon = np.asarray(scenes[0].lon, np.float64)
    tb63 = np.stack([band(sc, FCI_CHANNELS[0]) for sc in scenes])
    tb73 = np.stack([band(sc, FCI_CHANNELS[1]) for sc in scenes])
    tb105 = np.stack([band(sc, FCI_CHANNELS[2]) for sc in scenes])
    box = (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)
    clear = np.isfinite(tb63) & np.isfinite(tb73) & np.isfinite(tb105) & (tb105 >= CLEAR_IR105_MIN_K)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"mtg_fci_wv_{t0:%Y%m%dT%H%MZ}.npz"
    np.savez_compressed(out, slots=np.array([f"{sc.time:%H:%M}Z" for sc in scenes]),
                        slot_epoch=np.array([_ep(sc) for sc in scenes]), lat=lat, lon=lon,
                        tb_wv63=tb63, tb_wv73=tb73, tb_ir105=tb105, box_mask=box.astype(np.uint8),
                        clear_sky_mask=clear.astype(np.uint8), source=np.array("MTG-I1 FCI L1c (bkr/geo mtg_2000m)"))
    print(f"[mtg fci] {len(scenes)} scans, {int(clear.sum())} clear pixel-scans -> {out}")
    return out


# ----------------------------------------------------------------------------------------------- proxy fitting
#: Candidate pressure layers (bottom, top) in hPa the fit chooses from: 150 hPa thick, bottoms every 25 hPa from
#: 900 to 350 hPa (ABI's default layers are 105-245 hPa thick).
FIT_LAYERS_HPA = tuple((float(b), float(b) - 150.0) for b in np.arange(900.0, 349.0, -25.0))


def qvs_engine(temp_k: np.ndarray, p_pa: np.ndarray) -> np.ndarray:
    """The engine's saturation specific humidity (``obs_and_b_gpu.compute_qvs_gpu``) in NumPy: water above
    -20 C blended to ice below, the same constants and clips, so a fitted ``a`` means what the operator computes."""
    tc = np.clip(temp_k - 273.15, -80.0, 50.0)
    es_w = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
    es_i = 611.2 * np.exp(21.875 * tc / (tc + 265.5))
    w_liq = np.clip((temp_k - 253.15) / 20.0, 0.0, 1.0)
    es = w_liq * es_w + (1.0 - w_liq) * es_i
    return np.clip(0.622 * es / np.maximum(100.0, p_pa - es), 1e-6, 0.05)


def fit_proxy(tb_obs: np.ndarray, temp_kc: np.ndarray, ln_rh_kc: np.ndarray, p_med_hpa: np.ndarray,
              layers: Sequence[Tuple[float, float]] = FIT_LAYERS_HPA) -> Dict[str, Any]:
    """The layer, ``a`` and bias with the smallest residual of ``Tb = mean(T - a ln RH) + b`` (module docstring).

    ``temp_kc`` and ``ln_rh_kc`` are (nz, n_obs) background columns at the observations, ``p_med_hpa`` the
    domain-median pressure of each level."""
    from ..levels import layer_levels

    best: Optional[Dict[str, Any]] = None
    y_all = np.asarray(tb_obs, np.float64)
    for bot, top in layers:
        try:
            k0, k1 = layer_levels(p_med_hpa, bot, top)
        except RefusedInputError:
            continue
        mt = temp_kc[k0:k1].mean(axis=0)
        ml = ln_rh_kc[k0:k1].mean(axis=0)
        y = y_all - mt
        A = np.column_stack([-ml, np.ones_like(ml)])
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        if not (0.0 < a < 40.0):
            continue
        rms = float(np.sqrt(np.mean((A @ np.array([a, b]) - y) ** 2)))
        if best is None or rms < best["rms_K"]:
            best = {"layer_hpa": [float(bot), float(top)], "k_range": [k0, k1], "a": float(a), "bias_K": float(b),
                    "rms_K": rms, "n": int(len(y))}
    if best is None:
        raise RefusedInputError("no candidate layer gives a physical fit (0 < a < 40)")
    return best


def _cmd_fit(args) -> int:
    """Fit the FCI proxy on one npz scan and one background (init or history file) on the run's mesh."""
    import netCDF4 as nc
    from scipy.spatial import cKDTree

    from ..levels import median_pressure_hpa

    d = np.load(args.fci, allow_pickle=True)
    with nc.Dataset(str(args.background), "r") as ds:
        lat_c = np.degrees(np.asarray(ds["latCell"][:], np.float64))
        lon_c = np.degrees(np.asarray(ds["lonCell"][:], np.float64))
        lon_c = np.where(lon_c > 180.0, lon_c - 360.0, lon_c)
        theta = np.asarray(ds["theta"][0], np.float64)
        qv = np.asarray(ds["qv"][0], np.float64)
        p = (np.asarray(ds["pressure"][0], np.float64) if "pressure" in ds.variables else
             np.asarray(ds["pressure_base"][0], np.float64) + np.asarray(ds["pressure_p"][0], np.float64))
        bdy = np.asarray(ds["bdyMaskCell"][:], np.int32) if "bdyMaskCell" in ds.variables else np.zeros(len(lat_c), int)
    temp = theta * (p / 1.0e5) ** (287.0 / 1004.5)
    qv = np.clip(qv, 1e-7, 0.035)                        # as the engine's background thermodynamics
    ln_rh = np.log(np.clip(qv / qvs_engine(temp, p), 0.02, 1.2))
    si = int(np.argmin(np.abs(d["slot_epoch"] - _utc(args.when).timestamp()))) if args.when else len(d["slots"]) - 1
    lat = d["lat"][::args.stride, ::args.stride].ravel()
    lon = d["lon"][::args.stride, ::args.stride].ravel()
    w63 = d["tb_wv63"][si][::args.stride, ::args.stride].ravel()
    ir_all = d["tb_ir105"][si][::args.stride, ::args.stride].ravel()
    with np.errstate(invalid="ignore"):                  # the engine loader's cuts (runner._load_fci_wv_closest)
        ok = ((d["clear_sky_mask"][si][::args.stride, ::args.stride].ravel() > 0)
              & (d["box_mask"][::args.stride, ::args.stride].ravel() > 0)
              & np.isfinite(w63) & np.isfinite(d["tb_wv73"][si][::args.stride, ::args.stride].ravel())
              & np.isfinite(ir_all) & (w63 > 210.0) & (ir_all > 220.0))
    cos_ref = max(0.2, math.cos(math.radians(float(np.mean(lat_c)))))
    tree = cKDTree(np.column_stack([lat_c, lon_c * cos_ref]))
    dist, idx = tree.query(np.column_stack([lat[ok], lon[ok] * cos_ref]), k=1)
    near = (dist < 0.08) & (bdy[idx] == 0)                # interior cells (the engine: boundary weight > 0.15)
    ci = idx[near]
    # background screen as the engine's loader applies it: the window channel no colder than k below the lowest level
    ir = ir_all[ok][near]
    screen = ir >= temp[ci, 0] - float(args.window_screen_k)
    ci = ci[screen]
    if ci.size < 10:
        raise RefusedInputError(f"only {ci.size} clear FCI pixels on the mesh in scan {d['slots'][si]}: nothing to fit")
    p_med = median_pressure_hpa(Path(args.background))
    res = {"scan": str(d["slots"][si]), "background": str(args.background), "n_clear": int(ci.size)}
    for name, key in (("wv63", "tb_wv63"), ("wv73", "tb_wv73")):
        tb = d[key][si][::args.stride, ::args.stride].ravel()[ok][near][screen].astype(np.float64)
        res[name] = fit_proxy(tb, temp[ci].T, ln_rh[ci].T, p_med)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="woof rda build-mtg", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("li", "fci-wv"):
        p = sub.add_parser(name)
        p.add_argument("--t0", required=True, help="analysis time (UTC ISO)")
        p.add_argument("--bounds", required=True, help="W,E,S,N")
        p.add_argument("--window-min", type=int, default=60)
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--root", default=None, help="bkr/geo root (default: $WOOF_GEO_ROOT or the public bucket)")
        if name == "li":
            p.add_argument("--min-confidence", type=float, default=None)
    p = sub.add_parser("fit-wv")
    p.add_argument("--fci", type=Path, required=True, help="an mtg_fci_wv_*.npz")
    p.add_argument("--background", type=Path, required=True, help="an MPAS init or history file on the run's mesh")
    p.add_argument("--when", default=None, help="the scan to fit (default: the last)")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--window-screen-k", type=float, default=8.0)
    p.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.what == "fit-wv":
        return _cmd_fit(args)
    t0, bounds = _utc(args.t0), _bounds(args.bounds)
    if args.what == "li":
        build_li(t0, bounds, args.window_min, args.out_dir, min_confidence=args.min_confidence, root=args.root)
    else:
        build_fci_wv(t0, bounds, args.window_min, args.out_dir, root=args.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
