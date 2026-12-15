"""Fetch the inputs of an MPAS-Ocean global init (``woof.hex.mpas_ocean.global_init_v842``) into a cache.

Two public sources, downloaded once and kept outside the repository (never committed):

- bathymetry: NOAA NCEI ETOPO 2022 (v1), 60 arc-second, the ``surface`` (ice surface over the ice
  sheets, bathymetry elsewhere) or ``bed`` (bedrock) elevation, netCDF. Public domain (US Government
  work). Cite: NOAA National Centers for Environmental Information. 2022: ETOPO 2022 15 Arc-Second
  Global Relief Model. NOAA NCEI. https://doi.org/10.25921/fd45-gt74
- ocean state: HYCOM + NCODA GOFS 3.1 global 1/12 degree analysis, GLBy0.08/expt_93.0 (Dec 2018 -
  Sep 2024), 3-hourly, 40 z levels: ``ts3z`` (water_temp, in-situ, degC; salinity, psu), ``ssh``
  (surf_el, m) and, with ``--velocity``, ``uv3z`` (water_u, water_v, m/s). Public, from the HYCOM
  consortium's THREDDS NetCDF Subset Service (https://www.hycom.org/; acknowledgement requested:
  "HYCOM + NCODA Global 1/12 deg Analysis (GOFS 3.1), the HYCOM consortium, funded by the US Navy").

What lands in the cache (``--cache``, else ``$WOOF_MPAS_OCEAN_INIT_CACHE``, else
``~/.cache/woof/mpas_ocean_init``):

- ``etopo/ETOPO_2022_v1_60s_N90W180_<kind>.nc`` (the NCEI file as served) and
  ``etopo/etopo2022_60s_<kind>.npz`` (``lat``, ``lon`` in degrees, ``elevation`` in m, float32,
  positive up), the form :func:`woof.hex.mpas_ocean.global_init_v842.load_bathymetry` reads;
- ``hycom/gofs31_<YYYYmmddHH>_<region>_s<stride>/<part>_<band>.nc`` (the NCSS responses, by latitude
  band) and ``hycom/gofs31_<YYYYmmddHH>_<region>_s<stride>.npz`` (``lat``, ``lon``, ``depth`` (m,
  positive down), ``temperature`` (in-situ degC), ``salinity`` (psu), ``ssh`` (m), and ``u``/``v``
  with ``--velocity``; NaN where HYCOM has no water), the form ``load_analysis`` reads;
- ``manifest.json``: each file's URL, size, sha256 and retrieval time.

Usage (the Hurricane Ian X1/H1 start, global at a stride of 3, about 0.24 x 0.12 degrees)::

    pixi run -e mlx python tools/fetch_mpas_ocean_init_data.py --date 2022-09-24T00 --region global --stride 3

``--region W,E,S,N`` (degrees east, -180..360) fetches a box instead (the tests' small subsets).
By default the HYCOM analysis comes from the global hindcast files (``--hycom-source files``,
``hycom/files/``, subset and strided locally); ``--hycom-source ncss`` uses the NetCDF Subset Service
instead (smaller, but the service is often slow or down: requests are split into latitude bands
and retried, and a band already in the cache is not fetched again).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ETOPO_URL = ("https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/60s/60s_{kind}_elev_netcdf/"
             "ETOPO_2022_v1_60s_N90W180_{kind}.nc")
HYCOM_NCSS = "https://ncss.hycom.org/thredds/ncss/GLBy0.08/expt_93.0/{part}"
#: the hindcast files the NCSS aggregation serves (one per part, global, 3-hourly: run at 12 UTC, tau 0-21)
HYCOM_FILE = ("https://data.hycom.org/datasets/GLBy0.08/expt_93.0/data/hindcasts/{year}/"
              "hycom_glby_930_{run}_t{tau:03d}_{part}.nc")
HYCOM_PARTS = {"ts3z": ("water_temp", "salinity"), "ssh": ("surf_el",), "uv3z": ("water_u", "water_v")}
#: GLBy0.08 covers 80 S to 90 N
HYCOM_LAT = (-80.0, 90.0)
ATTRIBUTION = {
    "etopo": "NOAA National Centers for Environmental Information (2022): ETOPO 2022 Global Relief Model, "
             "60 arc-second, doi:10.25921/fd45-gt74. Public domain (US Government work).",
    "hycom": "HYCOM + NCODA Global 1/12 deg Analysis, GOFS 3.1 (GLBy0.08/expt_93.0), the HYCOM consortium "
             "(US Navy / NRL), https://www.hycom.org/. Public; acknowledge HYCOM.",
}


def cache_root(arg: str | None) -> Path:
    root = arg or os.environ.get("WOOF_MPAS_OCEAN_INIT_CACHE") or str(Path.home() / ".cache/woof/mpas_ocean_init")
    path = Path(root).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _record(root: Path, path: Path, url: str) -> None:
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text()) if manifest.exists() else {"attribution": ATTRIBUTION, "files": {}}
    data["attribution"] = ATTRIBUTION
    data["files"][str(path.relative_to(root))] = {
        "url": url, "bytes": path.stat().st_size, "sha256": _sha256(path),
        "retrieved": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    manifest.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def _download(url: str, target: Path, *, timeout: float, retries: int) -> None:
    """``url`` to ``target`` (through a .part file); retried with a growing pause."""
    if target.exists() and target.stat().st_size > 0:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            headers = {"User-Agent": "woof-mpas-ocean-init-fetch"}
            have = part.stat().st_size if part.exists() else 0
            if have and "?" not in url:
                headers["Range"] = f"bytes={have}-"  # resume a static file
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                resumed = response.status == 206
                with open(part, "ab" if resumed else "wb") as out:
                    while True:
                        block = response.read(1 << 22)
                        if not block:
                            break
                        out.write(block)
            part.replace(target)
            return
        except Exception as exc:  # network errors: retried
            print(f"  attempt {attempt}/{retries} failed for {target.name}: {exc}", file=sys.stderr, flush=True)
            if attempt == retries:
                raise
            time.sleep(min(300, 20 * attempt))


def _download_parallel(url: str, target: Path, *, connections: int, timeout: float, retries: int) -> None:
    """A large static file in ``connections`` byte ranges at once (the HYCOM file server holds each
    connection to about 0.2 MB/s), each range resumable, then joined. Keep ``connections`` modest: on
    2026-12-15 the server answered 403 once about 30 ranges had been requested in quick succession."""
    from concurrent.futures import ThreadPoolExecutor
    if target.exists() and target.stat().st_size > 0:
        return
    if connections <= 1:
        _download(url, target, timeout=timeout, retries=retries)
        return
    head = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "woof-mpas-ocean-init-fetch"})
    with urllib.request.urlopen(head, timeout=timeout) as response:
        size = int(response.headers["Content-Length"])
    edges = np.linspace(0, size, connections + 1).astype(np.int64)
    pieces = [target.with_suffix(target.suffix + f".part{i:02d}") for i in range(connections)]

    def one(i: int) -> None:
        first, last = int(edges[i]), int(edges[i + 1]) - 1
        piece = pieces[i]
        for attempt in range(1, retries + 1):
            have = piece.stat().st_size if piece.exists() else 0
            if have >= last - first + 1:
                return
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "woof-mpas-ocean-init-fetch",
                                                               "Range": f"bytes={first + have}-{last}"})
                with urllib.request.urlopen(request, timeout=timeout) as response, open(piece, "ab") as out:
                    if response.status != 206:
                        raise OSError(f"no range support (HTTP {response.status})")
                    while block := response.read(1 << 20):
                        out.write(block)
            except Exception as exc:  # network errors: resumed
                print(f"  range {i} attempt {attempt}/{retries}: {exc}", file=sys.stderr, flush=True)
                if attempt == retries:
                    raise
                time.sleep(min(300, 20 * attempt))
        if piece.stat().st_size != last - first + 1:
            raise OSError(f"range {i} incomplete")

    target.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(connections) as pool:
        list(pool.map(one, range(connections)))
    joined = target.with_suffix(target.suffix + ".part")
    with open(joined, "wb") as out:
        for piece in pieces:
            with open(piece, "rb") as src:
                while block := src.read(1 << 24):
                    out.write(block)
    if joined.stat().st_size != size:
        raise OSError(f"{target.name}: {joined.stat().st_size} bytes, expected {size}")
    joined.replace(target)
    for piece in pieces:
        piece.unlink()


def fetch_etopo(root: Path, kind: str, *, timeout: float, retries: int) -> Path:
    """The ETOPO 2022 60 s file and its npz (lat, lon, elevation)."""
    import netCDF4
    url = ETOPO_URL.format(kind=kind)
    nc = root / "etopo" / Path(urllib.parse.urlparse(url).path).name
    out = root / "etopo" / f"etopo2022_60s_{kind}.npz"
    if out.exists():
        return out
    print(f"ETOPO 2022 60s {kind}: {url}", flush=True)
    _download(url, nc, timeout=timeout, retries=retries)
    _record(root, nc, url)
    with netCDF4.Dataset(nc) as ds:
        ds.set_auto_mask(False)
        lat = np.asarray(ds.variables["lat"][:], np.float64)
        lon = np.asarray(ds.variables["lon"][:], np.float64)
        z = np.asarray(ds.variables["z"][:], np.float32)
    np.savez(out, lat=lat, lon=lon, elevation=z, source=np.array(url), kind=np.array(kind))
    return out


def _parse_region(text: str) -> tuple[float, float, float, float] | None:
    if text == "global":
        return None
    w, e, s, n = (float(v) for v in text.split(","))
    return w, e, s, n


def _region_tag(region) -> str:
    if region is None:
        return "global"
    return "r" + "_".join(f"{v:g}" for v in region).replace("-", "m").replace(".", "p")


def _bands(region, n_bands: int) -> list[tuple[float, float]]:
    s, n = (HYCOM_LAT if region is None else (max(region[2], HYCOM_LAT[0]), min(region[3], HYCOM_LAT[1])))
    edges = np.linspace(s, n, n_bands + 1)
    return [(float(edges[i]), float(edges[i + 1])) for i in range(n_bands)]


def _ncss_url(part: str, when: dt.datetime, band, region, stride: int) -> str:
    west, east = (-180.0, 180.0) if region is None else (region[0], region[1])
    query = [("var", v) for v in HYCOM_PARTS[part]]
    query += [("north", f"{band[1]:.4f}"), ("south", f"{band[0]:.4f}"), ("west", f"{west:.4f}"),
              ("east", f"{east:.4f}"), ("horizStride", str(stride)),
              ("time", when.strftime("%Y-%m-%dT%H:%M:%SZ")), ("accept", "netcdf4")]
    return HYCOM_NCSS.format(part=part) + "?" + urllib.parse.urlencode(query)


def _read_band(path: Path, names) -> dict:
    import netCDF4
    out = {}
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(True)
        out["lat"] = np.asarray(ds.variables["lat"][:], np.float64)
        out["lon"] = np.asarray(ds.variables["lon"][:], np.float64)
        if "depth" in ds.variables:
            out["depth"] = np.asarray(ds.variables["depth"][:], np.float64)
        out["time"] = float(ds.variables["time"][0])
        out["time_units"] = ds.variables["time"].units
        for name in names:
            v = ds.variables[name]
            out[f"{name}:comment"] = getattr(v, "comment", "")
            out[name] = np.ma.filled(v[0].astype(np.float32), np.nan)
    return out


def _cached_analysis(out: Path, velocity: bool) -> bool:
    """A cached analysis npz is reused unless ``--velocity`` asks for u/v and it has none (it then
    holds an at-rest fetch of the same date and region, and is rebuilt)."""
    if not out.exists():
        return False
    if not velocity:
        return True
    with np.load(out) as z:
        return "u" in z.files and "v" in z.files


def fetch_hycom(root: Path, when: dt.datetime, region, stride: int, velocity: bool, n_bands: int, *,
                timeout: float, retries: int) -> Path:
    tag = f"gofs31_{when:%Y%m%d%H}_{_region_tag(region)}_s{stride}"
    out = root / "hycom" / f"{tag}.npz"
    if _cached_analysis(out, velocity):
        return out
    folder = root / "hycom" / tag
    parts = ["ts3z", "ssh"] + (["uv3z"] if velocity else [])
    pieces: dict[str, list[dict]] = {p: [] for p in parts}
    bands = _bands(region, n_bands)
    for part in parts:
        for i, band in enumerate(bands):
            target = folder / f"{part}_{i:02d}.nc"
            url = _ncss_url(part, when, band, region, stride)
            if not target.exists():
                print(f"HYCOM {part} band {i + 1}/{len(bands)} ({band[0]:.2f}..{band[1]:.2f} N)", flush=True)
                _download(url, target, timeout=timeout, retries=retries)
                _record(root, target, url)
            pieces[part].append(_read_band(target, HYCOM_PARTS[part]))
    # the bands share their edges: keep each latitude once (the first band's)
    fields: dict[str, np.ndarray] = {}
    ref = pieces["ts3z"]
    lats, keep = [], []
    seen: set[float] = set()
    for b in ref:
        k = np.array([round(v, 6) not in seen for v in b["lat"]])
        seen.update(round(v, 6) for v in b["lat"])
        lats.append(b["lat"][k])
        keep.append(k)
    lat = np.concatenate(lats)
    lon = ref[0]["lon"]
    want = dt.datetime(2000, 1, 1) + dt.timedelta(hours=ref[0]["time"])
    if abs((want - when.replace(tzinfo=None)).total_seconds()) > 1:
        raise SystemExit(f"HYCOM returned {want}, not {when}")
    for part in parts:
        for b, k, band_lat in zip(pieces[part], keep, lats):
            if not (np.allclose(b["lat"][k], band_lat) and np.allclose(b["lon"], lon)):
                raise SystemExit(f"HYCOM {part}: the bands' grids differ")
        for name in HYCOM_PARTS[part]:
            stacked = [b[name][..., k, :] for b, k in zip(pieces[part], keep)]
            fields[name] = np.concatenate(stacked, axis=-2)
    comment = ref[0].get("water_temp:comment", "")
    np.savez(out, lat=lat, lon=lon, depth=ref[0]["depth"], temperature=fields["water_temp"],
             salinity=fields["salinity"], ssh=fields["surf_el"],
             **({"u": fields["water_u"], "v": fields["water_v"]} if velocity else {}),
             temperature_kind=np.array("in_situ" if "in-situ" in comment or not comment else "potential"),
             time=np.array(when.strftime("%Y-%m-%dT%H:%M:%SZ")),
             source=np.array("HYCOM GOFS 3.1 GLBy0.08/expt_93.0 (ts3z, ssh" + (", uv3z" if velocity else "") + ")"),
             stride=np.array(stride))
    return out


def _hycom_file_url(part: str, when: dt.datetime) -> str:
    """The hindcast file valid at ``when``: the 12 UTC run at or before it (tau 0-21 h)."""
    naive = when.replace(tzinfo=None)
    run = naive.replace(hour=12, minute=0, second=0, microsecond=0)
    if run > naive:
        run -= dt.timedelta(days=1)
    tau = int((naive - run).total_seconds() // 3600)
    return HYCOM_FILE.format(year=run.year, run=f"{run:%Y%m%d%H}", tau=tau, part=part)


def fetch_hycom_files(root: Path, when: dt.datetime, region, stride: int, velocity: bool, *,
                      timeout: float, retries: int, connections: int = 4) -> Path:
    """The same analysis from the global hindcast files (about 3.1 GB each for ts3z and uv3z, 38 MB for
    ssh), subset and strided here: for when the NCSS service is down or slow."""
    import netCDF4
    tag = f"gofs31_{when:%Y%m%d%H}_{_region_tag(region)}_s{stride}"
    out = root / "hycom" / f"{tag}.npz"
    if _cached_analysis(out, velocity):
        return out
    parts = ["ts3z", "ssh"] + (["uv3z"] if velocity else [])
    fields: dict[str, np.ndarray] = {}
    comment, grid = "", None
    for part in parts:
        url = _hycom_file_url(part, when)
        target = root / "hycom" / "files" / Path(urllib.parse.urlparse(url).path).name
        if not target.exists():
            print(f"HYCOM {part}: {url}", flush=True)
            _download_parallel(url, target, connections=connections, timeout=timeout, retries=retries)
            _record(root, target, url)
        with netCDF4.Dataset(target) as ds:
            ds.set_auto_mask(True)
            lat = np.asarray(ds.variables["lat"][:], np.float64)
            lon = (np.asarray(ds.variables["lon"][:], np.float64) + 180.0) % 360.0 - 180.0
            got = dt.datetime(2000, 1, 1) + dt.timedelta(hours=float(ds.variables["time"][0]))
            if abs((got - when.replace(tzinfo=None)).total_seconds()) > 1:
                raise SystemExit(f"HYCOM {part} file holds {got}, not {when}")
            order = np.argsort(lon, kind="stable")[::stride]
            rows = np.arange(lat.size)[::stride]
            if region is not None:
                w, e, so, no = region
                w, e = (w + 180.0) % 360.0 - 180.0, (e + 180.0) % 360.0 - 180.0
                lo = lon[order]
                order = order[((lo >= w) & (lo <= e)) if w <= e else ((lo >= w) | (lo <= e))]
                rows = rows[(lat[rows] >= so) & (lat[rows] <= no)]
            if grid is None:
                grid = {"lat": lat[rows], "lon": lon[order],
                        "depth": np.asarray(ds.variables["depth"][:], np.float64)}
            for name in HYCOM_PARTS[part]:
                v = ds.variables[name]
                if name == "water_temp":
                    comment = getattr(v, "comment", "")
                def level(*k):  # one level at a time: a whole field is about 3 GB as float32
                    block = v[(0, *k, slice(rows.min(), rows.max() + 1), slice(None))]
                    return np.ma.filled(block[rows - rows.min()][:, order].astype(np.float32), np.nan)
                if v.ndim == 4:
                    fields[name] = np.stack([level(k) for k in range(v.shape[1])])
                else:
                    fields[name] = level()
    np.savez(out, **grid, temperature=fields["water_temp"], salinity=fields["salinity"], ssh=fields["surf_el"],
             **({"u": fields["water_u"], "v": fields["water_v"]} if velocity else {}),
             temperature_kind=np.array("in_situ" if "in-situ" in comment or not comment else "potential"),
             time=np.array(when.strftime("%Y-%m-%dT%H:%M:%SZ")),
             source=np.array("HYCOM GOFS 3.1 GLBy0.08/expt_93.0 hindcast files (ts3z, ssh"
                             + (", uv3z" if velocity else "") + ")"),
             stride=np.array(stride))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cache", default=None)
    p.add_argument("--date", default="2022-09-24T00", help="analysis time, UTC (YYYY-mm-ddTHH; 3-hourly)")
    p.add_argument("--region", default="global", help="'global' or W,E,S,N in degrees")
    p.add_argument("--stride", type=int, default=3, help="HYCOM horizontal stride (1 = 1/12 degree)")
    p.add_argument("--velocity", action="store_true", help="also fetch water_u, water_v (uv3z)")
    p.add_argument("--bands", type=int, default=0, help="latitude bands per request set (default: by size)")
    p.add_argument("--etopo-kind", choices=("surface", "bed"), default="surface")
    p.add_argument("--skip-etopo", action="store_true")
    p.add_argument("--skip-hycom", action="store_true")
    p.add_argument("--hycom-source", choices=("files", "ncss"), default="files",
                   help="the global hindcast files (default; about 6 GB with --velocity) or the NCSS subset service")
    p.add_argument("--connections", type=int, default=4, help="parallel byte ranges per hindcast file")
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--retries", type=int, default=6)
    a = p.parse_args(argv)
    root = cache_root(a.cache)
    when = dt.datetime.strptime(a.date, "%Y-%m-%dT%H").replace(tzinfo=dt.timezone.utc)
    region = _parse_region(a.region)
    bands = a.bands or (12 if region is None else 1)
    result = {"cache": str(root)}
    if not a.skip_etopo:
        result["bathymetry"] = str(fetch_etopo(root, a.etopo_kind, timeout=a.timeout, retries=a.retries))
    if not a.skip_hycom and a.hycom_source == "files":
        result["analysis"] = str(fetch_hycom_files(root, when, region, a.stride, a.velocity, timeout=a.timeout,
                                                   retries=a.retries, connections=a.connections))
    elif not a.skip_hycom:
        result["analysis"] = str(fetch_hycom(root, when, region, a.stride, a.velocity, bands, timeout=a.timeout,
                                             retries=a.retries))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
