"""WIS2 satellite radiances as Earth2Studio DA frames (opt-in).

The radiance side of :mod:`woof.obs.wis2_e2s`: each sensor of the WIS2 Global
Cache archive (``bkr/obs/wis2.icechunk``, ``satellite/<group>``) as the wide
per-sensor frame ``NNJAObsSat(layout="wide")`` returns, one row per footprint:
``time``, ``class`` (``rad``), ``lat``, ``lon`` (0-360), ``elev``,
``scan_position``, ``scan_line``, ``solza``, ``solaza``, ``satellite_za``
(unsigned), ``satellite_aza``, ``satellite`` (platform name), ``cycle_time``,
``quality`` and ``observation_<sensor>``, the last two fixed-size lists over
the sensor's channel axis (``receipt["channels"][sensor]``).

Sensors HealDA v2 reads (its own stream names; ``woof fetch --earth2-obs``
feeds them):

``amsua``  Metop AMSU-A. WIS2 carries EUMETSAT's antenna-pattern-corrected
           brightness temperature; NNJA's ``1bamua`` (what HealDA learnt) is
           antenna temperature. Each value goes back to antenna temperature
           by a per-(satellite, channel, field of view) linear fit,
           TA = a + b * TB, made on footprints both archives hold
           (``woof/obs/data/wis2_amsua_ta.json``, refit with
           ``tools/fit_wis2_amsua_ta.py``). A channel whose held-out residual
           exceeds the table's thresholds (robust sd, share beyond 1 K) is left out (NaN).
``iasi``   Metop IASI. The store's scaled radiance (``SCRA x 10^-scale``,
           W m-2 sr-1 (m-1)-1) by Planck inversion with no band correction,
           as Earth2Studio converts NNJA's ``mtiasi``, on HealDA v2's channel
           subset. EUMETSAT's global product (``eps_o_red_l1``, most of the
           rows) is the 500-channel set, which lacks 3 of the 32 (739, 4059,
           4849): those slots are NaN there. That product numbers fields of
           view 0-119, every other copy (EUMETSAT's regional files, CIMSS,
           Meteo-France, JMA ...) and NNJA 1-120, so its numbers are moved up
           by one (``iasi_fov_renumbered`` in the receipt).
``cris``   NOAA-20 and -21 CrIS (full spectral resolution, the 431 NCEP
           channels). Radiance (W m-2 sr-1 (cm-1)-1, the store's ``units``
           attribute notwithstanding) by Planck inversion; ``scan_position``
           is the field of regard and ``detector`` the field of view.

Sensors no unmodified model reads, written only when named (for fine-tuning;
``woof obs wis2 e2s --streams``): ``amsua_tb``, ``atms_tb`` and ``mhs_tb``
(the brightness temperatures as WIS2 carries them, which HealDA's
``amsua``/``atms``/``mhs`` antenna-temperature streams are not; ATMS and MHS
have no published per-footprint correction back, see FORK.md), ``mws``
(Metop-SG MWS), ``mwhs2`` and ``mwts2`` (FY-3), ``seviri_asr`` and
``fci_asr`` (Meteosat all-sky radiances: per segment the clear-sky mean
brightness temperature as the observation, the all-sky mean, their standard
deviations and the cloud amounts beside it) and ``ami_csr`` (GK-2A clear-sky
radiances). Their channel metadata (frequency or wavenumber, polarisation,
noise where published, with the source) is in the receipt.

Quality control, counted by name in the receipt: the store's ``quality_flag``
(every bit but ``time_too_old``), each channel's
``brightness_temperature_quality``, brightness temperatures outside
100-400 K (NaN), footprints with no valid channel, and copies relayed by
several centres (first arrival wins). The provider's footprint flags ride
along in NNJA's columns (``scan_quality``, ``granule_quality``,
``footprint_quality`` = IASI GQisFlagQual) for the model's own source-flag
filter. HealDA thins radiances itself (HEALPix level 7), so nothing is thinned
here.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from woof.obs import wis2

GLOBE = (-90.0, 90.0, -180.0, 180.0)
BT_BOUNDS = (100.0, 400.0)
# NIST CODATA 2018, the constants of earth2studio.data.utils.radiance_to_bt.
PLANCK_C1 = 1.191042972e-5  # mW m-2 sr-1 (cm-1)-4
PLANCK_C2 = 1.438776877  # K cm
# CrIS FSR spectral grid (start cm-1, first channel, last channel), as earth2studio.data.utils_ir.
CRIS_BANDS = ((650.0, 1, 713), (1210.0, 714, 1578), (2155.0, 1579, 2211))
CRIS_SPACING_CM = 0.625
# HealDA v2's IR channel subset (HealDAv2.sensor_indices, the "ir32" preset).
HEALDA_IR32 = {
    "iasi": (74, 179, 199, 219, 232, 236, 249, 252, 265, 306, 345, 375, 379, 381, 383, 401, 410, 416, 432, 739,
             1027, 1194, 1884, 2958, 3049, 3178, 3575, 3599, 4059, 4849, 5381, 5403),
    "cris": (53, 67, 80, 85, 87, 90, 94, 99, 101, 102, 104, 118, 127, 132, 134, 150, 151, 157, 164, 291, 400, 470,
             713, 718, 906, 908, 1022, 1030, 1053, 1112, 1473, 1570),
}
# BUFR satellite identifier (0-01-007) -> platform name (HealDA's vocabulary where it has one).
PLATFORMS = {3: "metop-b", 4: "metop-a", 5: "metop-c", 24: "metop-sg-a1", 55: "meteosat-8", 56: "meteosat-9",
             57: "meteosat-10", 70: "meteosat-11", 71: "meteosat-12", 206: "n15", 207: "n16", 208: "n17",
             209: "n18", 223: "n19", 224: "npp", 225: "n20", 226: "n21", 523: "fy-3d", 524: "fy-3e",
             784: "aqua", 811: "gk-2a"}
# Products whose field of view numbers start at 0 (group -> source-key marker); the rest start at 1.
ZERO_BASED_FOV = {"iasi": "_eps_o_red_l1"}
# Memory of the reads in flight: READ_BYTES split over the READ_WORKERS. A read of n rows may decode up to
# 4 n contiguous rows (wis2._read), so the rows per read are (READ_BYTES / workers) / (4 x row bytes), at most
# READ_ROWS (IASI, 8461 x 4 B a row: about 480 rows), and the chunks a read touches at most READ_BYTES / workers.
READ_BYTES = 256 * 2**20
READ_ROWS = 20_000
READ_WORKERS = 4
# build_sensor builds a window PIECE_HOURS at a time (a 48 h CrIS or IASI window at once needs > 16 GB);
# copies of a footprint share its time, so the duplicate selection is unchanged.
PIECE_HOURS = 6
_SCANS: dict = {}  # label -> (lo, hi, index, time) of build_sensor's scan of the whole window


def keeps_cross_thread_frees(version=None, free_threaded=None, malloc=None) -> bool:
    """Whether this interpreter keeps the memory one thread frees for another (CPython gh-161420).

    zarr decodes chunks on ``asyncio.to_thread`` workers and its event loop frees them. The
    mimalloc 2.5.2 that free-threaded CPython 3.14 vendors until 3.14.11 (3.15 until 3.15.3)
    left the delayed frees unprocessed, so every decoded chunk stayed resident: a 12 h IASI
    window held 12.8 GB, all of it outside Python's own (traced) allocations. A GIL build is
    unaffected with pymalloc or the system malloc; with PYTHONMALLOC=mimalloc it counts as
    affected (the same allocator, not measured). Older free-threaded builds are not measured
    either, so they count as affected too.
    """
    import sysconfig
    v = tuple(sys.version_info[:3]) if version is None else tuple(version)
    ft = bool(sysconfig.get_config_var("Py_GIL_DISABLED")) if free_threaded is None else bool(free_threaded)
    mimalloc = str(os.environ.get("PYTHONMALLOC", "") if malloc is None else malloc).startswith("mimalloc")
    if not (ft or mimalloc):
        return False
    return v < (3, 14, 11) or (3, 15, 0) <= v < (3, 15, 3)  # gh-161420 names 3.15.2; 3.15.3t measured flat


# Where the interpreter keeps cross-thread frees (keeps_cross_thread_frees), these sensors build each piece
# in a fresh process, which hands that memory back when it exits, and cap zarr's chunk fetches in flight
# (``async.concurrency``) for their radiance reads. Elsewhere neither is needed (pixi pins 3.14.11).
LEAKY_INTERPRETER = keeps_cross_thread_frees()
FRESH_PROCESS = frozenset({"iasi"}) if LEAKY_INTERPRETER else frozenset()
READ_CONCURRENCY = {"iasi": 2} if LEAKY_INTERPRETER else {}
TIME_BLOCK = 8_388_608  # rows of ``time`` scanned at once

AMSUA_TA_TABLE = Path(__file__).with_name("data") / "wis2_amsua_ta.json"


@dataclass(frozen=True)
class Sensor:
    """One output sensor: its store group, kind and whether unmodified models read it."""

    group: str
    kind: str  # "mw", "ir" or "geo"
    fed: bool  # an unmodified HealDA v2 stream
    platforms: tuple = ()  # SAIDs kept (empty: every one)
    extras: tuple = ()  # per-footprint store columns carried as they are
    meta: dict = field(default_factory=dict)  # channel metadata (see CHANNEL_META)


SENSORS = {
    "amsua": Sensor("amsua", "mw", True, platforms=(3, 4, 5)),
    "iasi": Sensor("iasi", "ir", True, platforms=(3, 4, 5)),
    "cris": Sensor("cris", "ir", True, platforms=(224, 225, 226)),
    "amsua_tb": Sensor("amsua", "mw", False),
    "atms_tb": Sensor("atms", "mw", False),
    "mhs_tb": Sensor("mhs", "mw", False),
    "mws": Sensor("mws", "mw", False, extras=("land_fraction", "overall_quality_flags")),
    "mwhs2": Sensor("mwhs2", "mw", False, extras=("rain_flag", "surface_flag")),
    "mwts2": Sensor("mwts2", "mw", False, extras=("rain_flag", "surface_flag")),
    "seviri_asr": Sensor("seviri_asr", "geo", False),
    "fci_asr": Sensor("fci_asr", "geo", False),
    "ami_csr": Sensor("ami_csr", "geo", False),
}
FED = tuple(name for name, s in SENSORS.items() if s.fed)
FINE_TUNING = tuple(name for name, s in SENSORS.items() if not s.fed)

# Channel metadata the store does not carry: frequency (GHz, "f0+-d1+-d2" written out), polarisation
# at nadir (QV/QH; None where not checked) and noise (NEdT, K; None where not published to hand).
_AMSUA_GHZ = ("23.8", "31.4", "50.3", "52.8", "53.596+-0.115", "54.4", "54.94", "55.5", "57.290344",
              "57.290344+-0.217", "57.290344+-0.3222+-0.048", "57.290344+-0.3222+-0.022",
              "57.290344+-0.3222+-0.010", "57.290344+-0.3222+-0.0045", "89.0")
_AMSUA_POL = ("QV", "QV", "QV", "QV", "QH", "QH", "QV", "QH", "QH", "QH", "QH", "QH", "QH", "QH", "QV")
_ATMS_GHZ = ("23.8", "31.4", "50.3", "51.76", "52.8", "53.596+-0.115", "54.4", "54.94", "55.5", "57.290344",
             "57.290344+-0.217", "57.290344+-0.3222+-0.048", "57.290344+-0.3222+-0.022",
             "57.290344+-0.3222+-0.010", "57.290344+-0.3222+-0.0045", "88.2", "165.5", "183.31+-7.0",
             "183.31+-4.5", "183.31+-3.0", "183.31+-1.8", "183.31+-1.0")
CHANNEL_META = {
    "amsua": dict(frequency_ghz=_AMSUA_GHZ, polarisation=_AMSUA_POL, nedt_k=None,
                  source="NOAA KLM User's Guide, AMSU-A channel characteristics"),
    "atms": dict(frequency_ghz=_ATMS_GHZ,
                 polarisation=("QV", "QV") + ("QH",) * 13 + ("QV",) + ("QH",) * 6,
                 nedt_k=(0.7, 0.8, 0.9, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.75, 1.2, 1.2, 1.5, 2.4, 3.6, 0.5, 0.6, 0.8,
                         0.8, 0.8, 0.8, 0.9),
                 source="NOAA STAR JPSS ATMS SDR ATBD, D0001-M01-S01-001 Rev D (2026-04-22), Table 2 "
                        "(NEdT: the requirement column); a US Government work"),
    "mhs": dict(frequency_ghz=("89.0", "157.0", "183.311+-1.0", "183.311+-3.0", "190.311"),
                polarisation=("QV", "QV", "QH", "QH", "QV"), nedt_k=None,
                source="NOAA KLM User's Guide, MHS channel characteristics"),
    "mwhs2": dict(frequency_ghz=("89.0", "118.75+-0.08", "118.75+-0.2", "118.75+-0.3", "118.75+-0.8",
                                 "118.75+-1.1", "118.75+-2.5", "118.75+-3.0", "118.75+-5.0", "150.0",
                                 "183.31+-1.0", "183.31+-1.8", "183.31+-3.0", "183.31+-4.5", "183.31+-7.0"),
                  polarisation=None, nedt_k=None, source="WMO OSCAR, FY-3 MWHS-2 (polarisation not recorded here)"),
    "mwts2": dict(frequency_ghz=("50.3", "51.76", "52.8", "53.596", "54.4", "54.94", "55.5", "57.290344",
                                 "57.290344+-0.217", "57.290344+-0.3222+-0.048", "57.290344+-0.3222+-0.022",
                                 "57.290344+-0.3222+-0.010", "57.290344+-0.3222+-0.0045"),
                  polarisation=None, nedt_k=None, source="WMO OSCAR, FY-3 MWTS-2 (polarisation not recorded here)"),
}


class SatError(wis2.Wis2Error):
    """A radiance frame could not be built."""


# ----------------------------------------------------------------------------- helpers
def cycle_of(when) -> np.ndarray:
    """The six-hourly cycle whose [-3 h, +3 h) window holds ``when`` (datetime64)."""
    seconds = np.asarray(when, "datetime64[s]").astype(np.int64)
    six = 6 * 3600
    return (np.floor((seconds + 3 * 3600) / six).astype(np.int64) * six).astype("datetime64[s]")


def planck_bt(radiance_mw, wavenumber_cm) -> np.ndarray:
    """Brightness temperature (K) of radiance in mW m-2 sr-1 (cm-1)-1; NaN where not positive."""
    radiance = np.asarray(radiance_mw, float)
    nu = np.asarray(wavenumber_cm, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        bt = PLANCK_C2 * nu / np.log(1.0 + PLANCK_C1 * nu ** 3 / radiance)
    return np.where(radiance > 0, bt, np.nan)


def cris_wavenumber_cm(channels) -> np.ndarray:
    """Centre wavenumber (cm-1) of CrIS FSR channels 1-2211."""
    channels = np.asarray(channels, np.int64)
    out = np.full(channels.shape, np.nan)
    for start, first, last in CRIS_BANDS:
        inside = (channels >= first) & (channels <= last)
        out[inside] = start + CRIS_SPACING_CM * (channels[inside] - first)
    return out


def window_rows(group, start, end, counts: Counter, label: str):
    """Every row of ``group`` with ``time`` in [start, end]: (index, time). Scans the whole time array
    (the radiance groups are not in time order: relays arrive late)."""
    lo, hi = wis2._window(start, end)
    scan = _SCANS.get(label)
    if scan is not None and scan[0] <= lo and hi <= scan[1]:  # build_sensor's one scan, cut to this piece
        keep = (scan[3] >= lo) & (scan[3] <= hi)
        counts[f"{label}_in_window"] += int(keep.sum())
        return scan[2][keep], scan[3][keep]
    times = group["time"]
    index, when = [], []
    for a in range(0, times.shape[0], TIME_BLOCK):
        b = min(times.shape[0], a + TIME_BLOCK)
        t = wis2._times(times, np.arange(a, b))
        rows = np.flatnonzero((t >= lo) & (t <= hi))
        index.append(rows + a)
        when.append(t[rows])
    counts[f"{label}_rows_scanned"] += int(times.shape[0])
    index = np.concatenate(index) if index else np.zeros(0, np.int64)
    when = np.concatenate(when) if when else np.zeros(0, "datetime64[s]")
    counts[f"{label}_in_window"] += int(index.size)
    return index, when


def _block_read(array, index, columns=None, workers=READ_WORKERS) -> np.ndarray:
    """``array[index]`` (sorted rows), optionally only ``columns``, a bounded block of rows at a time."""
    index = np.asarray(index, np.int64)
    row_bytes = int(np.prod(array.shape[1:], dtype=np.int64)) * np.dtype(getattr(array, "dtype", "f8")).itemsize
    # READ_BYTES bounds the reads in flight together: each of the workers gets a share of it.
    budget = READ_BYTES // max(1, workers)
    step = int(max(1, min(READ_ROWS, budget // max(1, 4 * row_bytes))))
    # Scattered rows decode a whole chunk each: a read also touches at most its share of READ_BYTES in chunks
    # (IASI, 261 x 8461 x 4 B = 8.8 MB a chunk: 7 chunks a read with 4 workers).
    chunk_rows = int((getattr(array, "chunks", None) or (step,))[0])
    max_chunks = max(1, budget // max(1, chunk_rows * row_bytes))
    chunk = index // chunk_rows
    group = (np.cumsum(np.r_[True, chunk[1:] != chunk[:-1]]) - 1) // max_chunks if index.size else chunk
    cuts = np.flatnonzero(np.diff(group)) + 1
    parts = [p[i:i + step] for p in np.split(index, cuts) for i in range(0, p.size, step)]

    def one(rows):
        values = wis2._read(array, rows)
        return values if columns is None else values[:, columns]

    if not parts:
        width = array.shape[1] if columns is None else len(columns)
        return np.zeros((0, width), array.dtype)
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(parts)))) as pool:
        return np.concatenate(list(pool.map(one, parts)))


def _zarr_concurrency(limit):
    """A context with zarr's ``async.concurrency`` at ``limit`` (None: unchanged)."""
    import contextlib
    if limit is None:
        return contextlib.nullcontext()
    try:
        import zarr
    except ImportError:  # the test stores are not zarr
        return contextlib.nullcontext()
    return zarr.config.set({"async.concurrency": int(limit)})


def _first_arrivals(keys: dict, received, counts: Counter, label: str) -> np.ndarray:
    """Positions of one copy per footprint key (the first to arrive; unknown arrival last)."""
    arrival = np.where(np.isnat(received), np.iinfo(np.int64).max, received.astype("datetime64[s]").astype(np.int64))
    order = np.argsort(arrival, kind="stable")
    stacked = np.stack([np.asarray(v)[order] for v in keys.values()], axis=1)
    _, first = np.unique(stacked, axis=0, return_index=True)
    keep = np.sort(order[first])
    counts[f"{label}_duplicate_copy"] += int(len(arrival) - keep.size)
    return keep


def _footprints(group, sensor, start, end, box, counts, label):
    """Window, box, platform, quality-flag and duplicate selection: (index, columns dict)."""
    index, when = window_rows(group, start, end, counts, label)
    if index.size:
        lat, lon = wis2._column(group["latitude"], index), wis2._column(group["longitude"], index)
        inside = wis2.in_box(lat, lon, box)
        index, when = index[inside], when[inside]
    if index.size:
        ok = wis2._quality_ok(group, "quality_flag", index, counts, label)
        index, when = index[ok], when[ok]
    said = wis2._column(group["satellite_identifier"], index) if index.size else np.zeros(0)
    if index.size and sensor.platforms:
        known = np.isin(said, sensor.platforms)
        for sid in np.unique(said[~known]):
            counts[f"{label}_satellite_{int(sid) if np.isfinite(sid) else -1}_not_used"] += int((said == sid).sum())
        index, when, said = index[known], when[known], said[known]
    cols = {"index": index, "time": when, "said": said}
    if not index.size:
        cols.update({name: np.zeros(0) for name in ("latitude", "longitude", "satellite_azimuth_angle",
                     "solar_azimuth_angle", "field_of_view_number", "field_of_regard_number", "scan_line_number",
                     "satellite_zenith_angle", "solar_zenith_angle")})
        return cols
    for name in ("latitude", "longitude", "satellite_azimuth_angle", "solar_azimuth_angle", "field_of_view_number",
                 "field_of_regard_number", "scan_line_number"):
        cols[name] = wis2._column(group[name], index) if name in group else np.full(index.size, np.nan)
    marker = ZERO_BASED_FOV.get(sensor.group)
    if marker and "source_key" in group:
        zero = np.char.find(wis2._texts(group["source_key"], index).astype(str), marker) >= 0
        cols["field_of_view_number"] = np.where(zero, cols["field_of_view_number"] + 1, cols["field_of_view_number"])
        counts[f"{label}_fov_renumbered"] += int(zero.sum())
    for name in ("satellite_zenith_angle", "solar_zenith_angle"):
        cols[name] = wis2._value(group, name, index, counts, label)
    position = cols["field_of_regard_number"] if "field_of_regard_number" in group else cols["field_of_view_number"]
    keys = {"said": said, "time": when.astype(np.int64), "position": np.nan_to_num(position, nan=-1),
            "detector": np.nan_to_num(cols["field_of_view_number"], nan=-1),
            "lat": np.round(cols["latitude"], 3), "lon": np.round(cols["longitude"], 3)}
    keep = _first_arrivals(keys, wis2._received(group, index), counts, label)
    return {k: v[keep] for k, v in cols.items()}


def _flags(group, name, index):
    if name not in group:
        return None
    values = wis2._column(group[name], index)
    return np.where(np.isfinite(values), values, -1).astype(np.int64)


# ----------------------------------------------------------------------------- frames
def _table(name: str, cols: dict, channels, values, *, extra: dict | None = None, detector=None,
           scan_position=None, flags: dict | None = None):
    """The wide pyarrow table of one sensor (see the module notes)."""
    import pyarrow as pa
    n = len(cols["index"])
    nchan = len(channels)
    values = np.asarray(values, np.float32).reshape(n, nchan)
    position = cols["field_of_view_number"] if scan_position is None else scan_position

    def unsigned(v, typ):
        v = np.asarray(v, float)
        return pa.array(np.where(np.isfinite(v), v, 0).astype(np.int64), mask=~np.isfinite(v)).cast(typ)

    def floats(v):
        return pa.array(np.asarray(v, np.float32), from_pandas=True)

    time_ns = cols["time"].astype("datetime64[ns]")
    arrays = {
        "time": pa.array(time_ns),
        "class": pa.array(np.full(n, "rad", object), pa.string()),
        "lat": floats(cols["latitude"]),
        "lon": floats(np.mod(cols["longitude"], 360.0)),
        "elev": floats(np.full(n, np.nan)),
        "scan_position": unsigned(position, pa.uint16()),
        "scan_line": unsigned(cols["scan_line_number"], pa.uint32()),
    }
    if detector is not None:
        arrays["detector"] = unsigned(detector, pa.uint16())
    arrays.update({
        "solza": floats(cols["solar_zenith_angle"]),
        "solaza": floats(cols["solar_azimuth_angle"]),
        "satellite_za": floats(np.abs(cols["satellite_zenith_angle"])),
        "satellite_aza": floats(cols["satellite_azimuth_angle"]),
    })
    for flag, (values_, typ) in (flags or {}).items():
        if values_ is not None:
            arrays[flag] = pa.array(np.maximum(values_, 0), mask=values_ < 0).cast(typ)
    arrays["satellite"] = pa.array([PLATFORMS.get(int(s), f"said-{int(s)}") for s in cols["said"]], pa.string())
    arrays["cycle_time"] = pa.array(cycle_of(cols["time"]).astype("datetime64[ns]"))
    arrays["quality"] = pa.FixedSizeListArray.from_arrays(pa.array(np.zeros(n * nchan, np.uint32)), nchan)
    flat = values.reshape(-1)
    arrays[f"observation_{name}"] = pa.FixedSizeListArray.from_arrays(
        pa.array(flat, pa.float32(), mask=~np.isfinite(flat)), nchan)
    for key, value in (extra or {}).items():
        arrays[key] = value
    table = pa.table(arrays)
    order = np.lexsort((time_ns.astype(np.int64), cycle_of(cols["time"]).astype(np.int64)))
    return table.take(pa.array(order))


def mw_frame(root, name: str, start, end, counts: Counter, box=GLOBE, ta_table=None):
    """A microwave sounder's wide frame (``amsua`` in antenna temperature, the rest as WIS2 carries them)."""
    import pyarrow as pa
    sensor = SENSORS[name]
    group = wis2._group(root, f"satellite/{sensor.group}")
    label = name
    channels = np.asarray(group["channel_number"][:], int).reshape(-1)
    cols = _footprints(group, sensor, start, end, box, counts, label)
    index = cols["index"]
    bt = np.zeros((0, channels.size))
    if index.size:
        bt = np.asarray(_block_read(group["brightness_temperature"], index), float)
        fill = wis2._fill(wis2._attrs(group["brightness_temperature"]))
        if fill is not None:
            bt[bt == fill] = np.nan
        if "brightness_temperature_quality" in group:
            q = np.asarray(_block_read(group["brightness_temperature_quality"], index), float).reshape(bt.shape)
            flagged = np.isfinite(q) & (q != 0) & np.isfinite(bt)
            counts[f"{label}_brightness_temperature_quality"] += int(flagged.sum())
            bt[flagged] = np.nan
        gross = np.isfinite(bt) & ((bt < BT_BOUNDS[0]) | (bt > BT_BOUNDS[1]))
        counts[f"{label}_brightness_temperature_out_of_bounds"] += int(gross.sum())
        bt[gross] = np.nan
        if name == "amsua":
            bt = to_antenna_temperature(bt, cols["said"], cols["field_of_view_number"], channels,
                                        ta_table or load_ta_table(), counts)
        valid = np.isfinite(bt).any(axis=1)
        counts[f"{label}_no_valid_channel"] += int((~valid).sum())
        cols = {k: v[valid] for k, v in cols.items()}
        bt = bt[valid]
    counts[f"{label}_footprints"] += int(len(cols["index"]))
    extra = {}
    for column in sensor.extras:
        if column in group and len(cols["index"]):
            extra[column] = pa.array(wis2._column(group[column], cols["index"]).astype(np.float32), from_pandas=True)
    flags = {"scan_quality": (_flags(group, "scan_quality_flags", cols["index"]), pa.uint32()),
             "granule_quality": (_flags(group, "granule_quality_flags", cols["index"]), pa.uint16())} \
        if len(cols["index"]) else {}
    return _table(name, cols, channels, bt, extra=extra, flags=flags), [int(c) for c in channels]


def ir_frame(root, name: str, start, end, counts: Counter, box=GLOBE, channels=None):
    """IASI or CrIS in brightness temperature on ``channels`` (default HealDA v2's 32)."""
    import pyarrow as pa
    sensor = SENSORS[name]
    group = wis2._group(root, f"satellite/{sensor.group}")
    label = name
    channels = np.asarray(HEALDA_IR32[name] if channels is None else channels, int)
    store_channels = np.asarray(group["channel_number"][:], int).reshape(-1)
    slot = {int(c): i for i, c in enumerate(store_channels)}
    missing = [int(c) for c in channels if int(c) not in slot]
    if missing:
        raise SatError(f"{name}: channels {missing} are not in the store's channel axis")
    columns = np.array([slot[int(c)] for c in channels])
    cols = _footprints(group, sensor, start, end, box, counts, label)
    index = cols["index"]
    bt = np.zeros((0, channels.size))
    if index.size:
        if name == "iasi":
            wavenumber = np.asarray(group["channel_central_wavenumber"][:], float)[columns] / 100.0
            with _zarr_concurrency(READ_CONCURRENCY.get(name)):
                scaled = np.asarray(_block_read(group["scaled_radiance"], index, columns), float)
                scale = np.asarray(_block_read(group["radiance_scale_factor"], index, columns), float)
            fill = wis2._fill(wis2._attrs(group["scaled_radiance"]))
            bad = (scale == wis2._fill(wis2._attrs(group["radiance_scale_factor"]))) | (scaled == fill)
            radiance = np.where(bad, np.nan, scaled * np.power(10.0, -scale) * 1e5)  # W/(m2 sr m-1) -> mW/(.. cm-1)
        else:
            wavenumber = cris_wavenumber_cm(channels)
            radiance = np.asarray(_block_read(group["radiance"], index, columns), float) * 1000.0
        bt = planck_bt(radiance, wavenumber)
        gross = np.isfinite(bt) & ((bt < BT_BOUNDS[0]) | (bt > BT_BOUNDS[1]))
        counts[f"{label}_brightness_temperature_out_of_bounds"] += int(gross.sum())
        bt[gross] = np.nan
        valid = np.isfinite(bt).any(axis=1)
        counts[f"{label}_no_valid_channel"] += int((~valid).sum())
        cols = {k: v[valid] for k, v in cols.items()}
        bt = bt[valid]
        for c, present in zip(channels, np.isfinite(bt).any(axis=0)):
            if not present:
                counts[f"{label}_channel_{int(c)}_absent"] += 1
    counts[f"{label}_footprints"] += int(len(cols["index"]))
    has = len(cols["index"]) > 0
    if name == "cris":
        flags = {"scan_quality": (_flags(group, "scan_quality_flags", cols["index"]), pa.uint32())} if has else {}
        table = _table(name, cols, channels, bt, detector=cols["field_of_view_number"],
                       scan_position=cols["field_of_regard_number"], flags=flags)
    else:
        flags = {"footprint_quality": (_flags(group, "gqis_quality_flag", cols["index"]), pa.uint8())} if has else {}
        table = _table(name, cols, channels, bt, flags=flags)
    return table, [int(c) for c in channels]


# Geostationary segment statistics (EUMETSAT ASR: per channel all-sky, clear, cloudy and low, mid,
# high cloud means, then the same six standard deviations; GK-2A CSR: clear-sky means then deviations).
ASR_SCENES = ("all", "clear", "cloudy", "low", "middle", "high")


def geo_frame(root, name: str, start, end, counts: Counter, box=GLOBE):
    """A geostationary ASR/CSR frame: the clear-sky mean brightness temperature per channel as the
    observation, with the all-sky mean, the standard deviations and the cloud amounts beside it."""
    import pyarrow as pa
    sensor = SENSORS[name]
    group = wis2._group(root, f"satellite/{sensor.group}")
    label = name
    cols = _footprints(group, sensor, start, end, box, counts, label)
    index = cols["index"]
    if not index.size:
        raise SatError(f"{name}: no segment in the window")
    freq = np.asarray(_block_read(group["satellite_channel_centre_frequency"], index), float)
    bt = np.asarray(_block_read(group["brightness_temperature"], index), float)
    cloud = np.asarray(_block_read(group["cloud_amount_in_segment"], index), float)
    cloud[cloud >= 2147483647] = np.nan  # the int32 fill
    if name == "ami_csr":
        width = 12
        channel_freq = freq[:, :width]
        mean, sd = bt[:, :width], np.full((len(index), width), np.nan)
        nsd = bt.shape[1] - width
        sd[:, :nsd] = bt[:, width:]
        clear, allsky = mean, np.full_like(mean, np.nan)
        cloud_total = cloud[:, 0]
        extra_cloud = {"cloud_amount": pa.array(cloud_total.astype(np.float32), from_pandas=True)}
    else:
        nchan = freq.shape[1]
        if bt.shape[1] != 2 * len(ASR_SCENES) * nchan:
            raise SatError(f"{name}: {bt.shape[1]} brightness temperatures for {nchan} channels, "
                           f"expected {2 * len(ASR_SCENES) * nchan}")
        stats = bt.reshape(len(index), 2, nchan, len(ASR_SCENES))
        channel_freq = freq
        clear, allsky = stats[:, 0, :, 1], stats[:, 0, :, 0]
        sd = stats[:, 1, :, 1]
        extra_cloud = {f"cloud_amount_{k}": pa.array(cloud[:, i].astype(np.float32), from_pandas=True)
                       for i, k in enumerate(("total", "low", "middle", "high")) if i < cloud.shape[1]}
    # one channel axis per sensor: the window's most common frequency set
    rounded = np.round(channel_freq / 1e9)
    keys, inverse, n_each = np.unique(np.nan_to_num(rounded, nan=-1), axis=0, return_inverse=True,
                                      return_counts=True)
    common = int(np.argmax(n_each))
    same = inverse.reshape(-1) == common
    counts[f"{label}_other_channel_set"] += int((~same).sum())
    axis_hz = np.nanmedian(np.where(same[:, None], channel_freq, np.nan), axis=0)
    usable = np.isfinite(axis_hz)
    clear, allsky, sd = clear[:, usable], allsky[:, usable], sd[:, usable]
    for array in (clear, allsky):
        array[(array < BT_BOUNDS[0]) | (array > BT_BOUNDS[1])] = np.nan
    valid = same & np.isfinite(clear).any(axis=1)
    counts[f"{label}_no_valid_channel"] += int((same & ~valid).sum())
    cols = {k: v[valid] for k, v in cols.items()}
    n = len(cols["index"])
    counts[f"{label}_footprints"] += n
    nchan = int(usable.sum())

    def lists(values):
        flat = np.asarray(values[valid], np.float32).reshape(-1)
        return pa.FixedSizeListArray.from_arrays(pa.array(flat, pa.float32(), mask=~np.isfinite(flat)), nchan)

    extra = {f"observation_{name}_allsky": lists(allsky), f"{name}_clear_sd": lists(sd),
             **{k: v.filter(pa.array(valid)) for k, v in extra_cloud.items()}}
    cols.setdefault("field_of_view_number", np.full(n, np.nan))
    cols["scan_line_number"] = np.full(n, np.nan)
    channels = list(range(1, nchan + 1))
    table = _table(name, cols, channels, clear[valid], extra=extra)
    return table, channels, [float(f) for f in axis_hz[usable]]


def channel_metadata(name: str, channels, root=None, frequencies_hz=None) -> dict:
    """Per channel: number, frequency (GHz) or wavenumber (cm-1), polarisation and noise, with sources."""
    sensor = SENSORS[name]
    out = {"channels": [int(c) for c in channels]}
    if sensor.kind == "ir":
        if name == "cris":
            out["wavenumber_cm"] = [float(w) for w in cris_wavenumber_cm(channels)]
            out["source"] = "CrIS FSR grid: 650 / 1210 / 2155 cm-1 + 0.625 cm-1 per channel in each band"
        else:
            out["wavenumber_cm"] = [645.0 + 0.25 * (int(c) - 1) for c in channels]
            out["source"] = "IASI L1C grid: 645 cm-1 + 0.25 cm-1 per channel (the store's channel_central_wavenumber)"
        out.update(polarisation=None, nedt_k=None)
        return out
    if sensor.kind == "geo":
        out["frequency_hz"] = list(frequencies_hz or [])
        out["wavelength_um"] = [round(2.99792458e14 / f, 3) for f in (frequencies_hz or [])]
        out.update(polarisation=None, nedt_k=None,
                   source="the segments' satellite_channel_centre_frequency (BUFR 0-02-153)")
        return out
    key = sensor.group
    meta = CHANNEL_META.get(key, {})
    if root is not None and "channel_centre_frequency" in wis2._group(root, f"satellite/{key}"):
        hz = np.asarray(wis2._group(root, f"satellite/{key}")["channel_centre_frequency"][:], float)
        out["frequency_hz_store"] = [float(f) for f in hz]
    for item in ("frequency_ghz", "polarisation", "nedt_k", "source"):
        out[item] = list(meta[item]) if isinstance(meta.get(item), tuple) else meta.get(item)
    if not meta:
        out["source"] = "the store's channel_centre_frequency only; polarisation and noise not recorded"
    return out


# ----------------------------------------------------------------------------- AMSU-A TB -> TA
def load_ta_table(path=AMSUA_TA_TABLE) -> dict:
    """The fitted AMSU-A TB -> TA table (see :func:`to_antenna_temperature`)."""
    path = Path(path)
    if not path.exists():
        raise SatError(f"no AMSU-A antenna-temperature table at {path}; fit one with tools/fit_wis2_amsua_ta.py")
    return json.loads(path.read_text(encoding="utf-8"))


def to_antenna_temperature(bt, said, fov, channels, table: dict, counts: Counter | None = None) -> np.ndarray:
    """WIS2 AMSU-A brightness temperature to NNJA ``1bamua`` antenna temperature, TA = a + b * TB per
    (satellite, channel, field of view); NaN for a channel the table does not use or a satellite it lacks."""
    counts = Counter() if counts is None else counts
    bt = np.asarray(bt, float)
    out = np.full(bt.shape, np.nan)
    fov = np.nan_to_num(np.asarray(fov, float), nan=0).astype(int)
    said = np.nan_to_num(np.asarray(said, float), nan=-1).astype(int)
    for sid in np.unique(said):
        rows = said == sid
        entry = table["satellites"].get(PLATFORMS.get(int(sid), ""))
        if entry is None:
            counts[f"amsua_satellite_{sid}_no_ta_fit"] += int(rows.sum())
            continue
        a, b = np.asarray(entry["a"], float), np.asarray(entry["b"], float)  # (channel, fov)
        used = np.asarray(entry["used"], bool)
        for k, channel in enumerate(channels):
            c = int(channel) - 1
            if not used[c]:
                continue
            f = fov[rows]
            inside = (f >= 1) & (f <= a.shape[1])
            values = np.full(f.size, np.nan)
            values[inside] = a[c, f[inside] - 1] + b[c, f[inside] - 1] * bt[rows, k][inside]
            out[rows, k] = values
        counts[f"amsua_{PLATFORMS.get(int(sid))}_channels_left_out"] = int((~used).sum())
    return out


# ----------------------------------------------------------------------------- build
def _ir_piece(root, name, start, end, box, scan):
    """ir_frame of one piece with ``scan`` (that piece's cut of the window scan): (table, channels, counts)."""
    counts, prior = Counter(), _SCANS.get(name)
    _SCANS[name] = scan
    try:
        table, channels = ir_frame(root, name, start, end, counts, box)
    finally:
        if prior is None:
            _SCANS.pop(name, None)
        else:
            _SCANS[name] = prior
    return table, channels, counts


# The child reads its arguments from one file and writes its result to another (anything it prints
# cannot corrupt them).
_PIECE_CHILD = ("import pickle, sys\n"
                "from woof.obs import wis2_e2s_sat as sat\n"
                "with open(sys.argv[1], 'rb') as f:\n"
                "    args = pickle.load(f)\n"
                "try:\n"
                "    out = ('ok', sat._ir_piece(*args))\n"
                "except sat.SatError as exc:\n"
                "    out = ('sat_error', str(exc))\n"
                "with open(sys.argv[2], 'wb') as f:\n"
                "    pickle.dump(out, f, protocol=5)\n")


def _fresh_process_piece(root, name, start, end, counts: Counter, box, scan):
    """``ir_frame`` of one piece in a child Python (the root, a read-only snapshot session, pickles)."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="woof-wis2-piece-") as tmp:
        given, result = Path(tmp) / "args.pkl", Path(tmp) / "result.pkl"
        given.write_bytes(pickle.dumps((root, name, start, end, box, scan), protocol=5))
        done = subprocess.run([sys.executable, "-c", _PIECE_CHILD, str(given), str(result)], check=False,
                              capture_output=True)
        if done.returncode != 0 or not result.is_file():
            raise SatError(f"{name}: the piece {start} to {end} failed in its own process "
                           f"(exit {done.returncode}): {done.stderr.decode(errors='replace')[-2000:]}")
        kind, value = pickle.loads(result.read_bytes())
    if kind == "sat_error":
        raise SatError(value)
    table, channels, piece_counts = value
    counts.update(piece_counts)
    return table, channels


def build_sensor(root, name: str, start, end, counts: Counter, box=GLOBE):
    """(table, channel metadata) of one sensor, built ``PIECE_HOURS`` of the window at a time."""
    import pyarrow as pa
    sensor = SENSORS.get(name)
    if sensor is None:
        raise SatError(f"unknown radiance sensor {name!r}; known: {', '.join(SENSORS)}")
    group = wis2._group(root, f"satellite/{sensor.group}")
    lo, hi = wis2._window(start, end)
    in_window = counts[f"{name}_in_window"]
    _SCANS[name] = (lo, hi) + window_rows(group, start, end, counts, name)
    counts[f"{name}_in_window"] = in_window  # counted again piece by piece
    tables, channels, hz = [], None, None
    try:
        step = np.timedelta64(PIECE_HOURS * 3600, "s")
        a = lo
        while a <= hi:
            b = min(hi, a + step - np.timedelta64(1, "s"))  # pieces do not overlap
            piece = (a.astype(object), b.astype(object))
            try:
                if sensor.kind == "mw":
                    table, channels = mw_frame(root, name, *piece, counts, box)
                elif name in FRESH_PROCESS:
                    scan = _SCANS[name]
                    keep = (scan[3] >= a) & (scan[3] <= b)
                    table, channels = _fresh_process_piece(root, name, *piece, counts, box,
                                                           (a, b, scan[2][keep], scan[3][keep]))
                elif sensor.kind == "ir":
                    table, channels = ir_frame(root, name, *piece, counts, box)
                else:
                    table, channels, piece_hz = geo_frame(root, name, *piece, counts, box)
                    hz = piece_hz if hz is None else hz
            except SatError as exc:
                if "no segment in the window" not in str(exc):
                    raise
                table = None
            if table is not None:
                tables.append(table)
            a = a + step
    finally:
        _SCANS.pop(name, None)
    if not tables:
        raise SatError(f"{name}: no segment in the window")
    filled = [t for t in tables if t.num_rows]  # an empty piece's table lacks the flag columns
    table = pa.concat_tables(filled) if filled else tables[0]
    if sensor.kind == "mw":
        meta = channel_metadata(name, channels, root)
        if name == "amsua":
            table_meta = load_ta_table()
            meta["antenna_temperature"] = {k: table_meta[k] for k in ("method", "fitted", "window", "snapshot",
                                                                      "threshold_k", "source") if k in table_meta}
            meta["antenna_temperature"]["left_out"] = {
                s: [i + 1 for i, u in enumerate(e["used"]) if not u] for s, e in table_meta["satellites"].items()}
        return table, meta
    if sensor.kind == "ir":
        return table, channel_metadata(name, channels)
    return table, channel_metadata(name, channels, frequencies_hz=hz)


__all__ = ["FED", "FINE_TUNING", "HEALDA_IR32", "SENSORS", "build_sensor", "channel_metadata", "cris_wavenumber_cm",
           "cycle_of", "geo_frame", "ir_frame", "load_ta_table", "mw_frame", "planck_bt", "to_antenna_temperature",
           "window_rows"]
