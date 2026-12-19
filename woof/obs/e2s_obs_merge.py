"""Put WIS2 frames beside or in place of an Earth2Studio DA model's own observation streams.

Loaded by path inside the Earth2Studio runtime (``woof/earth2_runner.py``),
so it imports nothing from ``woof``: only numpy, pandas and pyarrow. The
frames are :mod:`woof.obs.wis2_e2s`'s Parquet files.

Modes (``woof fetch --earth2-obs``):

``nnja``       the model's archive alone (the default; this module is not used).
``wis2``       the streams WIS2 covers (HealDA v2: ``prepbufr``, ``gpsro``,
               ``satwnd``, ``amsua``, ``iasi``, ``cris``) from WIS2; the rest
               (``atms``, ``amsub``, ``mhs``, ``airs``) from the archive.
``nnja+wis2``  the archive plus each WIS2 report it lacks.
``wis2-only``  WIS2 alone; the other streams are omitted.

In ``nnja+wis2`` a WIS2 row is dropped when the archive holds the same report:

* ``prepbufr``: surface reports (ADPSFC, SFCSHP) by class, mass or wind,
  station and hour; soundings (ADPUPA) by class, mass or wind, station and
  cycle; the rest (aircraft, profilers, scatterometer) by class, mass or wind,
  position (0.1 degree), minute and pressure (10 hPa).
* ``gpsro``: by satellite, transmitter and minute of the occultation.
* ``satwnd``: by satellite, NCEP subset and hour. A WIS2 (or direct-archive)
  wind is dropped when the archive holds any wind of the same satellite and
  subset in the same hour. Producers track, time and height the same imagery
  differently (Metop AVHRR winds in each archive, JMA's and NESDIS's Himawari
  winds), so one wind is never matched to one wind; each satellite-product-hour
  comes from one source, the archive's where it has it.
* radiances (``amsua``, ``iasi``, ``cris``): by satellite, second, scan position,
  detector and position (0.01 degree).

A radiance frame carries its channel axis in ``attrs["channels"]`` (the
model's adapter reads it); WIS2's must equal the archive's, else the WIS2 frame
is left out of that stream (``sources[stream]["wis2_channels_differ"]``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODES = ("nnja", "wis2", "nnja+wis2", "wis2-only")
RADIANCE_STREAMS = ("amsua", "iasi", "cris")
WIS2_STREAMS = ("prepbufr", "gpsro", "satwnd") + RADIANCE_STREAMS
STATION_CLASSES = ("ADPSFC", "SFCSHP")
SOUNDING_CLASSES = ("ADPUPA",)


def read_frames(directory, files: dict, channels: dict | None = None) -> dict:
    """``{stream: DataFrame}`` from ``{stream: file name}`` in ``directory``.

    A radiance frame keeps Arrow types (its channel lists stay fixed-size) and
    gets ``attrs["channels"] = {stream: channels[stream]}``.
    """
    import pandas as pd
    import pyarrow.parquet as pq
    frames = {}
    for stream, name in files.items():
        table = pq.read_table(Path(directory) / name)
        if stream in RADIANCE_STREAMS:
            frame = table.replace_schema_metadata(None).to_pandas(types_mapper=pd.ArrowDtype)
            if stream not in (channels or {}):
                raise ValueError(f"{stream}: a radiance frame needs its channel axis (the receipt's "
                                 f"'channels'); {Path(directory) / name} has none")
            frame.attrs["channels"] = {stream: list(channels[stream])}
        else:
            frame = table.to_pandas(ignore_metadata=True)
        frames[stream] = frame
    return frames


def nnja_streams(mode: str, streams) -> list:
    """The model's streams still read from its archive under ``mode``."""
    if mode not in MODES:
        raise ValueError(f"unknown observation mode {mode!r}; known: {', '.join(MODES)}")
    if mode == "nnja" or mode == "nnja+wis2":
        return list(streams)
    if mode == "wis2":
        return [s for s in streams if s not in WIS2_STREAMS]
    return []


def _ns(series):
    import pandas as pd
    values = pd.to_datetime(pd.Series(series).to_numpy())
    return np.asarray(values.astype("datetime64[ns]")).astype(np.int64)


def _floats(series):
    return np.asarray(series.astype("float64"), float)


def _strings(series):
    return np.asarray(series.astype(str), object)


KEY_COLUMNS = ("klass", "kind", "station", "when", "lat", "lon", "pres")


def report_keys(stream: str, frame):
    """A frame of :data:`KEY_COLUMNS`, one row per frame row; equal rows are taken as one report."""
    import pandas as pd
    n = len(frame)
    minute = 60_000_000_000
    keys = pd.DataFrame({"klass": np.full(n, ""), "kind": np.zeros(n, np.int64), "station": np.full(n, ""),
                         "when": np.zeros(n, np.int64), "lat": np.zeros(n), "lon": np.zeros(n),
                         "pres": np.zeros(n)})
    if n == 0:
        return keys
    if stream == "prepbufr":
        klass = _strings(frame["class"])
        by_station = np.isin(klass, STATION_CLASSES)
        by_cycle = np.isin(klass, SOUNDING_CLASSES)
        located = ~by_station & ~by_cycle
        keys["klass"] = klass
        keys["kind"] = np.nan_to_num((_floats(frame["type"]) // 100), nan=-1).astype(np.int64)
        keys["station"] = np.where(located, "", _strings(frame["station"]))
        keys["when"] = np.where(by_station, _ns(frame["report_time"]) // (60 * minute),
                                np.where(by_cycle, _ns(frame["cycle_time"]), _ns(frame["time"]) // minute))
        keys["lat"] = np.where(located, np.round(_floats(frame["lat"]), 1), 0.0)
        keys["lon"] = np.where(located, np.round(np.mod(_floats(frame["lon"]), 360.0), 1), 0.0)
        keys["pres"] = np.where(located, np.round(_floats(frame["pres"]) / 1000.0), 0.0)
        return keys
    if stream == "gpsro":
        keys["kind"] = np.nan_to_num(_floats(frame["type"]), nan=-1).astype(np.int64)
        keys["station"] = pd.Series(_strings(frame["station"])).str[4:].to_numpy()
        keys["when"] = _ns(frame["time"]) // minute
        return keys
    if stream in RADIANCE_STREAMS:
        keys["klass"] = _strings(frame["satellite"])
        keys["kind"] = _floats(frame["scan_position"]).astype(np.int64)
        keys["station"] = _strings(frame["detector"]) if "detector" in frame else ""
        keys["when"] = _ns(frame["time"]) // 1_000_000_000
        keys["lat"] = np.round(_floats(frame["lat"]), 2)
        keys["lon"] = np.round(np.mod(_floats(frame["lon"]), 360.0), 2)
        return keys
    if stream == "satwnd":
        keys["kind"] = np.nan_to_num(_floats(frame["satellite_id"]), nan=-1).astype(np.int64)
        keys["station"] = _strings(frame["subset"])
        keys["when"] = _ns(frame["time"]) // (60 * minute)
        return keys
    raise ValueError(f"no report key for stream {stream!r}")


def unseen(stream: str, archive, wis2) -> np.ndarray:
    """True for each ``wis2`` row whose report key the archive frame lacks."""
    known = report_keys(stream, archive).drop_duplicates()
    known["_seen"] = True
    found = report_keys(stream, wis2).merge(known, how="left", on=list(KEY_COLUMNS))["_seen"]
    return found.isna().to_numpy()


def _as_arrow_like(wis2, archive):
    """``wis2`` with the archive frame's columns and Arrow types, as a frame of the archive's kind."""
    import pyarrow as pa
    target = pa.Table.from_pandas(archive.iloc[:0], preserve_index=False).schema
    source = pa.Table.from_pandas(wis2, preserve_index=False)
    columns = []
    for field in target:
        if field.name in source.column_names:
            column = source[field.name]
            if pa.types.is_dictionary(field.type) and not pa.types.is_dictionary(column.type):
                column = column.cast(field.type.value_type).dictionary_encode()
                column = column.cast(field.type) if column.type != field.type else column
            elif column.type != field.type:
                column = column.cast(field.type, safe=False)
        else:
            column = pa.nulls(len(wis2), field.type)
        columns.append(column)
    return pa.Table.from_arrays(columns, schema=target)


def union(stream: str, archive, wis2):
    """``archive`` plus the ``wis2`` rows whose report it lacks; (frame, rows added)."""
    import pandas as pd
    import pyarrow as pa
    if wis2 is None or len(wis2) == 0:
        return archive, 0
    if archive is None:
        return wis2, len(wis2)
    new = unseen(stream, archive, wis2)
    added = wis2.loc[new]
    if not len(added):
        return archive, 0
    import warnings
    with warnings.catch_warnings():  # the frames' attrs (ndarrays) are not schema metadata; combine restores them
        warnings.filterwarnings("ignore", message="Could not serialize pd.DataFrame.attrs")
        table = pa.concat_tables([pa.Table.from_pandas(archive, preserve_index=False),
                                  _as_arrow_like(added, archive)], promote_options="permissive")
    arrow_backed = any(isinstance(dtype, pd.ArrowDtype) for dtype in archive.dtypes)
    frame = table.to_pandas(types_mapper=pd.ArrowDtype) if arrow_backed else table.to_pandas()
    if "cycle_time" in frame.columns:  # the adapter cuts each stream where its cycle changes
        frame = frame.sort_values("cycle_time", kind="stable").reset_index(drop=True)
    return frame, int(new.sum())


def combine(mode: str, streams, archive: dict, wis2: dict, request_time) -> tuple[list, dict]:
    """The model's frames in ``streams`` order under ``mode``, and rows per stream by source.

    ``archive`` holds the frames read from the model's archive (only those
    :func:`nnja_streams` names); ``wis2`` the WIS2 frames. A stream with no frame
    is None (omitted). Every frame carries ``attrs["request_time"]``.
    """
    import pandas as pd
    request_time = np.atleast_1d(np.asarray(request_time, dtype="datetime64[ns]"))
    frames, sources = [], {}
    for stream in streams:
        own = archive.get(stream)
        extra = wis2.get(stream) if stream in WIS2_STREAMS else None
        axis = _axis(stream, own, extra)
        if extra is not None and own is not None and axis is not None and _axis(stream, extra, None) != axis:
            sources[stream] = {"wis2_channels_differ": True}
            extra = None
        if mode == "nnja+wis2":
            frame, added = union(stream, own, extra)
            sources.setdefault(stream, {}).update(nnja=0 if own is None else int(len(own)), wis2=added)
        elif stream in WIS2_STREAMS and mode in ("wis2", "wis2-only"):
            frame = extra
            sources.setdefault(stream, {}).update(wis2=0 if extra is None else int(len(extra)))
        else:
            frame = own
            sources.setdefault(stream, {}).update(nnja=0 if own is None else int(len(own)))
        if frame is not None:
            # pandas 3 drops attrs in DataFrame(frame) and the union's rebuild; the adapters read them
            # (a radiance stream's attrs["channels"]), so the source frames' attrs are carried over
            attrs = {**dict(getattr(extra, "attrs", None) or {}), **dict(getattr(own, "attrs", None) or {})}
            frame = pd.DataFrame(frame, copy=False)
            frame.attrs.update(attrs)
            frame.attrs["request_time"] = request_time
            if axis is not None:
                frame.attrs["channels"] = {stream: list(axis)}
        frames.append(frame)
    return frames, sources


def _axis(stream, first, second):
    """The channel axis a radiance stream's frame declares (``attrs["channels"][stream]``), else None."""
    for frame in (first, second):
        channels = getattr(frame, "attrs", {}).get("channels") if frame is not None else None
        if channels and stream in channels:
            return [int(c) for c in channels[stream]]
    return None
