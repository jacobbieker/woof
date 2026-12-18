"""WIS2 frames as AIDA's observation slots, and the gap matrix between them (opt-in).

Earth2Studio's AIDA (WindBorne's WeatherMesh-5c with AIDA, ``earth2-aida``)
reads nine wide observation slots, in this order: ``1bmhs``, ``1bamua``,
``atms``, ``mtiasi``, ``gpsro``, ``adpupa``, ``windborne``, ``satwnd`` and
``adpsfc``. The archive's are NNJA level-1b radiances and raw (not PrepBUFR)
conventional dumps. :mod:`woof.obs.wis2_e2s` writes WIS2 in HealDA v2's
layouts; this module lays those frames out as AIDA's slots:

* ``adpsfc`` from the ``surface`` stream (SYNOP, ship and buoy): one row per
  report with ``t`` (t2m), ``td`` (d2m), ``u``/``v`` (10 m), ``pres`` (station)
  and ``msl``. Visibility and precipitation are absent (NaN). ``subset`` is the
  NCEP local subcategory AIDA filters on (1: NC000001 fixed land, NC001001 ship).
* ``adpupa`` from ``prepbufr``'s ADPUPA rows (TEMP): the mass and wind rows of a
  level joined into one, the dew point from specific humidity by the inversion
  weathermesh-5c applies itself.
* ``gpsro`` from ``gpsro``: the ionosphere-corrected bending angles and the
  refractivity levels, numbered per occultation (``report``) and paired level by
  level in profile order (``profile_level``); WIS2 keeps only levels it accepts,
  so a dropped level shifts the pairing above it. ``confidence`` is 100 (WIS2
  refuses profiles under 100 % and drops 0 % levels).
* ``satwnd`` from ``satwnd`` and ``1bamua`` from ``amsua`` (antenna temperature
  through the fitted table) as they are.

Modes are those of :mod:`woof.obs.e2s_obs_merge`: ``wis2`` takes the slots
above from WIS2 and the rest from NNJA; ``nnja+wis2`` adds each WIS2 report the
archive lacks; ``wis2-only`` leaves the others empty. Duplicate keys (the
archive frames carry only AIDA's fields): surface reports by class, position
(0.1 degree) and hour; soundings by station and six-hourly cycle; occultations
by minute and the lowest bending level's position (1 degree); winds by satellite,
ten minutes, position (0.1 degree) and pressure (10 hPa); radiances by
satellite, second and position (0.01 degree).

Loaded by path inside the Earth2Studio runtime (``woof/earth2_runner.py``),
so it imports nothing from ``woof``: only numpy, pandas and pyarrow.
"""
from __future__ import annotations

import numpy as np

SLOTS = ("1bmhs", "1bamua", "atms", "mtiasi", "gpsro", "adpupa", "windborne", "satwnd", "adpsfc")
WIS2_FOR_SLOT = {"1bamua": "amsua", "gpsro": "gpsro", "adpupa": "prepbufr", "satwnd": "satwnd",
                 "adpsfc": "surface"}
WIS2_STREAMS = ("prepbufr", "gpsro", "satwnd", "surface", "amsua")
MODES = ("nnja", "wis2", "nnja+wis2", "wis2-only")

#: Which archive and which WIS2 stream feed each AIDA slot (``None``: nothing), and why not.
GAP_MATRIX = {
    "1bmhs": {"nnja": "NNJAObsSat 1bmhs (MHS level-1b antenna temperature)", "wis2": None,
              "note": "WIS2 MHS is brightness temperature; no per-FOV antenna correction source"},
    "1bamua": {"nnja": "NNJAObsSat 1bamua (AMSU-A level-1b antenna temperature)", "wis2": "amsua",
               "note": "brightness temperature to antenna temperature by woof's fitted table (Metop-A/B/C)"},
    "atms": {"nnja": "NNJAObsSat atms (ATMS TDR antenna temperature)", "wis2": None,
             "note": "WIS2 ATMS is SDR brightness temperature; AIDA reads TDR antenna temperature"},
    "mtiasi": {"nnja": "NNJAObsSat mtiasi (IASI radiances, AIDA's 616 channels)", "wis2": None,
               "note": "WIS2's IASI frame is brightness temperature on HealDA v2's 32 channels; AIDA reads "
                       "radiances on its own 616"},
    "gpsro": {"nnja": "NNJAObsConv gpsro (bending angle and refractivity, profile metadata)", "wis2": "gpsro",
              "note": "levels paired in profile order; confidence 100"},
    "adpupa": {"nnja": "NNJAObsConv convbufr.adpupa (raw TEMP dump)", "wis2": "prepbufr",
               "note": "ADPUPA rows; mass and wind joined per level, dew point from q"},
    "windborne": {"nnja": None, "wis2": None,
                  "note": "WindBorne soundings need a WindBorne API key; the slot stays empty"},
    "satwnd": {"nnja": "NNJAObsSatwnd", "wis2": "satwnd", "note": "GOES and Himawari AMVs are absent from WIS2"},
    "adpsfc": {"nnja": "NNJAObsConv convbufr.adpsfc (raw SYNOP/ship dump)", "wis2": "surface",
               "note": "no visibility or precipitation from WIS2"},
}
#: WIS2 reports AIDA has no slot for.
NOT_TAKEN = ("prepbufr AIRCFT (AMDAR)", "prepbufr PROFLR (wind profilers)", "prepbufr ASCATW (ASCAT)",
             "iasi and cris brightness temperature")

SURFACE_NAMES = {"t2m": "t", "d2m": "td", "u10m": "u", "v10m": "v", "sp": "pres", "msl": "msl"}
ADPSFC_VALUES = ("t", "td", "u", "v", "pres", "msl", "visibility", "tp:sum:3h", "tp:sum:24h")
ADPUPA_VALUES = ("t", "td", "u", "v", "pres")
SUBSET = {"ADPSFC": 1, "SFCSHP": 1}
HOUR = 3_600_000_000_000
MINUTE = 60_000_000_000


def archive_slots(mode: str) -> list:
    """The slots still read from NNJA under ``mode``."""
    if mode not in MODES:
        raise ValueError(f"unknown observation mode {mode!r}; known: {', '.join(MODES)}")
    if mode in ("nnja", "nnja+wis2"):
        return [s for s in SLOTS if GAP_MATRIX[s]["nnja"]]
    if mode == "wis2":
        return [s for s in SLOTS if GAP_MATRIX[s]["nnja"] and s not in WIS2_FOR_SLOT]
    return []


def _ns(values):
    import pandas as pd
    return np.asarray(pd.to_datetime(pd.Series(values).to_numpy()).astype("datetime64[ns]")).astype(np.int64)


def _floats(series):
    return np.asarray(series.astype("float64"), float)


def _lon180(lon):
    lon = np.mod(np.asarray(lon, float), 360.0)
    return np.where(lon >= 180.0, lon - 360.0, lon)


def dew_point_k(q, p_pa):
    """Dew point (K) from specific humidity (kg/kg) and pressure (Pa): weathermesh-5c's own inversion."""
    q, p_pa = np.asarray(q, float), np.asarray(p_pa, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        vapor = q * p_pa / (0.622 + 0.378 * q)
        log_vapor = np.log(vapor / 611.2)
        return 243.5 * log_vapor / (17.67 - log_vapor) + 273.15


def adpsfc(surface):
    """The ``surface`` long frame as AIDA's ``adpsfc`` slot (one row per report)."""
    import pandas as pd
    columns = ["time", "lat", "lon", "lon_native", "station", "station_elev", "subset", "class",
               *(f"observation_{v}" for v in ADPSFC_VALUES)]
    if surface is None or not len(surface):
        return pd.DataFrame({c: [] for c in columns}).astype({"time": "datetime64[ns]"})
    frame = pd.DataFrame({"time": _ns(surface["time"]), "lat": _floats(surface["lat"]),
                          "lon": np.mod(_floats(surface["lon"]), 360.0),
                          "station": surface["station"].astype(str).fillna("").to_numpy(),
                          "elev": np.nan_to_num(_floats(surface["elev"]), nan=-99999.0),
                          "class": surface["class"].astype(str).to_numpy(),
                          "variable": surface["variable"].astype(str).to_numpy(),
                          "observation": _floats(surface["observation"])})
    frame = frame[frame["variable"].isin(list(SURFACE_NAMES))]
    keys = ["time", "station", "lat", "lon", "elev", "class"]
    wide = frame.drop_duplicates(keys + ["variable"]).set_index(keys + ["variable"])["observation"]
    wide = wide.unstack("variable").reset_index()
    out = pd.DataFrame({"time": wide["time"].to_numpy().astype("datetime64[ns]"),
                        "lat": wide["lat"].to_numpy(float), "lon": wide["lon"].to_numpy(float),
                        "lon_native": _lon180(wide["lon"]), "station": wide["station"].to_numpy(),
                        "station_elev": np.where(wide["elev"] == -99999.0, np.nan, wide["elev"]),
                        "subset": wide["class"].map(SUBSET).fillna(0).astype(np.uint16).to_numpy(),
                        "class": wide["class"].to_numpy()})
    names = {target: source for source, target in SURFACE_NAMES.items()}
    for value in ADPSFC_VALUES:
        source = names.get(value)
        out[f"observation_{value}"] = (wide[source].to_numpy(float) if source in wide
                                       else np.full(len(wide), np.nan))
    return out.sort_values(["time", "station"], kind="stable").reset_index(drop=True)


def adpupa(prepbufr):
    """``prepbufr``'s ADPUPA rows as AIDA's ``adpupa`` slot (mass and wind joined per level)."""
    import pandas as pd
    columns = ["time", "lat", "lon", "lon_native", "station", *(f"observation_{v}" for v in ADPUPA_VALUES)]
    empty = pd.DataFrame({c: [] for c in columns}).astype({"time": "datetime64[ns]"})
    if prepbufr is None or not len(prepbufr):
        return empty
    rows = prepbufr[prepbufr["class"].astype(str) == "ADPUPA"]
    if not len(rows):
        return empty
    pres = _floats(rows["pres"])
    frame = pd.DataFrame({"time": _ns(rows["time"]), "station": rows["station"].astype(str).to_numpy(),
                          "level": np.round(pres).astype(np.int64), "lat": _floats(rows["lat"]),
                          "lon": np.mod(_floats(rows["lon"]), 360.0), "pres": pres,
                          **{v: _floats(rows[f"observation_{v}"]) for v in ("t", "q", "u", "v")}})
    joined = frame.groupby(["station", "time", "level"], sort=True, as_index=False).first()
    out = pd.DataFrame({"time": joined["time"].to_numpy().astype("datetime64[ns]"),
                        "lat": joined["lat"].to_numpy(float), "lon": joined["lon"].to_numpy(float),
                        "lon_native": _lon180(joined["lon"]), "station": joined["station"].to_numpy(),
                        "observation_t": joined["t"].to_numpy(float),
                        "observation_td": dew_point_k(joined["q"], joined["pres"]),
                        "observation_u": joined["u"].to_numpy(float), "observation_v": joined["v"].to_numpy(float),
                        "observation_pres": joined["pres"].to_numpy(float)})
    return out


def gpsro(frame):
    """WIS2 ``gpsro`` as AIDA's slot: occultations numbered, levels paired in profile order."""
    import pandas as pd
    columns = ["time", "lat", "lon", "elev", "report", "profile_level", "confidence", "ionosphere_corrected",
               "observation_gps", "observation_gps_refractivity"]
    if frame is None or not len(frame):
        return pd.DataFrame({c: [] for c in columns}).astype({"time": "datetime64[ns]"})
    out = pd.DataFrame({"time": _ns(frame["time"]).astype("datetime64[ns]"), "lat": _floats(frame["lat"]),
                        "lon": np.mod(_floats(frame["lon"]), 360.0), "elev": _floats(frame["elev"]),
                        "station": frame["station"].astype(str).to_numpy(),
                        "observation_gps": _floats(frame["observation_gps"]),
                        "observation_gps_refractivity": _floats(frame["observation_gps_refractivity"])})
    out["report"] = out.groupby(["station", "time"], sort=False).ngroup().astype(np.int64)
    bending = out["observation_gps"].notna()
    out["profile_level"] = 0
    for mask in (bending, ~bending & out["observation_gps_refractivity"].notna()):
        out.loc[mask, "profile_level"] = out[mask].groupby("report").cumcount().to_numpy() + 1
    out["profile_level"] = out["profile_level"].astype(np.int64)
    out["confidence"] = 100.0
    out["ionosphere_corrected"] = True
    return out[columns]


def satwnd(frame):
    """WIS2 ``satwnd`` with AIDA's fields."""
    import pandas as pd
    columns = ["time", "lat", "lon", "pres", "satellite_id", "satellite_za", "observation_u", "observation_v"]
    if frame is None or not len(frame):
        return pd.DataFrame({c: [] for c in columns}).astype({"time": "datetime64[ns]"})
    return pd.DataFrame({"time": _ns(frame["time"]).astype("datetime64[ns]"),
                         **{c: _floats(frame[c]) for c in columns[1:]}})


def amsua(frame):
    """WIS2 ``amsua`` (antenna temperature) as AIDA's ``1bamua``: the column names already match."""
    if frame is None:
        return None
    out = frame.copy()
    out.attrs = dict(getattr(frame, "attrs", {}) or {})
    return out


ADAPT = {"adpsfc": adpsfc, "adpupa": adpupa, "gpsro": gpsro, "satwnd": satwnd, "1bamua": amsua}


def adapt(wis2: dict) -> dict:
    """``{slot: frame}`` of AIDA's slots from ``{stream: frame}`` of WIS2's."""
    return {slot: ADAPT[slot](wis2.get(stream)) for slot, stream in WIS2_FOR_SLOT.items()}


def report_keys(slot: str, frame):
    """One key tuple per row (see the module notes); equal keys are taken as one report."""
    import pandas as pd
    n = len(frame)
    if slot == "adpsfc":
        return pd.DataFrame({"a": frame["class"].astype(str).to_numpy(),
                             "b": np.round(_floats(frame["lat"]), 1),
                             "c": np.round(np.mod(_floats(frame["lon_native"]), 360.0), 1),
                             "d": _ns(frame["time"]) // HOUR})
    if slot == "adpupa":
        return pd.DataFrame({"a": frame["station"].astype(str).str.strip().to_numpy(),
                             "b": np.zeros(n), "c": np.zeros(n),
                             "d": (_ns(frame["time"]) + 3 * HOUR) // (6 * HOUR)})
    if slot == "gpsro":
        keys = pd.DataFrame({"report": frame["report"].to_numpy(), "elev": _floats(frame["elev"]),
                             "lat": _floats(frame["lat"]), "lon": np.mod(_floats(frame["lon"]), 360.0),
                             "when": _ns(frame["time"]) // MINUTE,
                             "bending": frame["observation_gps"].notna().to_numpy()})
        low = keys[keys["bending"]].sort_values("elev", kind="stable").drop_duplicates("report")
        low = low.set_index("report")
        lat = keys["report"].map(low["lat"]).to_numpy(float)
        lon = keys["report"].map(low["lon"]).to_numpy(float)
        return pd.DataFrame({"a": np.full(n, ""), "b": np.round(lat), "c": np.round(np.mod(lon, 360.0)),
                             "d": keys["when"].to_numpy()})
    if slot == "satwnd":
        return pd.DataFrame({"a": np.nan_to_num(_floats(frame["satellite_id"]), nan=-1).astype(np.int64).astype(str),
                             "b": np.round(_floats(frame["lat"]), 1),
                             "c": np.round(np.mod(_floats(frame["lon"]), 360.0), 1),
                             "d": _ns(frame["time"]) // (10 * MINUTE) * 10_000
                             + np.round(_floats(frame["pres"]) / 1000.0).astype(np.int64)})
    if slot == "1bamua":
        return pd.DataFrame({"a": frame["satellite"].astype(str).to_numpy(),
                             "b": np.round(_floats(frame["lat"]), 2),
                             "c": np.round(np.mod(_floats(frame["lon"]), 360.0), 2),
                             "d": _ns(frame["time"]) // 1_000_000_000})
    raise ValueError(f"no report key for AIDA slot {slot!r}")


def unseen(slot: str, archive, wis2) -> np.ndarray:
    """True for each ``wis2`` row whose report key the archive frame lacks."""
    known = report_keys(slot, archive).drop_duplicates()
    known["_seen"] = True
    found = report_keys(slot, wis2).merge(known, how="left", on=["a", "b", "c", "d"])["_seen"]
    return found.isna().to_numpy()


def _channels(frame, sensor):
    channels = (getattr(frame, "attrs", None) or {}).get("channels") if frame is not None else None
    return [int(c) for c in channels[sensor]] if channels and sensor in channels else None


def _cast_like(rows, schema):
    """``rows`` as a table of ``schema``: the archive's columns and Arrow types, nulls where it lacks one."""
    import pyarrow as pa
    source = pa.Table.from_pandas(rows, preserve_index=False)
    columns = []
    for field in schema:
        if field.name in source.column_names:
            column = source[field.name]
            if pa.types.is_dictionary(field.type) and not pa.types.is_dictionary(column.type):
                column = column.cast(field.type.value_type).dictionary_encode()
                column = column.cast(field.type) if column.type != field.type else column
            elif column.type != field.type:
                column = column.cast(field.type, safe=False)
        else:
            column = pa.nulls(len(rows), field.type)
        columns.append(column)
    return pa.Table.from_arrays(columns, schema=schema)


def union(slot: str, archive, wis2):
    """``archive`` plus the ``wis2`` rows whose report it lacks, in the archive's types; (frame, rows added)."""
    import pandas as pd
    import pyarrow as pa
    if wis2 is None or not len(wis2):
        return archive, 0
    if archive is None or not len(archive):
        return wis2, len(wis2)
    new = unseen(slot, archive, wis2)
    added = wis2.loc[new].copy()
    if not len(added):
        return archive, 0
    if slot == "gpsro":  # occultation numbers stay distinct from the archive's
        added["report"] = added["report"] + int(np.nanmax(_floats(archive["report"]))) + 1
    import warnings
    with warnings.catch_warnings():  # attrs (ndarrays) are not schema metadata; combine restores them
        warnings.filterwarnings("ignore", message="Could not serialize pd.DataFrame.attrs")
        own = pa.Table.from_pandas(archive, preserve_index=False)
        table = pa.concat_tables([own, _cast_like(added, own.schema)])
    arrow_backed = any(isinstance(dtype, pd.ArrowDtype) for dtype in archive.dtypes)
    frame = table.to_pandas(types_mapper=pd.ArrowDtype) if arrow_backed else table.to_pandas()
    return frame, int(new.sum())


def combine(mode: str, archive: dict, wis2: dict, request_time) -> tuple[list, dict]:
    """AIDA's nine frames in slot order under ``mode``, and rows per slot by source.

    ``archive`` holds the NNJA frames (the slots :func:`archive_slots` names), ``wis2`` the adapted WIS2
    frames (:func:`adapt`). A slot with no frame is None. Every frame carries ``attrs["request_time"]``;
    ``1bamua`` keeps its channel axis, and a WIS2 axis unlike the archive's is left out.
    """
    import pandas as pd
    request_time = np.atleast_1d(np.asarray(request_time, dtype="datetime64[ns]"))
    frames, sources = [], {}
    for slot in SLOTS:
        own = archive.get(slot)
        extra = wis2.get(slot) if slot in WIS2_FOR_SLOT and mode != "nnja" else None
        axis = _channels(own, "amsua") if slot == "1bamua" else None
        if slot == "1bamua" and extra is not None:
            theirs = _channels(extra, "amsua")
            if axis is not None and theirs != axis:
                sources[slot] = {"wis2_channels_differ": True}
                extra = None
            axis = axis or theirs
        if mode == "nnja+wis2":
            frame, added = union(slot, own, extra)
            sources.setdefault(slot, {}).update(nnja=0 if own is None else int(len(own)), wis2=added)
        elif slot in WIS2_FOR_SLOT and mode in ("wis2", "wis2-only"):
            frame = extra
            sources.setdefault(slot, {}).update(wis2=0 if extra is None else int(len(extra)))
        else:
            frame = own
            sources.setdefault(slot, {}).update(nnja=0 if own is None else int(len(own)))
        if frame is not None:
            attrs = {**dict(getattr(extra, "attrs", None) or {}), **dict(getattr(own, "attrs", None) or {})}
            frame = pd.DataFrame(frame, copy=False)
            frame.attrs.update(attrs)
            frame.attrs["request_time"] = request_time
            if axis is not None:
                frame.attrs["channels"] = {"amsua": list(axis)}
        frames.append(frame)
    return frames, sources
