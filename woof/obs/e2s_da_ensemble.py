"""Ensemble initial conditions from the Earth-2 analysis rows: per-member observation sets (opt-in).

``woof fetch --source earth2-aida`` (or ``earth2-healda-v2``) with ``--member 0,1,...`` and at least one of
``--da-obs-thin``, ``--da-obs-perturb`` or (AIDA) ``--da-background-members`` runs one analysis per member,
each from its own observation set. ``--da-obs-deny`` removes whole observation types or platforms from every
member, and also works on a single run. Member 0 is the unperturbed control: it reads the observations as
fetched (after any deny) and AIDA's default background, so with no flags it is today's analysis.

Seeds. ``numpy.random.SeedSequence(base_seed).spawn(N)`` gives member ``k`` its child ``k`` (``N`` is one more
than the largest member id, so a member's noise does not depend on which other members run). Each operation on
each stream draws from the child's own grandchild ``SeedSequence(base_seed, spawn_key=(k, op, stream))``; the
receipt records the spawn keys as the member's noise ids.

The draws are keyed by report identity, not by row order: a report's uniform number (thinning) and an
observation's Gaussian number (perturbation) are a hash of its identifying columns (station, time, position,
pressure, type, ...) mixed with the stream key through splitmix64. The same frames give the same member set
however the archive happens to order its rows.

* Deny (``--da-obs-deny TYPES``, every member): a comma list of tokens, each matched case-insensitively against
  the stream or AIDA slot name (``adpsfc``, ``satwnd``, ``gpsro``, ``1bamua`` ...: the whole stream goes), the
  PrepBUFR message class (``ADPUPA``, ``AIRCFT``, ``SFCSHP`` ...), the PrepBUFR report type (``120``, ``220``),
  the satellite (``metop-b``) or the satellite id (``784``). ``stream:``, ``class:``, ``type:`` and
  ``satellite:`` prefixes restrict a token to one of them.
* Thinning (``--da-obs-thin FRACTION``, members 1..N-1): keep ``floor(FRACTION * n)`` of the ``n`` reports of
  each stratum, plus one more with probability ``frac(FRACTION * n)`` (a keyed draw), so every stratum keeps
  FRACTION of its reports on average and is never more than one report off. A stratum is one stream, one platform (message class, report type, satellite) and one
  ``bin_degrees`` latitude-longitude box (10 degrees). A report is the frame's ``report`` id where it carries one,
  else one station at one report time (``report_time``, else ``time``), else one row (a radiance footprint, an
  AMV). Every level of a kept sounding is kept.
* Perturbation (``--da-obs-perturb SCALE``, members 1..N-1): add ``SCALE * sigma_o * z``, ``z`` standard
  normal, to temperature, dew point, the wind components, mean sea-level pressure and surface station pressure.
  ``sigma_o`` is OBSPROC's observation error for the report's platform and pressure (WRFDA ``obserr.txt``, WRF
  v4.7.1, through :mod:`woof.obs.obserr_wrfda`; see :func:`obs_error_table`). Humidity (``q``), GPS-RO and
  radiances are not perturbed (OBSPROC's tables carry no error for them) and the receipt says so.

Loaded by path inside the Earth2Studio runtime (``woof/earth2_runner.py``), so it imports nothing from ``woof``
at module level: only numpy and pandas. :func:`obs_error_table` alone reads woof's OBSPROC port, on the woof side.
"""
from __future__ import annotations

import hashlib

import numpy as np

#: IFS ENS open data has 50 perturbed members; ``--da-background-members`` gives member k ENS member k + 1.
ENS_PERTURBED_MEMBERS = 50
BIN_DEGREES = 10.0
OPERATIONS = {"thin": 0, "perturb": 1}
#: Platform columns a stratum is drawn over, when the frame has them.
PLATFORM_COLUMNS = ("class", "type", "satellite", "satellite_id")
#: Columns that identify an observation (its noise key), when the frame has them.
KEY_COLUMNS = ("time", "report_time", "lat", "lon", "pres", "elev", "station", "type", "class", "report",
               "profile_level", "satellite", "satellite_id", "scan_position", "scan_line", "detector", "subset",
               "cycle_time")
#: The observation columns perturbed, and the OBSPROC slot whose error they take.
PERTURBED = {"observation_t": "t", "observation_td": "t", "observation_u": "u", "observation_v": "u",
             "observation_msl": "p", "observation_pres": "p"}
#: Station pressure is an observation only at the surface; elsewhere it is the level's coordinate.
SURFACE_CLASSES = ("ADPSFC", "SFCSHP", "MSONET")
#: PrepBUFR message class -> OBSPROC platform (``fm_decoder`` names); others take OBSPROC's DEFAULT (NCEP) profile.
CLASS_PLATFORM = {"ADPUPA": "SOUND", "ADPSFC": "SYNOP", "SFCSHP": "SHIP", "MSONET": "SYNOP", "AIRCFT": "AIREP",
                  "AIRCAR": "AMDAR", "PROFLR": "PROFL", "RASSDA": "PROFL", "VADWND": "PILOT", "SATWND": "SATOB",
                  "ASCATW": "QSCAT", "QKSWND": "QSCAT"}
#: A stream (an AIDA slot) whose rows carry no class.
STREAM_PLATFORM = {"adpupa": "SOUND", "windborne": "SOUND", "adpsfc": "SYNOP", "satwnd": "SATOB"}
#: OBSPROC platform -> an FM code ``fm_decoder`` maps to it (``obserr_wrfda._PLATFORM``); 0 is the DEFAULT case.
PLATFORM_FM = {"SYNOP": 12, "SHIP": 13, "METAR": 15, "BUOY": 18, "PILOT": 32, "SOUND": 35, "AMDAR": 42,
               "SATOB": 88, "AIREP": 96, "PROFL": 132, "QSCAT": 281, "DEFAULT": 0}
NOT_PERTURBED = ("humidity (q): OBSPROC carries a relative-humidity error only",
                 "GPS-RO bending angle and refractivity", "radiances (satellite brightness temperature)")
_MASK64 = (1 << 64) - 1


# ------------------------------------------------------------------ seeds

def default_seed(model_id: str, cycle) -> int:
    """The base seed when ``--seed`` is not given: from the row and the cycle (to the minute), below 2**63."""
    stamp = cycle if isinstance(cycle, str) else f"{cycle:%Y-%m-%dT%H:%M}"
    digest = hashlib.sha256(f"woof earth2 analysis ensemble|{model_id}|{stamp}".encode()).hexdigest()
    return int(digest[:15], 16)


def spawn(base_seed: int, count: int):
    """``SeedSequence(base_seed).spawn(count)``: child k is member k's."""
    return np.random.SeedSequence(int(base_seed)).spawn(int(count))


def member_plan(base_seed: int, members) -> list[dict]:
    """Each member's seed record: its spawn key, a 32-bit seed (the frame's ``earth2_generation_seed`` for
    members past the control) and its noise ids (the spawn keys of its thinning and perturbation streams)."""
    members = [int(m) for m in members]
    children = spawn(base_seed, max(members) + 1)
    plan = []
    for member in members:
        child = children[member]
        plan.append({"member": member, "spawn_key": [int(k) for k in child.spawn_key],
                     "seed": int(child.generate_state(1, np.uint32)[0]),
                     "noise_ids": {} if member == 0 else
                     {op: f"{int(base_seed)}/{member}/{index}" for op, index in OPERATIONS.items()},
                     "control": member == 0})
    return plan


def stream_key(base_seed: int, member: int, op: str, stream_index: int) -> int:
    """The 64-bit key of one member's operation on one stream: ``SeedSequence(base, spawn_key=(member, op,
    stream))``, the grandchild of the member's spawned child."""
    sequence = np.random.SeedSequence(int(base_seed), spawn_key=(int(member), OPERATIONS[op], int(stream_index)))
    low, high = (int(v) for v in sequence.generate_state(2, np.uint32))
    return (high << 32) | low


def _mix(values):
    """splitmix64's finaliser on a uint64 array (wrapping arithmetic)."""
    z = np.asarray(values, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def uniforms(hashes, key: int, salt: int = 0):
    """Uniform numbers in (0, 1), one per hash, for the stream ``key``."""
    with np.errstate(over="ignore"):
        mixed = _mix(np.asarray(hashes, dtype=np.uint64) ^ _mix(np.uint64((int(key) + int(salt)) & _MASK64)))
    return ((mixed >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def normals(hashes, key: int, salt: int = 0):
    """Standard normal numbers, one per hash (Box-Muller on two keyed uniforms)."""
    first = uniforms(hashes, key, 2 * salt + 1)
    second = uniforms(hashes, key, 2 * salt + 2)
    return np.sqrt(-2.0 * np.log(first)) * np.cos(2.0 * np.pi * second)


# ------------------------------------------------------------------ frames

def _pandas(frame):
    if frame is not None and type(frame).__module__.startswith("cudf"):
        return frame.to_pandas(), True
    return frame, False


def _like(result, original, was_cudf):
    result.attrs = dict(getattr(original, "attrs", {}) or {})
    if was_cudf:
        converted = type(original).from_pandas(result)
        try:
            converted.attrs = dict(result.attrs)
        except Exception:  # a cudf without attrs: the model reads request_time from the first frame that has it
            pass
        return converted
    return result


def _scalar_columns(pdf, names):
    out = []
    for name in names:
        if name not in pdf.columns:
            continue
        sample = pdf[name].dropna()
        if len(sample) and isinstance(sample.iloc[0], (list, tuple, np.ndarray, dict)):
            continue
        out.append(name)
    return out


def row_hashes(pdf):
    """One uint64 per row from its identifying columns; equal rows are told apart by their occurrence."""
    import pandas as pd
    columns = _scalar_columns(pdf, KEY_COLUMNS)
    if not columns:
        hashes = np.arange(len(pdf), dtype=np.uint64)
    else:
        hashes = pd.util.hash_pandas_object(pdf[columns], index=False).to_numpy(np.uint64)
    occurrence = pd.Series(hashes).groupby(hashes).cumcount().to_numpy(np.uint64)
    with np.errstate(over="ignore"):
        return _mix(hashes ^ _mix(occurrence))


def report_hashes(pdf, first):
    """One uint64 per report (``first`` rows of :func:`report_ids`): the hash of its report columns, which every
    row of the report shares, so the draw does not depend on row order; the first row's hash when there are none."""
    import pandas as pd
    columns = report_columns(pdf)
    if not columns:
        return row_hashes(pdf)[first]
    hashes = pd.util.hash_pandas_object(pdf.iloc[first][list(columns)], index=False).to_numpy(np.uint64)
    return _mix(hashes)


def report_columns(pdf):
    """The columns that name one report (see the module notes), or () for one row per report."""
    names = set(pdf.columns)
    if "report" in names:
        return tuple(c for c in ("report", "cycle_time", "station", "class") if c in names)
    if "station" in names and "report_time" in names:
        return tuple(c for c in ("station", "report_time", "class", "type") if c in names)
    if "station" in names and "time" in names:
        return tuple(c for c in ("station", "time", "class", "type") if c in names)
    return ()


def report_ids(pdf):
    """``(ids, first)``: each row's report number (0..R-1) and each report's first row."""
    columns = report_columns(pdf)
    if not columns:
        ids = np.arange(len(pdf))
    else:
        ids = pdf.groupby(list(columns), sort=False, dropna=False).ngroup().to_numpy()
    _, first = np.unique(ids, return_index=True)
    return ids, first


def canonical_rows(pdf, ids):
    """Each report's canonical row: the one with the smallest :func:`row_hashes` value, so the report's stratum box
    (from that row's position) does not depend on the order of its rows."""
    hashes = row_hashes(pdf)
    order = np.lexsort((hashes, ids))
    _, start = np.unique(ids[order], return_index=True)
    return order[start]


def strata(pdf, rows, stream, bin_degrees=BIN_DEGREES):
    """``(codes, hashes)``: the stratum number of each of ``rows`` (stream, platform columns and the
    latitude-longitude box) and one identity hash per stratum, from its label."""
    import pandas as pd
    part = pdf.iloc[rows]
    table = {"stream": np.full(len(part), str(stream), dtype=object)}
    for name in _scalar_columns(pdf, PLATFORM_COLUMNS):
        table[name] = part[name].astype(str).to_numpy()
    if "lat" in part.columns and "lon" in part.columns:
        lat = part["lat"].to_numpy(np.float64, na_value=np.nan)
        lon = np.mod(part["lon"].to_numpy(np.float64, na_value=np.nan), 360.0)
        table["lat_bin"] = np.floor(np.nan_to_num(lat, nan=-999.0) / bin_degrees)
        table["lon_bin"] = np.floor(np.nan_to_num(lon, nan=-999.0) / bin_degrees)
    frame = pd.DataFrame(table)
    codes = frame.groupby(list(table), sort=True, dropna=False).ngroup().to_numpy()
    _, first = np.unique(codes, return_index=True)
    hashes = pd.util.hash_pandas_object(frame.iloc[first], index=False).to_numpy(np.uint64)
    return codes, hashes


def _empty(pdf):
    return pdf.iloc[0:0].copy()


def _words(series):
    """A column as lower-case words; whole numbers without a decimal point (``120``, not ``120.0``)."""
    import pandas as pd
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        return series.astype(str).str.strip().str.lower().to_numpy()
    return series.astype("Float64").round().astype("Int64").astype(str).to_numpy()


DENY_PREFIXES = ("stream", "class", "type", "satellite")


def deny_token(token):
    """``(prefix, word)`` of a deny token (prefix "" when none); an unknown prefix is refused."""
    text = str(token).strip()
    kind, _, word = text.partition(":") if ":" in text else ("", "", text)
    kind, word = kind.strip().lower(), word.strip().lower()
    if kind and kind not in DENY_PREFIXES:
        raise ValueError(f"--da-obs-deny {text!r}: unknown prefix {kind!r}; use one of "
                         f"{', '.join(p + ':' for p in DENY_PREFIXES)} or a bare word")
    if not word:
        raise ValueError(f"--da-obs-deny {text!r}: name a stream, class, type or satellite")
    return kind, word


def denied_streams(tokens, streams):
    """The streams to leave unfetched: those ``tokens`` name, when every token names a whole stream and at
    least one stream is left. Any other token must see each table, to act on it or be refused."""
    tokens, names = [deny_token(token) for token in tokens or ()], {str(stream).lower() for stream in streams}
    if any(kind not in ("", "stream") or word not in names for kind, word in tokens):
        return []
    words = {word for _, word in tokens}
    return [stream for stream in streams if str(stream).lower() in words] if words < names else []


def deny(frame, stream, tokens, matched=None):
    """``frame`` without the rows any deny token matches, and the count removed. A token naming the stream
    empties it. ``matched``, a dict, gains each token's count of matching rows."""
    if frame is None or not tokens:
        return frame, 0
    pdf, was_cudf = _pandas(frame)
    keep = np.ones(len(pdf), dtype=bool)
    for token in tokens:
        kind, word = deny_token(token)
        hit = np.zeros(len(pdf), dtype=bool)
        if kind in ("", "stream") and word == str(stream).lower():
            hit[:] = True
        for column, kinds in (("class", ("", "class")), ("type", ("", "type")),
                              ("satellite", ("", "satellite")), ("satellite_id", ("", "satellite"))):
            if kind in kinds and column in pdf.columns:
                hit |= _words(pdf[column]) == word
        if matched is not None:
            matched[str(token)] = matched.get(str(token), 0) + int(hit.sum())
        keep &= ~hit
    removed = int(len(pdf) - keep.sum())
    if not removed:
        return frame, 0
    return _like(pdf[keep].reset_index(drop=True), frame, was_cudf), removed


def thin(frame, stream, fraction, key, bin_degrees=BIN_DEGREES):
    """Keep about ``fraction * n`` of the ``n`` reports of each stratum (see the module notes), chosen by the keyed
    uniforms."""
    if frame is None or len(frame) == 0:
        return frame, {"reports": 0, "kept": 0, "strata": 0}
    pdf, was_cudf = _pandas(frame)
    ids, _ = report_ids(pdf)
    first = canonical_rows(pdf, ids)
    stratum, labels = strata(pdf, first, stream, bin_degrees)
    hashes = report_hashes(pdf, first)
    draw = uniforms(hashes, key)
    order = np.lexsort((draw, stratum))
    counts = np.bincount(stratum)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order)) - starts[stratum[order]]
    # floor(f n), plus one with probability frac(f n) (a keyed draw per stratum): the expected kept share is
    # FRACTION in every stratum, however small, and a stratum never keeps more than one report off f n.
    share = fraction * counts
    quota = (np.floor(share) + (uniforms(labels, key, salt=1) < share - np.floor(share))).astype(np.int64)
    kept_report = rank < quota[stratum]
    keep = kept_report[ids]
    record = {"reports": int(len(first)), "kept": int(kept_report.sum()), "strata": int(len(counts)),
              "rows": int(len(pdf)), "rows_kept": int(keep.sum())}
    return _like(pdf[keep].reset_index(drop=True), frame, was_cudf), record


def sigma(table, platforms, slot, pressure_pa):
    """OBSPROC's error of ``slot`` (t, u, p) for each row's platform at its pressure (Pa)."""
    out = np.full(len(platforms), np.nan)
    pressure = np.asarray(pressure_pa, dtype=np.float64)
    for name in np.unique(platforms):
        entry = table["platforms"].get(str(name)) or table["platforms"]["DEFAULT"]
        column = entry[slot]
        levels = np.asarray(column["levels_pa"], dtype=np.float64)
        values = np.asarray(column["sigma"], dtype=np.float64)
        order = np.argsort(levels)
        levels, values = levels[order], values[order]
        mask = platforms == name
        x = pressure[mask]
        if column["interp"] == "log":
            out[mask] = np.interp(np.log(x), np.log(levels), values)
        else:
            out[mask] = np.interp(x, levels, values)
    return out


def row_platforms(pdf, stream):
    fallback = STREAM_PLATFORM.get(str(stream).lower(), "DEFAULT")
    if "class" not in pdf.columns:
        return np.full(len(pdf), fallback, dtype=object)
    classes = pdf["class"].astype(str).str.strip().str.upper()
    return classes.map(CLASS_PLATFORM).fillna(fallback).to_numpy(dtype=object)


def row_pressure(pdf):
    """The level pressure (Pa) each row's error is read at: ``pres``, else the observed pressure, else 1000 hPa."""
    pressure = np.full(len(pdf), np.nan)
    for name in ("pres", "observation_pres"):
        if name in pdf.columns:
            values = np.asarray(pdf[name].to_numpy(np.float64, na_value=np.nan), dtype=np.float64)
            pressure = np.where(np.isfinite(pressure), pressure, values)
    return np.where(np.isfinite(pressure) & (pressure > 0), pressure, 100000.0)


def perturb(frame, stream, scale, key, table):
    """Add ``scale * sigma_o * z`` to the perturbed observation columns (see :data:`PERTURBED`)."""
    import pandas as pd
    if frame is None or len(frame) == 0:
        return frame, {}
    pdf, was_cudf = _pandas(frame)
    columns = [name for name in _scalar_columns(pdf, PERTURBED) if name in PERTURBED]
    if not columns:
        return frame, {}
    pdf = pdf.copy()
    hashes = row_hashes(pdf)
    platforms = row_platforms(pdf, stream)
    pressure = row_pressure(pdf)
    surface = (pdf["class"].astype(str).str.strip().str.upper().isin(SURFACE_CLASSES).to_numpy()
               if "class" in pdf.columns else np.full(len(pdf), str(stream).lower() == "adpsfc"))
    record = {}
    for index, name in enumerate(sorted(columns)):
        values = np.asarray(pdf[name].to_numpy(np.float64, na_value=np.nan), dtype=np.float64)
        mask = np.isfinite(values)
        if name == "observation_pres":
            mask &= surface
        if not mask.any():
            continue
        error = sigma(table, platforms, PERTURBED[name], pressure)
        noise = normals(hashes, key, salt=index)
        updated = np.where(mask, values + float(scale) * error * noise, values)
        pdf[name] = pd.Series(updated, index=pdf.index).astype(pdf[name].dtype)
        record[name] = {"perturbed": int(mask.sum()),
                        "mean_sigma_o": round(float(np.mean(error[mask])), 4)}
    return _like(pdf, frame, was_cudf), record


def apply_member(frames, streams, spec, member, not_loaded=()):
    """One member's observation set: ``(frames, record)``. ``not_loaded``: the denied streams nobody fetched.

    Deny applies to every member; thinning and perturbation to members past the control. With nothing to do
    the frames come back as the same objects (member 0 with no deny is the deterministic run, byte for byte)."""
    member = int(member)
    tokens = list(spec.get("deny") or ())
    fraction = spec.get("thin")
    scale = spec.get("perturb")
    base = spec.get("base_seed")
    record = {"member": member, "deny": {}, "thin": {}, "perturb": {}}
    out = list(frames)
    matched = {str(token): int(bool(not_loaded)) for token in tokens}  # not_loaded: every token named a stream
    record["deny"].update({stream: "not loaded" for stream in not_loaded})
    for index, (stream, frame) in enumerate(zip(streams, frames)):
        current = frame
        if tokens:
            current, removed = deny(current, stream, tokens, matched)
            if removed:
                record["deny"][stream] = removed
        if member and fraction is not None and float(fraction) < 1.0:
            current, record["thin"][stream] = thin(current, stream, float(fraction),
                                                   stream_key(base, member, "thin", index),
                                                   float(spec.get("thin_bin_degrees", BIN_DEGREES)))
        if member and scale:
            current, done = perturb(current, stream, float(scale), stream_key(base, member, "perturb", index),
                                    spec["obs_error_table"])
            if done:
                record["perturb"][stream] = done
        out[index] = current
    idle = [token for token, count in matched.items() if not count]
    if idle:
        raise ValueError(f"--da-obs-deny {', '.join(idle)}: matched no report in any stream "
                         f"({', '.join(map(str, streams))}); name a stream, PrepBUFR class, report type or satellite "
                         "these observations carry")
    record["counts"] = {stream: 0 if frame is None else int(len(frame)) for stream, frame in zip(streams, out)}
    if member and scale:
        record["not_perturbed"] = list(NOT_PERTURBED)
        if not record["perturb"]:
            raise ValueError(f"--da-obs-perturb: member {member} has no conventional temperature, dew point, wind "
                             f"or surface pressure report to perturb in {', '.join(map(str, streams))}; "
                             "use --da-obs-thin or --da-background-members to vary it")
    return out, record


# ------------------------------------------------------------------ the woof side

def obs_error_table() -> dict:
    """OBSPROC's observation errors per platform, sampled on each table's own pressure levels.

    Source: WRFDA OBSPROC ``var/obsproc/obserr.txt`` (WRF v4.7.1, public domain; shipped as
    ``woof/obs/data/wrfda_obserr.txt``) read the way ``obs_err_afwa`` does by
    :class:`woof.obs.obserr_wrfda.ObsErrTable`. Temperature (and dew point, which OBSPROC gives the temperature
    error) interpolates linearly in ln p, wind and pressure linearly in p, flat past the ends, so the samples at
    the table levels reproduce ``ObsErrTable.errors`` at any pressure. Unmapped platforms take OBSPROC's DEFAULT
    case, the NCEP profile (``module_err_ncep``). Runs on the woof side only."""
    from woof.obs import obserr_wrfda as obsproc
    table = obsproc.ObsErrTable.load()
    slots = {"t": ("t", obsproc.LEVELS, "log"), "u": ("u", obsproc.WIND_LEVELS, "lin"),
             "p": ("p", obsproc.LEVELS, "lin")}
    platforms = {}
    for name, fm in PLATFORM_FM.items():
        entry = {"fm": fm}
        for slot, (key, levels, interp) in slots.items():
            entry[slot] = {"levels_pa": [float(p) for p in levels],
                           "sigma": [round(float(table.errors(fm, float(p))[key]), 6) for p in levels],
                           "interp": interp}
        platforms[name] = entry
    return {"source": "WRFDA OBSPROC var/obsproc/obserr.txt (WRF v4.7.1, public domain), obs_err_afwa as ported "
                      "in woof.obs.obserr_wrfda; DEFAULT is OBSPROC's NCEP profile (module_err_ncep)",
            "units": {"t": "K", "u": "m/s", "p": "Pa"},
            "class_platform": dict(CLASS_PLATFORM), "stream_platform": dict(STREAM_PLATFORM),
            "platforms": platforms}
