"""Off-cycle data assimilation: the background, the SST days and the observation bins of an analysis at any minute.

An Earth-2 analysis row (AIDA, HealDA v2) takes its analysis time ``T`` at minute resolution. This module
holds the pure timing and blending rules both woof (planning, the receipt) and the Earth-2 runner (which
imports no woof package and loads this file by path) use:

* :func:`background_plan`: which forecast gives the background valid at ``valid``: the field valid exactly
  then (an analysis, lead 0), a lead of an earlier init landing on it, or the two leads bracketing it, with
  the weight of each.
* :func:`blend`: the per-variable interpolation between two bracketing leads. An instantaneous field is
  interpolated linearly; an accumulated one (a total over the period ending at its lead) as a rate, so
  bracketing leads with different accumulation periods still give the period the caller asks for.
* :func:`sst_plan`: the bracketing daily SST analyses (each valid at 12 UTC) and their weights, holding the
  latest day when the later one is not published.
* :func:`aida_bins`: the observation files of an AIDA update relative to ``T`` itself, so an analysis at
  07:40 reads the reports within its window of 07:40 rather than of the clock hour.
* :func:`nearest_on_clock` and :func:`shift_frame`: HealDA v2 off its clock runs at the nearest three-hour
  time with every report moved by the same offset, so each keeps its offset from ``T``.

No function here imports the network, torch or earth2studio (numpy and pandas are imported where used).
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

#: Synoptic analysis hours HealDA v2 was trained on (healda.datasets ... SYNOPTIC_HOURS, synoptic_only=True).
HEALDA_TRAINING_HOURS = (0, 6, 12, 18)

#: Accumulated fields among the Earth2Studio lexicon names a background may carry, by period in hours
#: (None: the period is the spacing between leads, as Earth2Studio's de-accumulated forecast sources give).
ACCUMULATED = {"tp": None, "tp06": 6, "tp03": 3, "tp01": 1, "ssrd": None, "strd": None, "ssr": None,
               "str": None, "sshf": None, "slhf": None, "ttr": None, "tsr": None, "e": None, "ro": None,
               "sf": None, "lsp": None, "cp": None}


def _hours(delta: timedelta) -> float:
    return delta.total_seconds() / 3600.0


def floor_to_clock(moment: datetime, hours: int) -> datetime:
    """``moment`` rounded down onto the ``hours`` clock of its day (00 UTC aligned)."""
    midnight = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight + timedelta(hours=(moment.hour // hours) * hours)


def on_clock(moment: datetime, hours: float) -> bool:
    """Whether ``moment`` falls on the ``hours`` clock (00 UTC aligned), to the second."""
    seconds = (moment - moment.replace(hour=0, minute=0, second=0, microsecond=0)).total_seconds()
    return moment.microsecond == 0 and seconds % (hours * 3600) == 0


def lead_on_grid(lead: float, grid: dict) -> bool:
    """Whether ``lead`` (hours) is a published lead of a forecast whose ``grid`` is
    ``{"step": 3, "max": 144, "step_beyond": 6, "max_beyond": 360}`` (the last two optional)."""
    if lead < 0 or lead != int(lead):
        return False
    lead = int(lead)
    if lead <= int(grid["max"]):
        return lead % int(grid["step"]) == 0
    beyond = grid.get("step_beyond")
    return bool(beyond) and lead <= int(grid.get("max_beyond", grid["max"])) and lead % int(beyond) == 0


def background_plan(valid: datetime, *, cycle_hours: int | None, grid: dict, init: datetime | None = None,
                    leads: tuple[float, float] | None = None) -> dict:
    """The forecast fields that give a background valid at ``valid``.

    ``init`` defaults to the latest init on the ``cycle_hours`` clock at or before ``valid``: its leads land
    on or bracket ``valid`` (``cycle_hours`` None: a forecast with one named init, which is not checked
    against a clock). ``leads`` names the two bracketing leads explicitly (a diagnostic: interpolating
    across a wider pair than the grid needs, e.g. to compare an interpolated background with the exact one).

    Returns ``{"valid", "init", "mode", "leads_hours", "weights"}``; ``mode`` is ``exact`` (the init itself,
    lead 0), ``lead`` (one lead landing on ``valid``) or ``interpolated`` (two leads, weights summing to 1).
    """
    if init is None:
        if not cycle_hours:
            raise ValueError("a background with no cycle clock needs its init named")
        init = floor_to_clock(valid, cycle_hours)
    if cycle_hours and not on_clock(init, cycle_hours):
        raise ValueError(f"background init {init:%Y-%m-%dT%H:%M} is not on the {cycle_hours} h cycle clock")
    offset = _hours(valid - init)
    if offset < 0:
        raise ValueError(f"background init {init:%Y-%m-%dT%H:%M} is after the valid time {valid:%Y-%m-%dT%H:%M}")
    plan = {"valid": valid.isoformat(), "init": init.isoformat()}
    if leads is None:
        if lead_on_grid(offset, grid):
            return plan | {"mode": "exact" if offset == 0 else "lead", "leads_hours": [int(offset)],
                           "weights": [1.0]}
        step = int(grid["step"]) if offset <= int(grid["max"]) else int(grid.get("step_beyond") or 0)
        if not step:
            raise ValueError(f"valid {valid:%Y-%m-%dT%H:%M} is {offset:g} h after {init:%Y-%m-%dT%H}, "
                             f"past the last published lead {grid['max']} h")
        low = math.floor(offset / step) * step
        if offset > int(grid["max"]) and low < int(grid["max"]):
            low = int(grid["max"])
        leads = (low, low + step)
    low, high = (float(lead) for lead in leads)
    if not (low < high and low <= offset <= high):
        raise ValueError(f"leads {low:g} and {high:g} h do not bracket {offset:g} h after {init:%Y-%m-%dT%H}")
    for lead in (low, high):
        if not lead_on_grid(lead, grid):
            raise ValueError(f"lead {lead:g} h is not a published lead ({grid})")
    weight = round((offset - low) / (high - low), 6)
    return plan | {"mode": "interpolated", "leads_hours": [int(low), int(high)],
                   "weights": [round(1.0 - weight, 6), weight]}


def kind(variable: str) -> str:
    """``accumulated`` for the totals :data:`ACCUMULATED` names, else ``instantaneous``."""
    return "accumulated" if variable in ACCUMULATED else "instantaneous"


def blend(low, high, weight: float, variables, *, periods=(None, None), target_period=None):
    """``low`` and ``high`` (arrays with the variable on axis 0) blended at ``weight`` on ``high``, variable
    by variable.

    ``variables`` lists the names along axis 0 of ``low`` and ``high``. Instantaneous fields interpolate
    linearly. Accumulated fields interpolate as rates: each value over its period (``periods``, hours, per
    side; a variable's own period from :data:`ACCUMULATED` when it has one), blended, times
    ``target_period`` (default: the low side's period). Returns ``(blended, kinds)`` with ``kinds`` the
    ``{variable: description}`` the receipt records.
    """
    import numpy as np
    low = np.asarray(low)
    high = np.asarray(high)
    if low.shape != high.shape or low.shape[0] != len(variables):
        raise ValueError(f"blend: shapes {low.shape} and {high.shape} for {len(variables)} variables")
    out = np.empty(np.broadcast_shapes(low.shape, high.shape), dtype=np.result_type(low, high, np.float32))
    kinds = {}
    for index, variable in enumerate(variables):
        if kind(variable) == "instantaneous":
            out[index] = (1.0 - weight) * low[index] + weight * high[index]
            kinds[variable] = "instantaneous: linear"
            continue
        own = ACCUMULATED[variable]
        period_low = own or periods[0]
        period_high = own or periods[1]
        if not period_low or not period_high:
            raise ValueError(f"blend: {variable} is accumulated but its period is unknown")
        period = own or target_period or period_low
        out[index] = ((1.0 - weight) * low[index] / period_low + weight * high[index] / period_high) * period
        kinds[variable] = f"accumulated: rate over {period_low:g}/{period_high:g} h, x {period:g} h"
    return out, kinds


def sst_plan(moment: datetime, *, published=None) -> dict:
    """The daily SST analyses (each valid at 12 UTC) bracketing ``moment`` and their weights.

    ``published(day) -> bool`` says whether a day's field exists; when the later day is not published the
    earlier is held (weight 1). Returns ``{"mode", "days", "weights"}`` with ``mode`` ``exact`` (``moment`` is
    12 UTC), ``interpolated`` or ``held``.
    """
    noon = moment.replace(hour=12, minute=0, second=0, microsecond=0)
    first = noon if moment >= noon else noon - timedelta(days=1)
    weight = round(_hours(moment - first) / 24.0, 6)
    if weight == 0:
        return {"mode": "exact", "days": [f"{first:%Y-%m-%d}"], "weights": [1.0]}
    second = first + timedelta(days=1)
    if published is not None and not published(second.date()):
        return {"mode": "held", "days": [f"{first:%Y-%m-%d}"], "weights": [1.0],
                "missing": f"{second:%Y-%m-%d}"}
    return {"mode": "interpolated", "days": [f"{first:%Y-%m-%d}", f"{second:%Y-%m-%d}"],
            "weights": [round(1.0 - weight, 6), weight]}


def aida_bins(hours, valid: datetime, window=(-1.5, 1.5)):
    """The hourly AIDA observation files an update at ``valid`` reads.

    AIDA's packed hours are named by their end: the file of hour ``H`` holds the reports in ``[H - 1 h, H)``
    (weathermesh5c ``_reltime``), and an update reads those within ``window`` hours of ``valid``. A file
    overlaps that window when ``valid + window[0] < H < valid + window[1] + 1 h``. At a whole hour this is
    Earth2Studio 1.0.0's own ``(valid - 2 h, valid + 2 h]``; at 07:30 the window ends at 09:00, so the 10 file
    (09:00 onwards) is not read. At 07:40 that fixed selection ends with the 09
    file, so the reports at 09:00 itself (the 09 UTC synoptic hour, filed in the 10 file) are dropped from a
    window that runs to 09:10; this one keeps the 10 file.
    """
    low = valid + timedelta(hours=window[0])
    high = valid + timedelta(hours=window[1] + 1)
    return [(hour, values) for hour, values in hours if low < hour < high]


def nearest_on_clock(moment: datetime, hours: int = 3) -> datetime:
    """The time on the ``hours`` clock (00 UTC aligned) nearest ``moment``; a tie takes the earlier."""
    low = floor_to_clock(moment, hours)
    if moment == low:
        return low
    high = low + timedelta(hours=hours)
    return low if moment - low <= high - moment else high


def archive_cycle(time):
    """The six-hourly NCEP file cycle holding each observation ``time`` (``datetime64[ns]``; NaT stays NaT).

    The rule HealDA's ``archive_cycle_and_window`` uses: ``floor((time + 3 h) / 6 h) * 6 h``.
    """
    import numpy as np
    time = np.asarray(time, dtype="datetime64[ns]")
    hour = 3_600_000_000_000
    missing = np.isnat(time)
    ticks = np.where(missing, 0, time.view(np.int64))
    cycle = ((ticks + 3 * hour) // (6 * hour) * (6 * hour)).view("datetime64[ns]")
    cycle[missing] = np.datetime64("NaT", "ns")
    return cycle


def shift_frame(frame, delta: timedelta, request_time: datetime):
    """An observation DataFrame with every time column moved by ``delta`` and ``attrs["request_time"]`` set.

    HealDA v2 reads its reports by the six-hourly archive file they came from, and its loaders take only
    analysis times on the three-hour clock. An analysis at 07:40 is run at the clock time nearest it with
    every report moved by the same ``delta``, so each report keeps its offset from the analysis time.
    ``cycle_time`` (the file) is recomputed from the moved ``time``.
    """
    import numpy as np
    import pandas as pd
    out = frame.copy()
    step = pd.Timedelta(delta)
    for name in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[name]):
            out[name] = out[name] + step
    if "cycle_time" in out.columns and "time" in out.columns:
        times = pd.to_datetime(out["time"])
        if getattr(times.dt, "tz", None) is not None:
            times = times.dt.tz_convert("UTC").dt.tz_localize(None)
        cycles = archive_cycle(times.to_numpy(dtype="datetime64[ns]"))
        cycles = pd.Series(cycles, index=out.index)
        dtype = out["cycle_time"].dtype
        zone = getattr(dtype, "tz", None)
        cycles = cycles.dt.tz_localize("UTC").dt.tz_convert(zone) if zone is not None else cycles
        out["cycle_time"] = cycles.astype(dtype)
    out.attrs = dict(frame.attrs)
    out.attrs["request_time"] = np.array([np.datetime64(request_time, "ns")])
    return out


def time_of_day_out_of_training(model_class: str, moment: datetime) -> bool:
    """Whether an analysis at ``moment`` lies off the times of day the model was trained at.

    HealDA v2 trained on the 00/06/12/18 UTC analyses only; AIDA on its three-hourly update clock.
    """
    if model_class == "HealDAv2":
        return not (moment.minute == 0 and moment.second == 0 and moment.hour in HEALDA_TRAINING_HOURS)
    return not on_clock(moment, 3)
