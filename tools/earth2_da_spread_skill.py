"""Spread and skill of an Earth-2 analysis ensemble against NNJA PrepBUFR reports.

Usage::

    python tools/earth2_da_spread_skill.py DIR [--obs REPORTS.parquet] [--out SCORES.json]

``DIR`` is a ``woof fetch --source earth2-aida|earth2-healda-v2 --member 0,1,... --da-obs-*`` folder: its
``earth2-run.json`` names every member's lead-0 frame (``earth2-<row>-<T>-mNNNN-f0000.nc``). The reports are the
ones the O-A gate of docs/public/EARTH2.md used: NNJA PrepBUFR (Earth2Studio ``NNJAObsConv``, long layout) within
+-1.5 h of the analysis time,

* surface: land reports, types 181/187 (2 m temperature) and 281/287 (10 m wind);
* sondes: types 120 (t, q) and 220 (u, v) at the pressure levels the frames carry, and at 500 hPa alone.

Model values are bilinear in latitude and longitude at each report, with no height correction at the surface;
reports outside a frame's extent are left out (NaN), and longitude wraps only on a global frame.
For each set: the RMSE of the ensemble mean against the reports, the ensemble spread (the square root of the
mean, over reports, of the members' variance, ddof 1), their ratio, and the spread scaled by sqrt((N+1)/N) for
an N-member ensemble against a single verifying value. Spread does not include the observation error, so a
well-spread analysis ensemble has RMSE^2 ~ spread^2 + sigma_o^2.

Gross-error check (opt-in, ``--gross-error K``): a report is left out of every score when
``|O - A| > K * sigma_o``, with ``A`` the control (member 0) at the report and ``sigma_o`` OBSPROC's observation
error (WRFDA ``obserr.txt``) for a sonde (FM-35) or a land surface report (FM-12) at its pressure. WRFDA's
check_max_iv applies the same test to O-B with K = 5. Humidity has no OBSPROC error in these units and is not
checked. Each set records ``gross_rejected``. Without the flag the scores are unchanged.

Observation error in the spread (opt-in, ``--obs-error``): each set with an OBSPROC error also records
``sigma_o_rms`` (the root mean square of sigma_o over the scored reports), ``spread_total`` =
sqrt(spread^2 + sigma_o_rms^2) and ``spread_total_over_rmse``, the ratio a well-spread ensemble brings near 1
against reports that carry their own error. Humidity has none and gets no such fields.

The reports are fetched with Earth2Studio (run it with ``$WOOF_EARTH2_PYTHON``), or read from ``--obs``, a
Parquet file of NNJAObsConv's long layout (``type``, ``variable``, ``observation``, ``lat``, ``lon``, ``pres``,
``time``) made elsewhere. This script imports nothing from woof except ``woof.obs.obserr_wrfda`` for
``--gross-error``: numpy, pandas, xarray (and earth2studio when it fetches).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import numpy as np

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
HALF_WIDTH = timedelta(minutes=90)


def member_frames(folder) -> dict[int, str]:
    """Each member's lead-0 frame, from the run receipt (else by name)."""
    folder = Path(folder)
    receipt = folder / "earth2-run.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_text())
        files = {int(item["member"]): item["path"] for item in saved["runner"]["files"]
                 if int(item["lead_hours"]) == 0}
        here = {member: path if Path(path).is_file() else str(folder / Path(path).name)
                for member, path in files.items()}
        return dict(sorted(here.items()))
    found = {}
    for path in sorted(folder.glob("*-m[0-9][0-9][0-9][0-9]-f0000.nc")):
        found[int(path.name.rsplit("-m", 1)[1][:4])] = str(path)
    return found


def analysis_time(folder) -> datetime:
    saved = json.loads((Path(folder) / "earth2-run.json").read_text())
    moment = datetime.fromisoformat(str(saved["cycle"]).replace("Z", "+00:00"))
    return moment if moment.tzinfo is None else moment.astimezone(timezone.utc).replace(tzinfo=None)


def bilinear(values, lat_axis, lon_axis, lat, lon):
    """``values`` (lat, lon) bilinear at the points; latitude may descend. Longitude wraps only on a global axis
    (one that closes the circle within a step); points outside the frame's latitude or longitude extent are NaN."""
    values = np.asarray(values, dtype=np.float64)
    lat_axis = np.asarray(lat_axis, dtype=np.float64)
    lon_axis = np.mod(np.asarray(lon_axis, dtype=np.float64), 360.0)
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.mod(np.asarray(lon, dtype=np.float64), 360.0)
    out = np.full(lat.shape, np.nan)
    step = float(lon_axis[1] - lon_axis[0]) if len(lon_axis) > 1 else 0.0
    if step <= 0.0 and len(lon_axis) > 1:
        step = float(np.mod(lon_axis[1] - lon_axis[0], 360.0))
    if step <= 0.0 or len(lat_axis) < 2:
        return out
    global_lon = abs(len(lon_axis) * step - 360.0) <= 1e-6 * 360.0
    position = np.mod(lon - lon_axis[0], 360.0) / step
    if global_lon:
        inside_lon = np.ones(lon.shape, dtype=bool)
    else:
        inside_lon = position <= len(lon_axis) - 1 + 1e-9
    order = np.argsort(lat_axis)
    ascending = lat_axis[order]
    inside = inside_lon & (lat >= ascending[0]) & (lat <= ascending[-1]) & np.isfinite(lat) & np.isfinite(lon)
    if not inside.any():
        return out
    position, lat_in = position[inside], lat[inside]
    i0 = np.floor(position).astype(int)
    wx = position - i0
    if global_lon:
        i0 %= len(lon_axis)
        i1 = (i0 + 1) % len(lon_axis)
    else:
        i0 = np.minimum(i0, len(lon_axis) - 1)
        i1 = np.minimum(i0 + 1, len(lon_axis) - 1)
    j = np.clip(np.searchsorted(ascending, lat_in) - 1, 0, len(ascending) - 2)
    wy = (lat_in - ascending[j]) / (ascending[j + 1] - ascending[j])
    j0, j1 = order[j], order[j + 1]
    out[inside] = ((1 - wy) * ((1 - wx) * values[j0, i0] + wx * values[j0, i1])
                   + wy * ((1 - wx) * values[j1, i0] + wx * values[j1, i1]))
    return out


def report_sets(reports) -> dict:
    """The O-A gate's report sets from NNJAObsConv long rows (see the module notes)."""
    out = {}
    finite = reports[np.isfinite(reports["observation"]) & np.isfinite(reports["lat"]) & np.isfinite(reports["lon"])]
    sonde_mass, sonde_wind = finite[finite["type"] == 120], finite[finite["type"] == 220]
    for variable, rows in (("t", sonde_mass), ("q", sonde_mass), ("u", sonde_wind), ("v", sonde_wind)):
        rows = rows[rows["variable"] == variable]
        hpa = (rows["pres"] / 100.0).round(1)
        keep = hpa.isin(LEVELS)
        out[f"sonde_{variable}"] = rows[keep].assign(level=hpa[keep].astype(int))
    surface_mass = finite[finite["type"].isin([181, 187])]
    surface_wind = finite[finite["type"].isin([281, 287])]
    out["surface_t2m"] = surface_mass[surface_mass["variable"] == "t"]
    out["surface_u10m"] = surface_wind[surface_wind["variable"] == "u"]
    out["surface_v10m"] = surface_wind[surface_wind["variable"] == "v"]
    return out


def at_reports(frame, key, rows):
    """One member's values at the reports of set ``key`` (NaN where the frame lacks the field)."""
    lat, lon = rows["lat"].to_numpy(np.float64), rows["lon"].to_numpy(np.float64)
    values = np.full(len(rows), np.nan)

    def field(name):
        if name not in frame:
            return None
        array = frame[name]
        for dim in list(array.dims):
            if dim not in ("lat", "lon"):
                array = array.isel({dim: 0})
        return array
    if key.startswith("sonde_"):
        variable = key.split("_")[1]
        levels = rows["level"].to_numpy()
        for level in LEVELS:
            mask = levels == level
            array = field(f"{variable}{level}") if mask.any() else None
            if array is not None:
                values[mask] = bilinear(array.values, array["lat"].values, array["lon"].values, lat[mask], lon[mask])
        return values
    array = field(key.split("_")[1])
    if array is not None:
        values[:] = bilinear(array.values, array["lat"].values, array["lon"].values, lat, lon)
    return values


def spread_skill(model, observed, scale=1.0, sigma=None, weights=None) -> dict:
    """Spread and ensemble-mean skill of ``model`` (members x reports) against ``observed``; with ``sigma`` (sigma_o
    per report, in the reports' units) also the spread with the observation error added. ``weights``: one mass per
    member; the mean, spread and the (1 + 1/N_eff) factor are then member-weighted (equal masses: the same words)."""
    from woof.ensemble import weighted_scores as ws
    model = np.asarray(model, dtype=np.float64) * scale
    observed = np.asarray(observed, dtype=np.float64) * scale
    usable = np.isfinite(observed) & np.all(np.isfinite(model), axis=0)
    members = model.shape[0]
    if not usable.any() or members < 2:
        return {"n": int(usable.sum()), "members": int(members)}
    model, observed = model[:, usable], observed[usable]
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=np.float64)[usable] * scale
    mean = ws.weighted_mean(model, weights)
    error = observed - mean
    rmse = float(np.sqrt(np.mean(error ** 2)))
    spread = float(np.sqrt(np.mean(ws.variance(model, weights))))
    control = observed - model[0]
    out = {"n": int(usable.sum()), "members": int(members), "mean_bias": round(float(error.mean()), 4),
           "rmse_mean": round(rmse, 4), "rmse_control": round(float(np.sqrt(np.mean(control ** 2))), 4),
           "spread": round(spread, 4),
           "spread_adjusted": round(spread * (float(np.sqrt((members + 1) / members)) if ws.normalized(weights, members) is None
                                              else ws.consistency_factor(weights, members)), 4),
           "spread_over_rmse": round(spread / rmse, 4) if rmse else None}
    if sigma is not None and np.isfinite(sigma).any():
        sigma_rms = float(np.sqrt(np.nanmean(sigma ** 2)))  # a report without a pressure has no sigma_o
        total = float(np.hypot(spread, sigma_rms))
        out.update(sigma_o_rms=round(sigma_rms, 4), spread_total=round(total, 4),
                   spread_total_over_rmse=round(total / rmse, 4) if rmse else None)
    return out


#: OBSPROC error slot per report set variable; ``q`` has none.
GROSS_SLOT = {"t": "t", "u": "u", "v": "v", "t2m": "t", "u10m": "u", "v10m": "v"}
#: FM codes: FM-35 TEMP (sondes), FM-12 SYNOP (land surface).
GROSS_FM = {"sonde": 35, "surface": 12}


def obs_sigma(key, rows, table=None):
    """OBSPROC sigma_o at each report of set ``key``, or None for a variable OBSPROC gives no error."""
    slot = GROSS_SLOT.get(key.split("_", 1)[1])
    if slot is None:
        return None
    if table is None:
        from woof.obs.obserr_wrfda import ObsErrTable
        table = ObsErrTable.load()
    fm = GROSS_FM[key.split("_", 1)[0]]
    pressure = rows["pres"].to_numpy(np.float64)
    cache = {}
    out = np.empty(len(pressure))
    for index, value in enumerate(pressure):
        if not np.isfinite(value):
            out[index] = np.nan  # no pressure: no sigma_o, so the report is kept
            continue
        if value not in cache:
            cache[value] = float(table.errors(fm, float(value))[slot])
        out[index] = cache[value]
    return out


def score(frames, sets, gross=None, table=None, obs_error=False, weights=None) -> dict:
    """Spread-skill per report set (and per sonde set at 500 hPa) for frames opened as xarray Datasets.

    ``gross``: K of the opt-in gross-error check (see the module notes); None scores every report.
    ``obs_error``: add the OBSPROC sigma_o to the spread (``--obs-error``).
    ``weights``: one mass per frame (``--weights``); the scores are then member-weighted."""
    result = {}
    for key, rows in sets.items():
        if not len(rows):
            result[key] = {"n": 0}
            continue
        model = np.stack([at_reports(frame, key, rows) for frame in frames])
        observed = rows["observation"].to_numpy(np.float64)
        bad = None
        sigma = obs_sigma(key, rows, table) if gross is not None or obs_error else None
        if gross is not None and sigma is not None:
            bad = np.abs(observed - model[0]) > float(gross) * sigma
            observed = np.where(bad, np.nan, observed)
        scale = 1000.0 if key == "sonde_q" else 1.0
        added = sigma if obs_error else None
        result[key] = spread_skill(model, observed, scale, added, weights)
        if key.startswith("sonde_"):
            mask = rows["level"].to_numpy() == 500
            result[key + "_500"] = spread_skill(model[:, mask], observed[mask], scale,
                                                None if added is None else added[mask], weights)
            if bad is not None:
                result[key + "_500"]["gross_rejected"] = int(bad[mask].sum())
        if bad is not None:
            result[key]["gross_rejected"] = int(bad.sum())
    return result


def fetch_reports(moment: datetime):
    """NNJA PrepBUFR (long) within +-1.5 h of ``moment``: the O-A gate's own fetch."""
    from earth2studio.data import NNJAObsConv
    source = NNJAObsConv(source="prepbufr", time_tolerance=(np.timedelta64(-90, "m"), np.timedelta64(90, "m")),
                         verbose=False, exclude_message_types=("SATWND",))
    return source(moment, ["t", "q", "u", "v"])


def within(reports, moment: datetime):
    import pandas as pd
    if "time" not in reports.columns:
        return reports
    times = pd.to_datetime(reports["time"])
    return reports[(times >= moment - HALF_WIDTH) & (times <= moment + HALF_WIDTH)]


def main(argv=None) -> int:
    import pandas as pd
    import xarray as xr
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, help="the analysis-ensemble folder (earth2-run.json)")
    parser.add_argument("--obs", type=Path, default=None, help="NNJAObsConv long rows as Parquet (default: fetch)")
    parser.add_argument("--out", type=Path, default=None, help="write the scores here as JSON (default: print)")
    parser.add_argument("--gross-error", type=float, default=None, metavar="K",
                        help="leave out reports with |O - control| > K * OBSPROC sigma_o (WRFDA uses 5); default off")
    parser.add_argument("--obs-error", action="store_true",
                        help="also score the spread with OBSPROC sigma_o added, sqrt(spread^2 + sigma_o^2); default off")
    parser.add_argument("--weights", default=None, metavar="MEMBER=MASS,...",
                        help="one probability mass per member: spread and skill are member-weighted (reliability-"
                             "weighted spread, the 1 + 1/N_eff factor); default equal members")
    args = parser.parse_args(argv)
    frames_by_member = member_frames(args.folder)
    if len(frames_by_member) < 2:
        raise SystemExit(f"{args.folder}: {len(frames_by_member)} member frame(s); spread needs two or more")
    moment = analysis_time(args.folder)
    reports = pd.read_parquet(args.obs) if args.obs else fetch_reports(moment)
    sets = report_sets(within(reports, moment))
    frames = [xr.open_dataset(path) for path in frames_by_member.values()]
    try:
        if args.gross_error is not None and not args.gross_error > 0:
            raise SystemExit("--gross-error K needs K > 0")
        masses = None
        if args.weights:
            given = dict(part.partition("=")[::2] for part in args.weights.split(","))
            if set(given) != set(map(str, frames_by_member)):
                raise SystemExit("--weights names one MEMBER=MASS for each member: " + ", ".join(map(str, frames_by_member)))
            masses = [float(given[str(name)]) for name in frames_by_member]
        scores = score(frames, sets, gross=args.gross_error, obs_error=args.obs_error, weights=masses)
    finally:
        for frame in frames:
            frame.close()
    document = {"folder": str(args.folder.resolve()), "analysis_time": moment.isoformat(),
                "members": list(frames_by_member), "observations": "NNJA PrepBUFR (NNJAObsConv) within +-1.5 h"
                + (f", read from {args.obs}" if args.obs else ""),
                **({"gross_error": {"k": args.gross_error, "test": "|O - control| > k * sigma_o",
                                    "sigma_o": "WRFDA OBSPROC obserr.txt (FM-35 sondes, FM-12 land surface)"}}
                   if args.gross_error is not None else {}),
                **({"obs_error": {"spread_total": "sqrt(spread^2 + sigma_o_rms^2)",
                                  "sigma_o": "WRFDA OBSPROC obserr.txt (FM-35 sondes, FM-12 land surface)"}}
                   if args.obs_error else {}),
                "units": {"t": "K", "q": "g/kg", "u": "m/s", "v": "m/s"}, "scores": scores}
    text = json.dumps(document, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
