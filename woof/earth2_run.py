"""Table-driven Earth2Studio acquisition and its bound preparation handoff.

The runtime stays in WOOF_EARTH2_PYTHON. Models, loader arguments, licences,
profiles and donor policy are data, shared by fetch and the go launch route.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

# netCDF4's HDF5 build is not thread-safe; the ensemble door prepares members on threads of one
# process, and concurrent opens failed with "NetCDF: Can't open HDF5 attribute". The process lock, not one of its own.
from woof.io.netcdf_serialization import NETCDF4_IO_LOCK as _HDF5_LOCK  # noqa: E402

TABLE = Path(__file__).with_name("authorities") / "earth2-models.v1.json"
RECEIPT = "earth2-run.json"
PREP_HANDOFF_SCHEMA = "gpuwm-fetch-prep-arguments-v1"
PUBLISHES_PREP_HANDOFF = True
FETCH_ACCEPTS_AREA = True


def model_table() -> dict:
    return json.loads(TABLE.read_text(encoding="utf-8"))


def resolve_donor_policy(row: dict, cycle: datetime, mode: str = "auto", *, now=None) -> dict:
    """Resolve one same-cycle physical donor and its sealed profile from table data.

    ``forecast`` is explicit even for an archived forecast replay. ``auto``
    uses the table's age boundary; a row may override either mode or name
    one donor for both. Acquisition and model inference remain runner-owned.
    """
    table = model_table()
    policy = table["donor_policy"]
    if mode == "auto":
        current = now or datetime.now(cycle.tzinfo)
        mode = ("hindcast" if cycle < current - timedelta(days=policy["auto_hindcast_age_days"])
                else "forecast")
    if mode not in policy["defaults"]:
        raise ValueError(f"donor mode {mode!r} is not declared in donor_policy.defaults")
    override = row.get(policy["row_override_key"])
    if override is None:
        override = next((rule["donor"] for rule in policy.get("row_defaults", ())
                         if all(row.get(key) == value for key, value in rule["match"].items())), {})
    donor_id = (override if isinstance(override, str) else
                override.get(mode, override.get("source", policy["defaults"][mode])))
    donor = dict(policy["donors"][donor_id])
    profile = row["profile"]
    variants = policy["profile_variants"].get(profile)
    if variants is None:
        variants = next((values for values in policy["profile_variants"].values()
                         if profile in values.values()), None)
    if variants is None or donor_id not in variants:
        raise ValueError(f"profile {profile!r} has no declared {donor_id!r} donor variant")
    return {**donor, "id": donor_id, "mode": mode, "profile": variants[donor_id],
            "cycle": cycle.isoformat(), "hours": 0}


def source_aliases() -> tuple[str, ...]:
    """Unclaimed runnable model shorthands from the table, without I/O."""
    aliases = []
    for key, row in model_table()["models"].items():
        if row.get("kind") == "diagnostic":
            continue
        try:
            resolve_model(key)
        except ValueError:
            continue
        aliases.extend((key, *row.get("aliases", ())))
    return tuple(aliases)


def acquisition_hints(source: str, model: str | None = None) -> dict:
    """Pure planning hook; never imports a model runtime or downloads bytes."""
    named = None if source in ("earth2", "earth2studio") else model_declaration(source)[0]
    if model is not None and named is not None and model_declaration(model)[0] != named:
        raise ValueError("--model conflicts with the model named by --source")
    selected = model or named
    return {"model": model_declaration(selected)[0]} if selected is not None else {}


def model_declaration(name: str | None) -> tuple[str, dict]:
    """Read identity for planning; acquisition separately enforces runtime policy."""
    table = model_table()
    models = table["models"]
    wanted = (name or "").strip().lower().replace("_", "-")
    if wanted in ("", "earth2", "earth2studio"):
        wanted = table["runtime"].get("default_model", "")
    if wanted.startswith("earth2-"):
        wanted = wanted[len("earth2-"):]
    for model_id, row in models.items():
        if wanted == model_id or wanted in (alias.lower() for alias in row.get("aliases", ())):
            return model_id, row
    raise ValueError("choose a model row: " + ", ".join(sorted(models)))


def resolve_model(name: str | None) -> tuple[str, dict]:
    return _admitted_model(*model_declaration(name))


def _admitted_model(model_id: str, row: dict) -> tuple[str, dict]:
    """One declared model row, through the licence and runtime gates."""
    from woof.earth2_licensing import require_licence
    require_licence(model_id, row)
    if not row.get("profile"):
        raise ValueError(f"{model_id}: {row.get('needs', 'no packaged profile')}")
    refusal = row.get("runtime_refusal") or row.get("refusal") or row.get("licence_refusal")
    if refusal:
        raise ValueError(f"{model_id}: {refusal}")
    weights = row.get("weights") or {}
    if weights.get("account_needed") and weights.get("host") != "huggingface":
        raise ValueError(f"{model_id}: weights need an account at {weights.get('host')}; "
                         "only anonymous public weights are acquired")
    return model_id, row


ANALYSIS_IC_CLASS = "WoofAnalysis"
ANALYSIS_IC_DIR = "ic-analysis"


def resolve_ic_source(name: str | None) -> str | None:
    """A runtime initial-condition source key, through the analysis entries' aliases (``healda-v2``)."""
    if name is None:
        return None
    sources = model_table()["runtime"]["initial_condition_sources"]
    if name in sources:
        return name
    wanted = str(name).strip().lower()
    for key, entry in sources.items():
        if wanted == key or wanted in (alias.lower() for alias in entry.get("aliases", ())):
            return key
    return name


def analysis_ic(ic_source: str | None) -> tuple[str, dict] | None:
    """``(analysis row id, its row)`` when ``ic_source`` names an Earth-2 analysis IC, else None."""
    table = model_table()
    entry = table["runtime"]["initial_condition_sources"].get(resolve_ic_source(ic_source) or "")
    if not entry or entry.get("kind") != "analysis":
        return None
    return entry["model"], table["models"][entry["model"]]


def analysis_ic_names() -> list[str]:
    return sorted(key for key, entry in model_table()["runtime"]["initial_condition_sources"].items()
                  if entry.get("kind") == "analysis")


def minute_cycle_refusal(ic_source: str | None, *, flag: str = "--earth2-ic-source",
                         folder_flag: str = "--earth2-ic-analysis") -> str:
    """Why an hourly IC source refuses a minute cycle, naming the analysis route."""
    names = analysis_ic_names()
    hourly = f"the initial-condition source {ic_source}" if ic_source else "the row's own initial-condition source"
    return (f"{hourly} is an hourly analysis and cannot start a forecast off the hour; start from an Earth-2 "
            f"analysis made at that minute: {flag} {' or '.join(names)}, or {folder_flag} DIR "
            "(a finished analysis folder)")


def _global_grid(row: dict) -> tuple[int, int] | str:
    """``(rows, columns)`` of a row's global latitude-longitude grid, else why not (a refusal reason).

    The table has no structured grid field; the ``grid`` text is read (``0.25-degree global 721x1440``).
    Text that names no ``RxC`` shape is "not declared", never guessed."""
    import re
    text = str(row.get("grid") or "")
    if "HEALPix" in text or "Gaussian" in text or (text and "global" not in text):
        return f"{text} is not a global latitude-longitude grid"
    match = re.search(r"(\d+)x(\d+)", text)
    if not match:
        return f"grid not declared (the table's grid is {text!r}, with no rows x columns)"
    return int(match.group(1)), int(match.group(2))


def _latitudes(rows: int) -> set[float]:
    """An odd row count holds both poles (90..-90); an even one stops a step short of -90 (720: 90..-89.75)."""
    import numpy as np
    last = -90.0 if rows % 2 else -90.0 + 180.0 / rows
    return {round(float(value), 6) for value in np.linspace(90.0, last, rows)}


def _longitudes(columns: int) -> set[float]:
    return {round(360.0 * index / columns, 6) for index in range(columns)}


def _input_channels(model_id: str, row: dict) -> list[str]:
    """The row's input variables: ``input_channels``, else ``channels``, less the table's output-only ones."""
    policy = model_table()["runtime"].get("analysis_initial_conditions", {})
    dropped = set((policy.get("output_only_channels", {}).get(model_id) or {}).get("channels", ()))
    return [name for name in (row.get("input_channels") or row.get("channels") or ()) if name not in dropped]


def analysis_ic_refusal(model_id: str, row: dict, ic_source: str) -> str | None:
    """Why forecast row ``model_id`` cannot start from the Earth-2 analysis ``ic_source``; None when it can.

    From the table: a named refusal (HRRR, forcing, IFS-only inputs), the grid (the analysis grid must hold
    the row's grid exactly; nothing is regridded, so AIDA's 720 rows cannot feed a 721-row model), then the
    input variables. The runner checks the model's own ``input_coords`` again before the rollout."""
    found = analysis_ic(ic_source)
    if found is None:
        return None
    analysis_id, analysis_row = found
    lead = f"{model_id} cannot start from the {analysis_id} analysis ({resolve_ic_source(ic_source)})"
    if row.get("kind") == "assimilation":
        return f"{lead}: it is itself an analysis row"
    policy = model_table()["runtime"].get("analysis_initial_conditions", {})
    named = policy.get("refusals", {}).get(model_id)
    if named:
        return f"{lead}: {named}"
    reasons = []
    if row.get("conditioning"):
        reasons.append(f"needs forcing: {row['conditioning'].get('earth2studio_class')} conditioning at every step")
    if any("data_class" not in item for item in row.get("loader_preparations", ())):
        reasons.append("its loader prepares inputs from the initial-condition source at the init time")
    grid, analysis_grid = _global_grid(row), _global_grid(analysis_row)
    if isinstance(grid, str):
        reasons.append(f"grid: {grid}")
    elif isinstance(analysis_grid, str):
        reasons.append(f"grid: the {analysis_id} analysis's {analysis_grid}")
    elif not (
            _latitudes(grid[0]) <= _latitudes(analysis_grid[0])
            and _longitudes(grid[1]) <= _longitudes(analysis_grid[1])):
        reasons.append(f"grid: the row reads {grid[0]}x{grid[1]} ({row.get('grid')}), which the analysis's "
                       f"{analysis_grid[0]}x{analysis_grid[1]} ({analysis_row.get('grid')}) does not hold; "
                       "it is not regridded")
    channels = _input_channels(model_id, row)
    if not channels:
        reasons.append("the table declares no input variables for it")
    missing = [name for name in channels if name not in set(analysis_row.get("channels", ()))]
    if missing:
        reasons.append(f"missing variables: the analysis has no {', '.join(missing)}")
    return f"{lead}: {'; '.join(reasons)}" if reasons else None


def analysis_ic_coverage() -> dict:
    """Every forecast row against every analysis IC: ``{row: {ic: None | refusal}}`` (docs, tests)."""
    table = model_table()
    return {model_id: {ic: analysis_ic_refusal(model_id, row, ic) for ic in analysis_ic_names()}
            for model_id, row in sorted(table["models"].items())
            if row.get("kind") in ("prognostic", "cadence")}


def _history_hours(row: dict) -> list[int]:
    return sorted({int(hours) for hours in (row.get("input_history_hours") or [0])} | {0})


def _utc_naive(moment: datetime) -> datetime:
    return moment.astimezone(timezone.utc).replace(tzinfo=None) if moment.tzinfo is not None else moment


def adopted_analysis(folder) -> dict:
    """A finished Earth-2 analysis folder's receipt (``earth2-run.json``), read for adoption."""
    root = Path(folder).expanduser().resolve()
    path = root / RECEIPT
    if not path.is_file():
        raise ValueError(f"--earth2-ic-analysis {root}: no {RECEIPT} there (a finished Earth-2 analysis folder)")
    saved = _rebased(json.loads(path.read_text()), root)
    return dict(saved, _root=str(root), _receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def ic_source_of_analysis(folders) -> str:
    """The analysis IC an adopted folder names (``earth2-<its model>``)."""
    models = {str(adopted_analysis(folder).get("model")) for folder in folders}
    names = {f"earth2-{model}" for model in models}
    if len(names) != 1 or not analysis_ic(next(iter(names))):
        raise ValueError(f"--earth2-ic-analysis folders hold {sorted(models)}; give folders of one analysis row "
                         f"({', '.join(analysis_ic_names())})")
    return names.pop()


ANALYSIS_PYTHON_ENV = "WOOF_EARTH2_ANALYSIS_PYTHON"
ANALYSIS_ROOT_ENV = "WOOF_EARTH2_ANALYSIS_ENV"


@contextlib.contextmanager
def _analysis_interpreter():
    """The interpreter the analysis sub-runs use: ``WOOF_EARTH2_ANALYSIS_PYTHON`` (as ``WOOF_EARTH2_PYTHON``),
    else ``WOOF_EARTH2_ANALYSIS_ENV`` (a managed environment root, as ``WOOF_EARTH2_ENV``), else the forecast's.

    A forecast environment may lack an analysis row's extras (HealDA v2: healda, earth2grid); a combined run
    then names a second environment for its analyses only. Yields what was set, for the receipt."""
    # Not thread-safe: it sets process-wide environment variables around the sub-run. The analyses of
    # one forecast run one after another, and no other thread resolves an interpreter meanwhile.
    from woof import earth2_env
    named, root = os.environ.get(ANALYSIS_PYTHON_ENV), os.environ.get(ANALYSIS_ROOT_ENV)
    if not named and not root:
        yield None
        return
    saved = {key: os.environ.get(key) for key in (earth2_env.PYTHON_ENV, earth2_env.ROOT_ENV)}
    try:
        if named:
            os.environ[earth2_env.PYTHON_ENV] = named
            used = {"env": ANALYSIS_PYTHON_ENV, "python": named}
        else:
            os.environ.pop(earth2_env.PYTHON_ENV, None)
            os.environ[earth2_env.ROOT_ENV] = root
            used = {"env": ANALYSIS_ROOT_ENV, "root": root}
        yield used
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _analysis_frame_inventory(path: str, where: str, needed) -> dict:
    """Open an analysis frame: refuse one that is not the whole globe or lacks a variable the row reads."""
    import numpy as np
    from netCDF4 import Dataset
    with _HDF5_LOCK, Dataset(path) as frame:
        names = {name for name, item in frame.variables.items()
                 if item.ndim >= 2 and name not in ("lat", "lon")}
        if "lat" not in frame.variables or "lon" not in frame.variables:
            raise ValueError(f"{where}: the analysis frame {path} has no lat/lon coordinates")
        lat = np.sort(np.asarray(frame.variables["lat"][:], dtype=float).ravel())
        lon = np.unique(np.asarray(frame.variables["lon"][:], dtype=float).ravel() % 360.0)
    step_lat = float(np.median(np.diff(lat))) if lat.size > 1 else 180.0
    step_lon = float(np.median(np.diff(lon))) if lon.size > 1 else 360.0
    tolerance = 1e-6
    # Pole to pole, or one row short at one pole (an even grid such as AIDA's 720: 90..-89.75).
    if (lat.size < 2 or (90.0 - lat[-1]) + (lat[0] + 90.0) > step_lat + tolerance
            or lon.size * step_lon < 360.0 - tolerance):
        raise ValueError(f"{where}: the analysis frame covers latitude {lat[0]:g}..{lat[-1]:g} and "
                         f"{lon.size} longitudes every {step_lon:g} degrees; a forecast row starts from the whole "
                         "globe")
    missing = [name for name in needed if name not in names]
    if missing:
        raise ValueError(f"{where}: the analysis frame has no {', '.join(missing)}, which the forecast row "
                         "takes as input")
    return {"rows": int(lat.size), "columns": int(lon.size)}


def _analysis_frame_entry(saved: dict, analysis_id: str, valid: datetime, *, adopted: bool,
                          needed=()) -> dict:
    """Member 0's lead-0 frame of an analysis receipt, checked against what the forecast needs."""
    from woof import earth2_background
    root = saved.get("_root") or str(Path(saved["runner"]["output"]).parent)
    where = f"--earth2-ic-analysis {root}" if adopted else f"the {analysis_id} analysis in {root}"
    if saved.get("schema") != "gpuwm-earth2-fetch-v2" or saved.get("model") != analysis_id:
        raise ValueError(f"{where} is a {saved.get('model')!r} run, not a {analysis_id} analysis")
    made = _utc_naive(datetime.fromisoformat(str(saved["cycle"]).replace("Z", "+00:00")))
    if made != valid:
        raise ValueError(f"{where} is the analysis at {made:%Y-%m-%dT%H:%M}, not {valid:%Y-%m-%dT%H:%M}")
    if saved.get("area") is not None:
        raise ValueError(f"{where} is cropped to {saved['area']}; a forecast row starts from the whole globe")
    frames = [item for item in saved["runner"]["files"] if item["member"] == 0 and int(item["lead_hours"]) == 0]
    if len(frames) != 1:
        raise ValueError(f"{where} has {len(frames)} member-0 analysis frames, not one")
    frame = frames[0]
    with Path(frame["path"]).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != frame["sha256"]:
            raise ValueError(f"{where}: the analysis frame's hash differs: {frame['path']}")
    grid = _analysis_frame_inventory(frame["path"], where, needed)
    observations = (saved.get("runner") or {}).get("observations") or {}
    model_time = observations.get("model_time")
    # HealDA off its 3-hourly clock runs at model_time (the nearest 3 h) with shifted observations; the
    # training-time flag is that of the time the model actually ran at, with the valid time kept beside it.
    clock = (_utc_naive(datetime.fromisoformat(str(model_time).replace("Z", "+00:00")))
             if model_time else valid)
    entry = {"valid": valid.isoformat(), "folder": root, "adopted": adopted, "frame": frame["path"],
             "sha256": frame["sha256"], "grid": grid,
             "time_of_day_out_of_training": earth2_background.time_of_day_out_of_training(
                 saved["model_row"]["earth2studio_class"], clock),
             "shift_minutes": int(observations.get("shift_minutes") or 0)}
    if model_time:
        entry["model_time"] = model_time
        entry["valid_time_of_day_out_of_training"] = earth2_background.time_of_day_out_of_training(
            saved["model_row"]["earth2studio_class"], valid)
    if saved.get("_receipt_sha256"):
        entry["receipt_sha256"] = saved["_receipt_sha256"]
    if observations.get("observation_binning") is not None:
        entry["observation_binning"] = observations["observation_binning"]
    if saved.get("analysis_interpreter"):
        entry["interpreter"] = saved["analysis_interpreter"]
    return entry


def analysis_initial_conditions(*, model_id, row, ic_source, cycle, out, ic_analysis=(), force=False,
                                prepare_only=False, obs_source="nnja", da_options=None,
                                amv_direct=()) -> tuple[dict, dict]:
    """Run (or adopt) the analyses forecast row ``model_id`` starts from: ``(ic_kwargs, ic_analysis block)``.

    One analysis at the cycle and at each input-history time of the row (``input_history_hours``: T-6 h ...),
    each a whole-globe ``run_model`` of the analysis row in ``out/ic-analysis/<YYYYmmddTHHMM>``, unless a
    folder in ``ic_analysis`` already holds that analysis (its receipt's model and cycle are checked, its
    frame's hash verified, and the frame opened: whole globe, every input variable the row reads).
    ``prepare_only`` runs only the analyses' CPU stages; the frames then follow. The analyses run in
    ``WOOF_EARTH2_ANALYSIS_PYTHON`` / ``WOOF_EARTH2_ANALYSIS_ENV`` when either is set."""
    analysis_id, analysis_row = analysis_ic(ic_source)
    cycle = _utc_naive(cycle)
    history = _history_hours(row)
    needed = {cycle + timedelta(hours=hours): hours for hours in history}
    variables = _input_channels(model_id, row)
    adopted = {}
    for folder in ic_analysis or ():
        saved = adopted_analysis(folder)
        made = _utc_naive(datetime.fromisoformat(str(saved.get("cycle")).replace("Z", "+00:00")))
        if saved.get("model") != analysis_id:
            raise ValueError(f"--earth2-ic-analysis {saved['_root']} is a {saved.get('model')!r} run, not a "
                             f"{analysis_id} analysis ({ic_source})")
        if made not in needed:
            raise ValueError(f"--earth2-ic-analysis {saved['_root']} is the analysis at {made:%Y-%m-%dT%H:%M}; "
                             f"{model_id} at {cycle:%Y-%m-%dT%H:%M} reads the analyses at "
                             + ", ".join(f"{moment:%Y-%m-%dT%H:%M}" for moment in sorted(needed)))
        if made in adopted:
            raise ValueError(f"--earth2-ic-analysis names two folders for {made:%Y-%m-%dT%H:%M}")
        had, wanted = _analysis_settings(saved), _requested_settings(obs_source, amv_direct, da_options)
        if had != wanted:
            differs = "; ".join(f"{key} {had[key]!r}, this request {wanted[key]!r}"
                                for key in had if had[key] != wanted[key])
            raise ValueError(f"--earth2-ic-analysis {saved['_root']} was run with other analysis settings "
                             f"({differs}); adopt a folder made with this request's --earth2-obs, "
                             "--earth2-amv and --da-* options, or let woof run the analysis")
        adopted[made] = saved
    # Adopted folders are checked before any analysis runs.
    checked = {valid: _analysis_frame_entry(saved, analysis_id, valid, adopted=True, needed=variables)
               for valid, saved in adopted.items()}
    analyses, frames, interpreter = [], {}, None
    for valid in sorted(needed):
        if valid in checked:
            entry = checked[valid]
        else:
            folder = Path(out) / ANALYSIS_IC_DIR / f"{valid:%Y%m%dT%H%M}"
            print(f"fetch: {model_id} starts from the {analysis_id} analysis at {valid:%Y-%m-%dT%H:%M} "
                  f"(lead {needed[valid]:+d} h); running it in {folder}", flush=True)
            with _analysis_interpreter() as override:
                report = run_model(model=analysis_id, cycle=valid, hours=0, area=None, out=folder, force=force,
                                   prepare_only=prepare_only, obs_source=obs_source,
                                   da_background=(da_options or {}).get("background"),
                                   da_background_init=(da_options or {}).get("background_init"),
                                   da_background_leads=(da_options or {}).get("background_leads"),
                                   da_obs_half_width=(da_options or {}).get("half_width"),
                                   _record_interpreter=True,
                                   **({"amv_direct": amv_direct} if amv_direct else {}))
            interpreter = dict(report.get("analysis_interpreter") or {}, override=override)
            if prepare_only:
                analyses.append({"valid": valid.isoformat(), "lead_hours": needed[valid], "folder": str(folder),
                                 "adopted": False, "staged": "CPU stage only; the analysis runs with a card"})
                continue
            entry = _analysis_frame_entry(dict(report, _root=str(folder.resolve())), analysis_id, valid,
                                          adopted=False, needed=variables)
        entry["lead_hours"] = needed[valid]
        analyses.append(entry)
        frames[f"{valid:%Y-%m-%dT%H:%M:%S}"] = entry["frame"]
    block = {"model": analysis_id, "source": resolve_ic_source(ic_source), "cycle": cycle.isoformat(),
             "history_hours": history, "folders": [item["folder"] for item in analyses],
             "analyses": analyses,
             "time_of_day_out_of_training": any(item.get("time_of_day_out_of_training") for item in analyses),
             "shift_minutes": {item["valid"]: item.get("shift_minutes", 0) for item in analyses},
             "observation_source": obs_source,
             "da_options": _set_options(da_options or {})}
    if amv_direct:
        block["amv_direct"] = list(amv_direct)
    model_times = {item["valid"]: item["model_time"] for item in analyses if item.get("model_time")}
    if model_times:
        block["model_time"] = model_times
    if interpreter is not None:
        block["interpreter"] = interpreter
    if prepare_only:
        block["initial_conditions"] = {"deferred": "the forecast's initial state is read from the analyses' "
                                                   "frames, which the generating run makes"}
    return {"frames": frames, "analysis": analysis_id, "model": model_id}, block


def acquisition_facts(source: str) -> dict:
    """The inventory and readiness doors describe the same table policy."""
    from woof.source_adapters import get_source_adapter

    adapter = get_source_adapter(source)
    return {"generation": "generated on the card at run time",
            "model": adapter.model_key or model_table()["runtime"]["default_model"],
            "readiness_basis": "the same-cycle donor analysis readiness",
            "donor_policy": model_table()["donor_policy"]}


def readiness(source, cycle, hours, *, now=None, **options):
    """Ask for the donor analysis, without loading models or acquiring bytes."""
    from woof import fetch, source_readiness as readiness_api
    from woof.source_adapters import get_source_adapter

    checked = readiness_api._naive(now) if now else readiness_api._utc_now()
    named_cycle = None
    donor_cycle = None
    try:
        adapter = get_source_adapter(source)
        model, row = resolve_model(adapter.model_key)
        named_cycle = (fetch.parse_cycle(cycle, source, ic_source=options.get("ic_source"))
                       if isinstance(cycle, str) and cycle != "latest" else cycle)
        donor_cycle = (named_cycle.replace(minute=0, second=0, microsecond=0)
                       if isinstance(named_cycle, datetime) else named_cycle)
        donor = resolve_donor_policy(
            row, checked if named_cycle == "latest" else donor_cycle, now=checked)
        if donor_cycle != named_cycle:
            donor = {**donor, "valid_offset_minutes":
                     int((named_cycle - donor_cycle).total_seconds() // 60)}
    except ValueError as error:
        return (readiness_api._refusal_document(
            source, named_cycle if isinstance(named_cycle, datetime) else None,
            "named", hours, options.get("as_posted", True), str(error), checked),
            readiness_api.REFUSED_EXIT)
    # The donor is an analysis at lead zero, not an AI-member forecast
    # window. In particular, the AI member number is not a donor member.
    donor_document, code = readiness_api.readiness(
        donor["source"], donor_cycle, donor["hours"], start_hour=0,
        provider=donor["provider"], transport=options.get("transport"),
        no_probe=options.get("no_probe", False), probe=options.get("probe"),
        as_posted=options.get("as_posted", True), now=checked)
    document = {**donor_document, "source": source,
                "member": options.get("member"),
                "window": {"start_lead": options.get("start_hour") or 0,
                           "hours": hours, "cadence": options.get("cadence"),
                           "final_lead": (options.get("start_hour") or 0) + hours},
                "acquisition_owner": __name__,
                "generation": {"description": "generated on the card at run time",
                               "model": model, "donor": donor,
                               "readiness": donor_document}}
    return document, code


def require_inference_vram(model_id, row):
    """Check a row's measured capacity floor only when generating new output."""
    minimum = float(row.get("min_vram_gib", 0))
    if minimum <= 0:
        return None
    if sys.platform == "darwin" and row.get("kind") == "assimilation":
        return _require_unified_memory(model_id, row, minimum)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not visible.strip():
        raise ValueError(f"{model_id}: inference needs {minimum:g} GiB of GPU memory; CUDA devices are hidden")
    selector = visible.split(",")[0] if visible else "0"
    command = [*__import__('woof.gpu_smi', fromlist=['command']).command(), "--query-gpu=memory.total,memory.free",
               "--format=csv,noheader,nounits", "--id=" + selector]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
        lines = result.stdout.strip().splitlines()
        if len(lines) != 1:
            raise ValueError("expected one selected GPU")
        total, free = (float(v.strip()) for v in lines[0].split(","))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ValueError(f"{model_id}: cannot verify the row's {minimum:g} GiB memory requirement: {error}") from error
    measured = dict(minimum_gib=minimum, total_mib=total, free_mib=free, command=command,
                    note=row.get("vram_note"))
    if min(total, free) < minimum * 1024:
        raise ValueError(f"{model_id}: inference needs {minimum:g} GiB of free GPU memory; "
                         f"card has {total/1024:.2f} GiB total, {free/1024:.2f} GiB free. "
                         + row.get("vram_note", "The measured table requirement is not met."))
    return measured


# Measured for HealDA v2 on an M3 Max, 2026-01-15T00: about 75 GiB of Metal driver memory and 37 GiB
# of host memory at once, so a Mac needs this much physical memory however small the CUDA floor is.
UNIFIED_MEMORY_FLOOR_GIB = 112.0


def _require_unified_memory(model_id, row, minimum):
    """On a Mac the analysis runs on Metal, whose memory is the host's: check the physical memory instead."""
    minimum = max(minimum, UNIFIED_MEMORY_FLOOR_GIB)
    command = ["sysctl", "-n", "hw.memsize"]
    try:
        total = int(subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ValueError(f"{model_id}: cannot verify the row's {minimum:g} GiB memory requirement: {error}") from error
    if total < minimum * 2**30:
        raise ValueError(f"{model_id}: inference on Metal needs {minimum:g} GiB of unified memory; this Mac has "
                         f"{total / 2**30:.1f} GiB of unified memory")
    return dict(minimum_gib=minimum, total_mib=total / 2**20, free_mib=None, command=command,
                device="Metal (unified memory)", note=row.get("vram_note"))


def model_python(row: dict) -> str:
    """The interpreter a model row runs in: earth2_python(), or for a transformers row one holding its extra."""
    if row.get("kind") == "assimilation":
        return earth2_python(extras=(row["earth2studio_extra"],))
    if not row.get("transformers"):
        return earth2_python(row)
    # A transformers row runs on packages beside earth2studio (its extra in earth2-env.v1.json); the
    # interpreter must hold them, and the managed environment is built with them on first use.
    from woof import earth2_env
    return earth2_env.earth2_python("earth2 " + row["transformers"]["model_class"],
                                    extras=[row.get("earth2studio_extra")], exact=True, provision=True)


def earth2_python(row: dict | None = None, extras=()) -> str:
    """Require the table's version and what the row's model imports, before any model or donor download."""
    # WOOF_EARTH2_PYTHON, then the managed environment `woof setup --with-earth2` builds, then
    # this interpreter (woof.earth2_env). Model extras that need source builds are not built here,
    # except a named analysis row's (HealDA v2), which the managed environment adds on first use.
    from woof import earth2_env
    if extras:
        return earth2_env.earth2_python("earth2 analysis", extras, exact=True, provision=True)
    runtime = model_table()["runtime"]
    extras = earth2_env.model_extras(row or {})
    found, notes = earth2_env.find_python(extras, exact=True)
    if found:
        return found
    raise ValueError(f"no interpreter has earth2studio=={runtime['pinned_version']} ({'; '.join(notes)}). "
                     f"Remedy: {earth2_env.remedy(extras)}")


def crop_box(area) -> list[float]:
    """The forecast crop of a requested south,west,north,east box: half a degree wider, longitudes in 0..360.

    A west edge above its east edge is a box across Greenwich; the runner joins its two longitude
    pieces.  Named breakage: every such box (the UK, France, Spain, Ghana) was refused here with
    'split it into two areas'.  A box of the whole circle is the whole circle: -180..180 came out
    as 179.5..180.5, a strip one degree wide."""
    south, west, north, east = (float(value) for value in area)
    south, north = max(-90., south - .5), min(90., north + .5)
    if east - west + 1. >= 360.:
        return [south, 0., north, 360.]
    return [south, (west - .5) % 360, north, (east + .5) % 360]


def members_from_flag(member) -> list[int]:
    raw = [0] if member is None else (member if isinstance(member, (tuple, list)) else str(member).split(","))
    try:
        values = [int(value) for value in raw]
    except (ValueError, TypeError):
        raise ValueError("--member must be a nonnegative integer or comma-separated member list") from None
    if not values or any(value < 0 for value in values) or len(set(values)) != len(values):
        raise ValueError("--member needs distinct nonnegative IDs")
    return values


def _donor(*, table, row, cycle, area, out, force):
    """A donor acquisition owner may supply the policy's bound supplements.

    The donor is an hourly analysis. An analysis time off the hour (a minute cycle) is read from the
    whole hour at or before it, and the receipt says so (``valid_offset_minutes``, ``donor_valid``).
    """
    analysis_cycle = cycle
    cycle = analysis_cycle.replace(minute=0, second=0, microsecond=0)
    offset = int((analysis_cycle - cycle).total_seconds() // 60)
    found = _donor_at_hour(table=table, row=row, cycle=cycle, area=area, out=out, force=force)
    if offset:
        found = {**found, "cycle": cycle.isoformat(), "donor_valid": cycle.isoformat(),
                 "valid_offset_minutes": offset}
    return found


def _donor_at_hour(*, table, row, cycle, area, out, force):
    from importlib import import_module
    policy = table.get("donor_policy", {})
    owner = policy.get("acquisition_owner")
    if owner:
        return import_module(owner).acquire(row=row, cycle=cycle, area=area, out=out,
                                            force=force, policy=policy)
    selected = resolve_donor_policy(row, cycle)
    from woof.hex.cpu_budget import affinity_cpus
    workers = affinity_cpus()
    os.environ.setdefault("GPUWM_RW_ZARR_WORKERS", str(workers))
    analysis = out / "analysis"
    # The default donor is the whole globe: a full 360-degree band.  Named
    # breakage: the old default east edge 179.75 gave a 359.75-degree span,
    # which fetch.parse_area reads as the antimeridian complement, so the
    # donor came back as a 0.25-degree strip (179.5..180.25) and the storm
    # nest prep refused it as cross-grid against the 0..359.75 FCN3 grid.
    south, west, north, east = area or (-90, -180, 90, 180)
    # The public reader accepts signed longitudes, while E2S crops in 0..360.
    # A full band stays -180..180 (span 360, never swapped); otherwise the
    # west edge wraps into [-180, 180) and the east edge into (-180, 180],
    # so an east edge on the antimeridian stays +180 instead of folding
    # onto the west edge.
    from woof.fetch import _wrap_lon, _wrap_lon_east
    if float(east) - float(west) >= 360.0:
        signed_west, signed_east = -180.0, 180.0
    else:
        signed_west, signed_east = _wrap_lon(float(west)), _wrap_lon_east(float(east))
    signed_area = f"{south},{signed_west},{north},{signed_east}"
    recipe = table["runtime"]["donor_acquisition"][selected["provider"]]
    if recipe["kind"] == "arco":
        from woof.era5_arco import retrieve_era5_arco
        retrieve_era5_arco(cycle=cycle, hours=0,
                       area=signed_area,
                       out=analysis, cadence=6, force=force)
        path = analysis / recipe["output"]
    else:
        # Reuse the public fetch route, including its inventory checks and
        # endpoint policy. A donor is an analysis, so only lead zero is read.
        # The donor is hourly: a minute cycle's donor is the whole hour at or before it (resolve_donor_policy).
        tokens = [sys.executable, "-m", "woof", "fetch", "--source", recipe["source"],
                  "--cycle", cycle.strftime("%Y-%m-%dT%H"), "--hours", "0", "--out", str(analysis)]
        if recipe.get("area"):
            tokens += ["--area", signed_area]
        tokens += recipe.get("arguments", [])
        if force:
            tokens.append("--force-refetch")
        subprocess.run(tokens, check=True)
        # Some GRIB analyses publish atmosphere and soil in separate objects.
        # Their ordered record streams are one legal GRIB file; declare the
        # input patterns and output name in the acquisition table.
        if recipe.get("inputs"):
            inputs = []
            for pattern in recipe["inputs"]:
                matches = sorted(analysis.glob(pattern))
                if len(matches) != 1:
                    raise ValueError(f"donor recipe expected one {pattern}, found {len(matches)}")
                inputs += matches
            import shutil
            with (analysis / recipe["output"]).open("wb") as merged:
                for item in inputs:
                    with item.open("rb") as source:
                        shutil.copyfileobj(source, merged, length=8 * 1024 * 1024)
        candidates = list(analysis.glob(recipe["output"]))
        if not candidates and not recipe.get("inputs"):
            # The fetch's own list of the payloads it delivered (inputs.txt), when the table's name is not
            # the one this transport wrote. Named breakage (a recorded run, 2026-10-26): under
            # WOOF_FETCH_POLICY=aws the GDAS analysis arrives whole from S3 as gdas.tHHz.pgrb2.0p25.f000,
            # not as the NOMADS subset (gdas.*.subset.grib2) the table names, so every Earth-2 run from a
            # recent GFS cycle stopped at 'donor recipe expected one gdas.*.subset.grib2, found 0'.
            from woof import fetch_routes
            listing = analysis / fetch_routes.INPUT_LIST_NAME
            if listing.is_file():
                candidates = [Path(line.strip()) for line in listing.read_text(encoding="utf-8").splitlines()
                              if line.strip() and Path(line.strip()).is_file()]
        if len(candidates) != 1:
            raise ValueError(f"donor recipe expected one {recipe['output']}, found {len(candidates)}")
        path = candidates[0]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {**selected, "analysis": str(path.resolve()),
            "sha256": digest,
            "parallelism": f"{os.environ['GPUWM_RW_ZARR_WORKERS']} threads / network",
            "supplements": {"physical_analysis_surface_data": str(path.resolve())}}


def preparation_profile(args, adapter):
    """Select only a sealed donor variant, from this fetch's own receipt."""
    listing = getattr(args, "input_list", None)
    candidates = []
    if listing is not None:
        listing = Path(listing)
        candidates.append(listing.parent / RECEIPT)
        # Noise-member handoffs bind the shared batch receipt explicitly.
        handoff_path = listing.parent / "prep-arguments.json"
        if handoff_path.is_file():
            handoff = json.loads(handoff_path.read_text())
            if handoff.get("member_identity") == "earth2-noise-seed-v1":
                candidates.insert(0, Path(handoff["parent_receipt"]))
        if listing.is_file():
            candidates += [Path(path).parent / RECEIPT
                           for path in listing.read_text().splitlines() if path.strip()]
    candidates += [Path(path).parent / RECEIPT
                   for path in (getattr(args, "mapped_inputs", None) or ())]
    receipt = next((path for path in candidates if path.is_file()), None)
    if receipt is None:
        return adapter.packaged_profile
    report = json.loads(receipt.read_text())
    if report.get("schema") == "gpuwm-earth2-fetch-v1":
        # Legacy single-trajectory receipts bind only the model's base profile.
        # They have no generated source/donor fields and remain immutable.
        name = report.get("model")
        if not isinstance(name, str) or not name:
            raise ValueError("legacy preparation receipt has no model identity")
        model_id, row = resolve_model(name)
        if adapter.source_id not in ("earth2", f"earth2-{model_id}"):
            raise ValueError("preparation receipt belongs to a different generated source")
        recorded = report.get("model_row", {})
        if not isinstance(recorded, dict) or any(
            recorded.get(key) != row.get(key)
            for key in ("earth2studio_class", "profile", "step_hours")
        ):
            raise ValueError("legacy preparation model declaration differs from the authority")
        if report.get("profile") != row["profile"]:
            raise ValueError("legacy preparation receipt must use its declared base profile")
        return row["profile"]
    model_id, row = resolve_model(report["source"] if adapter.source_id == "earth2"
                                  else adapter.source_id)
    if report["source"] != f"earth2-{model_id}":
        raise ValueError("preparation receipt belongs to a different generated source")
    selected = report["donor"]
    declared = model_table()["donor_policy"]["profile_variants"][row["profile"]]
    if declared.get(selected["id"]) != report["profile"]:
        raise ValueError("preparation donor/profile pair is absent from the source table")
    return report["profile"]


def donor_supplements(analysis, profile, base=None):
    """Every supplement role a donor-variant profile binds, by path.

    The donor analysis supplies its own role (``base``). A role the profile
    binds beyond it is one the donor's fetch route declares and fetches beside
    the analysis, named in that folder's own prep-arguments.json: the IFS
    donor's sea ice is the same cycle's GFS ICEC record (seaice_data), since
    ECMWF open data publishes no concentration. The path is read relative to
    the analysis folder, so a copied fetch reads its own copy, and a fetch made
    before this binding existed needs nothing new. Named breakage: every
    Earth-2 prep from the IFS donor stopped at "donor lacks requested
    sea_ice_fraction" (Mini smoke, 2026-12-18).
    """
    from woof.source_authorities import packaged_composition
    roles = dict(base or {"physical_analysis_surface_data": str(Path(analysis).resolve())})
    if profile is None:  # a receipt that names no profile binds only its analysis
        return roles
    wanted = [binding["data_role"] for binding in packaged_composition(profile).get("field_sources", {}).values()
              if binding["data_role"] not in roles]
    if not wanted:
        return roles
    folder = Path(analysis).resolve().parent
    handoff = folder / "prep-arguments.json"
    if not handoff.is_file():
        raise ValueError(f"{profile} binds {', '.join(wanted)}; the donor folder {folder} has no fetch handoff naming it")
    argv = json.loads(handoff.read_text())["argv"]
    recorded = Path(argv[argv.index("--input-list") + 1]).parent
    named = dict(argv[index + 1].split("=", 1) for index, token in enumerate(argv) if token == "--supplement")
    for role in wanted:
        if role not in named:
            raise ValueError(f"{profile} binds {role}; the donor fetch at {folder} supplies none")
        path = folder / Path(named[role]).relative_to(recorded)
        if not path.is_file():
            raise ValueError(f"{profile} {role} is missing: {path}")
        roles[role] = str(path)
    return roles


def publish_handoffs(receipt, out):
    """Use only forecast and donor paths recorded by this completed fetch."""
    # The generic acquisition handoff already owns every field needed by go.
    from woof import fetch_routes
    from woof.source_adapters import canonical_source_token
    source = receipt["source"]
    prep_source = canonical_source_token(source)
    for member in receipt["members"]:
        paths = [entry["path"] for entry in receipt["runner"]["files"]
                 if entry["member"] == member and entry["lead_hours"] >= receipt["forecast_start_hour"]]
        listing = out / f"inputs-m{member:04d}.txt"
        listing.write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
        tokens = ["--source", prep_source, "--input-list", str(listing),
                  "--author-input-manifest", str(out / f"manifest-m{member:04d}.json")]
        profile = receipt.get("profile") or receipt["donor"].get("profile")
        for role, path in sorted(donor_supplements(receipt["donor"]["analysis"], profile,
                                                   receipt["donor"]["supplements"]).items()):
            tokens += ["--supplement", f"{role}={path}"]
        # Every member keeps its own handoff; go consumes one selected
        # trajectory. Fetching a list never merges members into one state.
        target = out if len(receipt["members"]) == 1 else out / f"member-{member:04d}"
        target.mkdir(exist_ok=True)
        fetch_routes.write_prep_arguments(out=target, source=source, prep_source=prep_source,
                                          cycle=datetime.fromisoformat(receipt["cycle"]), tokens=tokens,
                                          member=str(member))


def producer_attributes(mapping):
    """Carry profile-declared field and lead-coordinate units to the writer."""
    document = json.loads(Path(mapping).read_text())
    attributes = document.get("producer_attributes", {})
    lead = document.get("coordinates", {}).get("time", {}).get("lead", {})
    for name in lead.get("selector", {}).get("name", []):
        attributes.setdefault(name, {})["units"] = lead["units"]
    return attributes


def _rebased(saved: dict, root: Path) -> dict:
    """The receipt with the paths under the folder it was written in moved to ``root``, where it is read now.

    THE BREAKAGE THIS PREVENTS (B9 ML-1 Metal gate, 2026-12-15): a batch made on pb and copied to the Mac kept
    pb's absolute paths in its receipt, so ``--earth2-input`` on the Mac looked for its frames under /mnt/NVME2.
    Paths outside that folder (the weights) are left as written; every frame and the donor are still verified by
    their recorded sha256 before anything is taken.  A batch read where it was made is returned unchanged."""
    output = (saved.get("runner") or {}).get("output")
    if not output:
        return saved
    made = str(Path(output).parent)
    here = str(root)
    if made == here:
        return saved

    def move(value):
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        if isinstance(value, list):
            return [move(item) for item in value]
        if isinstance(value, str) and (value == made or value.startswith(made + "/")):
            return here + value[len(made):]
        return value

    return move(saved)


def _analysis_settings(saved: dict) -> dict:
    """What an analysis receipt was run with: observation source, direct AMVs and DA options."""
    return {"observation_source": saved.get("observation_source", "nnja"),
            "amv_direct": sorted(saved.get("amv_direct") or ()),
            "da_options": saved.get("analysis_options") or {}}


def _requested_settings(obs_source="nnja", amv_direct=(), da_options=None) -> dict:
    return {"observation_source": obs_source, "amv_direct": sorted(amv_direct or ()),
            "da_options": _set_options(da_options or {})}


def _same_adopted_analyses(block, folders, settings=None) -> bool:
    """A forecast started from analyses is reused only with the same adopted folders, their receipts
    unchanged, and (``settings``, :func:`_requested_settings`) the same observation source, direct AMVs
    and DA options."""
    if not block:
        return False
    if settings is not None and {"observation_source": block.get("observation_source", "nnja"),
                                 "amv_direct": sorted(block.get("amv_direct") or ()),
                                 "da_options": block.get("da_options") or {}} != settings:
        return False
    wanted = sorted(str(Path(folder).expanduser().resolve()) for folder in folders or ())
    had = [item for item in block.get("analyses", []) if item.get("adopted")]
    if sorted(item["folder"] for item in had) != wanted:
        return False
    for item in had:
        path = Path(item["folder"]) / RECEIPT
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item.get("receipt_sha256"):
            return False
    return True


def reuse_completed(*, root, out, model_id, row, cycle, hours, crop,
                    ic_source, members, forecast_start_hour, obs_source="nnja", analysis_options=None,
                    amv_direct=(), ic_analysis=None, analysis_ensemble=None):
    """Verify recorded bytes, then publish handoffs without a model runtime.

    The original receipt and payloads stay in the shared root. A different
    output directory receives only a receipt and the requested input lists.
    """
    from concurrent.futures import ThreadPoolExecutor
    from datetime import timezone

    root = Path(root).expanduser().resolve()
    path = root / RECEIPT
    if not path.is_file():
        return None
    started = time.perf_counter()
    saved = _rebased(json.loads(path.read_text()), root)
    def utc(value):
        value = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return (value.replace(tzinfo=timezone.utc) if value.tzinfo is None
                else value.astimezone(timezone.utc))
    # The producer's table digest is lineage, as in the job door's cache: an
    # unrelated row added to the installed table does not invalidate an
    # identical model row. Named breakage: any table edit after a fetch made
    # every roster member that names it run the model again.
    variants = model_table()["donor_policy"]["profile_variants"].get(row.get("profile"), {})
    if (saved.get("schema") != "gpuwm-earth2-fetch-v2"
            or saved.get("model") != model_id or saved.get("source") != f"earth2-{model_id}"
            or saved.get("model_row") != row
            or variants.get((saved.get("donor") or {}).get("id")) != saved.get("profile")
            or saved.get("initial_condition_source") != ic_source
            or saved.get("observation_source", "nnja") != obs_source
            or saved.get("amv_direct", []) != list(amv_direct)
            or saved.get("analysis_options", {}) != (analysis_options or {})
            or utc(saved["cycle"]) != utc(cycle.isoformat())
            or not set(members).issubset(saved.get("members", []))):
        return None
    if ic_analysis is not None and not _same_adopted_analyses(
            saved.get("ic_analysis"), ic_analysis,
            _requested_settings(obs_source, amv_direct, analysis_options)):
        return None
    # An analysis ensemble (--da-obs-*, --da-background-members) is reused only by the same ensemble request;
    # a request naming none may still adopt one of its members from a folder it was handed (--reuse-fetch,
    # hex --earth2-input), never from its own --out.
    # A plain request adopts from a handed folder only:
    # - never from a deny folder (every member, m0000 included, has had observation types removed);
    # - m0000 from a noise-only folder, which is the plain analysis itself;
    # - a member past 0 as that ensemble member, on request (hex --earth2-input, --reuse-fetch --member k): a plain
    #   analysis has no such member to make, so the adoption is recorded as such.
    made = (saved.get("analysis_ensemble") or {}).get("options")
    if analysis_ensemble is not None and made != analysis_ensemble:
        return None
    adopted_members = None
    if analysis_ensemble is None and made is not None:
        if root == Path(out).expanduser().resolve() or made.get("deny"):
            return None
        adopted_members = {"control": [m for m in members if int(m) == 0],
                           "ensemble_members": [m for m in members if int(m) != 0],
                           "from": str(root)}
    first = saved["forecast_start_hour"]
    last = first + saved["hours"]
    if first > forecast_start_hour or last < forecast_start_hour + hours:
        return None
    # v2 initially stored the padded crop only in the runner request.
    request_path = root / "earth2-request.json"
    if "area" in saved:
        available = saved["area"]
    elif request_path.is_file():
        available = json.loads(request_path.read_text())["area"]
    else:
        return None  # unknown coverage is not evidence of a matching area
    from woof.earth2_fetch_cache import covers_area
    if not covers_area(available, crop):  # the longitude walk is cyclic: a box across Greenwich is one box
        return None
    same_root = root == out
    start = first if same_root else forecast_start_hour
    end = last if same_root else forecast_start_hour + hours
    files = [item for item in saved["runner"]["files"]
             if item["member"] in members and start <= item["lead_hours"] <= end]
    expected = set(range(start, end + 1, int(row["step_hours"])))
    for member in members:
        leads = [item["lead_hours"] for item in files if item["member"] == member]
        if set(leads) != expected or len(leads) != len(expected):
            raise ValueError(f"Completed fetch has missing or duplicate frames for member {member}")

    def verify(item):
        frame = Path(item["path"])
        if "bytes" in item and frame.stat().st_size != item["bytes"]:
            raise ValueError(f"Completed fetch size differs: {frame}")
        with frame.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"Completed fetch hash differs: {frame}")

    # Donor receipts seal their analysis, which also supplies the supplements.
    donor = saved["donor"]
    analysis = donor.get("analysis")
    if not analysis or not donor.get("sha256"):
        return None  # a donor without a recorded digest cannot be reused
    if any(Path(p).resolve() != Path(analysis).resolve()
           for p in donor["supplements"].values()):
        return None
    with ThreadPoolExecutor(max_workers=min(4, len(files) + 1)) as pool:
        list(pool.map(verify, [*files, {"path": analysis, "sha256": donor["sha256"]}]))
    # Keep the same native member/seed checks as preparation's handoff verifier.
    from netCDF4 import Dataset
    for item in files:
        with _HDF5_LOCK, Dataset(item["path"]) as frame:
            if (int(frame.getncattr("earth2_member")) != item["member"] or
                    int(frame.getncattr("earth2_generation_seed")) != item.get("seed", saved["runner"]["seed"])):
                raise ValueError("Completed fetch native member/seed differs: " + item["path"])
    receipt = dict(saved, members=members, hours=end-start, forecast_start_hour=start,
                   area=available, forecast=[item["path"] for item in files],
                   runner=dict(saved["runner"], members=members, files=files),
                   reuse={"root": str(root), "receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "verified_files": len(files), "verified_donor": analysis,
                          "seconds": time.perf_counter()-started,
                          "parallelism": "up to four hash threads; serial HDF5 metadata"})
    if adopted_members is not None:
        receipt["adopted_analysis_members"] = adopted_members
    out.mkdir(parents=True, exist_ok=True)
    if not same_root:
        (out / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n")
        (out / "fetch-manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    publish_handoffs(receipt, out)
    return receipt


OBS_SOURCES = ("nnja", "wis2", "nnja+wis2", "wis2-only")
WIS2_OBS_DIR = "wis2-obs"


def _amsua_ta_fitted(receipt, streams=None):
    """When the AMSU-A TB -> TA table was fitted: the one ``receipt``'s frames used, or (None) the shipped one."""
    from woof.obs import wis2_e2s, wis2_e2s_sat
    if "amsua" not in (wis2_e2s.HEALDA_STREAMS if streams is None else streams):
        return None
    if receipt is None:
        return wis2_e2s_sat.load_ta_table().get("fitted")
    return (((receipt.get("channels") or {}).get("amsua") or {}).get("antenna_temperature") or {}).get("fitted")


def wis2_observations(out: Path, cycle: datetime, observations: dict, mode: str, amv_direct=()) -> dict:
    """Build (or reuse) the WIS2 frames of an analysis under ``out``; the runner's ``wis2`` entry.

    The frames are :mod:`woof.obs.wis2_e2s`'s over the row's observation
    window; a directory already holding frames of this cycle and window is
    reused (a CPU-stage run builds them, the generating run reads them).
    ``amv_direct`` (opt-in) adds the GOES / Himawari AMVs WIS2 lacks
    (:mod:`woof.obs.e2s_amv_direct`).
    ``WOOF_WIS2_LIVE=<spool>`` (opt-in) builds them from a live-feed spool
    (:mod:`woof.obs.wis2_live`) instead of the archive, every time: a spool still
    collecting can give the generating run more objects than the CPU stage saw.
    """
    from datetime import timezone
    import numpy as np
    from woof.obs import wis2_e2s
    live = os.environ.get("WOOF_WIS2_LIVE", "").strip()
    directory = Path(out) / WIS2_OBS_DIR
    window = [int(hours) for hours in observations["window_hours"]]
    # The row's WIS2 streams (AIDA's differ from HealDA v2's); HealDA v2's by default.
    streams = tuple(observations.get("wis2_streams", wis2_e2s.HEALDA_STREAMS))
    path = directory / "wis2-e2s.json"
    try:
        receipt = json.loads(path.read_text()) if path.is_file() else None
    except (OSError, ValueError):  # a build cut short: build again
        receipt = None
    init = np.datetime64(cycle.replace(tzinfo=None) if cycle.tzinfo is None else
                         cycle.astimezone(timezone.utc).replace(tzinfo=None), "s")
    if live:
        from woof.obs import wis2_live
        print(f"fetch: reading the live WIS2 spool {live} over {window} h around {init} into {directory}", flush=True)
        receipt = wis2_live.e2s(live, init.astype(object), directory, streams=wis2_e2s.HEALDA_STREAMS,
                                window_hours=window, amv_direct=tuple(amv_direct))
    elif (receipt is None or receipt.get("schema") != wis2_e2s.SCHEMA or receipt.get("init") != str(init)
            or str(receipt.get("store", "")).startswith("live:")
            or receipt.get("window_hours") != window or receipt.get("box") != list(wis2_e2s.GLOBE)
            or set(receipt.get("requested", receipt.get("streams", ()))) != set(streams)
            or _amsua_ta_fitted(receipt, streams) != _amsua_ta_fitted(None, streams)
            or (receipt.get("amv_direct") or {}).get("sources", []) != list(amv_direct)
            or not all((directory / item["path"]).is_file() for item in receipt["streams"].values())):
        print(f"fetch: reading WIS2 observations over {window} h around {init} into {directory}", flush=True)
        receipt = wis2_e2s.build(init.astype(object), directory, streams=streams, window_hours=window,
                                 amv_direct=tuple(amv_direct))
    return {"mode": mode, "directory": str(directory),
            "frames": {stream: item["path"] for stream, item in receipt["streams"].items()},
            "channels": {stream: meta["channels"] for stream, meta in receipt.get("channels", {}).items()},
            "receipt": {key: receipt.get(key) for key in ("schema", "store", "snapshot", "init", "window_hours",
                                                          "streams", "channels", "quality_mark", "errors", "licence",
                                                          "amv_direct", "qc", "live")
                         if key in receipt or key != "live"}}


def analysis_observations(model_id, row, cycle, *, background=None, background_init=None,
                          background_leads=None, half_width=None) -> dict:
    """An analysis row's observation block for ``cycle`` (any minute, UTC).

    A background-updating row (AIDA) updates every ``update_hours`` from a background on its
    ``background.cycle_hours`` clock: on its update clock the update count is the one in
    ``window_hours_by_steps`` (largest first) that puts the background on such a cycle, and sets the WIS2
    read window. Off it (07:40, or 07:00) the update count is ``offcycle_steps`` and the background valid
    ``update_hours * steps`` before the cycle comes from the latest forecast whose leads land on or bracket
    that time (:func:`woof.earth2_background.background_plan`): ``background_plan`` in the block, as
    ``background`` (``ifs-ens``, the default; ``gfs``; ``woof:<forecast folder>``), ``background_init`` and
    ``background_leads`` choose. ``half_width`` narrows each update's observation window (hours).

    Every analysis row records ``time_of_day_out_of_training`` and the analysis time.
    """
    from woof import earth2_background
    observations = dict(row["observations"])
    if cycle.tzinfo is not None:
        cycle = cycle.astimezone(timezone.utc).replace(tzinfo=None)
    if cycle.second or cycle.microsecond:
        raise ValueError(f"{model_id}: an analysis time is given to the minute; {cycle.isoformat()} is not")
    model_class = row.get("earth2studio_class", "")
    observations["time_of_day_out_of_training"] = earth2_background.time_of_day_out_of_training(model_class,
                                                                                                cycle)
    if half_width is not None:
        trained = float(observations.get("half_width_hours", 0))
        if not 0 < float(half_width) <= trained or "window_hours_by_steps" not in observations:
            raise ValueError(f"{model_id}: an observation half-width of {half_width} h; this model reads "
                             + (f"at most +-{trained:g} h around each update" if "window_hours_by_steps"
                                in observations else f"its fixed +-{trained:g} h frame windows"))
        observations.update(half_width_hours=float(half_width), trained_half_width_hours=trained)
    by_steps = observations.get("window_hours_by_steps")
    if not by_steps:
        if background or background_init or background_leads:
            raise ValueError(f"{model_id} reads observations only; it takes no background")
        return observations
    update = int(observations["update_hours"])
    clock = int(observations["background"]["cycle_hours"])
    steps = None
    if earth2_background.on_clock(cycle, update):
        for candidate in sorted((int(key) for key in by_steps), reverse=True):
            if (cycle.hour - update * candidate) % clock == 0:
                steps = candidate
                break
        else:
            raise ValueError(f"{model_id}: no update count in {sorted(by_steps)} puts the background at "
                             f"{cycle:%HZ} on its {clock} h cycle")
    else:
        steps = int(observations["offcycle_steps"])
    observations.update(assimilation_steps=steps, window_hours=list(by_steps[str(steps)]),
                        background_lead_hours=-update * steps)
    valid = cycle - timedelta(hours=update * steps)
    choice = background or "ifs-ens"
    choices = observations["background_choices"]
    key = "woof" if choice.startswith("woof:") else choice
    if key == "woof":
        if ":" not in choice or not choice.split(":", 1)[1]:
            raise ValueError(f"{model_id}: --da-background {choice!r}; name the forecast: woof:<forecast folder>")
        choice = "woof:" + str(Path(choice.split(":", 1)[1]).expanduser().resolve())
    if key not in choices:
        raise ValueError(f"{model_id}: --da-background {choice!r}; known: "
                         f"{', '.join(sorted(name for name in choices if name != 'woof'))}, woof:<forecast folder>")
    spec = choices[key]
    if key == "woof":
        spec = dict(spec, **_woof_background_grid(Path(choice.split(":", 1)[1])))
        if background_init is not None and _naive(background_init) != spec["init"]:
            raise ValueError(f"{model_id}: --da-background-init {background_init} differs from the woof "
                             f"forecast's own init {spec['init']:%Y-%m-%dT%H:%M}")
        background_init = spec["init"]
    init = background_init
    if isinstance(init, str):
        init = datetime.fromisoformat(init)
    plan = earth2_background.background_plan(valid, cycle_hours=spec["cycle_hours"], grid=spec["lead_grid"],
                                             init=init, leads=background_leads)
    plan["source"] = choice
    observations["background_plan"] = plan
    return observations


def _naive(moment) -> datetime:
    """A ``datetime`` (or ISO text) as naive UTC."""
    if isinstance(moment, str):
        moment = datetime.fromisoformat(moment)
    return moment.astimezone(timezone.utc).replace(tzinfo=None) if moment.tzinfo is not None else moment


def _woof_background_grid(root: Path) -> dict:
    """A woof Earth-2 forecast's init (its cycle) and lead grid, from the run receipt in ``root``."""
    path = Path(root) / RECEIPT
    if not path.is_file():
        raise ValueError(f"--da-background woof:{root}: no {RECEIPT} there (a woof Earth-2 forecast folder)")
    receipt = json.loads(path.read_text())
    leads = sorted({int(item["lead_hours"]) for item in receipt["runner"]["files"] if item["member"] == 0})
    steps = {right - left for left, right in zip(leads, leads[1:])}
    if len(steps) != 1 or leads[0] != 0:
        raise ValueError(f"--da-background woof:{root}: leads {leads} are not one regular grid from 0")
    init = datetime.fromisoformat(str(receipt["cycle"]))
    if init.tzinfo is not None:
        init = init.astimezone(timezone.utc).replace(tzinfo=None)
    return {"init": init, "cycle_hours": None,
            "lead_grid": {"step": steps.pop(), "max": leads[-1]}}


def run_model(*, model: str | None, cycle: datetime, hours: int, area, out: Path,
              ic_source: str | None = None, force: bool = False, member=None,
              forecast_start_hour: int = 0, cadence=None, prepare_only: bool = False,
              reuse_fetch=None, obs_source: str = "nnja", da_background: str | None = None,
              da_background_init: str | None = None, da_background_leads=None,
              da_obs_half_width: float | None = None, amv_direct=(), ic_analysis=(),
              da_obs_thin: float | None = None, da_obs_deny=(), da_obs_perturb: float | None = None,
              da_background_members: bool = False, seed: int | None = None, da_inflate: float | None = None,
              _record_interpreter: bool = False) -> dict:
    """Generate forcing, or run its whole CPU stage before a card is admitted.

    prepare_only touches no GPU and replaces no forecast file. It fetches and
    audits the weights, stages declared loader inputs, constructs the model on
    the CPU into the constructed-model cache, fetches the initial conditions
    into this run's data cache and acquires the donor. The generating run then
    reuses all of it, so its card lease covers the inference, not the ~16 min
    of CPU model construction (FCN3 on G12, 2026-10-20: 970 s of a 1025 s
    lease). The inference VRAM check stays on the generating path only.

    ``ic_source`` may name an Earth-2 analysis (``earth2-healda-v2``, ``earth2-aida``): the forecast then
    starts from that analysis made at the cycle, which may carry minutes, and at each input-history time
    (:func:`analysis_initial_conditions`); ``ic_analysis`` names finished analysis folders to adopt.
    """
    from woof.local_gpu import NO_LOCAL_GPU_ENV, no_local_gpu
    model_id, row = resolve_model(model)
    table = model_table()
    runtime = table["runtime"]
    if ic_analysis and not ic_source:
        ic_source = ic_source_of_analysis(ic_analysis)
    ic_source = ic_source or row.get("initial_condition_source", "era5")
    if ic_source not in runtime["initial_condition_sources"]:
        ic_source = resolve_ic_source(ic_source)
    from_analysis = analysis_ic(ic_source) is not None
    if from_analysis:
        refusal = analysis_ic_refusal(model_id, row, ic_source)
        if refusal:
            raise ValueError(refusal)
    elif ic_analysis:
        raise ValueError(f"--earth2-ic-analysis gives an analysis to start from; the initial-condition source "
                         f"{ic_source} is not one ({', '.join(analysis_ic_names())} are)")
    elif row.get("kind") != "assimilation" and (cycle.minute or cycle.second or cycle.microsecond):
        raise ValueError(f"{model_id} at {cycle:%Y-%m-%dT%H:%M}: " + minute_cycle_refusal(ic_source))
    step = int(row["step_hours"])
    if row.get("kind") == "assimilation":
        # An analysis has one valid time, the cycle: no forecast leads.
        if hours != 0 or forecast_start_hour != 0:
            raise ValueError(f"{model_id} is an analysis (data assimilation) row: it gives the state at "
                             "the cycle only; ask for --hours 0 and take boundaries from another source")
    elif hours <= 0 or hours % step or forecast_start_hour < 0 or forecast_start_hour % step:
        raise ValueError(f"hours and forecast_start_hour must follow the row's {step} h clock")
    if obs_source != "nnja" and row.get("kind") != "assimilation" and not from_analysis:
        raise ValueError(f"{model_id} assimilates no observations; --earth2-obs applies to analysis rows only")
    if obs_source not in OBS_SOURCES:
        raise ValueError(f"unknown observation source {obs_source!r}; known: {', '.join(OBS_SOURCES)}")
    amv_direct = tuple(sorted(set(amv_direct or ())))  # one order, so a reordered request reuses
    if amv_direct and obs_source == "nnja":
        raise ValueError("--earth2-amv adds AMVs to the WIS2 streams: give --earth2-obs wis2, nnja+wis2 or wis2-only")
    if cadence is not None and int(cadence) != step:
        raise ValueError(f"this model produces every {step} h; cadence={cadence} would misstate its output")
    members = members_from_flag(member)
    population = row.get("members", {}).get("population")
    if population is not None and max(members) >= int(population):
        raise ValueError(f"member ID must be below the row population {population}")
    ensemble = analysis_ensemble(model_id, row, cycle, members, thin=da_obs_thin, deny=da_obs_deny,
                                 perturb=da_obs_perturb, background_members=da_background_members, seed=seed,
                                 background=da_background, inflate=da_inflate)
    if (len(members) > 1 and not (ensemble or {}).get("member_plan")
            and not row.get("stochastic", row.get("ensemble", row.get("members", {}).get("kind") in ("native_noise", "native_ensemble", "perturbation")))):
        raise ValueError("this row declares no stochastic ensemble; a member list would repeat one trajectory"
                         + ("; an analysis ensemble also needs --da-obs-thin, --da-obs-perturb or "
                            "--da-background-members" if row.get("kind") == "assimilation" else ""))
    ic = runtime["initial_condition_sources"].get(ic_source)
    if ic is None:
        raise ValueError(f"initial-condition source {ic_source!r} is absent from the runtime table")
    out = Path(out).resolve()
    crop = None
    if area is not None:
        crop = crop_box(area)
    da_options = dict(background=da_background, background_init=da_background_init,
                      background_leads=da_background_leads, half_width=da_obs_half_width)
    # Reuse a sealed local or external fetch before inference admission;
    # an already complete forecast needs no GPU or CPU model construction.
    if not force:
        for root in dict.fromkeys([out, *([] if reuse_fetch is None else [Path(reuse_fetch)])]):
            reused = reuse_completed(root=root, out=out, model_id=model_id, row=row,
                                     cycle=cycle, hours=hours, crop=crop, ic_source=ic_source,
                                     members=members, forecast_start_hour=forecast_start_hour,
                                     obs_source=obs_source, analysis_options=_set_options(da_options),
                                     amv_direct=amv_direct,
                                     **({"ic_analysis": ic_analysis} if from_analysis else {}),
                                     **({"analysis_ensemble": ensemble_identity(ensemble)} if ensemble else {}))
            if reused is not None:
                return reused
    if (row.get("kind") == "assimilation" and not (ensemble or {}).get("member_plan")
            and any(int(m) != 0 for m in members)):
        raise ValueError(f"{model_id} member {', '.join(str(m) for m in members if int(m) != 0)}: an analysis "
                         "has one member (0) unless it is an ensemble; make the ensemble with --da-obs-thin, "
                         "--da-obs-perturb or --da-background-members, or adopt its member from that ensemble's "
                         "folder (--reuse-fetch DIR, hex --earth2-input DIR)")
    if not prepare_only and no_local_gpu():
        raise ValueError(f"{NO_LOCAL_GPU_ENV} is set; Earth2 generation cannot open the local GPU. "
                         "Run generation in an admitted GPU environment with this switch unset")
    if row.get("cuda_only") and sys.platform == "darwin":
        # Named before the environment, weights or observations are fetched (AIDA: Triton kernels).
        raise ValueError(f"{model_id}: {row['cuda_only']}")
    if row.get("kind") != "assimilation" and (da_obs_thin is not None or da_obs_perturb is not None
                                              or da_background_members or da_obs_deny or seed is not None
                                              or da_inflate is not None):
        raise ValueError(f"{model_id} is not an analysis row; --da-obs-thin, --da-obs-deny, --da-obs-perturb, "
                         "--da-background-members, --da-inflate and --seed make analysis ensembles of earth2-aida and "
                         "earth2-healda-v2 (fetch them, then start each forecast member from one)")
    if (row.get("kind") != "assimilation" and not from_analysis
            and any(value is not None for value in da_options.values())):
        raise ValueError(f"{model_id} is not an analysis row; the --da-background/--da-obs-half-width "
                         "options belong to AIDA and HealDA v2")
    observations = (analysis_observations(model_id, row, cycle, **da_options)
                    if row.get("kind") == "assimilation" else None)
    ic_kwargs = dict(ic.get("kwargs", {}), **row.get("ic_kwargs", {}))
    ic_block = None
    if from_analysis:
        # The analyses first: each takes its own card admission, and the forecast's follows.
        ic_kwargs, ic_block = analysis_initial_conditions(
            model_id=model_id, row=row, ic_source=ic_source, cycle=cycle, out=Path(out).resolve(),
            ic_analysis=ic_analysis, force=force, prepare_only=prepare_only, obs_source=obs_source,
            da_options=da_options, amv_direct=amv_direct)
    memory_admission = None if prepare_only else require_inference_vram(model_id, row)
    python = model_python(row)
    out.mkdir(parents=True, exist_ok=True)
    forecast = out / (f"earth2-{model_id}-{cycle:%Y%m%dT%H%M}.nc" if cycle.minute
                      else f"earth2-{model_id}-{cycle:%Y%m%dT%H}.nc")
    existing = list(out.glob(forecast.stem + "-m*-f*.nc"))
    if existing and not force and not prepare_only:
        raise ValueError(f"{out} already holds forecast frames; use another --out or --force-refetch")
    if force and not prepare_only:
        for path in existing:
            path.unlink()
    cache_policy = runtime["weight_cache"]
    cache = Path(os.environ.get(cache_policy["environment"], cache_policy["default"])).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    request = {"memory_admission": memory_admission,
               "model_class": row.get("earth2studio_class"), "ic_class": ic["earth2studio_class"],
               "init": cycle.isoformat(), "steps": (hours + forecast_start_hour) // step,
               "output": str(forecast), "area": crop, "members": members,
               "seed": int(row.get("seed", row.get("member", {}).get("seed", 0))) + members[0], "weight_cache": str(cache),
               "pinned_version": runtime["pinned_version"], "data_cache": str(out / "runtime-cache"),
               "loader_kwargs": row.get("load_model_kwargs", {}) | row.get("loader_kwargs", {}),
               "model_package": row.get("weights", {}).get("uri"),
               "expected_weights": row.get("weights", {}),
               "loader_preparations": row.get("loader_preparations", []),
               "model_calls": row.get("model_calls", []),
               "output_grid": row.get("output_grid"),
               "ic_kwargs": ic_kwargs,
               "runtime_env": row.get("runtime_env", {})}
    if row.get("kind") == "assimilation":
        request.update(kind="assimilation", observations=observations,
                       runtime_distributions=row.get("runtime_distributions", []),
                       # auto: upstream kernels on CUDA, torch forms on Metal; torch: torch forms on CUDA too
                       healda_kernels=os.environ.get("WOOF_HEALDA_KERNELS", "auto"))
        if row.get("cuda_only"):
            request["cuda_only"] = f"{model_id}: {row['cuda_only']}"
        if request["healda_kernels"] not in ("auto", "torch"):
            raise ValueError(f"WOOF_HEALDA_KERNELS={request['healda_kernels']!r}: use auto or torch")
        aida_host = os.environ.get("WOOF_AIDA_HOST", "upstream")
        if aida_host not in ("upstream", "fast"):
            raise ValueError(f"WOOF_AIDA_HOST={aida_host!r}: use upstream or fast")
        if aida_host == "fast" and request["model_class"] == "AIDA":
            request["aida_host"] = aida_host
        if "assimilation_steps" in observations:
            request["loader_kwargs"] = dict(request["loader_kwargs"],
                                            assimilation_steps=observations["assimilation_steps"])
        if ensemble:
            # Opt-in only: a request without the --da-obs-* / --da-background-members words is unchanged.
            request["ensemble"] = (dict(ensemble, control_seed=int(row.get("seed", row.get("member", {}).get("seed", 0))))
                                   if ensemble.get("member_plan") else ensemble)
        if obs_source != "nnja":
            request["observations"] = dict(observations,
                                           wis2=wis2_observations(out, cycle, observations, obs_source,
                                                                  **({"amv_direct": amv_direct} if amv_direct
                                                                     else {})))
    if row.get("transformers"):
        request["transformers"] = row["transformers"]
    if row.get("members"):
        policy = row["members"]
        request["member_policy"] = policy
        request["seeds"] = [int(policy["first_seed"]) + member for member in members]
        request["seed"] = request["seeds"][0]
        request["batch_size"] = policy.get("batch_size", 1)
    from woof.source_authorities import packaged_authorities
    mapping = packaged_authorities(row["profile"])["mapping"]
    request["output_attributes"] = producer_attributes(mapping)
    if (row.get("weights") or {}).get("host") == "huggingface":
        from woof.hf_fetch import fetch as fetch_weights
        request["package_root"] = fetch_weights(model_id)["package_root"]
    request_path = out / ("earth2-loader-request.json" if prepare_only else "earth2-request.json")
    request_path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    started = time.perf_counter()
    log = out / ("earth2-loader-preparation.log" if prepare_only else "earth2-runner.log")
    operation = "staging the CPU stage (no GPU) of" if prepare_only else "generating"
    print(f"fetch: {operation} {model_id} members {members}; log {log}", flush=True)
    runner = Path(__file__).with_name("earth2_runner.py")
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run([python, str(runner),
                                   *(["--prepare-loader-inputs"] if prepare_only else []),
                                   str(request_path)], stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Earth2 runtime exited {completed.returncode}; see {log}")
    report = json.loads(log.read_text(encoding="utf-8").strip().splitlines()[-1])
    if prepare_only:
        donor_start = time.perf_counter()
        donor = _donor(table=table, row=row, cycle=cycle, area=crop, out=out, force=force)
        report["donor"] = donor
        report["stages"] = report.get("stages", []) + [
            {"stage": "donor", "seconds": round(time.perf_counter() - donor_start, 3),
             "parallelism": donor.get("parallelism", "native threads / network; see donor receipt")}]
        report["wall_seconds"] = round(time.perf_counter() - started, 3)
        if ic_block is not None:
            report["ic_analysis"] = ic_block
        if _record_interpreter:
            report["analysis_interpreter"] = {"python": python}
        (out / "earth2-loader-preparation.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    donor_start = time.perf_counter()
    donor = _donor(table=table, row=row, cycle=cycle, area=crop, out=out, force=force)
    receipt = {"schema": "gpuwm-earth2-fetch-v2", "source": f"earth2-{model_id}",
               "model": model_id, "model_row": row,
               "model_table_sha256": hashlib.sha256(TABLE.read_bytes()).hexdigest(),
               "initial_condition_source": ic_source, "cycle": cycle.isoformat(),
               "hours": hours, "forecast_start_hour": forecast_start_hour, "area": crop,
               "members": members, "forecast": [item["path"] for item in report["files"]],
               "analysis": donor.get("analysis"), "donor": donor, "profile": donor["profile"],
               "runner": report, "stages": report["stages"] + [
                   {"stage": "donor", "seconds": round(time.perf_counter() - donor_start, 3),
                    "parallelism": donor.get("parallelism", "native threads / network; see donor receipt")}],
               "wall_seconds": round(time.perf_counter() - started, 3)}
    if obs_source != "nnja":
        receipt["observation_source"] = obs_source
    if amv_direct:
        receipt["amv_direct"] = list(amv_direct)
    if _set_options(da_options):
        receipt["analysis_options"] = _set_options(da_options)
    if ensemble:
        receipt["analysis_ensemble"] = ensemble_receipt(ensemble, report.get("ensemble"))
    if ic_block is not None:
        receipt["ic_analysis"] = ic_block
    if _record_interpreter:
        receipt["analysis_interpreter"] = {"python": python}
    from woof.earth2_licensing import attribution
    credit = attribution(model_id, row)
    if credit:
        # CC BY 4.0 / NVIDIA Open Model License weights: the credit travels with the run (user decision 2026-12-15)
        receipt["attribution"] = credit
    (out / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    publish_handoffs(receipt, out)
    (out / "fetch-manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _set_options(options):
    """The analysis options a run was given (``--da-background`` ...), as its receipt records them."""
    return {key: list(value) if isinstance(value, tuple) else value
            for key, value in (options or {}).items() if value is not None}


def _leads(text):
    """``--da-background-leads LOW,HIGH`` as two hours, or None."""
    if text is None:
        return None
    try:
        low, high = (float(part) for part in str(text).split(","))
    except ValueError as error:
        raise ValueError(f"--da-background-leads {text!r}: give two lead hours, LOW,HIGH") from error
    return low, high


def analysis_ensemble(model_id, row, cycle, members, *, thin=None, deny=(), perturb=None,
                      background_members=False, seed=None, background=None, inflate=None) -> dict | None:
    """The analysis-ensemble spec an analysis row's request carries (woof/obs/e2s_da_ensemble.py), or None.

    None, and so a request exactly as before, unless one of ``--da-obs-thin``, ``--da-obs-deny``,
    ``--da-obs-perturb`` or ``--da-background-members`` is given. Member 0 is the unperturbed control (deny
    still applies to it); members past it draw their thinning and perturbation from
    ``SeedSequence(seed).spawn(max(members) + 1)``. ``seed`` defaults to one derived from the row and the cycle,
    and is recorded either way. ``inflate`` (``--da-inflate ALPHA``) scales every member past 0 about the control,
    ``x0 + ALPHA (x - x0)``; the spec carries it only when given, so an ensemble without it keeps its identity."""
    from woof.obs import e2s_da_ensemble as ens
    deny = tuple(dict.fromkeys(str(token).strip() for token in (deny or ()) if str(token).strip()))
    for token in deny:
        ens.deny_token(token)  # an unknown prefix is refused before anything is fetched
    if seed is not None and int(seed) < 0:
        raise ValueError(f"--seed {seed}: the base seed of numpy.random.SeedSequence must be a non-negative integer")
    noise = thin is not None or perturb is not None or bool(background_members)
    if inflate is not None and row.get("kind") == "assimilation":
        if not noise:
            raise ValueError("--da-inflate scales the members about the control: give --da-obs-thin, "
                             "--da-obs-perturb or --da-background-members with it")
        if not (math.isfinite(float(inflate)) and float(inflate) > 0.0) or float(inflate) == 1.0:
            raise ValueError(f"--da-inflate {inflate}: give a finite positive factor other than 1 "
                             "(1 changes nothing)")
    if row.get("kind") != "assimilation" or not (noise or deny):
        if seed is not None and row.get("kind") == "assimilation":
            raise ValueError("--seed seeds an analysis ensemble's thinning and perturbation: give --da-obs-thin, "
                             "--da-obs-perturb or --da-background-members with it")
        return None
    if thin is not None and not 0.0 < float(thin) <= 1.0:
        raise ValueError(f"--da-obs-thin {thin}: give the fraction of reports each member keeps, in (0, 1]")
    if perturb is not None and not float(perturb) > 0.0:
        raise ValueError(f"--da-obs-perturb {perturb}: give a positive multiple of the observation error")
    if background_members:
        if "background" not in (row.get("observations") or {}):
            raise ValueError(f"--da-background-members: {model_id} assimilates observations alone, with no "
                             "background to vary; its members take --da-obs-thin, --da-obs-deny and "
                             "--da-obs-perturb")
        if background not in (None, "ifs-ens"):
            raise ValueError(f"--da-background-members takes IFS ENS members; --da-background {background} has none")
        if max(members) >= ens.ENS_PERTURBED_MEMBERS:
            raise ValueError(f"--da-background-members: member k takes IFS ENS member k + 1, and IFS ENS has "
                             f"{ens.ENS_PERTURBED_MEMBERS} perturbed members; name members below "
                             f"{ens.ENS_PERTURBED_MEMBERS}")
    if noise and members == [0]:
        raise ValueError("member 0 is the unperturbed control: name the members of the ensemble, "
                         "--member 0,1,...,N-1 (any member past 0 alone is also reproducible)")
    spec = {"deny": list(deny)}
    if noise:
        base = int(seed) if seed is not None else ens.default_seed(model_id, cycle)
        spec.update(base_seed=base,
                    seed_source=("--seed" if seed is not None
                                 else "derived from the row and the cycle (sha256, woof.obs.e2s_da_ensemble.default_seed)"),
                    members=list(members), thin=None if thin is None else float(thin),
                    thin_bin_degrees=ens.BIN_DEGREES, perturb=None if perturb is None else float(perturb),
                    background_members=bool(background_members),
                    background_mapping=({str(m): m + 1 for m in members} if background_members else None),
                    member_plan=ens.member_plan(base, members))
        if perturb is not None:
            spec["obs_error_table"] = ens.obs_error_table()
        if inflate is not None:
            spec["inflate"] = float(inflate)
    return spec


def ensemble_identity(spec) -> dict | None:
    """What makes two analysis-ensemble requests the same (the reuse key): the options and the seed, with the
    error table by its digest; not the member list (a folder serves any of its members)."""
    if not spec:
        return None
    identity = {key: value for key, value in spec.items()
                if key not in ("members", "member_plan", "obs_error_table", "background_mapping", "seed_source")}
    if spec.get("obs_error_table") is not None:
        identity["obs_error_table_sha256"] = hashlib.sha256(
            json.dumps(spec["obs_error_table"], sort_keys=True).encode()).hexdigest()
    return identity


def ensemble_receipt(spec, runner) -> dict:
    """The receipt's ``analysis_ensemble`` block: the options (the reuse key), the seed, the background mapping,
    the error table's source, and per member its seed, noise ids and what it read."""
    block = {"options": ensemble_identity(spec), "seed_source": spec.get("seed_source"),
             "members": spec.get("members"), "member_plan": spec.get("member_plan"),
             "background_mapping": spec.get("background_mapping")}
    if spec.get("obs_error_table") is not None:
        table = spec["obs_error_table"]
        block["obs_error"] = {"source": table["source"], "units": table["units"],
                              "class_platform": table["class_platform"]}
    if runner is not None:
        block["execution"] = runner.get("execution")
        block["execution_why"] = runner.get("why")
        block["per_member"] = runner.get("members")
    return block


def fetch(args) -> int:
    from woof.fetch import _resolve_area, parse_cycle
    if args.cycle in (None, "latest") or args.hours is None or args.out is None:
        raise ValueError("Earth2 generation needs an explicit --cycle, --hours and --out")
    area = _resolve_area(args)
    if area is not None:
        area = (area.lat_south, area.lon_west, area.lat_north, area.lon_east)
    from woof.source_adapters import get_source_adapter
    # A generic earth2 source with --model names its row, so a minute cycle is judged by that row.
    cycle_source = (f"earth2-{args.model}" if str(args.source) in ("earth2", "earth2studio")
                    and getattr(args, "model", None) else str(args.source))
    if str(args.source).startswith("earth2-") and getattr(args, "model", None):
        if resolve_model(args.source)[0] != resolve_model(args.model)[0]:
            raise ValueError("--source and --model select different model rows")
    # An Earth-2 analysis IC (--earth2-ic-source earth2-healda-v2, or a finished --earth2-ic-analysis folder)
    # lets a forecast row start at any minute.
    ic_analysis = list(getattr(args, "earth2_ic_analysis", None) or ())
    ic_source = getattr(args, "earth2_ic_source", None)
    if ic_analysis and not ic_source:
        ic_source = ic_source_of_analysis(ic_analysis)
    if getattr(args, "earth2_members", None) or str(getattr(args, "member", "") or "").startswith("n"):
        # A noise batch from an Earth-2 analysis starts every member from the same analysed state, at any minute.
        if ensemble_arguments(args):
            raise ValueError("--da-obs-thin, --da-obs-deny, --da-obs-perturb, --da-background-members and --seed "
                             "make analysis ensembles; a noise-member batch starts every member from one analysis")
        da_options = dict(background=getattr(args, "da_background", None),
                          background_init=getattr(args, "da_background_init", None),
                          background_leads=_leads(getattr(args, "da_background_leads", None)),
                          half_width=getattr(args, "da_obs_half_width", None))
        amv = tuple(s.strip() for s in (getattr(args, "earth2_amv", None) or "").split(",") if s.strip())
        if analysis_ic(ic_source) is None and (any(v is not None for v in da_options.values()) or amv
                                               or getattr(args, "earth2_obs", None)):
            raise ValueError("--earth2-obs, --earth2-amv, --da-background* and --da-obs-half-width set the "
                             "analysis a noise-member batch starts from; name it with --earth2-ic-source "
                             f"{' or '.join(analysis_ic_names())}")
        from woof.earth2_members import fetch_member
        fetch_member(args, model=getattr(args, "model", None) or get_source_adapter(args.source).model_key,
                     cycle=(parse_cycle(args.cycle, cycle_source, ic_source=ic_source) if ic_source
                            else parse_cycle(args.cycle, cycle_source)), area=area,
                     ic_source=ic_source, ic_analysis=ic_analysis,
                     obs_source=getattr(args, "earth2_obs", None) or "nnja",
                     da_options=da_options, amv_direct=amv)
        return 0
    source = str(args.source)
    model = getattr(args, "model", None) or get_source_adapter(source).model_key
    # With no card in reach (CUDA hidden, or the local-device opt-out) the
    # door runs the CPU stage instead of refusing, so it can run outside a
    # card lease; the same command under a lease then generates from it.
    from woof.local_gpu import NO_LOCAL_GPU_ENV, no_local_gpu
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    hidden = visible is not None and visible.strip() in ("", "-1")
    prepare_only = bool(getattr(args, "prepare_only", False)) or hidden or no_local_gpu()
    cycle = (parse_cycle(args.cycle, cycle_source, ic_source=ic_source) if ic_source
             else parse_cycle(args.cycle, cycle_source))
    report = run_model(model=model, cycle=cycle, hours=int(args.hours), area=area,
                       out=Path(args.out), force=bool(args.force_refetch), member=getattr(args, "member", None),
                       forecast_start_hour=getattr(args, "forecast_start_hour", None) or 0,
                       cadence=getattr(args, "cadence", None), prepare_only=prepare_only,
                       reuse_fetch=getattr(args, "reuse_fetch", None),
                       **({"ic_source": ic_source} if ic_source else {}),
                       **({"ic_analysis": ic_analysis} if ic_analysis else {}),
                       **({"obs_source": args.earth2_obs} if getattr(args, "earth2_obs", None) else {}),
                       da_background=getattr(args, "da_background", None),
                       da_background_init=getattr(args, "da_background_init", None),
                       da_background_leads=_leads(getattr(args, "da_background_leads", None)),
                       da_obs_half_width=getattr(args, "da_obs_half_width", None),
                       **({"amv_direct": tuple(s.strip() for s in args.earth2_amv.split(",") if s.strip())}
                          if getattr(args, "earth2_amv", None) else {}),
                       **ensemble_arguments(args))
    if prepare_only:
        why = ("--prepare-only" if getattr(args, "prepare_only", False) else
               "CUDA devices are hidden" if hidden else f"{NO_LOCAL_GPU_ENV} is set")
        stages = ", ".join(f"{item['stage']} {item['seconds']:g} s" for item in report.get("stages", []))
        print(f"fetch: {source}: CPU stage done in {report['wall_seconds']:g} s with no GPU ({why}): {stages}. "
              f"Receipt {Path(args.out).resolve() / 'earth2-loader-preparation.json'}. "
              "No forecast was generated; run the same command with a card admitted to generate it "
              "from this staged state", flush=True)
    return 0


def ensemble_arguments(args) -> dict:
    """The analysis-ensemble words of ``woof fetch`` as :func:`run_model` keywords; only those given."""
    words = {}
    if getattr(args, "da_obs_thin", None) is not None:
        words["da_obs_thin"] = float(args.da_obs_thin)
    if getattr(args, "da_obs_deny", None):
        words["da_obs_deny"] = tuple(token.strip() for token in str(args.da_obs_deny).split(",") if token.strip())
    if getattr(args, "da_obs_perturb", None) is not None:
        words["da_obs_perturb"] = float(args.da_obs_perturb)
    if getattr(args, "da_background_members", False):
        words["da_background_members"] = True
    if getattr(args, "seed", None) is not None:
        words["seed"] = int(args.seed)
    if getattr(args, "da_inflate", None) is not None:
        words["da_inflate"] = float(args.da_inflate)
    return words


def prepare_launch(args):
    """Create one ordinary regional CONFIG for the chosen generated member."""
    import argparse
    import shutil
    import tomllib
    from woof import domain_wizard
    from woof.toml_document import emit_experiment_toml
    config = getattr(args, "config", None)
    if config is None:
        if not all(getattr(args, key, None) for key in ("source", "init", "center")):
            raise ValueError("generation needs --source, --init and --center, or CONFIG")
        model_id, _ = resolve_model(args.source)
        values = members_from_flag(getattr(args, "member", None))
        if len(values) != 1:
            raise ValueError("go launches one trajectory; generate a member list with fetch and use its member handoffs")
        identity = {key: getattr(args, key, None) for key in
                    ("source", "init", "center", "hours", "extent_km", "card", "member", "history_interval", "geog_root")}
        identity = {key: str(value) if isinstance(value, Path) else value
                    for key, value in identity.items()}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
        root = Path(getattr(args, "outdir", None) or "earth2-forecast").resolve() / "configurations" / key
        root.mkdir(parents=True, exist_ok=True)
        config = root / "forecast.toml"
        parser = argparse.ArgumentParser()
        domain_wizard.register_cli(parser.add_subparsers(dest="command"))
        argv = ["domain", "--point=" + args.center, "--source", "earth2-" + model_id,
                "--cycle", args.init, "--hours", str(args.hours), "--root-dx", "3",
                "--point-extent-km", str(args.extent_km), "--history-interval",
                str(getattr(args, "history_interval", None) or 3600),
                "--nz", "49", "--out", str(config)]
        for flag in ("card", "geog_root"):
            if getattr(args, flag, None):
                argv += ["--" + flag.replace("_", "-"), str(getattr(args, flag))]
        code = domain_wizard.domain_main(parser.parse_args(argv))
        if code:
            raise ValueError(f"domain creation exited {code}")
        args.source = args.init = args.center = None
    elif getattr(args, "source", None) or getattr(args, "init", None) or getattr(args, "center", None):
        raise ValueError("CONFIG already owns its source, cycle and domain; use --cycle to re-time it")
    elif getattr(args, "history_interval", None) is not None:
        raise ValueError("CONFIG owns its history interval; edit the configuration")
    config = Path(config)
    raw = tomllib.loads(config.read_text(encoding="utf-8"))
    forcing = raw.get("fetch", {})
    declared = forcing.get("source")
    if declared in ("earth2", "earth2studio"):
        key, _ = resolve_model(forcing.get("model"))
        forcing["source"] = "earth2-" + key
        forcing.pop("model", None)
        target = config.with_name(config.stem + ".generated.toml")
        target.write_text(emit_experiment_toml(raw), encoding="utf-8")
        namelist = config.with_name(config.stem + ".namelist.wps")
        if namelist.is_file():
            shutil.copyfile(namelist, target.with_name(target.stem + ".namelist.wps"))
        config = target
    elif forcing.get("model") and resolve_model(declared)[0] != resolve_model(forcing["model"])[0]:
        raise ValueError("CONFIG source and model select different model rows")
    if getattr(args, "member", None) is not None:
        members = members_from_flag(args.member)
        if len(members) != 1:
            raise ValueError("go requires one source member; use fetch for a GPU member batch")
        raw = tomllib.loads(config.read_text(encoding="utf-8"))
        raw["fetch"]["member"] = str(members[0])
        target = config.with_name(config.stem + f".member-{members[0]:04d}.toml")
        target.write_text(emit_experiment_toml(raw), encoding="utf-8")
        namelist = config.with_name(config.stem + ".namelist.wps")
        if namelist.is_file():
            shutil.copyfile(namelist, target.with_name(target.stem + ".namelist.wps"))
        config = target
    args.config = config


def validate_member(source, member):
    if isinstance(member, str) and member.startswith("n"):
        from woof.earth2_members import validate_member as validate_noise
        return [validate_noise(member)]
    members = members_from_flag(member)
    if source != "earth2":
        # The row the registry materialized from its own model table: a
        # family row whose table is not this module's packaged one was
        # refused as "choose a model row" (tests/test_ensemble_family_
        # sources.py).  Packaged rows carry the same dict either way.
        from woof.source_adapters import get_source_adapter
        adapter = get_source_adapter(source)
        if adapter.model_key is not None and adapter.model_row is not None:
            _, row = _admitted_model(adapter.model_key, adapter.model_row)
        else:
            _, row = resolve_model(source)
        if len(members) > 1 and not row.get("stochastic", row.get("ensemble", row.get("members", {}).get("kind") in ("native_noise", "native_ensemble", "perturbation"))):
            raise ValueError("the selected row declares no stochastic ensemble")
    return members


def verify_handoff(hints, handoff, *, out):
    """Bind generated-member provenance and actual bytes before preparation."""
    if isinstance(hints.get("member"), str) and hints["member"].startswith("n"):
        from woof.earth2_members import verify_handoff as verify_noise
        return verify_noise(hints, handoff, out=out)
    from concurrent.futures import ThreadPoolExecutor
    from woof.fetch import cycle_text, parse_cycle, source_takes_minute_cycle
    from woof.member_grammar import MemberIdentityRefusal
    from woof.source_adapters import get_source_adapter
    source = get_source_adapter(hints["source"]).source_id
    member, = members_from_flag(hints.get("member"))
    if handoff.get("source") != source or handoff.get("member") != str(member):
        raise MemberIdentityRefusal("Generated source/member differs from the selected handoff")
    # [fetch].earth2_ic_source names an Earth-2 analysis IC: the cycle may then
    # carry the minute the analysis (and so the forecast) was made at.
    ic_source = hints.get("earth2_ic_source")
    cycle = parse_cycle(hints["cycle"], source, ic_source=ic_source)
    if parse_cycle(handoff["cycle"], source, ic_source=ic_source) != cycle:
        raise MemberIdentityRefusal("Generated forcing cycle differs from the selected cycle")
    arguments = list(handoff["argv"])
    if arguments.count("--input-list") != 1:
        raise MemberIdentityRefusal("Generated forcing needs exactly one bound input-list")
    listing = Path(arguments[arguments.index("--input-list") + 1]).resolve(strict=True)
    fetched = json.loads((listing.parent / RECEIPT).read_text())
    if (fetched["source"] != source or
            parse_cycle(cycle_text(datetime.fromisoformat(str(fetched["cycle"]))), source, ic_source=ic_source)
            != cycle):
        raise MemberIdentityRefusal("Generated receipt source/cycle differs from the request")
    # The receipt's ic_analysis block is what the forecast actually started from.
    made_from = (fetched.get("ic_analysis") or {}).get("source")
    if cycle.minute and made_from is None and not source_takes_minute_cycle(source):
        raise MemberIdentityRefusal("Generated forecast at a minute names no Earth-2 analysis IC (ic_analysis) "
                                    "in its receipt; only a forecast started from one runs off the hour")
    if analysis_ic(ic_source) is not None and made_from != resolve_ic_source(ic_source):
        raise MemberIdentityRefusal(f"Generated forecast started from {made_from or 'its hourly analysis'}, "
                                    f"not [fetch].earth2_ic_source = {ic_source}")
    expected = [item for item in fetched["runner"]["files"]
                if item["member"] == member and item["lead_hours"] >= fetched["forecast_start_hour"]]
    paths = [str(Path(line).resolve(strict=True)) for line in listing.read_text().splitlines() if line.strip()]
    if not paths or paths != [str(Path(item["path"]).resolve()) for item in expected] or len(set(paths)) != len(paths):
        raise MemberIdentityRefusal("Generated input-list differs from the member's recorded trajectory")
    def check(item):
        with Path(item["path"]).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise MemberIdentityRefusal("Generated forcing hash differs: " + item["path"])
        return {"path": item["path"], "sha256": digest, "member": member,
                "lead_hours": item["lead_hours"]}
    # HDF5 metadata is inspected serially because its C library is not thread
    # safe; the full-file reads and hashes use independent thread workers.
    from netCDF4 import Dataset
    for item in expected:
        with _HDF5_LOCK, Dataset(item["path"]) as frame:
            if (int(frame.getncattr("earth2_member")) != member or
                    int(frame.getncattr("earth2_generation_seed")) != item.get("seed", fetched["runner"]["seed"])):
                raise MemberIdentityRefusal("Generated frame's member attribute differs: " + item["path"])
    from woof.hex.cpu_budget import affinity_cpus
    workers = affinity_cpus()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        files = list(pool.map(check, expected))
    receipt = {"schema": "arwen.forcing-member.v1", "source": source, "member": str(member),
               "cycle": handoff["cycle"], "model_table_sha256": fetched["model_table_sha256"],
               "weights": fetched["runner"]["weights"], "seed": expected[0].get("seed", fetched["runner"]["seed"]),
               "files": files}
    encoded = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(encoded.encode()).hexdigest()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"member-inputs-{key}.txt"
    text = "".join(path + "\n" for path in paths)
    try:
        with target.open("x") as stream:
            stream.write(text)
    except FileExistsError:
        if target.read_text() != text:
            raise MemberIdentityRefusal("Verified generated-member input-list is corrupt")
    receipt["input_list"] = str(target.resolve())
    (out / f"member-verification-{key}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
