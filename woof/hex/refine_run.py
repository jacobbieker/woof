"""``woof hex amr``: a scripted in-run refinement by segment restart (hex AMR C4).

The run is a chain of forecast segments, one per mesh epoch.  At an adapt time the running segment stops at a history
frame and seals its state (:mod:`woof.hex.moving_control`, the moving run's own stop), and the next segment resumes on
the next epoch through the exact-carry remap (:mod:`woof.hex.refine_transfer`).  A case with a
``schedule`` names its adapts and their times, so every epoch is prepared before the first step.  A case with
``amr.when`` and ``amr.patch`` instead decides them from the run's own looks (:mod:`woof.hex.refine_live`).

The case (JSON)::

    {"start_time": "2025-05-19_12:00:00", "init_source": "gfs", "dt_seconds": 90, "n_levels": 55,
     "vertical_spec": "L55.txt", "physics_args": [],
     "amr": {"base": {"background_km": 120}, "dx_min_km": 60, "dx_max_km": 240, "transition_cells": 32,
             "velocity_remap": "cell"},
     "schedule": [{"hours": 1, "add": {"id": "r1", "kind": "refine", "centre_lat": 35, "centre_lon": -98,
                                       "dx_km": 60, "size_km": 7200}},
                  {"hours": 3, "remove": "r1"}]}

``dt_seconds`` is the step of a ``dx_min`` cell and holds for the whole run.  The run folder gets one
``segment-NNN`` per epoch (the moving run's layout), ``amr-schedule.jsonl`` (one ``woof.hex.amr_schedule/1`` row per
adapt) and ``amr-run.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Mapping

from . import refine_prepare as rp
from . import refine_schedule as rs
from .fullstep_lts_admission import BOUNDARY_NOISE, interface_damping_mode
from .refine_amr import AMR_REFUSE_CELLS, AMR_WARN_CELLS, AmrRefusal, check_epoch, run_refusal

SCHEMA = "gpuwm-hex.amr-run/v1"
AMR_KEYS = frozenset({"base", "dx_min_km", "dx_max_km", "transition_cells", "velocity_remap"})
#: The extra keys of a case the run's own looks decide (``amr.when``, no ``schedule``): the ``[hex_amr]`` policy keys.
LIVE_KEYS = frozenset({"adapt_lead_s", "max_cells", "max_patches", "near_miss_margin", "release_fraction",
                       "release_sustain_looks", "min_dwell_s", "cooldown_s", "margin_km", "follow", "follow_km", "priority",
                       "cadence_s", "sustain_looks", "earliest", "latest", "patch", "area", "when"})
ADAPT_KEYS = frozenset({"hours", "add", "remove"})


def load_case(path: str | Path) -> dict[str, Any]:
    """Read and check an AMR case; every refusal names the key."""

    path = Path(path).expanduser().absolute()
    try:
        case = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise AmrRefusal(f"case file {path} does not exist") from None
    except ValueError as error:
        raise AmrRefusal(f"case file {path} is not JSON: {error}") from None
    missing = [k for k in ("start_time", "dt_seconds", "n_levels", "vertical_spec", "amr") if k not in case]
    live = isinstance(case.get("amr"), Mapping) and "when" in case["amr"]
    if not live and "schedule" not in case:
        missing.append("schedule (or amr.when, for a run that decides its own adapts)")
    if live and "schedule" in case:
        raise AmrRefusal(f"case file {path}: schedule and amr.when exclude each other: a run replays adapts or decides them")
    if missing:
        raise AmrRefusal(f"case file {path} lacks {', '.join(missing)}")
    amr = dict(case["amr"])
    keys = AMR_KEYS | LIVE_KEYS if live else AMR_KEYS
    unknown = sorted(set(amr) - keys)
    if unknown or "base" not in amr or "dx_min_km" not in amr:
        raise AmrRefusal(f"case file {path}: amr takes {sorted(keys)} and needs base and dx_min_km"
                         + (f"; it does not take {unknown}" if unknown else ""))
    amr["dx_min_km"] = float(amr["dx_min_km"])
    if "background_km" not in amr["base"]:
        raise AmrRefusal(f"case file {path}: amr.base is a mesh spec and needs background_km")
    amr["dx_max_km"] = None if amr.get("dx_max_km") is None else float(amr["dx_max_km"])
    amr["transition_cells"] = int(amr.get("transition_cells") or AMR_WARN_CELLS)
    if amr["transition_cells"] < AMR_REFUSE_CELLS:
        raise AmrRefusal(f"case file {path}: amr.transition_cells {amr['transition_cells']} is under {AMR_REFUSE_CELLS}")
    from .refine_transfer import VELOCITIES

    amr["velocity_remap"] = amr.get("velocity_remap") or "cell"
    if amr["velocity_remap"] not in VELOCITIES:
        raise AmrRefusal(f"case file {path}: amr.velocity_remap must be one of {list(VELOCITIES)}")
    if live:
        from .refine_live import resolve_policy

        amr["policy"] = resolve_policy(amr, case)
    else:
        _check_schedule(case["schedule"], path)
    _refuse_arguments(case.get("physics_args") or [], f"case file {path}")
    return dict(case, amr=amr, _path=str(path))


def _refuse_arguments(args, label: str) -> None:
    """:func:`woof.hex.refine_amr.run_refusal` for the forecast options of the case or of ``--forecast-arg``."""

    from .nest_triggers import names_nest_triggers

    args = [str(a) for a in args]
    why = run_refusal(local_timestep=any(a.split("=", 1)[0] == "--local-timestep" for a in args))
    if why is None and names_nest_triggers(args):
        why = ("--nest-triggers arms the look of one forecast, which ends with its mesh: give the [hex_nests] table to the "
               "run, woof hex amr run --nest-triggers FILE")
    if why is not None:
        raise AmrRefusal(f"{label}: {why}")


def _option(args, name: str, shortest: str, default: str) -> str:
    """The value the forecast options give ``name``: the last one, in either form (argparse takes a shortened flag)."""

    args, value = [str(a) for a in args], default
    for flag, following in zip(args, [*args[1:], None]):
        if flag.startswith(shortest) and name.startswith(flag.split("=", 1)[0]):
            value = flag.split("=", 1)[1] if "=" in flag else following
    return value


def _physics_mode(args) -> str:
    return _option(args, "--physics-mode", "--physics-m", "correct")


def _adaptive(args) -> bool:
    """Whether the forecast options ask for the adaptive time step."""

    return _option(args, "--adaptive-timestep", "--adaptive-ti", "off") != "off"


def _check_adaptive(case: Mapping[str, Any], args, frame: float) -> None:
    """What the adaptive clock needs of the case: its nominal step, and frames on whole numbers of it."""

    from .mpasphys.forecast_v842 import namelist_option

    step, namelist = float(case["dt_seconds"]), _option(args, "--physics-namelist", "--physics-n", "")
    if namelist:
        named = namelist_option(Path(namelist).read_text(), "nhyd_model", "config_dt")
        if named is not None and float(named) != step:
            raise AmrRefusal(f"--adaptive-timestep: the case's dt_seconds {step:g} and the namelist's config_dt {named} name "
                             "two steps for one run")
    if abs(frame / step - round(frame / step)) > 1e-9:
        raise AmrRefusal(f"--adaptive-timestep: a {frame / 60:g} min history frame is not a whole number of the case's "
                         f"dt_seconds {step:g}")


def _check_schedule(schedule: Any, path: Path) -> None:
    live: set[str] = set()
    last = 0.0
    if not isinstance(schedule, list) or not schedule:
        raise AmrRefusal(f"case file {path}: schedule is a list of adapts, at least one")
    for i, row in enumerate(schedule):
        label = f"case file {path}: schedule[{i}]"
        if not isinstance(row, Mapping) or set(row) - ADAPT_KEYS or "hours" not in row or ("add" in row) == ("remove" in row):
            raise AmrRefusal(f"{label} takes hours and either add (a patch) or remove (a patch id)")
        if isinstance(row["hours"], bool) or not isinstance(row["hours"], (int, float)):
            raise AmrRefusal(f"{label} hours must be a number, got {row['hours']!r}")
        if "add" in row and not (isinstance(row["add"], Mapping) and all(
                isinstance(row["add"].get(k), (int, float)) for k in ("centre_lat", "centre_lon", "size_km"))):
            raise AmrRefusal(f"{label} add needs a patch with an id, centre_lat, centre_lon and size_km")
        if not float(row["hours"]) > last:
            raise AmrRefusal(f"{label} is at {row['hours']} h; adapts come after the start and in order")
        last = float(row["hours"])
        if "add" in row:
            name = row["add"].get("id")
            if not name or name in live:
                raise AmrRefusal(f"{label} adds a patch with {'an id already live' if name else 'no id'}")
            live.add(name)
        elif row["remove"] not in live:
            raise AmrRefusal(f"{label} removes {row['remove']!r}, which is not live then")
        else:
            live.remove(row["remove"])


def member_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """The moving-family case the member preparation and the segment command read: the same run, no storm."""

    base, amr = case["amr"]["base"], case["amr"]
    if "schedule" in case:
        first = next(row["add"] for row in case["schedule"] if "add" in row)
    else:   # nothing is placed yet; the member preparation only wants a point
        first = dict(centre_lat=0.0, centre_lon=0.0, size_km=amr["policy"]["patch"]["size_km"])
    out = {k: v for k, v in case.items() if k not in ("amr", "schedule") and not k.startswith("_")}
    # a relative vertical spec is found beside the AMR case, not beside the member case written into the run
    spec = Path(case["_path"]).parent / str(case["vertical_spec"])
    if spec.is_file():
        out["vertical_spec"] = str(spec)
    out["storm"] = {"initial_center_deg": [float(first["centre_lat"]), float(first["centre_lon"])]}
    out["mesh"] = {"background_km": float(base["background_km"]), "fine_km": amr["dx_min_km"],
                   "fine_radius_km": 0.5 * float(first["size_km"]), "fine_transition_km": 0.0, "rings": []}
    return out


def _write(path: Path, value: Any) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, default=str) + "\n")
    partial.replace(path)


def prepared_identity(case: Mapping[str, Any], casedir: Path) -> str:
    """sha256 of what the prepared epochs depend on: the case but for the adapt times, its vertical spec and stage."""

    from .moving_case import MovingCaseError, resolve_vertical_spec
    from .moving_members import STAGE_FILE

    try:
        # the file prepare_member reads: beside the member case or above it, or a packaged one
        vertical = Path(resolve_vertical_spec(dict(member_case(case), _path=str(Path(casedir) / "member-case.json"))))
    except MovingCaseError:
        vertical = Path(case["vertical_spec"])
    files = [vertical, Path(casedir) / STAGE_FILE]
    return rs.config_hash(dict(
        case={k: v for k, v in case.items() if k != "schedule" and not k.startswith("_")},
        schedule=[{k: v for k, v in row.items() if k != "hours"} for row in case.get("schedule") or []],
        files=[rp._sha256(f) if f.is_file() else None for f in files]))


def prepare_epoch(case: Mapping[str, Any], casedir: Path, folder: Path, index: int, old: Mapping[str, Any] | None,
                  live: list[dict[str, Any]], steps=(), *, geog: Path | None = None,
                  threads: int | None = None, tile_workers: int | None = None, log=print
                  ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One epoch's grid, static, init, mesh row and operator from ``old``, in ``folder``; and its live patches.

    ``steps``: the ``{"add": patch}`` / ``{"remove": id}`` changes that turn ``old``'s mesh into this one, made one
    after another by the generator and crossed by the state in one remap.  None: the base mesh.
    ``casedir`` holds the staged analysis and the member case.
    """

    from .moving_members import _sha256, _tool_env, prepare_member

    amr, name, began = case["amr"], f"epoch-{index:03d}", time.monotonic()
    env = _tool_env(threads, tile_workers)
    request = dict(base=amr["base"], dx_min_km=amr["dx_min_km"], dx_max_km=amr["dx_max_km"],
                   transition_cells=amr["transition_cells"])
    grid, static = folder / f"{name}.grid.nc", folder / f"{name}.static.nc"

    def geography(epoch, source, out: Path) -> None:
        rp.epoch_static(epoch, out, dx_min_km=amr["dx_min_km"], old=source, receipt=out.with_name(out.name[:-10] + "-static.json"),
                        geog=geog, env=env, extra=["--preserve-lake-mask"] if case.get("preserve_lake_mask") else [])
        _check_static(out, amr)
        epoch["static"] = out

    if old is None:
        epoch = rp.base_epoch(amr["base"], folder / name, dx_min_km=amr["dx_min_km"], env=env)
        geography(epoch, None, static)
    source = old
    for k, step in enumerate(steps):
        last = k == len(steps) - 1
        epoch = rp.patch_epoch(source, folder / (name if last else f"{name}-step{k}"), before=source.get("replaced"),
                               env=env, live=live, change=step, **request)
        live = live + [step["add"]] if "add" in step else [p for p in live if p["id"] != step["remove"]]
        geography(epoch, source, static if last else folder / f"{name}-step{k}.static.nc")
        epoch["replaced"] = dict(grid=source["grid"])   # dropping this step's patch returns that mesh word for word
        if k:
            epoch["record"] = dict(epoch["record"], epoch_before=source["record"]["epoch_before"])
        source = epoch
    # prepare_member keeps an init it finds; the one here may be of another mesh or analysis
    for stale in (grid, folder / f"{name}.init.nc", folder / f"{name}-init.json"):
        stale.unlink(missing_ok=True)
    os.link(epoch["grid"], grid)
    (folder / f"{name}.spec.json").write_text(json.dumps(amr["base"], indent=2) + "\n")
    _write(folder / f"{name}-mesh.json", dict(emitted=dict(path=str(grid), sha256=_sha256(grid),
                                                           n_cells=epoch["n_cells"]), epoch=index))
    lat, lon = member_case(case)["storm"]["initial_center_deg"]
    epoch["member"] = prepare_member(casedir / "member-case.json", folder, name, lat, lon, casedir=casedir, geog=geog,
                                     threads=threads, tile_workers=tile_workers, log=log)
    epoch["init"] = epoch["member"]["init"]
    if old is not None:
        epoch["operator"] = folder / f"{name}.operator.npz"
        epoch["operator_receipt"] = rp.epoch_operator(old, epoch, epoch["operator"], velocity=amr["velocity_remap"])
    epoch["name"], epoch["prepare_seconds"] = name, round(time.monotonic() - began, 1)
    log(f"amr: {name} ready, {epoch['n_cells']} cells, {epoch['prepare_seconds']} s")
    return epoch, live


def prepare(case: Mapping[str, Any], casedir: Path, *, geog: Path | None = None, threads: int | None = None,
            tile_workers: int | None = None, log=print) -> list[dict[str, Any]]:
    """Every epoch of a scripted case: grid, static, init, mesh row and the operator from the epoch before it.

    Of a case the policy decides, the base epoch: the run prepares the others as it decides them."""

    casedir = Path(casedir).expanduser().absolute()
    casedir.mkdir(parents=True, exist_ok=True)
    # A preparation that stops half way must not leave a listing over a mix of old and new epochs.
    (casedir / "epochs.json").unlink(missing_ok=True)
    _write(casedir / "member-case.json", member_case(case))
    epochs: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []
    for index in range(len(case.get("schedule") or []) + 1):
        steps = [{k: v for k, v in case["schedule"][index - 1].items() if k in ("add", "remove")}] if index else []
        epoch, live = prepare_epoch(case, casedir, casedir, index, epochs[-1] if index else None, live, steps,
                                    geog=geog, threads=threads, tile_workers=tile_workers, log=log)
        epochs.append(epoch)
    _write(casedir / "epochs.json", dict(schema=SCHEMA, prepared=prepared_identity(case, casedir), epochs=epochs,
                                         tools=dict(geog=geog, threads=threads, tile_workers=tile_workers)))
    return epochs


def _check_static(static: Path, amr: Mapping[str, Any]) -> None:
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(static) as ds:
        arrays = {name: ds.variables[name][...] for name in ("nominalMinDc", "meshDensity")}
    check_epoch(arrays, 1000.0 * amr["dx_min_km"], None if amr["dx_max_km"] is None else 1000.0 * amr["dx_max_km"])


def segment_env(member: Mapping[str, Any], control: Path, boundary: Path, *, seal: Path | None, operator: Path | None,
                source_grid: Path | None, device: str | None) -> dict[str, str]:
    """The run-state switches of one segment (the moving controller's, :meth:`woof.hex.moving_run.Controller.segment_env`)."""

    from .moving_run import RUN_STATE_VARIABLES, visible_devices_for

    env = {k: v for k, v in os.environ.items() if k not in RUN_STATE_VARIABLES}
    env.update(WOOF_HEX_MOVING_SHOCK="1", GPUWM_WRF_EXACT="0", WOOF_HEX_MESH_ROWS=str(member["mesh_rows"]),
               WOOF_HEX_MOVING_CHECKPOINT_OUT=str(boundary), WOOF_HEX_MOVING_CONTROL=str(control),
               WOOF_HEX_MOVING_HEIGHT_REMAP="absolute", WOOF_HEX_MOVING_BALANCE="1")
    if device is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible_devices_for(device)
    if seal is not None:
        env["WOOF_HEX_MOVING_CHECKPOINT_IN"] = str(seal)
    if operator is not None:
        env.update(WOOF_HEX_MOVING_OPERATOR=str(operator), WOOF_HEX_MOVING_SOURCE_GRID=str(source_grid))
    return env


def reference_spacing(epochs) -> float:
    """The shortest cell spacing of any epoch (metres): rate 1 of the whole run's class ladder."""

    from netCDF4 import Dataset

    from .fullstep_lts_admission import EARTH_RADIUS_M
    from .netcdf_lock import NETCDF

    shortest = []
    for epoch in epochs:
        with NETCDF, Dataset(epoch["grid"]) as ds:
            # a unit-sphere file as fullstep_lts_admission.metric_lengths reads it
            shortest.append(float(ds["dcEdge"][...].min()) * (EARTH_RADIUS_M if ds["dcEdge"][...].max() < 10.0 else 1.0))
    return min(shortest)


class _Segments:
    """Builds the launch of one segment: its folder, stop request, command and environment."""

    def __init__(self, case, casedir: Path, out: Path, *, end: float, history_minutes: float, device, forecast_args,
                 resident: bool, seal_seconds: float, reference: float) -> None:
        from .moving_case import load_case as load_member_case

        self.case, self.out, self.end, self.history_minutes = case, out, end, history_minutes
        self.device, self.forecast_args, self.resident = device, forecast_args, resident
        self.seal_seconds, self.reference = seal_seconds, reference
        self.adaptive = _adaptive([*(case.get("physics_args") or []), *forecast_args])
        self.member = load_member_case(casedir / "member-case.json")
        self.source = json.loads((casedir / "stage.json").read_text())["source"] if (casedir / "stage.json").is_file() \
            else case.get("init_source") or "gfs"

    def launch(self, number: int, index: int, epochs, begin: float, until: float, *, carrier: Path | None,
               adapting: bool, source: str | None) -> dict[str, Any]:
        """Segment ``number`` on ``epochs[index]``; ``adapting``: it starts by crossing from ``epochs[index - 1]``."""

        from .moving_control import RESIDENT_ENV
        from .moving_run import segment_command

        epoch, seg = epochs[index], self.out / f"segment-{number:03d}"
        control, boundary = seg / "control", seg / "boundary.pkl"
        # the segment is planned to the run's end and stopped at the adapt, as a moving segment is
        stop = dict(stop_at_seconds=until, reason="epoch change" if until < self.end else "run end")
        if until < self.end:
            stop["target"] = epochs[index + 1]["name"]   # a resident process hands its state to this epoch in memory
        # Inside an epoch the forecast's own checkpoint: it holds every rate class's words and their interface, which
        # a segment's end state does not (that one is remapped, and the classes begin again).
        resuming = carrier is not None and not adapting
        every = self.seal_seconds
        seals = [k * every for k in range(1, int(self.end / every) + 1)] if every else []
        seals = ",".join(repr(t / 3600.0) for t in seals if begin < t < self.end)
        extra = [*self.forecast_args, *(["--checkpoint-hours", seals] if seals else []),
                 *(["--restart-from", str(carrier)] if resuming else [])]
        # --hours counts from a checkpoint run's first start, and from the segment's otherwise
        command = segment_command(self.member, epoch["member"], seg, (self.end if resuming else self.end - begin) / 3600.0,
                                  self.history_minutes, None, init_source=f"{self.source} analysis; amr {epoch['name']}",
                                  extra=extra, source_id=self.source, lts=not self.adaptive)
        env = segment_env(epoch["member"], control, boundary, seal=carrier if adapting else None, device=self.device,
                          operator=epoch.get("operator") if adapting else None,
                          source_grid=epochs[index - 1]["grid"] if adapting else None)
        if self.adaptive:
            del env["WOOF_HEX_MOVING_SHOCK"]   # a series of tendencies over one fixed step
        else:
            env["WOOF_HEX_LTS_REFERENCE_SPACING_M"] = repr(self.reference)
        # the schedule's epoch hash (of the mesh, not of its file): a released patch returns the base epoch's
        env["WOOF_HEX_MESH_EPOCH"] = epoch["record"]["epoch_after"] if index else _base_hash(epochs)
        if self.resident:
            env[RESIDENT_ENV] = "1"
        return dict(index=number, epoch_index=index, adapting=adapting, source=source, epoch=epoch["name"],
                    n_cells=epoch["n_cells"], path=str(seg), begin_seconds=begin, end_seconds=until,
                    command=[str(c) for c in command], env=env, boundary=boundary, stop=stop)


def _base_hash(epochs) -> str:
    return epochs[1]["record"]["epoch_before"] if len(epochs) > 1 else epochs[0]["epoch_hash"]


class _Script:
    """The segments of a scripted case, all known before the first one starts.

    ``resumed``: where an interrupted run goes on (:func:`_resume_point`)."""

    def __init__(self, segments: _Segments, epochs, stops, resumed: Mapping[str, Any] | None = None) -> None:
        at = resumed or dict(epoch=0, segment=0, seconds=0.0, carrier=None, adapting=False, source=None)
        begin, carrier, adapting, source, self.rows = at["seconds"], at["carrier"], at["adapting"], at["source"], []
        for number, index in enumerate(range(at["epoch"], len(epochs)), at["segment"]):
            until = stops[index] if index < len(stops) else segments.end
            row = segments.launch(number, index, epochs, begin, until, carrier=carrier, adapting=adapting, source=source)
            self.rows.append(row)
            begin, carrier, adapting, source = until, row["boundary"], True, row["path"]

    def first(self):
        return self.rows[0]

    def following(self, launch):
        """The segment that follows ``launch``; None if the run ends with it or, in a live run, none is known yet."""

        place = self.rows.index(launch) + 1
        return self.rows[place] if place < len(self.rows) else None

    advance = following   # called once ``launch`` has ended

    def poll(self, launch) -> None:
        """Called at every poll of the running segment."""

    def decision(self, launch) -> dict[str, Any]:
        """What the adapt row of ``launch`` says beyond the generator's record."""

        return {}

    def close(self) -> None:
        pass


def _carriers(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The run's states on disk, newest first: each segment's end state and its checkpoints, if sealed whole.

    A checkpoint's receipt gains its ``checkpoint`` block last; ``--restart-from`` refuses one without it."""

    rows = []
    for segment in record["segments"]:
        folder = Path(segment["path"])
        for path in (folder / "boundary.pkl", *(folder / "fc").glob("checkpoint.*.pkl")):
            receipt = path.with_suffix(".pkl.json")
            if not path.is_file() or not receipt.is_file():
                continue   # a resident hand-off (a receipt only), or a seal that was cut short
            try:
                sealed = json.loads(receipt.read_text())
            except (OSError, ValueError):
                continue
            if path.name != "boundary.pkl" and "checkpoint" not in sealed:
                continue
            if sealed.get("bytes") not in (None, path.stat().st_size):
                continue
            seconds = float(sealed["time_seconds"])
            if seconds <= segment.get("superseded_after_seconds", math.inf):
                rows.append(dict(path=path, seconds=seconds, epoch=segment["epoch"], segment=segment["path"]))
    return sorted(rows, key=lambda row: (row["seconds"], row["path"].name == "boundary.pkl"), reverse=True)


def _resume_point(record: Mapping[str, Any], segments: int, epochs, stops, end: float) -> dict[str, Any]:
    """The newest carrier on disk of an interrupted run, and the epoch the forecast goes on with from it.

    ``segments``: how many segment folders the run made."""

    held = _carriers(record)
    if not held:
        raise AmrRefusal("no state of this run is on disk: a forecast process holds it in memory unless "
                         "--seal-every-hours (or --no-resident) writes it. Start the run again in a new --out")
    row, seconds = held[0], held[0]["seconds"]
    epoch = [e["name"] for e in epochs].index(row["epoch"])
    if record["stops"][:epoch] != stops[:epoch] or (epoch < len(stops) and stops[epoch] < seconds):
        raise AmrRefusal(f"the run's adapts before {seconds / 3600:g} h are already made: their times cannot change")
    if seconds >= end:
        raise AmrRefusal(f"the run already reached {seconds / 3600:g} h")
    adapting = epoch < len(stops) and stops[epoch] == seconds
    return dict(epoch=epoch + adapting, segment=segments, seconds=seconds, carrier=row["path"], adapting=adapting,
                source=row["segment"])


def _refuse_live_forecast(record: Mapping[str, Any], out: Path) -> None:
    """A forecast outlives a killed controller: refuse to start a second one on its files."""

    groups = {str(segment.get("process_group")) for segment in record["segments"]}
    try:
        table = subprocess.run(["ps", "-A", "-ww", "-o", "pgid=,stat=,command="], capture_output=True, text=True,
                               check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return
    for line in table.splitlines():
        group, state, command = (line.split(None, 2) + ["", "", ""])[:3]
        if group in groups and not state.startswith("Z") and str(out) in command:
            raise AmrRefusal(f"process group {group} still runs this run's forecast: stop it (kill -TERM -{group}), "
                             "then resume")


def _rewind(record: dict[str, Any], schedule: Path, at: Mapping[str, Any]) -> None:
    """Forget what the interrupted run did after the carrier: those frames and adapts are made again."""

    for segment in record["segments"]:
        if segment["end_seconds"] > at["seconds"]:
            segment["superseded_after_seconds"] = min(at["seconds"], segment.get("superseded_after_seconds", math.inf))
    made = at["epoch"] - at["adapting"]
    rows = schedule.read_text().splitlines() if schedule.is_file() else []
    for segment in record["segments"]:
        # a change the forecast made after the controller was killed has its hashes, but no row yet
        change = segment.get("change")
        hashes = _epoch_change(Path(segment["path"])) if change and change["adapt_index"] == len(rows) else None
        if hashes is not None:
            rows.append(rs.dumps(dict(change, **hashes)))
    if len(rows) < made:
        raise AmrRefusal(f"{schedule} holds {len(rows)} adapts where the state on disk has been through {made}")
    partial = schedule.with_suffix(".partial")
    partial.write_text("".join(row + "\n" for row in rows[:made]))
    os.replace(partial, schedule)


def _prune_seals(record: Mapping[str, Any]) -> None:
    """Keep the two newest states of the run; delete older checkpoints (never a segment's ``boundary.pkl``)."""

    for row in _carriers(record)[2:]:
        path = row["path"]
        if path.name.startswith("checkpoint."):
            path.with_suffix(".pkl.json").unlink()   # first: without it the rest is no longer a state
            path.unlink()
            shutil.rmtree(path.with_name(path.name + ".lts"), ignore_errors=True)


def _open(launch: Mapping[str, Any]) -> None:
    """Make a segment's folder and leave its stop request there."""

    from ..proc_identity import identify
    from .moving_control import AWAIT_NAME

    control = Path(launch["path"]) / "control"
    control.mkdir(parents=True)
    _write(control / "stop-request.json", launch["stop"])
    if "hold" in launch:
        _write(control / AWAIT_NAME, dict(launch["hold"], controller=identify(os.getpid())))


def _name_next(running: Mapping[str, Any], following: Mapping[str, Any]) -> None:
    """Give the running forecast process its next epoch (:mod:`woof.hex.mpasphys.moving_resident_v842`)."""

    from .moving_control import RESIDENT_NEXT, RESIDENT_SEGMENT_VARIABLES, RESIDENT_SPEC_SCHEMA

    _open(following)
    _write(Path(running["path"]) / "control" / RESIDENT_NEXT, dict(
        schema=RESIDENT_SPEC_SCHEMA, member=following["epoch"], index=following["index"], segment=following["path"],
        argv=following["command"][3:], begin_seconds=following["begin_seconds"],
        env={k: following["env"][k] for k in RESIDENT_SEGMENT_VARIABLES if k in following["env"]}))


def _await(proc, running: Mapping[str, Any], following, poll_seconds: float, look):
    """Wait for a segment to end, calling ``look`` at every poll and naming ``following()`` once it is known.

    Returns ``(exit code, the process if it goes on with the following segment)``."""

    from .moving_control import RESIDENT_CLOSED, RESIDENT_READY

    seg, named = Path(running["path"]), False
    while True:
        ended = proc.poll()
        look()
        if not named and (seg / "control" / RESIDENT_READY).is_file():
            if (row := following()) is not None:
                _name_next(running, row)
                named = True
        if (seg / RESIDENT_CLOSED).is_file():
            return 0, proc   # even if it has exited since: that exit is the following segment's
        if ended is not None:
            return ended, None
        time.sleep(poll_seconds)


def _macro_seconds(segment: Path, dt: float) -> float:
    """The macro step a finished segment ran: its admitted top rate (one class, no LTS receipt: 1) times ``dt``."""

    receipt = segment / "fc" / "mpas-lts-receipt.json"
    top = max(json.loads(receipt.read_text())["rates"]) if receipt.is_file() else 1
    return dt * top


def _epoch_change(segment: Path) -> dict[str, str] | None:
    """The state's hashes before and after the epoch change that began ``segment``; None until it is made."""

    from .moving_control import PROGRESS_NAME

    progress = segment / "control" / PROGRESS_NAME
    lines = progress.read_text().split("\n")[:-1] if progress.is_file() else []   # a line without its end is being written
    return next((row["epoch_change"] for row in map(json.loads, lines) if "epoch_change" in row), None)


def _stop_on_sigterm() -> None:
    """SIGTERM, or the terminal closing (SIGHUP, unless ``nohup`` ignores it), ends the run through its ``finally``,
    which stops the forecast (its own session, so no signal of the terminal or a scheduler reaches it)."""

    hangup = getattr(signal, "SIGHUP", None)   # POSIX

    def stop(number, frame):
        for each in filter(None, (signal.SIGTERM, hangup)):   # a second one must not cut the forecast's own stop short
            signal.signal(each, signal.SIG_IGN)
        sys.exit(128 + number)

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, stop)
        if hangup is not None and signal.getsignal(hangup) == signal.SIG_DFL:
            signal.signal(hangup, stop)


def run(case: Mapping[str, Any], casedir: Path, out: Path, *, hours: float, history_minutes: float = 60.0,
        device: str | None = None, forecast_args=(), resident: bool = True, seal_hours: float = 0.0, resume: bool = False,
        nest_triggers: Path | None = None, poll_seconds: float = 0.5, log=print) -> dict[str, Any]:
    """Integrate the prepared epochs one after another; returns the run record (``amr-run.json``).

    ``resident``: one forecast process runs every epoch it can.  It prepares the next epoch beside the running one
    and hands the state over in memory; a route without that hand-off seals to a file and the next epoch starts its
    own process.

    ``seal_hours``: write the state to disk at this interval, so ``resume`` can continue the run after a crash.

    ``nest_triggers``: a ``[hex_nests]`` table; its firings are written to ``out`` for ``woof hex add-nest --watch``.
    """

    import woof

    from .moving_run import carrier_sealed, door_refusal, route_refusal, start_child, stop_process_tree

    casedir, out = Path(casedir).expanduser().absolute(), Path(out).expanduser().absolute()
    listing = casedir / "epochs.json"
    if not listing.is_file():
        raise AmrRefusal(f"{listing} does not exist: prepare the case first (woof hex amr prepare)")
    listed = json.loads(listing.read_text())
    if listed["prepared"] != prepared_identity(case, casedir):
        raise AmrRefusal(f"{listing} was prepared from another case, vertical spec or staged analysis (the adapt times "
                         "alone may change): prepare it again")
    epochs = listed["epochs"]
    _refuse_arguments(forecast_args, "--forecast-arg")
    if not float(history_minutes) > 0:
        raise AmrRefusal(f"--history-every-minutes must be positive, got {history_minutes!r}")
    end = float(hours) * 3600.0
    live = "schedule" not in case
    stops = [float(row["hours"]) * 3600.0 for row in case.get("schedule") or []]
    frame = 60.0 * float(history_minutes)
    options = [*(case.get("physics_args") or []), *forecast_args]
    if _adaptive(options):
        _check_adaptive(case, options, frame)
    for i, t in enumerate(stops):
        if abs(t / frame - round(t / frame)) > 1e-9:
            raise AmrRefusal(f"schedule[{i}] is at {t / 3600:g} h, not on a {history_minutes:g} min history frame: an "
                             "epoch changes where the forecast writes a frame")
        if t >= end:
            raise AmrRefusal(f"schedule[{i}] is at {t / 3600:g} h, past the run's {hours:g} h")
    seal_seconds = float(seal_hours) * 3600.0
    if seal_seconds < 0 or abs(seal_seconds / frame - round(seal_seconds / frame)) > 1e-9:
        raise AmrRefusal(f"--seal-every-hours {seal_hours:g} is not a whole number of {history_minutes:g} min history frames")
    if (seal_seconds or resume) and _adaptive(options):
        raise AmrRefusal(f"{'--resume' if resume else '--seal-every-hours'} with --adaptive-timestep: a checkpoint inside "
                         "a mesh does not hold the adaptive clock yet")
    seal_seconds = round(seal_seconds / frame) * frame   # the frame, not the sum of a rounded fraction of an hour
    schedule, listed_run, resumed = out / "amr-schedule.jsonl", out / "amr-run.json", None
    nests = None
    if nest_triggers is not None:
        from .refine_nests import NestLook

        nests = NestLook(nest_triggers, out, start=case["start_time"], hours=hours, frame=frame, device=device)
    same = dict(schema=SCHEMA, prepared=listed["prepared"], history_minutes=float(history_minutes),
                forecast_args=list(forecast_args), nest_triggers=None if nests is None else nests.table)
    record: dict[str, Any] = dict(same, case=case["_path"], hours=float(hours), stops=stops,
                                  dx_min_km=case["amr"]["dx_min_km"], segments=[])
    if resume and live:
        raise AmrRefusal("--resume continues a scripted run; one that decides its own adapts cannot be resumed yet")
    if resume:
        if not listed_run.is_file():
            raise AmrRefusal(f"{listed_run} does not exist: there is no run to resume")
        before = json.loads(listed_run.read_text())
        changed = [key for key, value in same.items() if before.get(key) != value]
        if changed:
            raise AmrRefusal(f"--resume continues the run as it was started; {', '.join(changed)} differ from {listed_run}")
        _refuse_live_forecast(before, out)
        resumed = _resume_point(before, len(list(out.glob("segment-*"))), epochs, stops, end)
        record["segments"] = before["segments"]
        _rewind(record, schedule, resumed)
        log(f"amr: resuming at {resumed['seconds'] / 3600:g} h from {resumed['carrier']}")
    elif schedule.exists() or (out / "segment-000").exists():
        raise AmrRefusal(f"{out} already holds a run; give each run its own --out, or continue it with --resume")
    out.mkdir(parents=True, exist_ok=True)
    if nests is not None:
        nests.arm(Path(epochs[0]["grid"]))
    if not _adaptive(options) and interface_damping_mode() == "on":
        log(f"amr: {BOUNDARY_NOISE}. --forecast-arg=--adaptive-timestep=on gives every cell one step, up to dx_max / dx_min "
            "times the cell steps; it takes no --seal-every-hours or --resume yet")
    segments = _Segments(case, casedir, out, end=end, history_minutes=history_minutes, device=device,
                         forecast_args=forecast_args, resident=resident, seal_seconds=seal_seconds,
                         # a live run does not know its finest cell yet: the shortest a dx_min mesh is admitted with
                         reference=1000.0 * rp.SHORTEST_EDGE_SHARE * case["amr"]["dx_min_km"] if live
                         else reference_spacing(epochs))
    if live:
        from .refine_live import Live

        plan = Live(segments, epochs, casedir=casedir, frame=frame, schedule=schedule, tools=listed.get("tools") or {},
                    log=log)
    else:
        plan = _Script(segments, epochs, stops, resumed)
    proc, launch, look = None, plan.first(), lambda: None
    try:
        while launch is not None:
            index, seg, boundary = launch["index"], Path(launch["path"]), launch["boundary"]
            row = {k: launch[k] for k in ("index", "epoch", "n_cells", "path", "begin_seconds", "end_seconds", "command")}
            row["continued_in_process"] = proc is not None
            begin = launch["begin_seconds"]
            log(f"amr: segment {index} on {launch['epoch']} ({launch['n_cells']} cells), {begin / 3600:g} to "
                f"{launch['end_seconds'] / 3600:g} h{' in the same process' if proc is not None else ''}")
            change = None
            if launch["adapting"]:
                macro, made = _macro_seconds(Path(launch["source"]), float(case["dt_seconds"])), launch["epoch_index"]
                change = dict(rs.adapt_row_from_patch(
                    epochs[made]["record"], adapt_index=made - 1, t_adapt_s=begin,
                    macro_index=int(round(begin / macro)), macro_step_s=macro,
                    look_cadence_s=case["amr"]["policy"]["cadence_s"] if live else frame, look_phase_s=0.0,
                    determinism=os.environ.get("WOOF_DETERMINISM", "default"),
                    physics_mode=_physics_mode([*(case.get("physics_args") or []), *forecast_args]),
                    woof_commit=str(getattr(woof, "__version__", "unknown")),
                    base_epoch=_base_hash(epochs), config_hash=rs.config_hash(case["amr"])), **plan.decision(launch))
                row["change"] = change

            def look() -> None:
                # the row is written when the change is made, so a run that dies later in the segment keeps it
                nonlocal change
                hashes = None if change is None else _epoch_change(seg)
                if hashes is not None:
                    rs.append(schedule, dict(change, **hashes))
                    change = None
                plan.poll(launch)
                if nests is not None:
                    nests.poll()
                if seal_seconds:
                    _prune_seals(record)

            started = time.monotonic()
            if not seg.exists():
                _open(launch)
            if proc is None:
                with (seg / "forecast.log").open("w") as stream:
                    proc = start_child(launch["command"], stdout=stream, env=launch["env"], cwd=str(out))
            row["process_group"] = proc.pid
            record["segments"].append(row)
            _write(listed_run, record)   # as it starts: a run whose controller dies still names this segment
            rc, proc = _await(proc, launch, (lambda: plan.following(launch)) if resident else (lambda: None), poll_seconds, look)
            look()   # a change made since the last poll
            until = row["end_seconds"] = launch["end_seconds"]
            row.update(rc=rc, wall_seconds=round(time.monotonic() - started, 1))
            _write(listed_run, record)
            _prune_seals(record)
            if rc != 0:
                why = route_refusal(seg) or door_refusal(seg, rc)
                raise AmrRefusal(f"segment {index} ({launch['epoch']}): "
                                 + (why or f"exit {rc}; read {seg / 'forecast.log'}"))
            if change is not None:
                raise AmrRefusal(f"segment {index} ended without carrying the state onto {launch['epoch']}")
            if not carrier_sealed(boundary):
                raise AmrRefusal(f"segment {index} ended without sealing {boundary}: this forecast route has no moving "
                                 "hooks, so an epoch change cannot carry its state")
            reached = float(json.loads(boundary.with_suffix(".pkl.json").read_text())["time_seconds"])
            if not math.isclose(reached, until, abs_tol=1e-6):
                raise AmrRefusal(f"segment {index} stopped at {reached:g} s, not at {until:g} s")
            launch = plan.advance(launch)
    finally:
        plan.close()
        if proc is not None and proc.poll() is None:
            stop_process_tree(proc)
            look()   # a change the forecast made after the last poll keeps its row
    record["finished"] = True
    if live:
        record["refused"] = plan.refused
    _write(listed_run, record)
    if nests is not None:
        nests.close()
    return record


# ---------------------------------------------------------------------- the door

def _stage(a: argparse.Namespace) -> int:
    from .moving_members import stage_case

    case = load_case(a.case)
    a.casedir = a.casedir.expanduser().absolute()
    a.casedir.mkdir(parents=True, exist_ok=True)
    _write(a.casedir / "member-case.json", member_case(case))
    stage_case(a.casedir / "member-case.json", a.casedir, source=a.source, staged=a.staged)
    return 0


def _prepare(a: argparse.Namespace) -> int:
    prepare(load_case(a.case), a.casedir, geog=a.geog, threads=a.threads, tile_workers=a.tile_workers)
    return 0


def _run(a: argparse.Namespace) -> int:
    _stop_on_sigterm()
    run(load_case(a.case), a.casedir, a.out, hours=a.hours, history_minutes=a.history_every_minutes, device=a.device,
        forecast_args=a.forecast_arg, resident=a.resident, seal_hours=a.seal_every_hours, resume=a.resume,
        nest_triggers=a.nest_triggers)
    return 0


def _frames(a: argparse.Namespace) -> int:
    from .refine_frames import common_frames

    common_frames(a.run, a.out, onto=a.onto)
    return 0


def add_amr_parser(commands) -> None:
    parser = commands.add_parser(
        "amr", help="a scripted in-run refinement: patches added and dropped at named times (experimental)",
        description=__doc__.split("\n\n")[1])
    sub = parser.add_subparsers(dest="amr_command", required=True)
    p = sub.add_parser("frames", help="a run's history frames on one mesh, to compare members that adapted on their own")
    p.add_argument("run", type=Path, help="the --out of `woof hex amr run`")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--onto", type=Path, default=None, metavar="FRAME",
                   help="a history frame on the mesh to use (default: the run's first mesh)")
    p.set_defaults(handler=_frames)
    for name, handler, text in (("stage", _stage, "the case's initial-condition source -> one WPS intermediate"),
                                ("prepare", _prepare, "every epoch's grid, static, init and operator"),
                                ("run", _run, "integrate the epochs in order, one forecast segment each")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--case", type=Path, required=True)
        p.add_argument("--casedir", type=Path, required=True)
        p.set_defaults(handler=handler)
        if name == "stage":
            p.add_argument("--source", default=None)
            p.add_argument("--staged", type=Path, action="append", default=[])
        elif name == "prepare":
            p.add_argument("--geog", type=Path, default=None)
            p.add_argument("--threads", type=int, default=None)
            p.add_argument("--tile-workers", type=int, default=None)
        else:
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--hours", type=float, required=True)
            p.add_argument("--history-every-minutes", type=float, default=60.0)
            p.add_argument("--device", default=None)
            p.add_argument("--forecast-arg", action="append", default=[])
            p.add_argument("--nest-triggers", type=Path, default=None, metavar="FILE",
                           help="a [hex_nests] table: start nests on its conditions (woof hex add-nest OUT --watch runs them)")
            p.add_argument("--seal-every-hours", type=float, default=0.0,
                           help="write the state to disk this often, so --resume can continue after a crash (default: never)")
            p.add_argument("--resume", action="store_true",
                           help="continue the run in --out from the newest state on disk")
            p.add_argument("--no-resident", dest="resident", action="store_false",
                           help="one forecast process per epoch (default: one process keeps the state on the card)")
