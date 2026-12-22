"""``[hex_nests]`` beside ``[hex_amr]``: nests inside a run whose mesh changes.

A nest is a separate run fed by its parent's frames, so an epoch change never touches it; its feed must read each frame
with the mesh that wrote it.  An adapting run writes one forecast folder per epoch (``segment-NNN/fc``), and each
folder's ``forecast-start.json`` names its grid and init.  :func:`closed_frames` lists the frames of all of them in
time order, and :func:`frame_mesh` gives a frame's mesh; ``woof hex export --follow`` and ``add-nest`` read both.

The table's looks run in the run's controller (:class:`NestLook`), on each closed frame and its own mesh, with one
:class:`woof.hex.nest_triggers.TriggerState` for the whole run.  Its files sit at the top of the run's ``--out``.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import nest_triggers as nt
from .refine_amr import TABLE, AmrRefusal

RUN_NAME = "amr-run.json"
START_NAME = "forecast-start.json"
#: The sources of ``data/nest-trigger-fields.v1.json`` the frame a segment writes for its controller carries.
SOURCES = ("refl10cm",)
STAMP = "%Y-%m-%d_%H:%M:%S"


def _json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def run_record(root: str | Path) -> dict[str, Any] | None:
    """The run record of an adapting run's ``--out``; None for any other folder."""

    record = _json(Path(root) / RUN_NAME)
    return record if record is not None and "segments" in record else None


def _segments(root: str | Path) -> list[tuple[Path, float]]:
    """``(forecast folder, last second of the run it counts for)``: past the second a resumed run has made it again."""

    return [(Path(root) / Path(row["path"]).name / "fc", float(row.get("superseded_after_seconds", math.inf)))
            for row in (run_record(root) or {}).get("segments") or []]


def frame_mesh(frame: str | Path) -> tuple[Path, Path]:
    """The grid and init of the forecast that wrote ``frame``."""

    record = _json(Path(frame).parent / START_NAME) or {}
    if not record.get("grid") or not record.get("init"):
        raise AmrRefusal(f"{Path(frame).parent / START_NAME} does not name the grid and init that {Path(frame).name} is on")
    return Path(record["grid"]), Path(record["init"])


def closed_frames(root: str | Path) -> list[tuple[datetime, Path]]:
    """Every closed history frame of the run, in time order; one per valid time, the first one written."""

    from .export_door import _history_ready_paths, history_valid_time

    found: dict[datetime, Path] = {}
    segments = _segments(root)
    start = (_json(segments[0][0] / START_NAME) or {}).get("start_time") if segments else None
    if start is None:
        return []
    for folder, until in segments:
        for path in _history_ready_paths(folder):
            valid = history_valid_time(path)
            if valid is not None and (valid - datetime.strptime(start, STAMP)).total_seconds() <= until:
                found.setdefault(valid, path)
    return sorted(found.items())


def by_mesh(frames) -> list[tuple[tuple[Path, Path], list[Path]]]:
    """``frames`` in runs of one mesh, in order."""

    runs: list[tuple[tuple[Path, Path], list[Path]]] = []
    for frame in frames:
        mesh = frame_mesh(frame)
        if not runs or runs[-1][0] != mesh:
            runs.append((mesh, []))
        runs[-1][1].append(Path(frame))
    return runs


def parent_facts(root: str | Path) -> dict[str, Any]:
    """What ``add-nest`` needs of an adapting parent (:func:`woof.hex.add_nest_door.parent_run`); empty for any other run
    or one whose first forecast has not started."""

    record, folders = run_record(root), _segments(root)
    first = _json(folders[0][0] / START_NAME) if folders else None
    if record is None or first is None:
        return {}
    return dict(forecast=str(root), mesh=first["grid"], init=first["init"], simulation_start=first["start_time"],
                hours=record["hours"], history_minutes=record["history_minutes"],
                facts_from=[str(Path(root) / RUN_NAME), str(folders[0][0] / START_NAME)])


def finished(root: str | Path) -> bool:
    return bool((run_record(root) or {}).get("finished"))


class NestLook:
    """The ``[hex_nests]`` look of an adapting run: one state, one evaluator per mesh."""

    def __init__(self, table_path: str | Path, out: Path, *, start: str, hours: float, frame: float,
                 device: str | None = None) -> None:
        from . import nest_budget
        from .card_ledger import CardLedger

        self.out, self.start_text, self.frame = Path(out), start, float(frame)
        self.start = datetime.strptime(start, STAMP)
        self.table = nt.load_table_file(Path(table_path), start=self.start)
        fields = nt.load_field_table()
        absent = sorted({t["field"] for block in self.table["when"] for t in block if fields[t["field"]]["source"] not in SOURCES})
        if absent:
            raise AmrRefusal(f"[{nt.TABLE}] when reads {', '.join(absent)}: with [{TABLE}] a look reads the frames a run writes "
                             "for its controller, which carry reflectivity (refl, storm_object) only")
        every = self.table["cadence_s"] / self.frame
        if every < 1 or abs(every - round(every)) > 1e-9:
            raise AmrRefusal(f"[{nt.TABLE}] cadence_s {self.table['cadence_s']:g} is not a whole number of "
                             f"{self.frame / 60:g} min history frames: with [{TABLE}] a look reads a frame")
        self.every, self.parent_seconds = int(round(every)), float(hours) * 3600.0
        self.trigger: nt.LoopTrigger | None = None
        self.grid: Path | None = None
        self.state, self.last = None, 0
        saved = _json(self.out / nt.STATE_NAME)
        if saved is not None:                       # a resumed run: nothing looked at is looked at again
            self.state, self.last = nt.TriggerState.from_dict(saved["state"]), int(saved["step"])
        card = str(device if device is not None else "0").split(",")[0]
        self.fits = nest_budget.card_fit_hook(self.out, CardLedger(device=int(card) if card.isdigit() else 0))
        self.hold_left = nest_budget.hold_left_hook(self.out, lambda: self.trigger.state.firings)

    def arm(self, grid: Path) -> nt.LoopTrigger:
        """The trigger on ``grid``'s cells; its firings, sustain counts, cooldown and storm tracks carry over."""

        from .refine_live import grid_cells

        if self.trigger is None or grid != self.grid:
            geometry = nt.area_geometry(self.table["area"], **grid_cells(grid))
            if self.trigger is not None:
                self.state = self.trigger.state
            # a step of this trigger is one history frame
            self.trigger = nt.LoopTrigger(self.table, run_dir=self.out, run_start=self.start_text, dt_s=self.frame,
                                          geometry=geometry, xp=np, available_sources=SOURCES, state=self.state,
                                          fits=self.fits, hold_left=self.hold_left, parent_seconds=self.parent_seconds)
            self.grid = grid
        return self.trigger

    def _frames(self) -> list[tuple[float, Path]]:
        """``(seconds of the run, file)`` of every frame the segments have written for the controller."""

        from .moving_control import PROGRESS_NAME

        found: dict[float, Path] = {}
        for folder, until in _segments(self.out):
            progress = folder.parent / "control" / PROGRESS_NAME
            for line in progress.read_text(encoding="utf-8").split("\n")[:-1] if progress.is_file() else []:
                row = json.loads(line)
                if "history" in row and float(row["model_seconds"]) <= until:
                    found.setdefault(float(row["model_seconds"]), folder / Path(row["history"]).name)
        return sorted(found.items())

    def poll(self) -> None:
        """Look at every frame closed since the last call that is on the cadence."""

        from netCDF4 import Dataset

        from .netcdf_lock import NETCDF

        for t_s, path in self._frames():
            number = int(round(t_s / self.frame))
            if number <= self.last or number % self.every:
                continue
            trigger = self.arm(frame_mesh(path)[0])
            with NETCDF, Dataset(path) as ds:
                ds.set_auto_mask(False)
                arrays = {source: np.asarray(ds[source][0])[None] for source in trigger.needed_sources()}
            trigger.look(number, arrays)
            trigger.poll(final=True)
            self.last = number

    def close(self) -> None:
        """The run ended: ``add-nest --watch`` stops at this receipt, as at a forecast's."""

        path = self.out / "nest-trigger-receipt.json"
        partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        value = self.trigger.receipt()
        value["looks"] = self.trigger.state.looks      # the run's: each mesh has its own trigger
        partial.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(partial, path)
