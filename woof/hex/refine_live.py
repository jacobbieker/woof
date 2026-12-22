"""An ``[hex_amr]`` run that decides its own adapts (phase C6): the looks, the preparation and the verdicts.

The forecast holds at each history frame until the controller answers it (:mod:`woof.hex.moving_control`).  At a look
the controller reads the frame's files and asks :class:`woof.hex.refine_decide.AmrPolicy`.  A change decided at t is
made at ``t + adapt_lead_s``: the forecast runs on while the next mesh is prepared, and waits at that frame if the
preparation needs longer.  So the wall clock never moves an adapt, and a second run decides the same ones.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from . import nest_triggers as nt
from . import refine_schedule as rs
from .moving_members import STAGE_CALL, StageChildren
from .refine_amr import TABLE, AmrRefusal, resolve
from .refine_decide import AmrPolicy
from .refine_prepare import PatchRefused

#: The sources of ``data/nest-trigger-fields.v1.json`` that the frame a forecast holds at carries.
SOURCES = ("refl10cm",)
#: Cells of the old mesh beyond a patch's edge that its change may touch (band, fixed rings, halo).
ZONE_CELLS = 8
#: A frame is answered at once or after a preparation; past this the forecast gives the controller up as dead.
VERDICT_TIMEOUT_S = 6 * 3600.0


class PatchEvaluator(nt.DeviceEvaluator):
    """The ``[hex_nests]`` look with round footprints: a patch is a circle, a nest a square."""

    def covered(self, nests):
        mask = self.xp.zeros(self.geometry.size, dtype=bool)
        for nest in nests:
            la, lo = math.radians(nest["lat"]), math.radians(nest["lon"])
            centre = self.xp.asarray([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
            mask |= self._xyz @ centre >= math.cos(500.0 * nest["size_km"] / nt.EARTH_RADIUS_M)
        return mask

    def _record(self, arrays, nests=()):
        """The nest look's record, its field maximum and minimum too over the cells outside ``nests`` only."""

        record = super()._record(arrays, nests)
        outside = ~self.covered(nests) if nests else None
        if outside is not None and outside.any():
            for row, block in zip(record, self.table["when"]):
                values = self._column(block[0]["field"], arrays)[outside]
                row[1], row[nt.RECORD_MIN] = values.max(), values.min()
        return record


def footprints(live) -> list[dict[str, float]]:
    return [dict(lat=p["centre_lat"], lon=p["centre_lon"], size_km=p["size_km"]) for p in live]


def patch_cells(live, base_km: float, transition_cells: int) -> int:
    """The cells ``live`` adds to a base of ``base_km``: each patch's fine circle and its ramp, summed by rings."""

    added = 0.0
    for patch in live:
        r = np.linspace(0.0, 0.5 * patch["size_km"], 2001)
        # spacing grows by its own length times ln 2 / transition_cells per km, inward from the base at the edge
        dx = np.maximum(patch["dx_km"], base_km - math.log(2.0) / transition_cells * (r[-1] - r))
        added += np.trapezoid(2 * math.pi * r * 2 / math.sqrt(3) * (dx ** -2 - base_km ** -2), r)
    return int(round(added))


def grid_cells(grid: str | Path) -> dict[str, Any]:
    """The cells of a grid file, as :func:`woof.hex.nest_triggers.area_geometry` takes them: neighbours counted from 0."""

    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(grid) as ds:
        ds.set_auto_mask(False)
        return dict(lat_rad=ds["latCell"][:], lon_rad=ds["lonCell"][:], area_cell=ds["areaCell"][:],
                    cells_on_cell=ds["cellsOnCell"][:] - 1, n_edges_on_cell=ds["nEdgesOnCell"][:])


class Looks:
    """The three records of a look (:mod:`woof.hex.refine_decide`), from the frame files of one mesh."""

    def __init__(self, table: Mapping[str, Any], grid: str | Path, live) -> None:
        mesh = grid_cells(grid)
        fields = nt.load_field_table()

        def over(area):
            return PatchEvaluator(table, nt.area_geometry(area, **mesh), fields)

        self.live, self.whole = footprints(live), over(table["area"])
        self.inside = {p["id"]: over(dict(kind="circle", lat=p["centre_lat"], lon=p["centre_lon"],
                                          radius_km=0.5 * p["size_km"])) for p in live}

    def read(self, frame: str | Path) -> dict[str, Any]:
        from netCDF4 import Dataset

        from .netcdf_lock import NETCDF

        with NETCDF, Dataset(frame) as ds:
            ds.set_auto_mask(False)
            arrays = {source: np.asarray(ds[source][0])[None] for source in self.whole.needed_sources()}
        return dict(outside=np.asarray(self.whole._record(arrays, self.live)),
                    everywhere=np.asarray(self.whole._record(arrays)),
                    inside={name: np.asarray(look._record(arrays)) for name, look in self.inside.items()})


def resolve_policy(amr: Mapping[str, Any], case: Mapping[str, Any]) -> dict[str, Any]:
    """The policy keys of a case's ``amr`` table, checked by ``[hex_amr]``'s own rules, plus ``adapt_lead_s``."""

    from datetime import datetime

    raw = {k: v for k, v in amr.items() if k not in ("base", "adapt_lead_s", "dx_max_km")}
    table = resolve(raw, start=datetime.strptime(case["start_time"], "%Y-%m-%d_%H:%M:%S"),
                    background_km=float(amr["base"]["background_km"]))
    fields = nt.load_field_table()
    absent = sorted({t["field"] for block in table["when"] for t in block if fields[t["field"]]["source"] not in SOURCES})
    if absent:
        raise AmrRefusal(f"[{TABLE}] when reads {', '.join(absent)}: a run that decides its own adapts reads "
                         "reflectivity (refl, storm_object) only")
    lead = float(amr.get("adapt_lead_s", table["cadence_s"]))
    if not lead > 0:
        raise AmrRefusal(f"[{TABLE}] adapt_lead_s must be positive, got {lead!r}")
    return dict(table, adapt_lead_s=lead)


class Live:
    """The plan of a run that decides its own adapts (the scripted one: :class:`woof.hex.refine_run._Script`)."""

    def __init__(self, segments, epochs: list[dict[str, Any]], *, casedir: Path, frame: float, schedule: Path,
                 tools: Mapping[str, Any], log: Callable[[str], None]) -> None:
        self.segments, self.epochs, self.casedir, self.schedule, self.log = segments, epochs, casedir, schedule, log
        self.case, self.table, self.tools = segments.case, segments.case["amr"]["policy"], dict(tools)
        for key in ("cadence_s", "adapt_lead_s"):
            if abs(self.table[key] / frame - round(self.table[key] / frame)) > 1e-9:
                raise AmrRefusal(f"[{TABLE}] {key} {self.table[key]:g} is not a whole number of {frame / 60:g} min history "
                                 "frames: a look reads a frame and an adapt is made on one")
        base, base_km = epochs[0]["n_cells"], float(self.case["amr"]["base"]["background_km"])
        self.policy = AmrPolicy(self.table, zone_km=ZONE_CELLS * base_km, cells=lambda live: base + patch_cells(
            live, base_km, self.case["amr"]["transition_cells"]))
        self.live: list[dict[str, Any]] = []
        self.looks = Looks(self.table, epochs[0]["grid"], [])
        self.pending: dict[str, Any] | None = None   # the change being prepared: what, when
        self.next: dict[str, Any] | None = None      # the segment that begins with it, once prepared
        self.change: dict[str, Any] | None = None    # the change the running segment began with
        self.refused: list[dict[str, Any]] = []
        self.answered, self.closed = -1.0, False
        self.stages = StageChildren()
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="amr-prepare")

    def close(self) -> None:
        self.closed = True   # the forecast is stopped: nothing more is decided
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.stages.close()

    # ------------------------------------------------------------------ the segments

    def _segment(self, number: int, begin: float, **words) -> dict[str, Any]:
        launch = self.segments.launch(number, len(self.epochs) - 1, self.epochs, begin, self.segments.end, **words)
        return dict(launch, hold=dict(from_seconds=0.0, timeout_seconds=VERDICT_TIMEOUT_S))

    def first(self) -> dict[str, Any]:
        return self._segment(0, 0.0, carrier=None, adapting=False, source=None)

    def following(self, launch) -> dict[str, Any] | None:
        return self.next

    def advance(self, launch) -> dict[str, Any] | None:
        following, self.next = self.next, None
        if following is not None:
            self.change, self.live, self.looks = (self.pending[k] for k in ("change", "live", "looks"))
            self.pending = None
        return following

    def decision(self, launch) -> dict[str, Any]:
        """What the policy adds to the generator's adapt row."""

        return dict({k: self.change[k] for k in ("kind", "decision", "crossing")},
                    source_look=self.change["decision"]["look_index"])

    # ------------------------------------------------------------------ the frames

    def poll(self, launch: dict[str, Any]) -> None:
        """Answer every frame the forecast holds at, unless its answer waits for a mesh."""

        from .moving_control import PROGRESS_NAME
        from .refine_run import _write

        if self.closed:
            return
        self._collect(launch)
        control = Path(launch["path"]) / "control"
        progress = control / PROGRESS_NAME
        for line in progress.read_text().split("\n")[:-1] if progress.is_file() else []:
            row = json.loads(line)
            if "history" not in row or row["final"] or row["model_seconds"] <= self.answered:
                continue
            verdict = self._answer(launch, control, row["model_seconds"], row["history"])
            if verdict is None:
                return
            _write(control / f"verdict-{int(row['model_seconds']):08d}.json", verdict)
            self.answered = row["model_seconds"]

    def _answer(self, launch: dict[str, Any], control: Path, t_s: float, frame: str) -> dict[str, Any] | None:
        from .moving_control import RESIDENT_NEXT, RESIDENT_READY

        if self.pending is not None and t_s >= self.pending["t_s"] and self.pending.get("refused"):
            self._drop_refused()   # not before this frame, however soon the generator refused: the looks stay the same
        if self.pending is not None and t_s >= self.pending["t_s"]:
            if self.next is None or ((control / RESIDENT_READY).is_file() and self.segments.resident
                                     and not (control / RESIDENT_NEXT).is_file()):
                return None   # still being prepared, or the forecast process has not been told of it
            launch["end_seconds"] = t_s
            return dict(stop=True, target=self.next["epoch"], reason=self.pending["change"]["kind"])
        # a change decided now is made adapt_lead_s from now: not one that would fall past the end, and one at a time
        if self.pending is None and t_s > 0 and t_s % self.table["cadence_s"] == 0 \
                and t_s + self.table["adapt_lead_s"] < self.segments.end:
            self._look(t_s, frame)
        return dict(stop=False)

    def _look(self, t_s: float, frame: str) -> None:
        index = self.policy.state["looks"]
        change, words = self.policy.consider(**self.looks.read(frame), t_s=t_s)
        rs.append(self.schedule, rs.look_row(look_index=index, t_s=t_s, near_miss_margin=self.table["near_miss_margin"],
                                             **words))
        if change is None:
            return
        steps = [dict(remove=name) for name in change["remove"]] + [dict(add=patch) for patch in change["add"]]
        at = t_s + self.table["adapt_lead_s"]
        self.log(f"amr: {change['kind']} decided at {t_s / 3600:g} h, made at {at / 3600:g} h")
        self.pending = dict(t_s=at, change=change, job=self.pool.submit(self._prepare, steps))

    def _prepare(self, steps) -> tuple[dict[str, Any], list[dict[str, Any]], Looks]:
        from .refine_run import prepare_epoch

        STAGE_CALL.set(self.stages.call)   # in this worker thread only
        folder = self.segments.out / "epochs"
        folder.mkdir(exist_ok=True)
        epoch, live = prepare_epoch(self.case, self.casedir, folder, len(self.epochs), self.epochs[-1], self.live, steps,
                                    log=self.log, **self.tools)
        return epoch, live, Looks(self.table, epoch["grid"], live)

    def _collect(self, launch: Mapping[str, Any]) -> None:
        """Take a finished preparation."""

        if self.pending is None or self.next is not None or self.pending.get("refused") or not self.pending["job"].done():
            return
        try:
            epoch, live, looks = self.pending["job"].result()
        except PatchRefused as error:
            self.pending["refused"] = str(error)
            return
        self.pending.update(live=live, looks=looks)
        self.epochs.append(epoch)
        self.next = self._segment(launch["index"] + 1, self.pending["t_s"], carrier=launch["boundary"], adapting=True,
                                  source=launch["path"])

    def _drop_refused(self) -> None:
        """A patch the generator refuses leaves the run as it was before the decision."""

        change, why = self.pending["change"], self.pending["refused"]
        self.policy.undo()
        state = self.policy.state
        self.log(f"amr: {change['kind']} not made: {why}")
        self.refused.append(dict(kind=change["kind"], decision=change["decision"], add=change["add"], why=why))
        # not the same change again at the next looks, so that another gets its turn
        until = self.pending["t_s"] + max(self.table["cooldown_s"], self.table["min_dwell_s"], 2 * self.table["cadence_s"])
        if change["kind"] == "release":
            state["patches"] = [dict(p, kept_until_s=until) if p["id"] in change["remove"] else p for p in state["patches"]]
        state["cooled"] += [dict(lat=p["centre_lat"], lon=p["centre_lon"], radius_km=0.5 * p["size_km"], refused=True,
                                 until_s=until) for p in change["add"]]
        self.pending = None
