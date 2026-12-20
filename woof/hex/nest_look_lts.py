"""``[hex_nests]`` looks under active full-step local time stepping, on one card, both physics routes.

THE BREAKAGE THIS PREVENTS (gap matrix H21/H22, 2026-12-20): under active LTS each rate class holds its
own local mesh, state and physics, and steps on its own clock, so the one-card look (which reads one
driver's whole-mesh arrays after every step) had nothing to read.  The MPAS route refused the table and
the ArWen route dropped it silently.

HOW A LOOK RUNS HERE.  Classes stand together only at a macro boundary, so a look is taken there and
nowhere else: the table's cadence must be a whole number of macro steps (refused by name otherwise).  At
a look boundary every class forms the sources the table reads over its own OWNED cells inside the trigger
area (:class:`ClassLook`, the same :class:`woof.hex.nest_look_dycore.DycoreLookSources` the fixed step
uses, built on the class mesh), and scatters them on the card into one global device buffer per source
through a device copy of the class's ``cell_l2g``.  Every area cell is owned by exactly one class, so the
buffers hold the whole area after the last class.  The unchanged :class:`woof.hex.nest_triggers.LoopTrigger`
/ ``DeviceEvaluator`` then runs on those buffers (one async pinned copy home, no host pass over fields).

A column source (``refl10cm``, ``w``) is reduced to its column maximum per class before the scatter and
handed to the evaluator as a one-row ``(1, nCells)`` array, so its ``column_max`` reduction reads the
same words a whole column would give (a maximum of maxima; no rounding).  A table row that reduces a
column source any other way is refused by name at arm time.

Nothing here runs on an unarmed run, and an armed look writes only into its own scratch buffers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import nest_look_dycore
from .nest_triggers import TABLE, NestTriggerRefusal

#: Sources that are (nlev, ncol) columns on every route; the rest are one word per cell.
COLUMN_SOURCES = ("refl10cm", "w")


def cadence_refusal(every_steps: int, top: int) -> str | None:
    """Why a look every ``every_steps`` base steps cannot run on macros of ``top`` base steps, or None."""

    if int(every_steps) % int(top) == 0:
        return None
    return (f"[{TABLE}] cadence_s is {int(every_steps)} base steps, which is not a whole number of macro steps "
            f"({int(top)} base steps) under active local time stepping: the classes stand together only at a "
            "macro boundary, so a look can be taken only there. Set cadence_s to a multiple of the macro step")


def table_cadence_refusal(table_path: Any, *, start_text: str, base_dt: float, top: int,
                          clock_offset_s: float | None = None) -> str | None:
    """:func:`cadence_refusal` for a table file, read before any class is built (no card is touched).

    ``clock_offset_s`` (a carried moving segment): also :func:`woof.hex.nest_triggers.carried_clock_refusal`."""

    from datetime import datetime

    from .nest_triggers import carried_clock_refusal, load_table_file

    table = load_table_file(Path(table_path), start=datetime.strptime(str(start_text), "%Y-%m-%d_%H:%M:%S"))
    if clock_offset_s is not None:
        refusal = carried_clock_refusal(table["cadence_s"], base_dt, clock_offset_s, top=int(top))
        if refusal is not None:
            return refusal
    return cadence_refusal(max(1, int(round(float(table["cadence_s"]) / float(base_dt)))), int(top))


def column_reduction_refusal(fields: Mapping[str, Mapping[str, Any]], needed: Sequence[str]) -> str | None:
    """A column source read with a reduction other than ``column_max``, named, or None."""

    for name, row in sorted(fields.items()):
        if row.get("source") in COLUMN_SOURCES and row.get("source") in needed \
                and row.get("reduce") != "column_max":
            return (f"[{TABLE}] field {name!r} reduces column source {row['source']!r} by {row.get('reduce')!r}; "
                    "under active local time stepping each class hands its column maximum, so only "
                    "column_max is formed")
    return None


class ClassLook:
    """One rate class's part of a look: its owned area cells, their global ids on the card, its dycore sources."""

    def __init__(self, cp: Any, *, needed: Sequence[str], area_cells: np.ndarray, cell_l2g: Any, n_owned: int,
                 mesh: Any | None, qv_index: int | None) -> None:
        self.cp = cp
        self.needed = tuple(needed)
        self.n_owned = int(n_owned)
        owned = np.asarray(cell_l2g, dtype=np.int64)[:self.n_owned]
        hit = np.isin(owned, np.asarray(area_cells, dtype=np.int64))
        self.local_host = np.nonzero(hit)[0].astype(np.int64)
        self.global_host = owned[hit]
        self.local = cp.asarray(self.local_host)
        self.global_ids = cp.asarray(self.global_host)
        dycore = [name for name in self.needed if name in nest_look_dycore.SOURCES]
        # Built on this class's own mesh and owned count; its CAPE/UH targets hold this class's owned cells.
        self.dycore = (nest_look_dycore.DycoreLookSources(cp, needed=dycore, cells=self.local_host,
                                                          owned_cells=self.n_owned, qv_index=qv_index, mesh=mesh)
                       if dycore and self.local_host.size else None)
        self.reads_refl = "refl10cm" in self.needed

    @property
    def size(self) -> int:
        return int(self.local_host.size)

    def scatter(self, buffers: "GlobalBuffers", *, refl: Any | None, driver: Any | None) -> None:
        """This class's area cells of every needed source, into the global buffers (on the card)."""

        if not self.size:
            return
        arrays: dict[str, Any] = {}
        if self.reads_refl:
            if refl is None:
                raise RuntimeError("[hex_nests] a look boundary reached a class whose microphysics formed no "
                                   "reflectivity; the trigger could never fire")
            if int(refl.shape[-1]) < self.n_owned:
                raise RuntimeError(f"[hex_nests] class reflectivity covers {int(refl.shape[-1])} columns, fewer "
                                   f"than its {self.n_owned} owned cells")
            arrays["refl10cm"] = refl
        if self.dycore is not None:
            if driver is None:
                raise RuntimeError(f"[hex_nests] a look reads {list(self.dycore.needed)} but no class dycore was given")
            arrays.update(self.dycore.form(driver))
        for name, array in arrays.items():
            if name in COLUMN_SOURCES:
                buffers.put(name, array[:, self.local].max(axis=0), self.global_ids, column=True)
            else:
                buffers.put(name, array[self.local], self.global_ids, column=False)


class GlobalBuffers:
    """One device buffer per look source over the global mesh (columns as one row of column maxima)."""

    def __init__(self, cp: Any, n_cells: int) -> None:
        self.cp = cp
        self.n_cells = int(n_cells)
        self.arrays: dict[str, Any] = {}

    def put(self, name: str, values: Any, global_ids: Any, *, column: bool) -> None:
        cp = self.cp
        target = self.arrays.get(name)
        if target is None:
            target = cp.zeros((1, self.n_cells) if column else (self.n_cells,), dtype=values.dtype)
            self.arrays[name] = target
        elif target.dtype != values.dtype:
            # Classes hand one dtype per source; a wider one widens the buffer (no word is narrowed).
            target = target.astype(cp.result_type(target.dtype, values.dtype))
            self.arrays[name] = target
        if column:
            target[0, global_ids] = values
        else:
            target[global_ids] = values


class LtsLook:
    """The armed trigger of an active-LTS run on one card and the classes that feed it at macro boundaries."""

    def __init__(self, trigger: Any, cp: Any, *, n_cells: int, top: int, classes: int) -> None:
        refusal = None
        #: A moving segment's carried trigger (A2): each look's state is written before the segment can seal
        #: its carrier, so a pre-launched next segment arms on it (every poll drains; it waits on the card only
        #: while a look is pending).
        self.carried = getattr(trigger, "clock_offset_s", None) is not None
        if self.carried:
            from .nest_triggers import carried_clock_refusal

            refusal = carried_clock_refusal(trigger.table["cadence_s"], trigger.dt_s, trigger.clock_offset_s,
                                            top=int(top))
        if refusal is None:
            refusal = cadence_refusal(trigger.every_steps, top)
        if refusal is None:
            refusal = column_reduction_refusal(trigger.fields, trigger.needed_sources())
        if refusal is not None:
            raise NestTriggerRefusal(refusal)
        self.trigger = trigger
        self.cp = cp
        self.top = int(top)
        self.n_classes = int(classes)
        self.needed = tuple(trigger.needed_sources())
        self.reads_refl = "refl10cm" in self.needed
        self.area_cells = np.asarray(trigger.evaluator.geometry.cells, dtype=np.int64)
        self.buffers = GlobalBuffers(cp, n_cells)
        self.classes: dict[int, ClassLook] = {}
        import threading

        # Classes join from their own threads (the MPAS route); their CAPE kernels compile one at a time.
        self._join = threading.Lock()

    def add_class(self, index: int, *, cell_l2g: Any, n_owned: int, mesh: Any | None,
                  qv_index: int | None) -> ClassLook:
        with self._join:
            look = ClassLook(self.cp, needed=self.needed, area_cells=self.area_cells, cell_l2g=cell_l2g,
                             n_owned=n_owned, mesh=mesh, qv_index=qv_index)
            self.classes[int(index)] = look
        return look

    def due(self, base_step: int) -> bool:
        """A look at this local base step: only at a macro boundary on the table's (run-clock) cadence."""

        return int(base_step) % self.top == 0 and bool(self.trigger.due(int(base_step)))

    def refl_due(self, base_step: int) -> bool:
        """Whether the class step ending at this base step forms reflectivity for a look."""

        return self.reads_refl and self.due(base_step)

    def look(self, base_step: int, *, refl: Mapping[int, Any], drivers: Mapping[int, Any]) -> None:
        """Scatter every class's owned area cells and launch the look on the global buffers (on the card)."""

        missing = sorted(set(range(self.n_classes)) - set(self.classes))
        if missing:
            raise RuntimeError(f"[hex_nests] classes {missing} never joined the look")
        for index, klass in sorted(self.classes.items()):
            klass.scatter(self.buffers, refl=refl.get(index), driver=drivers.get(index))
        self.trigger.look(int(base_step), dict(self.buffers.arrays))

    def poll(self, *, final: bool = False) -> Any:
        return self.trigger.poll(final=final or self.carried)

    def finish(self, out: Any) -> dict[str, Any]:
        self.trigger.poll(final=True)
        receipt = {**self.trigger.receipt(), "local_time_stepping": {
            "classes": len(self.classes), "macro_base_steps": self.top,
            "class_area_cells": [self.classes[i].size for i in sorted(self.classes)]}}
        (Path(out) / "nest-trigger-receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8", newline="\n")
        return receipt
