"""Init-form states for hex 3D-Var with IAU: the background at the analysis time, and the analysis.

An analysis bundle carries an increment (``increment.nc``, the IAU forcing) only beside an init-form
analysis (``woof.hex.analysis_bundle``): the forecast door rebuilds the background as analysis minus
increment and starts from it.  ``woof hex var`` analyses an MPAS-JEDI background (``mpasout``: it
carries pressure_p, pressure_base and the reconstructed winds the cost needs), so with IAU it needs
the same state in init form too.

* :func:`init_form_background` writes that state from what a hex forecast already writes at hour
  N: its history frame and its own init.  It is ``woof.hex.cycle.delayed_start`` on one mesh (the
  init with its prognostic and land state replaced by the frame's, its clock moved), plus every
  hydrometeor and number concentration the init has a slot for and the frame publishes (the delayed
  start carries qv, qc and qr only).  What it cannot carry is named in the receipt, field by field.
* :func:`init_form_analysis` writes the analysis in init form: the init-form background with each
  analysed field the analysis changed rewritten (in the background's precision), so a zero
  increment leaves every byte of the background as it was.  Before writing it checks that the
  init-form background holds the var background's state, word for word, in every field both carry.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

#: The fields :func:`woof.hex.var.threedvar.analysis_fields` writes that an init-form file has no slot
#: for: diagnostics the forecast recomputes from rho, theta, qv and u on its first step.
DIAGNOSTIC_ONLY = ("pressure_p", "uReconstructZonal", "uReconstructMeridional")
#: The species :func:`init_form_background` carries beyond the delayed start's qv, qc and qr.
EXTRA_SPECIES = ("qi", "qs", "qg", "qh", "nc", "ni", "nr", "ns", "ng", "nh")
#: Fields an IAU increment must carry (``analysis_bundle.IAU_REQUIRED`` without the suffix).
IAU_STATE = ("u", "rho", "theta", "qv")


class InitFormRefusal(ValueError):
    """An init-form state this module will not write; the message names why."""


def _record(variable: Any) -> np.ndarray:
    variable.set_auto_mask(False)
    key = tuple(0 if d == "Time" else slice(None) for d in variable.dimensions)
    return np.asarray(variable[key])


def _xtime(dataset: Any) -> str:
    from woof.hex.analysis_bundle import _xtime as xtime

    return xtime(dataset)[:19]


def _check_init_form(dataset: Any, what: str) -> None:
    from woof.hex.analysis_bundle import COUPLED_ALIASES, INIT_FORM_REQUIRED

    missing = [n for n in INIT_FORM_REQUIRED if n not in dataset.variables]
    if missing:
        raise InitFormRefusal(f"{what} is not an init-form state: it lacks {missing}")
    coupled = [n for n in COUPLED_ALIASES if n in dataset.variables]
    if coupled:
        raise InitFormRefusal(f"{what} carries {coupled}, which the init loader prefers over rho and theta, so "
                              "an analysis written into its rho and theta would not be the state the forecast starts from")


def init_form_background(*, init: str | Path, history: str | Path, grid: str | Path, valid_time: datetime,
                         out: str | Path, receipt_path: str | Path | None = None) -> dict[str, Any]:
    """The forecast's state at ``valid_time`` in init form: ``init`` (the run's own) with the
    history frame's state.  Returns the receipt (also written to ``receipt_path`` when given)."""

    from netCDF4 import Dataset

    from woof.hex.cycle.delayed_start import compose_mid_window_init

    out = Path(out)
    if out.exists():
        raise InitFormRefusal(f"{out} exists; an init-form background is written once")
    with Dataset(init) as ds:
        _check_init_form(ds, f"the init {Path(init).name}")
    partial = out.with_name(out.name + ".partial")
    shutil.copyfile(init, partial)
    try:
        report = compose_mid_window_init(child_init=partial, child_grid=Path(grid), parent_grid=Path(grid),
                                         parent_history=Path(history), valid_time=valid_time).as_dict()
        extra: list[str] = []
        with Dataset(history) as h, Dataset(partial, "a") as ds:
            h.set_auto_maskandscale(False)
            ds.set_auto_maskandscale(False)
            for name in EXTRA_SPECIES:
                if name not in ds.variables or name not in h.variables:
                    continue
                source = np.asarray(h.variables[name][0])
                target = ds.variables[name]
                payload = source[None, ...] if target.dimensions[:1] == ("Time",) else source
                if tuple(payload.shape) != tuple(target.shape):
                    raise InitFormRefusal(f"{name}: the history frame's is {source.shape}, the init's {target.shape}")
                target[...] = payload.astype(target.dtype, copy=False)
                extra.append(name)
        partial.replace(out)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    report["init_path"] = str(out)
    report["template_init"] = str(init)
    report["carried"] += [{"field": n, "from": n, "on": "cells", "by": "woof.hex.var.initform"} for n in extra]
    report["not_carried"] = [r for r in report["not_carried"] if r["field"] not in extra]
    report["schema"] = "woof-hex-var.init-form-background/v1"
    if receipt_path is not None:
        Path(receipt_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def init_form_analysis(*, template: str | Path, background: str | Path, analysis: str | Path,
                       out: str | Path) -> dict[str, Any]:
    """``analysis`` (written by ``woof hex var`` over ``background``) as an init-form file, built on
    ``template``, the init-form state of ``background``.  Returns what was rewritten and dropped."""

    from netCDF4 import Dataset

    from .increment_io import write_analysis
    from .threedvar import BACKGROUND_FIELDS
    from .varchange import HYDROMETEORS

    names = tuple(dict.fromkeys((*BACKGROUND_FIELDS, *HYDROMETEORS)))
    changed: dict[str, np.ndarray] = {}
    dropped: list[str] = []
    checked: list[str] = []
    with Dataset(template) as t, Dataset(background) as b, Dataset(analysis) as a:
        _check_init_form(t, f"the init-form background {Path(template).name}")
        for dim in ("nCells", "nEdges", "nVertLevels"):
            sizes = {len(ds.dimensions[dim]) for ds in (t, b, a) if dim in ds.dimensions}
            if len(sizes) != 1:
                raise InitFormRefusal(f"the init-form background, the background and the analysis differ in {dim}")
        times = {"init-form background": _xtime(t), "background": _xtime(b), "analysis": _xtime(a)}
        if len(set(times.values())) != 1:
            raise InitFormRefusal(f"the states are not at one time: {times}")
        for name in names:
            if name not in a.variables or name not in b.variables:
                continue
            new, old = _record(a.variables[name]), _record(b.variables[name])
            if name in t.variables:
                mine = _record(t.variables[name])
                # equal in value (a -0.0 written as +0.0 is the same state)
                if mine.shape != old.shape or not np.array_equal(mine, old.astype(mine.dtype)):
                    raise InitFormRefusal(f"the init-form background's {name} is not the background's: they are "
                                          "two states, so the increment would not be the analysis's")
                checked.append(name)
            if new.tobytes() == old.tobytes():
                continue
            if name in t.variables:
                changed[name] = new
            elif name in IAU_STATE:
                raise InitFormRefusal(f"the init-form background has no {name}, which the analysis changed")
            else:
                dropped.append(name)
        unchecked = [n for n in IAU_STATE if n not in checked]
        if unchecked:
            raise InitFormRefusal(f"{unchecked} are not in all three files, so the init-form background cannot be "
                                  "checked against the background")
    rewritten = write_analysis(template, changed, out)
    from woof.hex.analysis_bundle import sha256_file

    return {"template_sha256": sha256_file(template), "rewritten": rewritten, "checked_equal": checked,
            "dropped": sorted(dropped), "dropped_reason": {n: "a diagnostic the forecast recomputes"
                                                          if n in DIAGNOSTIC_ONLY else "no slot in the init form"
                                                          for n in dropped}}

