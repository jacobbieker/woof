"""The 4D.5 L0 gate's woof side (docs/dev/WRFDA-4DVAR-PLAN.md, "4D.5 (L0)"), run as a
child process by tests/test_var_outer4d.py (``test_l0_tutorial_against_wrfda``) on CUDA.

``python tests/_var4d_l0.py LANE_DIR WORK_DIR`` runs ``analyse(var4d=...)`` on the lane's
files with the window of :mod:`tests._var4d_l0_case` (``physics="wrfplus"``, linearised
about woof's full-physics forecast) as the TL/AD model, through
:class:`~woof.da.var.window4d.WindowModel`, and prints ``RESULT {json}``: woof's and
WRFDA's ``minimize_cg`` lines, the analysis increment against WRFDA's
(``wrfvar_output``), the window's dot product and the forecast's slot states against
WRF's (``af_d01_*``, when the lane kept them: WRFDA's nonlinear run at each slot).

``LANE_DIR`` is ``tools/wrfda_oracle/run_4dvar.sh l0``'s run directory (``max_ext_its``
1, the tutorial's): ``namelist.input``, ``fg``, ``wrfbdy_d01``, ``be.dat``,
``ob01.ascii`` .. ``ob07.ascii``, ``wrfda.out`` and ``wrfvar_output``.

The slots (``fg01`` .. ``fg07``) are woof's forecast every ``var4d_bin / time_step`` =
10 steps on the first guess's other fields, as L1's are the window's own run; the
innovations are therefore woof's physics against WRF's, and agreement is
tolerance-level (tests/_var4d_l1.py's docstring).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

import woof  # noqa: F401  (installs the backend's cupy)
import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._var4d_l0_case import build_window, prepare_case  # noqa: E402
from tests._var4d_l1 import (NSLOTS, SLOT, SPS, TIME_STEP, VAR4D_BIN, WINDOW, cg_lines,  # noqa: E402
                             dot_check, increment_agreement, slot_states)
from woof.da.var import fourd as f4  # noqa: E402
from woof.da.var import window4d as w4  # noqa: E402
from woof.da.var.analysis import WRF_FIELDS, analyse, read_first_guess  # noqa: E402


def slot_against_wrf(lane: Path, slots: list) -> dict:
    """woof's slot states against WRFDA's nonlinear run at each slot (``af_d01_<time>``
    where the lane kept it): ``{n: {field: max|woof - wrf| / max|wrf|}}``."""
    out = {}
    for n, s in enumerate(slots):
        path = lane / f"af_d01_{s.times}"
        if not path.exists():
            continue
        try:
            ref = read_first_guess(path)
        except Exception as e:   # diagnostic only: a file the reader does not take
            out[n] = {"unreadable": f"{type(e).__name__}: {e}"}
            continue
        row = {}
        for k in SLOT:
            if k in ref.fields and k in s.fields:
                r = np.asarray(ref.fields[k], dtype=np.float64)
                row[k] = float(np.max(np.abs(np.asarray(s.fields[k], dtype=np.float64) - r))
                               / (float(np.max(np.abs(r))) or 1.0))
        out[n] = row
    return out


def main(lane: Path, work: Path) -> dict:
    case = prepare_case(lane, work / "case")
    c = build_window(case, work / "prepared", NSLOTS * SPS - SPS)
    win = c.window
    model = w4.WindowModel(win, SPS, lbc=os.environ.get("WOOF_L0_LBC", "wrfda"))
    assert model.moisture == "advect"
    fg = read_first_guess(lane / "fg")
    slots = slot_states(fg, {k: c.states[k] for k in range(0, win.nsteps + 1, SPS)})

    def nl_model(it, state):
        raise NotImplementedError("L0 runs one outer loop (the tutorial's max_ext_its 1)")

    lines = []
    r = analyse(lane / "be.dat", [lane / f"ob{n:02d}.ascii" for n in range(1, NSLOTS + 1)], fg, fgat=slots,
                time_window=WINDOW, ntmax=[50], eps=0.01, max_ext_its=1, check_rh=0,
                var4d=f4.Var4D(model=model, nl_model=nl_model, var4d_bin=VAR4D_BIN, time_step=TIME_STEP),
                write=lines.append)
    log = (lane / "wrfda.out").read_text(errors="replace").splitlines()
    out = {"woof_cg": cg_lines(lines), "wrfda_cg": cg_lines(log),
           "woof_iterations": [x.iterations for x in r.cg], "nobs": r.nobs}
    final = {k: r.wrf[k] for k in WRF_FIELDS if k in r.wrf}
    out["increments"] = {"final": increment_agreement(fg, final, lane / "wrfvar_output")}
    out["slots_vs_wrf"] = slot_against_wrf(lane, slots)
    out["dot"] = dot_check(model, np.random.default_rng(7))
    cp.get_default_memory_pool().free_all_blocks()
    return out


if __name__ == "__main__":
    res = main(Path(sys.argv[1]), Path(sys.argv[2]))
    print("RESULT " + json.dumps(res))
