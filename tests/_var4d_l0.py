"""The 4D.5 L0 gate's woof side (docs/dev/WRFDA-4DVAR-PLAN.md, "4D.5 (L0)"), run as a
child process by tests/test_var_outer4d.py (``test_l0_tutorial_against_wrfda``), on its ``_lane_backend``.

``python tests/_var4d_l0.py LANE_DIR WORK_DIR`` runs ``analyse(var4d=...)`` on the lane's
files with the window of :mod:`tests._var4d_l0_case` (``physics="wrfplus"``, linearised
about woof's full-physics forecast) as the TL/AD model, through
:class:`~woof.da.var.window4d.WindowModel`, and prints ``RESULT {json}``: woof's and
WRFDA's ``minimize_cg`` lines, the analysis increment against WRFDA's
(``wrfvar_output``) and the window's dot product.

``LANE_DIR`` is ``tools/wrfda_oracle/run_4dvar.sh l0``'s run directory (``max_ext_its``
1, the tutorial's): ``namelist.input``, ``fg``, ``wrfbdy_d01``, ``be.dat``,
``ob01.ascii`` .. ``ob07.ascii``, ``wrfda.out`` and ``wrfvar_output``.  Its
``cloud_cv_options`` (0, or 2 or 3 with ``NL_SET=wrfvar7.cloud_cv_options=3``) is woof's too,
as are its ensemble (``ENS=``, with ``wrfvar16.alpha_hydrometeors``) and its radar files
(``tools/wrfda_oracle/run_radar.sh`` on a finished lane).

The slots (``fg01`` .. ``fg07``) are woof's forecast every ``var4d_bin / time_step`` =
10 steps on the first guess's other fields, as L1's are the window's own run; the
innovations are therefore woof's physics against WRF's, and agreement is
tolerance-level (tests/_var4d_l1.py's docstring).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

import woof  # noqa: F401  (installs the backend's cupy)
import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._var4d_l0_case import GENERATION, build_window, prepare_case  # noqa: E402
from tests._var4d_l1 import (NSLOTS, SPS, TIME_STEP, VAR4D_BIN, WINDOW, cg_lines,  # noqa: E402
                             dot_check, hybrid_inputs, increment_agreement, slot_states)
from woof.da.var import fourd as f4  # noqa: E402
from woof.da.var import window4d as w4  # noqa: E402
from woof.da.var.analysis import HYDRO_FIELDS, WRF_FIELDS, analyse, read_first_guess  # noqa: E402
from woof.da.var.be_dat import BeConfig  # noqa: E402


def radar_inputs(lane: Path) -> dict:
    """``analyse``'s radar arguments from the lane's ``obNN.radar`` files and namelist, or ``{}``."""
    from woof.da.var.radar_wrfda import RadarOptions

    files = sorted(lane.glob("ob0?.radar"))
    if not files:
        return {}
    nl = (lane / "namelist.input").read_text()

    def on(name):
        return bool(re.search(rf"^\s*{name}\s*=\s*(\.true\.|1\b)", nl, re.I | re.M))

    return {"radar": files, "radar_options": RadarOptions(
        use_rv=on("use_radar_rv"), use_rhv=on("use_radar_rhv"), use_rqv=on("use_radar_rqv"),
        null_echo=on("radar_non_precip_opt"))}


def main(lane: Path, work: Path) -> dict:
    case = prepare_case(lane, work / "case")
    c = build_window(case, work / "prepared", NSLOTS * SPS - SPS, every=SPS)
    win = c.window
    model = w4.WindowModel(win, SPS, lbc=os.environ.get("WOOF_L0_LBC", "wrfda"))
    assert model.moisture == "advect"
    m = re.search(r"cloud_cv_options\s*=\s*(\d)", (lane / "namelist.input").read_text())
    cloud = int(m.group(1)) if m else 0
    rad = radar_inputs(lane)
    fg = read_first_guess(lane / "fg", hydrometeors=bool(cloud or rad))
    hyb = hybrid_inputs(lane, fg)
    slots = slot_states(fg, {k: c.states[k] for k in range(0, win.nsteps + 1, SPS)}, radar=c.radar if rad else None)

    def nl_model(it, state):
        raise NotImplementedError("L0 runs one outer loop (the tutorial's max_ext_its 1)")

    lines = []
    r = analyse(lane / "be.dat", [lane / f"ob{n:02d}.ascii" for n in range(1, NSLOTS + 1)], fg, fgat=slots,
                time_window=WINDOW, ntmax=[50], eps=0.01, max_ext_its=1, check_rh=0,
                be_config=BeConfig(cloud_cv_options=cloud),
                var4d=f4.Var4D(model=model, nl_model=nl_model, var4d_bin=VAR4D_BIN, time_step=TIME_STEP,
                                hybrid_increment="wrfda"),
                write=lines.append, **hyb, **rad)
    log = (lane / "wrfda.out").read_text(errors="replace").splitlines()
    out = {"woof_cg": cg_lines(lines), "wrfda_cg": cg_lines(log),
           "cloud_cv_options": cloud,
           "woof_iterations": [x.iterations for x in r.cg], "nobs": r.nobs}
    final = {k: r.wrf[k] for k in WRF_FIELDS + HYDRO_FIELDS if k in r.wrf}
    out["increments"] = {"final": increment_agreement(fg, final, lane / "wrfvar_output")}
    if rad:
        out["radar"] = r.radar
        out["radar_slot_fields"] = sorted(c.radar[SPS])
    if hyb:
        out["hybrid"] = {"ne": hyb["ensemble"].ne, "alpha_hydrometeors": hyb["hybrid"].alpha_hydrometeors}
    out["dot"] = dot_check(model, np.random.default_rng(7))
    cp.get_default_memory_pool().free_all_blocks()
    return out


if __name__ == "__main__":
    res = main(Path(sys.argv[1]), Path(sys.argv[2]))
    res["generation"] = GENERATION
    print("RESULT " + json.dumps(res))
