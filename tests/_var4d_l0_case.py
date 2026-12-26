"""The 4D.5 L0 lane's domain as P3a's window on a woof physics forecast
(docs/dev/WRFDA-4DVAR-PLAN.md, "4D.5 (L0)"), for tests/_var4d_l0.py.

The WRFDA 4D-Var tutorial case (2008-02-05 12Z, 90x60x41, ``time_step`` 360 s) as
shipped (``tools/wrfda_oracle/run_4dvar.sh l0``): full physics in the nonlinear model
(``mp_physics 3``, ``cu_physics 1``, ``bl_pbl_physics 1``, ``sf_sfclay_physics 1``,
``sf_surface_physics 1``, ``ra_lw/sw_physics 1``, ``mp_zero_out 2``), ``diff_opt 1`` /
``km_opt 4`` and WRF's default dynamics.  WRFDA's TL and AD models run WRFPLUS's
simplified physics in its place (da_tl_model.inc); the window does the same
(``Window(physics="wrfplus")``, woof.grad.wrfplus.physics).

The base is woof's own nonlinear run (:func:`forecast`): the lane's first guess through
woof's wrfinput door (:func:`prepare_case`) and ``dycore.step`` with woof's physics
driver, every step's state handed to the window as its trajectory
(``Window.forward(trajectory=...)``, through :meth:`Window.trajectory_state`).  WRF's
own full-physics states are not readable from this WRFDA build (tests/_var4d_l1.py's
docstring), so the gate is tolerance-level: woof's forecast against WRF's.

Unlike L1 the import needs no workaround: ``diff_opt 1`` and ``mp_physics 3`` are what
the lane runs.  The window's boundary tables are the wrfbdy's first interval only
(12Z-18Z), as L1's.
"""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
import types
from pathlib import Path

import numpy as np

#: The WRF generation the forecast and the window follow (``mu_relax_generation`` /
#: ``diffusion_generation``; WOOF_VAR4D_GENERATION, default wrf_481: the gate of record
#: against WRFDA 4.8.1 + WRFPLUS 4.8.1; wrf_471 for the WRFDA 4.7.1 lane).  The testdata
#: carry a V3 TITLE, so the door keeps the engine defaults unless told.
GENERATION = os.environ.get("WOOF_VAR4D_GENERATION", "wrf_481")
if GENERATION not in ("wrf_471", "wrf_481"):
    raise SystemExit(f"WOOF_VAR4D_GENERATION must be wrf_471 or wrf_481, not {GENERATION!r}")

#: &groups the woof importer does not know (WRFDA's, WRFPLUS's and the SCM/TC ones).
_DROP_GROUPS = re.compile(r"^&(wrfvar\d+|radar_da|perturbation|scm|tc)\b", re.I)
#: real.exe / WRFDA keys the importer refuses or does not map.
_DROP_KEYS = {"t_extrap_type", "interp_type", "smooth_option", "nproc_x", "mp_physics_ad", "real_data_init_type",
              "io_form_auxhist7", "io_form_auxhist8", "frames_per_auxhist7", "frames_per_auxhist8",
              "history_interval"}


def woof_namelist(lane_namelist: str) -> str:
    """The lane's ``namelist.input`` as woof's importer takes it: the DA groups and the
    real.exe keys dropped, an hourly history."""
    out, skip = [], False
    for line in lane_namelist.splitlines():
        s = line.strip()
        if s.startswith("&"):
            skip = bool(_DROP_GROUPS.match(s))
            if skip:
                continue
            out.append(line)
            if s[1:].lower() == "time_control":
                out.append("history_interval=60,")
            continue
        if skip:
            if s == "/":
                skip = False
            continue
        m = re.match(r"\s*(\w+)\s*=", line)
        if m and m.group(1).lower() in _DROP_KEYS:
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def prepare_case(run_dir: Path, out: Path) -> Path:
    """``out``: the lane's first guess, boundaries and namelist as woof's door takes them."""
    run_dir, out = Path(run_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "namelist.input").write_text(woof_namelist((run_dir / "namelist.input").read_text()))
    shutil.copyfile(run_dir / "fg", out / "wrfinput_d01")
    shutil.copyfile(run_dir / "wrfbdy_d01", out / "wrfbdy_d01")
    return out


@dataclasses.dataclass
class Case:
    cfg: object          #: the forecast's RunConfig (the window swaps its physics)
    window: object
    states: list         #: the trajectory: state k (window inputs) at index k, 0..nsteps
    interval_seconds: float
    radar: dict          #: every ``every`` steps, the hydrometeors and 2 m fields radar slots read


def _first_interval(bounds):
    return dataclasses.replace(bounds, intervals=bounds.intervals[:1])


def forecast(inputs, nsteps: int, on_step) -> object:
    """woof's nonlinear run of the prepared case (``prepare_wrf_run``'s inputs): the
    restored state with woof's physics driver and the boundary clock, ``on_step(k,
    state)`` at state 0 and after each of ``nsteps`` steps.  Returns the state."""
    from woof.case_data import trace_gas_overrides_from_config
    from woof.core import dycore
    from woof.core.cam_ozone import cam_ozone_setup
    from woof.core.clock import resolve_clock
    from woof.core.radiation_composition import make_radiation
    from woof.core.state import refresh_model_time
    from woof.ingest.lateral_bc import attach_lateral_boundaries, bind_lateral_boundary_clock
    from woof.ingest.wrfinput import initialize_wrfinput_physics, restore_domain_state
    from woof.runtime import declared_constant_glw

    exp = inputs.experiment
    domain, bundle, grid = exp.root, inputs.domains[0], inputs.grids[0]
    cfg = domain.run
    state = restore_domain_state(bundle.restored, cfg)
    clock = resolve_clock(exp, lbc_interval_s=float(inputs.boundary_interval_seconds)).domain_clock(1)
    attach_lateral_boundaries(state, inputs.boundaries)
    bind_lateral_boundary_clock(state, clock)
    trace = trace_gas_overrides_from_config(inputs.experiment_config,
                                            expected_sha256=inputs.authority_sha256["experiment_config"])
    radiation = make_radiation(cfg, exp.start_time, bundle.restored.raw["XLAT"], bundle.restored.raw["XLONG"],
                               p_top=state.p_top, column_chunk=exp.column_chunk, trace_gas_overrides=trace)
    initialize_wrfinput_physics(state, bundle.restored, cfg, radiation=radiation,
                                radiation_start_time=exp.start_time,
                                radiation_latitude=bundle.restored.raw["XLAT"],
                                radiation_longitude=bundle.restored.raw["XLONG"], landuse=bundle.landuse,
                                constant_glw_wm2=declared_constant_glw(exp),
                                fractional_seaice=bundle.fractional_seaice,
                                cam_ozone=cam_ozone_setup(exp=exp, dc=domain, grid=grid))
    on_step(0, state)
    for k in range(1, nsteps + 1):
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        refresh_model_time(state, clock, kernel_launch=True)
        dycore.step(state, cfg, acoustic=True, refl_10cm_due=clock.history_rings_within_step())
        clock.advance()
        refresh_model_time(state, clock)
        # the history's reflectivity handoff, which no writer takes here
        if getattr(state.physics, "refl_10cm", None) is not None:
            state.physics.refl_10cm = None
        on_step(k, state)
    return state


def xland_of(state):
    """The land mask the window's surface drag reads (the physics driver's)."""
    fields = getattr(getattr(state, "physics", None), "fields", None) or {}
    xl = fields.get("xland")
    if xl is None:
        raise RuntimeError("the forecast's physics driver has no xland field")
    return xl


def build_window(case_dir: Path, work: Path, nsteps: int = 60, every: int = 0) -> Case:
    """The lane's binary64 window (``physics="wrfplus"``) on woof's forecast of
    :func:`prepare_case`'s directory: every step's state is the window's trajectory."""
    import cupy as cp

    from woof.da.var.nlmodel4d import _slot_hydro
    from woof.grad.wrfplus import model as M
    from woof.grad.wrfplus import window as W
    from woof.ingest.lateral_bc import attach_lateral_boundaries
    from woof.ingest.wrfinput import restore_domain_state
    from woof.wrfinput_door import resolve_wrfinput_run
    from woof.wrfinput_forecast import prepare_wrf_run

    run = resolve_wrfinput_run(Path(case_dir), scheme_selectors={"mu_relax_generation": GENERATION,
                                                                 "diffusion_generation": GENERATION})
    inputs = prepare_wrf_run(run, Path(work), run_seconds=21600)
    cfg = inputs.experiment.root.run
    # the window's own state: the same start, the first interval's tables, no clock
    wstate = restore_domain_state(inputs.domains[0].restored, cfg)
    attach_lateral_boundaries(wstate, _first_interval(inputs.boundaries))
    box = {}

    def on_step(k, state):
        if k == 0:
            wstate.physics = types.SimpleNamespace(fields={"xland": cp.asarray(xland_of(state)).copy()})
            box["win"] = W.Window(wstate, cfg, nsteps, dtype=np.float64, physics="wrfplus")
            box["states"], box["radar"] = [], {}
        x = box["win"].trajectory_state(state, cfg)
        if k == 0:   # WRFPLUS's start: the mu halo is the edge row (WindowModel halo_start)
            x[M.HALO][...] = x["mup"]
        box["states"].append(x)
        if every and k % every == 0:
            box["radar"][k] = {w: cp.asnumpy(a).copy() for w, a in _slot_hydro(state).items()}

    forecast(inputs, nsteps, on_step)
    win = box["win"]
    win.forward(trajectory=box["states"])
    iv = inputs.boundaries.intervals[0]
    cp.get_default_memory_pool().free_all_blocks()
    return Case(cfg=cfg, window=win, states=box["states"],
                interval_seconds=float(iv.end_seconds - iv.start_seconds), radar=box["radar"])
