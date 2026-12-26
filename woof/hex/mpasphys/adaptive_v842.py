"""Adaptive time step on the MPAS v8.4.2 suite route (R2; HEX-WRF parity item 4.1 on the default route).

WRF's ``use_adaptive_time_step`` on the suite route.  MPAS-A has no adaptive step of its own, so this is WRF's
controller (:mod:`woof.core.adaptive_timestep`) driven by the same hex clock the WOOF column route uses
(:class:`woof.hex.adaptive_dt.HexAdaptiveClock`: WRF targets, 1/64 s lattice, landings), measured by the same
edge and coordinate-vertical Courant probe (:class:`woof.hex.adaptive_dt.MeshCflProbe`) and re-admitting the same
dycore fields (``config_dt``, ``config_number_of_sub_steps``).  What this module adds is what the suite route
holds at its step:

* the framework clock: ``PhysicsClock.dt`` (``mpas_timekeeping``) advances by the live step;
* the physics manager: ``PhysicsManager.dt`` (the alarm look-ahead) and each slot's ``dt`` that is welded to the
  step (no ``config_*_interval``) follow the live step; a slot with an interval keeps it, and its alarm rings on
  model time, which the clock lands on exactly;
* the convection interval (``config_conv_interval``): its alarm rings on model time and ``n_cu`` is derived from
  the live step (below), so the scheme runs once per interval, not once per fixed count of steps; the
  Kain-Fritsch kernel, which also tests ``n_cu`` against the step number, is told to trust the alarm
  (``PhysicsManager.model_time_convection``);
* the physics module scalars ``mpas_atmphys_manager`` derives from the step (``dt_dyn``, ``dt_microp``,
  ``n_microp``, the welded ``dt_radt*``/``dt_cu``/``dt_pbl``, ``n_cu``):
  :func:`woof.hex.mpasphys.framework_init_v842.step_scalars`, the operations ``physics_run_init`` uses.

The deadlines are every recurring physics alarm, every stream interval (history, diagnostics, the lateral boundary
records) and the run end, so each fires at the time it would on the fixed step.

Off by default.  With ``--adaptive-timestep off`` nothing here is imported and the route's step loop is the fixed
step's, unchanged.  What the adaptive step cannot yet run with on this route is refused by name
(:func:`door_refusal`, :func:`runtime_refusal`).
"""

from __future__ import annotations

from fractions import Fraction
import os
from typing import Any, Iterator, Mapping

#: The physics table this mode admits: MPAS-A v8.4.2's own suites.  The RRFS fork's manager is its own class.
TABLE_KEY = "mpasphys_v842"

#: Physics slots whose ``dt`` is the step when they have no interval (PhysicsManager.__init__), and the slots that
#: take the PBL's ``dt`` (OML, sea ice, GWDO, NGW; Noah under RP6).
_BASE_SLOTS = ("radiation_lw", "radiation_sw", "convection", "pbl")
_PBL_SLOTS = ("oml", "seaice", "gwdo", "ngw", "land_surface")

#: Packages whose diagnostics read the step once, at setup (woof.hex.mpasdiag), so they would weight a varying
#: step by the first one.
_DIAGNOSTIC_PACKAGES = {
    "acc_diag_v842": "the accumulated-precipitation/tendency diagnostics weight by the step read at setup",
    "reduction_diag_v842": "the reduction diagnostics weight by the step read at setup",
    "afwa_diag_v842": "the AFWA diagnostics hold the step read at setup",
    "lightning_diag_v842": "the lightning diagnostics hold the step read at setup",
    "hailcast_diag_v842": "HAILCAST holds the step read at setup",
    "spacewx_diag_v842": "the space-weather diagnostics hold the step read at setup",
}


def requested(arguments: Any) -> bool:
    return (getattr(arguments, "adaptive_timestep", "off") or "off") != "off"


def door_refusal(arguments: Any, config: Any, *, library: bool) -> str | None:
    """The first thing the suite route's adaptive step cannot run with, as a sentence; ``None`` when none."""

    if not requested(arguments):
        return None
    from .. import adaptive_dt

    problem = adaptive_dt.refusal(arguments)
    if problem is not None:
        return problem
    lead = "--adaptive-timestep on the MPAS suite route"
    table = getattr(config, "table_key", TABLE_KEY)
    if table != TABLE_KEY:
        return (f"{lead} with the {table} physics table: the adaptive step drives MPAS-A v8.4.2's own physics "
                "manager; this table's manager is its own class")
    if library:
        return f"{lead} with a named native MPAS library: the native framework clock takes one fixed step"
    if getattr(arguments, "hosts", None) is not None or os.environ.get("WOOF_HEX_HOSTS"):
        return f"{lead} with --hosts: the ranks share one fixed step"
    for name in ("restart_from", "checkpoint_hours"):
        value = getattr(arguments, name, None)
        if value not in (None, False, "", ()):
            return (f"{lead} with --{name.replace('_', '-')}: a suite-route checkpoint carries the fixed step's "
                    "physics clock, not the adaptive clock's state")
    if not os.environ.get("WOOF_HEX_MESH_EPOCH") and any(
            key.startswith("WOOF_HEX_MOVING") and value for key, value in os.environ.items()):
        return f"{lead} with a moving region (WOOF_HEX_MOVING_*): the move hooks run on a fixed step count"
    from .. import turbo_controls

    if turbo_controls.fwd_speed_enabled() or turbo_controls.fast_dycore_enabled():
        return (f"{lead} with the fast native dycore (GPUWM_FWD_SPEED / WOOF_HEX_FAST_DYCORE): it plans its "
                "sub-steps for one step length")
    if os.environ.get("WOOF_HEX_LEARNED_CORRECTION"):
        return f"{lead} with WOOF_HEX_LEARNED_CORRECTION: the correction binds the route's fixed step"
    if os.environ.get("WOOF_NN_CONFIG"):
        return f"{lead} with --nn: the NN column seat binds the route's fixed step"
    if os.environ.get("WOOF_HEX_RADAR_MINUTES"):
        return (f"{lead} with WOOF_HEX_RADAR_MINUTES: the radar columns are marked at whole multiples of the fixed "
                "step")
    return None


def runtime_refusal(*, layout: Any, config: Any, library: Any, moving: Any, execution: Any,
                    attachments: Mapping[str, Any]) -> str | None:
    """The backstop before the first step: the namelist and the run's attachments, as the route built them."""

    lead = "--adaptive-timestep on the MPAS suite route"
    if library is not None:
        return f"{lead} with a native MPAS library: the native framework clock takes one fixed step"
    if moving is not None and not epoch_segment(moving):
        return (f"{lead} with a moving region or a checkpoint route: their hooks and carriers hold the fixed "
                "step's clock")
    if execution is not None:
        return f"{lead} with a rank or cycling execution: its ranks and analyses share one fixed step"
    configs = layout.configs
    if configs.get("config_do_restart") and moving is None:
        return f"{lead} with config_do_restart: a restart carries the fixed step's physics clock"
    if str(configs.get("config_IAU_option", "off")).strip().lower() not in ("off", ""):
        return f"{lead} with config_IAU_option: the IAU weights are one fraction per fixed step"
    for name, value in attachments.items():
        if value is not None and value is not False:
            return f"{lead} with {name}: it runs on the fixed step"
    return None


def epoch_segment(moving: Any) -> bool:
    """Whether ``moving`` is one segment of a run that changes its mesh (``woof hex amr``) and nothing more.

    Its hooks act at frames, the stop and the start only, which are whole numbers of the nominal step, so they are
    given those (:meth:`SuiteAdaptiveRun.hook_step`).  The clock starts over at its starting step on every mesh: the
    Courant numbers of the old mesh say nothing about finer cells.  A checkpoint resumes inside a mesh and would have
    to carry the clock.
    """

    from .moving_v842 import MovingRoute

    return type(moving) is MovingRoute and not moving.shock


def diagnostics_refusal(diagnostics: Any) -> str | None:
    """Output diagnostics that read the step once at setup (woof.hex.mpasdiag)."""

    if diagnostics is None:
        return None
    for attribute, (package, reason) in (
            ("accdiag", ("acc_diag", _DIAGNOSTIC_PACKAGES["acc_diag_v842"])),
            ("reduction", ("reduction_diag", _DIAGNOSTIC_PACKAGES["reduction_diag_v842"])),
            ("afwa", ("afwa_diag", _DIAGNOSTIC_PACKAGES["afwa_diag_v842"])),
            ("lightning", ("lightning_diag", _DIAGNOSTIC_PACKAGES["lightning_diag_v842"])),
            ("hailcast", ("hailcast_diag", _DIAGNOSTIC_PACKAGES["hailcast_diag_v842"])),
            ("spacewx", ("spacewx_diag", _DIAGNOSTIC_PACKAGES["spacewx_diag_v842"]))):
        if getattr(diagnostics, attribute, None) is not None:
            return f"--adaptive-timestep on the MPAS suite route with the {package} package: {reason}"
    return None


def welded_slots(manager: Any) -> frozenset[str]:
    """The physics slots whose ``dt`` is the dynamics step (PhysicsManager.__init__): no interval of their own."""

    welded = {slot for slot in _BASE_SLOTS if slot not in manager.alarms}
    if "pbl" in welded:
        welded.update(slot for slot in _PBL_SLOTS if slot in manager.scheme_dt)
    return frozenset(slot for slot in welded if manager.scheme_dt.get(slot) == manager.dt)


def stream_periods(streams: Any) -> list[Fraction]:
    """Every fixed recurring stream interval (output and input), as deadlines from the run start."""

    from .driver_v842 import interval_seconds

    periods: list[Fraction] = []
    for stream in streams:
        for text in (getattr(stream, "output_interval", "none"), getattr(stream, "input_interval", "none")):
            try:
                value = interval_seconds(str(text))
            except ValueError:
                # initial_only, output_interval, a calendar month: no fixed recurring time to land on
                continue
            if value is not None and value > 0:
                periods.append(value)
    return periods


class SuiteAdaptiveRun:
    """The suite route's step loop on the adaptive clock: step numbers, the live step, rebinding, measuring."""

    def __init__(self, options: Any, *, dycore: Any, session: Any, native: Any, mesh: Any, vertical: Any,
                 layout: Any, streams: Any, end: Fraction, moving: Any = None):
        from .. import adaptive_dt

        self.options = options
        self.dycore = dycore
        self.session = session
        self.native = native
        self.configs = layout.configs
        manager = session.driver.manager
        self.manager = manager
        self.welded = welded_slots(manager)
        # The convection alarm is the only test of whether convection runs this step (see the module docstring).
        manager.model_time_convection = "convection" in manager.alarms
        # A segment after a mesh change carries the alarms' phase (moving_v842.restore_alarm_phase).
        alarms = [(alarm.period, alarm.next_ring) for alarm in manager.alarms.values()]
        periods = [*alarms, *((period, 0) for period in stream_periods(streams))]
        if moving is not None and moving.control is not None:
            frame = Fraction(str(moving.frame_seconds))
            periods.append((frame, -Fraction(str(moving.offset_seconds))))
        for period in (value for pair in periods for value in pair):
            if period * adaptive_dt.PRECISION != int(period * adaptive_dt.PRECISION):
                raise ValueError(f"--adaptive-timestep: the period {period} s is not a whole number of "
                                 f"1/{adaptive_dt.PRECISION} s, so the adaptive clock cannot land on it")
        self.clock = adaptive_dt.HexAdaptiveClock(options, end=Fraction(end), periods=periods)
        dims = layout.dimensions
        n_cells = int(dims.get("nCellsSolve", dims["nCells"]))
        n_edges = int(dims.get("nEdgesSolve", dims["nEdges"]))
        self.probe = adaptive_dt.MeshCflProbe(dycore.cp, dc_edge=mesh.dcEdge, rdzu=vertical.rdzu,
                                              fzm=vertical.fzm, fzp=vertical.fzp, n_cells=n_cells,
                                              n_edges=n_edges)
        self.probe.attach(dycore)
        self.plan = None
        self.final_step: int | None = None
        self.exact_time: dict[int, Fraction] = {0: Fraction(0)}
        self.dt = float(options.starting_dt)
        self.row = Fraction(options.row_dt)
        self.steps_nominal = int(Fraction(end) / self.row)

    def request_step(self, step: int) -> int:
        """The native request's step at the end of ``step`` (its frames are sealed against ``steps`` of ``dt``)."""

        count = self.exact_time[int(step)] / self.row
        if count.denominator != 1:
            raise ValueError(f"adaptive step {step} ends at {self.exact_time[int(step)]} s, not a whole number of "
                             f"the request's {self.row} s steps, so its frame has no native request step")
        return int(count)

    def hook_step(self, step: int) -> int | None:
        """The nominal step a mesh change's hooks see at the end of ``step``; None between two of them."""

        count = Fraction(self.plan.end if step not in self.exact_time else self.exact_time[step]) / self.row
        return int(count) if count.denominator == 1 else None

    def bind_output(self, output: Any) -> None:
        """Seal each history frame against the native request's step at its time (streams_output_v842)."""

        output._identity_step = self.request_step

    # -- the loop's side ---------------------------------------------------------------------------------------
    def steps(self) -> Iterator[int]:
        """Step 0 (the initial frame), then one number per adaptive step until the run end."""

        yield 0
        while not self.clock.finished:
            plan = self.clock.propose()
            self.plan = plan
            self._rebind(plan)
            if plan.end >= self.clock.end:
                self.final_step = plan.step
            yield plan.step
            if self.clock.pending is not None:
                # The body ended without closing the step (a refusal broke the loop elsewhere).
                self.clock.abandon()
                return

    def bound(self, step: int) -> int:
        """The loop's ``steps``: this step when it is the last, otherwise one past it."""

        return step if (self.final_step == step or (step == 0 and self.clock.finished)) else step + 1

    def start_seconds(self, step: int) -> float:
        return float(self.exact_time[step - 1])

    def seconds_at(self, step: int) -> float:
        if step in self.exact_time:
            return float(self.exact_time[step])
        return float(self.plan.end)

    def _rebind(self, plan: Any) -> None:
        import numpy as np
        from .. import adaptive_dt
        from .framework_calendar_v842 import interval_from_rkind
        from .framework_init_v842 import step_scalars

        dt = float(plan.dt)
        self.dt = dt
        dycore = self.dycore
        dycore.readmit_adaptive_step(adaptive_dt.adaptive_step_config(dycore.config, dt=dt,
                                                                      substeps=int(plan.substeps)))
        regional = getattr(dycore, "regional_v841", None)
        if regional is not None and hasattr(regional, "outer_dt"):
            regional.outer_dt = dt
        graphs = getattr(dycore, "subcycle_graphs", None)
        if graphs is not None:
            graphs.note_step()
        # The framework clock (PhysicsClock.advance) and the physics manager's look-ahead and welded slots.
        clock = self.native.clock_state
        clock.dt = interval_from_rkind(dt)
        manager = self.manager
        step = Fraction(str(dt))
        for slot in self.welded:
            manager.scheme_dt[slot] = step
        manager.dt = step
        # The module scalars physics_run_init derived from the step, with its operations.
        for name, value in step_scalars(self.configs, np.float32(float(clock.dt))).items():
            kind = self.native.abi["variables"][name]["kind"]
            self.native.put_variable(name, np.array(value, np.float32 if kind == "real" else np.int32))

    def after_step(self, step: int) -> None:
        plan = self.clock.pending
        if plan is None or plan.step != step:
            raise RuntimeError(f"adaptive step {step} closed out of order")
        saved = self.dycore.atmosphere.saved
        vert, horiz = self.probe.rates(normal_velocity=saved.normal_velocity)
        self.clock.commit(vert_rate=vert, horiz_rate=horiz)
        self.exact_time[step] = plan.end
        self.plan = None

    def write_series(self, path: Any) -> None:
        import json
        from pathlib import Path

        with Path(path).open("w", encoding="utf-8") as stream:
            for row in self.clock.series:
                stream.write(json.dumps(row, sort_keys=True) + "\n")

    def receipt(self) -> dict[str, Any]:
        return {**self.options.receipt(), "route": "MPAS v8.4.2 suite (R2)", "summary": self.clock.summary(),
                "cfl": self.probe.receipt(), "welded_slots": sorted(self.welded),
                "deadline_periods": [str(period) if not first else f"{period} from {first}"
                                     for period, first in self.clock.periods]}


def attach(arguments: Any, *, config: Any, layout: Any, dycore: Any, session: Any, native: Any, mesh: Any,
           vertical: Any, streams: Any, dt: float, steps: int, library: Any, moving: Any, execution: Any,
           diagnostics: Any, attachments: Mapping[str, Any], output: Any = None) -> SuiteAdaptiveRun:
    """The run's adaptive clock, or a named refusal of what it cannot run with."""

    from .. import adaptive_dt

    problem = (runtime_refusal(layout=layout, config=config, library=library, moving=moving, execution=execution,
                               attachments=attachments)
               or diagnostics_refusal(diagnostics))
    if problem is not None:
        raise ValueError(problem)
    configs = layout.configs
    options = adaptive_dt.resolve_options(
        arguments, row_dt=float(dt), row_substeps=int(dycore.config.config_number_of_sub_steps),
        order=int(getattr(dycore.config, "config_time_integration_order",
                      configs.get("config_time_integration_order", 2))), center_latitude=_center_latitude(mesh))
    row = Fraction(str(float(dt)))
    run = SuiteAdaptiveRun(options, dycore=dycore, session=session, native=native, mesh=mesh, vertical=vertical,
                           layout=layout, streams=streams, end=int(steps) * row, moving=moving)
    if output is not None:
        run.bind_output(output)
    return run


def _center_latitude(mesh: Any) -> float | None:
    import numpy as np

    lat = getattr(mesh, "latCell", None)
    if lat is None:
        return None
    lat = np.asarray(lat, dtype=np.float64)
    return float(np.degrees(np.mean(lat))) if lat.size else None
