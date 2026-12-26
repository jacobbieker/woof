"""WRFDA 4D-Var's nonlinear model on woof's forecast (EXPERIMENTAL;
docs/dev/WRFDA-4DVAR-PLAN.md, 4D.6.A4).

WRFDA's 4D-Var needs only the first guess at the window's start, the
lateral boundary file and each slot's observations: its nonlinear model
(WRFPLUS's ``wrf_run``, called from ``da_nl_model``, WRFDA 4.8.1
``var/da/da_4dvar/da_nl_model.inc``) runs the window from the first guess
with the namelist's full physics, and that run is both the trajectory the
TL and AD models are linearised about and every slot's first guess
(``nl_d01_<date>``, read by ``da_read_basicstates``).  Each outer loop
after the first reruns it from the analysis the previous loop left in
``grid`` (``da_solve.inc`` section [8], the tables updated with the loop's
boundary perturbation, ``da_transfer_xatowrf.inc:665-727``).

:class:`ForecastModel` is that nonlinear model on woof's forecast engine,
the one ``woof run`` drives from a real.exe handoff
(:func:`woof.wrfinput_door.resolve_wrfinput_run`,
:func:`woof.wrfinput_forecast.prepare_wrf_run`, ``dycore.step`` with the
physics driver and the boundary clock):

- :meth:`ForecastModel.run` (``it``, ``start``) writes ``start`` as the
  run's ``wrfinput_d01`` (loop 1: the first guess itself), runs
  ``nsteps`` steps and returns a :class:`~woof.da.var.outer4d.Trajectory`:
  the slot states (``FirstGuess`` objects on ``start``'s other fields, as
  :func:`~woof.da.var.analysis.analyse` takes ``fgat=``) and, with a
  window, every step's state for ``Window.forward(trajectory=...)``;
- with ``window=True`` the first run also builds the binary64 P3a window
  (:class:`woof.grad.wrfplus.window.Window`) on the start state and the
  boundary file's first interval, with WRFPLUS's simplified physics in
  place of the namelist's (``physics="wrfplus"``, da_tl_model.inc) when the
  namelist has any physics, and :meth:`window_model` wraps it as the
  :class:`~woof.da.var.window4d.WindowModel` WRFDA's TL and AD run;
- :meth:`nl_model` is ``Var4D.nl_model``: loop ``it``'s rerun from the
  analysis, its boundary tables the first interval's plus every earlier
  loop's ``FirstGuess.lbc_increment``.

The forecast is woof's production precision (binary32 on the device); the
window converts each step's state to binary64 (``Window.trajectory_state``).

**WRF options woof's forecast door refuses.**  WRFDA's adiabatic lane runs
``diff_opt = 0`` (no mixing), which the namelist importer refuses, and
``mp_physics = 0``, which it reads as a qv-only state P3a's moist window
cannot carry.  :func:`prepare_case` imports such a namelist as ``diff_opt
1, km_opt 4`` and Kessler (``mp_physics 1``, the wrfinput's physics
attributes patched to match), and :func:`run_config` runs the forecast and
the window as WRF's (``diff_opt 0, km_opt 1, khdif = kvdif = 0``;
``mp_physics 0`` with qc and qr zero): what tests/_var4d_l1_case.py did for
the L1 gate, here for every caller of this door.  Only those two; every
other refusal of the door stands.

The window covers one boundary interval: a window past the boundary
file's first interval is refused, as WRFDA refuses it (``init_4dvar``, "In
4D-Var assimilation window, lateral boundary update is not allowed").
``multi_interval=True`` (opt-in, woof's own) runs it over as many intervals
as it needs, each step on its interval's tables
(:mod:`woof.da.var.window4d`, "Several boundary intervals").

``use_adaptive_time_step`` is refused unless ``adaptive_step=True``
(opt-in, woof's own): loop 1's forecast chooses its steps as ``woof run``
does, landing on every slot; every later loop's forecast repeats them, and
the TL and AD step them too (:class:`AdaptiveSteps`), so the choice of the
step is not differentiated.  WRFDA has no reference for this: WRFPLUS's TL
and AD each call ``adapt_timestep`` themselves
(``wrftladj/solve_em_tl.F:283``, ``solve_em_ad.F:320``), the AD on a clock
running backwards, so neither repeats the nonlinear run's steps.

Derived from WRFDA 4.8.1 (``var/da/da_4dvar/da_nl_model.inc``,
``var/da/da_main/da_solve.inc``), public domain; see
``licenses/LICENSE-WRF-public-domain.txt``.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import re
import shutil
import types
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .outer4d import Trajectory

__all__ = ["ForecastModel", "SLOT_FIELDS", "prepare_case", "run_config", "woof_namelist"]

#: A slot's WRF prognostics -> the forecast state's (and the window's) names.
SLOT_FIELDS = {"U": "u", "V": "v", "W": "w", "PH": "php", "T": "thp", "MU": "mup", "P": "p_pert", "QVAPOR": "qv"}

#: What a radar slot reads besides (``ForecastModel(hydrometeors=True)``).
RADAR_FIELDS = {"QCLOUD": "qc", "QRAIN": "qr", "QICE": "qi", "QSNOW": "qs", "QGRAUP": "qg", "T2": "t2", "Q2": "q2"}

#: &groups woof's namelist importer does not know (WRFDA's, WRFPLUS's and the SCM/TC ones).
_DROP_GROUPS = re.compile(r"^&(wrfvar\d+|radar_da|perturbation|scm|tc)\b", re.I)
#: real.exe / WRFDA keys the importer refuses or does not map; the history is hourly.
_DROP_KEYS = {"t_extrap_type", "interp_type", "smooth_option", "nproc_x", "mp_physics_ad", "real_data_init_type",
              "io_form_auxhist7", "io_form_auxhist8", "frames_per_auxhist7", "frames_per_auxhist8",
              "history_interval"}
#: The physics attributes of an adiabatic (mp_physics 0) lane's wrfinput copy, imported as Kessler.
_ADIABATIC_ATTRS = {"MP_PHYSICS": 1, "RA_LW_PHYSICS": 0, "RA_SW_PHYSICS": 0, "SF_SFCLAY_PHYSICS": 0,
                    "SF_SURFACE_PHYSICS": 0, "BL_PBL_PHYSICS": 0, "CU_PHYSICS": 0}
_PHYSICS_KEYS = ("mp_physics", "ra_lw_physics", "ra_sw_physics", "sf_sfclay_physics", "sf_surface_physics",
                 "bl_pbl_physics", "cu_physics")


def _first(groups: dict, group: str, key: str, default=None):
    v = groups.get(group, {}).get(key)
    return default if not v else v[0]


def lane_overrides(namelist_text: str) -> dict:
    """The WRF options this door imports one way and runs another (module
    docstring): ``{"diff_opt0": bool, "mp_physics0": bool}``.
    ``mp_physics0`` is an adiabatic namelist (every physics package 0)."""
    from woof.fortran_namelist import parse_namelist_text

    groups = parse_namelist_text(namelist_text, allow_unset=True)
    groups = {g.lower(): {k.lower(): v for k, v in kv.items()} for g, kv in groups.items()}
    diff0 = _first(groups, "dynamics", "diff_opt") == 0
    adiabatic = all(int(_first(groups, "physics", k, 0) or 0) <= 0 for k in _PHYSICS_KEYS)
    return {"diff_opt0": bool(diff0), "mp_physics0": bool(adiabatic)}


def woof_namelist(namelist_text: str, overrides: dict | None = None) -> str:
    """WRFDA's ``namelist.input`` as woof's importer takes it: the DA groups
    and real.exe keys dropped, an hourly history, and :func:`lane_overrides`'
    import forms (``diff_opt 1, km_opt 4``; ``mp_physics 1``)."""
    ov = overrides or {}
    drop = set(_DROP_KEYS)
    if ov.get("diff_opt0"):
        drop |= {"diff_opt", "km_opt"}
    if ov.get("mp_physics0"):
        drop |= {"mp_physics"}
    out, skip = [], False
    for line in namelist_text.splitlines():
        s = line.strip()
        if s.startswith("&"):
            skip = bool(_DROP_GROUPS.match(s))
            if skip:
                continue
            out.append(line)
            group = s[1:].strip().lower()
            if group == "time_control":
                out.append("history_interval=60,")
            elif group == "physics" and ov.get("mp_physics0"):
                out.append("mp_physics=1,")
            elif group == "dynamics" and ov.get("diff_opt0"):
                out += ["diff_opt=1,", "km_opt=4,"]
            continue
        if skip:
            if s == "/":
                skip = False
            continue
        m = re.match(r"\s*(\w+)\s*=", line)
        if m and m.group(1).lower() in drop:
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def prepare_case(wrfinput, boundary, namelist_text: str, out, overrides: dict | None = None) -> Path:
    """``out``: ``wrfinput`` (copied as ``wrfinput_d01``), ``boundary``
    (``wrfbdy_d01``) and :func:`woof_namelist` of ``namelist_text``, as
    woof's wrfinput door reads a real.exe handoff."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ov = overrides or {}
    (out / "namelist.input").write_text(woof_namelist(namelist_text, ov))
    shutil.copyfile(wrfinput, out / "wrfinput_d01")
    if ov.get("mp_physics0"):
        import netCDF4

        from woof.io.netcdf_serialization import netcdf4_session

        with netcdf4_session(), netCDF4.Dataset(out / "wrfinput_d01", "a") as d:
            for k, v in _ADIABATIC_ATTRS.items():
                if k in d.ncattrs():
                    d.setncattr(k, np.int32(v))
    dst = out / "wrfbdy_d01"
    if not dst.exists():
        shutil.copyfile(boundary, dst)
    return out


def run_config(cfg, overrides: dict | None = None):
    """The RunConfig the forecast and the window run: ``cfg`` (the
    importer's) with :func:`lane_overrides`' WRF options restored."""
    ov = overrides or {}
    kw = {}
    if ov.get("diff_opt0"):
        kw.update(diff_opt=0, km_opt=1, khdif=0.0, kvdif=0.0)
    if ov.get("mp_physics0"):
        kw.update(mp_physics=0)
    return dataclasses.replace(cfg, **kw) if kw else cfg


def _has_physics(cfg) -> bool:
    return any(int(getattr(cfg, k, 0) or 0) > 0 for k in _PHYSICS_KEYS)


def _stamp(times: str, seconds: float) -> str:
    t = _dt.datetime.strptime(str(times)[:19], "%Y-%m-%d_%H:%M:%S") + _dt.timedelta(seconds=float(seconds))
    return t.strftime("%Y-%m-%d_%H:%M:%S")


def _window_intervals(bounds, seconds: float) -> int:
    """How many of ``bounds``' intervals a window of ``seconds`` from the first's start runs over."""
    first = bounds.intervals[0]
    t0 = float(first.start_seconds)
    if float(first.end_seconds) - t0 >= seconds - 1e-6:
        return 1   # a streamed series is not read past its first interval
    return max(1, sum(1 for iv in bounds.intervals if float(iv.start_seconds) - t0 < seconds - 1e-6))


def add_tables(bounds, tables: dict):
    """``bounds`` (``LateralBoundaries``) with ``tables`` (the window's
    names, ``lbc_<field>_<side>`` and ``..._t``, host arrays) added to its
    first interval's values and tendencies: the tables the next loop's
    nonlinear run reads (da_transfer_xatowrf.inc:665-727).  Names ending
    ``@<j>`` (a window over several intervals) go to interval ``j``."""
    later: dict = {}
    for n in [n for n in tables if "@" in n]:
        name, j = n.rsplit("@", 1)
        later.setdefault(int(j), {})[name] = tables[n]
    if later:
        ivs = list(_add_tables(bounds, {n: v for n, v in tables.items() if "@" not in n}).intervals)
        for j, tab in sorted(later.items()):
            if j >= len(ivs):
                raise ValueError(f"boundary increments for interval {j}; the forecast has {len(ivs)}")
            one = _add_tables(dataclasses.replace(bounds, intervals=(ivs[j],)), tab)
            ivs[j] = one.intervals[0]
        return dataclasses.replace(bounds, intervals=tuple(ivs))
    return _add_tables(bounds, tables)


def _add_tables(bounds, tables: dict):
    """:func:`add_tables` on the first interval."""
    from woof.ingest.lateral_bc import BoundaryInterval, FieldBoundary, SideBoundary

    if not tables:
        return bounds
    iv = bounds.intervals[0]
    fields = dict(iv.fields)
    seen = set()
    for f, fb in iv.fields.items():
        sides = {}
        for side in ("west", "east", "south", "north"):
            sb = getattr(fb, side)
            value, tend = np.array(sb.value, dtype=np.float64), np.array(sb.tendency, dtype=np.float64)
            for name, arr in ((f"lbc_{f}_{side}", value), (f"lbc_{f}_{side}_t", tend)):
                if name not in tables:
                    continue
                inc = np.asarray(tables[name], dtype=np.float64)
                if inc.shape != arr.shape:
                    raise ValueError(f"boundary increment {name} is {inc.shape}, the forecast's table {arr.shape}")
                arr += inc
                seen.add(name)
            if sb.time_law is not None and any(n in tables for n in (f"lbc_{f}_{side}", f"lbc_{f}_{side}_t")):
                raise NotImplementedError(f"boundary {f} {side} has a rational time law; the 4D-Var boundary "
                                          "increment is linear in time (WRF's wrfbdy tables)")
            sides[side] = SideBoundary(value, tend, sb.time_law)
        fields[f] = FieldBoundary(**sides)
    unknown = sorted(set(tables) - seen)
    if unknown:
        raise ValueError(f"boundary increments for tables the forecast does not have: {unknown}")
    first = BoundaryInterval(iv.start_seconds, iv.end_seconds, fields)
    return dataclasses.replace(bounds, intervals=(first,) + tuple(bounds.intervals[1:]))


class AdaptiveSteps:
    """The steps of an adaptive forecast of the window (opt-in, woof's own).

    The first run (:meth:`driver`, then :meth:`next` before each step) lets
    ``woof run``'s adaptive clock
    (:class:`woof.core.adaptive_clock.AdaptiveClockDriver`) choose each step
    from the CFL the last one measured, landing on every ``slot_seconds``,
    and records the CFL it read.  A later run (:meth:`replay`) feeds the
    clock those CFLs again, so it takes the same steps: the outer loops, the
    TL and the AD share one step sequence, and the cost stays a function of
    the state alone."""

    def __init__(self, slot_seconds: int, nslots: int):
        self.slot_seconds, self.nslots = int(slot_seconds), int(nslots)
        self.cfls: list = []
        self.configs: list = []          # each step's RunConfig
        self.slot_steps: list = [0]      # the state each slot is at
        self._read = None

    def replay(self) -> None:
        self._read = iter(tuple(self.cfls))

    def _cfl(self, grid_id):
        from woof.core.dycore import take_wrf_cfl

        if self._read is not None:
            return next(self._read)
        self.cfls.append(tuple(float(x) for x in take_wrf_cfl(grid_id)))
        return self.cfls[-1]

    def driver(self, domain, cfg, state, clock) -> None:
        from woof.core.adaptive_clock import AdaptiveClockDriver
        from woof.core.dycore import enable_wrf_cfl_recording

        enable_wrf_cfl_recording()
        self._clock, self._gid = clock, int(domain.grid_id)
        self._slot = self.slot_seconds * int(clock.tick_den)
        self._node = types.SimpleNamespace(cfg=dataclasses.replace(domain, run=cfg), state=state, clock=clock,
                                           parent=None, children=())
        self._driver = AdaptiveClockDriver(
            types.SimpleNamespace(root=self._node, node=lambda gid: self._node), cfl_source=self._cfl,
            tick_den=clock.tick_den,
            deadline_source=lambda clocks: (int(clock.ticks) // self._slot + 1) * self._slot)

    def next(self, k: int):
        """Choose step ``k`` (0-based); its RunConfig."""
        self._driver(k, {self._gid: self._clock})
        self._driver.before_step(self._gid)
        run = self._node.cfg.run
        if k < len(self.configs):
            if run != self.configs[k]:
                raise RuntimeError(f"4D-Var: step {k} of the rerun is {run.dt} s, the first run's {self.configs[k].dt} s")
        else:
            self.configs.append(run)
        return run

    def done(self, k: int) -> None:
        """After step ``k`` (1-based count): note the slot it lands on."""
        n, off = divmod(int(self._clock.ticks), self._slot)
        if off == 0 and n == len(self.slot_steps):
            self.slot_steps.append(k)

    @property
    def finished(self) -> bool:
        return int(self._clock.ticks) >= self._slot * (self.nslots - 1)


def forecast(inputs, cfg, bounds, nsteps: int, on_step: Callable, steps: AdaptiveSteps | None = None) -> object:
    """woof's nonlinear run of a prepared handoff (``prepare_wrf_run``'s
    ``inputs``) on ``cfg`` and ``bounds``: the restored state with woof's
    physics driver and the boundary clock, ``on_step(k, state)`` at state 0
    and after each of ``nsteps`` steps.  Returns the state.  ``steps``
    (:class:`AdaptiveSteps`): the adaptive clock chooses the steps instead,
    to the window's end."""
    from woof.case_data import trace_gas_overrides_from_config
    from woof.core import dycore
    from woof.core.cam_ozone import cam_ozone_setup
    from woof.core.clock import resolve_clock
    from woof.core.radiation_composition import make_radiation
    from woof.core.refl import consume_refl_10cm, peek_refl_10cm
    from woof.core.state import refresh_model_time
    from woof.ingest.lateral_bc import attach_lateral_boundaries, bind_lateral_boundary_clock
    from woof.ingest.wrfinput import initialize_wrfinput_physics, restore_domain_state
    from woof.runtime import declared_constant_glw

    exp = inputs.experiment
    domain, bundle, grid = exp.root, inputs.domains[0], inputs.grids[0]
    state = restore_domain_state(bundle.restored, cfg)
    if not int(cfg.mp_physics) and getattr(state, "qc", None) is not None:
        state.qc[...] = 0   # WRF's adiabatic moist array holds qv only (module docstring)
        state.qr[...] = 0
    clock = resolve_clock(exp, lbc_interval_s=float(inputs.boundary_interval_seconds)).domain_clock(1)
    attach_lateral_boundaries(state, bounds)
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
    if steps is not None:
        steps.driver(domain, cfg, state, clock)
    k = 0
    while (k < nsteps) if steps is None else not steps.finished:
        k += 1
        if steps is not None:
            cfg = steps.next(k - 1)
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        refresh_model_time(state, clock, kernel_launch=True)
        dycore.step(state, cfg, acoustic=True, refl_10cm_due=clock.history_rings_within_step())
        clock.advance()
        refresh_model_time(state, clock)
        # the history's reflectivity handoff, which no writer takes here:
        # consumed only to clear it, so the next due step can stash again
        if peek_refl_10cm(state) is not None:
            consume_refl_10cm(state)
        if steps is not None:
            steps.done(k)
        on_step(k, state)
    return state


def _xland(state):
    fields = getattr(getattr(state, "physics", None), "fields", None) or {}
    return fields.get("xland")


def _host(a) -> np.ndarray:
    return np.asarray(a.get() if hasattr(a, "get") else a, dtype=np.float64)


def _slot_array(state, w: str):
    """The forecast's array for :data:`SLOT_FIELDS` name ``w``, as WRF's
    history holds it: ``T`` is ``theta - 300`` and ``P`` is p'.  Strict
    mode stores both so (``thb = 300``, the carried p'); default mode holds
    ``theta - thb`` and the full pressure, re-expressed here in binary32
    (``(thb + thp) - 300`` and ``p - pb``, the words its history writes)."""
    if w == "p_pert":
        p = getattr(state, "p_perturbation", None)
        if p is not None:
            return p
        pb = state.pb if state.pb.ndim == 3 else state.pb[:, None, None]
        return state.p - pb
    if w == "thp":
        from woof import wrf_exact
        if wrf_exact.ENABLED:
            return state.thp
        thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
        return (thb + state.thp) - np.float32(300.0)
    return getattr(state, w)


def _slot_hydro(state) -> dict:
    """The forecast's hydrometeors and 2 m fields, those it has, for radar slots (:data:`RADAR_FIELDS`'s names)."""
    drv = getattr(getattr(state, "physics", None), "fields", None) or {}
    out = {w: getattr(state, w, None) for w in ("qc", "qr", "qi", "qs", "qg")}
    out.update({w: drv.get(w) for w in ("t2", "q2")})
    return {w: a for w, a in out.items() if a is not None}


def _slot_firstguess(base, arrays: dict, n: int, seconds: float, *, hydrometeors: bool = False):
    """Slot ``n``'s first guess: ``base``'s fields with :data:`SLOT_FIELDS`
    from ``arrays`` (woof's ``(k, j, i)`` names), stamped ``seconds`` after ``base``.

    ``hydrometeors``: also :data:`RADAR_FIELDS`, those ``arrays`` holds (slot 0 keeps ``base``'s; a model
    without rain leaves every slot without)."""
    from .analysis import HYDRO_FIELDS, FirstGuess

    fields = dict(base.fields)
    if n or (hydrometeors and "qr" not in arrays):   # the start's hydrometeors and 2 m fields are not this slot's
        drop = RADAR_FIELDS if hydrometeors else HYDRO_FIELDS
        fields = {k: v for k, v in fields.items() if k not in drop}
    if n and hydrometeors:
        fields.update({k: np.ascontiguousarray(_host(arrays[w]).transpose()).astype(np.float64)
                       for k, w in RADAR_FIELDS.items() if w in arrays})
    for k, w in SLOT_FIELDS.items():
        if k in fields:
            fields[k] = np.ascontiguousarray(_host(arrays[w]).transpose())
    return FirstGuess(path=base.path, fields=fields, attrs=dict(base.attrs), times=_stamp(base.times, seconds))


#: ``nonlinear``: woof's forecast (WRFPLUS's wrf_run with the namelist's full
#: physics) or the window's own binary64 run (WRFPLUS's simplified physics).
NONLINEAR = ("forecast", "window")


class ForecastModel:
    """woof's forecast as WRFDA 4D-Var's nonlinear model (module docstring).

    ``first_guess``: the WRF file at the window's start (the analysis's
    template and loop 1's start); ``boundary``: its ``wrfbdy_d01``;
    ``namelist_text``: WRFDA's ``namelist.input`` (its DA groups are
    dropped); ``work``: a scratch directory.  ``nslots`` and
    ``steps_per_slot`` are the window's (``var4d_bin / time_step``).
    ``window``: also build and linearise the P3a window (the TL/AD).
    ``nonlinear``: ``"forecast"`` (default) or ``"window"``: the window's
    own binary64 run is the nonlinear model (its physics WRFPLUS's
    simplified set; WRFDA's adiabatic lane, whose ``diff_opt 0`` woof's
    forecast refuses, runs it).  ``scheme_selectors``: the wrfinput door's
    generation selectors (``mu_relax_generation`` ...).  ``write``:
    progress lines.  ``multi_interval``: allow a window past the boundary
    file's first interval (module docstring).  ``adaptive_step``: allow the
    namelist's ``use_adaptive_time_step`` (module docstring).
    ``hydrometeors``: the slots carry the model's own (radar reads them).
    """

    def __init__(self, first_guess, boundary, namelist_text: str, work, *, nslots: int, steps_per_slot: int,
                 time_step: int, window: bool = True, nonlinear: str = "forecast",
                 scheme_selectors: dict | None = None, write: Callable[[str], None] | None = None,
                 multi_interval: bool = False, adaptive_step: bool = False, hydrometeors: bool = False):
        if nslots < 2 or steps_per_slot < 1:
            raise ValueError(f"nslots {nslots} and steps_per_slot {steps_per_slot}: the window needs at least two "
                             "slots and one step per slot")
        if nonlinear not in NONLINEAR:
            raise ValueError(f"nonlinear must be one of {NONLINEAR}, not {nonlinear!r}")
        if nonlinear == "window" and not window:
            raise ValueError("nonlinear='window' runs the TL window's own base: it needs window=True")
        self.first_guess = Path(first_guess)
        self.boundary = Path(boundary)
        self.namelist_text = namelist_text
        self.work = Path(work)
        self.nslots, self.sps, self.time_step = int(nslots), int(steps_per_slot), int(time_step)
        self.nsteps = (self.nslots - 1) * self.sps
        self.with_window = bool(window)
        self.nonlinear = nonlinear
        self.selectors = dict(scheme_selectors or {})
        self.multi_interval = bool(multi_interval)
        self.hydrometeors = bool(hydrometeors)
        if adaptive_step and nonlinear != "forecast":
            raise NotImplementedError("4D-Var: adaptive_step with nonlinear='window': the adaptive clock reads the "
                                      "forecast's CFL, which the window's own run does not measure")
        self.steps = AdaptiveSteps(self.sps * self.time_step, self.nslots) if adaptive_step else None
        self.write = write or (lambda line: None)
        self.overrides = lane_overrides(namelist_text)
        if nonlinear == "forecast" and self.overrides["diff_opt0"]:
            raise NotImplementedError("4D-Var: the namelist's diff_opt = 0 (no mixing): woof's forecast refuses it "
                                      "(diff_opt 1 or 2); run the window's own model as the nonlinear model "
                                      "(nonlinear='window', woof var --nl-model window)")
        self.window = None
        self.physics = None
        self.cfg = None
        self.lbc_total: dict = {}
        self.runs = 0

    # ------------------------------------------------------------------ the run

    def _inputs(self, it: int, wrfinput: Path):
        from woof.wrfinput_door import resolve_wrfinput_run
        from woof.wrfinput_forecast import prepare_wrf_run

        case = prepare_case(wrfinput, self.boundary, self.namelist_text, self.work / f"loop{it:02d}" / "case",
                            self.overrides)
        run = resolve_wrfinput_run(case, scheme_selectors=self.selectors or None)
        # a rerun starts from the analysis: the boundary's first record is the
        # first guess's coupling, as WRFDA's grid keeps the first guess's tables
        inputs = prepare_wrf_run(run, self.work / f"loop{it:02d}" / "prepared",
                                 run_seconds=float(self.nsteps * self.time_step),
                                 boundary_pair_file=None if it == 1 else self.first_guess)
        cfg = run_config(inputs.experiment.root.run, self.overrides)
        self._check_clock(cfg)
        self._check_intervals(inputs.boundaries)
        return inputs, cfg

    def _check_clock(self, cfg) -> None:
        """The forecast's ``time_step`` is the window's, and its clock the one asked for."""
        if float(cfg.dt) != float(self.time_step):
            raise ValueError(f"4D-Var: the namelist's time_step is {cfg.dt} s, the window's {self.time_step} s "
                             "(WRFDA's time_step drives the nonlinear, TL and AD models alike)")
        adaptive = bool(getattr(cfg, "use_adaptive_time_step", False))
        if adaptive and self.steps is None:
            raise ValueError("4D-Var: use_adaptive_time_step; woof's 4D-Var models step at the fixed time_step "
                             "unless the adaptive clock is opted into (adaptive_step=True, --var4d-adaptive-step)")
        if self.steps is not None and not adaptive:
            raise ValueError("4D-Var: adaptive_step needs the namelist's use_adaptive_time_step = .true.")

    def _check_intervals(self, boundaries) -> None:
        """Refuse a window past the first boundary interval (past the last, with ``multi_interval``)."""
        iv = boundaries.intervals[0]
        seconds = self.nsteps * self.time_step
        if float(iv.end_seconds - iv.start_seconds) < seconds - 1e-6:
            if not self.multi_interval:
                raise NotImplementedError(
                    f"4D-Var: the window ({seconds} s) runs past the boundary file's first interval "
                    f"({iv.end_seconds - iv.start_seconds:g} s), which WRFDA refuses (init_4dvar); woof's own "
                    "window over several intervals is opt-in (multi_interval=True, --var4d-multi-interval)")
            last = boundaries.intervals[-1]
            if float(last.end_seconds - iv.start_seconds) < seconds - 1e-6:
                raise ValueError(f"4D-Var: the window ({seconds} s) runs past the boundary file's last interval "
                                 f"(its end, {last.end_seconds - iv.start_seconds:g} s)")

    def _build_window(self, inputs, cfg, state) -> None:
        """The binary64 window on the start state and the first interval's
        tables (``state``: the forecast's state 0, whose physics driver
        holds the land mask WRFPLUS's surface drag reads)."""
        import cupy as cp

        from woof.grad.wrfplus import window as W
        from woof.ingest.lateral_bc import attach_lateral_boundaries
        from woof.ingest.wrfinput import restore_domain_state

        self.cfg = cfg
        self.physics = "wrfplus" if _has_physics(cfg) else None
        wstate = restore_domain_state(inputs.domains[0].restored, cfg)
        if not int(cfg.mp_physics) and getattr(wstate, "qc", None) is not None:
            wstate.qc[...] = 0
            wstate.qr[...] = 0
        n = _window_intervals(inputs.boundaries, self.nsteps * self.time_step)
        attach_lateral_boundaries(wstate, dataclasses.replace(inputs.boundaries,
                                                              intervals=inputs.boundaries.intervals[:n]))
        if self.physics is not None:
            xl = _xland(state)
            if xl is None:
                raise RuntimeError("the forecast's physics driver has no xland field")
            wstate.physics = types.SimpleNamespace(fields={"xland": cp.asarray(xl).copy()})
        # an adaptive run's steps are known when it ends: until then, a window of
        # the first step converts its states (trajectory_state)
        configs = None if self.steps is None else (self.steps.configs or [cfg])
        self.window = W.Window(wstate, cfg, self.nsteps if configs is None else len(configs), dtype=np.float64,
                               physics=self.physics, checkpoint_every=1, configs=configs,
                               intervals="one" if n == 1 else "many")

    def run(self, it: int, start) -> Trajectory:
        """Loop ``it``'s nonlinear run from ``start`` (loop 1: the first
        guess; later, the previous loop's analysis, a ``FirstGuess``)."""
        import cupy as cp

        from .analysis import read_first_guess, write_analysis_file

        if it == 1 or start is None:
            base = read_first_guess(self.first_guess, hydrometeors=self.hydrometeors)
            wrfinput = self.first_guess
        else:
            base = start
            if start.lbc_increment:
                for k, v in start.lbc_increment.items():
                    v = np.asarray(v, dtype=np.float64)
                    self.lbc_total[k] = self.lbc_total[k] + v if k in self.lbc_total else v.copy()
            if self.nonlinear == "window":
                return self._window_run(it, start)
            (self.work / f"loop{it:02d}").mkdir(parents=True, exist_ok=True)
            wrfinput = write_analysis_file(start, start.fields, self.work / f"loop{it:02d}" / "analysis_in.nc")
        inputs, cfg = self._inputs(it, Path(wrfinput))
        if self.nonlinear == "window":   # loop 1: the forecast only initialises the physics (no step)
            forecast(inputs, cfg, inputs.boundaries, 0, lambda k, state: self._build_window(inputs, cfg, state))
            return self._window_run(it, base)
        bounds = add_tables(inputs.boundaries, self.lbc_total)
        build = self.with_window and self.window is None
        keep_all = self.with_window
        box = {"states": [], "slots": {}}

        land = None
        if self.steps is not None and self.steps.configs:
            self.steps.replay()

        def on_step(k, state):
            nonlocal land
            if k == 0 and build:
                self._build_window(inputs, cfg, state)
                xl = _xland(state)
                land = None if xl is None else cp.asarray(xl).copy()
            if keep_all:
                from woof.grad.wrfplus import model as M

                x = self.window.trajectory_state(state, cfg)
                if k == 0:   # WRFPLUS's start: the mu halo is the edge row (WindowModel halo_start)
                    halo = getattr(M, "HALO", None)
                    if halo is not None and halo in x:
                        x[halo][...] = x["mup"]
                box["states"].append(x)
            at = k // self.sps if k % self.sps == 0 else None
            if self.steps is not None:
                at = self.steps.slot_steps.index(k) if k in self.steps.slot_steps else None
            if at is not None:
                box["slots"][at] = {w: _host(_slot_array(state, w)) for w in SLOT_FIELDS.values()}
                if self.hydrometeors:
                    box["slots"][at].update({w: _host(a).copy() for w, a in _slot_hydro(state).items()})

        what = "full physics" if _has_physics(cfg) else "adiabatic"
        if self.steps is None:
            self.write(f"4D-Var: nonlinear model (woof forecast), outer loop {it}: {self.nsteps} steps of "
                       f"{self.time_step} s ({what})")
        forecast(inputs, cfg, bounds, self.nsteps, on_step, self.steps)
        if self.steps is not None:
            dts = [float(c.dt) for c in self.steps.configs]
            self.write(f"4D-Var: nonlinear model (woof forecast), outer loop {it}: {len(dts)} adaptive steps of "
                       f"{min(dts):g}-{max(dts):g} s ({what}{', loop 1 steps' if it > 1 else ''})")
            if build:   # now over every step
                self._build_window(inputs, cfg, types.SimpleNamespace(
                    physics=types.SimpleNamespace(fields={} if land is None else {"xland": land})))
        self.runs += 1
        slots = [_slot_firstguess(base, box["slots"][n], n, n * self.sps * self.time_step,
                                  hydrometeors=self.hydrometeors)
                 for n in range(self.nslots)]
        states = box["states"] if keep_all else None
        box.clear()
        cp.get_default_memory_pool().free_all_blocks()
        return Trajectory(slots=slots, states=states)

    def _window_run(self, it: int, base) -> Trajectory:
        """The window's own run from ``base`` (loop 1: its start state; later
        the analysis's prognostics on it, WRFPLUS's start), on its tables
        (which already hold the earlier loops' boundary increments:
        ``WindowModel.add_boundary_increment``).  Loop 1 leaves the window
        linearised about it; later loops return ``Trajectory.start`` for
        ``WindowModel.relinearise`` to rerun under its policy."""
        import cupy as cp

        from woof.grad.wrfplus import model as M

        from .analysis import HYDRO_FIELDS
        from .transfer4d import HYDRO_TL_KEYS
        from .window4d import to_window

        win = self.window
        self.write(f"4D-Var: nonlinear model (the window, binary64), outer loop {it}: {self.nsteps} steps of "
                   f"{self.time_step} s ({'WRFPLUS physics' if self.physics else 'adiabatic'})")
        x0 = None
        if it > 1:
            x0 = {n: win._start[n].copy() for n in win.inputs}
            hydro = dict(zip(HYDRO_FIELDS, HYDRO_TL_KEYS)) if self.physics and win.mp_physics else {}   # cloud_cv_options
            for k, w in {**SLOT_FIELDS, **hydro}.items():
                if w in x0 and k in base.fields:
                    x0[w][...] = cp.asarray(to_window(base.fields[k]))
            halo = getattr(M, "HALO", None)
            if halo is not None and halo in x0:
                x0[halo][...] = x0["mup"]                 # WRFPLUS's start
            x0["muts"][...] = win._start["mub2d"] + x0["mup"]
        else:
            halo = getattr(M, "HALO", None)
            if halo is not None and halo in win._start:
                win._start[halo][...] = win._start["mup"]   # WRFPLUS's start (WindowModel halo_start)
        end = win.forward(x0)
        self.runs += 1
        run = {**{k: win._checkpoints[k] for k in range(0, win.nsteps, win.every)}, win.nsteps: end}
        slots = [_slot_firstguess(base, run[n * self.sps], n, n * self.sps * self.time_step,
                                  hydrometeors=self.hydrometeors)
                 for n in range(self.nslots)]
        return Trajectory(slots=slots, start=x0) if it > 1 else Trajectory(slots=slots)

    # ------------------------------------------------------------- the models

    def first(self) -> Trajectory:
        """Loop 1's run, the window linearised about it (``window=True``)."""
        traj = self.run(1, None)
        if self.with_window and traj.states is not None:
            self.window.forward(trajectory=traj.states)
        return traj

    def window_model(self, **kw):
        """The :class:`~woof.da.var.window4d.WindowModel` over the window
        (after :meth:`first`); ``kw`` goes to it (``lbc``, ``checkpoint``)."""
        from .window4d import WindowModel

        if self.window is None:
            raise RuntimeError("window_model() before first(): the window is built by the first run")
        if self.steps is not None:
            return WindowModel(self.window, None, slot_steps=self.steps.slot_steps, **kw)
        return WindowModel(self.window, self.sps, **kw)

    def nl_model(self, it: int, state) -> Trajectory:
        """``Var4D.nl_model``: WRFDA's ``da_nl_model(it)`` from ``state``."""
        return self.run(it, state)
