"""Digital filter initialisation (DFI) for hex forecasts on the MPAS suite route (opt-in).

MPAS-A has no DFI; this is WRF's (``share/dfi.F``, byte-identical in WRF 4.6.1, 4.7.1 and 4.8.1), carried onto
the hex mesh with the WRF route's own pieces rather than copies of them:

* the filter coefficients and the pass schedule come from the Rust DFI runtime the WRF route uses
  (``woof.core.dfi_runtime.weights`` and ``lifecycle``, ``tools/dfi-runtime``), so every ``dfi_nfilter`` (0-8)
  has WRF's coefficient words;
* the weighted sums and the final normalisation run in the WRF route's CUDA row kernels (``dfi.cu``:
  ``dfi_accumulate_fields``, ``dfi_advance_coefficient``, ``dfi_reset_fields``), which are layout free;
* the controls are held to WRF's limits (``woof.dfi_control.validate_dfi_controls``).

Every selector runs on one card (CUDA, or Metal through the backend facade), fixed step, from a fresh start,
as legs of the ordinary forecast.

DFL (``dfi_opt = 1``, digital filter launch; ``run_dfl``):

1. the filter leg integrates forward from the analysis to ``dfi_fwdstop_seconds``, sampling the dycore's
   prognostic state after every step (``DflFilter.sample``, step 0 included), and seals the route's ordinary
   checkpoint at the window midpoint.  At its end it normalises the sums, rebuilds the saved diagnostics from the
   filtered state on the card and writes both to ``dfi-filtered.pkl``;
2. the forecast leg resumes from the midpoint checkpoint (physics, land and clocks continue from there) with the
   dycore state replaced by the filtered one (``FilteredInsert``).  As in WRF's DFL the forecast starts at the
   window midpoint (``lifecycle``'s forecast start).

DDFI and TDFI (``dfi_opt = 2`` and ``3``; ``run_backward_forward``) begin with WRF's backward pass, then filter
forward and start the forecast at the analysis, in three legs:

1. the backward leg (``BackwardLeg``) integrates the dycore alone (no physics, no output, as WRF's dfi_bck_init
   turns physics off) from the analysis to ``dfi_bckstop_seconds``.  TDFI filters it, as WRF does, and keeps the
   filtered state at the window midpoint; DDFI keeps the state at the backward stop;
2. the forward filter leg is the ordinary forecast from that state, its clock started at the backward leg's
   result time, filtering over the window to ``dfi_fwdstop_seconds`` with physics on (WRF's dfi_fwd);
3. the forecast leg starts fresh from the analysis with the dycore state replaced by the filtered one
   (``StartInsert``); land, physics and clocks start from the analysis, as WRF's forecast after DDFI/TDFI starts
   at the analysis time.

The backward integration.  MPAS's adiabatic, inviscid equations are reversible: integrating them backward by
``dt`` is integrating forward by ``dt`` the state with every velocity reversed (rho_zz*u, rho_zz*w and the saved
normal and vertical velocities) on a sphere turning the other way (fEdge, fVertex and fCell negated, and the
perturbation-Coriolis reference winds u_init and v_init with them), then reversing the velocities back.  The
backward leg integrates that way, with the dycore's own kernels and step, so every dissipative term of the
dycore -- the third-order upwind part of transport, the monotonic limiter, divergence damping, the acoustic
off-centering, explicit mixing and the damping layers -- damps in the direction the pass marches.  That is the
sign of the step on the upwind dissipation that the WRF route carries for its negative step
(``woof.core.advection.time_direction``), and it keeps the step positive everywhere the dycore asserts it.

Filtered fields are hex's prognostic variables: rho_zz, rho_zz*theta_m, rho_zz*u (edges), rho_zz*w and every
scalar, the scalars floored at zero as WRF floors its moisture and scalar arrays (``dfi_savehydmeteors = 0``,
WRF's default).  Declared differences from WRF: DFL keeps the model's own snow, canopy water, skin and soil values
at the window midpoint where WRF resets them to the analysis; the backward pass keeps the dycore's mixing and
damping (each damping in the marching direction) where WRF's dfi_bck_init turns diffusion and damping off, and
it transports every scalar with the dycore's own transport where WRF's moves water vapour with
``moist_adv_dfi_opt``.

Refused by name (later phases): ``dfi_savehydmeteors = 1``, and every run shape the legs do not cover
(``door_refusal``): DDFI and TDFI also need a global mesh (no boundary values precede a limited-area analysis).
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import pickle
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

SCHEMA = "woof-hex-dfi-filtered/v1"
FILTERED_NAME = "dfi-filtered.pkl"
FILTER_LEG = "dfi-filter"
BACKWARD_LEG = "dfi-backward"
BACKWARD_NAME = "dfi-backward.pkl"
RECEIPT_NAME = "dfi-initialization.json"
#: The carrier's names (woof.hex.mpasphys.moving_v842 STATE_FIELDS, SAVED_FIELDS).
STATE_FIELDS = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
SAVED_FIELDS = ("theta_m", "exner", "density_perturbation", "rho_theta_perturbation",
                "pressure_perturbation", "normal_velocity", "vertical_velocity")
EDGE_FIELDS = frozenset(("rho_u", "normal_velocity"))
#: WRF's MAX(0., filtered) applies to moisture and scalars (dfi.cu flag bit 0); dynamics keep their sign.
FLOORED = frozenset(("scalars",))
#: What the backward leg reverses: the velocities of the state and of the saved diagnostics, the planet's turn
#: (every Coriolis parameter the mesh carries) and the perturbation-Coriolis reference winds.
REVERSED_STATE = ("rho_u", "rho_w")
REVERSED_SAVED = ("normal_velocity", "vertical_velocity")
REVERSED_MESH = ("fEdge", "fVertex", "fCell")
SELECTOR_NAMES = {1: "DFL", 2: "DDFI", 3: "TDFI"}
#: The backends the legs run on: CUDA, and Metal through the backend facade (dfi.cu translated to MSL).
GPU_BACKENDS = ("cuda", "mlx")
#: share/dfi.F's Registry defaults (woof.dfi_control.import_dfi): Dolph filter, one-hour cutoff.
DEFAULT_NFILTER = 7
DEFAULT_CUTOFF_SECONDS = 3600
DEFAULT_FWDSTOP_SECONDS = 3600
#: DDFI and TDFI: one hour backward by default (WRF's guide's TDFI window); the forward stop then defaults to the
#: one that centres the forward filter window on the analysis, where the forecast starts.
DEFAULT_BCKSTOP_SECONDS = -3600


def forward_start(selector: int, bckstop: int) -> int:
    """Where the forward filter pass starts, in seconds from the analysis (the Rust lifecycle's rule)."""

    if selector == 2:
        return bckstop
    if selector == 3:
        # bckstop - bckstop/2 in Fortran/Rust integer division (toward zero).
        return bckstop + (-bckstop) // 2 if bckstop < 0 else bckstop - bckstop // 2
    return 0


@dataclass(frozen=True)
class DfiOptions:
    """WRF's &dfi_control keys for a hex run (seconds relative to the analysis; the backward stop is negative)."""

    dfi_opt: int
    dfi_nfilter: int = DEFAULT_NFILTER
    dfi_cutoff_seconds: int = DEFAULT_CUTOFF_SECONDS
    dfi_fwdstop_seconds: int | None = None
    dfi_savehydmeteors: int = 0
    dfi_bckstop_seconds: int | None = None

    def __post_init__(self):
        backward = self.dfi_opt in (2, 3)
        if self.dfi_bckstop_seconds is None:
            object.__setattr__(self, "dfi_bckstop_seconds", DEFAULT_BCKSTOP_SECONDS if backward else 0)
        if self.dfi_fwdstop_seconds is None:
            object.__setattr__(self, "dfi_fwdstop_seconds",
                               -forward_start(self.dfi_opt, self.dfi_bckstop_seconds) if backward
                               else DEFAULT_FWDSTOP_SECONDS)

    @classmethod
    def from_arguments(cls, arguments: Any) -> "DfiOptions | None":
        selector = getattr(arguments, "dfi_opt", None)
        if not selector:
            for key in CONTROL_KEYS:
                if getattr(arguments, key, None) is not None:
                    raise ValueError(f"--{key.replace('_', '-')} sets a digital-filter control, but no filter runs "
                                     "without --dfi-opt 1, 2 or 3")
            return None
        values = {key: getattr(arguments, key) for key in CONTROL_KEYS if getattr(arguments, key, None) is not None}
        return cls(dfi_opt=int(selector), **values)

    def receipt(self) -> dict[str, Any]:
        return dict(dfi_opt=self.dfi_opt, name=SELECTOR_NAMES.get(self.dfi_opt), dfi_nfilter=self.dfi_nfilter,
                    dfi_cutoff_seconds=self.dfi_cutoff_seconds, dfi_bckstop_seconds=self.dfi_bckstop_seconds,
                    dfi_fwdstop_seconds=self.dfi_fwdstop_seconds, dfi_savehydmeteors=self.dfi_savehydmeteors)


#: The door's filter controls beside --dfi-opt (forecast_door.add_forecast_arguments).
CONTROL_KEYS = ("dfi_nfilter", "dfi_cutoff_seconds", "dfi_bckstop_seconds", "dfi_fwdstop_seconds",
                "dfi_savehydmeteors")


def validate(options: DfiOptions, *, dt: Any = None, run_seconds: Any = None) -> None:
    """WRF's limits (woof.dfi_control) plus what the hex legs run; ``dt`` None skips the step checks."""

    from woof import dfi_control

    if options.dfi_opt not in SELECTOR_NAMES:
        raise ValueError("dfi_opt must be 0 (off), 1 (DFL), 2 (DDFI) or 3 (TDFI) on hex")
    if options.dfi_savehydmeteors != 0:
        raise ValueError(
            "dfi_savehydmeteors = 1 (keep the analysis hydrometeors and rebalance the vapour to their relative "
            "humidity) is not run on hex yet; hex filters every scalar (dfi_savehydmeteors = 0, WRF's default)")
    if options.dfi_opt == 1 and options.dfi_bckstop_seconds != 0:
        raise ValueError("dfi_bckstop_seconds sets the backward window of dfi_opt 2 (DDFI) and 3 (TDFI); "
                         "dfi_opt = 1 (DFL) integrates forward only")
    step = Fraction(str(dt)) if dt is not None else Fraction(1)
    start = forward_start(options.dfi_opt, options.dfi_bckstop_seconds)
    durations = [options.dfi_fwdstop_seconds - start]
    if options.dfi_opt != 1:
        durations.append(-options.dfi_bckstop_seconds)
    cfg = SimpleNamespace(
        dfi_opt=options.dfi_opt, bl_pbl_physics=0, dfi_savehydmeteors=options.dfi_savehydmeteors,
        dfi_nfilter=options.dfi_nfilter, dfi_cutoff_seconds=options.dfi_cutoff_seconds,
        dfi_bckstop_seconds=options.dfi_bckstop_seconds,
        dfi_fwdstop_seconds=options.dfi_fwdstop_seconds, time_step_dfi=-1, clock_dt=step, dt=step,
        run_seconds=(options.dfi_fwdstop_seconds if run_seconds is None else run_seconds), nested=False,
        # hex has no Registry coefficient dimension: the vector is as long as the longest pass needs.
        dfi_time_dim=max([int(Fraction(d) / step) + 1 for d in durations if d > 0] or [1]), moist_adv_dfi_opt=0,
        dfi_write_filtered_input=False, dfi_write_dfi_history=False, dfi_constant_bc=False)
    dfi_control.validate_dfi_controls(cfg)
    if dt is None:
        return
    if options.dfi_opt == 1:
        if (Fraction(options.dfi_fwdstop_seconds, 2) / step).denominator != 1:
            raise ValueError(
                f"the DFL forecast starts at the window midpoint, {options.dfi_fwdstop_seconds / 2:g} s, which is "
                f"not a whole number of {float(step):g} s steps; choose dfi_fwdstop_seconds as an even number of steps")
    elif (Fraction(start) / step).denominator != 1:
        raise ValueError(
            f"the forward filter pass of dfi_opt = {options.dfi_opt} ({SELECTOR_NAMES[options.dfi_opt]}) starts at "
            f"{start} s, which is not a whole number of {float(step):g} s steps"
            + ("; TDFI starts it at the backward window's midpoint: choose dfi_bckstop_seconds as an even number "
               "of steps" if options.dfi_opt == 3 else ""))


def schedule(options: DfiOptions) -> tuple[list[dict[str, Any]], int]:
    """The passes and the forecast start, from the WRF route's Rust lifecycle."""

    from woof.core.dfi_runtime import lifecycle

    passes, start = lifecycle(options.dfi_opt, options.dfi_bckstop_seconds, options.dfi_fwdstop_seconds)
    return [dict(start=int(p.start), stop=int(p.stop), backward=bool(p.backward), filter=bool(p.filter))
            for p in passes], int(start)


def _module(strict: bool):
    """The WRF route's DFI module (dfi.cu), compiled with the WRF route's options."""

    from woof.core.kernels import compile_module_preserving_subnormals, module_source

    options = ("-std=c++17", "--ftz=false")
    if strict:
        options += ("-DGPUWM_WRF_EXACT=1", "--fmad=false", "--prec-div=true", "--prec-sqrt=true")
    return compile_module_preserving_subnormals("dfi", module_source("dfi"), options)


class DflFilter:
    """A filter pass's weighted sums on the card (``dfi.cu``'s row kernels on hex's prognostic arrays).

    ``bind`` once before the step loop, ``sample`` at step 0 and after every committed step, ``finish`` after the
    last step.  Each sample reads the arrays the committed atmosphere holds then: the dycore hands every step a
    new atmosphere, so no pointer is kept across steps.

    The window is DFL's forward window unless named: ``window_seconds`` long, its result valid at
    ``valid_seconds`` from the analysis.  ``backward`` marks TDFI's backward pass, which samples the reversed
    integration (``BackwardLeg``): the coefficients are WRF's for its negative step, and the filtered velocities
    are reversed back before they are written.
    """

    def __init__(self, options: DfiOptions, out: Path, *, window_seconds: int | None = None,
                 valid_seconds: Any = None, backward: bool = False, name: str = FILTERED_NAME):
        self.options = options
        self.out = Path(out)
        self.window_seconds = int(options.dfi_fwdstop_seconds if window_seconds is None else window_seconds)
        self.valid_seconds = (Fraction(options.dfi_fwdstop_seconds, 2) if valid_seconds is None
                              else Fraction(str(valid_seconds)))
        self.backward = bool(backward)
        self.name = name
        self.cp = None
        self.weights = None
        self.steps = None
        self.samples = 0
        self.receipt_block: dict[str, Any] = {}

    def bind(self, *, dt: float, steps: int, cp: Any, adaptive: Any = None, execution: Any = None) -> None:
        from .mpasphys.features_v842 import splits_mesh

        # A one-card checkpointing run carries a CyclingExecution, which divides nothing (splits_mesh).
        if adaptive is not None or splits_mesh(execution):
            raise ValueError("the hex digital filter runs on one card at a fixed step (no adaptive step, LTS or "
                             "same-host ranks)")
        validate(self.options, dt=dt)
        expected = Fraction(self.window_seconds) / Fraction(str(dt))
        if expected != steps:
            raise ValueError(f"the filter leg runs {steps} steps, but its window is {expected} steps")
        from woof.core.dfi_runtime import weights
        from woof.numerics import is_strict

        # The WRF route forms the backward pass's coefficients with its negative step (dfi_initialization).
        host = weights(self.window_seconds, -float(dt) if self.backward else float(dt),
                       int(self.options.dfi_cutoff_seconds), int(self.options.dfi_nfilter))
        if host.size != steps + 1:
            raise ValueError(f"the filter has {host.size} coefficients for {steps + 1} samples")
        self.cp, self.steps, self.host_weights = cp, int(steps), host
        self.strict = bool(is_strict())
        module = _module(self.strict)
        self.kernels = {name: module.get_function("dfi_" + name)
                        for name in ("accumulate_fields", "advance_coefficient", "reset_fields")}
        self.weights = cp.asarray(host)
        self.cursor = cp.zeros(1, cp.uint32)
        self.total = cp.zeros(1, cp.float32)
        self.error = cp.zeros(1, cp.uint32)
        self.sums: dict[str, Any] = {}
        self.receipt_block = dict(weights_sha256=hashlib.sha256(host.tobytes()).hexdigest(), samples_expected=steps + 1,
                                  coefficient_sum=float(np.sum(host, dtype=np.float64)), strict=self.strict,
                                  window_seconds=self.window_seconds, valid_seconds=str(self.valid_seconds),
                                  direction="backward" if self.backward else "forward")

    def _rows(self, pairs):
        cp = self.cp
        rows = cp.asarray(np.asarray([[a.data.ptr, b.data.ptr, a.size, flag] for a, b, flag in pairs],
                                     dtype=np.uint64))
        grid = ((max(a.size for a, _, _ in pairs) + 255) // 256, len(pairs))
        return rows, grid

    def _arrays(self, state) -> dict[str, Any]:
        arrays = {name: getattr(state, name) for name in STATE_FIELDS}
        for name, value in arrays.items():
            if value.dtype != self.cp.float32 or not value.flags.c_contiguous:
                raise RuntimeError(f"the hex digital filter needs contiguous float32 {name}")
        return arrays

    def sample(self, step: int, atmosphere: Any) -> None:
        if self.weights is None:
            raise RuntimeError("DflFilter.sample before bind")
        if step != self.samples:
            raise RuntimeError(f"the digital filter sampled {self.samples} states before step {step}")
        cp = self.cp
        arrays = self._arrays(atmosphere.state)
        if not self.sums:
            self.sums = {name: cp.zeros_like(value) for name, value in arrays.items()}
        pairs = [(arrays[name], self.sums[name], int(name in FLOORED)) for name in STATE_FIELDS]
        rows, grid = self._rows(pairs)
        self.kernels["accumulate_fields"](grid, (256,), (rows, self.weights, self.cursor,
                                                         np.uint32(self.weights.size), self.error))
        self.kernels["advance_coefficient"]((1,), (1,), (self.weights, self.cursor, np.uint32(self.weights.size),
                                                         self.total, self.error))
        self.samples += 1

    def filtered(self) -> dict[str, Any]:
        """Normalised sums (WRF's dfi_array_reset division and floor), as new device arrays."""

        cp = self.cp
        if self.samples != self.steps + 1:
            raise RuntimeError(f"the digital filter took {self.samples} of its {self.steps + 1} samples")
        out = {name: cp.empty_like(value) for name, value in self.sums.items()}
        rows, grid = self._rows([(out[name], self.sums[name], int(name in FLOORED)) for name in STATE_FIELDS])
        self.kernels["reset_fields"](grid, (256,), (rows, self.total, self.error))
        error = int(self.error.get()[0])
        if error:
            raise RuntimeError(f"the digital filter's kernels reported error flags {error} (1: more samples than "
                               "coefficients, 2: a zero or non-finite coefficient sum)")
        bad = [name for name, value in out.items() if not bool(cp.isfinite(value).all())]
        if bad:
            raise RuntimeError(f"the filtered state is not finite in {bad}; the filter window ran unstable")
        self.receipt_block["coefficient_sum_float32"] = float(self.total.get()[0])
        return out

    def finish(self, dycore: Any, *, mesh: Any, scalar_names: Any) -> Path:
        """Write the filtered state and its rebuilt saved diagnostics (solve extent, as the carrier holds)."""

        values = self.filtered()
        if self.backward:
            values = reverse_velocities(values)
        path = write_state(dycore, values, cp=self.cp, mesh=mesh, scalar_names=scalar_names, options=self.options,
                           valid_seconds=self.valid_seconds, filter_block=dict(self.receipt_block),
                           path=self.out / self.name)
        self.receipt_block.update(samples=self.samples, path=str(path))
        return path

    def receipt(self) -> dict[str, Any]:
        return dict(self.receipt_block, options=self.options.receipt(), samples=self.samples)


def reverse_velocities(values: dict[str, Any]) -> dict[str, Any]:
    """The same fields with the state's velocities reversed (a sign flip: exact in every word)."""

    return {name: (-value if name in REVERSED_STATE else value) for name, value in values.items()}


def write_state(dycore: Any, values: dict[str, Any], *, cp: Any, mesh: Any, scalar_names: Any,
                options: DfiOptions, valid_seconds: Any, filter_block: dict[str, Any], path: Path) -> Path:
    """A dycore state (device arrays) and the saved diagnostics rebuilt from it, as a start for another leg."""

    atmosphere = dycore.atmosphere
    candidate = replace(atmosphere, state=replace(atmosphere.state, **values))
    saved = dycore._rebuild_saved_diagnostics(candidate)
    host = {name: cp.asnumpy(values[name]) for name in STATE_FIELDS}
    host.update({name: cp.asnumpy(getattr(saved, name)) for name in SAVED_FIELDS})
    if getattr(dycore, "regional_v841", None) is not None:
        host = solve_extent(host, n_cells=int(mesh.dimensions["nCells"]), n_edges=int(mesh.dimensions["nEdges"]))
    payload = dict(schema=SCHEMA, options=options.receipt(), scalar_names=list(scalar_names),
                   valid_seconds=str(Fraction(str(valid_seconds))), fields=host, filter=filter_block,
                   checkpoint=None)
    _write(path, payload)
    return path


def solve_extent(host: dict[str, np.ndarray], *, n_cells: int, n_edges: int) -> dict[str, np.ndarray]:
    """Drop a limited-area dycore's trailing garbage cell/edge, as the checkpoint carrier does."""

    result = {}
    for name, value in host.items():
        extent = n_edges if name in EDGE_FIELDS else n_cells
        if value.shape[-1] != extent + 1:
            raise ValueError(f"limited-area filtered {name} is not the padded solve extent "
                             f"({value.shape[-1]} against {extent} + 1)")
        result[name] = np.ascontiguousarray(value[..., :extent])
    return result


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(partial, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


class FilteredInsert:
    """The forecast leg's swap: the resumed carrier's dycore state for the filtered one (same mesh, same instant)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        with self.path.open("rb") as stream:
            self.payload = pickle.load(stream)
        if not isinstance(self.payload, dict) or self.payload.get("schema") != SCHEMA:
            raise ValueError(f"{self.path} is not a hex digital-filter state")
        self.receipt_block: dict[str, Any] = {}

    def apply(self, state: Any, saved: Any, *, carrier_path: Any, carrier: Any, names: Any):
        from .driver import DrySavedDiagnostics
        from .state import PrognosticState

        payload = self.payload
        bound = payload.get("checkpoint") or {}
        if carrier_path is None or carrier is None:
            raise ValueError("the filtered state goes into a resumed run: the forecast leg needs its checkpoint")
        if bound.get("sha256") != _sha256(Path(carrier_path)):
            raise ValueError(f"{self.path} was not filtered for the checkpoint {carrier_path}")
        if Fraction(payload["valid_seconds"]) != Fraction(str(carrier.get("time_seconds"))):
            raise ValueError(f"the filtered state is valid at {payload['valid_seconds']} s, the checkpoint at "
                             f"{carrier.get('time_seconds')} s")
        if list(payload["scalar_names"]) != list(names):
            raise ValueError("the filtered state's scalars differ from this run's")
        fields = payload["fields"]
        for name in STATE_FIELDS:
            if np.shape(fields[name]) != np.shape(getattr(state, name)):
                raise ValueError(f"filtered {name} has shape {np.shape(fields[name])}, the run "
                                 f"{np.shape(getattr(state, name))}")
        for name in SAVED_FIELDS:
            if np.shape(fields[name]) != np.shape(getattr(saved, name)):
                raise ValueError(f"filtered saved {name} has shape {np.shape(fields[name])}")
        new_state = PrognosticState(*(np.ascontiguousarray(fields[n]) for n in STATE_FIELDS),
                                    time_seconds=float(state.time_seconds))
        new_saved = DrySavedDiagnostics(**{n: np.ascontiguousarray(fields[n]) for n in SAVED_FIELDS})
        self.receipt_block = dict(path=str(self.path), checkpoint=str(carrier_path),
                                  valid_seconds=payload["valid_seconds"], options=payload["options"])
        return new_state, new_saved

    def receipt(self) -> dict[str, Any]:
        return dict(self.receipt_block)


class StartInsert:
    """A fresh start's swap: the run's dycore state for a leg's result (DDFI/TDFI; same mesh, same init).

    The backward leg's result starts the forward filter leg, and the filtered state starts the forecast.  Each
    is valid at ``offset_seconds`` from the analysis, where its leg's clock starts, and was formed from the init
    this run reads.
    """

    fresh_start = True

    def __init__(self, path: Path, *, init: dict[str, str], offset_seconds: Any):
        self.path = Path(path)
        with self.path.open("rb") as stream:
            self.payload = pickle.load(stream)
        if not isinstance(self.payload, dict) or self.payload.get("schema") != SCHEMA:
            raise ValueError(f"{self.path} is not a hex digital-filter state")
        self.init = dict(init)
        self.offset_seconds = Fraction(str(offset_seconds))
        self.receipt_block: dict[str, Any] = {}

    def apply(self, state: Any, saved: Any, *, names: Any, init_path: Any):
        from .driver import DrySavedDiagnostics
        from .state import PrognosticState

        payload = self.payload
        if init_path is None or str(Path(init_path).resolve()) != self.init.get("path"):
            raise ValueError(f"{self.path} starts a run from {self.init.get('path')}, not from {init_path}")
        if (payload.get("init") or {}).get("sha256") != self.init.get("sha256"):
            raise ValueError(f"{self.path} was not formed from the init {self.init.get('path')}")
        if Fraction(payload["valid_seconds"]) != self.offset_seconds:
            raise ValueError(f"the digital-filter state is valid at {payload['valid_seconds']} s from the analysis, "
                             f"this leg starts at {self.offset_seconds} s")
        if list(payload["scalar_names"]) != list(names):
            raise ValueError("the digital-filter state's scalars differ from this run's")
        fields = payload["fields"]
        for name in STATE_FIELDS:
            if np.shape(fields[name]) != np.shape(getattr(state, name)):
                raise ValueError(f"digital-filter {name} has shape {np.shape(fields[name])}, the run "
                                 f"{np.shape(getattr(state, name))}")
        if saved is None:
            raise ValueError("the digital-filter state replaces the start's saved diagnostics, and this start has none")
        for name in SAVED_FIELDS:
            if np.shape(fields[name]) != np.shape(getattr(saved, name)):
                raise ValueError(f"digital-filter saved {name} has shape {np.shape(fields[name])}")
        new_state = PrognosticState(*(np.ascontiguousarray(fields[n]) for n in STATE_FIELDS),
                                    time_seconds=float(state.time_seconds))
        new_saved = DrySavedDiagnostics(**{n: np.ascontiguousarray(fields[n]) for n in SAVED_FIELDS})
        self.receipt_block = dict(path=str(self.path), init=self.init, valid_seconds=payload["valid_seconds"],
                                  options=payload["options"])
        return new_state, new_saved

    def receipt(self) -> dict[str, Any]:
        return dict(self.receipt_block)


def reversed_mesh(mesh: Any) -> Any:
    """A view of the mesh on a sphere turning the other way: every Coriolis parameter negated, nothing else."""

    twin = copy(mesh)
    arrays = dict(mesh.arrays)
    found = [name for name in REVERSED_MESH if name in arrays]
    if not {"fEdge", "fVertex"} <= set(found):
        raise ValueError("the backward leg reverses the mesh's Coriolis parameters, and this mesh lacks fEdge or "
                         "fVertex")
    for name in found:
        arrays[name] = np.negative(np.asarray(arrays[name]))
    twin.arrays = arrays
    twin.variables = arrays
    return twin


def reversed_inputs(*, mesh: Any, state: Any, saved: Any, profiles: Any) -> tuple[Any, Any, Any, Any]:
    """The backward leg's inputs: the analysis with its velocities, the planet's turn and u_init/v_init reversed."""

    state = replace(state, **{name: np.negative(getattr(state, name)) for name in REVERSED_STATE})
    if saved is not None:
        saved = replace(saved, **{name: np.negative(getattr(saved, name)) for name in REVERSED_SAVED})
    if profiles is not None:
        profiles = replace(profiles, u_init=np.negative(profiles.u_init), v_init=np.negative(profiles.v_init))
    return reversed_mesh(mesh), state, saved, profiles


class BackwardLeg:
    """DDFI's and TDFI's backward pass: the dycore alone, from the analysis to ``dfi_bckstop_seconds``.

    The runtime builds the dycore from ``reversed_inputs`` and calls ``run`` in place of the forecast loop: no
    physics, no output, no checkpoint.  Each step is the dycore's ordinary step with no physics callbacks (the
    negative mixing ratios transport leaves are set to zero, as in every physics-off MPAS step).  TDFI filters the
    pass (``DflFilter(backward=True)``) and writes the state at the window midpoint; DDFI writes the state at
    the backward stop.  Either is written with its velocities reversed back and its saved diagnostics rebuilt.
    """

    def __init__(self, options: DfiOptions, out: Path, *, valid_seconds: Any = None):
        if options.dfi_opt not in (2, 3):
            raise ValueError("the backward leg runs dfi_opt = 2 (DDFI) or 3 (TDFI)")
        self.options = options
        self.out = Path(out)
        self.window_seconds = -int(options.dfi_bckstop_seconds)
        self.valid_seconds = Fraction(str(options.dfi_bckstop_seconds if valid_seconds is None else valid_seconds))
        self.filter = (DflFilter(options, self.out, window_seconds=self.window_seconds,
                                 valid_seconds=self.valid_seconds, backward=True, name=BACKWARD_NAME)
                       if options.dfi_opt == 3 else None)
        self.receipt_block: dict[str, Any] = {}

    def reverse(self, *, mesh: Any, state: Any, saved: Any, profiles: Any, limited_area: bool, resumed: bool,
                execution: Any, fork_dycore: Any = None) -> tuple[Any, Any, Any, Any]:
        from .mpasphys.features_v842 import splits_mesh
        from .turbo_controls import fwd_speed_enabled

        if limited_area:
            raise ValueError("the digital filter's backward pass runs on a global mesh: a limited-area run has no "
                             "boundary values before its analysis")
        if resumed or splits_mesh(execution):
            raise ValueError("the digital filter's backward pass runs on one card from a fresh analysis")
        if fork_dycore is not None:
            # Only MPAS-A's own dycore is checked to be reversible this way (no other velocity-linear term).
            raise ValueError(f"the digital filter's backward pass runs MPAS-A's dycore; this suite's fork dycore "
                             f"({fork_dycore}) is not checked for it yet")
        if saved is None:
            raise ValueError("the digital filter's backward pass needs the start's saved diagnostics")
        if fwd_speed_enabled():
            raise ValueError("the digital filter's backward pass runs the plain dycore; unset GPUWM_FWD_SPEED")
        return reversed_inputs(mesh=mesh, state=state, saved=saved, profiles=profiles)

    def run(self, dycore: Any, *, dt: float, steps: int, scalar_names: Any, mass_loading: int, mesh: Any) -> int:
        cp = dycore.cp
        if getattr(dycore, "regional_v841", None) is not None:
            raise ValueError("the digital filter's backward pass runs on a global mesh")
        expected = Fraction(self.window_seconds) / Fraction(str(dt))
        if expected != steps:
            raise ValueError(f"the backward leg runs {steps} steps, but its window is {expected} steps")
        validate(self.options, dt=dt)
        if self.filter is not None:
            self.filter.bind(dt=dt, steps=steps, cp=cp)
            self.filter.sample(0, dycore.atmosphere)
        for step in range(1, steps + 1):
            result = dycore._step_device_v841(physics_stage_callback=None, physics_post_transport_callback=None,
                                              physics_mass_loading_count=int(mass_loading))
            dycore.atmosphere = result.atmosphere
            state = dycore.atmosphere.state
            bad = [name for name in STATE_FIELDS if not bool(cp.isfinite(getattr(state, name)).all())]
            if bad:
                # As the WRF route names an unstable pass (dfi_initialization._require_finite_pass).
                raise FloatingPointError(
                    f"the digital filter's backward pass (0 s to {self.options.dfi_bckstop_seconds} s, dfi_opt = "
                    f"{self.options.dfi_opt}) left a non-finite state ({', '.join(bad)}) at "
                    f"{-step * float(dt):g} s, so no filtered start can be formed; dfi_opt = 1 (DFL) integrates "
                    "forward only")
            if self.filter is not None:
                self.filter.sample(step, dycore.atmosphere)
        if self.filter is not None:
            path = self.filter.finish(dycore, mesh=mesh, scalar_names=scalar_names)
            block = self.filter.receipt()
        else:
            state = dycore.atmosphere.state
            values = reverse_velocities({name: getattr(state, name) for name in STATE_FIELDS})
            block = dict(options=self.options.receipt(), samples=0)
            path = write_state(dycore, values, cp=cp, mesh=mesh, scalar_names=scalar_names, options=self.options,
                               valid_seconds=self.valid_seconds, filter_block=dict(block),
                               path=self.out / BACKWARD_NAME)
        self.receipt_block = dict(block, steps=int(steps), dt=float(dt), window_seconds=self.window_seconds,
                                  valid_seconds=str(self.valid_seconds), path=str(path),
                                  integration="reversed velocities and Coriolis, forward step (adiabatic dycore)")
        (self.out / "dfi-backward-receipt.json").write_text(json.dumps(self.receipt_block, indent=2,
                                                                       default=str) + "\n")
        return 0

    def receipt(self) -> dict[str, Any]:
        return dict(self.receipt_block)


def door_refusal(arguments: Any, options: DfiOptions | None = None) -> str | None:
    """Why this run cannot take the filter's legs; None when it can."""

    named = [(flag, key) for flag, key in (
        ("--restart-from", "restart_from"), ("--da-analysis", "da_analysis"),
        ("--adaptive-timestep", "adaptive_timestep"), ("--iau-increment", "iau_increment"),
        ("--iau-analysis", "iau_analysis"), ("--iau-window-seconds", "iau_window_seconds"),
        ("--samehost-devices", "samehost_devices"), ("--hosts", "hosts"),
        ("--fullstep-local-timestep", "fullstep_local_timestep"), ("--local-timestep", "local_timestep"))
        if getattr(arguments, key, None) not in (None, False, (), "", "off")]
    if named:
        flags = ", ".join(flag for flag, _ in named)
        return (f"the hex digital filter (--dfi-opt) runs from a fresh analysis on one card at a fixed step; "
                f"{flags} is not run with it yet")
    from woof import backend
    name = backend.active() if hasattr(backend, "active") else "cuda"
    if name not in GPU_BACKENDS:
        return f"the hex digital filter runs on CUDA or Metal (mlx); this run's backend is {name}"
    from .fullstep_lts_admission import moving_region_requested
    if moving_region_requested():
        return "the hex digital filter does not run with a moving region"
    if options is not None and options.dfi_opt in (2, 3):
        if getattr(arguments, "lbc_dir", None) is not None:
            return (f"dfi_opt = {options.dfi_opt} ({SELECTOR_NAMES[options.dfi_opt]}) integrates backward from the "
                    "analysis, and a limited-area run (--lbc-dir) has no boundary values before it; run it on a "
                    "global mesh, or use dfi_opt = 1 (DFL), which integrates forward only")
        if getattr(arguments, "chemistry_config", None) is not None:
            return (f"dfi_opt = {options.dfi_opt} carries the dycore's Registry scalars between its legs; "
                    "--chemistry-config is not run with it yet")
        if getattr(arguments, "init", None) is None:
            return f"dfi_opt = {options.dfi_opt} starts every leg from the run's --init file, and this run names none"
    return None


def run_dfi(arguments: Any, native_config: Any, native_text: str, run: Callable[..., int]) -> int:
    """``woof hex forecast --dfi-opt N``: the selector's legs, then the forecast; without --dfi-opt, ``run``."""

    options = DfiOptions.from_arguments(arguments)
    if options is None:
        return run(arguments, native_config, native_text)
    refusal = door_refusal(arguments, options)
    if refusal is not None:
        raise ValueError(refusal)
    hours = getattr(arguments, "hours", None)
    selected_dt = getattr(arguments, "dt", None)
    try:
        dt = None if selected_dt in (None, "auto", "row") else Fraction(str(selected_dt))
    except (ValueError, ZeroDivisionError):
        dt = None
    validate(options, dt=dt, run_seconds=None if hours is None else Fraction(str(hours)) * 3600)
    if getattr(arguments, "preflight", False):
        # A preflight reads the start and prices the card; the legs read the same start.
        return run(arguments, native_config, native_text)
    if options.dfi_opt == 1:
        return _run_dfl(arguments, native_config, native_text, run, options)
    return run_backward_forward(arguments, native_config, native_text, run, options)


#: Phase 1's name for the door's entry, kept for its callers.
run_dfl = run_dfi


def _run_dfl(arguments: Any, native_config: Any, native_text: str, run: Callable[..., int],
             options: DfiOptions) -> int:
    """DFL: the filter leg, then the forecast from the filtered midpoint state."""

    passes, forecast_start = schedule(options)
    out = Path(arguments.out)
    leg = copy(arguments)
    leg.out = out / FILTER_LEG
    # a float, as argparse gives it; the route resolves it to whole steps (forecast_v842.integral_duration)
    leg.hours = options.dfi_fwdstop_seconds / 3600.0
    leg.checkpoint_hours = repr(forecast_start / 3600.0)
    leg.receipt = None
    leg.dfi_opt = None
    leg._hex_dfi_filter = DflFilter(options, leg.out)
    # A leg left by an earlier run in this folder would be taken for this one's.
    for stale in (*leg.out.glob("checkpoint.*.pkl"), leg.out / FILTERED_NAME):
        stale.unlink(missing_ok=True)
    print(f"digital-filter initialization: dfi_opt = 1 (DFL), filter {options.dfi_nfilter}, cutoff "
          f"{options.dfi_cutoff_seconds} s: forward 0 s to {options.dfi_fwdstop_seconds} s in {leg.out}", flush=True)
    rc = run(leg, native_config, native_text)
    if rc:
        return rc
    carriers = sorted(leg.out.glob("checkpoint.*.pkl"))
    filtered = leg.out / FILTERED_NAME
    if len(carriers) != 1 or not filtered.is_file():
        raise RuntimeError(f"the DFL filter leg left {len(carriers)} checkpoints and "
                           f"{'a' if filtered.is_file() else 'no'} filtered state in {leg.out}")
    with filtered.open("rb") as stream:
        payload = pickle.load(stream)
    payload["checkpoint"] = dict(path=str(carriers[0].resolve()), sha256=_sha256(carriers[0]))
    _write(filtered, payload)
    forecast = copy(arguments)
    forecast.restart_from = carriers[0]
    forecast.dfi_opt = None
    forecast._hex_dfi_insert = FilteredInsert(filtered)
    print(f"digital-filter initialization: the forecast starts from the filtered state at +{forecast_start} s",
          flush=True)
    rc = run(forecast, native_config, native_text)
    receipt = dict(schema="woof-hex-dfi-initialization/v1", options=options.receipt(), passes=passes,
                   forecast_start_seconds=forecast_start, filter_leg=str(leg.out), checkpoint=payload["checkpoint"],
                   filter=payload["filter"], forecast_rc=rc,
                   differences_from_wrf=[
                       "snow, canopy water, skin and soil fields keep the model's own values at the window "
                       "midpoint (WRF resets them to the analysis)",
                       "physics, chemistry, stochastic and coupled-component state continue from the unfiltered "
                       "integration at the midpoint (the route's checkpoint carries them)",
                       "filtered variables are hex's prognostics (rho_zz, rho_zz*theta_m, rho_zz*u, rho_zz*w, "
                       "scalars), not WRF's (u, v, w, theta, ph, mu, moisture)"])
    out.mkdir(parents=True, exist_ok=True)
    (out / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2, default=str) + "\n")
    return rc


def analysis_start(arguments: Any, native_text: str):
    """The run's analysis time, as the MPAS suite route resolves its start (namelist, --start-time, init xtime)."""

    from datetime import datetime

    from .mpasphys.forecast_v842 import apply_start_time, bind_init_start, namelist_option

    text = bind_init_start(apply_start_time(native_text, getattr(arguments, "start_time", None)),
                           getattr(arguments, "init", None))
    start = namelist_option(text, "nhyd_model", "config_start_time")
    if start is None:
        raise ValueError("the digital filter's legs start at times relative to the analysis, and this run names no "
                         "start (--start-time, a namelist config_start_time or the init's xtime)")
    return datetime.strptime(str(start).strip().strip("'\""), "%Y-%m-%d_%H:%M:%S")


def shifted_start(arguments: Any, native_text: str, analysis: Any, offset_seconds: int) -> tuple[Any, str]:
    """A leg whose clock starts ``offset_seconds`` from the analysis: its arguments and namelist text."""

    from datetime import timedelta

    from .mpasphys.forecast_v842 import set_namelist_options

    when = (analysis + timedelta(seconds=int(offset_seconds))).strftime("%Y-%m-%d_%H:%M:%S")
    leg = copy(arguments)
    # The namelist names the leg's start; --start-time would name a second one (forecast_v842.apply_start_time).
    leg.start_time = None
    return leg, set_namelist_options(native_text, {"nhyd_model": {"config_start_time": when}})


def _bind_init(path: Path, init: dict[str, str]) -> None:
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    payload["init"] = dict(init)
    _write(path, payload)


def run_backward_forward(arguments: Any, native_config: Any, native_text: str, run: Callable[..., int],
                         options: DfiOptions) -> int:
    """DDFI and TDFI: the backward leg, the forward filter leg, then the forecast from the analysis."""

    passes, forecast_start = schedule(options)
    if [p["backward"] for p in passes] != [True, False]:
        raise RuntimeError(f"dfi_opt = {options.dfi_opt} has the passes {passes}; hex runs one backward and one "
                           "forward pass")
    backward, forward = passes
    name = SELECTOR_NAMES[options.dfi_opt]
    out = Path(arguments.out)
    init_path = Path(arguments.init).resolve()
    init = dict(path=str(init_path), sha256=_sha256(init_path))
    analysis = analysis_start(arguments, native_text)

    # 1. Backward: the dycore alone, from the analysis (its own clock starts there; the leg writes no output).
    leg = copy(arguments)
    leg.out = out / BACKWARD_LEG
    leg.hours = -options.dfi_bckstop_seconds / 3600.0
    leg.checkpoint_hours = None
    leg.receipt = None
    leg.dfi_opt = None
    # TDFI's backward result is the filtered state at the forward pass's start (the backward window's midpoint).
    leg._hex_dfi_backward = BackwardLeg(options, leg.out,
                                        valid_seconds=forward["start"] if options.dfi_opt == 3 else None)
    (leg.out / BACKWARD_NAME).unlink(missing_ok=True)
    print(f"digital-filter initialization: dfi_opt = {options.dfi_opt} ({name}), filter {options.dfi_nfilter}, "
          f"cutoff {options.dfi_cutoff_seconds} s: backward 0 s to {options.dfi_bckstop_seconds} s (dycore only"
          f"{', filtered' if options.dfi_opt == 3 else ''}) in {leg.out}", flush=True)
    rc = run(leg, native_config, native_text)
    if rc:
        return rc
    started = leg.out / BACKWARD_NAME
    if not started.is_file():
        raise RuntimeError(f"the {name} backward leg left no state in {leg.out}")
    _bind_init(started, init)

    # 2. Forward with physics over the filter window, its clock started where the backward result is valid.
    filter_leg, filter_text = shifted_start(arguments, native_text, analysis, forward["start"])
    filter_leg.out = out / FILTER_LEG
    filter_leg.hours = (forward["stop"] - forward["start"]) / 3600.0
    filter_leg.checkpoint_hours = None
    filter_leg.receipt = None
    filter_leg.dfi_opt = None
    filter_leg._hex_dfi_insert = StartInsert(started, init=init, offset_seconds=forward["start"])
    filter_leg._hex_dfi_filter = DflFilter(options, filter_leg.out, window_seconds=forward["stop"] - forward["start"],
                                           valid_seconds=forecast_start)
    (filter_leg.out / FILTERED_NAME).unlink(missing_ok=True)
    print(f"digital-filter initialization: forward {forward['start']} s to {forward['stop']} s (filtered) in "
          f"{filter_leg.out}", flush=True)
    rc = run(filter_leg, native_config, filter_text)
    if rc:
        return rc
    filtered = filter_leg.out / FILTERED_NAME
    if not filtered.is_file():
        raise RuntimeError(f"the {name} filter leg left no filtered state in {filter_leg.out}")
    _bind_init(filtered, init)
    with filtered.open("rb") as stream:
        payload = pickle.load(stream)

    # 3. The forecast from the analysis, with the filtered state.
    forecast = copy(arguments)
    forecast.dfi_opt = None
    forecast._hex_dfi_insert = StartInsert(filtered, init=init, offset_seconds=forecast_start)
    print(f"digital-filter initialization: the forecast starts from the filtered state at +{forecast_start} s",
          flush=True)
    rc = run(forecast, native_config, native_text)
    backward_receipt = leg.out / "dfi-backward-receipt.json"
    receipt = dict(schema="woof-hex-dfi-initialization/v1", options=options.receipt(), passes=passes,
                   forecast_start_seconds=forecast_start, analysis=analysis.strftime("%Y-%m-%d_%H:%M:%S"),
                   window_centre_seconds=str(Fraction(forward["start"] + forward["stop"], 2)),
                   backward_leg=str(leg.out), filter_leg=str(filter_leg.out), init=init,
                   backward=(json.loads(backward_receipt.read_text()) if backward_receipt.is_file() else None),
                   filter=payload["filter"], forecast_rc=rc,
                   differences_from_wrf=[
                       "the backward pass integrates the reversed state forward (velocities and Coriolis reversed), "
                       "so every dissipative term of the dycore damps in the marching direction; WRF steps "
                       "backward with the step's sign on its upwind dissipation and turns diffusion and damping off",
                       "the backward pass transports every scalar with the dycore's own transport (WRF moves water "
                       "vapour with moist_adv_dfi_opt)",
                       "filtered variables are hex's prognostics (rho_zz, rho_zz*theta_m, rho_zz*u, rho_zz*w, "
                       "scalars), not WRF's (u, v, w, theta, ph, mu, moisture)",
                       "the first frame's surface_pressure is the init's diagnostic (MPAS re-diagnoses it at the "
                       "first physics call); the rest of the frame is the filtered state",
                       "the forecast starts fresh from the analysis, so every land and physics field is the "
                       "analysis's (WRF resets snow, canopy water, skin and soil to the analysis and carries the "
                       "rest from its forward pass)"])
    out.mkdir(parents=True, exist_ok=True)
    (out / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2, default=str) + "\n")
    return rc
