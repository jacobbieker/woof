"""Digital filter initialisation (DFI) for hex forecasts on the MPAS suite route (opt-in).

MPAS-A has no DFI; this is WRF's (``share/dfi.F``, byte-identical in WRF 4.6.1, 4.7.1 and 4.8.1), carried onto
the hex mesh with the WRF route's own pieces rather than copies of them:

* the filter coefficients and the pass schedule come from the Rust DFI runtime the WRF route uses
  (``woof.core.dfi_runtime.weights`` and ``lifecycle``, ``tools/dfi-runtime``), so every ``dfi_nfilter`` (0-8)
  has WRF's coefficient words;
* the weighted sums and the final normalisation run in the WRF route's CUDA row kernels (``dfi.cu``:
  ``dfi_accumulate_fields``, ``dfi_advance_coefficient``, ``dfi_reset_fields``), which are layout free;
* the controls are held to WRF's limits (``woof.dfi_control.validate_dfi_controls``).

Phase 1 runs DFL (``dfi_opt = 1``, digital filter launch) on one card, CUDA, fixed step, from a fresh start, as two
legs of the ordinary forecast (``run_dfl``):

1. the filter leg integrates forward from the analysis to ``dfi_fwdstop_seconds``, sampling the dycore's
   prognostic state after every step (``DflFilter.sample``, step 0 included), and seals the route's ordinary
   checkpoint at the window midpoint.  At its end it normalises the sums, rebuilds the saved diagnostics from the
   filtered state on the card and writes both to ``dfi-filtered.pkl``;
2. the forecast leg resumes from the midpoint checkpoint (physics, land and clocks continue from there) with the
   dycore state replaced by the filtered one (``FilteredInsert``).  As in WRF's DFL the forecast starts at the
   window midpoint (``lifecycle``'s forecast start).

Filtered fields are hex's prognostic variables: rho_zz, rho_zz*theta_m, rho_zz*u (edges), rho_zz*w and every
scalar, the scalars floored at zero as WRF floors its moisture and scalar arrays (``dfi_savehydmeteors = 0``,
WRF's default).  Declared difference from WRF: WRF resets snow, canopy water, skin and soil fields to the analysis
after the filter (``dfi_array_reset``); here they keep the model's own values at the window midpoint.

Refused by name (later phases): ``dfi_opt`` 2 and 3 (backward integration), ``dfi_savehydmeteors = 1``, and every
run shape the two legs do not cover (``door_refusal``).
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
RECEIPT_NAME = "dfi-initialization.json"
#: The carrier's names (woof.hex.mpasphys.moving_v842 STATE_FIELDS, SAVED_FIELDS).
STATE_FIELDS = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
SAVED_FIELDS = ("theta_m", "exner", "density_perturbation", "rho_theta_perturbation",
                "pressure_perturbation", "normal_velocity", "vertical_velocity")
EDGE_FIELDS = frozenset(("rho_u", "normal_velocity"))
#: WRF's MAX(0., filtered) applies to moisture and scalars (dfi.cu flag bit 0); dynamics keep their sign.
FLOORED = frozenset(("scalars",))
SELECTOR_NAMES = {1: "DFL", 2: "DDFI", 3: "TDFI"}
#: share/dfi.F's Registry defaults (woof.dfi_control.import_dfi): Dolph filter, one-hour cutoff.
DEFAULT_NFILTER = 7
DEFAULT_CUTOFF_SECONDS = 3600
DEFAULT_FWDSTOP_SECONDS = 3600


@dataclass(frozen=True)
class DfiOptions:
    """WRF's &dfi_control keys for a hex run (seconds relative to the analysis)."""

    dfi_opt: int
    dfi_nfilter: int = DEFAULT_NFILTER
    dfi_cutoff_seconds: int = DEFAULT_CUTOFF_SECONDS
    dfi_fwdstop_seconds: int = DEFAULT_FWDSTOP_SECONDS
    dfi_savehydmeteors: int = 0

    @classmethod
    def from_arguments(cls, arguments: Any) -> "DfiOptions | None":
        selector = getattr(arguments, "dfi_opt", None)
        if not selector:
            for key in ("dfi_nfilter", "dfi_cutoff_seconds", "dfi_fwdstop_seconds", "dfi_savehydmeteors"):
                if getattr(arguments, key, None) is not None:
                    raise ValueError(f"--{key.replace('_', '-')} sets a digital-filter control, but no filter runs "
                                     "without --dfi-opt 1")
            return None
        values = {key: getattr(arguments, key) for key in
                  ("dfi_nfilter", "dfi_cutoff_seconds", "dfi_fwdstop_seconds", "dfi_savehydmeteors")
                  if getattr(arguments, key, None) is not None}
        return cls(dfi_opt=int(selector), **values)

    def receipt(self) -> dict[str, Any]:
        return dict(dfi_opt=self.dfi_opt, name=SELECTOR_NAMES.get(self.dfi_opt), dfi_nfilter=self.dfi_nfilter,
                    dfi_cutoff_seconds=self.dfi_cutoff_seconds, dfi_fwdstop_seconds=self.dfi_fwdstop_seconds,
                    dfi_savehydmeteors=self.dfi_savehydmeteors)


def validate(options: DfiOptions, *, dt: Any = None, run_seconds: Any = None) -> None:
    """WRF's limits (woof.dfi_control) plus what hex's phase 1 runs; ``dt`` None skips the step checks."""

    from woof import dfi_control

    if options.dfi_opt in (2, 3):
        raise ValueError(
            f"dfi_opt = {options.dfi_opt} ({SELECTOR_NAMES[options.dfi_opt]}) begins with a backward integration, "
            "which the hex dycore does not run yet; hex runs dfi_opt = 1 (DFL, forward only)")
    if options.dfi_opt != 1:
        raise ValueError("dfi_opt must be 0 (off) or 1 (DFL) on hex")
    if options.dfi_savehydmeteors != 0:
        raise ValueError(
            "dfi_savehydmeteors = 1 (keep the analysis hydrometeors and rebalance the vapour to their relative "
            "humidity) is not run on hex yet; hex filters every scalar (dfi_savehydmeteors = 0, WRF's default)")
    step = Fraction(str(dt)) if dt is not None else Fraction(1)
    cfg = SimpleNamespace(
        dfi_opt=1, bl_pbl_physics=0, dfi_savehydmeteors=options.dfi_savehydmeteors,
        dfi_nfilter=options.dfi_nfilter, dfi_cutoff_seconds=options.dfi_cutoff_seconds, dfi_bckstop_seconds=0,
        dfi_fwdstop_seconds=options.dfi_fwdstop_seconds, time_step_dfi=-1, clock_dt=step, dt=step,
        run_seconds=(options.dfi_fwdstop_seconds if run_seconds is None else run_seconds), nested=False,
        # hex has no Registry coefficient dimension: the vector is as long as the window needs.
        dfi_time_dim=int(Fraction(options.dfi_fwdstop_seconds) / step) + 1, moist_adv_dfi_opt=0,
        dfi_write_filtered_input=False, dfi_write_dfi_history=False, dfi_constant_bc=False)
    dfi_control.validate_dfi_controls(cfg)
    if dt is not None:
        if (Fraction(options.dfi_fwdstop_seconds, 2) / step).denominator != 1:
            raise ValueError(
                f"the DFL forecast starts at the window midpoint, {options.dfi_fwdstop_seconds / 2:g} s, which is "
                f"not a whole number of {float(step):g} s steps; choose dfi_fwdstop_seconds as an even number of steps")


def schedule(options: DfiOptions) -> tuple[list[dict[str, Any]], int]:
    """The passes and the forecast start, from the WRF route's Rust lifecycle."""

    from woof.core.dfi_runtime import lifecycle

    passes, start = lifecycle(options.dfi_opt, 0, options.dfi_fwdstop_seconds)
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
    """The filter leg's weighted sums on the card (``dfi.cu``'s row kernels on hex's prognostic arrays).

    ``bind`` once before the step loop, ``sample`` at step 0 and after every committed step, ``finish`` after the
    last step.  Each sample reads the arrays the committed atmosphere holds then: the dycore hands every step a
    new atmosphere, so no pointer is kept across steps.
    """

    def __init__(self, options: DfiOptions, out: Path):
        self.options = options
        self.out = Path(out)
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
        expected = Fraction(self.options.dfi_fwdstop_seconds) / Fraction(str(dt))
        if expected != steps:
            raise ValueError(f"the filter leg runs {steps} steps, but its window is {expected} steps")
        from woof.core.dfi_runtime import weights
        from woof.numerics import is_strict

        host = weights(int(self.options.dfi_fwdstop_seconds), float(dt), int(self.options.dfi_cutoff_seconds),
                       int(self.options.dfi_nfilter))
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
                                  coefficient_sum=float(np.sum(host, dtype=np.float64)), strict=self.strict)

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

        cp = self.cp
        values = self.filtered()
        atmosphere = dycore.atmosphere
        candidate = replace(atmosphere, state=replace(atmosphere.state, **values))
        saved = dycore._rebuild_saved_diagnostics(candidate)
        host = {name: cp.asnumpy(values[name]) for name in STATE_FIELDS}
        host.update({name: cp.asnumpy(getattr(saved, name)) for name in SAVED_FIELDS})
        if getattr(dycore, "regional_v841", None) is not None:
            host = solve_extent(host, n_cells=int(mesh.dimensions["nCells"]), n_edges=int(mesh.dimensions["nEdges"]))
        valid_seconds = Fraction(self.options.dfi_fwdstop_seconds, 2)
        payload = dict(schema=SCHEMA, options=self.options.receipt(), scalar_names=list(scalar_names),
                       valid_seconds=str(valid_seconds), fields=host, filter=dict(self.receipt_block),
                       checkpoint=None)
        path = self.out / FILTERED_NAME
        _write(path, payload)
        self.receipt_block.update(samples=self.samples, path=str(path))
        return path

    def receipt(self) -> dict[str, Any]:
        return dict(self.receipt_block, options=self.options.receipt(), samples=self.samples)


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


def door_refusal(arguments: Any) -> str | None:
    """Why this run cannot take the two-leg DFL; None when it can."""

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
    if name != "cuda":
        return f"the hex digital filter runs on CUDA; this run's backend is {name}"
    from .fullstep_lts_admission import moving_region_requested
    if moving_region_requested():
        return "the hex digital filter does not run with a moving region"
    return None


def run_dfl(arguments: Any, native_config: Any, native_text: str, run: Callable[..., int]) -> int:
    """``woof hex forecast --dfi-opt 1``: the filter leg, then the forecast from the filtered midpoint state."""

    options = DfiOptions.from_arguments(arguments)
    if options is None:
        return run(arguments, native_config, native_text)
    refusal = door_refusal(arguments)
    if refusal is not None:
        raise ValueError(refusal)
    hours = getattr(arguments, "hours", None)
    validate(options, run_seconds=None if hours is None else Fraction(str(hours)) * 3600)
    if getattr(arguments, "preflight", False):
        # A preflight reads the start and prices the card; the filter leg reads the same start.
        return run(arguments, native_config, native_text)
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
