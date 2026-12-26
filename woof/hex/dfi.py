"""Digital filter initialisation (DFI) for hex forecasts on the MPAS suite route (opt-in).

MPAS-A has no DFI; this is WRF's (``share/dfi.F``, byte-identical in WRF 4.6.1, 4.7.1 and 4.8.1), carried onto
the hex mesh with the WRF route's own pieces rather than copies of them:

* the filter coefficients and the pass schedule come from the Rust DFI runtime the WRF route uses
  (``woof.core.dfi_runtime.weights`` and ``lifecycle``, ``tools/dfi-runtime``), so every ``dfi_nfilter`` (0-8)
  has WRF's coefficient words;
* the weighted sums and the final normalisation run in the WRF route's CUDA row kernels (``dfi.cu``:
  ``dfi_accumulate_fields``, ``dfi_advance_coefficient``, ``dfi_reset_fields``), which are layout free;
* the controls are held to WRF's limits (``woof.dfi_control.validate_dfi_controls``).

Every selector runs on one card (CUDA, or Metal through the backend facade), at a fixed step over the filter
window, from a fresh start, as legs of the ordinary forecast, on the MPAS suite route (``run_dfi``) and on the
column route (``--physics-suite arwen_*``, ``run_column_dfi``; see the section at the end).  With
``--adaptive-timestep`` DDFI's and TDFI's forecast, which starts fresh from the analysis, takes the adaptive step
after the fixed-step legs (``fixed_step``), as WRF's DFI holds its step over the window.

DFL (``dfi_opt = 1``, digital filter launch; ``run_dfl``):

1. the filter leg integrates forward from the analysis to ``dfi_fwdstop_seconds``, sampling the dycore's
   prognostic state after every step (``DflFilter.sample``, step 0 included), and seals the route's ordinary
   checkpoint at the window midpoint.  At its end it normalises the sums, rebuilds the saved diagnostics from the
   filtered state on the card and writes both to ``dfi-filtered.pkl``;
2. the forecast leg resumes from the midpoint checkpoint (physics, land and clocks continue from there) with the
   dycore state replaced by the filtered one and WRF's reset surface fields (``FilteredInsert``).  As in WRF's
   DFL the forecast starts at the window midpoint (``lifecycle``'s forecast start).

DDFI and TDFI (``dfi_opt = 2`` and ``3``; ``run_backward_forward``) begin with WRF's backward pass, then filter
forward and start the forecast at the analysis, in three legs:

1. the backward leg (``BackwardLeg``) integrates the dycore alone (no physics, no output, as WRF's dfi_bck_init
   turns physics off) from the analysis to ``dfi_bckstop_seconds``.  TDFI filters it, as WRF does, and keeps the
   filtered state at the window midpoint; DDFI keeps the state at the backward stop;
2. the forward filter leg is the ordinary forecast from that state, its clock started at the backward leg's
   result time, filtering over the window to ``dfi_fwdstop_seconds`` with physics on (WRF's dfi_fwd);
3. the forecast leg starts fresh from the analysis with the dycore state replaced by the filtered one
   (``StartInsert``) and WRF's reset surface fields; the other land and physics fields and the clocks start
   from the analysis, as WRF's forecast after DDFI/TDFI starts at the analysis time.

The backward integration.  MPAS's adiabatic, inviscid equations are reversible: integrating them backward by
``dt`` is integrating forward by ``dt`` the state with every velocity reversed (rho_zz*u, rho_zz*w and the saved
normal and vertical velocities) on a sphere turning the other way (fEdge, fVertex and fCell negated, and the
perturbation-Coriolis reference winds u_init and v_init with them), then reversing the velocities back.  The
backward leg integrates that way, with the dycore's own kernels and step.  As WRF's dfi_bck_init sets damp_opt = 0,
diff_opt = 0, diff_6th_opt = 0 and km_opt = 1 for its backward pass, the backward leg's dycore runs with MPAS's
switches for the same terms off (``BACKWARD_DYCORE_SWITCHES``: horizontal mixing and the Smagorinsky and fourth-order
viscosities, the CAM upper viscosity, the upper w and u Rayleigh layers, the eddy sponge, LES diffusion).  What WRF
keeps there the leg keeps too, each damping in the direction the pass marches: the third-order upwind part of
transport and the monotonic limiter (the sign of the step on the upwind dissipation that the WRF route carries for
its negative step, ``woof.core.advection.time_direction``), divergence damping (WRF's smdiv) and the acoustic
off-centering (WRF's epssm).  The step stays positive everywhere the dycore asserts it.

Filtered fields are hex's prognostic variables: rho_zz, rho_zz*theta_m, rho_zz*u (edges), rho_zz*w and every
scalar, the scalars floored at zero as WRF floors its moisture and scalar arrays.  With ``dfi_savehydmeteors = 1``
(WRF's dfi_save_arrays and dfi_array_reset, ``woof.core.kernels.dfi_reset``) only water vapour among the scalars is
filtered: every other scalar (hydrometeors and number concentrations) is the analysis's, floored at zero, at the
start of the forward filter pass and in the filtered state; DDFI and TDFI then raise the filtered vapour to
saturation wherever the analysis was saturated or cloudy (qc or qi above 1e-6), with WRF's saturation formula.

After the forward filter pass the filtered start takes WRF's surface fields (``reset_surface``): snow, snow depth,
snow cover and canopy water are the larger of the pass's end value and the analysis's, and skin temperature, soil
temperature and soil moisture (RUC: also qvg, tsnav, soilt1, smfr3d, keepfr3d) are the analysis's wherever the
reset snow cover is zero; with ``dfi_savehydmeteors = 1`` every one is the analysis's.  The forecast's first frame
carries the surface pressure diagnosed from the filtered state (MPAS's microphysics diagnostic).

Declared differences from WRF: DFL's other land and physics fields continue from the window midpoint, DDFI's and
TDFI's from the analysis (WRF carries them from the end of its forward pass); the backward pass transports every
scalar with the dycore's own transport where WRF moves water vapour with ``moist_adv_dfi_opt``; WRF's hydrostatic
rebalance after the reset is the dycore's own diagnostic rebuild (the equation of state); the filtered state is not
written as a separate input file (``dfi_write_filtered_input``): it is ``dfi-filtered.pkl`` and the forecast's first
frame.

The controls also come from a WRF namelist's &dfi_control (``--dfi-namelist``, ``options_from_namelist``) and from
``woof go``'s experiment TOML (``woof.go_hex``).  Refused by name: every run shape the legs do not cover
(``door_refusal``); DDFI and TDFI also need a global mesh (no boundary values precede a limited-area analysis).
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, fields, replace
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

#: WRF's dfi_bck_init turns diffusion and damping off for the backward pass (damp_opt = 0, diff_opt = 0,
#: diff_6th_opt = 0, km_opt = 1; the WRF route's woof.core.dfi_model.backward_configuration).  MPAS's switches for
#: the same terms, each set only where the dycore's configuration carries it.  Divergence damping (WRF's smdiv),
#: the acoustic off-centering (epssm), the third-order upwinding and the monotonic limiter stay, as in WRF.
BACKWARD_DYCORE_SWITCHES = (
    ("config_horiz_mixing", "off"),             # 2nd/4th-order and Smagorinsky mixing (diff_opt, diff_6th_opt)
    ("config_len_disp", 0.0),                   # the Smagorinsky knobs, inactive with the mixing off
    ("config_smagorinsky_coef", 0.0),
    ("config_visc4_2dsmag", 0.0),               # fourth-order background viscosity (diff_6th_opt)
    ("config_mpas_cam_coef", 0.0),              # CAM upper-level viscosity (damp_opt)
    ("config_xnutr", 0.0),                      # upper w Rayleigh layer (damp_opt = 3)
    ("config_rayleigh_damp_u", False),          # upper u Rayleigh layer (damp_opt = 2)
    ("config_rayleigh_damp_eddy_levels", 0),    # the eddy sponge (damping)
    ("config_les_model", "none"),               # LES diffusion (diff_opt = 2, km_opt = 2/3)
    ("config_mix_scalars", False),
    ("config_vertical_mixing", False),          # explicit vertical mixing (diff_opt)
)

#: WRF's surface fields reset after the forward filter pass (dfi_array_reset; the WRF route's dfi_reset.cu
#: SURFACE_WATER, SURFACE_SOIL and RUC_SURFACE), each with its MPAS pool name.
SURFACE_WATER = (("snow", "snow"), ("snowh", "snowh"), ("snowc", "snowc"), ("canwat", "canwat"))
SURFACE_SOIL = (("tsk", "skintemp"), ("tslb", "tslb"), ("smois", "smois"))
RUC_SOIL = (("qvg", "qvg"), ("tsnav", "tsnav"), ("soilt1", "soilt1"), ("smfr3d", "smfr3d"),
            ("keepfr3dflag", "keepfr3d"))
SURFACE_POOLS = ("sfc_input", "diag_physics")

#: MPAS's constants (mpas_constants.F) and WRF's saturation over liquid (dfi_reset.cu dfi_rslf, Thompson's RSLF).
CP_OVER_RGAS = 1004.5 / 287.0
P0 = 1.0e5
GRAVITY = 9.80616
RVORD = np.float32(461.6 / 287.0)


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
#: WRF's other DFI keys, as hex reads them from a namelist or a go TOML: the value(s) a hex run matches, and why.
#: dfi_write_filtered_input and dfi_write_dfi_history take either value: every hex run keeps its filtered start
#: (dfi-filtered.pkl, and the forecast's first frame) and its legs' frames (dfi-backward/, dfi-filter/).
INERT_KEYS: dict[str, tuple[tuple[Any, ...], str]] = {
    "time_step_dfi": ((-1,), "the hex legs step at the run's own --dt"),
    "moist_adv_dfi_opt": ((0,), "hex's backward pass moves every scalar with the dycore's own transport"),
    "dfi_constant_bc": ((False,), "a hex limited-area filter leg reads its boundary series as the forecast does"),
}
OUTPUT_KEYS = ("dfi_write_filtered_input", "dfi_write_dfi_history", "dfi_time_dim")


def inert_refusal(key: str, value: Any) -> str | None:
    """Why a WRF DFI key at this value is not run on hex; None when hex runs it as WRF would."""

    if key in OUTPUT_KEYS:
        return None
    allowed, why = INERT_KEYS[key]
    if value in allowed and type(value) is type(allowed[0]):
        return None
    return f"{key} = {value!r} is not run on hex ({why}); hex runs {allowed[0]!r}"


def options_from_namelist(path: Path, *, analysis: Any) -> "DfiOptions | None":
    """The filter controls of a WRF namelist's &dfi_control (``woof.dfi_control.import_dfi``).

    The stop dates are WRF's absolute dates, read against &time_control's start_*; a namelist without start_* is
    read against this run's analysis, and one whose start differs from it is refused.  None when dfi_opt is 0."""

    from datetime import datetime

    from woof.dfi_control import import_dfi
    from woof.fortran_namelist import parse_namelist_text

    path = Path(path).expanduser()
    sections = parse_namelist_text(path.read_text(), source=str(path))
    if "dfi_control" not in sections:
        raise ValueError(f"{path} has no &dfi_control group")
    time = dict(sections.get("time_control", {}))
    if (time.get("restart") or [False])[0] and (sections["dfi_control"].get("dfi_opt") or [0])[0]:
        raise ValueError(f"{path}: &time_control restart = .true. with dfi_opt: the hex digital filter runs from a "
                         "fresh analysis")
    units = ("year", "month", "day", "hour", "minute", "second")
    given = [time.get("start_" + unit) for unit in units]
    if any(value is not None for value in given):
        start = datetime(*[(value or [default])[0] for value, default in zip(given, (2004, 1, 1, 0, 0, 0))])
        if analysis is not None and start != analysis:
            raise ValueError(f"{path}: &time_control starts at {start:%Y-%m-%d_%H:%M:%S}, this run's analysis is "
                             f"{analysis:%Y-%m-%d_%H:%M:%S}; the DFI stop dates are read against the start")
    elif analysis is not None:
        time.update({"start_" + unit: [getattr(analysis, unit)] for unit in units})
        sections = dict(sections, time_control=time)

    def error(section, key, value, why):
        return ValueError(f"{path}: &{section} {key} = {value!r}: {why}")

    values = import_dfi(sections, error=error)
    if not values:
        return None
    for key in (*INERT_KEYS, *OUTPUT_KEYS):
        refusal = inert_refusal(key, values[key]) if key in values else None
        if refusal is not None:
            raise ValueError(f"{path}: {refusal}")
    selector = int(values["dfi_opt"])
    # DFL integrates forward only: WRF reads no backward stop for it (its date is the Registry default's).
    keys = [key for key in CONTROL_KEYS if not (selector == 1 and key == "dfi_bckstop_seconds")]
    return DfiOptions(dfi_opt=selector, **{key: int(values[key]) for key in keys})


def resolve_options(arguments: Any, native_text: str) -> "DfiOptions | None":
    """The run's filter controls: --dfi-namelist's &dfi_control, or the --dfi-* flags (one source, not both)."""

    namelist = getattr(arguments, "dfi_namelist", None)
    if namelist is None:
        return DfiOptions.from_arguments(arguments)
    flags = [key for key in ("dfi_opt", *CONTROL_KEYS) if getattr(arguments, key, None) is not None]
    if flags:
        raise ValueError(f"--dfi-namelist names the filter's controls; drop "
                         f"{', '.join('--' + key.replace('_', '-') for key in flags)} (one source, not two)")
    return options_from_namelist(Path(namelist), analysis=analysis_start(arguments, native_text))


def validate(options: DfiOptions, *, dt: Any = None, run_seconds: Any = None) -> None:
    """WRF's limits (woof.dfi_control) plus what the hex legs run; ``dt`` None skips the step checks."""

    from woof import dfi_control

    if options.dfi_opt not in SELECTOR_NAMES:
        raise ValueError("dfi_opt must be 0 (off), 1 (DFL), 2 (DDFI) or 3 (TDFI) on hex")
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


def backward_dycore_config(config: Any) -> tuple[Any, dict[str, list[Any]]]:
    """The backward leg's dycore configuration: ``config`` with WRF's dfi_bck_init diffusion and damping off.

    Returns the configuration and the switches it changed (name: [run's value, backward value]).  A configuration
    without one of the switches keeps it as it is (that term does not exist there)."""

    present = {f.name for f in fields(config)}
    changes = {name: value for name, value in BACKWARD_DYCORE_SWITCHES
               if name in present and getattr(config, name) != value}
    switched = {name: [getattr(config, name), value] for name, value in changes.items()}
    return (replace(config, **changes) if changes else config), switched


def _host(value: Any) -> np.ndarray:
    return value.get() if hasattr(value, "get") else np.asarray(value)


def _rslf(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """WRF's saturation mixing ratio over liquid (dfi_reset.cu dfi_rslf), in float32."""

    f = np.float32
    x = np.maximum(f(-80.0), t - f(273.16))
    es = f(.611583699e3) + x * (f(.444606896e2) + x * (f(.143177157e1) + x * (f(.264224321e-1) + x * (
        f(.299291081e-3) + x * (f(.203154182e-5) + x * (f(.702620698e-8) + x * (f(.379534310e-11)
                                                                                 + x * f(-.321582393e-13))))))))
    es = np.minimum(es, p * f(.15))
    return f(.622) * es / (p - es)


def _saturation(theta_m: np.ndarray, exner: np.ndarray, qv: np.ndarray) -> np.ndarray:
    """Saturation mixing ratio at hex's state: T from the moist theta and Exner, p from Exner (MPAS's constants)."""

    f = np.float32
    theta_m, exner, qv = (np.asarray(a, dtype=np.float32) for a in (theta_m, exner, qv))
    temperature = theta_m / (f(1) + RVORD * qv) * exner
    pressure = f(P0) * np.power(exner, f(CP_OVER_RGAS))
    return _rslf(pressure, temperature)


def saturated_at(theta_m: Any, exner: Any, qv: Any, qc: Any = None, qi: Any = None) -> np.ndarray:
    """WRF's dfi_save_relative_humidity flag: relative humidity 1 (saturated, or cloud water or ice above 1e-6)."""

    qv = _host(qv).astype(np.float32)
    rh = np.minimum(np.float32(1), np.maximum(np.float32(0), qv / _saturation(_host(theta_m), _host(exner), qv)))
    cloud = np.zeros(qv.shape, bool)
    for q in (qc, qi):
        if q is not None:
            cloud |= _host(q) > np.float32(1.e-6)
    return (rh == np.float32(1)) | cloud


def saturate_vapour(theta_m: np.ndarray, exner: np.ndarray, qv: np.ndarray, saturated: np.ndarray) -> np.ndarray:
    """WRF's dfi_restore_saturated_vapour: qv raised to saturation where the analysis was saturated."""

    qv = np.asarray(qv, dtype=np.float32)
    if saturated.shape != qv.shape:
        raise ValueError(f"the analysis saturation flags have shape {saturated.shape}, the filtered vapour {qv.shape}")
    return np.where(saturated, np.maximum(qv, _saturation(theta_m, exner, qv)), qv).astype(np.float32)


def scalar_index(scalar_names: Any, name: str) -> int | None:
    names = list(scalar_names)
    return names.index(name) if name in names else None


def keep_analysis_scalars(filtered: Any, kept: Any, qv: int) -> Any:
    """dfi_savehydmeteors = 1: every scalar but water vapour is the analysis's (kept, floored at zero)."""

    out = kept.copy()
    out[qv] = filtered[qv]
    return out


def surface_fields(session: Any, layout: Any) -> dict[str, tuple[str, str]]:
    """WRF's reset fields this run's pools carry: WRF name -> (pool, MPAS name)."""

    configs = getattr(layout, "configs", {}) or {}
    ruc = str(configs.get("config_lsm_scheme", "")).strip() == "sf_ruc"
    known = getattr(getattr(session, "native", None), "_fields", {})
    found: dict[str, tuple[str, str]] = {}
    for wrf, name in SURFACE_WATER + SURFACE_SOIL + (RUC_SOIL if ruc else ()):
        pool = next((p for p in SURFACE_POOLS if (p, name) in known), None)
        if pool is not None:
            found[wrf] = (pool, name)
    if found and "snowc" not in found:
        raise ValueError("the digital filter's surface reset keys the soil fields on the snow cover, and this run's "
                         "pools carry no snowc")
    return found


def capture_surface(session: Any, layout: Any) -> dict[str, np.ndarray]:
    """The reset fields' current words (solve cells), as host copies."""

    return {wrf: np.array(_host(session.field(pool, name)), copy=True)
            for wrf, (pool, name) in surface_fields(session, layout).items()}


def reset_surface(analysis: dict[str, np.ndarray], end: dict[str, np.ndarray], *,
                  save_hydrometeors: bool) -> dict[str, np.ndarray]:
    """WRF's dfi_array_reset of the surface (dfi_reset.cu dfi_reset_surface_water / dfi_reset_surface_soil).

    ``end`` holds the forward pass's last words, ``analysis`` the words saved at its start.  Snow, snow depth, snow
    cover and canopy water take the larger of the two (the analysis's with ``save_hydrometeors``); the soil fields
    take the analysis's where the reset snow cover is zero (everywhere with ``save_hydrometeors``) and keep the
    pass's end value under snow."""

    if set(analysis) != set(end):
        raise ValueError(f"the surface reset holds {sorted(analysis)} at the pass start and {sorted(end)} at its end")
    out: dict[str, np.ndarray] = {}
    water = [wrf for wrf, _ in SURFACE_WATER if wrf in analysis]
    for wrf in water:
        out[wrf] = (analysis[wrf].copy() if save_hydrometeors
                    else np.maximum(end[wrf], analysis[wrf]).astype(analysis[wrf].dtype))
    bare = None if save_hydrometeors else (out["snowc"] == 0)
    for wrf in analysis:
        if wrf in out:
            continue
        a, e = analysis[wrf], end[wrf]
        out[wrf] = a.copy() if bare is None else np.where(np.broadcast_to(bare, a.shape), a, e).astype(a.dtype)
    return out


def diagnosed_surface_pressure(*, rho_zz: Any, zz: Any, zgrid: Any, qv: Any, pressure_p: Any,
                               pressure_base: Any) -> np.ndarray:
    """MPAS's surface pressure diagnostic (mpas_atmphys_driver_microphysics.F, as hex's microphysics forms it)."""

    f = np.float32
    rho_zz, zz, zgrid, qv, pressure_p, pressure_base = (
        _host(a).astype(np.float32) for a in (rho_zz, zz, zgrid, qv, pressure_p, pressure_base))
    tem1 = zgrid[1] - zgrid[0]
    tem2 = zgrid[2] - zgrid[1]
    rho1 = rho_zz[0] * zz[0] * (f(1) + qv[0])
    rho2 = rho_zz[1] * zz[1] * (f(1) + qv[1])
    surface = f(0.5) * f(GRAVITY) * tem1 * (rho1 - f(0.5) * (rho2 - rho1) * tem1 / (tem1 + tem2))
    return (surface + pressure_p[0] + pressure_base[0]).astype(np.float32)


class _StartHooks:
    """What a filtered start does to the physics pools: WRF's surface reset before the physics init, and the
    first frame's surface pressure from the filtered state after it."""

    payload: dict[str, Any]
    receipt_block: dict[str, Any]

    def reset_surface(self, session: Any, layout: Any) -> None:
        block = self.payload.get("surface")
        if not block:
            return
        fields_found = surface_fields(session, layout)
        values = reset_surface(block["analysis"], block["end"],
                               save_hydrometeors=bool(self.payload["options"].get("dfi_savehydmeteors")))
        missing = sorted(set(values) - set(fields_found))
        if missing:
            raise ValueError(f"the filtered state resets {missing}, which this run's pools do not carry")
        for wrf, value in values.items():
            pool, name = fields_found[wrf]
            current = _host(session.field(pool, name))
            if current.shape != value.shape:
                raise ValueError(f"the surface reset's {wrf} has shape {value.shape}, this run's {pool}.{name} "
                                 f"{current.shape}")
            session.put(pool, name, value.astype(current.dtype, copy=False))
        snowc = values.get("snowc")
        self.receipt_block["surface_reset"] = dict(
            fields=sorted(values), rule="analysis" if self.payload["options"].get("dfi_savehydmeteors") else
            "snow fields max(end, analysis); soil fields the analysis's where snow cover is zero",
            snow_covered_cells=None if snowc is None else int(np.count_nonzero(snowc)))

    def diagnose_surface_pressure(self, session: Any, layout: Any) -> None:
        indices = getattr(layout, "indices", {}) or {}
        if ("state", "index_qv") not in indices:
            return
        qv = int(indices["state", "index_qv"]) - 1
        value = diagnosed_surface_pressure(
            rho_zz=session.field("state", "rho_zz"), zz=session.field("mesh", "zz"),
            zgrid=session.field("mesh", "zgrid"), qv=_host(session.field("state", "scalars"))[qv],
            pressure_p=session.field("diag", "pressure_p"), pressure_base=session.field("diag", "pressure_base"))
        if not np.isfinite(value).all():
            raise RuntimeError("the surface pressure diagnosed from the filtered state is not finite")
        session.put("diag", "surface_pressure", value)
        self.receipt_block["surface_pressure"] = dict(diagnosed="from the filtered state",
                                                      mean_pa=float(np.mean(value, dtype=np.float64)))


class DflFilter:
    """A filter pass's weighted sums on the card (``dfi.cu``'s row kernels on hex's prognostic arrays).

    ``bind`` once before the step loop, ``sample`` at step 0 and after every committed step, ``finish`` after the
    last step.  Each sample reads the arrays the committed atmosphere holds then: the dycore hands every step a
    new atmosphere, so no pointer is kept across steps.

    The window is DFL's forward window unless named: ``window_seconds`` long, its result valid at
    ``valid_seconds`` from the analysis.  ``backward`` marks TDFI's backward pass, which samples the reversed
    integration (``BackwardLeg``): the coefficients are WRF's for its negative step, and the filtered velocities
    are reversed back before they are written.

    With ``dfi_savehydmeteors = 1`` the first sample (the pass's start, whose non-vapour scalars are the
    analysis's) keeps every scalar floored at zero, and the filtered state takes them in place of their filtered
    values (WRF's dfi_save_arrays and dfi_array_reset); ``saturated`` (DDFI and TDFI's forward pass) then raises the
    filtered vapour to saturation where the analysis was saturated.  A forward pass also records WRF's reset
    surface fields at its start (``capture_surface``, from the physics pools before the physics init) and at its
    end (``finish``), for the forecast's ``reset_surface``.
    """

    def __init__(self, options: DfiOptions, out: Path, *, window_seconds: int | None = None,
                 valid_seconds: Any = None, backward: bool = False, name: str = FILTERED_NAME,
                 saturated: np.ndarray | None = None):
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
        self.saturated = saturated
        self.kept = None
        self.surface_start: dict[str, np.ndarray] | None = None
        self.extra_payload: dict[str, Any] = {}

    def capture_surface(self, session: Any, layout: Any) -> None:
        """The reset fields at the pass's start (WRF's dfi_save_arrays), before the physics init."""

        if not self.backward:
            self.surface_start = capture_surface(session, layout)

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
        if step == 0 and self.options.dfi_savehydmeteors:
            # dfi_save_arrays' snapshot of the hydrometeors and scalars, floored at zero (dfi_snapshot_fields).
            self.kept = cp.maximum(arrays["scalars"], cp.float32(0))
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

    def finish(self, dycore: Any, *, mesh: Any, scalar_names: Any, session: Any = None, layout: Any = None) -> Path:
        """Write the filtered state and its rebuilt saved diagnostics (solve extent, as the carrier holds)."""

        values = self.filtered()
        adjust = None
        extra = dict(self.extra_payload)
        if self.options.dfi_savehydmeteors:
            qv = scalar_index(scalar_names, "qv")
            if qv is None or self.kept is None:
                raise ValueError("dfi_savehydmeteors = 1 filters water vapour only, and this run has no qv scalar")
            values = dict(values, scalars=keep_analysis_scalars(values["scalars"], self.kept, qv))
            if self.saturated is not None:
                adjust = _vapour_adjustment(qv, self.saturated)
            self.receipt_block["savehydmeteors"] = dict(
                filtered="dynamics and qv", kept="every other scalar, from the pass's start",
                saturated_points=None if self.saturated is None else int(np.count_nonzero(self.saturated)))
        if self.backward:
            values = reverse_velocities(values)
        elif session is not None and self.surface_start is not None:
            extra["surface"] = dict(analysis=self.surface_start, end=capture_surface(session, layout))
            self.receipt_block["surface_fields"] = sorted(self.surface_start)
        path = write_state(dycore, values, cp=self.cp, mesh=mesh, scalar_names=scalar_names, options=self.options,
                           valid_seconds=self.valid_seconds, filter_block=dict(self.receipt_block),
                           path=self.out / self.name, adjust=adjust, extra=extra)
        self.receipt_block.update(samples=self.samples, path=str(path))
        return path

    def receipt(self) -> dict[str, Any]:
        return dict(self.receipt_block, options=self.options.receipt(), samples=self.samples)


def reverse_velocities(values: dict[str, Any]) -> dict[str, Any]:
    """The same fields with the state's velocities reversed (a sign flip: exact in every word)."""

    return {name: (-value if name in REVERSED_STATE else value) for name, value in values.items()}


def _vapour_adjustment(qv: int, saturated: np.ndarray) -> Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """WRF's dfi_restore_saturated_vapour on a written state (theta_m and Exner from its rebuilt diagnostics)."""

    def adjust(host: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        scalars = host["scalars"].copy()
        scalars[qv] = saturate_vapour(host["theta_m"], host["exner"], scalars[qv], saturated)
        # theta_m (rho_zz*theta_m) is held, as WRF holds t_2: the saved diagnostics do not read the vapour.
        return dict(host, scalars=scalars)

    return adjust


def write_state(dycore: Any, values: dict[str, Any], *, cp: Any, mesh: Any, scalar_names: Any,
                options: DfiOptions, valid_seconds: Any, filter_block: dict[str, Any], path: Path,
                adjust: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]] | None = None,
                extra: dict[str, Any] | None = None) -> Path:
    """A dycore state (device arrays) and the saved diagnostics rebuilt from it, as a start for another leg."""

    atmosphere = dycore.atmosphere
    candidate = replace(atmosphere, state=replace(atmosphere.state, **values))
    saved = dycore._rebuild_saved_diagnostics(candidate)
    host = {name: cp.asnumpy(values[name]) for name in STATE_FIELDS}
    host.update({name: cp.asnumpy(getattr(saved, name)) for name in SAVED_FIELDS})
    if getattr(dycore, "regional_v841", None) is not None:
        host = solve_extent(host, n_cells=int(mesh.dimensions["nCells"]), n_edges=int(mesh.dimensions["nEdges"]))
    if adjust is not None:
        host = adjust(host)
    payload = dict(schema=SCHEMA, options=options.receipt(), scalar_names=list(scalar_names),
                   valid_seconds=str(Fraction(str(valid_seconds))), fields=host, filter=filter_block,
                   checkpoint=None, **(extra or {}))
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


class FilteredInsert(_StartHooks):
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


class StartInsert(_StartHooks):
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
        if init_path is None or str(Path(init_path).resolve()) != self.init.get("path"):
            raise ValueError(f"{self.path} starts a run from {self.init.get('path')}, not from {init_path}")
        return self.apply_state(state, saved, names=names)

    def apply_state(self, state: Any, saved: Any, *, names: Any):
        """The swap without the init path check: the column route's door binds the leg's init itself (its
        forward filter leg reads a copy of the init whose start is moved to the leg's clock)."""

        from .driver import DrySavedDiagnostics
        from .state import PrognosticState

        payload = self.payload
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
        self.switched: dict[str, list[Any]] = {}
        self.kept = None
        self.saturated = None

    def dycore_config(self, config: Any) -> Any:
        """The backward leg's dycore configuration: WRF's dfi_bck_init diffusion and damping off."""

        config, self.switched = backward_dycore_config(config)
        return config

    def reverse(self, *, mesh: Any, state: Any, saved: Any, profiles: Any, limited_area: bool, resumed: bool,
                execution: Any, fork_dycore: Any = None, scalar_names: Any = None) -> tuple[Any, Any, Any, Any]:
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
        if self.options.dfi_savehydmeteors:
            # WRF's dfi_save_arrays at the backward pass's start: the scalars (floored at zero) and the analysis's
            # relative-humidity flag, from its moist theta and Exner (dfi_save_relative_humidity).
            names = list(scalar_names or ())
            qv = scalar_index(names, "qv")
            if qv is None:
                raise ValueError("dfi_savehydmeteors = 1 filters water vapour only, and this run has no qv scalar")
            scalars = _host(state.scalars)
            self.kept = np.maximum(scalars, np.float32(0))
            row = {name: scalars[i] for i, name in enumerate(names)}
            self.saturated = saturated_at(saved.theta_m, saved.exner, row["qv"], row.get("qc"), row.get("qi"))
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
        extra = {} if self.saturated is None else dict(saturated=self.saturated)
        if self.filter is not None:
            self.filter.extra_payload = extra
            path = self.filter.finish(dycore, mesh=mesh, scalar_names=scalar_names)
            block = self.filter.receipt()
        else:
            state = dycore.atmosphere.state
            values = reverse_velocities({name: getattr(state, name) for name in STATE_FIELDS})
            block = dict(options=self.options.receipt(), samples=0)
            if self.kept is not None:
                # The forward pass starts from the analysis's hydrometeors and scalars (restore_hydrometeors).
                values["scalars"] = keep_analysis_scalars(values["scalars"], cp.asarray(self.kept),
                                                          scalar_index(scalar_names, "qv"))
            path = write_state(dycore, values, cp=cp, mesh=mesh, scalar_names=scalar_names, options=self.options,
                               valid_seconds=self.valid_seconds, filter_block=dict(block),
                               path=self.out / BACKWARD_NAME, extra=extra)
        self.receipt_block = dict(block, steps=int(steps), dt=float(dt), window_seconds=self.window_seconds,
                                  valid_seconds=str(self.valid_seconds), path=str(path),
                                  integration="reversed velocities and Coriolis, forward step (adiabatic dycore)",
                                  dycore_switched_off=self.switched,
                                  dycore_kept=["divergence damping (config_smdiv)", "acoustic off-centering",
                                               "third-order upwinding and the monotonic limiter"])
        (self.out / "dfi-backward-receipt.json").write_text(json.dumps(self.receipt_block, indent=2,
                                                                       default=str) + "\n")
        return 0

    def receipt(self) -> dict[str, Any]:
        return dict(self.receipt_block)

    def run_column(self, *, host: Any, cache: Any, dt: float, steps: int) -> dict[str, Any]:
        """The column route's backward leg: the dycore alone on the reversed analysis, built from the column run's
        prepared host state (its physics is never built), then ``run``."""

        import time

        from .cuda_driver import CudaDryDycoreDriver
        from .species_row import species_row_for_names
        from .turbo_controls import fast_dycore_enabled

        if fast_dycore_enabled():
            raise ValueError("the digital filter's backward pass runs the plain dycore; unset the fast dycore switch")
        prepared = host["prepared"]
        names = list(host["scalar_names"])
        config = self.dycore_config(column_dycore_config(host["config"]))
        mesh, state, saved, profiles = self.reverse(
            mesh=prepared.mesh, state=prepared.state, saved=prepared.saved_diagnostics,
            profiles=prepared.reference_wind_profiles, limited_area=host.get("regional") is not None, resumed=False,
            execution=None, scalar_names=names)
        dycore = CudaDryDycoreDriver.from_host(
            mesh, state, prepared.vertical, prepared.reference, config, saved_diagnostics=saved,
            terrain_metrics=prepared.terrain_metrics, advection_coefficients=prepared.advection_coefficients,
            kernel_cache=cache, reference_wind_profiles=profiles)
        # The large-step recovery and the scalar sub-steps the route's own dycore takes (none at or above the anchors).
        from .cuda_compensated_recovery import attach_compensated_recovery
        from . import scalar_substep

        attach_compensated_recovery(dycore)
        scalar_substep.install(dycore)
        started = time.perf_counter()
        self.run(dycore, dt=dt, steps=steps, scalar_names=names, mesh=mesh,
                 mass_loading=int(species_row_for_names(names).n_mass_loading))
        self.receipt_block["route"] = "column (MPAS-A v8.4.1 dycore alone; the column physics is not built)"
        seconds = time.perf_counter() - started
        return {"dfi_backward": self.receipt(), "walls": {"integration_seconds": seconds, "steps": int(steps)},
                "snapshot_files": {}}


def door_refusal(arguments: Any, options: DfiOptions | None = None) -> str | None:
    """Why this run cannot take the filter's legs; None when it can."""

    adaptive = getattr(arguments, "adaptive_timestep", None) not in (None, False, (), "", "off")
    if adaptive and (options is None or options.dfi_opt == 1):
        # DDFI's and TDFI's forecast starts fresh from the analysis and takes the adaptive step (adaptive_legs).
        return ("--adaptive-timestep with dfi_opt = 1 (DFL): DFL's forecast resumes the filter leg's checkpoint at "
                "the window midpoint, and an adaptive run does not resume a fixed-step checkpoint; use dfi_opt = 2 "
                "(DDFI) or 3 (TDFI), whose filter legs run at the fixed step and whose forecast starts fresh from the "
                "analysis on the adaptive step, as WRF's DFI runs its window at a fixed step")
    named = [(flag, key) for flag, key in (
        ("--restart-from", "restart_from"), ("--da-analysis", "da_analysis"),
        ("--iau-increment", "iau_increment"),
        ("--iau-analysis", "iau_analysis"), ("--iau-window-seconds", "iau_window_seconds"))
        if getattr(arguments, key, None) not in (None, False, (), "", "off")]
    if named:
        flags = ", ".join(flag for flag, _ in named)
        return (f"the hex digital filter (--dfi-opt) runs from a fresh analysis; {flags} is not run with it yet")
    for flag, key in (("--samehost-devices", "samehost_devices"), ("--hosts", "hosts")):
        if getattr(arguments, key, None) not in (None, False, (), "", "off"):
            return (f"the hex digital filter runs on one card: {flag} splits the mesh into ranks with halos, and the "
                    "filter's sums, the filtered start and DFL's midpoint checkpoint are formed on one card's whole "
                    "mesh (the route's checkpoints are one-card only); drop " + flag)
    for flag, key in (("--fullstep-local-timestep", "fullstep_local_timestep"), ("--local-timestep", "local_timestep")):
        if getattr(arguments, key, None) not in (None, False, (), "", "off"):
            return (f"the hex digital filter weighs one state per step on one clock, as WRF's filter does; {flag} "
                    "advances each rate class on its own step, so between the shared landings the classes are at "
                    "different times and no step's state exists to weigh; drop " + flag)
    from woof import backend
    name = backend.active() if hasattr(backend, "active") else "cuda"
    if name not in GPU_BACKENDS:
        return f"the hex digital filter runs on CUDA or Metal (mlx); this run's backend is {name}"
    from .fullstep_lts_admission import moving_region_requested
    if moving_region_requested():
        return ("the hex digital filter forms its state on one fixed mesh and inserts it into the same mesh; a moving "
                "region remaps the run onto another mesh as it moves, so neither the filter's sums nor the start "
                "survive a move; run the filter without the moving region")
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


def fixed_step(leg: Any) -> Any:
    """A filter or backward leg runs at the run's fixed step, as WRF's DFI holds its step over the filter window
    (time_step_dfi); with --adaptive-timestep only DDFI's and TDFI's forecast, which starts fresh from the
    analysis, takes the adaptive step."""

    if getattr(leg, "adaptive_timestep", None) not in (None, "off"):
        leg.adaptive_timestep = "off"
        # An adaptive run names no --dt (woof.hex.adaptive_dt.refusal); its legs step at the adaptive step's first
        # step (--adaptive-starting-dt), WRF's time_step, or else at the mesh row's step.
        start = getattr(leg, "adaptive_starting_dt", None)
        if getattr(leg, "dt", None) in (None, "auto", "row") and start not in (None, "", "auto"):
            leg.dt = start
    return leg


def fixed_step_text(native_text: str, leg: Any) -> str:
    """The MPAS suite route's namelist for a leg ``fixed_step`` gave a step: its config_dt is that step."""

    dt = getattr(leg, "dt", None)
    if dt in (None, "auto", "row") or getattr(leg, "adaptive_starting_dt", None) in (None, "", "auto") \
            or str(dt) != str(leg.adaptive_starting_dt):
        return native_text
    from .mpasphys.forecast_v842 import set_namelist_options
    return set_namelist_options(native_text, {"nhyd_model": {"config_dt": float(Fraction(str(dt)))}})


def run_dfi(arguments: Any, native_config: Any, native_text: str, run: Callable[..., int]) -> int:
    """``woof hex forecast --dfi-opt N``: the selector's legs, then the forecast; without --dfi-opt, ``run``."""

    options = resolve_options(arguments, native_text)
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
                       "WRF's reset surface fields (snow, snow depth and cover, canopy water, skin temperature, soil "
                       "temperature and moisture) follow WRF's rule from the pass's end and the analysis; every "
                       "other land, physics, chemistry, stochastic and coupled-component field continues from the "
                       "unfiltered integration at the midpoint (the route's checkpoint carries it; WRF carries it "
                       "from the end of its forward pass)",
                       "WRF's hydrostatic rebalance after the reset is the dycore's diagnostic rebuild (MPAS's "
                       "equation of state)",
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
    fixed_step(leg)
    leg_text = fixed_step_text(native_text, leg)
    # TDFI's backward result is the filtered state at the forward pass's start (the backward window's midpoint).
    leg._hex_dfi_backward = BackwardLeg(options, leg.out,
                                        valid_seconds=forward["start"] if options.dfi_opt == 3 else None)
    (leg.out / BACKWARD_NAME).unlink(missing_ok=True)
    print(f"digital-filter initialization: dfi_opt = {options.dfi_opt} ({name}), filter {options.dfi_nfilter}, "
          f"cutoff {options.dfi_cutoff_seconds} s: backward 0 s to {options.dfi_bckstop_seconds} s (dycore only"
          f"{', filtered' if options.dfi_opt == 3 else ''}) in {leg.out}", flush=True)
    rc = run(leg, native_config, leg_text)
    if rc:
        return rc
    started = leg.out / BACKWARD_NAME
    if not started.is_file():
        raise RuntimeError(f"the {name} backward leg left no state in {leg.out}")
    _bind_init(started, init)
    with started.open("rb") as stream:
        saturated = pickle.load(stream).get("saturated")

    # 2. Forward with physics over the filter window, its clock started where the backward result is valid.
    filter_leg, filter_text = shifted_start(arguments, native_text, analysis, forward["start"])
    filter_leg.out = out / FILTER_LEG
    filter_leg.hours = (forward["stop"] - forward["start"]) / 3600.0
    filter_leg.checkpoint_hours = None
    filter_leg.receipt = None
    filter_leg.dfi_opt = None
    fixed_step(filter_leg)
    filter_text = fixed_step_text(filter_text, filter_leg)
    filter_leg._hex_dfi_insert = StartInsert(started, init=init, offset_seconds=forward["start"])
    filter_leg._hex_dfi_filter = DflFilter(options, filter_leg.out, window_seconds=forward["stop"] - forward["start"],
                                           valid_seconds=forecast_start, saturated=saturated)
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
                       "the backward pass integrates the reversed state forward (velocities and Coriolis reversed) "
                       "with the dycore's mixing and damping layers off, as WRF's dfi_bck_init; its upwind "
                       "transport, divergence damping and off-centering damp in the marching direction, as WRF's "
                       "do with the step's sign",
                       "the backward pass transports every scalar with the dycore's own transport (WRF moves water "
                       "vapour with moist_adv_dfi_opt)",
                       "filtered variables are hex's prognostics (rho_zz, rho_zz*theta_m, rho_zz*u, rho_zz*w, "
                       "scalars), not WRF's (u, v, w, theta, ph, mu, moisture)",
                       "WRF's hydrostatic rebalance after the reset is the dycore's diagnostic rebuild (MPAS's "
                       "equation of state)",
                       "the forecast starts fresh from the analysis: WRF's reset surface fields follow WRF's rule "
                       "from the forward pass's end and the analysis, and every other land and physics field is the "
                       "analysis's (WRF carries those from the end of its forward pass)"])
    out.mkdir(parents=True, exist_ok=True)
    (out / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2, default=str) + "\n")
    return rc


# ---------------------------------------------------------------------------
# The column route (--physics-suite arwen_*: WOOF's column physics over MPAS-A's v8.4.1 dycore)
# ---------------------------------------------------------------------------
#
# The same legs on the route's own driver (woof.hex.drivers.run_cuda_v841_forecast).  The route binds its mesh
# constants once per process, so each filter or backward leg is a child ``woof hex forecast`` process
# (``run_leg_process``) and the forecast after them is the door's own run.  Each leg's driver reads its pieces from
# ``column_leg`` (a pickle named by COLUMN_LEG_ENV in a child; None on every run without the filter, which then
# runs exactly as before):
#
# * DFL: the filter leg is the route's ordinary forecast over the window with its checkpoint at the midpoint
#   (``--checkpoint-hours``), sampled after every committed step (``DflFilter``); the forecast leg resumes that
#   checkpoint (``--restart-from``) with the dycore state swapped for the filtered one (``column_resume``).
# * DDFI and TDFI: the backward leg builds the dycore alone on the reversed analysis (``BackwardLeg.run_column``:
#   the column physics config's dycore settings, WRF's dfi_bck_init switches off) and writes no frames; the forward
#   filter leg starts from a copy of the init whose start time is the backward result's valid time
#   (``shifted_init``: the route reads its clock from the init), with the dycore state swapped at the fresh start
#   (``column_fresh_start``); the forecast starts fresh from the analysis with the filtered state.
#
# The legs write beside --out, in ``<out>.dfi/`` (the route's driver creates its own output directory, so a leg
# cannot sit inside the forecast's).  Declared differences from the MPAS suite route's legs: WRF's surface reset is
# not applied (the column physics holds its land state inside the engine seam; DFL's land continues from the window
# midpoint, DDFI's and TDFI's is the analysis's), and the forecast's first frame diagnoses its surface pressure from
# the filtered state as every column-route frame does from the model state.

COLUMN_LEGS_SUFFIX = ".dfi"
#: Run shapes the column route's legs do not take (beside ``door_refusal``'s): each would be read differently by a
#: leg than by the forecast it starts.
COLUMN_REFUSED = (
    ("--analysis", "analysis"), ("--jedi-background", "jedi_background"),
    ("--background-hours", "background_hours"), ("--nudging", "nudging"),
    ("--obs-nudging", "obs_nudging"), ("--tc-climate", "tc_climate"),
)


@dataclass
class ColumnLeg:
    """What one leg of the column route's filter hands the route's driver."""

    filter: "DflFilter | None" = None
    insert: Any = None
    backward: "BackwardLeg | None" = None

    @property
    def writes_frames(self) -> bool:
        """The backward leg integrates the dycore alone and writes no history frame."""

        return self.backward is None


_COLUMN_LEG: ColumnLeg | None = None


#: The leg a child process of the column route's door runs: a pickle of its ``ColumnLeg`` (run_leg_process).
COLUMN_LEG_ENV = "WOOF_HEX_DFI_COLUMN_LEG"


def column_leg() -> ColumnLeg | None:
    """The column-route DFI leg this process is running; None on every other run."""

    global _COLUMN_LEG
    if _COLUMN_LEG is None and os.environ.get(COLUMN_LEG_ENV):
        with Path(os.environ[COLUMN_LEG_ENV]).open("rb") as stream:
            leg = pickle.load(stream)
        if not isinstance(leg, ColumnLeg):
            raise ValueError(f"{os.environ[COLUMN_LEG_ENV]} is not a column-route digital-filter leg")
        _COLUMN_LEG = leg
    return _COLUMN_LEG


class _ColumnLegScope:
    def __init__(self, leg: ColumnLeg):
        self.leg = leg

    def __enter__(self) -> ColumnLeg:
        global _COLUMN_LEG
        if _COLUMN_LEG is not None:
            raise RuntimeError("a column-route digital-filter leg is already running in this process")
        _COLUMN_LEG = self.leg
        return self.leg

    def __exit__(self, *exc) -> None:
        global _COLUMN_LEG
        _COLUMN_LEG = None


def column_leg_scope(leg: ColumnLeg) -> _ColumnLegScope:
    return _ColumnLegScope(leg)


def column_resume(leg: ColumnLeg, state: Any, saved: Any, *, checkpoint_path: Any, names: Any) -> tuple[Any, Any]:
    """The DFL forecast leg's resume: the checkpoint's dycore state for the filtered one (host arrays)."""

    if not isinstance(leg.insert, FilteredInsert):
        raise ValueError("a digital-filter start state goes into a fresh start: this leg resumes a checkpoint")
    return leg.insert.apply(state, saved, carrier_path=checkpoint_path,
                            carrier=dict(time_seconds=float(state.time_seconds)), names=names)


def column_fresh_start(leg: ColumnLeg, prepared: Any, *, names: Any) -> tuple[Any, Any]:
    """DDFI's and TDFI's fresh starts: the prepared dycore state for the leg's (the door bound its init)."""

    if not isinstance(leg.insert, StartInsert):
        raise ValueError("the filtered DFL state goes into the forecast leg's resume, not a fresh start")
    return leg.insert.apply_state(prepared.state, prepared.saved_diagnostics, names=names)


def column_dycore_config(config: Any) -> Any:
    """The column physics config's dycore settings as the plain v8.4.x dycore configuration.

    The column config is the column physics' contract (its dycore step takes held physics tendencies every step);
    the backward leg steps the dycore alone, as the MPAS suite route's backward leg does, so it takes the same
    configuration class with the column run's own dycore settings."""

    from dataclasses import fields as config_fields

    from .mpasphys.config_v842 import NativeMpasDycoreConfigV842

    values = {f.name: getattr(config, f.name) for f in config_fields(NativeMpasDycoreConfigV842)
              if f.init and hasattr(config, f.name)}
    return NativeMpasDycoreConfigV842(**values)




def column_analysis_start(init: Any):
    """The column route's analysis time: the init's config_start_time, else its first xtime (the route's rule)."""

    from datetime import datetime

    import netCDF4

    from .netcdf_lock import NETCDF

    with NETCDF, netCDF4.Dataset(str(init), "r") as dataset:
        text = str(getattr(dataset, "config_start_time", "")).strip()
        if not text and "xtime" in dataset.variables:
            text = str(netCDF4.chartostring(np.asarray(dataset.variables["xtime"][0]))).strip()
    if not text:
        raise ValueError(f"the digital filter's legs start at times relative to the analysis, and {init} names no "
                         "start (config_start_time or xtime)")
    return datetime.strptime(text, "%Y-%m-%d_%H:%M:%S")


def shifted_init(init: Path, target: Path, analysis: Any, offset_seconds: int) -> Path:
    """A copy of ``init`` whose start (config_start_time and xtime) is ``offset_seconds`` from the analysis.

    The column route reads its clock from the init; the forward filter leg of DDFI and TDFI starts at the backward
    result's valid time, as WRF's forward pass starts at dfi_bckstop (TDFI: its midpoint)."""

    import shutil
    from datetime import timedelta

    import netCDF4

    from .netcdf_lock import NETCDF

    when = (analysis + timedelta(seconds=int(offset_seconds))).strftime("%Y-%m-%d_%H:%M:%S")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    shutil.copyfile(init, partial)
    with NETCDF, netCDF4.Dataset(str(partial), "a") as dataset:
        if "config_start_time" in dataset.ncattrs():
            dataset.setncattr("config_start_time", when)
        if "xtime" in dataset.variables:
            xtime = dataset.variables["xtime"]
            width = int(xtime.shape[-1])
            dataset.set_auto_chartostring(False)
            row = np.zeros(width, dtype="S1")
            row[:len(when)] = np.frombuffer(when.encode(), dtype="S1")
            for index in range(int(xtime.shape[0])):
                xtime[index] = row
    os.replace(partial, target)
    return target


def column_refusal(arguments: Any, options: DfiOptions) -> str | None:
    """Why the column route's legs cannot run this request; None when they can."""

    named = [flag for flag, key in COLUMN_REFUSED if getattr(arguments, key, None) not in (None, False, (), "", "off")]
    if named:
        return (f"the hex digital filter on the column route (--physics-suite arwen_*) runs a plain forecast from "
                f"its --init; {', '.join(named)} is not run with it yet")
    legs = Path(str(Path(arguments.out).expanduser().absolute()) + COLUMN_LEGS_SUFFIX)
    if legs.exists():
        return (f"{legs} exists: the column route's digital-filter legs write there (beside --out); move it aside "
                "or give another --out")
    return None


def _leg_arguments(arguments: Any, out: Path, *, hours: float, checkpoint_hours: Any) -> Any:
    leg = copy(arguments)
    leg.out = out
    leg.scratch = None              # its own sibling scratch (<leg>.forecast-scratch)
    leg.hours = hours
    leg.checkpoint_hours = checkpoint_hours
    # The leg's frames: every checkpoint time and its end (the run's cadence need not divide a filter window).
    leg.history_every_minutes = (float(Fraction(str(checkpoint_hours)) * 60) if checkpoint_hours
                                 else float(hours) * 60.0)
    leg.history_from_minutes = 0.0
    leg.receipt = None
    leg.no_products = True
    leg.restart_from = None
    leg._door_argv_source = getattr(arguments, "_door_argv", None)
    leg._door_argv = None           # a leg is not the run `woof resume` continues
    fixed_step(leg)
    for key in ("dfi_opt", "dfi_namelist", *CONTROL_KEYS):
        setattr(leg, key, None)
    return leg


def _forecast_arguments(arguments: Any) -> Any:
    forecast = copy(arguments)
    for key in ("dfi_opt", "dfi_namelist", *CONTROL_KEYS):
        setattr(forecast, key, None)
    return forecast


#: The door options a leg's command line drops from the run's (argparse dests): the filter's own, and what the leg
#: names for itself.
LEG_DROPPED_DESTS = frozenset(("dfi_opt", "dfi_namelist", *CONTROL_KEYS, "out", "scratch", "receipt", "hours",
                               "checkpoint_hours", "restart_from", "init", "dt", "adaptive_timestep", "start_time",
                               "history_every_minutes", "history_from_minutes", "no_products"))


def _forecast_actions() -> dict[str, Any]:
    """``woof hex forecast``'s option strings and their argparse actions."""

    import argparse

    from .cli import build_parser

    parser = build_parser("forecast")
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices["forecast"]._option_string_actions)
    return dict(parser._option_string_actions)


def _resolve_option(name: str, actions: dict[str, Any]) -> Any:
    """The action an option token names, as argparse resolves it (exact, else an unambiguous abbreviation)."""

    if name in actions:
        return actions[name]
    found = {id(action): action for option, action in actions.items() if option.startswith(name)}
    return next(iter(found.values())) if len(found) == 1 else None


def leg_argv(argv: Any, leg: Any, actions: dict[str, Any] | None = None) -> list[str]:
    """A leg's door command line: the run's, without the options it names for itself (however the run spelled
    them, abbreviations included), then the leg's own."""

    if not argv:
        raise ValueError("the column route's digital-filter legs run as child processes of the door's command "
                         "line, and this run carries none")
    actions = _forecast_actions() if actions is None else actions
    out: list[str] = []
    tokens = list(argv)
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if token.startswith("--") and len(token) > 2:
            name = token.split("=", 1)[0]
            action = _resolve_option(name, actions)
            if action is not None and action.dest in LEG_DROPPED_DESTS:
                if "=" not in token and action.nargs != 0:
                    index += 1
                continue
        out.append(token)
    out += ["--out", str(leg.out), "--hours", repr(float(leg.hours)), "--no-products"]
    if getattr(leg, "history_every_minutes", None) is not None:
        out += ["--history-every-minutes", repr(float(leg.history_every_minutes))]
    if getattr(leg, "checkpoint_hours", None):
        out += ["--checkpoint-hours", str(leg.checkpoint_hours)]
    if getattr(leg, "init", None) is not None:
        out += ["--init", str(leg.init)]
    if getattr(leg, "dt", None) not in (None, "auto", "row"):
        out += ["--dt", str(leg.dt)]
    if getattr(leg, "adaptive_timestep", None) is not None:
        out += ["--adaptive-timestep", str(leg.adaptive_timestep)]
    if getattr(leg, "start_time", None) is not None:
        out += ["--start-time", str(leg.start_time)]
    return out


def run_leg_process(leg: Any, pieces: ColumnLeg) -> int:
    """One leg of the column route's filter in a child process of the door.

    THE BREAKAGE THIS PREVENTS: the column route binds its mesh by rebinding its driver's module constants once per
    process (woof.hex.drivers.mpas_mesh_binding), so a second run in one process is refused ("the fingerprint did
    not move").  Each leg is therefore its own ``woof hex forecast`` process, handed its pieces through
    ``COLUMN_LEG_ENV``; the forecast after the legs is the door's own run."""

    import subprocess
    import sys

    argv = leg_argv(getattr(leg, "_door_argv_source", None), leg)
    carrier = Path(str(Path(leg.out)) + ".leg.pkl")
    carrier.parent.mkdir(parents=True, exist_ok=True)
    with carrier.open("wb") as stream:
        pickle.dump(pieces, stream, protocol=pickle.HIGHEST_PROTOCOL)
    env = dict(os.environ, **{COLUMN_LEG_ENV: str(carrier)})
    print(f"digital-filter leg: {' '.join(argv)}", flush=True)
    return int(subprocess.run([sys.executable, "-m", "woof.hex.cli", *argv], env=env, check=False).returncode)


def run_column_dfi(arguments: Any, run: Callable[[Any], int],
                   run_leg: Callable[[Any, ColumnLeg], int] = run_leg_process) -> int:
    """``woof hex forecast --physics-suite arwen_* --dfi-opt N``: the selector's legs on the column route."""

    init = getattr(arguments, "init", None)
    namelist = getattr(arguments, "dfi_namelist", None)
    if namelist is not None:
        flags = [key for key in ("dfi_opt", *CONTROL_KEYS) if getattr(arguments, key, None) is not None]
        if flags:
            raise ValueError(f"--dfi-namelist names the filter's controls; drop "
                             f"{', '.join('--' + key.replace('_', '-') for key in flags)} (one source, not two)")
        options = options_from_namelist(Path(namelist), analysis=None if init is None else column_analysis_start(init))
    else:
        options = DfiOptions.from_arguments(arguments)
    if options is None:
        return run(_forecast_arguments(arguments))
    if getattr(arguments, "preflight", False):
        # A preflight reads the start and prices the card; the legs read the same start.
        return run(_forecast_arguments(arguments))
    from .adaptive_dt import refusal as adaptive_refusal

    # The forecast runs last on this route: what it would refuse is refused before the legs take the card.
    refusal = door_refusal(arguments, options) or adaptive_refusal(arguments) or column_refusal(arguments, options)
    if refusal is not None:
        raise ValueError(refusal)
    hours = getattr(arguments, "hours", None)
    # The route resolves its step from the mesh row; the legs check the whole-step rules against it (bind).
    validate(options, dt=None, run_seconds=None if hours is None else Fraction(str(hours)) * 3600)
    legs = Path(str(Path(arguments.out).expanduser().absolute()) + COLUMN_LEGS_SUFFIX)
    legs.mkdir(parents=True)
    if options.dfi_opt == 1:
        return _run_column_dfl(arguments, run, run_leg, options, legs)
    return _run_column_backward_forward(arguments, run, run_leg, options, legs)


def _column_receipt(arguments: Any, receipt: dict[str, Any]) -> None:
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2, default=str) + "\n")


COLUMN_DIFFERENCES = [
    "the column route holds its land state inside the column physics: WRF's surface reset (snow, canopy water, "
    "skin, soil) is not applied; DFL's land continues from the window midpoint, DDFI's and TDFI's is the analysis's",
    "WRF's hydrostatic rebalance after the reset is the dycore's diagnostic rebuild (MPAS's equation of state)",
    "filtered variables are hex's prognostics (rho_zz, rho_zz*theta_m, rho_zz*u, rho_zz*w, scalars), not WRF's "
    "(u, v, w, theta, ph, mu, moisture)",
]


def _run_column_dfl(arguments: Any, run: Callable[[Any], int], run_leg: Callable[[Any, ColumnLeg], int],
                    options: DfiOptions, legs: Path) -> int:
    passes, forecast_start = schedule(options)
    leg = _leg_arguments(arguments, legs / FILTER_LEG, hours=options.dfi_fwdstop_seconds / 3600.0,
                         checkpoint_hours=repr(forecast_start / 3600.0))
    print(f"digital-filter initialization (column route): dfi_opt = 1 (DFL), filter {options.dfi_nfilter}, cutoff "
          f"{options.dfi_cutoff_seconds} s: forward 0 s to {options.dfi_fwdstop_seconds} s in {leg.out}", flush=True)
    rc = run_leg(leg, ColumnLeg(filter=DflFilter(options, leg.out)))
    if rc:
        return rc
    carriers = sorted(Path(leg.out).glob("checkpoint.*.pkl"))
    filtered = Path(leg.out) / FILTERED_NAME
    if len(carriers) != 1 or not filtered.is_file():
        raise RuntimeError(f"the DFL filter leg left {len(carriers)} checkpoints and "
                           f"{'a' if filtered.is_file() else 'no'} filtered state in {leg.out}")
    with filtered.open("rb") as stream:
        payload = pickle.load(stream)
    payload["checkpoint"] = dict(path=str(carriers[0].resolve()), sha256=_sha256(carriers[0]))
    _write(filtered, payload)
    forecast = _forecast_arguments(arguments)
    forecast.restart_from = carriers[0]
    print(f"digital-filter initialization: the forecast starts from the filtered state at +{forecast_start} s",
          flush=True)
    with column_leg_scope(ColumnLeg(insert=FilteredInsert(filtered))):
        rc = run(forecast)
    _column_receipt(arguments, dict(
        schema="woof-hex-dfi-initialization/v1", route="column", options=options.receipt(), passes=passes,
        forecast_start_seconds=forecast_start, legs=str(legs), filter_leg=str(leg.out),
        checkpoint=payload["checkpoint"], filter=payload["filter"], forecast_rc=rc,
        differences_from_wrf=["every other land, physics, stochastic and coupled-component field continues from "
                              "the unfiltered integration at the midpoint (the route's checkpoint carries it)",
                              *COLUMN_DIFFERENCES]))
    return rc


def _run_column_backward_forward(arguments: Any, run: Callable[[Any], int],
                                 run_leg: Callable[[Any, ColumnLeg], int], options: DfiOptions, legs: Path) -> int:
    passes, forecast_start = schedule(options)
    if [p["backward"] for p in passes] != [True, False]:
        raise RuntimeError(f"dfi_opt = {options.dfi_opt} has the passes {passes}; hex runs one backward and one "
                           "forward pass")
    backward, forward = passes
    name = SELECTOR_NAMES[options.dfi_opt]
    init_path = Path(arguments.init).resolve()
    init = dict(path=str(init_path), sha256=_sha256(init_path))
    analysis = column_analysis_start(init_path)

    # 1. Backward: the dycore alone, from the analysis; no frames.
    leg = _leg_arguments(arguments, legs / BACKWARD_LEG, hours=-options.dfi_bckstop_seconds / 3600.0,
                         checkpoint_hours=None)
    back = BackwardLeg(options, leg.out, valid_seconds=forward["start"] if options.dfi_opt == 3 else None)
    print(f"digital-filter initialization (column route): dfi_opt = {options.dfi_opt} ({name}), filter "
          f"{options.dfi_nfilter}, cutoff {options.dfi_cutoff_seconds} s: backward 0 s to "
          f"{options.dfi_bckstop_seconds} s (dycore only{', filtered' if options.dfi_opt == 3 else ''}) in "
          f"{leg.out}", flush=True)
    rc = run_leg(leg, ColumnLeg(backward=back))
    if rc:
        return rc
    started = Path(leg.out) / BACKWARD_NAME
    if not started.is_file():
        raise RuntimeError(f"the {name} backward leg left no state in {leg.out}")
    _bind_init(started, init)
    with started.open("rb") as stream:
        saturated = pickle.load(stream).get("saturated")

    # 2. Forward with physics over the filter window, from an init copy whose start is the backward result's time.
    filter_leg = _leg_arguments(arguments, legs / FILTER_LEG, hours=(forward["stop"] - forward["start"]) / 3600.0,
                                checkpoint_hours=None)
    filter_leg.init = shifted_init(init_path, legs / f"init.start{forward['start']:+d}s.nc", analysis,
                                   forward["start"])
    filter_leg.start_time = None
    filt = DflFilter(options, filter_leg.out, window_seconds=forward["stop"] - forward["start"],
                     valid_seconds=forecast_start, saturated=saturated)
    print(f"digital-filter initialization: forward {forward['start']} s to {forward['stop']} s (filtered) in "
          f"{filter_leg.out}", flush=True)
    rc = run_leg(filter_leg, ColumnLeg(filter=filt, insert=StartInsert(started, init=init,
                                                                       offset_seconds=forward["start"])))
    if rc:
        return rc
    filtered = Path(filter_leg.out) / FILTERED_NAME
    if not filtered.is_file():
        raise RuntimeError(f"the {name} filter leg left no filtered state in {filter_leg.out}")
    _bind_init(filtered, init)
    with filtered.open("rb") as stream:
        payload = pickle.load(stream)

    # 3. The forecast from the analysis, with the filtered state.
    forecast = _forecast_arguments(arguments)
    print(f"digital-filter initialization: the forecast starts from the filtered state at +{forecast_start} s",
          flush=True)
    with column_leg_scope(ColumnLeg(insert=StartInsert(filtered, init=init, offset_seconds=forecast_start))):
        rc = run(forecast)
    backward_receipt = Path(leg.out) / "dfi-backward-receipt.json"
    _column_receipt(arguments, dict(
        schema="woof-hex-dfi-initialization/v1", route="column", options=options.receipt(), passes=passes,
        forecast_start_seconds=forecast_start, analysis=analysis.strftime("%Y-%m-%d_%H:%M:%S"),
        window_centre_seconds=str(Fraction(forward["start"] + forward["stop"], 2)), legs=str(legs),
        backward_leg=str(leg.out), filter_leg=str(filter_leg.out), init=init,
        backward=(json.loads(backward_receipt.read_text()) if backward_receipt.is_file() else None),
        filter=payload["filter"], forecast_rc=rc,
        differences_from_wrf=[
            "the backward pass integrates the reversed state forward (velocities and Coriolis reversed) with the "
            "dycore's mixing and damping layers off, as WRF's dfi_bck_init; the column route's other dycore "
            "attachments (w damping, obstacles, chemistry transport) are not built for it",
            "the backward pass transports every scalar with the dycore's own transport (WRF moves water vapour "
            "with moist_adv_dfi_opt)",
            "the forecast starts fresh from the analysis; every land and physics field is the analysis's (WRF "
            "carries them from the end of its forward pass)",
            *COLUMN_DIFFERENCES]))
    return rc
