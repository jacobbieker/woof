"""WRF-Solar's MAD-WRF hydrometeor tracers (``madwrf_opt = 2``) on the MPAS suite route (``&madwrf``).

A WOOF-only option: MPAS-A v8.4.2 has no MAD-WRF.  WRF's ``madwrf_opt = 2``
(WRF v4.7.1, woof.core.madwrf) is three passive tracers, ``tr_qc``,
``tr_qi`` and ``tr_qs``, that real.exe sets equal to the analysis' cloud
water, cloud ice and snow (module_initialize_real.F:4868-4873,
``Init_madwrf_tracers``) and that the model then advects; while the
simulation is younger than ``madwrf_dt_nudge`` minutes, every step relaxes
qc, qi and qs toward them before the microphysics
(solve_em.F:3641-3656, ``Cloud_tracer_nudge``:
``q = q + (tr - q) * dt / madwrf_dt_relax``).  The analysis' clouds are kept
in the first hour while the model spins up its own.

On this route:

* the three tracers are rows appended after the Registry's scalars in the
  dycore's ``state.scalars`` (as the suite route's chemistry rows are), so
  they ride MPAS's own scalar transport, the operator that moves qc, qi and
  qs; the MPAS physics never sees them (its exchanges take the Registry rows
  only) and their physics source is zero;
* after the physics initialization they are set to the forecast's starting
  qc, qi and qs (``Init_madwrf_tracers``);
* each step, after transport and before the microphysics (in the
  post-transport preparation, where WRF's call sits between the RK loop and
  ``moist_physics_prep``), the WRF route's own nudge kernel
  (``woof.core.madwrf.cloud_tracer_nudge_device``, kernels/madwrf.cu, FP32 in
  WRF's operation order, no FMA, no flush to zero) relaxes the Registry's
  qc, qi and qs rows toward them while ``minutesSinceSimulationStart <
  madwrf_dt_nudge`` at the step's start;
* with ``config_tracer_pblmix = 1`` (WRF's default), right after each PBL call
  the WRF route's own tracer ``diff4d`` (``woof.core.tracer_pblmix``,
  kernels/tracer_pblmix.cu: WRF's module_pbl_driver.F ``diff4d``/``diff``/
  ``invert``, byte-identical in WRF 4.6.1 and 4.8.1, where
  module_pbl_driver.F:2305-2313 calls it with ``SCALAR=tracer``) mixes the
  tracer rows with the PBL's exchange coefficient for heat (MPAS's ``kzh``,
  the scheme's EXCH_H), the PBL's layer depths ``dz_p`` (WRF's dz8w), the
  density the PBL reads (``rho_p``) and the PBL's step ``dt_pbl`` (WRF's
  dtbl).  The rates are held between PBL calls like the PBL's own
  ``rq*blten``, and every step they enter the tracer rows' physics scalar
  sources exactly as MPAS couples a PBL moisture rate
  (mpas_atmphys_todynamics.F, ``rate * rho_zz`` on the owned cells);
* each history frame carries ``tr_qc``, ``tr_qi`` and ``tr_qs``;
* this route's own checkpoint (``--checkpoint-hours``, ``--restart-from``) carries them: the tracer rows ride
  in the sealed scalar block, and the carrier's ``madwrf`` entry holds the options, the nudge clock (seconds
  since the simulation start at the seal, WRF's restart ``xtime``), the held PBL rates and the step counts.
  A resume continues the straight run word for word (it does not set the tracers again: real.exe's
  ``Init_madwrf_tracers`` runs once).  A resume that drops, adds or changes ``&madwrf`` is refused by name,
  as is one whose nudge clock differs from the checkpoint's.

What the hydrometeors start from is the init's: ``woof hex init`` starts
from the first guess's own QC/QI/QS (``--first-guess-hydrometeors``, on by
default) when the first guess carries them (HRRR, RRFS, wrfout); from a
first guess without them (GFS, ERA5, IFS as their rows stand) every
hydrometeor and tracer starts at zero, exactly as WRF's real.exe gives from
the same input.

``&madwrf`` options (off by default; a run without the group is
byte-identical to one before it existed):

``config_madwrf_opt``
    0 (default) or 2.  1 (MAD-WRF's passive microphysics, ``mp_physics =
    96``) is refused by name: the suite route's microphysics are MPAS's.
``config_madwrf_dt_relax``
    seconds, default 60 (WRF's ``madwrf_dt_relax``), positive.
``config_madwrf_dt_nudge``
    minutes, default 60 (WRF's ``madwrf_dt_nudge``), nonnegative.
``config_madwrf_cldinit``
    0 (default).  1 is refused by name: WRF's cloud initialization is a
    real.exe step reading metgrid's CLDMASK/BRTEMP/CLDTOPZ/CLDBASEZ, which no
    hex init door carries.
``config_tracer_pblmix``
    WRF's ``tracer_pblmix``, default 1 as in WRF: the tracers are mixed after
    each PBL call (above).  It needs a PBL scheme (``config_pbl_scheme =
    'off'`` is refused by name, as the WRF route refuses tracer_pblmix = 1
    without an EXCH_H producer).  0 is WRF's ``tracer_pblmix = 0`` (tracers
    advected only).

On a limited-area mesh (``config_apply_lbcs``) the tracer rows take WRF's
own rule for a tracer without boundary data.  WRF's real.exe writes no
tracer boundary (main/real_em.F has none), and under ``specified``
boundaries every tracer takes ``flow_dep_bdy`` right after each RK
scalar update, unconditionally (WRF 4.8.1 dyn_em/solve_em.F:2884-2938,
the build without WRF-Chem; ``relax_bdy_scalar``/``spec_bdy_scalar`` run
only on a nest, :2845-2876): at a specified-zone point, outflow through
the outer face copies the first point inside the specified zone, inflow (a
zero flux included) sets 0 (share/module_bc.F:2335-2456).  On the mesh that
is the ``--undriven-species-boundary wrf-flow-dependent`` rule
(woof.hex.undriven_species_boundary): MPAS's specified rings 6-7, inner cell
``nearestRelaxationCell``, the sign of the stage's net outward ``ruAvg``,
applied after each RK stage's ``bdy_adjust_scalars``.  It is bound whatever
``--undriven-species-boundary`` says, since the tracer rows have no boundary
data at all; the relaxation rings take nothing (WRF relaxes no tracer on an
outer domain).  WRF's nudge skips the specified zone (solve_em.F:3797-3818:
``sz = spec_zone`` under specified boundaries narrows the tile the nudge
loops over), so on a limited-area mesh the nudge leaves qc, qi and qs of the
specified rings 6-7 as the boundary set them; it does reach the relaxation
rings, as WRF's does.  After each step's transport the tracer rows take
MPAS's own post-transport clamp (negative words to 0, as native MPAS clamps
every scalar it transports; :meth:`SuiteMadwrf.clamp`): without it the
undershoot next to the boundary left them negative in rings 3-7, where WRF's
positive-definite tracer advection keeps them nonnegative.  A fork-dycore suite row on a limited-area mesh is
refused by name (its driver does not stage the mass flux the rule reads).
A global mesh builds none of this and runs word for word as before.

Refused by name: microphysics without qc, qi and qs (off, Kessler); several cards, a moving region
and a native MPAS restart file (they carry the Registry scalars only); chemistry
(which appends its own rows); LES or ``config_mix_scalars`` (the dissipation
module mixes the Registry scalars only); SPPT/SKEB, IAU, analysis or
observation nudging and an applying --nn seat (they add into the scalar
sources by the Registry rows); active local time stepping (its class
executor carries the Registry scalars only); a backend without a GPU device
(host, cpu): the nudge and the mixing are the WRF route's device kernels
(kernels/madwrf.cu, kernels/tracer_pblmix.cu), which run on a CUDA card and,
through woof's Metal translator, on an Apple GPU.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

GROUP = "madwrf"
#: The checkpoint carrier's ``madwrf`` entry (SuiteMadwrf.restart_state).
RESTART_SCHEMA = "woof.hex.madwrf-suite-carrier/v1"

#: option -> (WRF name, default)
OPTIONS: dict[str, tuple[str, Any]] = {
    "config_madwrf_opt": ("madwrf_opt", 0),
    "config_madwrf_dt_relax": ("madwrf_dt_relax", 60.0),
    "config_madwrf_dt_nudge": ("madwrf_dt_nudge", 60.0),
    "config_madwrf_cldinit": ("madwrf_cldinit", 0),
    "config_tracer_pblmix": ("tracer_pblmix", 1),
}

#: WRF Registry.EM tracer package (woof.core.passive_tracer_contract.MAD_TRACER_NAMES) and the waters they track.
TRACER_PAIRS = (("qc", "tr_qc"), ("qi", "tr_qi"), ("qs", "tr_qs"))
TRACER_NAMES = tuple(tracer for _, tracer in TRACER_PAIRS)

#: Every spelling of a MAD-WRF key; outside &madwrf each is refused with a pointer to the group.
FOREIGN_KEYS = ("madwrf_opt", "madwrf_cldinit", "madwrf_dt_relax", "madwrf_dt_nudge", "tracer_pblmix",
                "config_madwrf_opt", "config_madwrf_cldinit", "config_madwrf_dt_relax",
                "config_madwrf_dt_nudge", "config_tracer_pblmix")


@dataclass(frozen=True)
class MadwrfOptions:
    madwrf_opt: int = 2
    dt_relax: float = 60.0
    dt_nudge: float = 60.0
    tracer_pblmix: int = 1

    def receipt(self) -> dict[str, Any]:
        return {"madwrf_opt": self.madwrf_opt, "madwrf_dt_relax": self.dt_relax,
                "madwrf_dt_nudge": self.dt_nudge, "madwrf_cldinit": 0, "tracer_pblmix": self.tracer_pblmix,
                "tracers": list(TRACER_NAMES)}


def _integer(name, value, allowed):
    if type(value) is not int or value not in allowed:
        raise ValueError(f"&{GROUP} {name} must be one of {sorted(allowed)}, not {value!r}")
    return value


def _real(name, value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"&{GROUP} {name} must be a finite real, not {value!r}")
    return float(value)


def resolve(groups: Mapping[str, Mapping[str, Any]]) -> MadwrfOptions | None:
    """``&madwrf`` (None when absent or config_madwrf_opt = 0); MAD-WRF keys elsewhere are refused by name."""
    for group, values in groups.items():
        if group == GROUP:
            continue
        for key in values:
            if str(key).casefold() in FOREIGN_KEYS:
                raise ValueError(f"&{group} {key}: MAD-WRF on the MPAS suite route is WOOF's &{GROUP} group "
                                 f"(config_madwrf_opt, config_madwrf_dt_relax, config_madwrf_dt_nudge, "
                                 f"config_madwrf_cldinit, config_tracer_pblmix)")
    supplied = {str(k).casefold(): v for k, v in groups.get(GROUP, {}).items()}
    unknown = sorted(set(supplied) - set(OPTIONS))
    if unknown:
        raise ValueError(f"&{GROUP} has no option {unknown[0]!r}; its options are " + ", ".join(OPTIONS))
    values = {key: supplied.get(key, default) for key, (_, default) in OPTIONS.items()}
    opt = _integer("config_madwrf_opt", values["config_madwrf_opt"], {0, 1, 2})
    cldinit = _integer("config_madwrf_cldinit", values["config_madwrf_cldinit"], {0, 1})
    pblmix = _integer("config_tracer_pblmix", values["config_tracer_pblmix"], {0, 1})
    relax = _real("config_madwrf_dt_relax", values["config_madwrf_dt_relax"])
    nudge = _real("config_madwrf_dt_nudge", values["config_madwrf_dt_nudge"])
    if cldinit:
        raise ValueError(f"&{GROUP} config_madwrf_cldinit = 1: WRF's MAD-WRF cloud initialization is a real.exe "
                         "step that reads metgrid's CLDMASK/BRTEMP/CLDTOPZ/CLDBASEZ, which no hex init door "
                         "carries; run it on a WRF domain (woof/core/madwrf.py)")
    if opt == 1:
        raise ValueError(f"&{GROUP} config_madwrf_opt = 1 needs MAD-WRF's passive microphysics (WRF mp_physics = "
                         "96, share/module_check_a_mundo.F:375-378); the suite route's microphysics are MPAS's. "
                         "config_madwrf_opt = 2 (the hydrometeor tracers and their nudge) runs on any MPAS "
                         "microphysics with qc, qi and qs")
    if opt == 0:
        return None
    if relax <= 0.0:
        raise ValueError(f"&{GROUP} config_madwrf_dt_relax must be positive seconds, not {relax!r}")
    if nudge < 0.0:
        raise ValueError(f"&{GROUP} config_madwrf_dt_nudge must be nonnegative minutes, not {nudge!r}")
    return MadwrfOptions(madwrf_opt=opt, dt_relax=relax, dt_nudge=nudge, tracer_pblmix=pblmix)


def check(config: Any) -> None:
    """Refuse microphysics that carry no cloud ice or snow (the tracers would track nothing), and tracer
    PBL mixing without a PBL (no exchange coefficient to mix with)."""
    scheme = config.selectors.get("microphysics")
    if scheme in (None, "off", "mp_kessler"):
        raise ValueError(f"&{GROUP} config_madwrf_opt = 2 nudges qc, qi and qs: it needs a microphysics scheme "
                         f"that carries all three (config_microp_scheme = {scheme!r} does not)")
    pbl = config.selectors.get("pbl")
    if config.madwrf.tracer_pblmix and pbl not in (None, "off") and config.selectors.get("surface_layer") in (None, "off"):
        # The driver runs the PBL slot only beside a surface layer (driver_v842 begin_step), so the mixing would
        # never run.
        raise ValueError(f"&{GROUP} config_tracer_pblmix = 1 mixes the tracers after each PBL call, and without a "
                         "surface layer the suite route calls no PBL; set config_tracer_pblmix = 0")
    if config.madwrf.tracer_pblmix and pbl in (None, "off"):
        raise ValueError(f"&{GROUP} config_tracer_pblmix = 1 mixes the tracers with the PBL scheme's exchange "
                         f"coefficient (WRF's EXCH_H, MPAS's kzh), and config_pbl_scheme = {pbl!r} has none; "
                         "set config_tracer_pblmix = 0 (tracers advected only)")


def array_device(xp) -> str:
    """The backend that holds the dycore's arrays: ``numpy``, or the process's GPU backend."""
    from woof import backend
    return "numpy" if getattr(xp, "__name__", None) == "numpy" else backend.active()


def admission_refusal(*, splits, moving, physics_map, cycles, native_restart, limited_area, chemistry,
                      les, device, fork_dycore=False) -> str | None:
    """Why this run cannot carry the tracer rows, or None.  ``moving`` is the run's moving or checkpoint route:
    a checkpoint route on the run's own mesh (``fixed_mesh``) carries them; a moving region does not."""
    if splits or physics_map is not None or (moving is not None and not getattr(moving, 'fixed_mesh', False)):
        return ("it runs on one card without a moving region: the rank partition and the moving remap carry the "
                "Registry scalars only")
    if moving is not None and getattr(moving, 'native_restart', False):
        native_restart = True
    if native_restart:
        return "it cannot restart from a native restart file, which holds no tracer rows"
    if cycles:
        return "an analysis cycle's update of the scalars knows no tracer rows"
    if limited_area and fork_dycore:
        return ("on a limited-area mesh the tracer rows take WRF's flow-dependent specified zone, which reads the "
                "mass flux the MPAS-A v8.4.2 regional dycore stages; this suite row's fork dycore does not stage it")
    if chemistry:
        return "chemistry appends its own rows after the Registry scalars; the two are not composed"
    if les:
        return "the LES / config_mix_scalars dissipation module mixes the Registry scalars only"
    if device not in ("cuda", "hip", "hip-nvidia", "mlx"):
        return ("the nudge is the WRF route's GPU kernel (kernels/madwrf.cu), graded on CUDA and Metal; this run's "
                f"arrays are on {device}")
    return None


def resume_refusal(sealed, live) -> str | None:
    """Why a checkpoint written with &madwrf receipt ``sealed`` cannot resume under ``live`` (either None when the
    run has no &madwrf), naming what differs; None when they agree."""
    if sealed == live:
        return None
    if live is None:
        return (f"this checkpoint carries MAD-WRF tracer rows (&{GROUP} config_madwrf_opt = "
                f"{sealed.get('madwrf_opt')}): resume it with the &{GROUP} it was written with")
    if sealed is None:
        return (f"&{GROUP}: this checkpoint carries no MAD-WRF tracer rows; resume it without &{GROUP} "
                "(or start the MAD-WRF run from its init)")
    for key in sorted(set(sealed) | set(live)):
        if sealed.get(key) != live.get(key):
            name = next((option for option, (wrf, _) in OPTIONS.items() if wrf == key), key)
            return (f"&{GROUP}: the checkpoint was written with {name} = {sealed.get(key)!r} and this resume sets "
                    f"{live.get(key)!r}; resume with the checkpoint's &{GROUP}")
    return None


class SuiteMadwrf:
    """Owner of the appended tracer rows: the chemistry rows' surface (n_registry, registry_view, pad_sources)."""

    def __init__(self, options: MadwrfOptions, *, registry_names, ncells):
        names = tuple(registry_names)
        missing = [water for water, _ in TRACER_PAIRS if water not in names]
        if missing:
            raise ValueError(f"&{GROUP} config_madwrf_opt = 2 nudges qc, qi and qs: the run's scalars carry no "
                             + ", ".join(missing))
        overlap = set(TRACER_NAMES) & set(names)
        if overlap:
            raise ValueError(f"MAD-WRF tracers overlap the MPAS suite scalars: {sorted(overlap)}")
        self.options = options
        self.registry_names = names
        self.n_registry = len(names)
        self.names = TRACER_NAMES
        self.ncells = int(ncells)
        self.water_rows = tuple(names.index(water) for water, _ in TRACER_PAIRS)
        self.tracer_rows = tuple(self.n_registry + i for i in range(len(TRACER_NAMES)))
        self.nudged_steps = 0
        #: config_tracer_pblmix = 1: the last PBL call's raw diff4d rates (tracer, level, owned cell), held
        #: between PBL calls as the PBL's rq*blten are; None before the first call.
        self.pbl_rates = None
        self.mixed_steps = 0
        self._mix_state = None
        #: Seconds since the simulation start minus the physics clock: 0 on a straight run; on a resume, the
        #: checkpoint's offset less the physics clock's own (which restarts at 0 unless the resume continues it).
        self.clock_offset = 0.0
        #: The checkpoint's ``madwrf`` entry on a resume (:meth:`restore`), or None.
        self.restart = None
        #: A limited-area mesh's specified cells (bdyMaskCell > nRelaxZone) on the card, which the nudge skips as
        #: WRF's does; None on a global mesh (:meth:`attach_limited_area`).
        self.spec_cells = None
        self.boundary = None
        self.clamped_steps = 0

    # ------------------------------------------------------------------ before the dycore exists
    def extend_state(self, state):
        """Append the tracer rows (zero; :meth:`initialize` sets them once the physics has initialized).  A
        checkpoint's state already holds them."""
        if self.restart is not None and state.scalars.shape[0] == self.n_registry + len(self.names):
            return state
        if state.scalars.shape[0] != self.n_registry:
            raise ValueError('the start state scalar block differs from the MPAS Registry declaration')
        extra = np.zeros((len(self.names),) + tuple(state.scalars.shape[1:]), dtype=state.scalars.dtype)
        state.scalars = np.ascontiguousarray(np.concatenate([state.scalars, extra], axis=0))
        return state

    # ------------------------------------------------------------------ the chemistry rows' surface
    def registry_view(self, atmosphere):
        """The atmosphere with the Registry's scalar rows only (what the MPAS physics preparation reads)."""
        from dataclasses import replace
        return replace(atmosphere, state=replace(atmosphere.state,
                                                 scalars=atmosphere.state.scalars[:self.n_registry]))

    def pad_sources(self, cp, scalars):
        """Physics scalar sources with zero rows for the tracers (their PBL rates, if any, are
        :meth:`add_pbl_sources`'s)."""
        extra = cp.zeros((len(self.names),) + tuple(scalars.shape[1:]), dtype=scalars.dtype)
        return cp.ascontiguousarray(cp.concatenate([scalars, extra], axis=0))

    # ------------------------------------------------------------------ module_pbl_driver.F:2305-2313 (tracer_pblmix)
    def after_pbl(self, pools, *, dt):
        """WRF's post-PBL tracer diff4d, right after the PBL slot, on the words the PBL read and wrote.

        ``pools`` is the physics session: its device pool views hold the prepared ``dz_p`` and ``rho_p``
        (kme storage; the PBL reads levels 1..nVertLevels) and ``diag_physics.kzh``, which the PBL glue
        has just written from its EXCH_H (mpas_atmphys_driver_pbl.F).  The tracer rows are read from the
        dycore's scalars, which have not moved since the step began (WRF mixes the tracer it hands the
        PBL).  The solve is the WRF route's (woof.core.tracer_pblmix.tracer_pblmix_rates) on the owned
        cells as ``(level, 1, cell)`` columns.
        """
        if not self.options.tracer_pblmix:
            return None
        import cupy as cp
        from types import SimpleNamespace
        from woof.core.tracer_pblmix import tracer_pblmix_rates
        views = pools.device_pools
        kzh = views.field('diag_physics', 'kzh')
        nz, ncs = int(kzh.shape[0]), int(kzh.shape[-1])
        columns = lambda a: cp.ascontiguousarray(a[:nz].reshape(nz, 1, ncs), dtype=cp.float32)
        dz = columns(views.prepared('dz_p'))
        rho = columns(views.prepared('rho_p'))
        exch_h = columns(kzh)
        scalars = self.scalars()
        if self._mix_state is None or self._mix_state.shape != (nz, 1, ncs):
            scratch = {}

            def held(shape, slot):
                # The WRF route's state.scratch contract: one array per slot, allocated once.
                if slot not in scratch:
                    scratch[slot] = cp.zeros(shape, cp.float32)
                return scratch[slot]
            self._mix_state = SimpleNamespace(
                shape=(nz, 1, ncs), scratch=held,
                **{name: cp.empty((nz, 1, ncs), cp.float32) for name in self.names})
        state = self._mix_state
        for name, row in zip(self.names, self.tracer_rows):
            getattr(state, name)[...] = scalars[row][:nz, :ncs].reshape(nz, 1, ncs)
        rates = tracer_pblmix_rates(state, dz, rho, exch_h, float(dt))
        self.pbl_rates = cp.stack([rates[name].reshape(nz, ncs) for name in self.names])
        self.mixed_steps += 1
        return self.pbl_rates

    def add_pbl_sources(self, sources, *, mass):
        """The held PBL rates into the tracer rows of the stage's scalar sources, as MPAS couples a PBL
        moisture rate (mpas_atmphys_todynamics.F; mpas_rk_cells_v842_f32: ``0 + rate * mass`` on the owned
        cells, mass = rho_zz at time level 2).  Before the first PBL call there is nothing to add."""
        if self.pbl_rates is None:
            return sources
        import cupy as cp
        ncs = self.pbl_rates.shape[-1]
        nz = self.pbl_rates.shape[1]
        for i, row in enumerate(self.tracer_rows):
            sources[row][:nz, :ncs] = cp.multiply(self.pbl_rates[i], mass[:nz, :ncs]) + cp.float32(0.0)
        return sources

    def bind(self, scalars):
        """``scalars()`` returns the dycore's live scalar block (the rows the PBL mixing reads)."""
        self.scalars = scalars

    # ------------------------------------------------------------------ the limited-area specified zone
    def boundary_rules(self):
        """WRF's ``flow_dep_bdy`` (inflow 0) for each tracer row (woof.hex.undriven_species_boundary)."""
        from ..undriven_species_boundary import SpeciesRule, ZERO_INFLOW
        return tuple(SpeciesRule(row, name, ZERO_INFLOW, 0.0) for name, row in zip(self.names, self.tracer_rows))

    def attach_limited_area(self, dycore) -> dict[str, Any]:
        """Bind WRF's flow-dependent specified zone to the tracer rows on the route's one-card regional runtime and
        take the specified cells the nudge skips; the receipt's ``boundary`` entry."""
        from ..undriven_species_boundary import attach_rows_v842
        label = f"&{GROUP} tracer rows"
        receipt = attach_rows_v842(dycore, label, self.boundary_rules())
        rule = dycore.regional_v841.undriven_species_boundary
        self.boundary = (rule, label)
        self.spec_cells = rule.geometry["spec"]
        return receipt

    def clamp(self, scalars):
        """MPAS's post-transport clamp (mpas_atm_time_integration.F:2781-2802, ``WHERE (scalars < 0) = 0`` over
        every transported species) on the tracer rows, on a limited-area mesh only.

        The suite route hands the clamp the Registry rows; native MPAS would clamp an appended scalar too.  Near a
        limited-area boundary the transport undershoots (the specified rings' values jump between the inner copy
        and the zero inflow), and without the clamp the tracer rows went negative in rings 3-7 (to -8e-5 kg/kg on
        a 1 h 5 km run) where qc/qi/qs are clamped.  WRF's positive-definite tracer advection keeps them
        nonnegative there.  A global mesh is left as before (no clamp, word for word)."""
        if self.spec_cells is None:
            return
        import cupy as cp
        rows = scalars[self.tracer_rows[0]:self.tracer_rows[-1] + 1]
        # ``< 0`` is false for -0.0 and NaN, which native's WHERE keeps as well.
        scalars[self.tracer_rows[0]:self.tracer_rows[-1] + 1] = cp.where(rows < 0, cp.float32(0.0), rows)
        self.clamped_steps += 1

    # ------------------------------------------------------------------ module_initialize_real.F:4868-4873
    def initialize(self, scalars):
        """Init_madwrf_tracers: tr_qc/tr_qi/tr_qs = qc/qi/qs of the state the forecast starts from."""
        for water, tracer in zip(self.water_rows, self.tracer_rows):
            scalars[tracer][...] = scalars[water]

    # ------------------------------------------------------------------ solve_em.F:3641-3656
    def nudge(self, scalars, *, dt, seconds_since_start):
        """Cloud_tracer_nudge on the Registry's qc/qi/qs rows; True when the step was inside the window.

        On a limited-area mesh the specified cells keep their words: WRF's nudge loops over the tile narrowed by
        ``sz = spec_zone`` (solve_em.F:3797-3818), and the kernel is pointwise, so holding those cells' words
        across the launch is the same as skipping them."""
        from woof.core.madwrf import cloud_tracer_nudge_device, minutes_since_start
        spec = self.spec_cells
        held = None
        if spec is not None and int(spec.size):
            held = [scalars[row][:, spec].copy() for row in self.water_rows]
        applied = cloud_tracer_nudge_device(
            *(scalars[row] for row in self.water_rows), *(scalars[row] for row in self.tracer_rows),
            dt, self.options.dt_relax, self.options.dt_nudge,
            minutes_since_start(seconds_since_start + self.clock_offset))
        if held is not None and applied:
            for row, words in zip(self.water_rows, held):
                scalars[row][:, spec] = words
        self.nudged_steps += int(bool(applied))
        return applied

    # ------------------------------------------------------------------ output
    def history_fields(self, scalars):
        """name -> (array, dims, units) on the host, for one history frame."""
        import cupy as cp
        return {name: (np.ascontiguousarray(cp.asnumpy(scalars[row][:, :self.ncells])),
                       ('nVertLevels', 'nCells'), 'kg kg-1')
                for name, row in zip(self.names, self.tracer_rows)}

    # ------------------------------------------------------------------ checkpoint and restart
    def restart_state(self, *, seconds_since_start: float) -> dict[str, Any]:
        """The checkpoint carrier's ``madwrf`` entry at a seal ``seconds_since_start`` into the run."""
        rates = self.pbl_rates
        if rates is not None and not isinstance(rates, np.ndarray):
            rates = rates.get()
        return {"schema": RESTART_SCHEMA, "options": self.options.receipt(),
                "seconds_since_start": float(seconds_since_start), "nudged_steps": self.nudged_steps,
                "mixed_steps": self.mixed_steps,
                "pbl_rates": None if rates is None else np.ascontiguousarray(rates)}

    def restore(self, carried, *, offset_seconds: float):
        """Check a resumed checkpoint's ``madwrf`` entry against this run and take its counts; the held PBL
        rates go back to the card in :meth:`restore_device`.  Refused by name: another &madwrf option, another
        tracer set, or a nudge clock other than the checkpoint's offset."""
        if carried is None:
            raise ValueError(f"&{GROUP}: this checkpoint carries no MAD-WRF tracer rows; resume it without &{GROUP} "
                             "(or start the MAD-WRF run from its init)")
        if carried.get("schema") != RESTART_SCHEMA:
            raise ValueError(f"&{GROUP}: the checkpoint's MAD-WRF entry has schema {carried.get('schema')!r}, not "
                             f"{RESTART_SCHEMA!r}")
        refusal = resume_refusal(dict(carried["options"]), self.options.receipt())
        if refusal is not None:
            raise ValueError(refusal)
        if float(carried["seconds_since_start"]) != float(offset_seconds):
            raise ValueError(f"&{GROUP}: the checkpoint's MAD-WRF nudge clock is {carried['seconds_since_start']} s "
                             f"since the start and the resume starts at {offset_seconds} s")
        self.restart = carried
        self.nudged_steps = int(carried["nudged_steps"])
        self.mixed_steps = int(carried["mixed_steps"])

    def restore_device(self, cp):
        """The checkpoint's held PBL rates on the card (config_tracer_pblmix = 1), word for word."""
        rates = None if self.restart is None else self.restart.get("pbl_rates")
        if rates is not None:
            rates = np.asarray(rates)
            if rates.dtype != np.float32 or rates.ndim != 3 or rates.shape[0] != len(self.names):
                raise ValueError(f"&{GROUP}: the checkpoint's held PBL rates have shape {rates.shape} {rates.dtype}")
            self.pbl_rates = cp.asarray(np.ascontiguousarray(rates))

    def receipt(self) -> dict[str, Any]:
        out = {**self.options.receipt(), "nudged_steps": self.nudged_steps, "pbl_mixed_calls": self.mixed_steps,
               "route": "mpas-suite (tracer rows after the Registry scalars; MPAS scalar transport; "
                        "WRF Cloud_tracer_nudge before the microphysics"
                        + ("; WRF post-PBL tracer diff4d on kzh" if self.options.tracer_pblmix else "")
                        + ("; WRF flow_dep_bdy specified zone, nudge skips it" if self.boundary is not None else "")
                        + ")"}
        if self.boundary is not None:
            rule, label = self.boundary
            out["boundary"] = {**rule.rows_receipt(label), "clamped_steps": self.clamped_steps}
        return out
