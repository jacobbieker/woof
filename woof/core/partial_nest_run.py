"""Partial-depth nest, Phases D3-D4: running two-way children below interfaces.

plans/sorted-mapping-hummingbird.md, Phase D.  The child is its parent's
discrete column cut at a pure-pressure full level ``k_top`` (D1,
:mod:`woof.core.partial_nest`) with a mass flux through its top (D2,
:mod:`woof.core.partial_nest_dyn`, ``kernels/nest_top.cu``).  This module
runs it inside its parent -- one band, or a chain of bands coarse to fine
(band ``n``'s parent is band ``n - 1``) -- and steps it with the dycore's
own RK loop (:func:`woof.core.dycore.step` with ``partial_top=``): the hooks
of :class:`ChildTop` run the interface at their places in that loop, so the
child carries moist scalars, physics and microphysics as any domain does.
The new arithmetic is ``kernels/partial_nest.cu`` (D3) and
``kernels/partial_nest_d4.cu`` (D4); the radiation column is
:mod:`woof.core.partial_nest_physics`.

Parent to child, every child small step
---------------------------------------
At the start and at the end of each parent step the parent's interface
planes -- the eta mass flux Omega at ``k_top`` and ``k_top+1``, w and the
total geopotential at ``k_top``, phi at ``k_top+1``, p and theta at the half
level above, u and v there, and each moist scalar there -- are
SINT-interpolated onto the child grid (WRF ``sint`` through
:func:`woof.core.nest_interp.sint`, with the bdy-wrapper registrations the
lateral tables use).  Each child acoustic substep then takes, by linear
interpolation in time across the parent step and after subtracting the
child's own RK-stage reference, ``ww_pp``, ``w_top``, ``ph_top``,
``ww_above``, ``p_above`` and ``p_above_old`` (``nest_top_substep_forcing``);
``ww_rf``, ``t_above``, ``pht_above``, u and v above and the child's top
theta are set once per RK stage (``nest_top_stage_forcing_fused``, one
launch where D3 took four), the moist scalars above in one more.  The
child's big step calls ``calc_ww_top`` and ``add_top_face_flux`` for theta,
u and v.

The top face's vertical flux (D4 change)
----------------------------------------
theta, u and v cross the interface with the parent's own second-order face
value ``fnm*q_above + fnp*q(nz-1)``, in the big step and in the acoustic
theta flux (``centered=True`` / ``theta_upwind=False`` of D2's entry
points).  D3 upwinded them.  MEASURED (gravity wave, receipts
``tests/data/receipts/partial-nest-d4``): in a stably stratified column an
upwinded face carries the colder value upward and the warmer value
downward, so the child's top layer gains heat at about ``|ww|*dtheta/2``
per unit mass whichever way the wave moves.  One-way, the top relaxation
zone removes that bias each step; two-way, the relaxation target is the
parent's restriction of the biased child, so it ratchets: +0.08 K at the top
child level after 1200 s and a block theta' RMSE of 0.023 K (parent alone
0.0075).  With the parent's face value the top level is unbiased
(``face_scheme = "upwind"`` keeps D3's for measurement).

Moist scalars through the interface (D4)
----------------------------------------
The scalars advect with the stage's acoustic time-averaged mass flux
(``sumflux``'s ``ww_m``), whose interface face the existing scalar kernels
treat as a lid.  :meth:`ChildTop.scalars_before` forms each species' face
flux ``ww_m[nz]*q_face`` (the same second-order face value, an outgoing
face capped at the donor's own value) from the stage-start scalar and the
parent's SINT-ed value above; :meth:`ChildTop.scalars_after` adds it to the
updated top level, ``dt*(-rdnw*F)/C(mu_new)`` (``nest_top_scalar_face_flux``,
``nest_top_scalar_apply``), so q = const telescopes against the mass the
acoustic loop moved through the interface.  The lateral frame carries every
moist scalar (:func:`woof.core.nest_fields.nest_field_kinds`); the top zone
relaxes the dynamics only.  Hydrometeor sedimentation through the interface
is carried with ``carry_fallout`` (:mod:`woof.core.partial_nest_fall`);
without it the child's microphysics sees a lid there, and a two-way band
loses that water.

Mass budget (``mass_correction``)
---------------------------------
SINT is not conservative: the child's interpolated interface flux, summed
over its cells, is not the parent's flux through the footprint.  The
uniform residual (``nest_top_budget_residual``, one fixed-order binary64
sum) closes the budget.  ``mass_route = "face"`` (the default) adds it to
the interface flux itself; ``"adj"`` hands it to D2's ``dmdt_adj`` hook
(column mass only; MEASURED in D3 to triple the bubble's theta' error).

Top relaxation zone
-------------------
WRF's ``spec_bdytend`` + ``relax_bdytend_core`` on a TOP STRIP
(``nest_top_relaxation``, held to the compiled routine by
``tools/partial_nest_wrf471_oracle``).  Row 0, the specified row, is the
INTERFACE: for w and phi the child's own top level, for u, v and theta the
parent's half level above it.  ``relax_levels`` relaxation rows lie below.
The increment is formed once per step from the time-t state (stage 1) and
held for all three stages.  u, v, theta, w and phi are relaxed; mu and the
scalars are not.

Lateral frame and corners
-------------------------
The existing nest machinery, unchanged: ``couple_nest_field`` on both
grids, ``bdy_interp1`` and ``attach_nest_boundaries`` over the child's
levels, the acoustic frame kernel ``advance_nested_phi_w`` and
``apply_state_lateral_boundaries``.  Corners: the lateral frame owns every
column within its relaxation width at every level; the top zone the rest.

Feedback below the interface
----------------------------
WRF's ``copy_fcn`` (and, for ``smooth_option`` 1/2, ``sm121``/``smdsm``) on
the parent's levels below the interface, for the band's
``feedback_fields`` -- theta by default, bringing every moist scalar the
child carries.  MEASURED on the gravity wave with the parent's face value
(block-mean RMSE against all-fine; parent alone: theta' 0.0075 K, u 0.0146
m/s):

* theta: theta' 0.0066, u 0.0122; warm bubble theta' 0.126 (D3 0.143);
* D3's mu, u, v and theta: theta' 0.0106;
* mu alone: u 0.10 -- the restricted column mass under the parent's own
  geopotential moves the parent's EOS pressure (alpha from phi and mu);
* u and v alone: theta' 0.011 -- the child's resolved short waves
  restricted onto a parent that cannot carry them;
* the smoother (smooth_option 1/2) makes each variant worse.

mu, u, v and w stay selectable (``feedback_fields``); restricted column mass
carries the constant offset back, ``mu_parent = R(mu_child) + (p_i -
p_top)``, up to the base states' own difference.

w and phi feedback
------------------
phi is refused by name (:func:`woof.core.partial_nest.validate_partial_nest`).
MEASURED at rest (the coupled noise floor is 1e-3 m/s): restricting the
child's geopotential onto the parent grows a mode at the interface with an
e-folding time of about 80 s (phi alone; 120-300 s with mu, theta, w
alongside); its w peaks at the child's top level and the parent's levels
k_top..k_top+1, and the column mass follows (mu' to 1e3 Pa).  It survives
the lateral exclusion widened to 2 or 3 parent cells, the top zone left out
of the restriction, the interface's thickness mismatch
``phi_parent - R(SINT(phi_parent))`` spread as a uniform stretch over the
column, and mu and theta fed back alongside; it grows faster at
parent_time_step_ratio 6 than 3.  The mechanism: below the interface the
parent's geopotential stops being its own prognostic variable.  Each parent
step it is replaced by the restriction of a child column that hangs from a
time-interpolated SINT copy of the parent's interface geopotential, while
the parent's w and everything above the interface evolve under the
parent's own implicit w-phi solve.  The parent's vertical acoustic and
hydrostatic adjustment of the layers at the interface is answered a parent
step late by a column the parent cannot move: a delayed feedback on an
oscillator, unstable for any lag of a parent step.  WRF feeds back w and ph
only in full-column nests, whose child owns the column to the model top and
has no interface.  w alone is stable (3 h at rest) and selectable.

Scheduling
----------
:func:`run` drives a root and its chain through
:func:`woof.core.clock.execute_schedule` with each band's
``parent_time_step_ratio``: a parent steps first, its child is forced and
steps ``ratio`` times, feedback last.  In a model run the same objects plug
into :func:`woof.core.model.execute_experiment` through its ``steppers``
mapping and the node coupler protocol (:class:`PartialNestCoupler`,
:func:`woof.core.model.partial_nest_steppers`).

Restart
-------
A tree checkpoint (woof.io.restart.write_tree_restart) is taken at a root
step boundary, after every feedback of the step.  Each band writes its own
member: the truncated child's state, physics carriers and held radiation,
as any domain does.  The interface has nothing of its own to store there.
The start planes ``a`` are snapshotted from the parent before its next step,
the end planes ``b``, the top strip and the lateral tables are built by the
FORCE after it, the held increments by the child's first stage, and the
extended radiation column by each radiation call.  A resumed tree is rebuilt
from the same prepared analysis (truncation, base-state residual and
extended column included) before its members are restored, and its run is
word for word the continuous one's.  ``stats`` and the interface budget's
running maximum describe the current process, as NestCoupler's counters do.

LES mixing (an urban LES leaf)
-----------------------------
km_opt 2 (1.5-order TKE) and 3 (3-D Smagorinsky) with diff_opt 2 and no PBL
scheme (:func:`les_mixing`) run on the child with the dycore's own mixing
package.  Their vertical fluxes close on a lid at the interface: the child's
top is its model top, and the package applies WRF's model-top conditions
there (zero stress and heat flux, TKE's wall dissipation constant at the top
level).  The lid is wrong only by the parent's own mixing across the
interface, which is negligible when the interface sits well above the
boundary layer (the intended use: a 10 m leaf with its interface at 2-3 km
and the buildings and boundary layer far below); the top zone relaxes u, v,
theta, w and phi to the parent besides.  TKE stays the child's own: WRF
gives ``tke`` no boundary or nest-interpolation flags (Registry.EM_COMMON
``state real tke ... r``), so a full-depth WRF nest is not forced with it
either, and its advection sees the interface as a lid, as the scalar
kernels see any model top.  Obstacles (``obstacle_opt``) build their faces
from the child's truncated levels; a building that reaches the top zone is
refused by name (:func:`refuse_obstacles_in_top_zone`).

A different scheme in the band
------------------------------
The band's ``mp_physics`` may differ from its parent's (Kessler in an urban
LES leaf under a Thompson parent: 1.3x on CUDA and 1.6x on Metal for the
leaf, accuracy-neutral in a nearly dry case, docs/dev/URBAN-LES-SPEED.md)
when the edge is one-way and maps every child species from the parent's
species of the same name (:func:`mixed_scheme_transition`): Kessler takes
qv, qc and qr and the parent's ice and numbers are dropped, the matrix
edge's own mapping.  Pairs whose edge diagnoses or converts a species are
refused by name.

With feedback = 1 only a Kessler band under a Thompson parent (MP1 -> MP8)
is carried (:func:`mixed_scheme_feedback`).  The child's qv, qc and qr are
restricted as they are, and the parent's rain number is the reverse edge's
diagnosis from the child's rain on the child's grid
(:func:`woof.core.microphysics_transition.launch_microphysics_edge_field`,
the launch a full-depth nest's feedback takes), restricted after it.  The
parent's qi, qs, qg and ni stay its own: Kessler holds no ice, which says
nothing about the parent's, so a zero is not restricted onto it.  Under the
footprint the parent's ice therefore meets the child's vapour and
temperature; an LES leaf whose interface lies below the melting level has
none there.  Supercooled water in the band makes this unstable: the parent
freezes it, keeps the ice, and the next feedback restores the water
(:func:`woof.core.partial_nest.two_way_kept_ice_note` warns at load).
With ``carry_fallout`` and ``nest_keeps_parent_ice`` the parent's
microphysics is held on the levels and columns the band feeds back
(:mod:`woof.core.nest_held`): the ice kept there moves with the wind only,
what falls from above enters the band as rain, and the band's rain is the
parent's at the ground.
A full-depth Kessler nest under Thompson keeps the same species, with the
parent's microphysics held under it (:mod:`woof.core.nest_held`).

Scope (refused by name in :func:`woof.core.partial_nest.validate_partial_nest`
and :func:`refuse_child`): the default arithmetic build; km_opt mixing on
the child only as the LES closures above, or as km_opt = 4 with
diff_opt = 1, WRF's real-data horizontal Smagorinsky (its fluxes run
along coordinate surfaces, none through the top; only its deformation's
terrain-slope term at the top half level, inside the top zone, takes the
lid's one-sided w-corner wind), the sixth-order horizontal filter always;
no damp_opt=3 on
the child (the parent keeps it when its layer lies above the interface,
:func:`woof.core.partial_nest.child_damp_opt`); no IEVA; no
chemistry or PBL scalars on the child (TKE only under km_opt 2); a periodic
or specified parent.

Map factors
-----------
A real projection's msft/msfu/msfv (one isotropic factor per staggering, as
every woof kernel carries them).  The child's acoustic substep launches
``nest_top.cu``'s ``*_msf`` entry points (acoustic.cu's msf arithmetic with
the same top; the interface flux enters the column mass tendency as
``msft*ww_top``); calc_ww_top already carried them.  The interface w'' the
implicit solve takes is the coupled ``c_top*(w - w*)/msft``, while the
specified predictor keeps the product (its phi'' update multiplies msft
back).  The top zone's held theta and phi increments are divided by msft, as
the lateral relaxation's are (rth_t and rph_t carry 1/msft), and a moist
scalar's interface flux is multiplied by msft before it is applied, as
rk_update_scalar's tendency is.  The interface budget weighs each cell's
flux by 1/msft (``nest_top_budget_residual_msf``: a cell's column mass
changes at ``ww*dx*dy/msft`` through its top).  Omega is SINT-ed unchanged:
the parent's and the child's msft differ by the factor's variation across a
parent cell (1e-4 or less at mesoscale spacing), which the budget closes in
total.
"""

from __future__ import annotations

import dataclasses
import time
from fractions import Fraction

import numpy as np

from woof.config import RunConfig
from woof.core.kernels import get_kernel
from woof.core.microphysics_transition import FEEDBACK_KEPT_SPECIES
from woof.core.partial_nest import (PartialNestBand, PartialNestRefused,
                                    band_holds_parent, interface_pressure, validate_partial_nest)
from woof.core.partial_nest_dyn import (Interface, TopForcing, add_top_face_flux,
                                        calc_ww_top, prepare_top_substep)
from woof.core.state import DTYPE, DomainState

_THREADS = 256
_MODULE = "partial_nest"
_MODULE_D4 = "partial_nest_d4"
_WRF_T0 = np.float32(300.0)

#: Mass-grid interface planes, stacked for one SINT launch.
_MASS_PLANES = ("om_k", "om_kp1", "w_k", "ph_k", "ph_kp1", "p_k", "th_k")
#: Relaxed in the top zone (WRF relax_bdy_dry's nested rows); mu is not.
_TOP_KINDS = ("u", "v", "t", "ph", "w")
#: The dynamics of the lateral frame (attach_nest_boundaries' inventory);
#: the moist scalars join from nest_field_kinds.
_FRAME_KINDS = ("u", "v", "w", "t", "ph", "mu")
_STAGGER = {"u": "x", "v": "y"}
_FULL = frozenset({"w", "ph"})
_APPLICATION_NAME = {"t": "theta", "ph": "phi"}


def _xp():
    import cupy as cp
    return cp


def _blocks(n: int) -> tuple[int]:
    return ((int(n) + _THREADS - 1) // _THREADS,)


def _kernel(name: str):
    return get_kernel(_MODULE, name)


def _kernel_d4(name: str):
    return get_kernel(_MODULE_D4, name)


def moist_species(cfg: RunConfig) -> tuple[str, ...]:
    """The scalars a moist child carries through its interface and frame:
    :func:`woof.core.nest_fields.nest_field_kinds` less the dynamics."""
    from woof.core.nest_fields import nest_field_kinds
    return tuple(k for k in nest_field_kinds(cfg) if k not in _FRAME_KINDS)


def les_mixing(cfg: RunConfig) -> bool:
    """Whether ``cfg`` is an LES closure the band carries: km_opt 2 (1.5-order
    TKE) or 3 (3-D Smagorinsky), diff_opt 2 (full 3-D stress), no PBL scheme
    (module docstring, "LES mixing")."""
    return (int(getattr(cfg, "km_opt", 0)) in (2, 3)
            and int(getattr(cfg, "diff_opt", 2)) == 2
            and int(getattr(cfg, "bl_pbl_physics", 0)) == 0)


def refuse_obstacles_in_top_zone(child: DomainState, cfg: RunConfig,
                                 band: PartialNestBand) -> None:
    """Refuse buildings that reach the band's top zone.

    ``obstacle_opt`` builds its faces from the child's own (truncated)
    levels, so a band carries them unchanged below its top zone.  A face in
    the zone would fight the relaxation toward the parent, so any obstacle
    face on the zone's levels (the interface down to ``strip_width`` levels
    below it) is refused by name.
    """
    if not int(getattr(cfg, "obstacle_opt", 0) or 0):
        return
    from woof.core import obstacles
    faces = getattr(child, "_obstacles", False)
    if faces is False:
        faces = obstacles.attach(child, cfg)
    if faces is None:
        return
    nz, ny, nx = child.p.shape
    nu, nv, _ = faces.counts
    idx = np.asarray(_xp().asnumpy(faces.face), dtype=np.int64)
    # The highest mass level an obstacle face touches: u and v faces sit on
    # mass levels; the highest w face is a roof's top face, w level k above
    # its top solid cell k - 1.
    k_max = max(
        int(idx[:nu].max() // (ny * (nx + 1))) if nu else -1,
        int(idx[nu:nu + nv].max() // ((ny + 1) * nx)) if nv else -1,
        int(idx[nu + nv:].max() // (ny * nx)) - 1 if idx.size > nu + nv else -1)
    floor = nz - int(band.strip_width)
    if k_max >= floor:
        raise PartialNestRefused(
            f"obstacles reach mass level {k_max} of the partial child, inside "
            f"its top zone (mass levels {floor}..{nz - 1}, the band's "
            f"strip_width = {band.strip_width} levels below the interface): "
            "raise the interface (k_top) or narrow the zone")


def mixed_scheme_transition(pcfg: RunConfig, ccfg: RunConfig,
                            band: PartialNestBand, species) -> object | None:
    """The band's mixed microphysics edge, resolved, or None for one scheme.

    A band whose child runs another ``mp_physics`` than its parent (an urban
    LES leaf with Kessler under a Thompson parent) is forced through its
    frame and interface with the child's own species, taken by name from
    the parent.  That is the matrix edge's mapping
    (:func:`woof.core.microphysics_transition.resolve_microphysics_transition`)
    only when every species the edge maps is a shared mass species of the
    same name and the edge diagnoses nothing: the target then holds no
    number or volume moment the band would have to diagnose.  With feedback
    the reverse edge must be one the band carries
    (:func:`mixed_scheme_feedback`).
    """
    mp_p, mp_c = int(getattr(pcfg, "mp_physics", 0)), int(getattr(ccfg, "mp_physics", 0))
    if mp_p == mp_c or not species:
        return None
    from woof.core.microphysics_transition import resolve_microphysics_transition
    try:
        contract = resolve_microphysics_transition(pcfg, ccfg)
    except ValueError as exc:
        raise PartialNestRefused(f"the band's microphysics edge: {exc}") from exc
    actions = [dict(a) for a in contract.species_actions()]
    byname = {a["target_field"]: a for a in actions if a.get("target_field")}
    unmapped = [q for q in species
                if byname.get(q, {}).get("action") != "mapped"
                or byname[q].get("source_field") != q]
    if unmapped:
        raise PartialNestRefused(
            f"MP{mp_p} -> MP{mp_c} on a partial band: the edge does not map "
            f"{unmapped} name for name from the parent's own species (it "
            "diagnoses or converts them), which the band's frame and interface "
            "do not; use a full-depth nest for this pair")
    if int(band.feedback) and (mp_c, mp_p) not in _MIXED_FEEDBACK:
        raise PartialNestRefused(
            f"MP{mp_p} -> MP{mp_c} on a partial band with feedback = 1: "
            "restricting the child's species onto a parent of another scheme "
            "needs the reverse edge's diagnosis, which a band carries for a "
            "Kessler child (mp_physics = 1) under a Thompson parent "
            "(mp_physics = 8) only. "
            "Set the band's feedback = 0 (one-way), or nest the leaf full-depth")
    return contract


#: Two-way mixed bands, (child, parent) mp_physics: the parent's moments
#: the reverse edge diagnoses from the child, and the parent's species the
#: child says nothing about, which stay the parent's own.
_MIXED_FEEDBACK = {(1, 8): (("nr",), FEEDBACK_KEPT_SPECIES[1, 8])}


def mixed_scheme_feedback(pcfg: RunConfig, ccfg: RunConfig,
                          band: PartialNestBand, transition):
    """``(reverse contract, diagnosed, kept)`` of a two-way mixed band, or
    ``None`` (one scheme, or one-way).  ``diagnosed`` and ``kept`` with the
    child's own species are the parent's whole moist inventory (checked)."""
    if transition is None or not int(band.feedback):
        return None
    from woof.core.microphysics_transition import (
        resolve_reverse_microphysics_transition)
    diagnosed, kept = _MIXED_FEEDBACK[int(ccfg.mp_physics), int(pcfg.mp_physics)]
    have = set(moist_species(ccfg)) | set(diagnosed) | set(kept)
    # qke_adv is the PBL's scalar, not a hydrometeor: a band never feeds it
    # back, whatever its microphysics.
    parent = set(moist_species(pcfg)) - {"qke_adv"}
    if parent != have:
        raise PartialNestRefused(
            f"MP{int(pcfg.mp_physics)} parent of a two-way mixed band carries "
            f"{sorted(parent ^ have)} outside the band's "
            "feedback inventory")
    return (resolve_reverse_microphysics_transition(pcfg, ccfg), diagnosed, kept)


def start_feedback_kept(pcfg: RunConfig, ccfg: RunConfig) -> tuple[str, ...]:
    """The parent's species a Kessler band leaves alone in the nest-start
    feedback, which runs full depth before the band is realized: all the
    child does not hold but rain and cloud number, which follow its qr, qc.
    The full-depth reverse edge would write them as the zero of an ice-free
    child, over the whole column."""
    if int(ccfg.mp_physics) != 1 or int(pcfg.mp_physics) == 1:
        return ()
    held = set(moist_species(ccfg)) | {"nr", "nc"}
    return tuple(q for q in moist_species(pcfg) if q not in held)


def refuse_child(cfg: RunConfig, state: DomainState) -> None:
    """What the running child does not carry (beyond the band's D0 rules)."""
    from woof.config import constant_k_mixing_active, wrf_mixing_package_active
    if not cfg.nested:
        raise PartialNestRefused("the partial child must be configured nested=True")
    if cfg.damp_opt == 3:
        raise PartialNestRefused("damp_opt=3 on the partial child")
    horizontal_only = int(cfg.km_opt) == 4 and int(getattr(cfg, "diff_opt", 2)) == 1
    les = les_mixing(cfg)
    if ((wrf_mixing_package_active(cfg) or constant_k_mixing_active(cfg))
            and not (horizontal_only or les)):
        raise PartialNestRefused(
            "km_opt mixing on the partial child is not carried through its top "
            "(its vertical fluxes close on a lid); the horizontal sixth-order "
            "filter (diff_6th_opt) is, and so are km_opt = 4 with diff_opt = 1 "
            "(2-D Smagorinsky diffusing along coordinate surfaces, no flux "
            "through the top) and the LES closures km_opt = 2 (TKE) or 3 "
            "(3-D Smagorinsky) with diff_opt = 2 and no PBL scheme, whose "
            "lid at the interface is WRF's model-top lid (module docstring, "
            "'LES mixing')")
    if int(getattr(cfg, "zadvect_implicit", 0) or 0):
        raise PartialNestRefused("IEVA (zadvect_implicit) on the partial child")
    for name in ("tke", "qke_adv", "chem"):
        if name == "tke" and les and int(cfg.km_opt) == 2:
            continue
        if getattr(state, name, None) is not None:
            raise PartialNestRefused(
                f"{name} on the partial child: only the moist scalars cross its "
                "interface")
    if bool(getattr(cfg, "moist", False)) != (state.qv is not None):
        raise PartialNestRefused("the child's moist flag and its state disagree")


@dataclasses.dataclass
class _Planes:
    """One time level of the parent's interface planes on the child grid."""

    mass: object        # (len(_MASS_PLANES), ny, nx)
    u_k: object         # (1, ny, nx+1)
    v_k: object         # (1, ny+1, nx)
    adj: object         # (ny, nx) mass-budget residual (mass_route "adj")
    q: object = None    # (nspecies, ny, nx) moist scalars above, or None

    def __post_init__(self):
        # Named views of the stacked mass planes, bound once.
        for n, name in enumerate(_MASS_PLANES):
            object.__setattr__(self, name, self.mass[n])


class PartialNest:
    """One parent and one partial-depth child, coupled (module docstring).

    ``parent``/``pcfg``/``coord``: the parent's state, config and finalized
    float64 vertical coordinate (for a band whose parent is itself a partial
    child, that child's truncated coordinate,
    :func:`woof.core.partial_nest.truncated_vertical_coord`);
    ``child``/``ccfg``: the child's state on D1's truncated coordinate
    (``partial_nest_dyn.truncate_state``) and its nested config; ``band``:
    the band entry; ``parent_nest``: the :class:`PartialNest` whose child is
    this one's parent (a chain), else ``None``; ``heights``: the interface
    and damping-layer heights :func:`woof.core.partial_nest.validate_partial_nest`
    takes (``interface_height_m``, ``interface_top_m``, ``damping_floor_m``),
    measured on a real parent (:func:`woof.core.model.realize_partial_nests`)."""

    def __init__(self, parent: DomainState, pcfg: RunConfig, coord,
                 child: DomainState, ccfg: RunConfig, band: PartialNestBand, *,
                 parent_nest: "PartialNest | None" = None,
                 heights: dict | None = None):
        cp = _xp()
        validate_partial_nest(band, pcfg, coord, has_msf=parent.has_msf,
                              **(heights or {}))
        refuse_child(ccfg, child)
        k = int(band.k_top)
        if k >= pcfg.nz:
            raise PartialNestRefused(
                f"the interface (level {k}) must be an interior level of the "
                f"parent's {pcfg.nz}-level column")
        if ccfg.nz != k:
            raise PartialNestRefused(f"the child has {ccfg.nz} levels, the band's "
                                     f"interface is level {k}")
        if (ccfg.ny, ccfg.nx) != (band.ny, band.nx):
            raise PartialNestRefused("child extent differs from the band's")
        refuse_obstacles_in_top_zone(child, ccfg, band)
        r = int(band.parent_grid_ratio)
        if abs(ccfg.dx * r - pcfg.dx) > 1e-6 * pcfg.dx:
            raise PartialNestRefused("child dx times the ratio is not the parent's dx")
        self.parent, self.pcfg, self.coord = parent, pcfg, coord
        self.child, self.ccfg, self.band = child, ccfg, band
        self.parent_nest = parent_nest
        self.k = k
        self.p_i = interface_pressure(coord, k)
        self.shift = self.p_i - float(coord.p_top)
        self.species = moist_species(ccfg) if child.qv is not None else ()
        missing = [q for q in self.species if getattr(parent, q, None) is None]
        if missing:
            raise PartialNestRefused(f"a moist child needs its parent to carry {missing}")
        #: The mixed microphysics edge (module docstring, "A different
        #: scheme in the band"), or None when parent and child share one.
        self.transition = mixed_scheme_transition(pcfg, ccfg, band, self.species)
        #: Its feedback half: (reverse contract, diagnosed, kept), or None.
        self.mixed_feedback = mixed_scheme_feedback(pcfg, ccfg, band, self.transition)
        from woof.core.nest_interp import bdy_width, register_nest
        self.regs = {
            s: register_nest(nri=r, nrj=r, i_parent_start=band.i_parent_start,
                             j_parent_start=band.j_parent_start,
                             child_nx=band.nx, child_ny=band.ny,
                             parent_nx=pcfg.nx, parent_ny=pcfg.ny,
                             stagger=s, wrapper="bdy")
            for s in ("", "x", "y")}
        self.iface = Interface.from_parent(parent, k)
        self.c_top = DTYPE(cp.asnumpy(child.c2f)[k])
        ny, nx = ccfg.ny, ccfg.nx
        self.top = TopForcing.zeros(ny, nx)
        z = lambda *s: cp.zeros(s, dtype=DTYPE)
        nq = len(self.species)
        mk = lambda: _Planes(z(len(_MASS_PLANES), ny, nx), z(1, ny, nx + 1),
                             z(1, ny + 1, nx), z(ny, nx),
                             z(nq, ny, nx) if nq else None)
        self.a, self.b = mk(), mk()
        self.w_star, self.ph_star = z(ny, nx), z(ny, nx)
        self.u_above, self.v_above = z(ny, nx + 1), z(ny + 1, nx)
        self.q_above = z(nq, ny, nx) if nq else None
        self.q_flux = z(nq, ny, nx) if nq else None
        # The face flux reads the top half level only; the fused stage
        # kernel writes that level (nest_top_stage_forcing_fused).
        self.theta_top = z(ccfg.nz, ny, nx)
        self.face_flux = {"": z(ny, nx), "x": z(ny, nx + 1), "y": z(ny + 1, nx)}
        width = band.strip_width
        self.strip, self.held = {}, {}
        for kind in _TOP_KINDS:
            shp = self._child_shape(kind)
            self.strip[kind] = (z(width, *shp[1:]), z(width, *shp[1:]))
            self.held[kind] = z(*shp)
        from woof.ingest.lateral_bc import _weights
        fcx, gcx = _weights(width, band.spec_levels, band.relax_zone, float(ccfg.dt),
                            0.0, wrf_real=True)
        self.fcx, self.gcx = cp.asarray(fcx), cp.asarray(gcx)
        self.frame_width = bdy_width(ccfg.spec_zone, ccfg.relax_zone, ccfg.spec_bdy_width)
        self.frame_kinds = _FRAME_KINDS + self.species
        self.lateral = {}
        self._mu_base_residual = self._base_mass_residual()
        # The interface planes read the parent's p (and the child's stage
        # reference reads its own) from the diagnosed EOS: an initialized
        # state carries none until its first stage, so diagnose both now --
        # the same words the first stage's update_diagnostics computes.
        from woof.core.diagnostics import update_diagnostics
        update_diagnostics(parent, pcfg.hypsometric_opt)
        update_diagnostics(child, ccfg.hypsometric_opt)
        self.parent_clock = None
        self.frac_now = None
        #: Where the interface budget enters (module docstring, "Mass budget").
        self.mass_route = "face"
        #: The interface face's vertical flux: "centered" (the parent's own
        #: second-order face value, D4) or "upwind" (D3's; kept to measure).
        self.face_scheme = "centered"
        self.feedback_kinds = tuple(band.feedback_fields)
        self._max_adj = z(1)
        #: The interface w'' the implicit solve takes with map factors: the
        #: substep forcing's c_top*(w - w*) over msft (coupled w'' is
        #: C_f(mu)*w/msft); the specified predictor keeps the product.
        self.w_top_coupled = z(ny, nx) if child.has_msf else None
        #: The radiation call's extended column (partial_nest_physics).
        self.extended = None
        #: The parent's microphysics is held under this band.
        self.holds_parent = band_holds_parent(band, pcfg, ccfg)
        #: The parent's rain and ice through the interface, or None.
        self.fall = None
        if band.carry_fallout and self.species:
            from woof.core.partial_nest_fall import attach
            self.fall = attach(self)
        #: What the interface moves, balanced between band and parent, or None.
        self.balance = None
        if band.balance_water and self.species:
            from woof.core.partial_nest_balance import attach as attach_balance
            self.balance = attach_balance(self)
        self.stats = {"forces": 0, "child_steps": 0, "feedbacks": 0,
                      "parent_seconds": 0.0, "child_seconds": 0.0,
                      "coupling_seconds": 0.0}

    @property
    def max_abs_mass_residual(self) -> float:
        """The largest |interface budget residual| seen (one device read)."""
        return float(self._max_adj[0])

    def invalidate_forcing(self) -> None:
        """Forget the current parent step's forcing (a restore moved the
        clocks): the child steps again only after the next FORCE."""
        self.parent_clock = None
        self.frac_now = None
        if self.balance is not None:
            self.balance.forget()
        resident = getattr(self.child, "_lateral_boundary_device", None)
        if resident is not None:
            resident.valid = False

    # ------------------------------------------------------------------
    # shapes and coupled fields
    # ------------------------------------------------------------------
    def _child_shape(self, kind):
        nz, ny, nx = self.ccfg.nz, self.ccfg.ny, self.ccfg.nx
        s = _STAGGER.get(kind, "")
        return (nz + (kind in _FULL), ny + (s == "y"), nx + (s == "x"))

    def _parent_shape(self, kind):
        nz, ny, nx = self.pcfg.nz, self.pcfg.ny, self.pcfg.nx
        if kind == "mu":
            return (1, ny, nx)
        s = _STAGGER.get(kind, "")
        return (nz + (kind in _FULL), ny + (s == "y"), nx + (s == "x"))

    def _coupled(self, state, kind, shape, slot):
        from woof.ingest.lateral_bc import couple_nest_field
        out = state.scratch(shape, slot)
        couple_nest_field(state, kind, out=out)
        return out

    def _base_mass_residual(self):
        """``R(mub_child) + (p_i - p_top) - mub_parent`` on the feedback
        rectangle, float64 on the host: the two grids' base states' own
        difference (zero on flat ground).  ``None`` when it is zero."""
        cp = _xp()
        from woof.core.nest_interp import feedback_parent_bounds
        reg = self.regs[""]
        cm = cp.asnumpy(self.child.mub2d).astype(np.float64)
        pm = cp.asnumpy(self.parent.mub2d).astype(np.float64)
        r = reg.nri
        i_lo, i_hi, j_lo, j_hi = feedback_parent_bounds(reg, spec_zone=self.ccfg.spec_zone)
        res = np.zeros_like(pm)
        for pj in range(j_lo, j_hi + 1):
            for pi in range(i_lo, i_hi + 1):
                c0 = (pj - (reg.j_parent_start - 1)) * r
                i0 = (pi - (reg.i_parent_start - 1)) * r
                res[pj, pi] = cm[c0:c0 + r, i0:i0 + r].mean() + self.shift - pm[pj, pi]
        tol = 2.0 * np.spacing(np.float32(np.abs(pm).max()))
        return None if np.abs(res).max() <= tol else cp.asarray(res, dtype=DTYPE)

    # ------------------------------------------------------------------
    # parent -> child: interface planes, lateral and top tables
    # ------------------------------------------------------------------
    def snapshot(self, dst: _Planes | None = None) -> None:
        """The parent's interface planes now, on the child grid (``dst``
        defaults to the start-of-parent-step planes ``a``)."""
        cp = _xp()
        from woof.core.dycore import stage_fluxes
        from woof.core.nest_interp import sint
        dst = self.a if dst is None else dst
        p, k = self.parent, self.k
        ru, rv, ww = stage_fluxes(p, self.pcfg)
        if self.parent_nest is not None:
            # A partial parent's Omega closes on ITS interface flux (now),
            # not on a lid: calc_ww_top with the parent band's own forcing
            # at its current fraction of its parent's step.
            pn = self.parent_nest
            from woof.core.partial_nest_dyn import time_interpolate
            frac = 0.0 if pn.frac_now is None else pn.frac_now
            top_now = p.scratch((2, self.pcfg.ny, self.pcfg.nx), "partial_nest_top_now")
            time_interpolate(pn.a.om_k, pn.b.om_k, frac, out=top_now[0])
            time_interpolate(pn.a.adj, pn.b.adj, frac, out=top_now[1])
            ww = calc_ww_top(p, self.pcfg, ru, rv, top_now[0], top_now[1],
                             nested_frame=True)
        phb, thb = p.phb, p.thb          # profiles (flat) or 3-D: [k] is either
        stack = p.scratch((len(_MASS_PLANES), self.pcfg.ny, self.pcfg.nx),
                          "partial_nest_planes")
        stack[0] = ww[k]
        stack[1] = ww[k + 1]
        stack[2] = p.w[k]
        stack[3] = phb[k] + p.php[k]
        stack[4] = phb[k + 1] + p.php[k + 1]
        stack[5] = p.p[k]
        stack[6] = thb[k] + p.thp[k]
        sint(stack, self.regs[""], out=dst.mass)
        sint(cp.ascontiguousarray(p.u[k:k + 1]), self.regs["x"], out=dst.u_k)
        sint(cp.ascontiguousarray(p.v[k:k + 1]), self.regs["y"], out=dst.v_k)
        if self.species:
            qs = p.scratch((len(self.species), self.pcfg.ny, self.pcfg.nx),
                           "partial_nest_q_planes")
            for n, name in enumerate(self.species):
                qs[n] = getattr(p, name)[k]
            sint(qs, self.regs[""], out=dst.q)
        dst.adj[...] = 0.0
        if not self.band.mass_correction:
            return
        reg = self.regs[""]
        res = p.scratch((1,), "partial_nest_budget")
        if self.child.has_msf:
            if self.mass_route != "face":
                raise PartialNestRefused(
                    "mass_route 'adj' carries the residual in dmdt units, which "
                    "map factors scale per column; use the default 'face'")
            name, maps = "nest_top_budget_residual_msf", (p.msft, self.child.msft)
        else:
            name, maps = "nest_top_budget_residual", ()
        _kernel(name)(
            (1,), (1,),
            (cp.ascontiguousarray(ww[k]), dst.mass[0]) + maps + (res,
             np.int32(reg.i_parent_start), np.int32(reg.j_parent_start),
             np.int32(reg.nri), np.int32(reg.nrj),
             np.int32(self.pcfg.ny), np.int32(self.pcfg.nx),
             np.int32(self.ccfg.ny), np.int32(self.ccfg.nx)))
        # A device-side running maximum: no host read per snapshot.
        cp.maximum(self._max_adj, cp.abs(res), out=self._max_adj)
        if self.mass_route == "adj":
            dst.adj[...] = res[0]
        elif self.mass_route == "face":
            dst.mass[0] += res[0]
        else:
            raise ValueError(f"mass_route must be 'adj' or 'face', not {self.mass_route!r}")

    def force(self, child_clock, parent_clock) -> None:
        """FORCE (after the parent's step): the end-of-step interface planes,
        the lateral frame's rolling tables and the top strip's tables."""
        cp = _xp()
        from woof.core.nest_interp import bdy_interp1, sint
        from woof.ingest.lateral_bc import attach_nest_boundaries
        t0 = time.perf_counter()
        self.snapshot(self.b)
        c, ccfg, k = self.child, self.ccfg, self.k
        cdt = DTYPE(parent_clock.dt_fp32)
        width = self.band.strip_width
        fields = {}
        for kind in self.frame_kinds:
            reg = self.regs[_STAGGER.get(kind, "")]
            pfull = self._coupled(self.parent, kind, self._parent_shape(kind),
                                  "partial_nest_parent_" + kind)
            nlev = 1 if kind == "mu" else k + (kind in _FULL)
            plow = cp.ascontiguousarray(pfull[:nlev])
            cshape = (1, ccfg.ny, ccfg.nx) if kind == "mu" else self._child_shape(kind)
            cfull = self._coupled(c, kind, cshape, "partial_nest_child_" + kind)
            name = _APPLICATION_NAME.get(kind, kind)
            fields[name] = bdy_interp1(
                plow, cfull, reg, parent_dt_fp32=cdt,
                parent_interval_ticks=parent_clock.step_ticks,
                spec_zone=ccfg.spec_zone, relax_zone=ccfg.relax_zone,
                spec_bdy_width=ccfg.spec_bdy_width, out=self.lateral.get(kind))
            self.lateral[kind] = fields[name]
            if kind in _TOP_KINDS:
                # Row 0 is the parent's level k_top for either staggering:
                # the interface (full levels) or the half level above it.
                pstrip = cp.ascontiguousarray(pfull[k - width + 1:k + 1][::-1])
                psca = sint(pstrip, reg)
                cstrip = c.scratch((width,) + cshape[1:], "partial_nest_cstrip_" + kind)
                n = cstrip.size
                _kernel("nest_top_strip_gather")(
                    _blocks(n), (_THREADS,),
                    (cfull, psca, cstrip, np.int32(width),
                     np.int32(kind not in _FULL), np.int32(cshape[0]),
                     np.int32(cshape[1]), np.int32(cshape[2])))
                val, tend = self.strip[kind]
                _kernel("nest_top_strip_tables")(
                    _blocks(n), (_THREADS,), (psca, cstrip, val, tend, cdt, np.int32(n)))
        attach_nest_boundaries(c, fields, clock=child_clock,
                               spec_bdy_width=ccfg.spec_bdy_width,
                               spec_zone=ccfg.spec_zone, relax_zone=ccfg.relax_zone)
        self.parent_clock = parent_clock
        self.frac_now = 0.0          # the child stands at the parent step's start
        self.stats["forces"] += 1
        self.stats["coupling_seconds"] += time.perf_counter() - t0

    # ------------------------------------------------------------------
    # the child's step
    # ------------------------------------------------------------------
    def _into(self, child_clock) -> float:
        """Fraction of the parent step at the child's time."""
        pc = self.parent_clock
        return float(Fraction(child_clock.ticks - (pc.ticks - pc.step_ticks),
                              pc.step_ticks))

    def _top_zone(self, istage: int, dtbc) -> None:
        """Stage 1: the held relaxation increments from the time-t state;
        every stage: specified rows replaced, relaxation rows added."""
        c, band = self.child, self.band
        width = band.strip_width
        frame = self.frame_width
        if istage == 0:
            for kind in _TOP_KINDS:
                shp = self._child_shape(kind)
                held = self.held[kind]
                n = int(np.prod(shp[1:]))
                held[...] = 0.0
                field = self._coupled(c, kind, shp, "partial_nest_child_" + kind)
                val, tend = self.strip[kind]
                _kernel("nest_top_relaxation")(
                    _blocks(band.relax_zone * n), (_THREADS,),
                    (field, held, val, tend, self.fcx, self.gcx, DTYPE(dtbc),
                     np.int32(width), np.int32(band.spec_levels),
                     np.int32(band.relax_zone), np.int32(frame),
                     np.int32(kind not in _FULL),
                     np.int32(shp[0]), np.int32(shp[1]), np.int32(shp[2])))
                if c.has_msf and kind in ("t", "ph"):
                    # rth_t and rph_t carry 1/msft (their updates multiply
                    # it back): the lateral relaxation's divide_msf rows.
                    _xp().divide(held, c.msft[None], out=held)
        # nest_top_apply_held for the five fields, one launch.
        cfg, h = self.ccfg, self.held
        ny, nx = cfg.ny, cfg.nx
        _kernel_d4("nest_top_apply_held_all")(
            _blocks(band.relax_zone * max(ny * (nx + 1), (ny + 1) * nx)), (_THREADS,),
            (c.ru_t, h["u"], c.rv_t, h["v"], c.rth_t, h["t"], c.rph_t, h["ph"],
             c.rw_t, h["w"], np.int32(band.spec_levels), np.int32(band.relax_zone),
             np.int32(frame), np.int32(cfg.nz), np.int32(ny), np.int32(nx)))

    def _predictor(self, dtau):
        """The interface phi'' predictor consistent with the specified w''
        and phi'' there (``nest_top_specified_predictor``)."""
        c, cfg, top = self.child, self.ccfg, self.top
        n2 = cfg.ny * cfg.nx
        kernel = _kernel("nest_top_specified_predictor")
        args = (top.w_top, top.ph_top, c.mub2d, c.mup, c.mu_pp, c.c1f, c.c2f,
                DTYPE(dtau), DTYPE(cfg.epssm), np.int32(cfg.nz), np.int32(n2))
        grid = _blocks(n2)

        def launch(rhs_top):
            kernel(grid, (_THREADS,), (rhs_top,) + args)
        return launch

    def _frame_launch(self, dtau, c2a):
        """The nested frame's acoustic update (acoustic.py's
        ``advance_nested_phi_w`` launch, the same arguments)."""
        c, cfg = self.child, self.ccfg
        nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
        kernel = get_kernel("acoustic", "advance_nested_phi_w", (nz, ny, nx))
        args = (c.ph_pp, c.w_pp, c.p_pp, c.al_pp, c.rph_t, c.rw_t, c.th_pp, c.mup,
                c.mu_pp, c.mub2d, c.rmu_t, c.php, c.thp, c.thb, c.alt, c2a,
                c.rdnw, c.c1h, c.c2h, c.c1f, c.c2f, DTYPE(dtau),
                np.int32(cfg.spec_zone), np.int32(c.thb.ndim == 3),
                np.int32(nz), np.int32(ny), np.int32(nx))
        grid = _blocks(ny * nx)

        def launch():
            kernel(grid, (_THREADS,), args)
        return launch

    def child_step(self, child_clock, **step_kwargs) -> None:
        """One child step of ``ccfg.dt``: :func:`woof.core.dycore.step` with
        this child's interface hooks (:class:`ChildTop`)."""
        from woof.core import dycore
        t0 = time.perf_counter()
        top = ChildTop(self, child_clock)
        if self.fall is not None:
            self.fall.enter()
        self.frac_now = top.into
        dycore.step(self.child, self.ccfg, partial_top=top, **step_kwargs)
        self.frac_now = top.into + float(self.ccfg.dt) / float(self.pcfg.dt)
        self.stats["child_steps"] += 1
        self.stats["child_seconds"] += time.perf_counter() - t0

    # ------------------------------------------------------------------
    # child -> parent
    # ------------------------------------------------------------------
    def feedback(self) -> None:
        """WRF copy_fcn (+ smoother) below the interface for the band's
        ``feedback_fields``, theta bringing the moist scalars (module
        docstring, "Feedback")."""
        cp = _xp()
        from woof.core.diagnostics import update_diagnostics
        from woof.core.nest_interp import (copy_fcn, feedback_parent_bounds,
                                            smoother, smoother_parent_window)
        if self.band.feedback == 0:
            return
        t0 = time.perf_counter()
        p, c, k, spec = self.parent, self.child, self.k, self.ccfg.spec_zone
        sm = int(self.band.smooth_option)
        reg_m = self.regs[""]
        i_lo, i_hi, j_lo, j_hi = feedback_parent_bounds(reg_m, spec_zone=spec)
        kinds = tuple(self.feedback_kinds)
        if "mu" in kinds:
            # The perturbation, with the base states' residual (module doc).
            mu = p.mup[None].copy()
            copy_fcn(mu, c.mup[None], reg_m, spec_zone=spec)
            if self._mu_base_residual is not None:
                box = (slice(j_lo, j_hi + 1), slice(i_lo, i_hi + 1))
                mu[(0,) + box] += self._mu_base_residual[box]
            if sm:
                smoother(mu, reg_m, smooth_option=sm,
                         scratch=p.scratch(mu.shape, "partial_nest_smooth"))
            p.mup[...] = mu[0]
        diagnosed = ()
        if "t" in kinds:
            kinds = kinds + self.species
            if self.mixed_feedback is not None:
                diagnosed = self.mixed_feedback[1]
                kinds = kinds + diagnosed
        for kind in kinds:
            if kind == "mu":
                continue
            # [:k]: below the interface (a w row k_top is never written).
            reg = self.regs[_STAGGER.get(kind, "")]
            name = {"t": "thp"}.get(kind, kind)
            target = getattr(p, name)
            lower = cp.ascontiguousarray(target[:k])
            if kind == "t":
                # WRF restricts t_2 = theta - 300 (nest.py _raw_child_field).
                src = c.scratch(c.thp.shape, "partial_nest_theta")
                src[...] = c.thp + (c.thb if c.thb.ndim == 3 else c.thb[:, None, None])
                src -= _WRF_T0
            elif kind in diagnosed:
                # The parent's moment from the child's species, on the
                # child's grid (nest.py _mapped_child_field).
                from woof.core.microphysics_transition import (
                    launch_microphysics_edge_field)
                src = c.scratch(c.qv.shape, "partial_nest_mapped")
                launch_microphysics_edge_field(self.mixed_feedback[0], c, kind,
                                               out=src, coupled=False)
            else:
                src = cp.ascontiguousarray(getattr(c, name)[:k])
            copy_fcn(lower, src, reg, spec_zone=spec)
            if kind == "t":
                # Re-expressed against the parent's base theta over exactly
                # the cells copy_fcn wrote (nest.py _rebase_feedback_theta).
                ri_lo, ri_hi, rj_lo, rj_hi = feedback_parent_bounds(reg, spec_zone=spec)
                win = lower[:, rj_lo:rj_hi + 1, ri_lo:ri_hi + 1]
                win += _WRF_T0
                pthb = p.thb
                win -= (pthb[:k, rj_lo:rj_hi + 1, ri_lo:ri_hi + 1] if pthb.ndim == 3
                        else pthb[:k, None, None])
                lower[:, rj_lo:rj_hi + 1, ri_lo:ri_hi + 1] = win
            if sm:
                smoother(lower, reg, smooth_option=sm,
                         scratch=p.scratch(lower.shape, "partial_nest_smooth_" + kind))
            target[:k] = lower
        if self.balance is not None:
            self.balance.settle()
        ci_lo, ci_hi, cj_lo, cj_hi = i_lo, i_hi, j_lo, j_hi
        if sm:
            i0, j0, niw, njw = smoother_parent_window(reg_m)
            if niw > 0 and njw > 0:
                ci_lo, ci_hi = min(ci_lo, i0), max(ci_hi, i0 + niw - 1)
                cj_lo, cj_hi = min(cj_lo, j0), max(cj_hi, j0 + njw - 1)
        update_diagnostics(p, self.pcfg.hypsometric_opt,
                           window=(cj_lo, ci_lo, cj_hi - cj_lo + 1, ci_hi - ci_lo + 1))
        self.stats["feedbacks"] += 1
        self.stats["coupling_seconds"] += time.perf_counter() - t0


class ChildTop:
    """The child's interface as hooks of :func:`woof.core.dycore.step`
    (``partial_top=``; one object per child step)."""

    #: Stage reference offsets t* - t by RK stage, in units of the child dt.
    _STAR = (0.0, 1.0 / 3.0, 0.5)

    def __init__(self, nest: PartialNest, child_clock):
        if nest.parent_clock is None:
            raise PartialNestRefused("the partial child steps only after a FORCE")
        self.nest = nest
        self.into = nest._into(child_clock)
        self.pdt = float(nest.pcfg.dt)
        self.dt = float(nest.ccfg.dt)
        self.dtbc = child_clock.dtbc_launch_fp32
        self.fstar = 0.0

    def _fraction(self, offset_s: float) -> float:
        return self.into + float(offset_s) / self.pdt

    def admit(self, state, cfg, *, acoustic: bool) -> None:
        from woof import wrf_exact
        if state is not self.nest.child:
            raise PartialNestRefused("partial_top was handed another domain's state")
        if wrf_exact.ENABLED:
            raise PartialNestRefused("the partial child steps in the default build only")
        if not acoustic:
            raise PartialNestRefused("the partial child steps on the acoustic path")

    def stage_begin(self, istage: int) -> None:
        n = self.nest
        c, cfg, top, a, b = n.child, n.ccfg, n.top, n.a, n.b
        self.fstar = self._fraction(self._STAR[istage] * self.dt)
        ny, nx = cfg.ny, cfg.nx
        count = max(ny * (nx + 1), (ny + 1) * nx)
        _kernel_d4("nest_top_stage_forcing_fused")(
            _blocks(count), (_THREADS,),
            (a.om_k, b.om_k, a.adj, b.adj, a.th_k, b.th_k, a.ph_kp1, b.ph_kp1,
             a.u_k, b.u_k, a.v_k, b.v_k, c.w, c.php, c.phb, c.thp, c.thb,
             np.int32(c.thb.ndim == 3), np.int32(cfg.nz), np.int32(ny), np.int32(nx),
             DTYPE(self.fstar),
             top.ww_rf, top.adj_rf, top.t_above, top.pht_above,
             n.w_star, n.ph_star, n.u_above, n.v_above, n.theta_top))
        if n.species:
            from woof.core.partial_nest_dyn import time_interpolate
            time_interpolate(a.q, b.q, self.fstar, out=n.q_above)

    def stage_ww(self, ru, rv, istage: int):
        n = self.nest
        return calc_ww_top(n.child, n.ccfg, ru, rv, n.top.ww_rf, n.top.adj_rf,
                           nested_frame=True)

    def slow_tendencies(self, istage: int) -> None:
        n = self.nest
        c, cfg, top, iface = n.child, n.ccfg, n.top, n.iface
        cen = n.face_scheme != "upwind"
        # D2's add_top_face_flux for theta, u and v in one launch
        # (nest_top_face_flux_all; the child is nested: clamped edges).
        ny, nx = cfg.ny, cfg.nx
        _kernel_d4("nest_top_face_flux_all")(
            _blocks(max(ny * (nx + 1), (ny + 1) * nx)), (_THREADS,),
            (c.rth_t, n.theta_top, top.t_above, n.face_flux[""],
             c.ru_t, c.u, n.u_above, n.face_flux["x"],
             c.rv_t, c.v, n.v_above, n.face_flux["y"],
             top.ww_rf, c.rdnw, iface.fnm, iface.fnp, np.int32(cen),
             np.int32(1), np.int32(1), np.int32(cfg.nz), np.int32(ny), np.int32(nx)))
        n._top_zone(istage, self.dtbc)

    def acoustic_launch(self, dtau: float, coefficients, istage: int):
        n = self.nest
        c, cfg, top = n.child, n.ccfg, n.top
        n2 = cfg.ny * cfg.nx
        # dycore's emdiv filter reads MUDF from this slot.  The band's holds
        # the interface flux (advance_mu_th_top), and the mass above is
        # constant, so it is the whole column's tendency, as WRF's is.
        mudf = c.scratch(c.mup.shape, "acoustic_mudf") if cfg.emdiv > 0.0 else None
        top_launch = prepare_top_substep(
            c, cfg, dtau, coefficients, n.iface, top, mudf=mudf,
            theta_upwind=(n.face_scheme == "upwind"), nested_frame=True,
            predictor=n._predictor(dtau), w_top=n.w_top_coupled)
        coupled = n.w_top_coupled
        frame = n._frame_launch(dtau, coefficients[0])
        forcing = _kernel("nest_top_substep_forcing")
        a, b = n.a, n.b
        head = (a.om_k, b.om_k, a.w_k, b.w_k, a.ph_k, b.ph_k,
                a.om_kp1, b.om_kp1, a.p_k, b.p_k, a.adj, b.adj,
                top.ww_rf, top.adj_rf, n.w_star, n.ph_star, n.c_top)
        tail = (top.ww_pp, top.w_top, top.ph_top, top.ww_above,
                top.p_above, top.p_above_old, top.adj_pp, np.int32(n2))
        fstar = DTYPE(self.fstar)
        grid = _blocks(n2)
        counter = [0]

        def launch(*, first: bool) -> None:
            if first:
                counter[0] = 0
            sub = counter[0]
            # Every stage integrates its substeps from time t.
            f_new = DTYPE(self._fraction((sub + 1) * dtau))
            f_old = DTYPE(self._fraction(sub * dtau))
            forcing(grid, (_THREADS,), head + (f_new, f_old, fstar) + tail)
            if coupled is not None:
                _xp().divide(top.w_top, c.msft, out=coupled)
            top_launch(first=first)
            frame()
            counter[0] = sub + 1

        return launch

    def scalars_before(self, istage: int, ww_m) -> None:
        n = self.nest
        if not n.species:
            return
        c, cfg = n.child, n.ccfg
        n2 = cfg.ny * cfg.nx
        if n.holds_parent:
            # The parent has frozen the rain above, so the mean with it is half
            # of what the parent lifts out of the band, and the rest would be
            # made from nothing: an outgoing face carries the band's own value.
            cp, out = _xp(), ww_m[cfg.nz] < DTYPE(0.0)
            for i, name in enumerate(n.species):
                if name in ("qc", "qr"):
                    n.q_above[i] = cp.where(out, getattr(c, name)[cfg.nz - 1], n.q_above[i])
        kernel = _kernel_d4("nest_top_scalar_face_flux")
        for i, name in enumerate(n.species):
            kernel(_blocks(n2), (_THREADS,),
                   (getattr(c, name), n.q_above[i], ww_m, n.iface.fnm, n.iface.fnp,
                    n.q_flux[i], np.int32(cfg.nz), np.int32(n2)))

    def scalars_after(self, istage: int, dt_stage: float) -> None:
        n = self.nest
        if not n.species:
            return
        c, cfg = n.child, n.ccfg
        n2 = cfg.ny * cfg.nx
        kernel = _kernel_d4("nest_top_scalar_apply")
        for i, name in enumerate(n.species):
            if c.has_msf:
                # rk_update_scalar's tend *= msft, ahead of the apply.
                _xp().multiply(n.q_flux[i], c.msft, out=n.q_flux[i])
            if n.balance is not None and istage == len(self._STAR) - 1:
                n.balance.add(i, name, n.q_flux[i], dt_stage)
            kernel(_blocks(n2), (_THREADS,),
                   (getattr(c, name), n.q_flux[i], c.mub2d, c.mup, c.c1h, c.c2h,
                    c.rdnw, DTYPE(dt_stage), np.int32(cfg.nz), np.int32(n2)))


# ---------------------------------------------------------------------------
# construction and scheduling
# ---------------------------------------------------------------------------

def child_config(pcfg: RunConfig, band: PartialNestBand, **overrides) -> RunConfig:
    """The child's full-depth nested config (before truncation at ``k_top``)."""
    r = int(band.parent_grid_ratio)
    rt = int(band.parent_time_step_ratio)
    values = dict(nx=band.nx, ny=band.ny, dx=pcfg.dx / r, dy=pcfg.dy / r,
                  dt=float(np.float32(pcfg.dt) / np.float32(rt)),
                  specified=False, nested=True, grid_id=int(pcfg.grid_id) + 1,
                  spec_zone=1, relax_zone=4, spec_bdy_width=5)
    values.update(overrides)
    return dataclasses.replace(pcfg, **values)


def chain_experiment(root_cfg: RunConfig, bands_and_cfgs, *, run_seconds: float,
                     time_step: int, time_step_fract=(0, 1)):
    """The minimal :class:`woof.experiment.ExperimentConfig` whose schedule
    the clock walks: the root and one domain per ``(band, ccfg)``, each the
    previous one's child (the children's levels do not enter the
    schedule).  ``time_step_fract`` is WRF's ``(time_step_fract_num,
    time_step_fract_den)`` of the root step (a sub-second LES root)."""
    from datetime import datetime
    from woof.experiment import DomainConfig, ExperimentConfig, VerticalConfig
    root_run = dataclasses.replace(root_cfg, run_seconds=run_seconds, grid_id=1,
                                   output_interval_s=run_seconds,
                                   restart_interval_s=0.0)
    domains = [DomainConfig(grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1,
                            parent_grid_ratio=1, parent_time_step_ratio=1,
                            history_interval_s=run_seconds, run=root_run,
                            time_step=int(time_step),
                            time_step_fract_num=int(time_step_fract[0]),
                            time_step_fract_den=int(time_step_fract[1]))]
    for n, (band, ccfg) in enumerate(bands_and_cfgs):
        child_run = dataclasses.replace(ccfg, run_seconds=run_seconds, grid_id=n + 2,
                                        output_interval_s=run_seconds,
                                        restart_interval_s=0.0)
        domains.append(DomainConfig(
            grid_id=n + 2, parent_id=n + 1, i_parent_start=band.i_parent_start,
            j_parent_start=band.j_parent_start,
            parent_grid_ratio=band.parent_grid_ratio,
            parent_time_step_ratio=band.parent_time_step_ratio,
            history_interval_s=run_seconds, run=child_run, time_step=None))
    return ExperimentConfig(
        name="partial-nest-chain", start_time=datetime(2000, 1, 1),
        run_seconds=run_seconds,
        vertical=VerticalConfig(eta_levels=(), p_top=0.0, hybrid_opt=root_cfg.hybrid_opt,
                                etac=root_cfg.etac),
        projection=None, restart_interval_s=0.0, domains=tuple(domains))


def two_domain_experiment(pcfg: RunConfig, ccfg: RunConfig, band: PartialNestBand,
                          *, run_seconds: float, time_step: int,
                          time_step_fract=(0, 1)):
    """:func:`chain_experiment` for one band (D3's entry)."""
    return chain_experiment(pcfg, ((band, ccfg),), run_seconds=run_seconds,
                            time_step=time_step, time_step_fract=time_step_fract)


def run(nests, *, run_seconds: float, time_step: int,
        on_parent_step=None, on_child_step=None, root_step=None,
        time_step_fract=(0, 1)):
    """Drive a root and its partial chain (one :class:`PartialNest` or a
    coarse-to-fine sequence, each band the next one's parent) through
    :func:`woof.core.clock.execute_schedule`: a parent first, its child
    ``parent_time_step_ratio`` times per parent step, feedback last.
    ``on_parent_step(nest, clock)`` fires after the root's step (with the
    first band), ``on_child_step(nest, clock)`` after each band's step.
    ``root_step(state, cfg)`` steps the root (default
    :func:`woof.core.dycore.step`).  Returns the executor's report."""
    from woof.core import dycore
    from woof.core.clock import build_schedule, execute_schedule
    nests = (nests,) if isinstance(nests, PartialNest) else tuple(nests)
    for n in range(1, len(nests)):
        if nests[n].parent is not nests[n - 1].child:
            raise PartialNestRefused("a chain's band n must be band n-1's child")
    if any(n.holds_parent for n in nests):
        raise PartialNestRefused(
            "a band that holds its parent's microphysics (Kessler under Thompson "
            "with carry_fallout) steps through woof.core.model.execute_experiment")
    root = nests[0]
    exp = chain_experiment(root.pcfg, [(n.band, n.ccfg) for n in nests],
                           run_seconds=run_seconds, time_step=time_step,
                           time_step_fract=time_step_fract)
    schedule = build_schedule(exp)
    step_root = dycore.step if root_step is None else root_step

    def on_step(gid, clock):
        if gid == 1:
            t0 = time.perf_counter()
            root.snapshot(root.a)
            step_root(root.parent, root.pcfg)
            root.stats["parent_seconds"] += time.perf_counter() - t0
            if on_parent_step is not None:
                on_parent_step(root, clock)
            return
        nest = nests[gid - 2]
        if gid - 1 < len(nests):
            nests[gid - 1].snapshot(nests[gid - 1].a)
        nest.child_step(clock)
        if on_child_step is not None:
            on_child_step(nest, clock)

    def on_force(cid, pid, child_clock, parent_clock):
        nests[cid - 2].force(child_clock, parent_clock)

    def on_feedback(cid, pid, child_clock, parent_clock):
        nests[cid - 2].feedback()

    return execute_schedule(schedule, clocks=schedule.clock.clocks(), on_step=on_step,
                            on_force=on_force, on_feedback_commit=on_feedback)


class PartialNestCoupler:
    """The node coupler protocol of :func:`woof.core.model.execute_experiment`
    (``force``, the three-phase feedback, ``valid``) over one
    :class:`PartialNest` (:func:`woof.core.model.partial_nest_steppers`)."""

    def __init__(self, nest: PartialNest, surface=None, *, node):
        self.nest = nest
        #: The node's full-depth :class:`woof.core.nest.NestCoupler` on a real
        #: tree, whose surface, soil and carried-physics feedback (WRF
        #: Registry ``u`` rows: masked or averaged 2-D and soil carriers,
        #: no atmospheric level) the band runs after its own feedback below
        #: the interface, as a full-depth two-way nest does; ``None`` on the
        #: idealized tree (no land surface).
        self.surface = surface
        self.valid = False
        #: The band's node, as NestCoupler holds its own: a run resumed at
        #: its stop tick writes its receipt without a FORCE.
        self.child_node = node
        #: woof.core.nest_held's edge protocol: the parent's scheme is held
        #: on the levels and columns the band feeds back.
        self.holds_parent_microphysics = nest.holds_parent
        self.held_levels = slice(0, nest.k)
        self.registrations = {"m": nest.regs[""]}
        self.force_count = 0
        self.first_parent_ticks = self.last_parent_ticks = None
        self.first_parent_step = self.last_parent_step = None

    def force(self, node) -> None:
        self.nest.force(node.clock, node.parent.clock)
        if self.holds_parent_microphysics:
            from woof.core.nest_held import mark_rain
            mark_rain(self)
        node.clock.mark_force()
        ticks, step = int(node.parent.clock.ticks), int(node.parent.clock.step_count)
        if self.first_parent_ticks is None:
            self.first_parent_ticks, self.first_parent_step = ticks, step
        self.last_parent_ticks, self.last_parent_step = ticks, step
        self.force_count += 1
        self.valid = True

    def transition_receipt(self):
        """The edge's forcing coverage in :class:`woof.core.nest.NestCoupler`'s
        receipt words (woof.runtime._write_microphysics_transition_receipt
        checks one force per parent step).  The band carries every moist
        species its child holds, through its lateral frame and its
        interface, by name from the parent: one scheme on both, or a
        one-way mixed edge that maps exactly those species
        (:func:`mixed_scheme_transition`)."""
        from types import MappingProxyType
        node = self.child_node
        parent = node.parent
        parent_ticks = int(parent.clock.ticks)
        interval = int(parent.clock.step_ticks)
        start = (parent_ticks if self.first_parent_ticks is None
                 else int(self.first_parent_ticks) - interval)
        transition = self.nest.transition
        # A mixed edge records its species actions (ice and numbers dropped)
        # as the full-depth NestCoupler receipt does; one scheme keeps the
        # band's own words.
        edge = {} if transition is None else dict(transition.receipt())
        return MappingProxyType({
            **edge,
            "source_domain": int(parent.cfg.grid_id),
            "target_domain": int(node.cfg.grid_id),
            "requested_policy": str(getattr(node.cfg.run,
                                            "nest_microphysics_transition", "")),
            "effective_policy": (
                "partial-nest-band:every-moist-species"
                if self.nest.transition is None
                else "partial-nest-band:" + ("two-way:" if self.nest.mixed_feedback else "one-way:")
                + str(self.nest.transition.policy_id)),
            **({} if self.nest.mixed_feedback is None else {
                "feedback_policy": str(self.nest.mixed_feedback[0].policy_id),
                "feedback_diagnosed_species": list(self.nest.mixed_feedback[1]),
                "feedback_parent_kept_species": list(self.nest.mixed_feedback[2])}),
            "species": list(self.nest.species),
            # What the parent's cells still owe at the interface (kg; numbers: count).
            **({} if self.nest.balance is None else {"interface_water_owed": self.nest.balance.debt_kg()}),
            "observation_scope": "current_process_since_build_or_restore",
            "process_start_parent_ticks": start,
            "process_force_count": int(self.force_count),
            "parent_interval_ticks": interval,
            "final_parent_ticks": parent_ticks,
            "domain_start_ticks": int(node.clock.spec.start_ticks),
            "current_process_coverage_complete": (
                self.force_count == (parent_ticks - start) // interval),
            "first_parent_ticks": self.first_parent_ticks,
            "last_parent_ticks": self.last_parent_ticks,
            "first_parent_step": self.first_parent_step,
            "last_parent_step": self.last_parent_step,
            "parent_step_count": int(parent.clock.step_count),
            "force_count_matches_parent_steps": bool(
                (self.force_count == 0 and self.first_parent_step is None)
                or (self.force_count > 0
                    and self.force_count
                    == self.last_parent_step - self.first_parent_step + 1)),
        })

    def invalidate(self) -> None:
        """Classify the band's forcing INVALID on restore (NestCoupler's
        contract).  A tree checkpoint is taken at a root step boundary, where
        every interface plane, strip and lateral table has served its last
        child step: the parent's next step snapshots the start planes and
        the FORCE after it builds the rest, so none is stored
        (module docstring, "Restart")."""
        self.valid = False
        self.nest.invalidate_forcing()
        if self.surface is not None:
            self.surface.invalidate()

    def reset_restart_observation(self) -> None:
        """Begin a new forcing observation after a restore: the counters
        describe the current process (transition_receipt's scope)."""
        self.force_count = 0
        self.first_parent_ticks = self.last_parent_ticks = None
        self.first_parent_step = self.last_parent_step = None
        if self.surface is not None:
            self.surface.reset_restart_observation()

    def feedback_prepare(self, node, out) -> None:
        return None

    def feedback_commit(self, node) -> None:
        self.nest.feedback()
        if self.surface is not None and self.nest.band.feedback:
            self._surface_feedback(node)
        if self.holds_parent_microphysics:
            from woof.core.nest_held import deliver_rain
            if self.surface is None:
                self._rain_total(node)
            deliver_rain(self)

    def _rain_total(self, node) -> None:
        """RAINNC under a holding band without surface feedback (the
        idealized tree): the band's, as WRF feeds it back."""
        from woof.core.nest_interp import copy_fcn
        total = node.state.existing_scratch("mp_rainnc")
        target = node.parent.state.existing_scratch("mp_rainnc")
        if total is not None and target is not None:
            copy_fcn(target, total, self.registrations["m"],
                     spec_zone=node.cfg.run.spec_zone)

    def _surface_feedback(self, node) -> None:
        """The full-depth coupler's non-atmospheric feedback (its
        feedback_commit's surface block, start=False): Registry masked and
        integer carriers, the live surface/soil/physics inventory, then the
        surface-nest commit, each skipping what an earlier one restricted."""
        from woof.core.nest_physics_feedback import _carriers, feedback_physics
        from woof.core.surface_nests import commit_surface_feedback
        full, run = self.surface, node.cfg.run
        full._feedback_surface(full._surface_feedback_plan())
        done = set(full.surface_feedback_fields)
        # A carried physics field on the atmosphere's levels (h_diabatic and
        # the like) has the band's depth on the child and the column's on
        # the parent: not restricted (the band feeds back its feedback_fields
        # below the interface; module docstring, "Feedback").
        coarse, fine = _carriers(node.parent.state), _carriers(node.state)
        done.update(name for name, c in coarse.items()
                    if name in fine and getattr(c, "ndim", 0) == 3
                    and getattr(fine[name], "ndim", 0) == 3
                    and c.shape[0] != fine[name].shape[0])
        done.update(feedback_physics(full, node, skip_names=done))
        commit_surface_feedback(node.parent.state, node.state, run,
                                full.registrations["m"], spec_zone=run.spec_zone,
                                skip_names=done)

    def feedback_finalize(self, node) -> None:
        return None
