"""Height-dependent horizontal resolution: the partial-depth nest's column.

A finer horizontal grid covers a footprint of its parent from the surface up
to an interface level ``k_top`` only; above it the parent alone carries the
atmosphere (plans/sorted-mapping-hummingbird.md, Phase D).  The interface is
a level where WRF's hybrid coordinate is pure pressure -- at or above
``etac`` (``B = c3 = 0``) -- so its pressure ``p_i`` is one constant, and the
child is the parent's own discrete column cut there:

* the same eta levels below the interface, the same ``c1`` and ``c3``;
* its own top pressure ``p_i``, with the pressure-weighted coefficients
  re-expressed for it: ``c4' = c4 + c3*(p_i - p_top) + p_top - p_i`` and
  ``c2' = c2 + c1*(p_i - p_top)``;
* column mass ``mu' = mu - (p_i - p_top)`` (``p_s - p_i``).

Then ``c3'*mu' + c4' + p_i`` is the parent's ``c3*mu + c4 + p_top`` on every
shared level and ``c1*mu' + c2'`` is the parent's mass per unit eta
``c1*mu + c2``: below the interface the child's discrete equations are the
parent's, and the coordinate moves no word of a configuration that has no
partial nest.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

from woof.core.grid import VerticalCoord


class PartialNestRefused(ValueError):
    """A partial-depth nest the formulation cannot carry, named."""


def interface_pressure(parent: VerticalCoord, k_top: int) -> float:
    """``p_i``, the dry pressure of full level ``k_top`` -- a constant
    because the level is pure pressure (``c3f[k_top] == 0``)."""
    if parent.p_top is None or parent.c3f is None:
        raise PartialNestRefused("the parent coordinate has no finalized hybrid coefficients "
                                 "(make_base_state sets them with p_top)")
    nz = len(parent.znu)
    if not 1 <= k_top < nz:
        raise PartialNestRefused(f"the interface must be an interior full level of the parent "
                                 f"(1..{nz - 1}), not {k_top}")
    if float(parent.c3f[k_top]) != 0.0:
        raise PartialNestRefused(
            f"full level {k_top} (eta {float(parent.znw[k_top]):.4f}) is terrain-following "
            f"(B = {float(parent.c3f[k_top]):.3g}); a partial-depth nest's interface must be a "
            f"pure pressure level, at or above etac = {parent.etac}: raise the interface, "
            f"or set etac above {float(parent.znw[k_top]):.4f} (hybrid_opt = 2) on the "
            f"whole tree, since the band's parent shares the coordinate")
    return float(parent.c4f[k_top]) + float(parent.p_top)


def truncated_vertical_coord(parent: VerticalCoord, k_top: int) -> VerticalCoord:
    """The parent's coordinate below full level ``k_top`` as a column of its
    own, its top at the interface pressure (module docstring)."""
    p_i = interface_pressure(parent, k_top)
    shift = p_i - float(parent.p_top)
    full, half = slice(0, k_top + 1), slice(0, k_top)
    child = replace(
        parent,
        znw=parent.znw[full].copy(), znu=parent.znu[half].copy(),
        dnw=parent.dnw[half].copy(), rdnw=parent.rdnw[half].copy(),
        dn=parent.dn[half].copy(), rdn=parent.rdn[half].copy(),
        fnp=parent.fnp[half].copy(), fnm=parent.fnm[half].copy(),
        p_top=p_i,
        c1f=parent.c1f[full].copy(), c3f=parent.c3f[full].copy(),
        c1h=parent.c1h[half].copy(), c3h=parent.c3h[half].copy(),
        c2f=parent.c2f[full] + parent.c1f[full] * shift,
        c2h=parent.c2h[half] + parent.c1h[half] * shift,
        # (c4 + c3*shift + p_top) - p_i: zero at the interface itself,
        # where c3 = 0 and c4 + p_top is p_i.
        c4f=parent.c4f[full] + parent.c3f[full] * shift + float(parent.p_top) - p_i,
        c4h=parent.c4h[half] + parent.c3h[half] * shift + float(parent.p_top) - p_i,
    )
    return child


def child_column_mass(parent_mu, parent: VerticalCoord, k_top: int):
    """``mu' = mu - (p_i - p_top)``: the child's dry column mass over a
    column whose parent mass is ``parent_mu`` (any array module)."""
    return parent_mu - (interface_pressure(parent, k_top) - float(parent.p_top))


# ---------------------------------------------------------------------------
# D0/D4: partial child bands (a chain), and everything they cannot carry,
# refused by name
# ---------------------------------------------------------------------------

#: Deep convection is refused while the interface sits below this height
#: (plans/sorted-mapping-hummingbird.md D0): a deep-cumulus column would
#: reach through the child's top into a parent column the child cannot see.
DEEP_CUMULUS_MIN_INTERFACE_M = 12000.0

_BAND_KEYS = frozenset({
    "k_top", "parent_grid_ratio", "parent_time_step_ratio",
    "i_parent_start", "j_parent_start", "nx", "ny", "spec_levels",
    "relax_levels", "feedback", "smooth_option", "mass_correction",
    "feedback_fields", "allow_unstable_feedback", "carry_fallout"})

#: What a band may restrict onto its parent below the interface.  theta (with
#: the child's moist scalars) is the default.  phi is refused (below), and
#: mu, u and v need ``allow_unstable_feedback`` (:func:`refuse_unstable_feedback`).
FEEDBACK_FIELDS = ("t", "mu", "u", "v", "w")
DEFAULT_FEEDBACK_FIELDS = ("t",)
#: Fields whose feedback grew without limit in still air on the test grid.
UNSTABLE_FEEDBACK_FIELDS = ("mu", "u", "v")


@dataclass(frozen=True)
class PartialNestBand:
    """One partial-depth child band.

    The child covers parent cells ``i_parent_start .. i_parent_start +
    nx/ratio - 1`` (1-based, WRF's namelist meaning) from the surface to the
    parent's full level ``k_top``, a pure-pressure level.  Its top zone is
    ``spec_levels`` specified levels plus ``relax_levels`` relaxation levels
    below the interface (WRF's spec_zone and relax_zone - spec_zone, turned
    on their side); ``feedback`` 1 restricts the child's ``feedback_fields``
    (theta bringing the moist scalars with it) onto the parent below the
    interface each parent step with WRF's copy_fcn and, for ``smooth_option``
    1/2, its sm121/smdsm smoother.  ``mass_correction`` closes the parent's
    interface budget over the footprint.  ``carry_fallout`` gives the band
    the rain and ice its parent drops through the interface
    (:mod:`woof.core.partial_nest_fall`).

    Several bands form a CHAIN, listed coarse to fine: band ``n``'s parent is
    band ``n - 1`` (the root for the first); ``i/j_parent_start`` and the
    ratios are relative to that parent, and ``k_top`` counts the root's own
    levels (every band keeps the root's eta levels below its interface).
    """

    k_top: int
    parent_grid_ratio: int
    parent_time_step_ratio: int
    i_parent_start: int
    j_parent_start: int
    nx: int
    ny: int
    spec_levels: int = 1
    relax_levels: int = 5
    feedback: int = 1
    smooth_option: int = 0
    mass_correction: bool = True
    feedback_fields: tuple = DEFAULT_FEEDBACK_FIELDS
    #: A confirmation only: it changes no number, and no checkpoint identity
    #: holds it.
    allow_unstable_feedback: bool = False
    carry_fallout: bool = False
    #: Whether the configuration sets ``carry_fallout`` itself.  Not a field: it
    #: decides what a resume may keep and reaches no document or identity.
    fallout_set: ClassVar[bool] = False

    @property
    def relax_zone(self) -> int:
        """WRF's relax_zone: the specified levels plus the relaxation levels."""
        return int(self.spec_levels) + int(self.relax_levels)

    @property
    def strip_width(self) -> int:
        """The top strip's depth, ``bdy_width``'s relax_zone + 1 (the inner
        row the relaxation stencil reads below its last row)."""
        return self.relax_zone + 1


def band_from_table(table, *, where: str = "[partial_nest]",
                    geometry=None) -> PartialNestBand:
    """One band from a parsed table.  ``geometry`` supplies the placement
    keys (ratio, starts, extent) when the table sits on a domain that
    already declares them (the experiment loader's ``partial_nest`` key);
    the table may then not repeat them."""
    table = dict(table)
    unknown = set(table) - _BAND_KEYS
    if unknown:
        raise PartialNestRefused(f"unknown {where} keys {sorted(unknown)}")
    if geometry is not None:
        clash = set(table) & set(geometry)
        if clash:
            raise PartialNestRefused(
                f"{where} repeats {sorted(clash)}, which its domain already declares")
        table.update(geometry)
    missing = {"k_top", "parent_grid_ratio", "i_parent_start", "j_parent_start",
               "nx", "ny"} - set(table)
    if missing:
        raise PartialNestRefused(f"{where} is missing {sorted(missing)}")
    values = table
    values.setdefault("parent_time_step_ratio", values["parent_grid_ratio"])
    flags = {"mass_correction", "allow_unstable_feedback", "carry_fallout"}
    for key in _BAND_KEYS - flags - {"feedback_fields"}:
        if key in values:
            values[key] = int(values[key])
    for key in flags:
        if key in values:
            values[key] = bool(values[key])
    if "feedback_fields" in values:
        fields = values["feedback_fields"]
        if isinstance(fields, str):
            fields = [fields]
        values["feedback_fields"] = tuple(str(f) for f in fields)
    return PartialNestBand(**values)


def partial_nest_from_mapping(table) -> "tuple[PartialNestBand, ...] | None":
    """The ``[partial_nest]`` / ``[[partial_nest]]`` config entry as a chain
    of bands (coarse to fine), or ``None`` when absent.

    ``table`` is the parsed mapping (TOML or dict) -- one table for one band
    or a list of tables for a chain.  Unknown keys are refused, so a
    misspelt key cannot silently fall back to a default.
    """
    if table is None:
        return None
    tables = list(table) if isinstance(table, (list, tuple)) else [table]
    if not tables:
        return None
    return tuple(band_from_table(t, where=f"[[partial_nest]] #{i + 1}")
                 for i, t in enumerate(tables))


def validate_band_chain(bands, root_cfg, root_coord: VerticalCoord, *,
                        interface_heights_m=None, has_msf: bool = False,
                        interface_tops_m=None, damping_floor_m=None):
    """Validate a chain coarse to fine: :func:`validate_partial_nest` for
    each band, its footprint inside its parent's extent, and each finer
    interface below its parent band's top zone.  Returns the bands as a
    tuple.  ``interface_heights_m``: one per band (or ``None``), for the
    deep-cumulus rule; ``interface_tops_m`` (one per band) and
    ``damping_floor_m``, for damp_opt=3 on the root (validate_partial_nest)."""
    bands = tuple(bands)
    heights = (tuple(interface_heights_m) if interface_heights_m is not None
               else (None,) * len(bands))
    tops = (tuple(interface_tops_m) if interface_tops_m is not None
            else (None,) * len(bands))
    parent_nx, parent_ny = int(root_cfg.nx), int(root_cfg.ny)
    parent = None
    for n, band in enumerate(bands):
        validate_partial_nest(band, root_cfg, root_coord,
                              interface_height_m=heights[n], has_msf=has_msf,
                              interface_top_m=tops[n],
                              damping_floor_m=damping_floor_m)
        r = int(band.parent_grid_ratio)
        i0, j0 = int(band.i_parent_start), int(band.j_parent_start)
        if i0 < 1 or j0 < 1 or i0 - 1 + band.nx // r > parent_nx \
                or j0 - 1 + band.ny // r > parent_ny:
            raise PartialNestRefused(
                f"band {n + 1}'s footprint (parent cells {i0}..{i0 - 1 + band.nx // r}"
                f" x {j0}..{j0 - 1 + band.ny // r}) is not inside its parent "
                f"({parent_nx} x {parent_ny})")
        if parent is not None:
            if band.k_top >= parent.k_top:
                raise PartialNestRefused(
                    f"band {n + 1}'s interface (level {band.k_top}) must lie below "
                    f"its parent band's (level {parent.k_top}): the child's interface "
                    "planes read its parent's levels k_top and k_top + 1, which a "
                    "partial parent has only below its own interface")
            if band.k_top + 1 > parent.k_top - parent.relax_zone:
                raise PartialNestRefused(
                    f"band {n + 1}'s interface (level {band.k_top}) reaches into its "
                    f"parent band's top zone (levels {parent.k_top - parent.relax_zone}"
                    f"..{parent.k_top - 1}): its interface planes would be "
                    "relaxation-zone values, not the parent's own")
        parent_nx, parent_ny = int(band.nx), int(band.ny)
        parent = band
    return bands


def validate_partial_nest(band, parent_cfg, parent_coord: VerticalCoord, *,
                          interface_height_m: float | None = None,
                          has_msf: bool = False,
                          interface_top_m: float | None = None,
                          damping_floor_m: float | None = None):
    """Refuse, by name, every configuration one band does not carry.

    ``band`` may be a :class:`PartialNestBand`, a one-band sequence or
    ``None`` (no partial nest: returns ``None`` and touches nothing); a
    chain goes through :func:`validate_band_chain`.  ``interface_height_m``
    is the interface's lowest height above sea level (the deep-cumulus rule
    needs it whenever cumulus is on).  ``interface_top_m`` (its highest) and
    ``damping_floor_m`` (the lowest bottom of the parent's damp_opt=3 layer,
    ``z_top - zdamp`` over its columns) admit damp_opt=3 on the parent when
    the layer lies wholly above the interface; the child then runs without
    it (:func:`child_damp_opt`).  ``has_msf`` is accepted for its callers:
    map factors are carried (``partial_nest_run``, "Map factors").
    """
    from woof import wrf_exact
    if band is None:
        return None
    if isinstance(band, (list, tuple)):
        if len(band) != 1:
            raise PartialNestRefused(
                f"{len(band)} partial-nest bands: a chain is validated band by "
                "band against its own parent (validate_band_chain)")
        band = band[0]
    if wrf_exact.ENABLED:
        raise PartialNestRefused(
            "a partial-depth nest runs in the default arithmetic build only; this "
            "process is strict (GPUWM_WRF_EXACT=1)")
    k = int(band.k_top)
    interface_pressure(parent_coord, k)          # pure pressure, interior level
    if float(parent_coord.c1f[k]) != 0.0:
        raise PartialNestRefused(
            f"full level {k} is the etac level itself (c1 = dB/deta = "
            f"{float(parent_coord.c1f[k]):.3g} there): the interface's mass coupling "
            "must be the constant c2 alone, so it has to sit strictly above etac")
    if band.spec_levels < 1 or band.relax_levels < 1:
        raise PartialNestRefused("the top zone needs at least one specified and one "
                                 "relaxation level")
    if band.relax_zone + 2 > k:
        raise PartialNestRefused(
            f"the top zone ({band.spec_levels} specified + {band.relax_levels} "
            f"relaxation levels) does not fit below interface level {k}")
    if int(parent_cfg.damp_opt) == 3:
        if interface_top_m is None or damping_floor_m is None:
            raise PartialNestRefused(
                "damp_opt=3 measures its layer from the model top, which a partial-depth "
                "child does not have; its top zone is the relaxation zone (the "
                "parent keeps the layer only when it is known to lie above the "
                "interface)")
        if interface_top_m >= damping_floor_m:
            raise PartialNestRefused(
                f"damp_opt=3: the parent's damping layer reaches down to "
                f"{damping_floor_m:.0f} m and the interface rises to "
                f"{interface_top_m:.0f} m; lower the interface or zdamp")
    if int(getattr(parent_cfg, "cu_physics", 0)) != 0:
        if interface_height_m is None:
            raise PartialNestRefused(
                "deep cumulus is on and the interface height is unknown; the "
                f"interface must be above {DEEP_CUMULUS_MIN_INTERFACE_M:.0f} m")
        if interface_height_m < DEEP_CUMULUS_MIN_INTERFACE_M:
            raise PartialNestRefused(
                f"deep cumulus (cu_physics={parent_cfg.cu_physics}) with the "
                f"interface at {interface_height_m:.0f} m, below "
                f"{DEEP_CUMULUS_MIN_INTERFACE_M:.0f} m")
    r = int(band.parent_grid_ratio)
    if r < 2 or int(band.parent_time_step_ratio) < 1:
        raise PartialNestRefused("parent_grid_ratio must be >= 2 and "
                                 "parent_time_step_ratio >= 1")
    if band.nx % r or band.ny % r:
        raise PartialNestRefused(
            f"the child's extent {band.ny}x{band.nx} must be whole parent cells "
            f"at ratio {r} (the interface budget is kept per parent cell)")
    if band.feedback not in (0, 1) or band.smooth_option not in (0, 1, 2):
        raise PartialNestRefused("feedback must be 0/1 and smooth_option 0/1/2")
    fields = tuple(band.feedback_fields)
    if "ph" in fields or "phi" in fields:
        raise PartialNestRefused(
            "phi is not fed back below a partial interface: MEASURED, restricting "
            "the child's geopotential onto the parent grows a coupled mode at the "
            "interface (e-folding about 80 s at rest, with or without mu, theta "
            "or w alongside, with the lateral exclusion widened to 3 parent "
            "cells, the top zone excluded, or the interface mismatch spread over "
            "the column) -- partial_nest_run's 'w and phi' docstring")
    bad = set(fields) - set(FEEDBACK_FIELDS)
    if bad or len(set(fields)) != len(fields):
        raise PartialNestRefused(
            f"feedback_fields {fields!r}: each of {FEEDBACK_FIELDS} at most once")
    if parent_cfg.open_x or parent_cfg.open_y:
        raise PartialNestRefused("radiative-open parent boundaries are not carried")
    return band


def unstable_feedback(band, tree_feedback=1) -> tuple:
    """The fields of :data:`UNSTABLE_FEEDBACK_FIELDS` a two-way band returns;
    none where the band or the whole tree is one-way."""
    if not int(band.feedback) or not int(tree_feedback):
        return ()
    return tuple(f for f in band.feedback_fields if f in UNSTABLE_FEEDBACK_FIELDS)


def _growth(fields) -> str:
    return (f"returning {', '.join(fields)} from a partial-depth band to its "
            "parent can grow from rest until the forecast is useless.  Whether "
            "it does depends on the grid and on the height of the band's top, "
            "and it can take over an hour to show")


def refuse_unstable_feedback(experiment, route: str = "") -> None:
    """Refuse a two-way band that returns mu, u or v without
    ``allow_unstable_feedback``.  MEASURED in still air on the test grid: with
    u and v, bands with their top at level 21 or 27 ran away and one at 24
    grew over 4 h (at 29 it stayed quiet); with mu, those at 21, 24 and 27
    ran away.  u alone grows, v alone did not in 2 h.  Theta alone and w
    alone did not grow."""
    for dc in experiment.domains:
        band = dc.partial_nest
        if band is None or band.allow_unstable_feedback:
            continue
        fields = unstable_feedback(band, experiment.feedback)
        if fields:
            raise PartialNestRefused(
                f"{route + ': ' if route else ''}domain grid_id = {dc.grid_id}: "
                f"{_growth(fields)}.  Leave them out of the band's "
                "feedback_fields (the default is [\"t\"]), or set the band's "
                "allow_unstable_feedback = true to run it all the same")


def checkpoint_bands(restart):
    """``{grid_id: band table}`` of a checkpoint, or ``None`` where it cannot
    be read (the restart guard reads the same file and names what is wrong)."""
    from pathlib import Path

    from woof.io.restart import read_restart_header
    try:
        parts = read_restart_header(Path(restart))["experiment_fingerprint_components"]
        # A sealed-extension leg stores its experiment under another name.
        identity = parts.get("experiment_identity") or parts["experiment"]
        return {int(d["grid_id"]): d["partial_nest"] for d in identity["domains"]
                if d.get("partial_nest") is not None}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def keep_checkpoint_feedback(experiment, restart):
    """The experiment a resume runs: a band that already returned mu, u or v
    when the checkpoint was written goes on without
    ``allow_unstable_feedback``, and the log says what it risks."""
    if restart is None or not any(
            dc.partial_nest is not None and not dc.partial_nest.allow_unstable_feedback
            and unstable_feedback(dc.partial_nest, experiment.feedback)
            for dc in experiment.domains):
        return experiment
    from dataclasses import replace

    from woof.explain import warn
    stored = checkpoint_bands(restart) or {}
    domains = []
    for dc in experiment.domains:
        band, was = dc.partial_nest, stored.get(int(dc.grid_id))
        if band is not None and was is not None and not band.allow_unstable_feedback:
            fields = unstable_feedback(band, experiment.feedback)
            if fields and int(was.get("feedback", 1)) \
                    and set(fields) <= set(was.get("feedback_fields", ())):
                warn(f"domain grid_id = {dc.grid_id}: {restart} was written by a run "
                     f"with this feedback and the resumed run keeps it: {_growth(fields)}.  "
                     "A new forecast needs the band's allow_unstable_feedback = true.")
                dc = replace(dc, partial_nest=replace(band, allow_unstable_feedback=True))
        domains.append(dc)
    return replace(experiment, domains=tuple(domains))


def band_holds_parent(band, parent_cfg, child_cfg) -> bool:
    """Whether the parent's microphysics is held under this band: a two-way
    Kessler band under Thompson that takes the parent's falling rain and ice
    (``carry_fallout``) and leaves it its own ice (``nest_keeps_parent_ice``)."""
    return ((int(child_cfg.mp_physics), int(parent_cfg.mp_physics)) == (1, 8)
            and bool(int(band.feedback)) and "t" in tuple(band.feedback_fields)
            and bool(band.carry_fallout)
            and bool(getattr(child_cfg, "nest_keeps_parent_ice", False)))


def two_way_kept_ice_note(band, parent_cfg, child_cfg):
    """``(sentence, why)`` for a two-way Kessler band under Thompson, else
    ``None``.  The parent keeps its ice under such a band
    (partial_nest_run, "A different scheme in the band")."""
    if (int(child_cfg.mp_physics), int(parent_cfg.mp_physics)) != (1, 8) \
            or not int(band.feedback) or "t" not in tuple(band.feedback_fields) \
            or band_holds_parent(band, parent_cfg, child_cfg):
        return None
    return (
        "this two-way band runs Kessler (mp_physics = 1) under a Thompson "
        "parent (mp_physics = 8). Do not use it where cloud or rain in the "
        "band can be colder than 0 C: the parent freezes that water every "
        "step and the band puts it back, so water is created and the parent "
        "can blow up. In deep convection set " + (
            "nest_keeps_parent_ice = true on the band" if band.carry_fallout
            else "the band's carry_fallout = true") +
        " or its feedback = 0, or run the parent's scheme in the band.",
        "the parent keeps its own ice, snow and graupel under the band while "
        "the band's feedback overwrites its liquid water and temperature.")


def child_damp_opt(parent_cfg) -> int:
    """The damp_opt a band's child runs: 0 under a damp_opt=3 parent (whose
    layer :func:`validate_partial_nest` placed above the interface, so the
    child's column holds none of it; the parent's own levels there keep
    it), else the parent's own."""
    damp = int(getattr(parent_cfg, "damp_opt", 0))
    return 0 if damp == 3 else damp
