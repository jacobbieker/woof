"""Opt-in coarser members with a full-resolution control.

``[ensemble] member_dx_factor = k`` runs the roster's first member (the
control) on the configured root grid and every other member on one coarser
root grid with the same projection and footprint:

* ``dx`` (and ``dy``) times ``k``;
* ``nx' = ceil((nx - 1) / k) + 1`` mass points (``ny'`` likewise), so the
  coarse mass points span at least the control's, centred on the same
  reference point;
* the root time step (``time_step`` plus its fraction) times ``k``.

The coarse configuration is written once per member by the recipe door, and
every coarse member of one trajectory binds the same preparation key, so the
coarse grid is prepared once and shared (:mod:`woof.ensemble.recipe_door`).

Ensemble products need every member on one grid. Each coarse member is
diagnosed on its own grid (rain counters, accumulations, visibility, wind
speed and reflectivity composites keep their native words), and the
diagnosed surface planes are then interpolated BILINEARLY onto the control
grid before they join the control's product spool and the member
diagnostic archive. Bilinear is the right operator for this direction:
every coarse cell is larger than a control cell, so the interpolation only
up-samples and cannot alias; a conservative remap would put the same coarse
value into every control cell it covers and add blockiness without adding
information. The interpolation is separable (both grids share one
projection plane with parallel axes; :class:`CoarseMemberRegrid` checks it)
and runs as row and column gathers plus linear blends in the array module
of the run, so the planes never leave the device.

Without ``member_dx_factor`` nothing here is imported and no member, grid,
preparation or product changes.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math

import numpy as np

#: Largest accepted factor. 3 km members at 24 km would no longer be
#: convection permitting; beyond that the option is a different ensemble.
MAX_FACTOR = 8
#: The control member's roster position.
CONTROL_POSITION = 0
SCHEMA = "woof-ensemble-coarse-members.v1"
REGRID_METHOD = "bilinear (separable; coarse member diagnostics up-sampled onto the control grid)"


def validate(value, *, members, recipe):
    """The checked factor, or a ValueError naming what is wrong."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("member_dx_factor must be an integer of at least 2")
    factor = int(value)
    if not 2 <= factor <= MAX_FACTOR:
        raise ValueError(f"member_dx_factor must be between 2 and {MAX_FACTOR}; got {factor}")
    if int(members) < 2:
        raise ValueError("member_dx_factor needs at least two members: the control and one coarse member")
    if recipe is None:
        raise ValueError("member_dx_factor needs an ensemble recipe (for example recipe = \"surface-state\"): "
                         "each coarse member is prepared through the recipe door on its own grid")
    if recipe == "wofs":
        raise ValueError("member_dx_factor does not apply to the wofs recipe, whose members are nested "
                         "parent/child ladders; coarsen its parent in the configuration instead")
    return factor


def coarse_extent(points, factor):
    """Mass points of the coarse axis that span the control axis."""
    points = int(points)
    if points < 2:
        raise ValueError("member_dx_factor needs at least two mass points on each axis")
    return math.ceil((points - 1) / factor) + 1


def coarse_configuration(raw, factor):
    """``raw`` (a member's config tables) with its root grid coarsened by ``factor``.

    Refuses nested configurations: a child's parent_grid_ratio and placement
    are tied to the parent grid, and dropping or re-placing children is a
    different design.
    """
    domains = raw.get("domain")
    if not isinstance(domains, list) or len(domains) != 1:
        raise ValueError("member_dx_factor coarsens a single-domain root grid; this configuration has "
                         f"{0 if not isinstance(domains, list) else len(domains)} [[domain]] tables")
    changed = deepcopy(raw)
    domain = changed["domain"][0]
    for key in ("nx", "ny", "dx", "time_step"):
        if key not in domain:
            raise ValueError(f"member_dx_factor needs the root [[domain]] {key}")
    domain["nx"] = coarse_extent(domain["nx"], factor)
    domain["ny"] = coarse_extent(domain["ny"], factor)
    for key in ("dx", "dy"):
        if key in domain:
            domain[key] = type(domain[key])(domain[key] * factor)
    domain["time_step"] = int(domain["time_step"]) * factor
    if int(domain.get("time_step_fract_num", 0) or 0):
        domain["time_step_fract_num"] = int(domain["time_step_fract_num"]) * factor
    return changed


def grid_receipt(experiment):
    domain = experiment.domains[0]
    run = domain.run
    return {"nx": int(run.nx), "ny": int(run.ny), "dx_m": float(run.dx),
            "time_step_s": float(getattr(run, "dt", 0.0) or 0.0)}


def _axis(positions, extent, name):
    """Lower index and weight for fractional 1-based positions on one axis."""
    positions = np.asarray(positions, dtype=np.float64) - 1.0
    clamped = np.clip(positions, 0.0, extent - 1.0)
    outside = float(np.max(np.abs(positions - clamped))) if positions.size else 0.0
    lower = np.minimum(np.floor(clamped).astype(np.int64), extent - 1)
    weight = clamped - lower
    upper = np.where(weight > 0.0, np.minimum(lower + 1, extent - 1), lower)
    return lower.astype(np.int32), upper.astype(np.int32), weight.astype(np.float32), outside


class CoarseMemberRegrid:
    """Bilinear interpolation of coarse-grid surface planes onto the control grid.

    ``source_grid`` and ``target_grid`` are the members' projection grids
    (:class:`woof.static.projection.ProjectedGrid`). Each control mass point
    is located on the coarse grid with ``source_grid.latlon_to_ij``. The
    mapping must be separable to ``SEPARABLE_TOLERANCE`` coarse cells.
    Control points beyond the outermost coarse mass point (at most half a
    coarse cell with the extent rule above) take the edge value.
    """

    SEPARABLE_TOLERANCE = 1e-4

    def __init__(self, source_grid, target_grid, *, array_module):
        self.xp = array_module
        target_latitude, target_longitude = (np.asarray(value, dtype=np.float64)
                                             for value in target_grid.latlon_mass())
        x, y = source_grid.latlon_to_ij(target_latitude, target_longitude)
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        source_ny, source_nx = (int(source_grid.e_sn) - 1, int(source_grid.e_we) - 1)
        columns, rows = x[0, :], y[:, 0]
        departure = max(float(np.max(np.abs(x - columns[None, :]))),
                        float(np.max(np.abs(y - rows[:, None]))))
        if departure > self.SEPARABLE_TOLERANCE:
            raise ValueError("coarse member grid is not axis-aligned with the control grid "
                             f"(departure {departure:.3g} cells); bilinear regrid needs one projection plane")
        self.source_shape = (source_ny, source_nx)
        self.target_shape = tuple(target_latitude.shape)
        i0, i1, wx, outside_x = _axis(columns, source_nx, "x")
        j0, j1, wy, outside_y = _axis(rows, source_ny, "y")
        self.edge_extrapolation_cells = max(outside_x, outside_y)
        self.separable_departure_cells = departure
        xp = array_module
        self._rows = (xp.asarray(j0), xp.asarray(j1), xp.asarray(wy[:, None]), xp.asarray((1 - wy)[:, None]))
        self._columns = (xp.asarray(i0), xp.asarray(i1), xp.asarray(wx[None, :]), xp.asarray((1 - wx)[None, :]))
        self.target_latitude = np.asarray(target_latitude, dtype=np.float32)
        self.target_longitude = np.asarray(target_longitude, dtype=np.float32)

    def __call__(self, plane):
        """One float32 plane on the control grid (a new array)."""
        xp = self.xp
        plane = xp.asarray(plane, dtype=np.float32)
        if tuple(plane.shape) != self.source_shape:
            raise ValueError(f"coarse member plane {tuple(plane.shape)} is not on the coarse grid {self.source_shape}")
        j0, j1, wy, vy = self._rows
        rows = plane[j0] * vy + plane[j1] * wy
        i0, i1, wx, vx = self._columns
        return xp.ascontiguousarray(rows[:, i0] * vx + rows[:, i1] * wx)

    def receipt(self):
        return {"source_shape": list(self.source_shape), "target_shape": list(self.target_shape),
                "separable_departure_cells": self.separable_departure_cells,
                "edge_extrapolation_cells": self.edge_extrapolation_cells}


def session_regrids(factor, member_order, member_inputs_by_id, *, array_module):
    """The per-member regrids for a session, and its receipt.

    The control is the roster's first member. Members on the control grid
    need no regrid. Every other member must be on one coarse grid whose
    spacing is ``factor`` times the control's.
    """
    control = member_order[CONTROL_POSITION]
    control_inputs = member_inputs_by_id[control]
    control_grid = control_inputs.grid
    control_dx = float(control_grid.dx)
    regrids, shared, coarse_members, coarse_experiment = {}, {}, [], None
    for member in member_order:
        if member == control:
            continue
        prepared = member_inputs_by_id[member]
        grid = prepared.grid
        if abs(float(grid.dx) - factor * control_dx) > 1e-6 * control_dx:
            raise ValueError(f"member {member} runs at dx {float(grid.dx):g} m, not member_dx_factor "
                             f"{factor} times the control's {control_dx:g} m")
        key = (float(grid.dx), int(grid.e_we), int(grid.e_sn))
        if key not in shared:
            shared[key] = CoarseMemberRegrid(grid, control_grid, array_module=array_module)
        regrids[member] = shared[key]
        coarse_members.append(member)
        coarse_experiment = prepared.experiment
    if len(shared) != 1:
        raise ValueError("member_dx_factor members must share one coarse grid")
    regrid = next(iter(shared.values()))
    receipt = {"schema": SCHEMA, "member_dx_factor": int(factor), "control_member": control,
               "coarse_members": coarse_members,
               "control_grid": grid_receipt(control_inputs.experiment),
               "member_grid": grid_receipt(coarse_experiment),
               "regrid_method": REGRID_METHOD,
               "products_grid": "control",
               "native_diagnostics": "rain counters, accumulations, visibility, wind speed and "
                                     "reflectivity composites are diagnosed on the coarse grid before the regrid",
               "regrid": regrid.receipt()}
    return regrids, receipt


def member_memory_model(estimates, external, allocator_margin, *, inventory_id):
    """The ordinary one-member memory model of a coarse member.

    ``estimates`` are the coarse members' preflight estimates. Their forecast
    envelope replaces the control's; ``external`` (the collector's product
    buffers, which include the control-grid spools the coarse members feed)
    and ``allocator_margin`` are the session's, unchanged.
    """
    from woof.ensemble.admission import EnsembleMemoryModel, MemoryComponent, ordinary_memory_model_from_estimate
    originals = [ordinary_memory_model_from_estimate(value, inventory_id=inventory_id) for value in estimates]
    if not originals:
        raise ValueError("member_dx_factor needs at least one coarse member to price")
    forecast = originals[0].components
    if len(originals) > 1:
        forecast = (MemoryComponent("ordinary_variant_forecast_peak", "forecast",
            fixed_bytes=max(value.required_bytes(1) for value in originals), basis="envelope",
            evidence="maximum original full forecast envelope over every coarse member configuration"),)
    return EnsembleMemoryModel(tuple(forecast) + tuple(external), allocator_margin, inventory_id)


def memory_receipt(cards, model, member_models, packing):
    """Per-card control and coarse-member reservations and the members that fit, before and after."""
    rows = []
    for card in cards:
        control = (model[card.device_id] if isinstance(model, Mapping) else model).required_bytes(1)
        member = control if member_models is None else member_models[card.device_id].required_bytes(1)
        default_fit = card.available_bytes // max(1, control)
        fit = default_fit if control > card.available_bytes else 1 + (card.available_bytes - control) // max(1, member)
        rows.append({"device_id": card.device_id, "available_bytes": card.available_bytes,
                     "control_member_required_bytes": control, "coarse_member_required_bytes": member,
                     "members_that_fit_at_control_pricing": int(default_fit),
                     "members_that_fit": int(fit if member_models is not None else default_fit)})
    return {"coarse_members_priced_on_their_grid": member_models is not None,
            "max_ordinary_members_per_device": getattr(packing, "max_ordinary_members_per_device", None),
            "cards": rows}


__all__ = ["CONTROL_POSITION", "CoarseMemberRegrid", "MAX_FACTOR", "REGRID_METHOD", "SCHEMA",
           "coarse_configuration", "coarse_extent", "grid_receipt", "member_memory_model", "memory_receipt",
           "session_regrids", "validate"]
