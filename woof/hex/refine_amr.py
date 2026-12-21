"""In-run adaptive mesh refinement on the hex Voronoi mesh: the ``[hex_amr]`` table, its refusals and arm-time checks.

THE GAP THIS FILLS: ``[hex_refine]`` (:mod:`woof.hex.refine_policy`) moves the run's ONE refined region onto a
storm.  It cannot add a second refined area, and it cannot grow or shrink one.  Option C of the design note
(``hex-amr-design.md``) does that inside one run: a patch of cells is regenerated at a finer (or coarser)
spacing, every generator outside the patch is kept bit for bit, and the state is carried across by the
conservative zone remap.

This module is phases C0 and C0b: the grammar, the refusals, the arm-time capacity check, and the arm-time length
pins.  Nothing here generates a patch, touches a field or opens a device.  A run with no ``[hex_amr]`` table
never imports it.

THE TABLE (the condition keys -- ``area``, ``when``, ``earliest``, ``latest``, ``cadence_s``, ``sustain_looks``,
``cooldown_s``, ``priority`` -- mean what they mean in ``[hex_nests]`` and ``[hex_refine]``, and are resolved by
the same functions)::

    [hex_amr]
    dx_min_km      = 3.0      # finest spacing any patch may reach; fixed for the run (ladder, dt, len_disp)
    max_cells      = 600000   # device capacity in cells; arrays are allocated for this at arm time
    max_patches    = 4        # live patches at once
    transition_cells = 32     # cells per factor of 2 in a patch's ramp (the AMR warn bound; refused below 24)
    near_miss_margin = 0.1    # look rows flag a candidate within this fraction of its threshold (schedule near_miss)
    card           = "rtx-a6000"   # optional: refuse at arm if max_cells does not fit the card (+15 % for the adapt)
    budget_mib     = 46000    # optional: the card budget to size against (default: the card's addressable memory)
    velocity_remap = "cell"   # "cell" (the moving runs' remap) or "psichi" (vorticity/divergence carried)
    remap_order    = 1        # 1, or 2 (limited second-order remap on refinement, opt-in)
    release_fraction      = 0.6   # a patch is released below release_fraction x the refine value
    release_sustain_looks = 3
    min_dwell_s    = 3600
    cooldown_s     = 1800
    margin_km      = 0        # 0: twice the transition width at the patch spacing
    follow         = true     # a live patch whose object moves becomes a move of that patch
    follow_km      = 0        # 0: half the patch size
    priority       = "biggest"
    cadence_s      = 900
    sustain_looks  = 2
    patch          = { dx_km = 3.0, size_km = 600 }
    area           = { box = { south = 20, north = 45, west = -110, east = -70 } }

    [[hex_amr.when]]
    all = [ { field = "refl", op = ">=", value = 40, object_km2 = 400 } ]

COARSENING BELOW THE BASE (C0b; design note §15): quiet areas thin past the base spacing up to ``dx_max_km``
and return to the base when conditions do.  ``patch`` is optional when ``quiet`` is given::

    dx_max_km = 60.0          # largest spacing anywhere (the coarsening floor)

    [hex_amr.quiet]
    dx_km          = 60.0     # target spacing of a quiet patch, <= dx_max_km
    min_size_km    = 0        # 0: three ramp widths (a ramp each side and an interior as wide)
    sustain_looks  = 4
    release_fraction      = 0.6   # re-refine to the base at I >= value / release_fraction
    release_sustain_looks = 2
    min_dwell_s    = 10800
    cooldown_s     = 3600
    area           = { box = { south = -40, north = 0, west = -160, east = -90 } }   # optional

    [[hex_amr.quiet.when]]    # every test is a "field stays below": op "<" or "<="
    all = [ { field = "refl", op = "<", value = 10 } ]

REFUSED BY NAME (user decision D4, 2026-12-20), before any preparation:

* exact mode (``--physics-mode exact``): AMR has no MPAS v8.4.2 counterpart; per-mesh oracle coverage comes from
  epoch replay (gate G4) instead;
* acoustic LTS (``config_local_timestep``): AMR runs on the active full-step route, as moving segments do;
* multi-host MPI;
* ``adaptive_dt``: the macro step is fixed at arm time from ``dx_min``;
* ``[hex_nests]`` together with ``[hex_amr]`` (until the nest-in-AMR stage);
* coarsening past ``CONVECTION_PERMITTING_KM`` with the cumulus scheme off (a convection-permitting base thinned
  to a grid that needs parameterised convection);
* a quiet ``area`` or ``min_size_km`` smaller than the two ramps a quiet patch needs to reach ``dx_km``.

THE LENGTH AUDIT (C0; ``woof/hex`` read on origin/main 47ec4b1c4).  Every hex coefficient that reads a mesh length
reads either a per-cell/per-edge field, which a patch re-derives for its own rows, or one of these GLOBAL scalars,
which would change everywhere the moment a patch arrived unless held at arm time:

* ``nominalMinDc`` and ``config_len_disp`` (``config_len_disp = 0`` resolves to ``nominalMinDc``,
  ``mixing.resolve_config_len_disp``): Smagorinsky length and ceiling, del4 ``visc4*L^3``, 3-D divergence damping,
  the GSL scalar filter, the LES filter length, and the scale-aware physics' column ``dx = L / meshDensity**0.25``
  (GF, MYNN, Tiedtke, KF, GWDO, UGWP orographic, the radiation/cloud-fraction dx).  PIN: every epoch carries
  ``nominalMinDc = dx_min`` (as the moving member carries its source's), and ``config_len_disp`` stays 0 or equals
  it.  :func:`check_epoch` refuses an epoch that does not.
* ``meshDensity`` normalisation: rw-mpas writes ``(finest / h)**4``, normalised to the spec's finest spacing, and
  GWDO refuses a cell above 1.  PIN: every epoch's density is normalised to ``dx_min``, so no cell exceeds 1 and a
  far-field cell's density never changes when a finer patch appears.  A patch finer than ``dx_min`` is refused.
* ``min(dcEdge)``: the dt/Courant admission, the convection admission, the LTS geometric ladder and the regional
  mesh-class key.  PIN: dt and the convection decision are admitted against ``dx_min`` at arm; the LTS ladder is
  re-admitted per epoch with ``reference_spacing_m`` and the far field ``pinned``
  (:func:`woof.hex.fullstep_lts_admission.admit_mesh_rates`).
* ``sqrt(mean(areaCell))``: the ArWen GFS v17 drag row (a variable mesh already takes per-cell rows) and the
  lightning diagnostic.  PIN: the arm-time value (:func:`arm_pins` ``mean_spacing_m``).
* ``max(meshDensity)`` in the MPAS-Ocean del2/del4 scaling (coupled ocean, C9).  PIN: the arm-time normaliser.

Setup-time caches that hold these per mesh and must be rebuilt at an epoch change (C5): the fast del2/del4 scaling
cache keyed by array pointers (``cuda_horizontal_fast_v841``), the driver's scalar eddy scaling and fused
divergence-damping spec (``cuda_driver``), the convection decision made at bind, the column ``dx`` arrays, and the
CUDA subcycle graphs.  No corrected-mode row carries a per-mesh precomputed table (corrections are arithmetic
switches by finding id); this was read for the dycore and transport files, not row by row in
``mpasphys/driver_v842``.

``transition_cells``: the design note's first guess was 8 cells per factor of 2 (about 9 %/cell), but the mesh
door refuses any requested ramp steeper than ``refuse_above_percent_per_cell`` in ``mesh-sizing.json`` (3.06 %/cell,
twice the published x4.163842 ramp).  AMR measured its own bounds (hex-amr-design
16.1): the default is 32 cells per doubling (2.19 %/cell) and the floor is 24 (2.93 %/cell), provisional until the C4
jolt run.  The mesh door's 1.53/3.06 %/cell stay for non-AMR mesh requests.
"""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import nest_triggers as nt

TABLE = "hex_amr"
SCHEMA = "gpuwm-hex.amr.v1"
#: Mesh, condition and policy keys; anything else is refused by name.
KEYS = frozenset({
    "dx_min_km", "max_cells", "max_patches", "transition_cells", "card", "budget_mib", "velocity_remap",
    "remap_order", "release_fraction", "release_sustain_looks", "min_dwell_s", "cooldown_s", "margin_km", "follow",
    "follow_km", "priority", "cadence_s", "sustain_looks", "earliest", "latest", "patch", "area", "when",
    "dx_max_km", "quiet", "near_miss_margin",
})
PATCH_KEYS = frozenset({"dx_km", "size_km"})
QUIET_KEYS = frozenset({"dx_km", "min_size_km", "sustain_looks", "release_fraction", "release_sustain_looks",
                        "min_dwell_s", "cooldown_s", "area", "when"})
QUIET_DEFAULTS = {"min_size_km": 0.0, "sustain_looks": 4, "release_fraction": 0.6, "release_sustain_looks": 2,
                  "min_dwell_s": 10800.0, "cooldown_s": 3600.0}
QUIET_OPS = ("<", "<=")
#: Spacing past which a run with no cumulus scheme is no longer convection-permitting (the grey zone's top).
CONVECTION_PERMITTING_KM = 10.0
CUMULUS_OFF = ("off", "none", "", "false", "no", "0")
#: ``[hex_nests]`` keys that start a separate nest, and ``[hex_refine]`` keys of the one moving region.
FOREIGN_KEYS = {"nest": "[hex_nests]", "max_live": "[hex_nests]", "lead_back_s": "[hex_nests]",
                "hold": "[hex_nests]", "release": "[hex_refine]", "release_looks": "[hex_refine]",
                "max_firings": "[hex_refine]"}
VELOCITY_REMAPS = ("cell", "psichi")
REMAP_ORDERS = (1, 2)
PRIORITIES = ("biggest", "nearest")
DEFAULTS = {
    "max_patches": 4,
    "transition_cells": None,
    "card": None,
    "budget_mib": None,
    "velocity_remap": "cell",
    "remap_order": 1,
    "release_fraction": 0.6,
    "release_sustain_looks": 3,
    "min_dwell_s": 3600.0,
    "cooldown_s": 1800.0,
    "margin_km": 0.0,
    "follow": True,
    "follow_km": 0.0,
    "priority": "biggest",
    "cadence_s": 900.0,
    "sustain_looks": 2,
    "earliest": 0.0,
    "latest": None,
    "dx_max_km": None,
    "quiet": None,
    "near_miss_margin": 0.1,
}
EXACT_MODE = "exact"
#: The old and the new epoch are both resident during an adapt: the +15 % measured for moves (54 -> ~62 GB).
ADAPT_RESIDENT_FACTOR = 1.15
#: ``nominalMinDc`` against ``dx_min``: the static builder's own cross-check (rw-mpas ``static_builder.rs``).
NOMINAL_RTOL = 1.0e-3
#: ``meshDensity`` is stored in FP32 at some writers; a cell at ``dx_min`` may read 1 + a few ulp.
DENSITY_CEILING = 1.0 + 8.0 * float(np.finfo(np.float32).eps)


class AmrRefusal(nt.NestTriggerRefusal):
    """A ``[hex_amr]`` request (or an epoch) this module will not arm."""


def ramp_km(dx_from_km: float, dx_to_km: float, cells: int) -> float:
    """Width of a ramp from ``dx_from_km`` to ``dx_to_km`` at ``cells`` per doubling (either direction).

    Returns: the sum of the ramp cells' spacings, starting at the finer end; at least one doubling.
    """

    fine, coarse = sorted((float(dx_from_km), float(dx_to_km)))
    doublings = max(1.0, math.log2(coarse / fine))
    n = int(math.ceil(int(cells) * doublings))
    growth = 2.0 ** (1.0 / int(cells))
    return fine * (growth ** n - 1.0) / (growth - 1.0)


def ladder_max_rate(dx_min_km: float, dx_max_km: float | None, cap: int = 8) -> int:
    """Largest dyadic LTS rate the arm-time ladder needs: <= dx_max / dx_min and <= ``cap``."""

    if dx_max_km is None:
        return int(cap)
    ratio = float(dx_max_km) / float(dx_min_km)
    rate = 1
    while rate * 2 <= ratio * (1.0 + 1.0e-9) and rate * 2 <= int(cap):
        rate *= 2
    return rate


def doubling_cells(percent_per_cell: float) -> int:
    """Cells a ramp needs per factor of 2 in spacing at ``percent_per_cell`` change between neighbours."""

    return int(math.ceil(math.log(2.0) / math.log1p(float(percent_per_cell) / 100.0)))


#: AMR's own ramp bounds, cells per doubling (hex-amr-design 16.1: 2.19 and 2.93 %/cell); the mesh door keeps its own.
AMR_WARN_CELLS = 32
AMR_REFUSE_CELLS = 24


def _ramp_bounds(sizing: Any | None = None) -> tuple[int, int]:
    return AMR_WARN_CELLS, AMR_REFUSE_CELLS


def resolve(raw: Mapping[str, Any], *, start: datetime | None = None, physics_mode: str | None = None,
            local_timestep: bool = False, mpi_hosts: int = 1, adaptive_dt: bool = False,
            nests_armed: bool = False, fields: Mapping[str, Mapping[str, Any]] | None = None,
            sizing: Any | None = None, background_km: float | None = None,
            cumulus: str | None = None) -> dict[str, Any]:
    """The ``[hex_amr]`` table with defaults filled in and every key checked, or an :class:`AmrRefusal` by name.

    The run-level refusals come first, so a request that can never arm says why before any key is read.
    ``background_km`` (the base mesh's coarsest spacing, when known) sizes the patch's ramp over every doubling
    from the patch spacing to it; without it the fit check and the ``margin_km`` default take one doubling, a
    floor that patch generation re-checks against the real background.  ``cumulus`` is the bound cumulus scheme
    (``"off"`` for none; None when not known, which skips that check).
    """

    try:
        return _resolve(raw, start=start, physics_mode=physics_mode, local_timestep=local_timestep,
                        mpi_hosts=mpi_hosts, adaptive_dt=adaptive_dt, nests_armed=nests_armed, fields=fields,
                        sizing=sizing, background_km=background_km, cumulus=cumulus)
    except AmrRefusal:
        raise
    except nt.NestTriggerRefusal as error:
        raise AmrRefusal(str(error)) from None


def run_refusal(*, physics_mode: str | None = None, local_timestep: bool = False, mpi_hosts: int = 1,
                adaptive_dt: bool = False, nests_armed: bool = False) -> str | None:
    """Why a run with these settings cannot carry ``[hex_amr]`` (user decision D4), or None."""

    if physics_mode == EXACT_MODE:
        return (f"[{TABLE}] is refused in --physics-mode exact: a run whose mesh changes has no MPAS v8.4.2 "
                "counterpart, so it cannot be word-exact with MPAS.  Every epoch can be checked against MPAS on "
                f"its own (epoch replay); run AMR in the default correct mode, or drop [{TABLE}]")
    if local_timestep:
        return (f"[{TABLE}] is refused with acoustic LTS (config_local_timestep): mesh epochs re-admit the "
                "active full-step LTS classes, as moving segments do.  Drop config_local_timestep")
    try:
        hosts = int(mpi_hosts or 1)
    except (TypeError, ValueError):
        return f"[{TABLE}] mpi_hosts must be a whole number of hosts, got {mpi_hosts!r}"
    if hosts > 1:
        return (f"[{TABLE}] is refused across {hosts} MPI hosts: an epoch change re-cuts blocks on one "
                "host only in v1.  Run on one host")
    if adaptive_dt:
        return (f"[{TABLE}] is refused with adaptive_dt: the macro step and the LTS ladder are fixed at arm time "
                "from dx_min, so no global clock moves when a patch arrives.  Drop adaptive_dt")
    if nests_armed:
        return (f"[{TABLE}] is refused together with [hex_nests]: a one-way nest reads its parent's frames on one "
                "fixed mesh, and nests inside AMR runs are not built yet.  Drop one of the two tables")
    return None


def _resolve(raw: Mapping[str, Any], *, start: datetime | None, physics_mode: str | None, local_timestep: bool,
             mpi_hosts: int, adaptive_dt: bool, nests_armed: bool, fields: Mapping[str, Mapping[str, Any]] | None,
             sizing: Any | None, background_km: float | None, cumulus: str | None = None) -> dict[str, Any]:

    why = run_refusal(physics_mode=physics_mode, local_timestep=local_timestep, mpi_hosts=mpi_hosts,
                      adaptive_dt=adaptive_dt, nests_armed=nests_armed)
    if why is not None:
        raise AmrRefusal(why)
    if not isinstance(raw, Mapping):
        raise AmrRefusal(f"[{TABLE}] must be a table")
    foreign = sorted(set(raw) & set(FOREIGN_KEYS))
    if foreign:
        owners = sorted({FOREIGN_KEYS[k] for k in foreign})
        raise AmrRefusal(f"[{TABLE}] does not take {foreign}: those belong to {', '.join(owners)}")
    unknown = sorted(set(raw) - KEYS)
    if unknown:
        raise AmrRefusal(f"[{TABLE}] does not have key(s) {unknown}; it takes {sorted(KEYS)}")
    for key in ("dx_min_km", "max_cells"):
        if key not in raw:
            raise AmrRefusal(f"[{TABLE}] needs {key}")
    if "patch" not in raw and "quiet" not in raw:
        raise AmrRefusal(f"[{TABLE}] needs patch (refinement) or quiet (coarsening below the base), or both")
    if "patch" not in raw and "when" in raw:
        raise AmrRefusal(f"[{TABLE}] when is the refine trigger and needs a patch; a quiet trigger goes in "
                         f"[[{TABLE}.quiet.when]]")
    fields = nt.load_field_table() if fields is None else fields
    out: dict[str, Any] = dict(DEFAULTS)
    out.update(raw)

    out["dx_min_km"] = nt._positive(out, "dx_min_km", label=TABLE)
    for key, low in (("max_cells", 1), ("max_patches", 1), ("release_sustain_looks", 1), ("sustain_looks", 1)):
        value = out[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise AmrRefusal(f"[{TABLE}] {key} must be a whole number >= {low}, got {value!r}")

    advised, floor = _ramp_bounds(sizing)
    if out["transition_cells"] is None:
        out["transition_cells"] = advised
    value = out["transition_cells"]
    if isinstance(value, bool) or not isinstance(value, int) or value < floor:
        raise AmrRefusal(
            f"[{TABLE}] transition_cells must be a whole number >= {floor} (cells per factor of 2 in spacing), got "
            f"{value!r}: a steeper ramp is past the AMR roughness bound "
            f"(hex-amr-design 16.1)")

    margin = out["near_miss_margin"]
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0.0 <= float(margin) < 1.0:
        raise AmrRefusal(f"[{TABLE}] near_miss_margin must be a number in [0, 1), got {margin!r}")
    out["near_miss_margin"] = float(margin)

    if out["velocity_remap"] not in VELOCITY_REMAPS:
        raise AmrRefusal(f"[{TABLE}] velocity_remap must be one of {list(VELOCITY_REMAPS)}, "
                         f"got {out['velocity_remap']!r}")
    if isinstance(out["remap_order"], bool) or not isinstance(out["remap_order"], int) \
            or out["remap_order"] not in REMAP_ORDERS:
        raise AmrRefusal(f"[{TABLE}] remap_order must be one of {list(REMAP_ORDERS)}, got {out['remap_order']!r}")
    if out["priority"] not in PRIORITIES:
        raise AmrRefusal(f"[{TABLE}] priority must be one of {list(PRIORITIES)}, got {out['priority']!r}")
    if not isinstance(out["follow"], bool):
        raise AmrRefusal(f"[{TABLE}] follow must be true or false, got {out['follow']!r}")
    fraction = out["release_fraction"]
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0.0 < float(fraction) < 1.0:
        raise AmrRefusal(f"[{TABLE}] release_fraction must lie strictly between 0 and 1 (a release below the "
                         f"refine value, or a patch can thrash), got {fraction!r}")
    out["release_fraction"] = float(fraction)
    out["cadence_s"] = nt._positive(out, "cadence_s", label=TABLE)
    for key in ("min_dwell_s", "cooldown_s", "margin_km", "follow_km"):
        out[key] = nt._positive(out, key, allow_zero=True, label=TABLE)
    if out["card"] is not None and not isinstance(out["card"], str):
        raise AmrRefusal(f"[{TABLE}] card must be a card name from mesh-sizing.json, got {out['card']!r}")
    if out["budget_mib"] is not None:
        out["budget_mib"] = nt._positive(out, "budget_mib", label=TABLE)

    if background_km is not None:
        if isinstance(background_km, bool) or not isinstance(background_km, (int, float)) \
                or not math.isfinite(float(background_km)) or float(background_km) <= 0.0:
            raise AmrRefusal(f"[{TABLE}] background_km must be finite and > 0, got {background_km!r}")
        background_km = float(background_km)
    out["background_km"] = background_km
    out["patch"] = None if out.get("patch") is None else _resolve_patch(out, background_km)
    _resolve_quiet(out, background_km=background_km, fields=fields, cumulus=cumulus)

    out["earliest_s"] = nt._seconds(out.pop("earliest"), key="earliest", start=start, label=TABLE) or 0.0
    out["latest_s"] = nt._seconds(out.pop("latest"), key="latest", start=start, label=TABLE)
    if out["latest_s"] is not None and out["latest_s"] <= out["earliest_s"]:
        raise AmrRefusal(f"[{TABLE}] latest must come after earliest")
    out["area"] = nt._resolve_area(out.get("area"), label=TABLE)
    out["when"] = nt.resolve_when(out.get("when"), fields=fields, label=TABLE) if out["patch"] is not None \
        else None
    out["schema"] = SCHEMA
    return out


def _resolve_patch(out: dict[str, Any], background_km: float | None) -> dict[str, Any]:
    patch = out["patch"]
    if not isinstance(patch, Mapping):
        raise AmrRefusal(f"[{TABLE}] patch must be a table {{ dx_km, size_km }}")
    bad = sorted(set(patch) - PATCH_KEYS)
    if bad or set(patch) != PATCH_KEYS:
        raise AmrRefusal(f"[{TABLE}] patch takes exactly {sorted(PATCH_KEYS)}, got {sorted(patch)}")
    resolved_patch = {key: nt._positive(patch, key, label=f"{TABLE}.patch") for key in sorted(PATCH_KEYS)}
    if resolved_patch["dx_km"] < out["dx_min_km"] * (1.0 - 1.0e-9):
        raise AmrRefusal(
            f"[{TABLE}] patch dx_km {resolved_patch['dx_km']:g} is finer than dx_min_km {out['dx_min_km']:g}: "
            "dx_min fixes the LTS ladder, the macro step and every global length (config_len_disp, the "
            "meshDensity normalisation) for the whole run.  Lower dx_min_km or coarsen the patch")
    width = ramp_km(resolved_patch["dx_km"], resolved_patch["dx_km"] if background_km is None
                    else max(background_km, resolved_patch["dx_km"]), out["transition_cells"])
    if width >= 0.5 * resolved_patch["size_km"]:
        raise AmrRefusal(
            f"[{TABLE}] the patch's transition ramp ({width:.0f} km at transition_cells {out['transition_cells']}"
            f"{'' if background_km is None else f', to a {background_km:g} km background'}) "
            f"does not fit inside a {resolved_patch['size_km']:g} km patch: widen size_km or lower transition_cells")
    if not out["margin_km"]:
        out["margin_km"] = 2.0 * width
    if not out["follow_km"]:
        out["follow_km"] = 0.5 * resolved_patch["size_km"]
    return resolved_patch


def _area_extent_km(area: Mapping[str, Any]) -> float | None:
    """Least extent of a resolved area (box: the shorter side; circle: the diameter); None if unbounded."""

    if area["kind"] == "circle":
        return 2.0 * area["radius_km"]
    km = math.pi * nt.EARTH_RADIUS_M / 180.0 / 1000.0
    if area["kind"] == "box":
        south, north = area["south"], area["north"]
        span_lon = (area["east"] - area["west"]) % 360.0 or 360.0
    elif area["kind"] == "polygon":
        lats = [c[0] for c in area["corners"]]
        south, north = min(lats), max(lats)
        lons = sorted(c[1] % 360.0 for c in area["corners"])
        gaps = [b - a for a, b in zip(lons, lons[1:])] + [lons[0] + 360.0 - lons[-1]]
        span_lon = 360.0 - max(gaps)     # the shortest arc holding every corner (dateline-safe)
    else:
        return None
    # the narrowest width is at the poleward edge (zero at a pole)
    poleward = math.radians(min(90.0, max(abs(south), abs(north))))
    return min((north - south) * km, span_lon * km * math.cos(poleward))


def _resolve_quiet(out: dict[str, Any], *, background_km: float | None,
                   fields: Mapping[str, Mapping[str, Any]], cumulus: str | None) -> None:
    raw, dx_max = out.get("quiet"), out.get("dx_max_km")
    if raw is None:
        if dx_max is not None:
            raise AmrRefusal(f"[{TABLE}] dx_max_km needs a [{TABLE}.quiet] table (what may coarsen, and when)")
        return
    label = f"{TABLE}.quiet"
    if not isinstance(raw, Mapping):
        raise AmrRefusal(f"[{label}] must be a table")
    unknown = sorted(set(raw) - QUIET_KEYS)
    if unknown:
        raise AmrRefusal(f"[{label}] does not have key(s) {unknown}; it takes {sorted(QUIET_KEYS)}")
    for key in ("dx_km", "when"):
        if key not in raw:
            raise AmrRefusal(f"[{label}] needs {key}")
    if dx_max is None:
        raise AmrRefusal(f"[{TABLE}] quiet needs dx_max_km (the coarsening floor)")
    dx_max = nt._positive(out, "dx_max_km", label=TABLE)
    out["dx_max_km"] = dx_max
    quiet: dict[str, Any] = dict(QUIET_DEFAULTS)
    quiet.update(raw)
    dx = nt._positive(quiet, "dx_km", label=label)
    base = background_km
    if dx > dx_max * (1.0 + 1.0e-9):
        raise AmrRefusal(f"[{label}] dx_km {dx:g} is coarser than dx_max_km {dx_max:g}")
    if dx <= out["dx_min_km"] or (base is not None and dx <= base):
        raise AmrRefusal(
            f"[{label}] dx_km {dx:g} is not coarser than the "
            f"{'base mesh (' + format(base, 'g') + ' km)' if base is not None else 'dx_min_km'}: a quiet patch "
            "coarsens below the base; a finer target is a refine patch")
    off = cumulus is False or (not isinstance(cumulus, bool) and cumulus == 0) or (isinstance(cumulus, str) and cumulus.strip().lower() in CUMULUS_OFF)
    if off and dx_max > CONVECTION_PERMITTING_KM:
        raise AmrRefusal(
            f"[{TABLE}] dx_max_km {dx_max:g} with the cumulus scheme off: past {CONVECTION_PERMITTING_KM:g} km the "
            "grid no longer permits convection, so quiet areas that later convect would have no convection "
            "scheme.  Bind a scale-aware cumulus scheme, or keep dx_max_km <= "
            f"{CONVECTION_PERMITTING_KM:g}")
    for key, low in (("sustain_looks", 1), ("release_sustain_looks", 1)):
        value = quiet[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise AmrRefusal(f"[{label}] {key} must be a whole number >= {low}, got {value!r}")
    fraction = quiet["release_fraction"]
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0.0 < float(fraction) < 1.0:
        raise AmrRefusal(f"[{label}] release_fraction must lie strictly between 0 and 1 (re-refine above "
                         f"value / release_fraction, or a quiet patch can thrash), got {fraction!r}")
    quiet["release_fraction"] = float(fraction)
    for key in ("min_dwell_s", "cooldown_s", "min_size_km"):
        quiet[key] = nt._positive(quiet, key, allow_zero=True, label=label)
    width = ramp_km(dx / 2.0 if base is None else base, dx, out["transition_cells"])
    least = 2.0 * width
    quiet["area"] = nt._resolve_area(quiet.get("area"), label=label)
    extent = _area_extent_km(quiet["area"])
    if not quiet["min_size_km"]:
        # three ramp widths, or the whole area when it holds the two ramps but not three
        quiet["min_size_km"] = 3.0 * width if extent is None else max(least, min(3.0 * width, extent))
    elif quiet["min_size_km"] < least:
        raise AmrRefusal(
            f"[{label}] min_size_km {quiet['min_size_km']:g} is under the {least:.0f} km a quiet patch needs to reach "
            f"{dx:g} km (a {width:.0f} km ramp each side at transition_cells {out['transition_cells']})")
    if extent is not None and extent < quiet["min_size_km"]:
        raise AmrRefusal(
            f"[{label}] the area is {extent:.0f} km across at its narrowest, under min_size_km "
            f"{quiet['min_size_km']:.0f} km (two {width:.0f} km ramps plus an interior): coarsening to {dx:g} km "
            "needs a bigger quiet area, a nearer dx_km, or a lower transition_cells")
    quiet["when"] = nt.resolve_when(quiet["when"], fields=fields, label=label)
    for b, block in enumerate(quiet["when"]):
        for t, test in enumerate(block):
            if test["op"] not in QUIET_OPS:
                raise AmrRefusal(f"[{label}] when[{b}].all[{t}] op must be one of {list(QUIET_OPS)} (a quiet "
                                 f"test says a field stays below a value), got {test['op']!r}")
    quiet["dx_km"] = dx
    quiet["ramp_km"] = width
    quiet["ladder_max_rate"] = ladder_max_rate(out["dx_min_km"], dx_max)
    out["quiet"] = quiet


def transition_width_km(table: Mapping[str, Any], *, background_km: float | None = None) -> float:
    """Width of one patch's ramp: ``transition_cells`` per doubling from the patch spacing to the background.

    Without a background, one doubling (the least a patch can ramp).  The ramp's cells grow geometrically, so the
    width is the sum of their spacings.
    """

    if table.get("patch") is None:
        raise AmrRefusal(f"[{TABLE}] has no patch, so it has no refine ramp; a quiet patch's ramp is "
                         "table['quiet']['ramp_km']")
    dx = float(table["patch"]["dx_km"])
    return ramp_km(dx, dx if background_km is None else max(float(background_km), dx), int(table["transition_cells"]))


def load_table_file(path: Path, **kwargs: Any) -> dict[str, Any]:
    """Read ``[hex_amr]`` from a TOML or JSON file (the file may hold only the table's keys)."""

    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".json"):
        raw = json.loads(text)
    else:
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
            import tomli as tomllib  # type: ignore[no-redef]
        raw = tomllib.loads(text)
    if TABLE in raw:
        raw = raw[TABLE]
    return resolve(raw, **kwargs)


def capacity(table: Mapping[str, Any], *, base: tuple[int, int, int] | None = None,
             sizing: Any | None = None) -> dict[str, Any]:
    """Arm-time array capacity for ``max_cells``, and the card check when the table names a card.

    Edges and vertices follow the cells.  On a closed sphere a Voronoi mesh of n generators has exactly 3n - 6
    edges and 2n - 4 vertices (``base=None``).  A limited-area mesh keeps its outer edges and vertices toward the
    culled cells, so it has MORE than 3n and 2n by a boundary term; patches never reach the lateral boundary zone,
    so that term is the base mesh's own: pass ``base=(nCells, nEdges, nVertices)`` of the base epoch.  The card
    must hold the capacity footprint times :data:`ADAPT_RESIDENT_FACTOR` (both epochs are resident during an
    adapt).
    """

    cells = int(table["max_cells"])
    if base is None:
        edges, vertices = 3 * cells - 6, 2 * cells - 4
    else:
        n_cells, n_edges, n_vertices = (int(v) for v in base)
        if n_cells > cells:
            raise AmrRefusal(f"[{TABLE}] max_cells {cells:,} is below the base mesh's {n_cells:,} cells")
        edges = 3 * cells + max(0, n_edges - 3 * n_cells)
        vertices = 2 * cells + max(0, n_vertices - 2 * n_cells)
    out: dict[str, Any] = {
        "cells": cells,
        "edges": edges,
        "vertices": vertices,
        "adapt_resident_factor": ADAPT_RESIDENT_FACTOR,
    }
    card_key = table.get("card")
    if card_key is None:
        out["card"] = None
        return out
    from woof.mpas_mesh import MeshRequestError, load_sizing

    sizing = load_sizing() if sizing is None else sizing
    try:
        card = sizing.card(card_key)
        budget = card.sizing_budget_mib if table.get("budget_mib") is None else float(table["budget_mib"])
        need = card.footprint_mib(cells) * ADAPT_RESIDENT_FACTOR
        fits = card.cells_that_fit(budget / ADAPT_RESIDENT_FACTOR) if need > budget else cells
    except MeshRequestError as error:
        raise AmrRefusal(f"[{TABLE}] card {card_key!r}: {error}") from None
    if need > budget:
        raise AmrRefusal(
            f"[{TABLE}] max_cells {cells:,} needs {need:,.0f} MiB on {card.key} during an adapt (the capacity "
            f"footprint {card.footprint_mib(cells):,.0f} MiB x {ADAPT_RESIDENT_FACTOR}: the old and the new "
            f"epoch are both resident), and the budget is {budget:,.0f} MiB.  At most {fits:,} cells fit; lower "
            "max_cells or name a bigger card")
    out.update({"card": card.key, "budget_mib": budget, "footprint_mib": need})
    return out


def check_epoch(mesh: Any, dx_min_m: float, dx_max_m: float | None = None) -> dict[str, Any]:
    """Refuse a mesh epoch whose global lengths are not the run's arm-time ones; return what was checked.

    Every epoch (the base mesh at arm, and each patched mesh) must carry ``nominalMinDc = dx_min`` (so
    ``config_len_disp`` and every scale-aware ``L / meshDensity**0.25`` mean the same in every epoch) and a
    ``meshDensity`` normalised to ``dx_min`` (no cell above 1), and with ``dx_max_m`` no cell below
    ``(dx_min / dx_max)**4`` (a cell coarser than the coarsening floor).  See the module docstring for the audit.
    """

    dx_min = float(dx_min_m)
    arrays = getattr(mesh, "arrays", mesh)
    if "nominalMinDc" not in arrays:
        raise AmrRefusal(f"[{TABLE}] the epoch carries no nominalMinDc: config_len_disp and the scale-aware "
                         "lengths would have no arm-time value")
    nominal = float(np.asarray(arrays["nominalMinDc"]).reshape(-1)[0])
    if not math.isfinite(nominal) or abs(nominal - dx_min) > NOMINAL_RTOL * dx_min:
        raise AmrRefusal(
            f"[{TABLE}] the epoch's nominalMinDc is {nominal:g} m, not dx_min {dx_min:g} m: config_len_disp "
            "(Smagorinsky, del4, divergence damping, the LES filter) and every scale-aware column dx "
            "(len_disp / meshDensity**0.25) would change in cells the adapt never touched.  Build the epoch "
            "with nominalMinDc = dx_min")
    if "meshDensity" not in arrays:
        raise AmrRefusal(f"[{TABLE}] the epoch carries no meshDensity")
    density = np.asarray(arrays["meshDensity"], dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(density) & (density > 0.0)):
        raise AmrRefusal(f"[{TABLE}] the epoch's meshDensity has a non-positive or non-finite cell")
    peak = float(density.max())
    if peak > DENSITY_CEILING:
        cell = int(np.argmax(density))
        raise AmrRefusal(
            f"[{TABLE}] cell {cell}'s meshDensity is {peak:.6g} > 1: the epoch is either finer than dx_min "
            f"{dx_min:g} m or normalised to its own finest cell, so the del2/del4 scaling and column dx of "
            "unchanged cells would move.  Normalise meshDensity to dx_min ((dx_min / h)**4)")
    low = float(density.min())
    if dx_max_m is not None:
        floor = (dx_min / float(dx_max_m)) ** 4 * (1.0 - 8.0 * float(np.finfo(np.float32).eps))
        if low < floor:
            cell = int(np.argmin(density))
            raise AmrRefusal(
                f"[{TABLE}] cell {cell}'s meshDensity is {low:.6g} < (dx_min / dx_max)**4 = {floor:.6g}: the epoch "
                f"is coarser than dx_max {float(dx_max_m):g} m there")
    return {"nominalMinDc_m": nominal, "meshDensity_max": peak, "meshDensity_min": low, "dx_min_m": dx_min}


def arm_pins(mesh: Any, table: Mapping[str, Any]) -> dict[str, Any]:
    """The global lengths a run holds from arm time to its end (the C0 audit), after :func:`check_epoch`."""

    dx_min_m = 1000.0 * float(table["dx_min_km"])
    dx_max_km = table.get("dx_max_km")
    checked = check_epoch(mesh, dx_min_m, None if dx_max_km is None else 1000.0 * float(dx_max_km))
    arrays = getattr(mesh, "arrays", mesh)
    area = np.asarray(arrays["areaCell"], dtype=np.float64).reshape(-1)
    mean_spacing = float(np.sqrt(np.mean(area)))
    if mean_spacing < 10.0:  # a unit-sphere grid file
        mean_spacing *= nt.EARTH_RADIUS_M
    return {
        **checked,
        "config_len_disp_m": dx_min_m,
        # the LTS ladder: dcEdge across a regular hexagon is its across-flats spacing, so a cell at dx_min reads
        # about dx_min; a slightly shorter edge only lowers that cell's rate (always within its bounds)
        "reference_spacing_m": dx_min_m,
        # dt, the convection decision: admitted against dx_min at arm, never against the epoch's min(dcEdge)
        "admission_spacing_m": dx_min_m,
        # sqrt(mean(areaCell)): the ArWen GFS v17 drag row and the lightning diagnostic
        "mean_spacing_m": mean_spacing,
        # the full-step ladder spans dx_min .. dx_max (coarsening below the base); capped by the macro clock (C5)
        "ladder_max_rate": ladder_max_rate(float(table["dx_min_km"]), dx_max_km),
    }
