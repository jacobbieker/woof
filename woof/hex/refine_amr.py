"""In-run adaptive mesh refinement on the hex Voronoi mesh: the ``[hex_amr]`` table, its refusals and arm-time checks.

THE GAP THIS FILLS: ``[hex_refine]`` (:mod:`woof.hex.refine_policy`) moves the run's ONE refined region onto a
storm.  It cannot add a second refined area, and it cannot grow or shrink one.  Option C of the design note
(``hex-amr-design.md``) does that inside one run: a patch of cells is regenerated at a finer (or coarser)
spacing, every generator outside the patch is kept bit for bit, and the state is carried across by the
conservative zone remap.

This module is phase C0 only: the grammar, the refusals, the arm-time capacity check, and the arm-time length
pins.  Nothing here generates a patch, touches a field or opens a device.  A run with no ``[hex_amr]`` table
never imports it.

THE TABLE (the condition keys -- ``area``, ``when``, ``earliest``, ``latest``, ``cadence_s``, ``sustain_looks``,
``cooldown_s``, ``priority`` -- mean what they mean in ``[hex_nests]`` and ``[hex_refine]``, and are resolved by
the same functions)::

    [hex_amr]
    dx_min_km      = 3.0      # finest spacing any patch may reach; fixed for the run (ladder, dt, len_disp)
    max_cells      = 600000   # device capacity in cells; arrays are allocated for this at arm time
    max_patches    = 4        # live patches at once
    transition_cells = 46     # cells per factor of 2 in a patch's ramp (the mesh-sizing roughness bound)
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

REFUSED BY NAME (user decision D4, 2026-12-20), before any preparation:

* exact mode (``--physics-mode exact``): AMR has no MPAS v8.4.2 counterpart; per-mesh oracle coverage comes from
  epoch replay (gate G4) instead;
* acoustic LTS (``config_local_timestep``): AMR runs on the active full-step route, as moving segments do;
* multi-host MPI;
* ``adaptive_dt``: the macro step is fixed at arm time from ``dx_min``;
* ``[hex_nests]`` together with ``[hex_amr]`` (until the nest-in-AMR stage).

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
twice the published x4.163842 ramp).  A patch is a mesh request like any other, so the default is the WARN bound
(1.53 %/cell: 46 cells per doubling) and the floor is the REFUSE bound (23 cells per doubling).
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
})
PATCH_KEYS = frozenset({"dx_km", "size_km"})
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


def doubling_cells(percent_per_cell: float) -> int:
    """Cells a ramp needs per factor of 2 in spacing at ``percent_per_cell`` change between neighbours."""

    return int(math.ceil(math.log(2.0) / math.log1p(float(percent_per_cell) / 100.0)))


def _ramp_bounds(sizing: Any | None) -> tuple[int, int]:
    if sizing is None:
        from woof.mpas_mesh import load_sizing

        sizing = load_sizing()
    smooth = sizing.smoothness
    return (doubling_cells(smooth.warn_above_percent_per_cell),
            doubling_cells(smooth.refuse_above_percent_per_cell))


def resolve(raw: Mapping[str, Any], *, start: datetime | None = None, physics_mode: str | None = None,
            local_timestep: bool = False, mpi_hosts: int = 1, adaptive_dt: bool = False,
            nests_armed: bool = False, fields: Mapping[str, Mapping[str, Any]] | None = None,
            sizing: Any | None = None, background_km: float | None = None) -> dict[str, Any]:
    """The ``[hex_amr]`` table with defaults filled in and every key checked, or an :class:`AmrRefusal` by name.

    The run-level refusals come first, so a request that can never arm says why before any key is read.
    ``background_km`` (the base mesh's coarsest spacing, when known) sizes the patch's ramp over every doubling
    from the patch spacing to it; without it the fit check and the ``margin_km`` default take one doubling, a
    floor that patch generation re-checks against the real background.
    """

    try:
        return _resolve(raw, start=start, physics_mode=physics_mode, local_timestep=local_timestep,
                        mpi_hosts=mpi_hosts, adaptive_dt=adaptive_dt, nests_armed=nests_armed, fields=fields,
                        sizing=sizing, background_km=background_km)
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
    if int(mpi_hosts) > 1:
        return (f"[{TABLE}] is refused across {int(mpi_hosts)} MPI hosts: an epoch change re-cuts blocks on one "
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
             sizing: Any | None, background_km: float | None) -> dict[str, Any]:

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
    for key in ("dx_min_km", "max_cells", "patch"):
        if key not in raw:
            raise AmrRefusal(f"[{TABLE}] needs {key}")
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
            f"{value!r}: a steeper ramp is past the mesh door's roughness bound (mesh-sizing.json "
            f"refuse_above_percent_per_cell), and a patch is a mesh request like any other")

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
    out["patch"] = resolved_patch
    if background_km is not None and (not math.isfinite(float(background_km)) or float(background_km) <= 0.0):
        raise AmrRefusal(f"[{TABLE}] background_km must be finite and > 0, got {background_km!r}")
    ramp_km = transition_width_km(out, background_km=background_km)
    if ramp_km >= 0.5 * resolved_patch["size_km"]:
        raise AmrRefusal(
            f"[{TABLE}] the patch's transition ramp ({ramp_km:.0f} km at transition_cells {out['transition_cells']}"
            f"{'' if background_km is None else f', to a {float(background_km):g} km background'}) "
            f"does not fit inside a {resolved_patch['size_km']:g} km patch: widen size_km or lower transition_cells")
    out["background_km"] = None if background_km is None else float(background_km)
    if not out["margin_km"]:
        out["margin_km"] = 2.0 * ramp_km
    if not out["follow_km"]:
        out["follow_km"] = 0.5 * resolved_patch["size_km"]

    out["earliest_s"] = nt._seconds(out.pop("earliest"), key="earliest", start=start, label=TABLE) or 0.0
    out["latest_s"] = nt._seconds(out.pop("latest"), key="latest", start=start, label=TABLE)
    if out["latest_s"] is not None and out["latest_s"] <= out["earliest_s"]:
        raise AmrRefusal(f"[{TABLE}] latest must come after earliest")
    out["area"] = nt._resolve_area(out.get("area"), label=TABLE)
    out["when"] = nt.resolve_when(out.get("when"), fields=fields, label=TABLE)
    out["schema"] = SCHEMA
    return out


def transition_width_km(table: Mapping[str, Any], *, background_km: float | None = None) -> float:
    """Width of one patch's ramp: ``transition_cells`` per doubling from the patch spacing to the background.

    Without a background, one doubling (the least a patch can ramp).  The ramp's cells grow geometrically, so the
    width is the sum of their spacings.
    """

    dx = float(table["patch"]["dx_km"])
    cells = int(table["transition_cells"])
    doublings = 1.0 if background_km is None else max(1.0, math.log2(max(float(background_km), dx) / dx))
    n = int(math.ceil(cells * doublings))
    growth = 2.0 ** (1.0 / cells)
    return dx * (growth ** n - 1.0) / (growth - 1.0)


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


def check_epoch(mesh: Any, dx_min_m: float) -> dict[str, Any]:
    """Refuse a mesh epoch whose global lengths are not the run's arm-time ones; return what was checked.

    Every epoch (the base mesh at arm, and each patched mesh) must carry ``nominalMinDc = dx_min`` (so
    ``config_len_disp`` and every scale-aware ``L / meshDensity**0.25`` mean the same in every epoch) and a
    ``meshDensity`` normalised to ``dx_min`` (no cell above 1).  See the module docstring for the audit.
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
    return {"nominalMinDc_m": nominal, "meshDensity_max": peak, "dx_min_m": dx_min}


def arm_pins(mesh: Any, table: Mapping[str, Any]) -> dict[str, Any]:
    """The global lengths a run holds from arm time to its end (the C0 audit), after :func:`check_epoch`."""

    dx_min_m = 1000.0 * float(table["dx_min_km"])
    checked = check_epoch(mesh, dx_min_m)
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
    }
