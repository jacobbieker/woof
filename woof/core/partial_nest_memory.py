"""What a partial-depth band holds beside its full-depth child: shapes only,
for :mod:`woof.core.preflight` (no array is made and CuPy is not imported).

Preflight prices a band's child at the root's full depth. The run holds
instead the child cut at the interface, the radiation call's full-depth
column (:class:`woof.core.partial_nest_physics.ExtendedColumn`), the interface
coupling (:class:`woof.core.partial_nest_run.PartialNest`) and, under
``carry_fallout``, the rain through the interface
(:class:`woof.core.partial_nest_fall.FallThrough`).
"""

from __future__ import annotations

_FULL = ("w", "ph")
_TOP = ("u", "v", "t", "ph", "w")
_FRAME = ("u", "v", "w", "t", "ph", "mu")


def _shape(kind, nz, ny, nx):
    if kind == "mu":
        return (1, ny, nx)
    return (nz + (kind in _FULL), ny + (kind == "v"), nx + (kind == "u"))


def _species(run):
    from woof.core.nest_fields import nest_field_kinds
    return (tuple(k for k in nest_field_kinds(run) if k not in _FRAME)
            if getattr(run, "moist", False) else ())


def coupling_shapes(run, parent, band, *, chained: bool = False) -> dict:
    """``name -> shape`` of the band's coupling arrays and scratch slots.

    ``run``/``parent``: the child's and the parent's configurations, the
    parent's ``nz`` its own running depth; ``chained``: the parent is a band."""
    k, ny, nx = int(band.k_top), int(run.ny), int(run.nx)
    pz, py, px = int(parent.nz), int(parent.ny), int(parent.nx)
    species, width = _species(run), int(band.strip_width)
    nq, plane = len(species), (ny, nx)
    out = {}
    for level in ("a", "b"):
        out.update({f"{level}_mass": (7, ny, nx), f"{level}_u": (1, ny, nx + 1),
                    f"{level}_v": (1, ny + 1, nx), f"{level}_adj": plane})
        if nq:
            out[f"{level}_q"] = (nq, ny, nx)
    out.update({"top_forcing": (11, ny, nx), "w_star": plane, "ph_star": plane,
                "u_above": (ny, nx + 1), "v_above": (ny + 1, nx),
                "theta_top": (k, ny, nx), "face_flux": plane,
                "face_flux_x": (ny, nx + 1), "face_flux_y": (ny + 1, nx),
                "w_top_coupled": plane, "column_sums": (6, ny, nx)})
    if nq:
        out.update({"q_above": (nq, ny, nx), "q_flux": (nq, ny, nx),
                    "parent_q_planes": (nq, py, px)})
    for kind in _TOP:
        shape = _shape(kind, k, ny, nx)
        out["strip_" + kind] = (2, width) + shape[1:]
        out["held_" + kind] = shape
        out["child_strip_" + kind] = (width,) + shape[1:]
    out["parent_planes"] = (7, py, px)
    if chained:
        out["parent_top_now"] = (2, py, px)
    for kind in _FRAME + species:
        out["parent_" + kind] = _shape(kind, pz, py, px)
        out["child_" + kind] = _shape(kind, k, ny, nx)
    if int(band.feedback):
        out["feedback_theta"] = (k, ny, nx)
        if int(run.mp_physics) != int(parent.mp_physics):
            out["feedback_mapped"] = (k, ny, nx)
        if int(band.smooth_option):
            fields = tuple(band.feedback_fields)
            if "t" in fields:
                fields += _species(parent)
            for kind in dict.fromkeys(fields):
                shape = _shape(kind, k, py, px)
                out["smooth_" + kind] = shape if kind == "mu" else (k,) + shape[1:]
    if getattr(band, "balance_water", False) and nq:
        from woof.core.partial_nest_balance import REACH
        r, levels = int(band.parent_grid_ratio), 2 * REACH
        out["balance_sums"] = (3 * nq, ny // r, nx // r)
        out["balance_paid"] = (8, ny // r, nx // r)
        out["balance_work"] = ((levels + 1) * 8, py + 1, px + 1)
    if getattr(band, "carry_fallout", False) and nq:
        from woof.core.partial_nest_fall import FALLING, INLINE, fields_of
        mp, r = int(parent.mp_physics), int(band.parent_grid_ratio)
        above = (pz - k, ny // r, nx // r)
        fluxes = saved = 0
        if mp == 1:
            fluxes, saved = 1, 3
        elif mp in FALLING:
            fluxes = len(fields_of(mp))
            saved = 0 if mp in INLINE else fluxes
        out["fallout_saved"] = (saved,) + above
        out["fallout_flux"] = (fluxes,) + above[1:]
        out["fallout_work"] = (2,) + above
        if mp in INLINE:
            out["fallout_inline"] = (fluxes + 1, py, px)
    return out


def extended_column_shapes(run, parent, band) -> dict:
    """The radiation column's work arrays: on it, on the state above it (at
    most the full depth) and on the child."""
    nz, k, ny, nx = int(run.nz), int(band.k_top), int(run.ny), int(run.nx)
    py, px = int(parent.ny), int(parent.nx)
    return {"theta": (nz, ny, nx), "phi": (nz + 1, ny, nx),
            "above_theta": (nz, py, px), "above_phi": (nz + 1, py, px),
            "child_theta": (k, ny, nx), "child_phi": (k + 1, ny, nx),
            "fill": (nz + 1 - k, ny, nx)}


def band_shapes(dc, parent, state_shapes) -> dict:
    """Everything :func:`woof.core.preflight.estimate_domain` adds for the
    band ``dc.partial_nest`` of ``dc`` in ``parent`` (both full depth).
    ``state_shapes(run)`` is the state inventory; the child's own full-depth
    rows, priced already, stand for the radiation column's state.  That state
    is outside the tree's shared rebuilt-state workspace, so those rows are
    priced here at the full depth, with radiation or not: ``woof go`` makes
    the column for every band."""
    import dataclasses

    from woof.config import radiation_scheme_ids
    band, run, prun = dc.partial_nest, dc.run, parent.run
    above = parent.partial_nest
    if above is not None:
        prun = dataclasses.replace(prun, nz=int(above.k_top))
    radiation = any(radiation_scheme_ids(run))
    state = state_shapes(dataclasses.replace(run, nz=int(band.k_top)))
    from woof.core.preflight import shared_dycore_state_symbols
    full = state_shapes(run)
    state.update({name: full[name]
                  for name in shared_dycore_state_symbols(run) & state.keys()})
    out = {"band/state/" + name: shape for name, shape in state.items()}
    out.update({"band/" + name: shape for name, shape in
                coupling_shapes(run, prun, band, chained=above is not None).items()})
    if radiation:
        out.update({"band/radiation/" + name: shape for name, shape in
                    extended_column_shapes(run, parent.run, band).items()})
    return out
