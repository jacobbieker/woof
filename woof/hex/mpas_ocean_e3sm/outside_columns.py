"""Values no column owns that E3SM v3.2.0's ocean step reads.

Of the real fields the step takes, four reach a result from outside the
water (every other one was changed there, one at a time, without moving a
word inside it):

* ``layerThickness`` below a cell's bottom level: the thickness at a coastal
  vertex sums its three cells down to the deepest one's bottom;
* ``layerThickness`` (both time levels), ``windStressZonal`` and
  ``windStressMeridional`` in row nCells+1, the cell a boundary edge has
  across it;
* ``normalVelocity`` below both cells of an edge: the circulation of a vertex
  goes down to its deepest cell. ``ocn_init_routines_block`` fills that part
  with -1.0e34, which the AB2 step's init and a split cold start clear again.
  The others keep it (a 'split_explicit' or 'split_implicit' restart, 'RK4'
  always, a 'split_implicit' cold start on the outermost halo's edges), and give NaN (the split-implicit solver stops) where the sea bed has an edge with a deeper cell
  across one of its vertices.

Correction ``woof_e3sm_outside_columns``:

* 'given' (exact mode) reads what the pools hold, as E3SM does;
* 'fill' (correct mode) sets the velocity fill, and nothing else, to zero once
  at the start: values of 1e30 or more in magnitude (infinities too) below
  both cells of an edge. The start warns with their number and keeps it in
  ``pools["_outside_columns"]``;
* 'zero' (never a default) sets all the values above to zero before every
  step, and the velocity below the shallower of an edge's two cells, where no
  water crosses the edge.

Correct mode refuses by name what it does not clear: a velocity that is not
finite, or of 1e30 or more, at a level where both the edge's cells have water;
one beside the water of a single cell where the start reads it, which a split
or split-implicit restart and 'RK4' do, or leaves it, which a split-implicit
cold start does on the outermost halo's edges (with ``config_filter_btr_mode`` those take
``normalBaroclinicVelocity`` as given, checked in its place). 'zero', an AB2 restart's init and a
cold start's elsewhere set it to zero unread, but for the first level (minLevelEdgeBot)
of an edge whose cells share no wet level, which a cold start takes as the barotropic velocity
(without ``config_filter_btr_mode``); a NaN below both, where a vertex reads it (E3SM's fill is not a NaN);
and the fill itself there when 'given' is set.
"""
from __future__ import annotations

import warnings

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal

KEY = "woof_e3sm_outside_columns"
#: a magnitude no velocity has, below the fill's
_FILL = 1.0e30
#: the tables the step gathers an edge's velocity through, each row's count
#: and number of rows, and the last level it reads: circulation, divergence
#: and kinetic energy, tangential velocity
_READERS = (("edgesOnVertex", None, "nVertices", "maxLevelVertexBot"),
            ("edgesOnCell", "nEdgesOnCell", "nCells", "maxLevelCell"),
            ("edgesOnEdge", "nEdgesOnEdge", "nEdges", "maxLevelEdgeTop"))


def mode(configs: dict) -> str:
    value = str(quirk_corrections.option(configs, KEY)).strip()
    if value not in ("given", "fill", "zero"):
        raise ConfigurationRefusal(knob=KEY, value=value, reason="not an option",
                                   declaration=f"{KEY} = 'given' | 'fill' | 'zero'")
    return value


def _below(pool_field, last_level):
    import cupy as cp
    return cp.arange(1, pool_field.shape[1] + 1)[None, :] > last_level[: pool_field.shape[0], None]


def define(*, pools: dict, configs: dict) -> None:
    """With 'zero', the values above set to zero in place."""
    if mode(configs) != "zero":
        return
    mesh, state, forcing = pools["mesh"], pools["state"], pools["forcing"]
    n_cells = int(mesh["nCells"])
    h, u = state["layerThickness"], state["normalVelocity"]
    h[_below(h, mesh["maxLevelCell"])] = 0.0
    u[_below(u, mesh["maxLevelEdgeTop"])] = 0.0
    for pool, name in ((state, "layerThickness"), (state, "layerThickness@2"),
                       (forcing, "windStressZonal"), (forcing, "windStressMeridional")):
        field = pool.get(name)
        if field is not None and field.shape[0] > n_cells:
            field[n_cells] = 0.0


def _refuse(where, rows: str, reason: str, declaration: str, knob: str = "normalVelocity") -> None:
    count = int(where.any(axis=1).sum())
    if count:
        raise ConfigurationRefusal(knob=knob, value=f"{count} {rows}", reason=reason,
                                   declaration=declaration)


def _unusable(u):
    return ~(abs(u) < _FILL)  # NaN included


def beside_reads(configs: dict, integrator: str) -> str:
    """The levels beside the water of one of an edge's cells whose velocity the
    start reads before its init sets them to zero: 'all', 'first' or 'none'."""
    if integrator == "RK4":
        return "all"  # its init clears nothing
    if configs.get("config_do_restart", False):
        return "none" if integrator == "split_explicit_ab2" else "all"
    return "none" if configs.get("config_filter_btr_mode", False) else "first"


def _split_edges(mesh: dict, configs: dict, integrator: str) -> int:
    """How many edges a cold start splits: every edge, but 'split_implicit'
    stops at nEdgesHalo(config_num_halos), short of the outermost halo's."""
    n = int(mesh["nEdges"])
    if integrator != "split_implicit" or configs.get("config_do_restart", False):
        return n
    halos = mesh["nEdgesArray"]
    return min(n, int(halos[min(int(configs["config_num_halos"]), len(halos) - 1)]))


def edges_cleared(mesh: dict, configs: dict, integrator: str) -> int:
    """How many edges the start clears beside the water, where it clears any
    (``config_filter_btr_mode`` replaces every edge's velocity)."""
    return int(mesh["nEdges"]) if configs.get("config_filter_btr_mode", False) \
        else _split_edges(mesh, configs, integrator)


def baroclinic_given(mesh: dict, configs: dict, integrator: str) -> int:
    """The edges past which ``config_filter_btr_mode`` puts the given
    ``normalBaroclinicVelocity`` into the velocity."""
    return _split_edges(mesh, configs, integrator) if configs.get("config_filter_btr_mode", False) \
        else int(mesh["nEdges"])


def check_water(*, pools: dict, configs: dict, beside: str | None = None, cleared: int | None = None,
                given: int | None = None) -> None:
    """Before the integrator's init, in correct mode: refuse a velocity in the
    water that is none, or one ``beside`` (:func:`beside_reads`) the water;
    past the first ``cleared`` edges (:func:`edges_cleared`), at every level
    beside it. Past the first ``given`` edges (:func:`baroclinic_given`) the
    baroclinic velocity is held to the same."""
    if not quirk_corrections.all_on(configs) or "normalVelocity" not in pools["state"]:
        return  # (without a velocity the init refuses the mesh or stops)
    mesh, n = pools["mesh"], int(pools["mesh"]["nEdges"])
    if beside is None and given is not None and given < n:
        baroclinic = pools["state"]["normalBaroclinicVelocity"][:n]
        read = ~_below(baroclinic, mesh["maxLevelEdgeBot"]) & _unusable(baroclinic)
        read[:given] = False
        _refuse(read, "edge(s)", "with config_filter_btr_mode the start takes normalBaroclinicVelocity as the "
                "velocity of the outermost halo's edges, and one is not finite or is 1e30 or more",
                "a finite normalBaroclinicVelocity there", knob="normalBaroclinicVelocity")
    u = pools["state"]["normalVelocity"][:n]
    if beside == "none":
        return
    if beside:
        read = _below(u, mesh["maxLevelEdgeTop"]) & ~_below(u, mesh["maxLevelEdgeBot"])
        if beside == "first":
            first = mesh["minLevelEdgeBot"]
            at_first = _below(u, first - 1) & ~_below(u, first)
            if cleared is not None:
                at_first[cleared:] = True
            read &= at_first
        _refuse(read & _unusable(u), "edge(s)",
                "a velocity beside the water of one of the edge's cells is not finite or is 1e30 or more",
                f"a velocity of zero there, or {KEY} = 'zero'")
    else:
        _refuse(~_below(u, mesh["maxLevelEdgeTop"]) & _unusable(u), "edge(s)",
                "a velocity in the water is not finite or is 1e30 or more", "a finite velocity at every wet level")


def clear_fill(*, pools: dict, configs: dict) -> None:
    """After the integrator's init: with 'fill', E3SM's velocity fill set to
    zero; in correct mode, what is left refused by name where the step reads
    it (``_READERS``)."""
    fill_on, refuse = mode(configs) == "fill", quirk_corrections.all_on(configs)
    if not (fill_on or refuse):
        return
    import cupy as cp
    mesh, n = pools["mesh"], int(pools["mesh"]["nEdges"])
    u = pools["state"]["normalVelocity"][:n]
    below = _below(u, mesh["maxLevelEdgeBot"])
    if fill_on:
        fill = below & (abs(u) >= _FILL)
        values, edges = int(cp.count_nonzero(fill)), int(fill.any(axis=1).sum())
        pools["_outside_columns"] = {"cleared_values": values, "cleared_edges": edges}
        if values:
            u[fill] = 0.0
            warnings.warn(f"MPAS-Ocean E3SM lane: {values} velocity fill value(s) below the sea bed set to zero, at "
                          f"{edges} edge(s) ({KEY} = 'fill')", stacklevel=3)
    if not refuse:
        return
    bad = below & _unusable(u)
    if not int(cp.count_nonzero(bad)):
        return
    # each edge's first bad level, against the last level of every row that gathers it
    first = cp.where(bad.any(axis=1), bad.argmax(axis=1) + 1, u.shape[1] + 1)
    for table, count, size, last in _READERS:
        rows = int(mesh[size])
        edge = mesh[table][:rows]
        read = (edge >= 1) & (edge <= n)
        if count is not None:
            read &= cp.arange(1, edge.shape[1] + 1)[None, :] <= mesh[count][:rows, None]
        read &= first[cp.clip(edge, 1, n) - 1] <= mesh[last][:rows, None]
        _refuse(read, f"rows of {table}", "a fill value or a NaN below both an edge's cells is read (by the vorticity "
                "of a vertex with a deeper cell, on a mesh whose tables agree): the step gives NaN, as E3SM's",
                f"{KEY} = 'fill' for E3SM's fill, 'zero' for a NaN too, or a velocity of zero there")
