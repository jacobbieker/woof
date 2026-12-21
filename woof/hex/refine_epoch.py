"""A refined mesh epoch's tables on the device, from the old epoch's tables.

Carried rows are the old rows gathered, with every id renumbered; touched rows
(from the host patch artefact, ``rw_mpas_patch``) overwrite them. Plain
functions on cupy-like arrays (``xp``): take, where, scatter by index.
"""

from __future__ import annotations

# name -> kinds of the ids a connectivity table holds (None: a count or float)
CELL_INT = {"n_edges_on_cell": None, "cells_on_cell": "cell", "edges_on_cell": "edge",
            "vertices_on_cell": "vertex"}
EDGE_INT = {"n_edges_on_edge": None, "edges_on_edge": "edge", "cells_on_edge": "cell",
            "vertices_on_edge": "vertex"}
VERTEX_INT = {"cells_on_vertex": "cell", "edges_on_vertex": "edge"}
CELL_FLOAT = ("cell_xyz", "mesh_density", "area_cell")
EDGE_FLOAT = ("edge_xyz", "weights_on_edge", "dc_edge", "dv_edge", "angle_edge")
VERTEX_FLOAT = ("vertex_xyz", "area_triangle", "kite_areas_on_vertex")
COUNT_OF = {"cell": "n_edges_on_cell", "edge": "dc_edge", "vertex": "area_triangle"}
TABLES = {"cell": ({**CELL_INT}, CELL_FLOAT), "edge": ({**EDGE_INT}, EDGE_FLOAT),
          "vertex": ({**VERTEX_INT}, VERTEX_FLOAT)}


def new_of_old(xp, frm, n_old):
    """Old id -> new id (-1: dropped), the inverse of ``frm`` on its carried part.

    Args: frm int32 [n_new] old id of each new entity or -1; n_old old count.
    Returns: int32 [n_old].
    """
    n_new = frm.shape[0]
    at = xp.where(frm >= 0, frm, n_old).astype(xp.int32)
    out = xp.full((n_old + 1,), -1, dtype=xp.int32)
    out[at] = xp.arange(n_new, dtype=xp.int32)
    return out[:n_old]


def renumber(xp, ids, new_of):
    """Map ids through ``new_of``; negative ids (padding) stay -1."""
    return xp.where(ids >= 0, xp.take(new_of, xp.maximum(ids, 0)), -1).astype(ids.dtype)


def gather_rows(xp, table, frm):
    """Row k = old row ``frm[k]``; rows of fresh entities (-1) hold row 0."""
    return xp.take(table, xp.maximum(frm, 0), axis=0)


def refine_tables(xp, old, frm, touched):
    """The new epoch's tables.

    Args:
        old: {name: array} the old epoch's connectivity and geometry tables
            (zero-based ids; MpasMesh field names, e.g. ``cells_on_cell``).
        frm: {"cell"|"edge"|"vertex": int32 [n_new]} old id of each new entity or -1.
        touched: {kind: (ids int32 [t], {name: rows [t, ...]})} host or device
            rows from the artefact (ids ascending new ids).
    Needs: carried entities keep their relative order, so the padding rules of
        ``edges_on_cell`` (max of valid) survive renumbering of untouched rows;
        an untouched row names no dropped entity (``derive_patch`` refuses it).
        The old and new row widths (``max_edges``) are equal; a patch that
        changes them is refused (capacity buffers fix the width, C5).
    Returns: {name: array} for every name in the tables above.
    """
    for _, patch in touched.values():
        for name, rows in patch.items():
            width, was = tuple(getattr(rows, "shape", ())[1:]), tuple(old[name].shape[1:])
            if width != was:
                raise ValueError(
                    f"{name}: the patch's rows are {width} wide and the old epoch's {was}; "
                    "a patch that changes max_edges needs capacity buffers at the final width (AMR C5)")
    frm = {k: xp.asarray(v, dtype=xp.int32) for k, v in frm.items()}
    maps = {k: new_of_old(xp, frm[k], old[COUNT_OF[k]].shape[0]) for k in frm}
    out = {}
    for kind, (ints, floats) in TABLES.items():
        rows = {}
        for name, ref in ints.items():
            t = gather_rows(xp, old[name], frm[kind])
            rows[name] = t if ref is None else renumber(xp, t, maps[ref])
        for name in floats:
            rows[name] = gather_rows(xp, old[name], frm[kind])
        ids, patch = touched[kind]
        ids = xp.asarray(ids, dtype=xp.int32)
        for name, t in rows.items():
            t[ids] = xp.asarray(patch[name], dtype=t.dtype)
            out[name] = t
    return out
