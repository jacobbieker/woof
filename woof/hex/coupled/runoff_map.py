"""The land runoff of ``--ocean-mode mpas-ocean`` (X3-b), opt-in: each land cell's runoff to its nearest ocean cell.

E3SM routes the land model's runoff through its river model (MOSART) and the coupler's ``rof2ocn`` maps. The
hex atmosphere has no river model, so this WOOF map stands in for both: every atmosphere land cell
(``landmask == 1``) sends its window's runoff to one coupled ocean cell, the one nearest over the mesh's
cell-to-cell graph (a breadth-first search from every ocean cell at once: the ocean cells seed it in their own
order, each frontier in queue order, each cell's neighbours in ``cellsOnCell`` order, so a tie goes to the
earlier seed and the map is one fixed answer). Lakes and iced water make no runoff (Noah calls them water)
and are not sources.

The map travels in the ocean init, as the cell map does (:func:`variables`, written by
:func:`woof.hex.mpas_ocean.global_init_v842.build_coupled_ocean`): per source, its atmosphere cell, its ocean
cell and its area in the ocean's own units (the grid's ``areaCell`` scaled as the ocean's is, so a source's
area and an ocean cell's are the same arithmetic on the same words).

Per window (:class:`Router`): the runoff each source made (kg/m2, the window's rise of the land model's
``sfcrunoff + udrunoff``, never negative) times its area, summed per ocean cell in the map's fixed order (one
device add per fan-in slot: the same words on CUDA, Metal and the host), over the ocean cell's area and the
window: ``Forr_rofl`` (kg/m2/s) in r2x_o, which E3SM's ``prep_ocn_mrg`` hands on as ``Foxx_rofl``. What
leaves the land equals what the ocean receives to the rounding of one quotient and one product per cell
(the books' ``runoff_rel``). Nothing on a default path imports this module.
"""
from __future__ import annotations

from collections import deque

import numpy as np

#: the ocean init's runoff map (:func:`variables`) and its dimension
SOURCE_VARIABLE = "woofRunoffSourceCell"
TARGET_VARIABLE = "woofRunoffTargetCell"
AREA_VARIABLE = "woofRunoffSourceArea"
DIMENSION = "nRunoffSources"
#: the atmosphere's accumulated runoff fields (kg/m2, diag_physics), summed
RUNOFF_FIELDS = ("sfcrunoff", "udrunoff")


def nearest_ocean(*, cells_on_cell, n_edges_on_cell, ocean_cells, sources) -> np.ndarray:
    """Per source (atmosphere cell, 0-based), the index of its nearest ocean cell over the mesh graph.

    ``cells_on_cell`` is 1-based as in an MPAS file (0 or past the mesh: no neighbour); ``ocean_cells[k]`` is
    ocean cell ``k``'s atmosphere cell. A source no ocean cell reaches is refused (ValueError)."""
    coc = np.asarray(cells_on_cell, dtype=np.int64)
    ne = np.asarray(n_edges_on_cell, dtype=np.int64).reshape(-1)
    n = int(ne.shape[0])
    owner = np.full(n, -1, dtype=np.int64)
    queue = deque()
    for k, cell in enumerate(np.asarray(ocean_cells, dtype=np.int64).reshape(-1)):
        owner[cell] = k
        queue.append(int(cell))
    while queue:
        cell = queue.popleft()
        for j in range(int(ne[cell])):
            nb = int(coc[cell, j]) - 1
            if 0 <= nb < n and owner[nb] < 0:
                owner[nb] = owner[cell]
                queue.append(nb)
    src = np.asarray(sources, dtype=np.int64).reshape(-1)
    target = owner[src]
    if np.any(target < 0):
        raise ValueError(f"{int((target < 0).sum())} land cells reach no ocean cell over the mesh")
    return target


def variables(*, cells_on_cell, n_edges_on_cell, landmask, ocean_cells, source_area) -> dict:
    """The init's runoff map (``stream_io_v842.append_variables``' form): the sources are the land cells
    (``landmask == 1``) in atmosphere order; ``source_area`` holds every atmosphere cell's area in the
    ocean's units. No land cell: no map (an empty dict)."""
    land = np.flatnonzero(np.asarray(landmask).reshape(-1) == 1)
    if not land.size:
        return {}
    target = nearest_ocean(cells_on_cell=cells_on_cell, n_edges_on_cell=n_edges_on_cell,
                           ocean_cells=ocean_cells, sources=land)
    area = np.asarray(source_area, dtype=np.float64).reshape(-1)[land]
    return {
        SOURCE_VARIABLE: ((DIMENSION,), land.astype(np.int32),
                          {"long_name": "the atmosphere's land cell (0-based) whose runoff this row routes"}),
        TARGET_VARIABLE: ((DIMENSION,), target.astype(np.int32),
                          {"long_name": "the ocean cell (0-based) nearest the land cell over the mesh graph"}),
        AREA_VARIABLE: ((DIMENSION,), area,
                        {"long_name": "the land cell's area, in the ocean's areaCell units", "units": "m2"}),
    }


def read(ocean_init):
    """``(sources, targets, areas)`` from an ocean init, or None when it carries no runoff map."""
    from woof.hex.mpas_ocean import stream_io_v842
    v, _, _ = stream_io_v842.read_mesh_file(ocean_init, (SOURCE_VARIABLE, TARGET_VARIABLE, AREA_VARIABLE))
    if SOURCE_VARIABLE not in v:
        return None
    return tuple(np.asarray(v[k]).reshape(-1) for k in (SOURCE_VARIABLE, TARGET_VARIABLE, AREA_VARIABLE))


class Router:
    """The window's land runoff onto the ocean cells (device; fixed summation order).

    ``sources`` (atmosphere cells), ``targets`` (ocean cells) and ``areas`` (the sources', the ocean's units)
    are the map; ``ocean_area`` the ocean's ``areaCell`` on its solve cells; ``n_atmosphere`` the atmosphere's
    cell count."""

    def __init__(self, sources, targets, areas, *, ocean_area, n_atmosphere: int):
        import cupy as cp
        src = np.asarray(sources, dtype=np.int64).reshape(-1)
        tgt = np.asarray(targets, dtype=np.int64).reshape(-1)
        area = np.asarray(areas, dtype=np.float64).reshape(-1)
        n_ocean = int(ocean_area.shape[0])
        if not (src.shape == tgt.shape == area.shape):
            raise ValueError("the runoff map's sources, targets and areas differ in length")
        if src.size and (src.min() < 0 or src.max() >= int(n_atmosphere) or np.unique(src).size != src.size):
            raise ValueError("the runoff map's sources must be distinct atmosphere cells")
        if tgt.size and (tgt.min() < 0 or tgt.max() >= n_ocean):
            raise ValueError("the runoff map's targets must be ocean cells")
        if not np.all(area > 0.0):
            raise ValueError("the runoff map's areas must be positive")
        self.n_sources, self.n_ocean = int(src.size), n_ocean
        self.sources = cp.asarray(src)
        self.area = cp.asarray(area)
        self.ocean_area = cp.asarray(ocean_area, dtype=np.float64)
        # the fan-in slots: slot j holds each ocean cell's j-th source (in the map's order), -1 none
        order = np.argsort(tgt, kind="stable")
        counts = np.bincount(tgt, minlength=n_ocean) if src.size else np.zeros(n_ocean, dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.fan_in = int(counts.max()) if src.size else 0
        slots = np.full((self.fan_in, n_ocean), -1, dtype=np.int64)
        rank = np.arange(src.size) - starts[tgt[order]]
        slots[rank, tgt[order]] = order
        self._slots = [cp.asarray(s) for s in slots]
        self.n_targets = int(np.unique(tgt).size)

    def accumulated(self, dp: dict, n: int):
        """The atmosphere's accumulated runoff (kg/m2, float64) on the sources, from ``diag_physics``; a word
        that is not finite or is a fill (``|x| >= 1e12``) is read as 0, as the ArWen coupling's ``_clean_flux``
        reads it, so one bad cell cannot poison every later window."""
        import cupy as cp
        total = cp.zeros(self.n_sources, dtype=np.float64)
        for name in RUNOFF_FIELDS:
            field = dp.get(name)
            if field is not None:
                v = cp.asarray(field[:n], dtype=np.float64)[self.sources]
                total = total + cp.where(cp.isfinite(v) & (cp.abs(v) < 1.0e12), v, 0.0)
        return total

    def route(self, runoff, window_s: float):
        """``runoff`` (kg/m2 per source over the window) -> ``Forr_rofl`` (kg/m2/s per ocean cell)."""
        import cupy as cp
        mass = runoff * self.area
        mass_ext = cp.concatenate([mass, cp.zeros(1, dtype=np.float64)])   # index -1: no source
        acc = cp.zeros(self.n_ocean, dtype=np.float64)
        for slot in self._slots:
            acc = acc + mass_ext[slot]
        return acc / self.ocean_area / np.float64(window_s)

    def describe(self) -> dict:
        return {"sources": self.n_sources, "targets": self.n_targets, "fan_in": self.fan_in}


__all__ = ["AREA_VARIABLE", "DIMENSION", "RUNOFF_FIELDS", "Router", "SOURCE_VARIABLE", "TARGET_VARIABLE",
           "nearest_ocean", "read", "variables"]
