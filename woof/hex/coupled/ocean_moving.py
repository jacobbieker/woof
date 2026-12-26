"""The coupled MPAS-Ocean carried across a move of ``woof hex moving run`` (plan M2, woof-original, opt-in).

A moving run's member is the atmosphere's mesh; its ocean is that mesh culled to the water (each member's own
``--mpas-ocean-init``, :func:`woof.hex.mpas_ocean.global_init_v842.build_coupled_ocean`; a moving family's from
one geometry master, ``--moving-reference``).  At a move the carrier holds the old member's whole coupled run
(:meth:`woof.hex.coupled.hex_atmosphere.MpasOceanCoupled.restart_state`); the new member's run starts from its
own init with the old ocean's state written into its pools by :func:`woof.hex.mpas_ocean.moving.move_pools`:

* **The map**: the move's atmosphere overlap (``weights.overlap``, target x source cells, m^2) restricted to the
  two members' ocean cells (their copy mappers' cell maps), each donor column made to sum to its ocean cell's
  area (:func:`woof.hex.mpas_ocean.moving.ocean_map`).
* **The state**: :func:`~woof.hex.mpas_ocean.moving.move_pools` with ``reconcile='ocean'`` (user decision
  2026-12-18: the volume the band's new geometry holds differently is spread over the whole ocean); the clock,
  the window count and the export follow (the export from the carried state, as ``ocn_init_mct``'s).
* **The coupler**: the atmosphere's window sums (per atmosphere cell, flux times seconds) remapped as intensive
  fields, so a move inside a window loses no flux; the books, the window count and E3SM's budget tables
  (global sums) carried as they are; the runoff is the new member's own (not carried).
* **Receipts**: every move's (:func:`~woof.hex.mpas_ocean.moving.remap_state`'s: G-M1 conservation, the
  band's and the global mean's ssh shift), with the cumulative global ssh shift and its drift guard
  (:func:`~woof.hex.mpas_ocean.moving.ssh_drift_check`, a warning beyond 1 cm).

Refused: the coupled sea ice (its state is not carried yet), a move into a run that has stepped, a member
whose ocean packages hold state a move would drop (:data:`~woof.hex.mpas_ocean.moving.UNCARRIED_PACKAGES`).
Nothing here runs unless a moving run carries a coupled ocean, so no default result changes.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

#: the moving region's reconciliation (user decision 2026-12-18)
RECONCILE = "ocean"


def ocean_map_for(weights, source_cells, target_cells, source_area, *, source_centres=None, target_centres=None):
    """The move's ocean map (:class:`woof.hex.mpas_ocean.moving.OceanMap`) from the atmosphere move's
    ``weights`` (``overlap`` target x source atmosphere cells, m^2). ``source_cells``/``target_cells``: the
    ocean cells' atmosphere cells (None: every cell); ``source_area``: the source ocean's cell areas;
    ``*_centres``: the OCEAN cells' unit vectors (needed only when a donor lies wholly under new land)."""
    from scipy.sparse import csr_matrix

    from woof.hex.mpas_ocean import moving as mv
    overlap = csr_matrix(weights.overlap, dtype=np.float64)
    n_t, n_s = overlap.shape
    for side, cells, n in (("source", source_cells, n_s), ("target", target_cells, n_t)):
        if cells is not None and (np.min(cells) < 0 or np.max(cells) >= n):
            raise mv.MoveRefusal(f"the {side} ocean's cell map names cells outside its atmosphere's {n}")
    if target_cells is not None:
        overlap = overlap[np.asarray(target_cells, np.int64)]
    if source_cells is not None:
        overlap = overlap[:, np.asarray(source_cells, np.int64)]
    return mv.ocean_map(overlap, source_area, source_centres=source_centres, target_centres=target_centres)


def unit_centres(lat, lon) -> np.ndarray:
    """Unit vectors of cell centres (radians)."""
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def carrier(saved_ocean: dict, weights, *, source_cells, target_cells,
            reconcile: str = RECONCILE) -> tuple[Callable[[dict], None], dict]:
    """``(carried, receipt)``: ``carried(host)`` writes the saved ocean's state (``saved_ocean``:
    :func:`woof.hex.coupled.hex_atmosphere.ocean_snapshot`'s) into a new member's host pools (its init's,
    :func:`woof.hex.mpas_ocean.stream_io_v842.read_input`) through the move's ocean map
    (:func:`ocean_map_for` of ``weights`` and the two oceans' cell maps); ``receipt`` is filled then."""
    from woof.hex.mpas_ocean import moving as mv
    receipt: dict[str, Any] = {}

    def carried(host: dict) -> None:
        source, target = saved_ocean["pools"]["mesh"], host["mesh"]
        ns, nt = int(source["nCells"]), int(target["nCells"])
        mapping = ocean_map_for(
            weights, source_cells, target_cells, np.asarray(mv._host_array(source["areaCell"])[:ns], np.float64),
            source_centres=unit_centres(mv._host_array(source["latCell"])[:ns], mv._host_array(source["lonCell"])[:ns]),
            target_centres=unit_centres(mv._host_array(target["latCell"])[:nt], mv._host_array(target["lonCell"])[:nt]))
        receipt.update(mv.move_pools(saved_ocean["pools"], host, mapping, ssh_band_threshold_m=None,
                                     reconcile=reconcile))
        receipt["map"] = dict(mapping.receipt, fingerprint=mapping.fingerprint())

    return carried, receipt


def intensive(weights, values: np.ndarray) -> np.ndarray:
    """A per-cell field (last axis the source atmosphere's cells) on the target's cells, its area mean over
    each target cell's overlaps (``sum_j w_ij x_j / A_i``), f64 on the host.  The members each cover the
    whole sphere, so every target cell is covered by its overlaps and the area integral is kept."""
    x = np.asarray(values, np.float64)
    if x.shape[-1] != weights.overlap.shape[1]:
        raise ValueError(f"a field on {x.shape[-1]} cells for a move from {weights.overlap.shape[1]}")
    flat = x.reshape(-1, x.shape[-1])
    out = np.asarray(weights.overlap @ flat.T).T / np.asarray(weights.target_area, np.float64)
    return out.reshape((*x.shape[:-1], weights.overlap.shape[0]))


def move_summary(moves: list) -> dict | None:
    """The run's moves in one line of numbers (the receipt's ``moves``)."""
    if not moves:
        return None
    rel = [m.get("relative_change", {}) for m in moves]
    worst = {k: max(abs(r[k]) for r in rel if k in r) for k in ("volume_m3", "heat_J", "salinity_content")
             if any(k in r for r in rel)}
    return {"moves": len(moves), "reconcile": moves[-1].get("reconcile", RECONCILE),
            "ssh_cumulative_shift_m": moves[-1].get("ssh_cumulative_shift_m"),
            "ssh_band_offset_max_m": max(abs(float(m.get("ssh_band_offset_m", 0.0))) for m in moves),
            "relative_change_worst": worst}


__all__ = ["RECONCILE", "carrier", "intensive", "move_summary", "ocean_map_for", "unit_centres"]
