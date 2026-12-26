"""Space-weather history rows on hex cells (``spacewx_ionosphere_opt``, ``spacewx_aurora_opt``).

The rows are the WRF route's own: the climatological ionosphere (woof.spacewx.history.IonosphereHistory) and
the auroral oval with its OVATION energy flux (woof.spacewx.aurora_history.AuroraHistory), evaluated on the
cell centres at each history frame's valid time.  Hex writes each as one float32 value per cell,
``(Time, nCells)``, under its wrfout name and units (woof.io.wrf_output_schema.REGISTRY_VAR_META).

The generic column seam runs WRF's PhysicsDriver on the cells, which builds the history objects from its
RunConfig and radiation geometry (woof.core.physics) as a WRF domain's does; :func:`seam_holders` reads them.

Diagnostic only: nothing the step reads.  A frame's valid time is the schedule's, so a resumed run writes the
rows its uninterrupted run would.

Partitioned writers (same-host ranks, the full-step LTS class executor): every row is a function of its own cell's
latitude, longitude and the frame's valid time (per-column kernels, a per-column float64 storm factor, and the Joule
row one number for the run), so each partition's seam evaluates its owned cells (which lead its local ordering) with
:func:`owned_fields`, and :func:`gathered_fields` places them in the global cell order: the one-card rows, word for
word.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np


def seam_holders(seam) -> tuple:
    """The generic seam's history objects (empty when the options are off or there is no seam)."""
    driver = getattr(seam, "_driver", None)
    return tuple(h for h in (getattr(driver, "spacewx_ionosphere", None), getattr(driver, "spacewx_aurora", None))
                 if h is not None)


def backend_holders(backend) -> tuple:
    """:func:`seam_holders` of a column backend's current seam."""
    return seam_holders(getattr(backend, "_seam", None))


def _when(valid_time) -> datetime:
    from woof.spacewx.history import _naive_utc
    if not isinstance(valid_time, datetime):
        valid_time = datetime.strptime(str(valid_time), "%Y-%m-%d_%H:%M:%S")
    return _naive_utc(valid_time)


def preload(holders, valid_times) -> None:
    """Load every monthly ionosphere map the frames blend before the time loop (the generic seam's RunConfig holds
    no run length, so IonosphereHistory.for_run loaded only the start's), so no frame fetches one mid-forecast."""
    from woof.spacewx.ionosphere import month_weights
    for holder in holders:
        iono = getattr(holder, "ionosphere", None)
        if iono is None:
            continue
        for month in sorted({m for when in valid_times for m, _w in month_weights(_when(when))}):
            iono.maps(month)


def cell_fields(holders, valid_time, n_cells: int) -> dict:
    """wrfout name -> ``(float32 (n_cells,), ("nCells",), units)`` at ``valid_time`` (a datetime or MPAS's
    ``YYYY-MM-DD_hh:mm:ss``).  The columns past ``n_cells`` (a regional mesh's padded physics column) are
    dropped."""
    if not holders:
        return {}
    import cupy as cp
    from woof.io.wrf_output_schema import REGISTRY_VAR_META
    when = _when(valid_time)
    out = {}
    for holder in holders:
        elapsed = (when - holder.start_time).total_seconds()
        for name, row in holder.history_fields(elapsed).items():
            values = np.ascontiguousarray(cp.asnumpy(row).reshape(-1)[:int(n_cells)], dtype=np.float32)
            if values.size != int(n_cells):
                raise ValueError(f"spacewx row {name}: {values.size} columns for {n_cells} cells")
            out[name] = (values, ("nCells",), REGISTRY_VAR_META[name][1])
    return out


def owned_fields(backend, valid_time, n_owned: int):
    """One partition's rows on its owned cells (the first ``n_owned`` local columns), as :func:`cell_fields` gives
    them; None when the options are off on its seam.  Read from the backend's current seam (a refused step rebuilds
    it)."""
    holders = backend_holders(backend)
    if not holders:
        return None
    return cell_fields(holders, valid_time, int(n_owned))


def gathered_fields(layouts, per_partition) -> dict:
    """Every partition's :func:`owned_fields` in the global cell order: the one-card :func:`cell_fields` mapping
    (same names, order, units and words).  Empty when the options are off everywhere; a partition without them while
    another has them is refused by name (the partitions share one configuration)."""
    per_partition = list(per_partition)
    if all(item is None for item in per_partition):
        return {}
    if any(item is None for item in per_partition):
        armed = [index for index, item in enumerate(per_partition) if item is not None]
        raise RuntimeError(f"spacewx rows are armed on partitions {armed} only, of {len(per_partition)}")
    first = per_partition[0]
    for index, item in enumerate(per_partition[1:], start=1):
        if list(item) != list(first) or any(item[name][1:] != first[name][1:] for name in first):
            raise RuntimeError(f"spacewx rows of partition {index} differ in names or units from partition 0's")
    from woof.hex.drivers.samehost_identity_v841 import assemble_owned_arrays
    arrays = assemble_owned_arrays(layouts, [{name: item[name][0] for name in first} for item in per_partition],
                                   kinds={name: "cell" for name in first}, native_pads=())
    return {name: (np.ascontiguousarray(arrays[name], dtype=np.float32), ("nCells",), first[name][2])
            for name in first}


def long_name(name: str) -> str:
    from woof.io.wrf_output_schema import REGISTRY_VAR_META
    return REGISTRY_VAR_META[name][0]


__all__ = ["backend_holders", "cell_fields", "gathered_fields", "long_name", "owned_fields", "preload",
           "seam_holders"]
