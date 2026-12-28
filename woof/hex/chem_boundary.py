"""Lateral-boundary values for scalar rows the boundary series does not carry (chemistry, tracers).

A limited-area run's boundary series holds the weather scalars.  :func:`drive_rows` hands the regional runtime a
driving that also answers for a block of model rows ``first .. first + count``, and adds that block to the runs its
scalar kernels launch (``scalar_segments``).  The rows then take MPAS's own scalar boundary law: pulled toward the
source in the relaxation zone at each RK stage (``atm_bdy_adjust_scalars``), set to it in the specified zone at the
step's end (``atm_bdy_set_scalars``).  The kernels are the weather scalars' own, on CUDA and Metal.

A source gives float32 dry-air mixing ratios in the rows' own units:

* :class:`ZeroRows`: clean air;
* :class:`ConstantRows`: one value per row;
* :class:`FrameRows`: dated ``[row, level, cell]`` frames, linear in time between them by the pool's arithmetic
  (``mpas_atm_get_bdy_state``: ``end - remaining * (end - start) / interval``), some rows optionally constant.

Only the boundary cells are held on the device.  Nothing here knows a mechanism: any block of rows can be driven.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os

import numpy as np

#: ``0``: a row block without boundary data is driven as before this module (the aerosol lane's go-back key)
ROWS_ENV = "WOOF_HEX_CHEM_ROW_BOUNDARY"


def rows_driven():
    raw = os.environ.get(ROWS_ENV, "1").strip().lower()
    if raw not in ("0", "1"):
        raise ValueError(f"{ROWS_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


class ZeroRows:
    """Clean-air inflow."""

    kind = "zero"

    def values(self, xp, shape, cells, step_start, delta_t):
        return xp.zeros(shape, dtype=np.float32)

    def receipt(self):
        return {"source": "zero (clean air)"}


class ConstantRows:
    """One mixing ratio per row, the same at every level, cell and time."""

    kind = "constant"

    def __init__(self, values):
        self.constants = np.asarray(values, dtype=np.float32)
        if self.constants.ndim != 1 or not np.all(np.isfinite(self.constants) & (self.constants >= 0)):
            raise ValueError("boundary constants must be one finite nonnegative mixing ratio per row")

    def values(self, xp, shape, cells, step_start, delta_t):
        if shape[0] != self.constants.size:
            raise ValueError(f"{self.constants.size} boundary constants for {shape[0]} rows")
        out = xp.empty(shape, dtype=np.float32)
        out[...] = xp.asarray(self.constants)[:, None, None]
        return out

    def receipt(self):
        return {"source": "constant", "values": [float(v) for v in self.constants]}


class FrameRows:
    """Dated frames, linear in time.  ``frames``: ``(UTC datetime without zone, reader)`` in time order, where
    ``reader()`` returns host float32 ``[row, level, cell]``; a frame is read when its interval is entered."""

    kind = "frames"

    def __init__(self, frames, *, names=()):
        self.frames = sorted(frames, key=lambda item: item[0])
        self.names = tuple(names)
        times = [at for at, _ in self.frames]
        if len(times) < 2 or len(set(times)) != len(times):
            raise ValueError("chemistry boundary frames need at least two different valid times")
        self._held = {}
        self._key = None

    def covers(self, start, end):
        return self.frames[0][0] <= start and end <= self.frames[-1][0]

    def require_start(self, start):
        """Refuse at attach a run whose first step the frames do not reach; a later gap stops the run there."""
        if not self.covers(start, start):
            raise ValueError(f"the chemistry boundary frames cover {self.frames[0][0]} to {self.frames[-1][0]} and "
                             f"the run starts at {start}")

    def _level(self, xp, index, shape, cells):
        """Frame ``index`` at the boundary cells on the device; the garbage cell past the mesh holds zero."""
        held = self._held.get(index)
        if held is None:
            value = np.asarray(self.frames[index][1]())
            if value.dtype != np.float32 or value.ndim != 3 or value.shape[:2] != tuple(shape[:2]):
                raise ValueError(f"boundary frame {self.frames[index][0]} has shape {value.shape} "
                                 f"{value.dtype}, not {tuple(shape[:2])} + (nCells,) float32")
            if not np.all(np.isfinite(value) & (value >= 0)):
                raise ValueError(f"boundary frame {self.frames[index][0]} holds a value that is not a finite "
                                 "nonnegative mixing ratio")
            wanted = np.arange(shape[2]) if cells is None else cells
            if int(wanted.max(initial=0)) > value.shape[2]:
                raise ValueError(f"boundary frame {self.frames[index][0]} carries {value.shape[2]} cells and the "
                                 f"boundary reads cell {int(wanted.max())}")
            padded = np.zeros(tuple(shape), dtype=np.float32)
            inside = wanted < value.shape[2]
            padded[:, :, inside] = value[:, :, wanted[inside]]
            held = self._held[index] = xp.asarray(padded)
        return held

    def values(self, xp, shape, cells, step_start, delta_t):
        from .lbc import rkind_interval_seconds
        times = [at for at, _ in self.frames]
        reached = step_start + timedelta(seconds=float(delta_t))
        if not self.covers(step_start, reached):
            raise ValueError(f"the chemistry boundary frames cover {times[0]} to {times[-1]} and the step reads "
                             f"{step_start} to {reached}")
        right = next((i for i, at in enumerate(times) if at > step_start), len(times) - 1)
        key = (tuple(shape), None if cells is None else cells.tobytes())
        if key != self._key:
            self._held, self._key = {}, key
        for index in [i for i in self._held if i not in (right - 1, right)]:
            del self._held[index]
        old, new = (self._level(xp, i, shape, cells) for i in (right - 1, right))
        interval = np.float32(np.float32(1.0) / rkind_interval_seconds(times[right] - times[right - 1]))
        remaining = np.float32(rkind_interval_seconds(times[right] - step_start) - np.float32(delta_t))
        tend = (new - old) * interval
        # A rounding residue below zero is no concentration.
        return xp.maximum(new - remaining * tend, np.float32(0.0))

    def receipt(self):
        return {"source": "frames", "rows": list(self.names), "valid_times": [at.isoformat() for at, _ in self.frames]}


class RowBoundaryDriving:
    """The regional runtime's driving with ``count`` rows after the pool's own.  Every other field, attribute and
    assignment is the wrapped driving's.  The compact ring path stays when the wrapped driving has it."""

    _OWN = ("_inner", "_pool_rows", "_count", "_row_source", "_cells")

    def __init__(self, inner, *, pool_rows, count, source):
        for name, value in (("_inner", inner), ("_pool_rows", int(pool_rows)), ("_count", int(count)),
                            ("_row_source", source), ("_cells", None)):
            object.__setattr__(self, name, value)

    def set_row_source(self, source):
        object.__setattr__(self, "_row_source", source)

    @property
    def row_source(self):
        return self._row_source

    def _appended(self, values, support, step_start, delta_t):
        if isinstance(values, np.ndarray):
            xp = np
        else:
            import cupy as xp
        if int(values.shape[0]) != self._pool_rows:
            raise ValueError(f"the boundary pool answers {int(values.shape[0])} scalars, not {self._pool_rows}")
        cells = None
        if support is not None:
            cells = self._cells
            if cells is None or cells[0] is not support:
                host = np.asarray(support if isinstance(support, np.ndarray) else xp.asnumpy(support))
                cells = (support, host.reshape(-1).astype(np.int64))
                object.__setattr__(self, "_cells", cells)
            cells = cells[1]
        rows = self._row_source.values(xp, (self._count, *tuple(values.shape[1:])), cells, step_start, delta_t)
        return xp.ascontiguousarray(xp.concatenate([values, rows.astype(values.dtype, copy=False)], axis=0))

    def state_at(self, name, step_start, delta_t, out=None):
        if name != "scalars":
            return self._inner.state_at(name, step_start, delta_t, out=out)
        values = self._appended(self._inner.state_at(name, step_start, delta_t), None, step_start, delta_t)
        if out is not None:
            out[...] = values
            return out
        return values

    def _state_at_support(self, name, step_start, delta_t):
        values, support = self._inner.state_at_support(name, step_start, delta_t)
        if name != "scalars":
            return values, support
        return self._appended(values, support, step_start, delta_t), support

    def __getattr__(self, name):
        value = getattr(self._inner, name)
        return self._state_at_support if name == "state_at_support" else value

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)


def with_rows(segments, *, first, pool_first, count):
    """The runtime's scalar runs with model rows ``first .. first + count`` fed from pool rows ``pool_first`` on;
    a block that continues the last run extends it (one launch, and the fast path's single run)."""
    runs = [tuple(int(v) for v in run) for run in segments if int(run[2])]
    if runs and first < runs[-1][0] + runs[-1][2]:
        raise ValueError(f"boundary rows from {first} overlap the driven scalars {runs}")
    if runs and runs[-1][0] + runs[-1][2] == first and runs[-1][1] + runs[-1][2] == pool_first:
        model, pool, have = runs.pop()
        return (*runs, (model, pool, have + count))
    return (*runs, (int(first), int(pool_first), int(count)))


def drive_rows(driver, *, first, count, source):
    """Drive model scalar rows ``first .. first + count`` at a limited-area run's boundary from ``source``."""
    regional = getattr(driver, "regional_v841", None)
    if regional is None:
        raise ValueError("boundary rows need the run's lateral-boundary driver, and this driver has none")
    rows = int(driver.atmosphere.state.scalars.shape[0])
    if count < 1 or first + count > rows:
        raise ValueError(f"boundary rows {first} to {first + count} are outside the run's {rows} scalars")
    if isinstance(regional.driving, RowBoundaryDriving):
        raise ValueError("this run's boundary already drives a block of rows")
    pool_rows = int(regional.driven_scalars)
    segments = getattr(regional, "scalar_segments", ((0, 0, pool_rows),))
    regional.scalar_segments = with_rows(segments, first=int(first), pool_first=pool_rows,
                                         count=int(count))
    regional.driving = RowBoundaryDriving(regional.driving, pool_rows=pool_rows, count=count, source=source)
    regional.driven_scalars = pool_rows + int(count)
    return regional.driving


def naive_utc(unix_seconds):
    """The regional clock's time (UTC, no zone) of a chemistry instant."""
    return datetime.fromtimestamp(int(unix_seconds), timezone.utc).replace(tzinfo=None)
