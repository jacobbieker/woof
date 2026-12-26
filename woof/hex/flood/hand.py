"""HAND (height above nearest drainage) and HAND inundation depth on the device.

A woof reference implementation of two upstream methods, both permissive:

* HyDROSLab/EF5 ``SimpleInundation`` (src/SimpleInundation.cpp) at d71621b948c9e13c4d74c4cd69e11bdf6c09c50a,
  public domain (the Unlicense, EF5-NOTICE.txt beside this module): the HAND of a node is its elevation minus
  the elevation of the first channel cell on its D8 flow path (the node itself if it is a channel cell; the
  basin outlet if the path meets none), and the depth is ``max(alpha * Q^beta - HAND, 0)`` with ``Q``, ``alpha``
  and ``beta`` taken at that channel cell (:meth:`Hand.depth_power_law`).
* The numeric core of NOAA-OWP/inundation-mapping ``tools/inundation.py`` (the FIM method) at
  afce9e4e44ec800767c308cf331f5d25662dbe35, Apache-2.0 (OWP-INUNDATION-LICENSE.txt beside this module): each
  catchment's synthetic rating curve (stage against discharge) is interpolated at the catchment's discharge
  with ``np.interp`` (float64, then ``np.float32``), and a cell's depth is ``stage - HAND`` where its catchment
  has a stage, ``HAND >= 0`` and the depth reaches ``min_depth`` (0.03048 m, FIM's float-raster
  ``min_value``), else 0 (:meth:`Hand.depth_rating_curve`).  Only that core is ported: no raster or table I/O,
  no HUC windows, no mosaicking, and not FIM's int16 millimetre rasters.

The network is a :class:`woof.hex.flood.d8.D8Grid` (EF5's node order).  HAND is computed on the device when a
:class:`Hand` is built (integer pointer jumping over the downstream index, then one float subtraction per node)
and stays there; the depth methods read device arrays and return a new device array without touching the host.
Opt-in: nothing in woof runs this unless a caller builds a :class:`Hand`.

Arrays (device, one entry per node in :class:`D8Grid` order; :meth:`Hand.on_raster` puts node values on the
``(ny, nx)`` raster):

==================  =======  ======================================================================================
``hand``            float32  HAND (m): DEM(node) - DEM(drainage node); NaN where there is none (correct mode)
``drainage_index``  int32    the node's drainage (channel) node, -1 where there is none (correct mode)
``channel``         int32    1 at channel cells (``fac > channel_threshold``, EF5's test), else 0
depth (returned)    float32  water depth (m) over each node, a new array per call
==================  =======  ======================================================================================

Two modes.  ``mode="exact"`` reproduces EF5's words (g++ on x86-64) and FIM's numpy words (numpy's x86-64
build; tests/fixtures/flood/hand).  ``mode="correct"`` (the default) applies these corrections:

* HAND-C1: a node whose flow path reaches its basin outlet without meeting a channel cell has no drainage:
  ``drainage_index`` -1, ``hand`` NaN and depth 0 in both methods.  EF5 measures it from the outlet and floods
  it with the outlet's discharge though the outlet is not a channel.
* HAND-C2 (EF5 method): a negative channel discharge counts as none.  EF5 raises it to ``beta``, which gives a
  NaN depth (or a signed height for a whole-number ``beta``).
* HAND-C3 (FIM method): a NaN discharge gives no stage, so no depth, on a one-point rating curve too.
  ``np.interp`` returns that point's stage for a NaN when the table has one row (and NaN otherwise).

Kept as upstream does it, in both modes: a NaN discharge gives a NaN EF5 depth; HAND may be negative where a
cell lies below its drainage cell (EF5 then floods it deeper; FIM leaves it dry); FIM clamps a discharge
outside a rating curve to the curve's first or last stage.  Not ported: EF5's ``vcinundation`` (a
volume-filling method, not HAND) and EF5's distributed parameter grids (pass ``alpha``/``beta`` per node).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from woof.hex.flood.d8 import D8Grid

_HERE = Path(__file__).resolve().parent
_KERNELS = _HERE.parent.parent / "core" / "kernels"
#: glibc's powf (FMA variant) transcription, then the kernels.
_SOURCES = (_KERNELS / "glibc_flt32.cuh", _KERNELS / "glibc_flt32_fma.cuh", _HERE / "hand.cu")
OPTIONS = ("--std=c++17", "--ftz=false")
MODULE_KEY = "woof.hex.flood.hand"
_THREADS = 128
MODES = {"exact": 0, "correct": 1}
#: FIM's ``min_value`` for float32 depth rasters (0.1 ft), compared in float32 as numpy does.
MIN_DEPTH = np.float32(0.03048)

_KERNEL_NAMES = ("hand_next_init", "hand_jump", "hand_finish", "hand_power_law", "hand_rating_stage",
                 "hand_rating_depth", "hand_scatter", "hand_gather_i32")
_MODULES: dict = {}


def module_source() -> str:
    """The exact source string the device compiler sees."""
    from woof.core.kernels import _preamble
    return _preamble() + "\n".join(p.read_text(encoding="utf-8") for p in _SOURCES)


def _module():
    import cupy as cp
    from woof import backend
    key = cp.cuda.Device().id
    if key not in _MODULES:
        source = module_source()
        if backend.active() == "cuda":
            from woof.core.kernels import compile_no_ftz
            module = compile_no_ftz(source, module_key=MODULE_KEY, filename="hand.cu", device=key)
        else:
            from woof.certify.kernel_manifest import record_module
            module = cp.RawModule(code=source, options=OPTIONS)
            record_module(MODULE_KEY, source=source, options=OPTIONS, module=module)
        _MODULES[key] = {name: module.get_function(name) for name in _KERNEL_NAMES}
    return _MODULES[key]


def _blocks(n):
    return (max((int(n) + _THREADS - 1) // _THREADS, 1),)


def _check_rating_rows(stage, discharge):
    """Host tables: NaN padding only after each row's entries, and nondecreasing discharge (np.interp's need)."""
    if stage.shape != discharge.shape:
        raise ValueError(f"stage_table {stage.shape} and discharge_table {discharge.shape} differ in shape")
    for c, row in enumerate(discharge):
        filled = ~np.isnan(row)
        count = int(np.argmin(filled)) if not filled.all() else row.size
        if filled[count:].any():
            raise ValueError(f"discharge_table row {c}: NaN padding must come after the row's entries")
        if np.isnan(stage[c, :count]).any():
            raise ValueError(f"stage_table row {c} has a NaN stage where its discharge_table row has an entry")
        if np.any(np.diff(row[:count]) < 0):
            raise ValueError(f"discharge_table row {c} is not nondecreasing (np.interp needs sorted discharges)")


class Hand:
    """HAND over a :class:`D8Grid`, computed on the device at construction, and the two depth methods.

    Args:
        grid: the D8 network (host numpy; its DEM, downstream index and accumulation are uploaded once).
        channel_threshold: EF5's ``th``: channel cells are ``fac > th`` (a scalar, ``(n,)`` node values or a
            ``(ny, nx)`` grid).  Pass the routing scheme's threshold so both see the same channel.
        mode: ``"correct"`` (default, the HAND-C* corrections) or ``"exact"`` (upstream words).
    """

    def __init__(self, grid: D8Grid, *, channel_threshold, mode: str = "correct"):
        import cupy as cp
        if mode not in MODES:
            raise ValueError(f"mode must be 'correct' or 'exact', not {mode!r}")
        if grid.n == 0:
            raise ValueError("the grid has no nodes")
        self.grid, self.mode, self._mode = grid, mode, np.int32(MODES[mode])
        n = self.n = grid.n
        self.kernels = k = _module()
        i32 = lambda a: cp.asarray(np.ascontiguousarray(a, np.int32))  # noqa: E731
        self.channel_host = grid.channel(grid.node_values(channel_threshold))
        self.channel = i32(self.channel_host)
        self.cell = i32(grid.cell)
        downstream = i32(grid.downstream)
        dem = cp.asarray(grid.node_values(grid.dem))
        # jumps needed: the longest flow path, in steps (a node's downstream index is below its own)
        steps = np.zeros(n, np.int64)
        for i in range(n):
            d = grid.downstream[i]
            if d >= 0:
                steps[i] = steps[d] + 1
        nn, b = np.int32(n), _blocks(n)
        nxt, spare = cp.empty(n, cp.int32), cp.empty(n, cp.int32)
        k["hand_next_init"](b, (_THREADS,), (nn, downstream, self.channel, nxt))
        for _ in range(int(steps.max()).bit_length()):
            k["hand_jump"](b, (_THREADS,), (nn, nxt, spare))
            nxt, spare = spare, nxt
        self.drainage_index = cp.empty(n, cp.int32)
        self.hand = cp.empty(n, cp.float32)
        k["hand_finish"](b, (_THREADS,), (nn, self._mode, nxt, self.channel, dem, self.drainage_index, self.hand))
        self._dummy_f32 = cp.zeros(1, cp.float32)

    # ---- inputs ------------------------------------------------------------------------------------------
    def _node_f32(self, value, name):
        """(device pointer, scalar, per-node flag) for a kernel parameter."""
        import cupy as cp
        if isinstance(value, cp.ndarray):
            if value.shape != (self.n,):
                raise ValueError(f"{name} on the device must hold {self.n} node values, not shape {value.shape}")
            return cp.ascontiguousarray(value, cp.float32), np.float32(0), np.int32(1)
        a = np.asarray(value)
        if a.ndim == 0:
            return self._dummy_f32, np.float32(a), np.int32(0)
        return cp.asarray(self.grid.node_values(a)), np.float32(0), np.int32(1)

    def _catchments(self, catchment_of_cell):
        import cupy as cp
        shape = self.grid.shape
        if isinstance(catchment_of_cell, cp.ndarray):
            a = catchment_of_cell
            if a.dtype.kind not in "iu":
                raise ValueError(f"catchment_of_cell must hold integers, not {a.dtype}")
            if a.shape == (self.n,):
                return cp.ascontiguousarray(a, cp.int32)
            if a.shape != shape:
                raise ValueError(f"catchment_of_cell must be {self.n} node values or a {shape} grid")
            out = cp.empty(self.n, cp.int32)
            self.kernels["hand_gather_i32"](_blocks(self.n), (_THREADS,), (
                np.int32(self.n), self.cell, cp.ascontiguousarray(a.reshape(-1), cp.int32), out))
            return out
        a = np.asarray(catchment_of_cell)
        if a.dtype.kind not in "iu":
            raise ValueError(f"catchment_of_cell must hold integers, not {a.dtype}")
        if a.shape not in ((self.n,), shape):
            raise ValueError(f"catchment_of_cell must be {self.n} node values or a {shape} grid")
        return cp.asarray(self.grid.node_values(a, np.int32))

    # ---- depth methods -----------------------------------------------------------------------------------
    def depth_power_law(self, discharge, alpha, beta):
        """EF5's simple inundation: ``max(alpha * Q^beta - HAND, 0)`` per node, from the drainage node's values.

        Args:
            discharge: float32 device array, m3/s per node (CREST's ``discharge``); only drainage nodes are read.
            alpha, beta: rating coefficients, scalars or per node (device ``(n,)`` arrays, or host ``(n,)`` /
                ``(ny, nx)`` arrays, which are uploaded each call); read at the drainage node, as EF5 copies the
                channel cell's parameters to every node it drains.

        Returns:
            A new float32 device array of depths (m), one per node.
        """
        import cupy as cp
        if not isinstance(discharge, cp.ndarray) or discharge.dtype != cp.float32 or discharge.shape != (self.n,):
            raise ValueError(f"discharge must be a float32 device array of {self.n} node values")
        a, av, ap = self._node_f32(alpha, "alpha")
        b, bv, bp = self._node_f32(beta, "beta")
        depth = cp.empty(self.n, cp.float32)
        self.kernels["hand_power_law"](_blocks(self.n), (_THREADS,), (
            np.int32(self.n), self._mode, self.drainage_index, self.hand, cp.ascontiguousarray(discharge),
            a, av, ap, b, bv, bp, depth))
        return depth

    def stage_rating_curve(self, discharge_by_catchment, stage_table, discharge_table):
        """Each catchment's stage from its rating curve: FIM's ``np.interp`` then ``np.float32``.

        Args:
            discharge_by_catchment: ``(ncat,)`` discharge (m3/s) per catchment, float64 (float32 is widened);
                NaN for a catchment with no forecast.
            stage_table, discharge_table: ``(ncat, m)`` float64 rating curves (stage in m against discharge in
                m3/s), one row per catchment in the same order, each row's discharges nondecreasing and padded
                with NaN after its last entry; an all-NaN row is a catchment with no curve (FIM's lakes).
                Device arrays are used as they are; host arrays are checked and uploaded each call.

        Returns:
            ``(stage, matched)``: float32 ``(ncat,)`` stages (NaN where unmatched) and int32 ``(ncat,)`` flags
            (1 where the catchment has a curve), both new device arrays.
        """
        import cupy as cp
        tables = []
        for name, t in (("stage_table", stage_table), ("discharge_table", discharge_table)):
            if isinstance(t, cp.ndarray):
                if t.ndim != 2:
                    raise ValueError(f"{name} must be (ncat, m), not shape {t.shape}")
                tables.append(cp.ascontiguousarray(t, cp.float64))
            else:
                h = np.ascontiguousarray(t, np.float64)
                if h.ndim != 2:
                    raise ValueError(f"{name} must be (ncat, m), not shape {h.shape}")
                tables.append(h)
        if not isinstance(tables[0], cp.ndarray) and not isinstance(tables[1], cp.ndarray):
            _check_rating_rows(tables[0], tables[1])
        fp, xp = (t if isinstance(t, cp.ndarray) else cp.asarray(t) for t in tables)
        if fp.shape != xp.shape:
            raise ValueError(f"stage_table {fp.shape} and discharge_table {xp.shape} differ in shape")
        ncat, m = xp.shape
        q = discharge_by_catchment
        q = cp.ascontiguousarray(q, cp.float64) if isinstance(q, cp.ndarray) else cp.asarray(np.asarray(q, np.float64))
        if q.shape != (ncat,):
            raise ValueError(f"discharge_by_catchment must hold {ncat} values (one per table row), not {q.shape}")
        stage, matched = cp.empty(ncat, cp.float32), cp.empty(ncat, cp.int32)
        self.kernels["hand_rating_stage"](_blocks(ncat), (_THREADS,), (
            np.int32(ncat), np.int32(m), self._mode, q, q, xp, fp, stage, matched))
        return stage, matched

    def depth_rating_curve(self, discharge_by_catchment, stage_table, discharge_table, catchment_of_cell, *,
                           min_depth=MIN_DEPTH):
        """FIM's HAND inundation: ``stage - HAND`` where the cell's catchment has a stage, HAND >= 0 and the
        depth is at least ``min_depth``; else 0.

        Args:
            discharge_by_catchment, stage_table, discharge_table: as :meth:`stage_rating_curve`.
            catchment_of_cell: each cell's catchment, the row index into the tables (-1 or any index outside
                them: none), as ``(n,)`` node values or a ``(ny, nx)`` grid, device or host integers.
                Device integers are cast to int32 unchecked, so indices must lie below 2**31.
            min_depth: shallowest depth kept (m), compared in float32 (FIM: 0.03048).

        Returns:
            A new float32 device array of depths (m), one per node.
        """
        import cupy as cp
        stage, matched = self.stage_rating_curve(discharge_by_catchment, stage_table, discharge_table)
        catchment = self._catchments(catchment_of_cell)
        depth = cp.empty(self.n, cp.float32)
        self.kernels["hand_rating_depth"](_blocks(self.n), (_THREADS,), (
            np.int32(self.n), np.int32(stage.shape[0]), catchment, matched, stage, self.hand,
            np.float32(min_depth), depth))
        return depth

    # ---- rasters and diagnostics -------------------------------------------------------------------------
    def on_raster(self, values, fill=0.0):
        """Node values (a float32 device ``(n,)`` array) on the ``(ny, nx)`` raster, ``fill`` elsewhere, on the
        device."""
        import cupy as cp
        if not isinstance(values, cp.ndarray) or values.shape != (self.n,):
            raise ValueError(f"values must be a device array of {self.n} node values")
        ny, nx = self.grid.shape
        out = cp.full(ny * nx, np.float32(fill), cp.float32)
        self.kernels["hand_scatter"](_blocks(self.n), (_THREADS,), (
            np.int32(self.n), self.cell, cp.ascontiguousarray(values, cp.float32), out))
        return out.reshape(ny, nx)

    def to_host(self) -> dict:
        """HAND, the drainage index and the channel flag as host numpy (tests and diagnostics)."""
        import cupy as cp
        return {"hand": cp.asnumpy(self.hand), "drainage_index": cp.asnumpy(self.drainage_index),
                "channel": self.channel_host.copy()}
