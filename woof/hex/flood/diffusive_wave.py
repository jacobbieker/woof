"""Diffusive-wave channel routing on a reach network (opt-in): woof's device port of t-route's diffusive kernel.

The scheme is ``diffnw`` of NOAA-OWP/t-route (Apache-2.0) at
12a8eae0cdfed437143c590659fa7077605a5e70, ``src/kernel/diffusive/diffusive.f90``, on its synthetic
cross-section path: a trapezoidal main channel inside a rectangular compound floodplain, a Crank-Nicolson
predictor with Hermite interpolation for discharge (upstream to downstream), and a corrector that solves the
diffusive momentum equation for the water surface by Newton-Raphson with bisection (downstream to upstream),
with t-route's adaptive internal time step.  The licence and terms are woof/hydro/kernels/t-route-LICENSE.txt
and t-route-TERMS.txt.  ``diffusive_wave.cu`` is the transcription.

One :meth:`DiffusiveWaveNetwork.step` is one ``diffnw`` call over ``[0, dt]``: lateral inflow constant over the
step, tributary inflow and outlet depth linear between the step's start and end, one record at the end.  The
next step starts from that record's discharge, the way t-route chains its diffusive windows; the water surface
is re-derived from the discharge at the start of each step, as ``diffnw`` does.  Every array stays on the
device; two launches at construction (the cross-section tables and the uniform flow), then one ``dw_step`` launch per step.

Modes
-----
``mode="exact"`` runs the pinned source word for word (gfortran -O2 on x86-64, glibc ``pow``): CUDA, Metal and
the host lane give the oracle's binary64 words (tests/test_hex_flood_diffusive_wave_parity.py,
tests/test_hex_flood_diffusive_wave_gpu.py).  It refuses, by name, the inputs where the source reads memory it
never wrote or shares one boundary between outlets.

``mode="correct"`` (the default) applies the corrections below and nothing else:

* C1: the initial water surface of each reach is raised to its own bottom node.  The source compares with
  ``oldY(ncomp, nlinks)``: the node of the network's last reach with this reach's node count, which is another
  reach's interior node, or a word never written when this reach has more nodes.
* C2: the initial normal-depth outlet uses ``abs(Q)``, as every later step of the source does.
* C3: with a given outlet depth (``dsbc=1``) each outlet adds the depth to its own bed; the source shares one
  series, built on the bed of the lowest-numbered outlet.

Not ported, refused by name: natural bathymetry (``mxnbathy > 0``), the refactored-hydrofabric crosswalk
(``cwnrow > 0``), streamflow data assimilation (``usgs_da``), the upstream boundary series (``ubcd``, read by
nothing in the source), and lateral or boundary series with more than one row inside a step.

Network schema (``network``: a dict of numpy arrays)
-----------------------------------------------------
Reaches are numbered ``0 .. n_reach-1`` in topological order: every reach's downstream reach has a larger
index.  Nodes are numbered ``0 .. n_node-1``, each reach's nodes contiguous and ordered downstream.

``reach_node_offsets`` int (n_reach + 1)
    Reach ``r`` owns nodes ``[offsets[r], offsets[r+1])``.  A routed reach has at least 2 nodes.  A reach with
    no nodes is a boundary (tributary) reach: its flow is the ``upstream_inflow`` of each step, it has no
    upstream reaches and its downstream reach is a routed reach.
``reach_downstream`` int (n_reach)
    The downstream reach, or -1 at an outlet.  Inflows at a junction are summed in ascending reach index.
``bed_elevation`` (n_node), m
``bottom_width`` (n_node), m
``side_slope`` (n_node), horizontal over vertical, > 0
``top_width`` (n_node), m, bankfull top width, > ``bottom_width``
``top_width_cc`` (n_node), m, compound floodplain width, >= ``top_width``
``manning_n`` (n_node), s m^-1/3, main channel
``manning_n_cc`` (n_node), s m^-1/3, floodplain
``dx`` (n_node), m, from each node to the next; the bottom node's entry is ignored
``initial_discharge`` (n_node), m3 s-1

All float arrays are float64.

Per-step inputs (device float64 arrays)
---------------------------------------
``lateral_inflow`` (n_node), m2 s-1 per unit channel length.  The source adds every interior node's lateral
(nodes 2 .. ncomp-1) and the top node's at the reach head; the bottom node's is unused.
``upstream_inflow`` (n_reach) or (2, n_reach), m3 s-1: the boundary reaches' flow, constant or as the step's
start and end.  Entries of routed reaches are ignored.  ``None`` is zero.
``downstream_depth`` (scalar) or (2,), m: the outlet depth, required with ``dsbc=1``.

:meth:`step` returns ``(discharge, depth)``, two new (n_node) device arrays; :attr:`water_surface` is the
step's water-surface elevation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SOURCE_PIN = "12a8eae0cdfed437143c590659fa7077605a5e70"
CORRECTIONS = ("C1", "C2", "C3")
NOT_PORTED = ("natural_bathymetry", "refactored_crosswalk", "streamflow_da", "upstream_boundary_series")

_HERE = Path(__file__).parent
_NEL = 501
_COLS = 8
_WORK_ROWS = 19
_FIX = {"C1": 1, "C2": 2}
_FLAGS = ("records", "internal_steps", "unclosed_cross_section", "interpolation_scan_miss")
#: one rounding after every operation on every backend: no contraction, no flush, binary64 soft-float on
#: Metal in either numerics mode (the identity marker, woof.backend.metal.loader.f64_mode)
OPTIONS = ("-std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true",
           "-DGPUWM_PREPARATION_IDENTITY=1")
MODULE_KEY = "woof.hex.flood.diffusive_wave"
_NODE_KEYS = ("bed_elevation", "bottom_width", "side_slope", "top_width", "top_width_cc", "manning_n",
              "manning_n_cc", "dx", "initial_discharge")
_NETWORK_KEYS = ("reach_node_offsets", "reach_downstream", *_NODE_KEYS)
#: diffusive_utils_v02 at the pin
DEFAULTS = {"cfl": 0.95, "c_llm": 0.5, "d_llm": 10.0, "d_ulm": 10000.0, "q_llm": 0.02831,
            "so_llm": 0.0001, "theta": 1.0, "dtini_divisor": 10.0}


def source() -> str:
    """The compiled text: woof's glibc ``pow`` (glibc_flt64.cuh, MIT) then the transcription."""
    kernels = _HERE.parent.parent / "core" / "kernels"
    return ((kernels / "glibc_flt64.cuh").read_text(encoding="utf-8") + "\n"
            + (_HERE / "diffusive_wave.cu").read_text(encoding="utf-8"))


_MODULES: dict = {}


def _module():
    import cupy as cp
    from woof import backend
    key = cp.cuda.Device().id
    if key not in _MODULES:
        text = source()
        if backend.active() == "cuda":
            from woof.core.ieee_module import compile_module
            module = compile_module(text, OPTIONS, MODULE_KEY)
        else:
            from woof.certify.kernel_manifest import record_module
            module = cp.RawModule(code=text, options=OPTIONS)
            record_module(MODULE_KEY, source=text, options=OPTIONS, module=module)
        _MODULES[key] = {name: module.get_function(name)
                         for name in ("dw_xsec_tables", "dw_uniform_flow", "dw_step")}
    return _MODULES[key]


def _levels(reaches, depth):
    order = sorted(reaches, key=lambda r: (depth[r], r))
    offsets = [0]
    for level in range(max(depth[r] for r in reaches) + 1):
        offsets.append(offsets[-1] + sum(1 for r in reaches if depth[r] == level))
    return order, offsets


def plan(network, *, mode="correct", dsbc=2):
    """Validate ``network`` and pack the kernel's integer header (a host int32 array) and per-node geometry.

    Returns ``(net, geometry, dx, routed)``: ``routed`` lists the routed reaches in ascending index."""
    unknown = sorted(set(network) - set(_NETWORK_KEYS))
    if unknown:
        raise NotImplementedError(f"diffusive wave: network keys {unknown} are not ported "
                                  f"(not ported: {', '.join(NOT_PORTED)})")
    missing = [key for key in _NETWORK_KEYS if key not in network]
    if missing:
        raise ValueError(f"diffusive wave: network is missing {missing}")
    if mode not in ("correct", "exact"):
        raise ValueError(f"diffusive wave: mode must be 'correct' or 'exact', not {mode!r}")
    if dsbc not in (1, 2):
        raise ValueError(f"diffusive wave: dsbc must be 1 (given depth) or 2 (normal depth), not {dsbc!r}")
    offsets = np.asarray(network["reach_node_offsets"], dtype=np.int64)
    down = np.asarray(network["reach_downstream"], dtype=np.int64)
    n_reach = down.size
    if offsets.shape != (n_reach + 1,) or offsets[0] != 0 or np.any(np.diff(offsets) < 0):
        raise ValueError("diffusive wave: reach_node_offsets must be (n_reach + 1,), from 0, non-decreasing")
    n_node = int(offsets[-1])
    counts = np.diff(offsets)
    routed = [r for r in range(n_reach) if counts[r] > 0]
    if not routed:
        raise ValueError("diffusive wave: no routed reach (every reach has zero nodes)")
    if np.any(counts == 1):
        raise ValueError(f"diffusive wave: routed reaches need at least 2 nodes; reaches "
                         f"{np.flatnonzero(counts == 1).tolist()} have 1")
    upstream = [[] for _ in range(n_reach)]
    for r in range(n_reach):
        d = int(down[r])
        if d == -1:
            if counts[r] == 0:
                raise ValueError(f"diffusive wave: boundary reach {r} is an outlet")
            continue
        if not r < d < n_reach:
            raise ValueError(f"diffusive wave: reach {r} flows to {d}; the downstream reach must have a larger "
                             f"index (topological order)")
        if counts[d] == 0:
            raise ValueError(f"diffusive wave: reach {r} flows into boundary reach {d}")
        upstream[d].append(r)
    for r in range(n_reach):
        if counts[r] == 0 and upstream[r]:
            raise ValueError(f"diffusive wave: boundary reach {r} has upstream reaches {upstream[r]}")
    nodes = {}
    for key in _NODE_KEYS:
        value = np.asarray(network[key], dtype=np.float64)
        if value.shape != (n_node,):
            raise ValueError(f"diffusive wave: {key} must be ({n_node},), not {value.shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"diffusive wave: {key} is not finite")
        nodes[key] = value
    bottom = offsets[1:][counts > 0] - 1
    interior = np.ones(n_node, dtype=bool)
    interior[bottom] = False
    for key, ok in (("side_slope", nodes["side_slope"] > 0), ("bottom_width", nodes["bottom_width"] >= 0),
                    ("top_width", nodes["top_width"] > nodes["bottom_width"]),
                    ("top_width_cc", nodes["top_width_cc"] >= nodes["top_width"]),
                    ("manning_n", nodes["manning_n"] > 0), ("manning_n_cc", nodes["manning_n_cc"] > 0),
                    ("dx", (nodes["dx"] > 0) | ~interior)):
        if not np.all(ok):
            raise ValueError(f"diffusive wave: {key} is out of range at nodes {np.flatnonzero(~ok)[:8].tolist()}")
    outlets = [r for r in routed if down[r] == -1]
    last = n_reach - 1
    if mode == "exact":
        longer = [r for r in routed if counts[r] > counts[last]]
        if longer:
            raise NotImplementedError(
                f"diffusive wave exact mode: reaches {longer} have more nodes than the last reach, so the source's "
                f"initial floor oldY(ncomp, nlinks) is a word it never wrote (correct mode, C1)")
        if dsbc == 1 and len(outlets) > 1:
            raise NotImplementedError(
                "diffusive wave exact mode: dsbc=1 with several outlets shares one depth series built on one "
                "outlet's bed (correct mode, C3)")
    # predictor levels: 1 + the deepest routed upstream reach; corrector levels: distance from the outlet
    fwd_depth = {}
    for r in routed:
        fwd_depth[r] = 1 + max((fwd_depth[u] for u in upstream[r] if counts[u] > 0), default=-1)
    bwd_depth = {}
    for r in reversed(routed):
        bwd_depth[r] = 0 if down[r] == -1 else bwd_depth[int(down[r])] + 1
    fwd, fwd_offsets = _levels(routed, fwd_depth)
    bwd, bwd_offsets = _levels(routed, bwd_depth)
    up_offsets = np.cumsum([0] + [len(u) for u in upstream])
    up_index = [u for ups in upstream for u in sorted(ups)]
    diff_nodes = list(range(n_node))
    is_bottom = (~interior).astype(np.int64).tolist()
    # C3 needs no bit: each outlet always adds the depth to its own bed, which is the source's series when
    # there is one outlet, the only dsbc=1 network exact mode admits
    fixes = 0 if mode == "exact" else _FIX["C1"] | _FIX["C2"]
    parts = [offsets.tolist(), down.tolist(), up_offsets.tolist(), up_index, fwd, fwd_offsets, bwd, bwd_offsets,
             diff_nodes + is_bottom]
    header = 17
    starts, position = [], header
    for part in parts:
        starts.append(position)
        position += len(part)
    head = [n_reach, n_node, len(fwd_offsets) - 1, len(bwd_offsets) - 1, dsbc, fixes, last,
            starts[0], starts[1], starts[2], starts[3], starts[4], starts[5], starts[6], starts[7], n_node, starts[8]]
    net = np.array(head + [v for part in parts for v in part], dtype=np.int32)
    geometry = np.stack([nodes[key] for key in ("bed_elevation", "bottom_width", "side_slope", "top_width",
                                                "top_width_cc", "manning_n", "manning_n_cc")])
    dx = np.where(interior, nodes["dx"], 0.0)
    return net, geometry, dx, routed


class DiffusiveWaveNetwork:
    """A reach network routed by the diffusive wave on the device, state resident between steps.

    Args:
        network: The network arrays (module docstring).
        dt: The coupling step, seconds; each :meth:`step` advances this much.
        mode: ``"correct"`` (default, corrections C1-C3) or ``"exact"`` (the pinned source's words).
        dsbc: Outlet boundary: 2 normal depth (default), 1 given depth.
        cfl, c_llm, d_llm, d_ulm, q_llm, so_llm, theta, dtini_divisor: ``para_ar_g`` and
            ``timestep_ar_g(10)``; t-route's defaults (:data:`DEFAULTS`).
        natural_bathymetry, refactored_crosswalk, streamflow_da, upstream_boundary_series: Not ported; anything
            other than ``None`` is refused by name.
    """

    def __init__(self, network, *, dt, mode="correct", dsbc=2, cfl=DEFAULTS["cfl"], c_llm=DEFAULTS["c_llm"],
                 d_llm=DEFAULTS["d_llm"], d_ulm=DEFAULTS["d_ulm"], q_llm=DEFAULTS["q_llm"],
                 so_llm=DEFAULTS["so_llm"], theta=DEFAULTS["theta"], dtini_divisor=DEFAULTS["dtini_divisor"],
                 natural_bathymetry=None, refactored_crosswalk=None, streamflow_da=None,
                 upstream_boundary_series=None):
        for name, value in (("natural_bathymetry", natural_bathymetry),
                            ("refactored_crosswalk", refactored_crosswalk), ("streamflow_da", streamflow_da),
                            ("upstream_boundary_series", upstream_boundary_series)):
            if value is not None:
                raise NotImplementedError(f"diffusive wave: {name} is not ported")
        import cupy as cp
        dt = float(dt)
        if not dt > 0:
            raise ValueError("diffusive wave: dt must be positive")
        net, geometry, dx, routed = plan(network, mode=mode, dsbc=dsbc)
        self.mode, self.dsbc, self.dt = mode, dsbc, dt
        self.n_reach, self.n_node = int(net[0]), int(net[1])
        offsets = np.asarray(network["reach_node_offsets"], dtype=np.int64)
        min_dx = min(1e10, min(float(dx[offsets[r]:offsets[r + 1] - 1].min()) for r in routed))
        # tfin in hours as the oracle harness passes it; the t-route window ends at tfin * 60 minutes
        par = np.array([dt, dt / 60.0 / 60.0, cfl, c_llm, d_llm, d_ulm, q_llm, so_llm, theta,
                        dt / dtini_divisor, min_dx], dtype=np.float64)
        work = np.zeros((_WORK_ROWS * self.n_node + 2 * self.n_reach,), dtype=np.float64)
        work[1 * self.n_node:2 * self.n_node] = dx
        work[2 * self.n_node:3 * self.n_node] = np.asarray(network["initial_discharge"], dtype=np.float64)
        self._net = cp.asarray(net)
        self._par = cp.asarray(par)
        self._work = cp.asarray(work)
        self._table = cp.zeros((self.n_node * _COLS * _NEL,), dtype=cp.float64)
        self._flags = cp.zeros((4,), dtype=cp.int32)
        self._out = cp.zeros((4, self.n_node), dtype=cp.float64)
        self._up = cp.zeros((2, self.n_reach), dtype=cp.float64)
        self._db = cp.zeros((2,), dtype=cp.float64)
        widths = np.diff(net[net[12]:net[12] + int(net[2]) + 1])
        self._threads = int(min(256, 32 * ((int(widths.max()) + 31) // 32)))
        kernels = _module()
        self._step_kernel = kernels["dw_step"]
        blocks = ((self.n_node + 63) // 64,)
        kernels["dw_xsec_tables"](blocks, (64,), (self._net, cp.asarray(geometry.ravel()), self._table,
                                                  self._work, self._flags))
        kernels["dw_uniform_flow"](blocks, (64,), (self._net, self._par, self._table, self._work))
        if int(self._flags[2].get()):
            raise ValueError("diffusive wave: a cross-section table did not close (geometry out of range)")

    def _boundary(self, value, rows, name):
        import cupy as cp
        out = self._up if name == "upstream_inflow" else self._db
        if value is None:
            out.fill(0.0)
            return out
        value = cp.asarray(value, dtype=cp.float64)
        if value.shape == rows:
            out[0] = value
            out[1] = value
        elif value.shape == (2, *rows):
            out[...] = value
        else:
            raise ValueError(f"diffusive wave: {name} must be {rows} or {(2, *rows)}, not {value.shape} "
                             f"(series with more rows inside a step are not ported)")
        return out

    def step(self, lateral_inflow, upstream_inflow=None, downstream_depth=None):
        """Advance one coupling step ``dt``; returns device ``(discharge, depth)`` per node."""
        import cupy as cp
        lateral = cp.ascontiguousarray(cp.asarray(lateral_inflow, dtype=cp.float64))
        if lateral.shape != (self.n_node,):
            raise ValueError(f"diffusive wave: lateral_inflow must be ({self.n_node},), not {lateral.shape} "
                             f"(series with more rows inside a step are not ported)")
        if self.dsbc == 1 and downstream_depth is None:
            raise ValueError("diffusive wave: dsbc=1 needs downstream_depth")
        if self.dsbc != 1 and downstream_depth is not None:
            raise ValueError("diffusive wave: downstream_depth is read only with dsbc=1")
        up = self._boundary(upstream_inflow, (self.n_reach,), "upstream_inflow")
        db = self._boundary(downstream_depth, (), "downstream_depth")
        self._step_kernel((1,), (self._threads,), (self._net, self._par, self._table, self._work, lateral, up, db,
                                                   self._out, self._flags))
        return self._out[0].copy(), self._out[2].copy()

    @property
    def water_surface(self):
        """The last step's water-surface elevation per node (device, m)."""
        return self._out[1].copy()

    @property
    def initial_water_surface(self):
        """The water surface the last step started from (``elv_ev_g`` record 1; device, m)."""
        return self._out[3].copy()

    @property
    def discharge_state(self):
        """The discharge the next step starts from (device, m3 s-1)."""
        return self._work[2 * self.n_node:3 * self.n_node].copy()

    def diagnostics(self):
        """The last step's counters, read to the host: records written (1), internal steps, and the
        unclosed-table and interpolation-miss flags (0)."""
        return dict(zip(_FLAGS, (int(v) for v in self._flags.get())))

    def check(self):
        """Raise unless the last step wrote one record and flagged nothing (a host read)."""
        flags = self.diagnostics()
        if flags["records"] != 1 or flags["unclosed_cross_section"] or flags["interpolation_scan_miss"]:
            raise RuntimeError(f"diffusive wave: step diagnostics {flags}")
        return flags
