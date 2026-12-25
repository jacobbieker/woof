"""CREST, EF5's distributed water balance, with its kinematic-wave and linear-reservoir routing, on the device.

A woof reference implementation of HyDROSLab/EF5's ``CRESTModel`` (src/CRESTModel.cpp), ``KWRoute``
(src/KinematicRoute.cpp) and ``LRRoute`` (src/LinearRoute.cpp) at commit
d71621b948c9e13c4d74c4cd69e11bdf6c09c50a.  EF5 is released into the public domain (the Unlicense,
EF5-NOTICE.txt beside this module).  Opt-in: nothing in woof runs it unless a caller builds a :class:`Crest`.

The network is a :class:`woof.hex.flood.d8.D8Grid` (EF5's node order, slopes, lengths and areas).  The parameters
are uploaded once; every step runs on the device (``crest.cu``) and keeps soil moisture, the routing reservoirs
and the routing tables there.  ``step`` returns the device discharge and copies nothing to the host;
:meth:`Crest.to_host` is for tests and diagnostics.

Parameters (``params``: a scalar, one value per node or a ``(ny, nx)`` grid each; EF5's names, lower case):

=================  ==========================================================================================
CREST              ``wm`` soil water capacity (mm), ``b`` infiltration curve exponent, ``im`` impervious area
                   (percent), ``ke`` PET factor, ``fc`` saturated infiltration rate (mm/h), ``iwu`` initial soil
                   moisture (percent of ``wm``)
kinematic routing  ``under`` interflow speed factor, ``leaki`` interflow leak (per step), ``th`` channel
                   threshold (cells of accumulation), ``isu`` initial interflow reservoir, ``alpha``/``beta``
                   channel kinematic-wave coefficients, ``alpha0`` hillslope (overland) coefficient
linear routing     ``coem`` overland speed factor, ``river`` channel speed factor, ``under`` interflow speed
                   factor, ``leako``/``leaki`` reservoir leaks (per step), ``th`` channel threshold,
                   ``iso``/``isu`` initial overland/interflow reservoirs
=================  ==========================================================================================

EF5's InitializeParameters fix-ups apply: ``im`` is divided by 100 and clamped to [0, 1], a negative ``wm``
becomes 100, a negative ``b`` 1 (NaN 0), a negative ``fc`` 1, the leaks are clamped to [0, 1], a negative
``alpha``/``alpha0`` becomes 1 and a negative ``beta`` 0.6.  Channel cells are ``fac > th``.

Device arrays (one entry per node, :class:`D8Grid` order; ``precip`` and ``pet`` in, the rest held on the
:class:`Crest`, :meth:`Crest.to_host` names):

====================  =========  =======================================================================
``precip``, ``pet``   float32    forcing, mm/h (inputs of :meth:`Crest.step`)
``sm``                float32    soil moisture (mm)
``sm_percent``        float32    soil moisture, percent of ``wm``
``excess_overland``   float64    this step's overland excess (mm)
``excess_interflow``  float64    this step's interflow excess (mm)
``act_et``            float64    this step's actual evapotranspiration (mm)
``fast_flow``         float32    overland routing input (mm/s); after routing, what is left for next step
``slow_flow``         float32    interflow routing input (mm/s), likewise
``discharge``         float32    m3/s
``pq``, ``po``, ``ir``  float32  kinematic: flow per unit width (hillslope, m2/s) or discharge (channel,
                                 m3/s); the channel cell's overland flow; the interflow reservoir (mm/s)
``reservoir``         float64    linear: (n, 2) overland and interflow reservoirs
====================  =========  =======================================================================

Two modes.  ``mode="exact"`` reproduces EF5's words (built with g++ on x86-64, tests/fixtures/flood/crest).
``mode="correct"`` (the default) applies these corrections:

* CREST-C1: linear routing never writes the discharge (EF5's LRRoute::Route leaves it 0); correct gives the
  water arriving in each cell, (overland + interflow, mm/s) x area (km2) x 1000, in m3/s.
* CREST-C2: the kinematic hillslope discharge converts the interflow rate as if it were mm/h (``area / 3.6``)
  though it is mm/s; correct uses ``area x 1000``.
* CREST-C3: linear routing adds a channel cell's arriving overland water to its depth after that water was
  zeroed, so the term is always 0; correct uses the water that arrived this step.
* CREST-C4: the kinematic cell equation, ``(dt/dx) q + alpha q^beta = (dt/dx) q_in + alpha q_prev^beta +
  dt lateral``, is solved to convergence.  EF5's Newton iteration stops at an absolute residual of 0.01 (m of
  depth on a hillslope cell, m2 of area on a channel cell) or after 10 iterations, and clamps a step below 0 to
  0, where the residual is the right-hand side: a step that brings less than 0.01 of water to a cell then ends
  at q = 0 and the water is lost, and any other solve may be off by up to 0.01.  Correct brackets the root in
  ``[0, rhs / (dt/dx)]`` and runs Newton with bisection in float64 until the step or the bracket
  is below 2^-40 of the bracket's upper end.

Not ported, refused by name: the snow17 snow model, the SAC-SMA, HyMOD and HP water balances, dams, and
calibration (DREAM, ARS).  Also not ported (no argument reaches them): EF5's parameter-grid multipliers (every
parameter here is the absolute per-node value), state load and save, and observed-inflow assimilation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from woof.hex.flood.d8 import D8Grid

_HERE = Path(__file__).resolve().parent
_KERNELS = _HERE.parent.parent / "core" / "kernels"
#: glibc's powf (FMA variant) and pow transcriptions, then the kernels.
_SOURCES = (_KERNELS / "glibc_flt32.cuh", _KERNELS / "glibc_flt32_fma.cuh", _KERNELS / "glibc_flt64.cuh",
            _HERE / "crest.cu")
OPTIONS = ("--std=c++17", "--ftz=false")
MODULE_KEY = "woof.hex.flood.crest"
_THREADS = 128

CREST_PARAMS = ("wm", "b", "im", "ke", "fc", "iwu")
KINEMATIC_PARAMS = ("under", "leaki", "th", "isu", "alpha", "beta", "alpha0")
LINEAR_PARAMS = ("coem", "river", "under", "leako", "leaki", "th", "iso", "isu")
ROUTING = {"kinematic": "kinematic", "kw": "kinematic", "linear": "linear", "lr": "linear"}
#: The correction bits the kernels read (``mode`` in crest.cu): C1-C3 share bit 1, C4 is bit 2.
_FIX = {"C1": 1, "C2": 1, "C3": 1, "C4": 2}
MODES = {"exact": 0, "correct": _FIX["C1"] | _FIX["C4"]}
#: EF5 options this port does not carry.
REFUSED = {
    "snow17": "the snow17 snow model",
    "sac": "the SAC-SMA water balance",
    "hymod": "the HyMOD water balance",
    "hp": "the HP water balance",
    "dams": "dams",
    "calibration": "calibration (DREAM, ARS)",
}

_KERNEL_NAMES = ("crest_init", "crest_water_balance", "crest_add_runoff", "route_slope_sqrt", "kw_init",
                 "kw_walk", "kw_interflow", "route_gather", "kw_level", "kw_finish", "lr_init", "lr_nex_time",
                 "lr_walk", "lr_route", "group_count", "group_place", "group_sum", "lr_finish")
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
            module = compile_no_ftz(source, module_key=MODULE_KEY, filename="crest.cu", device=key)
        else:
            from woof.certify.kernel_manifest import record_module
            module = cp.RawModule(code=source, options=OPTIONS)
            record_module(MODULE_KEY, source=source, options=OPTIONS, module=module)
        _MODULES[key] = {name: module.get_function(name) for name in _KERNEL_NAMES}
    return _MODULES[key]


def _blocks(n):
    return (max((int(n) + _THREADS - 1) // _THREADS, 1),)


def _refuse(model, snow, dams, calibration):
    asked = []
    if str(model).lower() != "crest":
        key = str(model).lower()
        if key not in REFUSED:
            raise ValueError(f"unknown water balance {model!r}: woof.hex.flood.crest runs 'crest'")
        asked.append(key)
    if snow is not None:
        if str(snow).lower() != "snow17":
            raise ValueError(f"unknown snow model {snow!r}")
        asked.append("snow17")
    if dams not in (None, False):
        asked.append("dams")
    if calibration not in (None, False):
        asked.append("calibration")
    if asked:
        raise NotImplementedError("EF5 options not ported to woof.hex.flood.crest: "
                                  + ", ".join(f"{k} ({REFUSED[k]})" for k in asked))


class Crest:
    """CREST water balance and routing over a :class:`D8Grid`, all state on the device.

    Args:
        grid: the D8 network (host numpy; uploaded once).
        params: EF5 parameter values by name (module docstring); scalars, ``(n,)`` node values or ``(ny, nx)``
            grids.
        routing: ``"kinematic"`` (EF5 KW) or ``"linear"`` (EF5 LR).
        dt_seconds: the step length, whole seconds (EF5's ``stepHours = seconds / 3600.0f``).
        mode: ``"correct"`` (default, the CREST-C* corrections) or ``"exact"`` (EF5's words).
        model, snow, dams, calibration: EF5 options; anything but the defaults is refused by name.
    """

    def __init__(self, grid: D8Grid, params: dict, *, routing: str = "kinematic", dt_seconds: int,
                 mode: str = "correct", model: str = "crest", snow=None, dams=None, calibration=None):
        import cupy as cp
        _refuse(model, snow, dams, calibration)
        if routing not in ROUTING:
            raise ValueError(f"routing must be one of {sorted(ROUTING)}, not {routing!r}")
        if mode not in MODES:
            raise ValueError(f"mode must be 'correct' or 'exact', not {mode!r}")
        if int(dt_seconds) != dt_seconds or int(dt_seconds) <= 0:
            raise ValueError(f"dt_seconds must be a positive whole number of seconds, not {dt_seconds!r}")
        if grid.n == 0:
            raise ValueError("the grid has no nodes")
        self.grid, self.routing, self.mode = grid, ROUTING[routing], mode
        self._mode = np.int32(MODES[mode])
        self.dt_seconds = int(dt_seconds)
        self.step_hours = np.float32(np.float32(self.dt_seconds) / np.float32(3600.0))
        self.seconds = np.float32(self.step_hours * np.float32(3600.0))
        names = CREST_PARAMS + (KINEMATIC_PARAMS if self.routing == "kinematic" else LINEAR_PARAMS)
        missing = [k for k in names if k not in params]
        extra = [k for k in params if k not in names]
        if missing or extra:
            raise ValueError(f"{self.routing} CREST parameters: missing {missing}, unknown {extra}")
        n = self.n = grid.n
        self.kernels = _module()
        f32 = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32))  # noqa: E731
        i32 = lambda a: cp.asarray(np.ascontiguousarray(a, np.int32))  # noqa: E731
        p = {k: f32(grid.node_values(params[k])) for k in names}
        self.params = p
        self.channel_host = grid.channel(grid.node_values(params["th"]))
        self.channel = i32(self.channel_host)
        self.downstream = i32(grid.downstream)
        self.hor_len, self.area = f32(grid.hor_len), f32(grid.area)
        slope = f32(grid.slope)
        nn = np.int32(n)
        b = _blocks(n)
        k = self.kernels
        self.sm = cp.zeros(n, cp.float32)
        k["crest_init"](b, (_THREADS,), (nn, p["wm"], p["b"], p["im"], p["fc"], p["iwu"], self.sm))
        self.excess_overland = cp.zeros(n, cp.float64)
        self.excess_interflow = cp.zeros(n, cp.float64)
        self.act_et = cp.zeros(n, cp.float64)
        self.sm_percent = cp.zeros(n, cp.float32)
        self.fast_flow = cp.zeros(n, cp.float32)
        self.slow_flow = cp.zeros(n, cp.float32)
        self.discharge = cp.zeros(n, cp.float32)
        self.slope_sqrt = cp.zeros(n, cp.float64)
        k["route_slope_sqrt"](b, (_THREADS,), (nn, slope, self.slope_sqrt))
        if self.routing == "kinematic":
            self._init_kinematic(cp, i32)
        else:
            self._init_linear(cp)

    # ---- setup -----------------------------------------------------------------------------------------
    def _init_kinematic(self, cp, i32):
        n, nn, b, k, p = self.n, np.int32(self.n), _blocks(self.n), self.kernels, self.params
        self.pq = cp.zeros(n, cp.float32)
        self.po = cp.zeros(n, cp.float32)
        self.ir = cp.zeros(n, cp.float32)
        self.nex_time = cp.zeros(n, cp.float64)
        k["kw_init"](b, (_THREADS,), (nn, p["leaki"], p["alpha"], p["alpha0"], p["beta"], p["isu"], p["under"],
                                      self.slope_sqrt, self.hor_len, self.ir, self.nex_time))
        # EF5 builds the interflow routing table once, at the first step (KWRoute::Route, InitializeRouting).
        self.target0 = cp.zeros(n, cp.int32)
        self.target1 = cp.zeros(n, cp.int32)
        self.amount0 = cp.zeros(n, cp.float64)
        self.amount1 = cp.zeros(n, cp.float64)
        k["kw_walk"](b, (_THREADS,), (nn, self.seconds, self.downstream, self.channel, self.nex_time,
                                      self.target0, self.target1, self.amount0, self.amount1))
        # The interflow each target receives, in EF5's order (sources from the last index down, slot 0 then 1),
        # as a fixed CSR over leak entries 2 s + slot (setup only: the table never changes).
        t = np.stack([cp.asnumpy(self.target0), cp.asnumpy(self.target1)], axis=1).astype(np.int64)
        source = np.repeat(np.arange(self.n), 2)
        slot = np.tile(np.arange(2), self.n)
        target = t.reshape(-1)
        keep = (target >= 0) & ~np.repeat(self.channel_host, 2)
        entry = (2 * source + slot)[keep]
        order = np.lexsort((slot[keep], -source[keep], target[keep]))
        ptr = np.zeros(self.n + 1, np.int64)
        np.cumsum(np.bincount(target[keep], minlength=self.n), out=ptr[1:])
        self.if_ptr, self.if_index = i32(ptr), i32(entry[order])
        self.leak = cp.zeros(2 * n, cp.float64)
        self.in_if = cp.zeros(n, cp.float64)
        self.in_ff = cp.zeros(n, cp.float64)
        g = self.grid
        self.children_ptr, self.children = i32(g.children_ptr), i32(g.children)
        self.level_nodes = i32(g.level_nodes)
        self.level_ptr = [int(v) for v in g.level_ptr]

    def _init_linear(self, cp):
        n, nn, b, k, p = self.n, np.int32(self.n), _blocks(self.n), self.kernels, self.params
        self.reservoir = cp.zeros(2 * n, cp.float64)
        k["lr_init"](b, (_THREADS,), (nn, p["leako"], p["leaki"], p["iso"], p["isu"], self.reservoir))
        self.incoming = cp.zeros(2 * n, cp.float64)
        self.nex_time = cp.zeros(2 * n, cp.float64)
        self.target = cp.full(4 * n, -1, cp.int32)
        self.amount = cp.zeros(4 * n, cp.float64)
        self.key = cp.zeros(4 * n, cp.int32)
        self.value = cp.zeros(4 * n, cp.float64)
        self.count = cp.zeros(2 * n, cp.int32)
        self.cursor = cp.zeros(2 * n, cp.int32)
        self.offset = cp.zeros(2 * n + 1, cp.int32)
        self.slot = cp.zeros(4 * n, cp.int32)
        self._linear_table()

    def _linear_table(self):
        nn, b, k, p = np.int32(self.n), _blocks(self.n), self.kernels, self.params
        k["lr_nex_time"](b, (_THREADS,), (nn, self._mode, self.channel, self.reservoir, self.incoming, p["leako"],
                                          p["leaki"], p["coem"], p["river"], p["under"], self.slope_sqrt,
                                          self.hor_len, self.nex_time))
        k["lr_walk"](b, (_THREADS,), (nn, self.seconds, self.downstream, self.nex_time, self.target, self.amount))

    # ---- stepping --------------------------------------------------------------------------------------
    def _check(self, a, name):
        import cupy as cp
        if not isinstance(a, cp.ndarray) or a.dtype != cp.float32 or a.shape != (self.n,) \
                or not a.flags.c_contiguous:
            raise ValueError(f"{name} must be a contiguous float32 device array of {self.n} node values")
        return a

    def water_balance(self, precip_mm_per_h, pet_mm_per_h):
        """CREST's water balance for one step: soil moisture, excess and ET; the excess joins the routing input."""
        p = self.params
        self.kernels["crest_water_balance"](_blocks(self.n), (_THREADS,), (
            np.int32(self.n), self.step_hours, self._check(precip_mm_per_h, "precip"), self._check(pet_mm_per_h, "pet"),
            p["wm"], p["b"], p["im"], p["ke"], p["fc"], self.sm, self.excess_overland, self.excess_interflow,
            self.act_et, self.sm_percent, self.fast_flow, self.slow_flow))

    def route(self, overland_mm_per_s=None, interflow_mm_per_s=None):
        """Route one step and return the device discharge (m3/s per node).

        ``overland_mm_per_s`` and ``interflow_mm_per_s`` (float32 device arrays, one per node) are runoff
        rates from another land surface, added to the routing inputs first; :meth:`step` passes none.
        """
        if overland_mm_per_s is not None or interflow_mm_per_s is not None:
            import cupy as cp
            zero = None
            if overland_mm_per_s is None or interflow_mm_per_s is None:
                zero = cp.zeros(self.n, cp.float32)
            ov = zero if overland_mm_per_s is None else self._check(overland_mm_per_s, "overland")
            inter = zero if interflow_mm_per_s is None else self._check(interflow_mm_per_s, "interflow")
            self.kernels["crest_add_runoff"](_blocks(self.n), (_THREADS,), (
                np.int32(self.n), ov, inter, self.fast_flow, self.slow_flow))
        if self.routing == "kinematic":
            self._route_kinematic()
        else:
            self._route_linear()
        return self.discharge

    def step(self, precip_mm_per_h, pet_mm_per_h):
        """EF5's Simulator step: the water balance, then routing.  Returns the device discharge (m3/s): the live
        state buffer, which the next step overwrites (copy it to keep it)."""
        self.water_balance(precip_mm_per_h, pet_mm_per_h)
        return self.route()

    def _route_kinematic(self):
        nn, b, k, p = np.int32(self.n), _blocks(self.n), self.kernels, self.params
        k["kw_interflow"](b, (_THREADS,), (nn, self.channel, self.slow_flow, p["leaki"], self.area, self.target0,
                                           self.target1, self.amount0, self.amount1, self.ir, self.leak))
        k["route_gather"](b, (_THREADS,), (nn, self.if_ptr, self.if_index, self.leak, self.in_if))
        for lv in range(len(self.level_ptr) - 1):
            start, count = self.level_ptr[lv], self.level_ptr[lv + 1] - self.level_ptr[lv]
            k["kw_level"](_blocks(count), (_THREADS,), (
                np.int32(count), np.int32(start), self._mode, self.level_nodes, self.children_ptr, self.children,
                self.channel, self.seconds, self.hor_len, self.fast_flow, self.slow_flow, p["alpha"], p["alpha0"],
                p["beta"], self.pq, self.po, self.in_if, self.in_ff))
        k["kw_finish"](b, (_THREADS,), (nn, self._mode, self.channel, self.hor_len, self.area, self.fast_flow,
                                        self.slow_flow, self.in_if, self.in_ff, self.ir, self.discharge))

    def _route_linear(self):
        import cupy as cp
        n, nn, b, k, p = self.n, np.int32(self.n), _blocks(self.n), self.kernels, self.params
        m, keys = np.int32(4 * n), np.int32(2 * n)
        k["lr_route"](b, (_THREADS,), (nn, self.channel, self.fast_flow, self.slow_flow, p["leako"], p["leaki"],
                                       self.area, self.target, self.amount, self.reservoir, self.key, self.value))
        self.count.fill(0)
        self.cursor.fill(0)
        k["group_count"](_blocks(m), (_THREADS,), (m, self.key, self.count))
        self.offset[1:] = cp.cumsum(self.count).astype(cp.int32)
        k["group_place"](_blocks(m), (_THREADS,), (m, self.key, self.offset, self.cursor, self.slot))
        k["group_sum"](_blocks(keys), (_THREADS,), (keys, self.offset, self.slot, self.value, self.incoming))
        k["lr_finish"](b, (_THREADS,), (nn, self._mode, self.incoming, self.area, self.fast_flow, self.slow_flow,
                                        self.discharge))
        self._linear_table()

    # ---- diagnostics -----------------------------------------------------------------------------------
    def to_host(self) -> dict:
        """Every state and routing array as host numpy (tests and diagnostics; copies from the device)."""
        import cupy as cp
        names = ["sm", "sm_percent", "excess_overland", "excess_interflow", "act_et", "fast_flow", "slow_flow",
                 "discharge", "slope_sqrt", "nex_time"]
        if self.routing == "kinematic":
            names += ["pq", "po", "ir", "target0", "target1", "amount0", "amount1"]
        else:
            names += ["reservoir", "target", "amount", "incoming"]
        out = {name: cp.asnumpy(getattr(self, name)) for name in names}
        out["params"] = {name: cp.asnumpy(a) for name, a in self.params.items()}
        out["channel"] = self.channel_host.copy()
        return out
