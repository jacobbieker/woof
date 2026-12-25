"""The adapters between the hex flood seam (woof.hex.flood_hex) and the schemes of :mod:`woof.hex.flood`.

Every adapter is built once from the routing domain (host arrays, read by woof.hex.flood_hex.read_domain) and
the grid cells' covered areas, and then takes, at each LSM interval, the step's surface and underground runoff
on the routing grid (mm over the interval, device float32 planes, the covered-area means the conservative
exchange gives).  The volume handed over is ``runoff_mm * 1e-3 * grid_area`` (m3), the cells' covered runoff
exactly.  Each keeps its state on the device and reports its fields (device arrays) for the output files.

Domain variables (generic names; the domain file is any netCDF with them):

``diffusive_wave``
    ``network_<key>`` for every key of woof.hex.flood.diffusive_wave's network schema, and ``node_of_cell``
    (ny, nx) int: the network node each grid cell drains to, or -1.  A cell may not drain to a reach's bottom
    node (the scheme reads no lateral there).
``crest``
    ``flow_direction``, ``flow_accumulation`` and ``dem`` (ny, nx) on the routing grid (woof.hex.flood.d8's
    inputs, EF5's simple codes unless the attribute ``flow_direction_codes = "esri"``), ``outlet_x`` and
    ``outlet_y`` (int, the outlet cells' column and row), and ``crest_<name>`` for every parameter of the
    chosen routing (woof.hex.flood.crest: ``under``, ``leaki``, ``th``, ``isu``, ``alpha``, ``beta``,
    ``alpha0`` for ``crest_routing = "kinematic"``, the default; ``coem``, ``river``, ``under``, ``leako``,
    ``leaki``, ``th``, ``iso``, ``isu`` for ``"linear"``), each a scalar or a (ny, nx) grid.  The routing
    grid's rows run south to north (as its corners); the adapter turns them north-first for the D8 network, so
    ``outlet_y`` counts rows from the north as EF5 does.  The geometry is EF5's geographic projection on the
    grid's own spacing (regular latitude-longitude corners), or ``projection = "laea"`` with ``cell_size_m``.
    The LSM's surface runoff enters CREST's overland routing and its underground runoff the interflow, as
    rates over the interval (mm/s); CREST's own water balance is not run (the hex land surface stands in).

Every scheme's ``mode`` is the table's (``correct`` by default, ``exact`` for the upstream words).
"""
from __future__ import annotations

import numpy as np


def _int_grid(domain, name, shape):
    if name not in domain:
        raise ValueError(f"the routing domain carries no {name}")
    value = np.asarray(domain[name])
    if value.shape != tuple(shape) or value.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer {tuple(shape)} grid, got {value.dtype} {value.shape}")
    return value.astype(np.int64)


class _SegmentSum:
    """Sums grid values into targets on the device in a fixed order (no atomics): the cells sorted by target,
    then by cell index, a float64 running sum and its differences at the segment ends."""

    def __init__(self, target, n_target, weight):
        import cupy as cp
        target = np.asarray(target, np.int64).reshape(-1)
        cells = np.flatnonzero(target >= 0)
        order = cells[np.argsort(target[cells], kind="stable")]
        counts = np.bincount(target[order], minlength=n_target)
        self.ends = cp.asarray(np.cumsum(counts) - 1, np.int64)
        self.empty = cp.asarray(counts == 0)
        self.order = cp.asarray(order, np.int64)
        self.weight = cp.asarray(np.asarray(weight, np.float64).reshape(-1)[order])
        self.n = int(n_target)

    def __call__(self, *planes):
        import cupy as cp
        total = None
        for plane in planes:
            value = plane.reshape(-1)[self.order].astype(cp.float64) * self.weight
            total = value if total is None else total + value
        if total is None or total.size == 0:
            return cp.zeros(self.n, cp.float64)
        running = cp.cumsum(total)
        at_end = running[cp.maximum(self.ends, 0)]
        before = cp.concatenate([cp.zeros(1, cp.float64), at_end[:-1]])
        return cp.where(self.empty, 0.0, at_end - before)


class DiffusiveWaveAdapter:
    """The runoff of each grid cell enters, as lateral inflow, the network node it drains to."""

    def __init__(self, config, domain, *, dt_seconds, grid_area):
        from woof.hex.flood.diffusive_wave import DiffusiveWaveNetwork, _NETWORK_KEYS
        network = {}
        for key in _NETWORK_KEYS:
            name = f"network_{key}"
            if name not in domain:
                raise ValueError(f"the routing domain carries no {name} (diffusive_wave's network)")
            value = np.asarray(domain[name])
            network[key] = value.astype(np.int64 if key in ("reach_node_offsets", "reach_downstream")
                                        else np.float64)
        shape = grid_area.shape
        node = _int_grid(domain, "node_of_cell", shape)
        offsets = network["reach_node_offsets"]
        n_node = int(offsets[-1])
        if node.max(initial=-1) >= n_node:
            raise ValueError(f"node_of_cell names a node past the network's {n_node}")
        bottom = {int(offsets[r + 1]) - 1 for r in range(len(offsets) - 1) if offsets[r + 1] > offsets[r]}
        hit = sorted(bottom & set(np.unique(node[node >= 0]).tolist()))
        if hit:
            raise ValueError(f"node_of_cell drains cells to reach bottom nodes {hit[:5]}: the diffusive scheme "
                             "reads no lateral inflow there; drain them to the reach's upper nodes")
        self.dt = float(dt_seconds)
        self.dx = network["dx"]
        # m3 per mm of runoff on a grid cell, over the interval's seconds and the node's length: m2 s-1
        self.collect = _SegmentSum(node, n_node, np.asarray(grid_area, np.float64) * 1e-3)
        import cupy as cp
        self.per_length = cp.asarray(1.0 / (self.dt * np.where(self.dx > 0, self.dx, 1.0)))
        self.network = DiffusiveWaveNetwork(network, dt=self.dt, mode=config["mode"])
        self.discharge = self.depth = None
        self.inflow_m3 = cp.zeros((), cp.float64)

    def step(self, *, surface_mm, subsurface_mm, dt_seconds):
        if float(dt_seconds) != self.dt:
            raise ValueError(f"diffusive_wave was built for {self.dt} s intervals, given {dt_seconds}")
        volume = self.collect(surface_mm, subsurface_mm)
        self.inflow_m3 += volume.sum()
        self.discharge, self.depth = self.network.step(volume * self.per_length)

    def output_fields(self):
        if self.discharge is None:
            return {}
        return {"node_discharge_m3s": self.discharge, "node_depth_m": self.depth,
                "node_water_surface_m": self.network.water_surface}

    def receipt(self):
        import cupy as cp
        return {"scheme": "diffusive_wave", "mode": self.network.mode,
                "lateral_inflow_m3": float(cp.asnumpy(self.inflow_m3))}


class CrestAdapter:
    """The runoff of each grid cell enters CREST's routing at its node (woof.hex.flood.crest.Crest.route)."""

    def __init__(self, config, domain, *, dt_seconds, grid_area):
        import cupy as cp
        from woof.hex.flood.crest import KINEMATIC_PARAMS, LINEAR_PARAMS, Crest
        from woof.hex.flood.d8 import D8Grid
        attrs = domain.get("attrs", {})
        shape = grid_area.shape
        north = lambda a: np.ascontiguousarray(np.asarray(a)[::-1])  # noqa: E731 -- rows north first
        for name in ("flow_direction", "flow_accumulation", "dem", "outlet_x", "outlet_y"):
            if name not in domain:
                raise ValueError(f"the routing domain carries no {name} (crest's D8 network)")
        grids = {name: np.asarray(domain[name]) for name in ("flow_direction", "flow_accumulation", "dem")}
        for name, value in grids.items():
            if value.shape != shape:
                raise ValueError(f"{name} must be a {shape} grid, got {value.shape}")
        projection = str(attrs.get("projection", "geographic"))
        if projection == "laea":
            if "cell_size_m" not in attrs:
                raise ValueError("projection = \"laea\" needs the attribute cell_size_m")
            geometry = {"cell_size": float(attrs["cell_size_m"]), "projection": "laea"}
        else:
            lat, lon = (np.asarray(domain[k], np.float64) for k in ("lat_corner", "lon_corner"))
            dlat, dlon = np.diff(lat, axis=0), np.diff(lon, axis=1)
            if not (np.allclose(dlat, dlat.flat[0], rtol=1e-9) and np.allclose(dlon, dlat.flat[0], rtol=1e-9)):
                raise ValueError("crest on the geographic projection needs a regular latitude-longitude grid with "
                                 "equal spacing in both directions; give projection = \"laea\" and cell_size_m "
                                 "for a projected grid")
            geometry = {"cell_size": float(dlat.flat[0]), "projection": "geographic", "top": float(lat[-1, 0])}
        outlets = list(zip(np.asarray(domain["outlet_x"]).reshape(-1).tolist(),
                           np.asarray(domain["outlet_y"]).reshape(-1).tolist()))
        self.grid = D8Grid(north(grids["flow_direction"]), north(grids["flow_accumulation"]), north(grids["dem"]),
                           outlets, codes=str(attrs.get("flow_direction_codes", "simple")), **geometry)
        routing = str(attrs.get("crest_routing", "kinematic"))
        names = KINEMATIC_PARAMS if routing == "kinematic" else LINEAR_PARAMS
        params = {}
        for name in names:
            key = f"crest_{name}"
            if key not in domain:
                raise ValueError(f"the routing domain carries no {key} (crest {routing} routing)")
            value = np.asarray(domain[key])
            params[name] = north(value) if value.shape == shape else value
        # CREST's own water balance does not run; its parameters only shape a state the routing never reads
        params.update({"wm": 100.0, "b": 1.0, "im": 0.0, "ke": 1.0, "fc": 1.0, "iwu": 0.0})
        if int(dt_seconds) != dt_seconds:
            raise ValueError(f"crest needs a whole-second LSM interval, not {dt_seconds}")
        self.dt = float(dt_seconds)
        self.model = Crest(self.grid, params, routing=routing, dt_seconds=int(dt_seconds), mode=config["mode"])
        ny, nx = shape
        # node k reads routing-grid cell (ny - 1 - y) * nx + x (the grid is south first)
        source = (ny - 1 - self.grid.y) * nx + self.grid.x
        self.source = cp.asarray(source.astype(np.int64))
        self.shape = shape
        self.inflow_m3 = cp.zeros((), cp.float64)
        self.node_area_m2 = cp.asarray(self.grid.area.astype(np.float64) * 1e6)
        self.discharge = None

    def step(self, *, surface_mm, subsurface_mm, dt_seconds):
        import cupy as cp
        if float(dt_seconds) != self.dt:
            raise ValueError(f"crest was built for {self.dt} s intervals, given {dt_seconds}")
        rate = cp.float32(1.0 / self.dt)
        overland = cp.ascontiguousarray(surface_mm.reshape(-1)[self.source] * rate, dtype=cp.float32)
        interflow = cp.ascontiguousarray(subsurface_mm.reshape(-1)[self.source] * rate, dtype=cp.float32)
        self.inflow_m3 += ((overland.astype(cp.float64) + interflow) * self.dt * 1e-3 * self.node_area_m2).sum()
        self.discharge = self.model.route(overland_mm_per_s=overland, interflow_mm_per_s=interflow)

    def node_grid(self, values):
        """A per-node device array on the routing grid (south first), NaN off the network."""
        import cupy as cp
        out = cp.full(self.shape[0] * self.shape[1], cp.nan, cp.float32)
        out[self.source] = values.astype(cp.float32)
        return out.reshape(self.shape)

    def output_fields(self):
        if self.discharge is None:
            return {}
        return {"discharge_m3s": self.node_grid(self.discharge)}

    def receipt(self):
        import cupy as cp
        return {"scheme": "crest", "mode": self.model.mode, "routing": self.model.routing, "nodes": int(self.grid.n),
                "routed_inflow_m3": float(cp.asnumpy(self.inflow_m3))}


ADAPTERS = {"diffusive_wave": DiffusiveWaveAdapter, "crest": CrestAdapter}


def build(config, domain, *, dt_seconds, grid_area):
    scheme = config["scheme"]
    if scheme not in ADAPTERS:
        raise NotImplementedError(f"--flood-routing scheme {scheme!r} is not bound to hex yet")
    return ADAPTERS[scheme](config, domain, dt_seconds=dt_seconds, grid_area=grid_area)
