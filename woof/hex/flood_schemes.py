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
    rates over the interval (mm/s) scaled by each cell's covered area over the node's area, so CREST routes the
    cells' covered volume exactly; CREST's own water balance is not run (the hex land surface stands in).
``local_inertial``
    ``dem`` (ny, nx, m, rows south to north as the corners), ``manning_n`` (a scalar or a grid), optionally
    ``mask`` (ny, nx, nonzero for cells that hold water; all by default), and the attributes ``dx_m`` and
    ``dy_m`` (the solver's cell size), ``alpha`` (eq. 12's factor, 0.7 by default) and ``free_outflow_<edge>``
    (``west``, ``east``, ``south``, ``north``: the normal-depth slope of a free edge; other edges are closed).
    The LSM's surface runoff is the source; its underground runoff leaves the domain (it has no floodplain to
    reach).  The source is scaled by each grid cell's covered area over ``dx_m * dy_m``, so the floodplain
    receives the cells' covered volume exactly.

``hand = true`` (crest or diffusive_wave) adds HAND inundation from the routed discharge: see
:class:`HandLayer` for its variables.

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


def _north(a):
    """A south-first routing-grid array with its rows north first (the D8 network's order)."""
    return np.ascontiguousarray(np.asarray(a)[::-1])


def _d8_grid(domain, shape, label):
    """The D8 network (woof.hex.flood.d8.D8Grid) of a routing domain whose rows run south to north."""
    from woof.hex.flood.d8 import D8Grid
    attrs = domain.get("attrs", {})
    for name in ("flow_direction", "flow_accumulation", "dem", "outlet_x", "outlet_y"):
        if name not in domain:
            raise ValueError(f"the routing domain carries no {name} ({label}'s D8 network)")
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
            raise ValueError(f"{label} on the geographic projection needs a regular latitude-longitude grid with "
                             "equal spacing in both directions; give projection = \"laea\" and cell_size_m "
                             "for a projected grid")
        geometry = {"cell_size": float(dlat.flat[0]), "projection": "geographic", "top": float(lat[-1, 0])}
    outlets = list(zip(np.asarray(domain["outlet_x"]).reshape(-1).tolist(),
                       np.asarray(domain["outlet_y"]).reshape(-1).tolist()))
    return D8Grid(_north(grids["flow_direction"]), _north(grids["flow_accumulation"]), _north(grids["dem"]),
                  outlets, codes=str(attrs.get("flow_direction_codes", "simple")), **geometry)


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
        # running sum from 0, read after each segment's last cell; an empty segment ends where the last one did
        running = cp.concatenate([cp.zeros(1, cp.float64), cp.cumsum(total)])
        at_end = running[self.ends + 1]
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
        attrs = domain.get("attrs", {})
        shape = grid_area.shape
        north = _north
        self.grid = _d8_grid(domain, shape, "crest")
        routing = str(attrs.get("crest_routing", "kinematic"))
        names = KINEMATIC_PARAMS if routing == "kinematic" else LINEAR_PARAMS
        params = {}
        for name in names:
            key = f"crest_{name}"
            if key not in domain:
                raise ValueError(f"the routing domain carries no {key} (crest {routing} routing)")
            value = np.asarray(domain[key])
            params[name] = (north(value) if value.shape == shape
                            else float(value.reshape(-1)[0]) if value.size == 1 else value)
        # CREST's own water balance does not run; its parameters only shape a state the routing never reads
        params.update({"wm": 100.0, "b": 1.0, "im": 0.0, "ke": 1.0, "fc": 1.0, "iwu": 0.0})
        if int(dt_seconds) != dt_seconds:
            raise ValueError(f"crest needs a whole-second LSM interval, not {dt_seconds}")
        self.dt = float(dt_seconds)
        self.channel_threshold = params["th"]
        self.model = Crest(self.grid, params, routing=routing, dt_seconds=int(dt_seconds), mode=config["mode"])
        ny, nx = shape
        # node k reads routing-grid cell (ny - 1 - y) * nx + x (the grid is south first)
        source = (ny - 1 - self.grid.y) * nx + self.grid.x
        self.source = cp.asarray(source.astype(np.int64))
        # the covered-area mean over the node's own area: CREST then routes the cells' covered volume exactly
        covered = np.asarray(grid_area, np.float64).reshape(-1)[source] / (self.grid.area.astype(np.float64) * 1e6)
        self.rate = cp.asarray((covered / self.dt).astype(np.float32))
        self.shape = shape
        self.inflow_m3 = cp.zeros((), cp.float64)
        self.node_area_m2 = cp.asarray(self.grid.area.astype(np.float64) * 1e6)
        self.discharge = None

    def step(self, *, surface_mm, subsurface_mm, dt_seconds):
        import cupy as cp
        if float(dt_seconds) != self.dt:
            raise ValueError(f"crest was built for {self.dt} s intervals, given {dt_seconds}")
        rate = self.rate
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


class LocalInertialAdapter:
    """The surface runoff of each grid cell is the floodplain's source over the interval."""

    def __init__(self, config, domain, *, dt_seconds, grid_area):
        import cupy as cp
        from woof.hex.flood.local_inertial import LocalInertial
        attrs = domain.get("attrs", {})
        shape = grid_area.shape
        for name in ("dem", "manning_n"):
            if name not in domain:
                raise ValueError(f"the routing domain carries no {name} (local_inertial)")
        for name in ("dx_m", "dy_m"):
            if name not in attrs:
                raise ValueError(f"the routing domain carries no attribute {name} (local_inertial's cell size)")
        dem = np.asarray(domain["dem"], np.float32)
        if dem.shape != shape:
            raise ValueError(f"dem must be a {shape} grid, got {dem.shape}")
        manning = np.asarray(domain["manning_n"], np.float32)
        manning = manning if manning.shape == shape else float(manning.reshape(-1)[0])
        mask = None if "mask" not in domain else np.asarray(domain["mask"]) != 0
        boundaries = {edge: float(attrs[f"free_outflow_{edge}"]) for edge in ("west", "east", "south", "north")
                      if f"free_outflow_{edge}" in attrs} or None
        dx, dy = float(attrs["dx_m"]), float(attrs["dy_m"])
        self.dt = float(dt_seconds)
        self.model = LocalInertial(dem, dx=dx, dy=dy, manning_n=manning, mask=mask, mode=config["mode"],
                                   alpha=float(attrs.get("alpha", 0.7)), boundaries=boundaries, dtype="float32")
        # m s-1 per mm over the interval, with the covered area over the solver's cell area
        scale = np.asarray(grid_area, np.float64) / (dx * dy) * 1e-3 / self.dt
        if mask is not None:
            scale = np.where(mask, scale, 0.0)
        self.scale = cp.asarray(scale.astype(np.float32))
        self.inflow_m3 = cp.zeros((), cp.float64)
        self.cell_m2 = dx * dy
        self.stepped = False

    def step(self, *, surface_mm, subsurface_mm, dt_seconds):
        import cupy as cp
        if float(dt_seconds) != self.dt:
            raise ValueError(f"local_inertial was built for {self.dt} s intervals, given {dt_seconds}")
        source = cp.ascontiguousarray(surface_mm * self.scale, dtype=cp.float32)
        self.inflow_m3 += source.astype(cp.float64).sum() * (self.dt * self.cell_m2)
        self.model.step(source, self.dt)
        self.stepped = True

    def output_fields(self):
        if not self.stepped:
            return {}
        return {"depth_m": self.model.depth, "max_depth_m": self.model.max_depth}

    def receipt(self):
        import cupy as cp
        return {"scheme": "local_inertial", "mode": self.model.mode,
                "source_m3": float(cp.asnumpy(self.inflow_m3)),
                "volume_m3": float(cp.asnumpy(self.model.volume())),
                "outflow_m3": float(cp.asnumpy(self.model.outflow_volume()))}


def _param(domain, name, shape):
    """A scalar or a south-first (ny, nx) grid turned north first."""
    value = np.asarray(domain[name], np.float64)
    if value.shape == shape:
        return _north(value)
    if value.size == 1:
        return float(value.reshape(-1)[0])
    raise ValueError(f"{name} must be a scalar or a {shape} grid, got {value.shape}")


class HandLayer:
    """HAND inundation (woof.hex.flood.hand) from the discharge a channel scheme routes, after each of its steps.

    ``hand_method = "power_law"`` (EF5, crest only) reads ``hand_alpha`` and ``hand_beta`` (scalars or grids) and
    each D8 node's CREST discharge.  ``hand_method = "rating_curve"`` (FIM; the only method with diffusive_wave)
    reads ``hand_stage_table`` and ``hand_discharge_table`` ((ncat, m) rating curves, NaN-padded), the grid
    ``hand_catchment_of_cell`` (the table row of each cell, -1 for none) and each catchment's discharge point:
    ``hand_catchment_node`` (network nodes) with diffusive_wave, or ``hand_catchment_x`` and
    ``hand_catchment_y`` (cells, rows counted from the north as ``outlet_y``) with crest.  HAND runs on crest's
    D8 network and threshold (``crest_th``, or ``hand_channel_threshold``); diffusive_wave's domain adds that
    network (``flow_direction``, ``flow_accumulation``, ``dem``, ``outlet_x``, ``outlet_y``) and
    ``hand_channel_threshold``.  The depth is written as ``inundation_depth_m`` on the routing grid (0 off the
    network).
    """

    def __init__(self, inner, config, domain, *, grid_area):
        import cupy as cp
        from woof.hex.flood.hand import Hand, _check_rating_rows
        self.inner = inner
        attrs = domain.get("attrs", {})
        shape = grid_area.shape
        crest = isinstance(inner, CrestAdapter)
        if crest:
            grid = inner.grid
            threshold = (_param(domain, "hand_channel_threshold", shape) if "hand_channel_threshold" in domain
                         else inner.channel_threshold)
        else:
            grid = _d8_grid(domain, shape, "hand")
            if "hand_channel_threshold" not in domain:
                raise ValueError("hand with diffusive_wave needs hand_channel_threshold (the D8 channel cells)")
            threshold = _param(domain, "hand_channel_threshold", shape)
        self.method = str(attrs.get("hand_method", "power_law" if crest else "rating_curve"))
        if self.method not in ("power_law", "rating_curve"):
            raise ValueError(f"hand_method must be power_law or rating_curve, not {self.method!r}")
        if self.method == "power_law" and not crest:
            raise ValueError("hand_method = \"power_law\" needs crest's discharge on the D8 nodes; diffusive_wave "
                             "takes hand_method = \"rating_curve\"")
        self.hand = Hand(grid, channel_threshold=threshold, mode=config["mode"])
        self.shape = shape
        if self.method == "power_law":
            for name in ("hand_alpha", "hand_beta"):
                if name not in domain:
                    raise ValueError(f"the routing domain carries no {name} (hand_method = \"power_law\")")
            # node values on the device once, so a step uploads nothing
            self.alpha, self.beta = (self._device_nodes(_param(domain, n, shape)) for n in ("hand_alpha", "hand_beta"))
        else:
            for name in ("hand_stage_table", "hand_discharge_table", "hand_catchment_of_cell"):
                if name not in domain:
                    raise ValueError(f"the routing domain carries no {name} (hand_method = \"rating_curve\")")
            stage = np.ascontiguousarray(domain["hand_stage_table"], np.float64)
            discharge = np.ascontiguousarray(domain["hand_discharge_table"], np.float64)
            if stage.ndim != 2:
                raise ValueError(f"hand_stage_table must be (ncat, m), got {stage.shape}")
            _check_rating_rows(stage, discharge)
            ncat = stage.shape[0]
            self.stage_table, self.discharge_table = cp.asarray(stage), cp.asarray(discharge)
            catchment = _int_grid(domain, "hand_catchment_of_cell", shape)
            if catchment.max(initial=-1) >= 2**31:
                raise ValueError("hand_catchment_of_cell indices must lie below 2**31")
            self.catchment = cp.asarray(grid.node_values(_north(catchment), np.int32))
            if crest:
                for name in ("hand_catchment_x", "hand_catchment_y"):
                    if name not in domain:
                        raise ValueError(f"the routing domain carries no {name} (each catchment's discharge cell)")
                node_of = {int(c): k for k, c in enumerate(grid.cell)}
                cells = (np.asarray(domain["hand_catchment_y"], np.int64).reshape(-1) * shape[1]
                         + np.asarray(domain["hand_catchment_x"], np.int64).reshape(-1))
                missing = [int(c) for c in cells if int(c) not in node_of]
                if missing:
                    raise ValueError(f"hand_catchment_x/y name cells off crest's D8 network: {missing[:5]}")
                point = np.asarray([node_of[int(c)] for c in cells], np.int64)
                n_point = grid.n
            else:
                if "hand_catchment_node" not in domain:
                    raise ValueError("the routing domain carries no hand_catchment_node (each catchment's network node)")
                point = np.asarray(domain["hand_catchment_node"], np.int64).reshape(-1)
                n_point = int(np.asarray(domain["network_reach_node_offsets"]).reshape(-1)[-1])
            if point.shape != (ncat,):
                raise ValueError(f"the catchments' discharge points hold {point.size} values, the tables {ncat} rows")
            if point.size and (point.min() < 0 or point.max() >= n_point):
                raise ValueError(f"a catchment's discharge point lies outside the scheme's {n_point} nodes")
            self.point = cp.asarray(point)
        self.depth = None

    def _device_nodes(self, value):
        import cupy as cp
        if isinstance(value, float):
            return value
        return cp.asarray(self.hand.grid.node_values(value))

    def step(self, **kwargs):
        import cupy as cp
        self.inner.step(**kwargs)
        if self.method == "power_law":
            depth = self.hand.depth_power_law(self.inner.discharge, self.alpha, self.beta)
        else:
            q = cp.ascontiguousarray(self.inner.discharge[self.point], cp.float64)
            depth = self.hand.depth_rating_curve(q, self.stage_table, self.discharge_table, self.catchment)
        self.depth = cp.ascontiguousarray(self.hand.on_raster(depth)[::-1])

    def output_fields(self):
        fields = dict(self.inner.output_fields())
        if self.depth is not None:
            fields["inundation_depth_m"] = self.depth
        return fields

    def receipt(self):
        out = dict(self.inner.receipt())
        out["hand"] = {"method": self.method, "mode": self.hand.mode, "nodes": int(self.hand.n)}
        return out


ADAPTERS = {"diffusive_wave": DiffusiveWaveAdapter, "crest": CrestAdapter, "local_inertial": LocalInertialAdapter}


def build(config, domain, *, dt_seconds, grid_area):
    scheme = config["scheme"]
    if scheme not in ADAPTERS:
        raise NotImplementedError(f"--flood-routing scheme {scheme!r} is not bound to hex yet")
    adapter = ADAPTERS[scheme](config, domain, dt_seconds=dt_seconds, grid_area=grid_area)
    if config.get("hand"):
        if scheme == "local_inertial":
            raise ValueError("hand needs a channel discharge; local_inertial gives a floodplain depth")
        adapter = HandLayer(adapter, config, domain, grid_area=grid_area)
    return adapter
