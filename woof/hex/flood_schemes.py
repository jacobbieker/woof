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


ADAPTERS = {"diffusive_wave": DiffusiveWaveAdapter}


def build(config, domain, *, dt_seconds, grid_area):
    scheme = config["scheme"]
    if scheme not in ADAPTERS:
        raise NotImplementedError(f"--flood-routing scheme {scheme!r} is not bound to hex yet")
    return ADAPTERS[scheme](config, domain, dt_seconds=dt_seconds, grid_area=grid_area)
