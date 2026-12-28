"""The opt-in flood and river routing (woof.hex.flood) on the hex land surface's runoff.

``--flood-routing FLOOD.toml`` (woof.flood_route) names one scheme of :mod:`woof.hex.flood` and a routing domain:
a regular grid given by its cell corners, with the scheme's inputs on it.  After every land-surface call the
hex column driver hands its fields to :meth:`HexFloodSeam.exchange` (the hook right after WRF-Hydro's in
woof.core.physics), which

* takes the LSM's runoff over the step, the increments of the accumulated ``sfcrunoff`` (surface) and
  ``udrunoff`` (underground) in mm, as cell planes on the device;
* maps them to the routing grid through the conservative cell <-> grid exchange of WRF-Hydro on hex
  (woof.hex.hydro_remap, the device route woof.hex.hydro_remap_gpu): a grid value is the overlap-weighted mean
  of the cells under it, so the grid receives exactly the covered part of the cells' runoff volume;
* steps the scheme on the device over the LSM interval: CREST's routing of that runoff (the hex land surface
  stands in for CREST's own water balance), the local-inertial floodplain, or the diffusive-wave channel network (each grid cell drains into the network node ``node_of_cell`` names);
* optionally maps the routed discharge to an inundation depth by HAND.

Nothing returns to the cells: the routing is one-way (the land surface keeps its own soil water), so the
atmosphere's words are those of a run without the routing.  Every plane and the scheme's state stay on the
device; the host sees the routing grid only at the output interval (``output_interval_minutes``), when its
fields are written to ``flood_routing_<time>.nc`` in the output directory, and once at the end for the receipt.

Without ``--flood-routing`` nothing here runs: :func:`attach_host` returns None, the driver carries no
``flood_routing`` attribute and the forecast is byte-identical to a run without this module.  Refused by name:
the MPAS v8.4.2 suite route (its land surface does not reach this hook), checkpoints and restarts (the routing
state is not checkpointed), launch modes that never attach (:func:`refuse_unwired`).
"""
from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)
#: the LSM's accumulated runoff fields the seam differences each call (mm)
RUNOFF_FIELDS = ("sfcrunoff", "udrunoff")
#: the backends the device route is built and checked on (as woof.hex.wrf_hydro_hex)
DEVICE_BACKENDS = ("cuda", "mlx")


class HexFloodSeam:
    """The hex column driver's ``flood_routing`` seam: runoff increments, the exchange, the scheme."""

    def __init__(self, scheme, exchange, device, *, columns, dt_seconds, start_time, output_dir,
                 output_interval_s, config):
        import cupy as cp
        self.scheme = scheme
        self.remap = exchange
        self.device = device
        self.columns, self.ncells = int(columns), len(exchange.cell_area)
        self.dt = float(dt_seconds)
        self.start = start_time
        self.output_dir = Path(output_dir)
        self.output_interval = float(output_interval_s)
        self.config = dict(config)
        ny, nx = exchange.shape
        self._previous = {name: None for name in RUNOFF_FIELDS}
        self._increment = {name: cp.zeros((1, self.columns), cp.float32) for name in RUNOFF_FIELDS}
        self.grid = {name: cp.zeros((ny, nx), cp.float32) for name in RUNOFF_FIELDS}
        self._grid64 = cp.zeros((ny, nx), cp.float64)
        self.cycles = 0
        self.seconds = 0.0
        self._next_output = self.output_interval
        self.written: list[str] = []

    def lsm_kwargs(self) -> dict:
        return {}

    def _runoff_increments(self, fields):
        """The step's runoff (mm) per cell from the accumulated fields, on the device."""
        for name in RUNOFF_FIELDS:
            field = fields[name]
            if tuple(field.shape) != (1, self.columns):
                raise ValueError(f"{name} has shape {tuple(field.shape)}, the seam {self.columns} columns")
            previous = self._previous[name]
            if previous is None:
                raise RuntimeError("the flood routing seam was not given its starting accumulations "
                                   "(HexFloodSeam.start_from)")
            self._increment[name][...] = field - previous
            previous[...] = field

    def start_from(self, fields) -> None:
        """Take the accumulations the run starts from (the spin-up's), so the first exchange routes the first
        step's runoff."""
        for name in RUNOFF_FIELDS:
            self._previous[name] = fields[name].astype(fields[name].dtype, copy=True)

    def _to_grid(self, plane, out):
        if self.device is not None:
            self.device.to_grid(plane, fields=1, stride=self.columns, exact=self._grid64, out=out)
        else:
            import cupy as cp
            cells = cp.asnumpy(plane).reshape(-1)[:self.ncells].astype(np.float64)
            out[...] = cp.asarray(self.remap.to_grid(cells).astype(np.float32).reshape(out.shape))

    def exchange(self, fields) -> None:
        """One routing interval after the land surface: runoff to the grid, the scheme over ``dt``."""
        self._runoff_increments(fields)
        for name in RUNOFF_FIELDS:
            self._to_grid(self._increment[name], self.grid[name])
        self.scheme.step(surface_mm=self.grid["sfcrunoff"], subsurface_mm=self.grid["udrunoff"],
                         dt_seconds=self.dt)
        self.cycles += 1
        self.seconds += self.dt
        if self.seconds + 1e-6 >= self._next_output:
            self.write()
            self._next_output += self.output_interval

    def write(self) -> Path:
        """The routing grid's fields now, as ``flood_routing_<YYYY-mm-dd_HH:MM:SS>.nc``."""
        import cupy as cp
        from netCDF4 import Dataset
        valid = self.start + timedelta(seconds=self.seconds)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"flood_routing_{valid:%Y-%m-%d_%H:%M:%S}.nc"
        ny, nx = self.remap.shape
        out = dict(self.scheme.output_fields())
        out.update({f"lsm_{name}_mm": value for name, value in self.grid.items()})
        with Dataset(path, "w") as ds:
            ds.createDimension("south_north", ny)
            ds.createDimension("west_east", nx)
            ds.setncattr("scheme", self.config["scheme"])
            ds.setncattr("mode", self.config["mode"])
            ds.setncattr("valid_time", f"{valid:%Y-%m-%d_%H:%M:%S}")
            ds.setncattr("seconds_since_start", self.seconds)
            for name, value in out.items():
                host = np.asarray(cp.asnumpy(value))
                dims = ("south_north", "west_east") if host.shape == (ny, nx) else (f"n_{name}",)
                if dims[0].startswith("n_"):
                    ds.createDimension(dims[0], host.size)
                    host = host.reshape(-1)
                ds.createVariable(name, host.dtype, dims)[...] = host
        self.written.append(str(path))
        return path

    def history_fields(self) -> dict:
        return {}

    def digest_arrays(self) -> dict:
        out = {f"flood_routing/lsm/{k}": v for k, v in self.grid.items()}
        out.update({f"flood_routing/{k}": v for k, v in self.scheme.output_fields().items()})
        return out

    def receipt(self) -> dict:
        route = ({"device": True} if self.device is not None else {"device": False})
        return {"exchange": self.remap.receipt, "exchange_route": route, "scheme": self.scheme.receipt(),
                "config": self.config, "cycles": self.cycles, "written": list(self.written)}


def _device_exchange(exchange):
    """The device route of the exchange, or (None, why not), as woof.hex.wrf_hydro_hex does."""
    from woof import backend
    name = backend.active()
    if name not in DEVICE_BACKENDS:
        return None, f"no device exchange on woof backend {name!r}"
    from .hydro_remap_gpu import DeviceExchange
    try:
        return DeviceExchange(exchange), None
    except Exception as exc:  # noqa: BLE001 -- any failure leaves the host route, which the log names
        return None, f"{type(exc).__name__}: {exc}"


def read_domain(path) -> dict:
    """The routing domain file: ``lat_corner``/``lon_corner`` ((ny + 1, nx + 1), degrees, row 0 south) and the
    scheme's input variables, as host arrays; its global attributes as ``attrs``."""
    from netCDF4 import Dataset
    with Dataset(path) as ds:
        ds.set_auto_mask(False)
        out = {name: np.asarray(var[...]) for name, var in ds.variables.items()}
        out["attrs"] = {name: ds.getncattr(name) for name in ds.ncattrs()}
    for name in ("lat_corner", "lon_corner"):
        if name not in out:
            raise ValueError(f"{path} carries no {name}: the routing grid's cell corners are needed for the "
                             "conservative exchange with hex cells")
    return out


def build_scheme(config, domain, *, dt_seconds, grid_area):
    """The scheme adapter :mod:`woof.hex.flood_schemes` builds for ``config`` on ``domain``."""
    from .flood_schemes import build
    return build(config, domain, dt_seconds=dt_seconds, grid_area=grid_area)


def attach(driver, cells, *, config, start_time, output_dir):
    """Couple the routing ``config`` names to the hex column ``driver`` (cells ``cells``); None without one."""
    if config is None:
        return None
    if getattr(driver, "flood_routing", None) is not None:
        raise ValueError("the hex column driver already carries a flood routing")
    from .hydro_remap import CellGridExchange, grid_cells
    domain = read_domain(config["domain"])
    lat, lon = (np.asarray(domain[name], np.float64) for name in ("lat_corner", "lon_corner"))
    shape = (lat.shape[0] - 1, lat.shape[1] - 1)
    exchange = CellGridExchange.build(cells, grid_cells(lat, lon, radius_m=cells.radius_m), shape)
    fields = driver.fields
    missing = [name for name in RUNOFF_FIELDS if name not in fields]
    if missing:
        raise NotImplementedError(f"--flood-routing: the hex land surface carries no {missing}")
    columns, ncells = int(fields["sfcrunoff"].shape[-1]), len(cells.area)
    if columns not in (ncells, ncells + 1):
        raise ValueError(f"the column driver carries {columns} columns and the mesh {ncells} cells")
    device, reason = _device_exchange(exchange)
    if device is None:
        LOG.warning("flood routing on hex: the cell <-> grid exchange runs on the host: %s", reason)
    dt = float(driver.bldt_seconds)
    scheme = build_scheme(config, domain, dt_seconds=dt,
                          grid_area=np.asarray(exchange.grid_area, np.float64).reshape(shape))
    seam = HexFloodSeam(scheme, exchange, device, columns=columns, dt_seconds=dt, start_time=start_time,
                        output_dir=output_dir, output_interval_s=60.0 * config["output_interval_minutes"],
                        config=config)
    seam.start_from(fields)
    driver.flood_routing = seam
    return seam


def attach_host(backend, host, *, start_time, cycling=None):
    """The hex WOOF route's attach (woof.hex.drivers.run_cuda_v841_forecast): the routing ``--flood-routing``
    names on the column physics driver of ``backend``, or None."""
    from woof.flood_route import configured, output_dir
    config = configured()
    if config is None:
        return None
    if cycling is not None and (cycling.get("restart_from") is not None or cycling.get("checkpoint_steps")):
        raise NotImplementedError("--flood-routing neither writes nor resumes checkpoints: the routing state "
                                  "(storages, depths and discharges on the routing grid) is not checkpointed")
    seam = getattr(backend, "_seam", None)
    driver = getattr(seam, "_driver", None)
    if driver is None or not hasattr(driver, "fields") or "sfcrunoff" not in driver.fields:
        raise NotImplementedError("--flood-routing runs on the hex WOOF column route only: this route's land "
                                  "surface does not reach the hook")
    from .hydro_remap import mesh_cells
    attached = attach(driver, mesh_cells(host["prepared"].mesh), config=config, start_time=start_time,
                      output_dir=output_dir())
    print(json.dumps({"flood_routing": attached.receipt()}, default=str), flush=True)
    return attached


def finish(seam) -> None:
    """Write the last fields and the receipt at the end of the run."""
    if seam is None:
        return
    if not seam.written or seam.written[-1] != str(
            seam.output_dir / f"flood_routing_{seam.start + timedelta(seconds=seam.seconds):%Y-%m-%d_%H:%M:%S}.nc"):
        seam.write()
    (seam.output_dir / "flood_routing_receipt.json").write_text(
        json.dumps(seam.receipt(), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def refuse_unwired(mode):
    """Refuse a launch mode that never reaches :func:`attach_host` when the launch asks for flood routing."""
    from woof.flood_route import configured
    if configured() is not None:
        raise NotImplementedError(f"--flood-routing with {mode}: that path does not attach the routing; run the "
                                  "routed forecast on one card, as a single member, without active local time "
                                  "stepping")


__all__ = ["HexFloodSeam", "attach", "attach_host", "finish", "read_domain", "refuse_unwired"]
