"""The coupled sea ice's start on the coupled ocean's mesh (X3-a), opt-in: ``--ocean-mode mpas-ocean`` with sea ice.

E3SM runs its sea ice on the ocean's mesh, so the coupler maps one to the other by copy. Here the sea ice
(v8.4.2's, :class:`.hybrid_seaice.HybridSeaIce`) starts on the same culled mesh the coupled ocean reads (its
init file): the mesh pool is read by the ocean's own stream reader (``stream_io_v842.read_input``: the
block's local edge and vertex order, the connectivity reindexed as MPAS's framework does), so the sea ice's
cells, edges and vertices are the ocean's, word for word. Then ``seaice_init``'s steps in v8.4.2's order:

1. ``seaice_init_mesh`` (:mod:`woof.hex.mpas_seaice.mesh_init_v842`: the rescale to ``earthRadius``, the
   Coriolis parameter, the boundary masks);
2. the column package's parameters, ``initialize_coupler_fields`` and the column variables
   (:mod:`woof.hex.mpas_seaice.column_v842`);
3. the ice state: WOOF's named initial condition (:func:`woof_initial_condition`, below), then v8.4.2's
   ``init_ice_state`` tail (``iceAreaCellInitial``, the initial velocity, the aggregate) and
   ``seaice_reset_coupler_fluxes``.

The velocity solver's basis and the advection's geometry are :class:`.hybrid_seaice.HybridSeaIce`'s
construction (``timestep_v842.initialize``, as ``ice_init_mct`` calls ``seaice_init``).

**The named initial condition** (``woof_named``; user decision D2, 2026-12-15; not v8.4.2's, so not held to
an oracle; every thermodynamic word in it is v8.4.2's own ``init_ice_cice_default`` kernel's):

- area: the atmosphere's sea-ice fraction (``xice``) on each ocean cell, in [0, 1]; cells under
  ``min_area`` (default 1e-6) are ice-free;
- thickness: a :class:`ThicknessSource` (pluggable: an observed-ice reader feeds its own); the default
  takes the atmosphere init's ``icedepth`` where it is positive, else 1 m north of the equator and 0.5 m
  south of it;
- snow: the atmosphere's snow depth over the ice (``snowh``, m), capped as ``init_ice_cice_default``
  caps it, at 0.2 of the ice volume;
- one ice-thickness category per cell, the one whose ``categoryThicknessLimits`` hold the thickness;
  its area, ``area * thickness`` and the snow volume; its surface temperature, ice and snow enthalpy
  profiles from ``colpkg_init_trcr`` (the cice_default kernel run with every cell qualifying, with the
  cell's air temperature and freezing point); every other category, and every ice-free cell, as
  cice_default leaves a cell it does not ice (surface at the freezing point, ``enthalpy_snow(0)``);
  the ice salinity from v8.4.2's initial profile everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from woof.ingest.sea_ice_obs import NORTH_PRIOR_M, SOUTH_PRIOR_M

from woof.hex.errors import ConfigurationRefusal

#: the configs E3SM's cap reads that v8.4.2 lacks (as the hybrid accepts them)
CAP_CONFIGS = {"config_column_physics_type": "column_package", "config_use_data_icebergs": False,
               "config_use_floe_size_distribution": False, "config_use_column_waves": False}
#: a coupled sea ice under the hex atmosphere: v8.4.2's defaults but these (the forcing streams, the sea
#: ice's own mixed layer and its halo exchanges are a standalone run's; one block; the start is WOOF's)
COUPLED_CONFIGS = {"config_use_forcing": False, "config_use_ocean_mixed_layer": False, "config_use_halo_exch": False,
                   "config_do_restart": False, "config_initial_condition_type": "none",
                   "config_ocean_surface_type": "free", "config_use_column_package": True,
                   "config_use_velocity_solver": True,
                   # v8.4.2's defaults are the mushy layer and level melt ponds, whose vertical
                   # thermodynamics are not ported
                   "config_thermodynamics_type": "BL99", "config_sea_freezing_temperature_type": "linear_salt",
                   "config_use_level_meltponds": False}
#: the named initial condition's name (receipts)
INITIAL_CONDITION = "woof_named"
#: default thickness (m) where the source gives none: north, south of the equator (decision D2): the hemisphere
#: prior :mod:`woof.ingest.sea_ice_obs` and :mod:`woof.ocean.seaice` start ocean ice at
DEFAULT_THICKNESS = (NORTH_PRIOR_M, SOUTH_PRIOR_M)
#: the stage the field table is the time step's (the coupled sea ice's pools)
_STAGE = "seaice_step"


def _refuse(knob: str, value, reason: str, declaration: str):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


# ---------------------------------------------------------------------------------------------- thickness


@dataclass
class ThicknessSource:
    """Per ocean cell, the ice thickness (m) to start from and where each came from.

    ``given`` (optional, per cell): a thickness, used where positive and finite (an atmosphere init's
    ``icedepth``, or an observed product's); elsewhere ``default_north`` / ``default_south`` by the sign of
    the latitude. ``name`` says what ``given`` is (receipts)."""

    given: np.ndarray | None = None
    name: str = "icedepth"
    default_north: float = DEFAULT_THICKNESS[0]
    default_south: float = DEFAULT_THICKNESS[1]

    def thickness(self, lat_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(thickness_m, from_given)`` per cell."""
        lat = np.asarray(lat_rad, dtype=np.float64)
        default = np.where(lat >= 0.0, np.float64(self.default_north), np.float64(self.default_south))
        if self.given is None:
            return default, np.zeros(lat.shape, dtype=bool)
        g = np.asarray(self.given, dtype=np.float64).reshape(-1)
        if g.shape != lat.shape:
            raise ValueError(f"the given thickness has {g.size} cells, the ocean {lat.size}")
        use = np.isfinite(g) & (g > 0.0)
        return np.where(use, g, default), use


@dataclass
class SeaIceStartInputs:
    """The atmosphere's view of the ice on each ocean cell (host float64, ``nCellsSolve``): ``fraction``
    (``xice``), ``snow_depth`` (``snowh``, m, over the ice; None: no snow), ``air_temperature`` (K) and the
    thickness source."""

    fraction: np.ndarray
    air_temperature: np.ndarray
    snow_depth: np.ndarray | None = None
    thickness: ThicknessSource = field(default_factory=ThicknessSource)
    min_area: float = 1.0e-6


# ---------------------------------------------------------------------------------------------- configs and pools


def seaice_configs(*, start_time: str, dt: float, overrides: dict | None = None) -> dict:
    """v8.4.2's sea-ice configs for the coupled run: its Registry defaults, :data:`COUPLED_CONFIGS`, the
    cap's, the start and the step; ``overrides`` last."""
    from woof.hex.mpas_seaice import column_v842 as cv
    c = {**cv.default_configs(), **COUPLED_CONFIGS, **CAP_CONFIGS}
    c["config_start_time"] = str(start_time)
    c["config_dt"] = float(dt)
    c.update(overrides or {})
    return c


def _mesh_dims(mesh: dict) -> dict:
    return {"nCells": int(mesh["nCells"]), "nEdges": int(mesh["nEdges"]), "maxEdges": int(mesh["maxEdges"]),
            "maxEdges2": int(mesh["maxEdges2"]), "nVertices": int(mesh["nVertices"]),
            "vertexDegree": int(mesh["vertexDegree"]), "nCellsSolve": int(mesh["nCells"]),
            "nEdgesSolve": int(mesh["nEdges"]), "nVerticesSolve": int(mesh["nVertices"])}


def build_pools(ocean_init, configs: dict) -> dict:
    """The sea ice's device pools on the ocean init's mesh (the time step's field table, every array zero
    but the mesh's, which come from the file as the ocean reads them). Sets the mesh configs
    (``mesh:on_a_sphere``, ``mesh:sphere_radius``) and the packages in ``configs``."""
    import cupy as cp

    from woof.hex.mpas_ocean import stream_io_v842
    from woof.verify import mpas_ocean_stream as _stream
    from woof.verify import mpas_seaice_column_oracle as col
    ocean_config = stream_io_v842.default_config()
    ocean_config["config_start_time"] = configs["config_start_time"]
    host, geometry = stream_io_v842.read_input(ocean_init, config=ocean_config, precision="r8")
    if not geometry.get("mesh:on_a_sphere"):
        _refuse("ocean_init", str(ocean_init), "the coupled sea ice is on the atmosphere's sphere", "a spherical mesh")
    om = host["mesh"]
    dims = _mesh_dims({"nCells": om["nCells"], "nEdges": om["nEdges"], "maxEdges": om["maxEdges"],
                       "maxEdges2": om.get("maxEdges2", 2 * int(om["maxEdges"])), "nVertices": om["nVertices"], "vertexDegree": om["vertexDegree"]})
    configs["oracle_stage"] = _STAGE
    try:
        rows, reg_dims, active = col.field_rows(configs, dims)
    finally:
        del configs["oracle_stage"]
    case = {"dims": {**reg_dims, **dims, "nVertLevels": 0}}
    pools: dict = {}
    missing = []
    for pool, name, kind, fshape, *flag in rows:
        on = flag[0] if flag else True
        p = pools.setdefault(pool, {})
        if kind == _stream.DIM:
            p[name] = int(case["dims"].get(name, reg_dims.get(name, 0)))
            continue
        if not on:
            p[name] = None
            continue
        shp = _stream.shape(case, fshape)
        dtype = np.float64 if kind == _stream.REAL else np.int32
        if pool == "mesh" and name in om and om[name] is not None and not np.isscalar(om[name]):
            value = np.asarray(om[name])
            if tuple(value.shape) != tuple(shp):
                _refuse(f"mesh.{name}", value.shape, f"the sea ice's {name} is {shp}", "the ocean's own mesh")
            p[name] = cp.asarray(np.ascontiguousarray(value, dtype=dtype))
        else:
            if pool == "mesh" and name not in _DERIVED_MESH:
                missing.append(name)
            p[name] = cp.zeros(shp, dtype=dtype)
    if missing:
        _refuse("ocean_init", sorted(missing), "the sea ice reads these mesh fields and the ocean's mesh has none",
                "an ocean init carrying the full MPAS mesh")
    configs["mesh:on_a_sphere"] = True
    configs["mesh:sphere_radius"] = float(geometry["mesh:sphere_radius"])
    for key, value in active.items():
        configs[f"package:{key}"] = value
    for pool in ("mesh", "tracers", "tracers_aggregate"):
        for k in ("nCellsSolve", "nEdgesSolve", "nVerticesSolve"):
            if k in pools.get(pool, {}) or pool == "mesh":
                pools.setdefault(pool, {})[k] = int(dims[k])
    pools.setdefault("diagnostics", {})
    pools["diagnostics"]["xtime"] = configs["config_start_time"]
    pools["diagnostics"]["simulationStartTime"] = configs["config_start_time"]
    # WOOF's own pool (the books' read-only words; there from the start, so a restart finds it)
    from woof.hex.mpas_seaice.column_therm_v842 import unclosed_energy_array
    unclosed_energy_array(pools, int(dims["nCells"]))
    return pools


#: mesh fields the sea ice's init computes (not read from the file)
_DERIVED_MESH = frozenset({"fVertex", "meshDensity", "indexToCellID", "indexToEdgeID", "indexToVertexID", "itimestep"})


# ---------------------------------------------------------------------------------------------- the start


def woof_initial_condition(pools: dict, configs: dict, state, inputs: SeaIceStartInputs) -> dict:
    """The named initial condition (module docstring) into the category state; returns its receipt."""
    import cupy as cp

    from woof.hex.mpas_seaice import column_v842 as cv
    d = state.dims
    n, n_solve, ncat = d["nCells"], d["nCellsSolve"], d["nCategories"]
    nil, nsl = d["nIceLayers"], d["nSnowLayers"]
    lat = cp.asnumpy(pools["mesh"]["latCell"][:n_solve]).astype(np.float64)
    frac = np.clip(np.asarray(inputs.fraction, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if frac.size != n_solve:
        raise ValueError(f"the ice fraction has {frac.size} cells, the sea ice {n_solve}")
    # under land ice (v8.4.2's landIceMask) cice_default ices nothing, so neither does the named start
    iced = (frac >= float(inputs.min_area)) & (cp.asnumpy(pools["ocean_coupling"]["landIceMask"][:n_solve]) == 0)
    h, given = inputs.thickness.thickness(lat)
    hs = (np.zeros(n_solve) if inputs.snow_depth is None
          else np.maximum(np.nan_to_num(np.asarray(inputs.snow_depth, dtype=np.float64).reshape(-1), nan=0.0,
                                        posinf=0.0, neginf=0.0), 0.0))
    limits = cp.asnumpy(pools["initial"]["categoryThicknessLimits"]).astype(np.float64)   # ncat + 1 bounds
    cat = np.clip(np.searchsorted(limits[1:ncat], h, side="right"), 0, ncat - 1)
    # v8.4.2's cice_default kernel twice: every cell iced (the profiles) and none (the ice-free words)
    t = pools["tracers"]
    keys = ("iceAreaCategory", "iceVolumeCategory", "snowVolumeCategory", "surfaceTemperature", "iceEnthalpy",
            "snowEnthalpy", "iceSalinity")
    oc = pools["ocean_coupling"]
    air = pools["atmos_coupling"]["airTemperature"]
    air[:n_solve] = cp.asarray(np.asarray(inputs.air_temperature, dtype=np.float64).reshape(-1))
    sst_saved = oc["seaSurfaceTemperature"].copy()
    runs = {}
    for label, north, south in (("iced", -90.0, -90.0), ("free", 90.0, -90.0)):
        for k in keys:
            t[k][...] = 0.0
        oc["seaSurfaceTemperature"][...] = oc["seaFreezingTemperature"]
        c = {**configs, "config_initial_condition_type": "cice_default", "config_initial_latitude_north": north,
             "config_initial_latitude_south": south}
        _cice_default_only(pools, c, state)
        runs[label] = {k: t[k].copy() for k in keys}
    oc["seaSurfaceTemperature"][...] = sst_saved
    pick = np.zeros((n + 1, ncat), dtype=bool)
    pick[np.flatnonzero(iced), cat[iced]] = True
    sel = cp.asarray(pick)
    for k in ("surfaceTemperature", "iceEnthalpy", "snowEnthalpy", "iceSalinity"):
        a, b = runs["iced"][k], runs["free"][k]
        t[k][...] = cp.where(sel.reshape(sel.shape + (1,) * (a.ndim - 2)), a, b)
    area = np.zeros((n + 1, ncat, 1))
    vol = np.zeros((n + 1, ncat, 1))
    snow = np.zeros((n + 1, ncat, 1))
    cells = np.flatnonzero(iced)
    area[cells, cat[cells], 0] = frac[cells]
    vol[cells, cat[cells], 0] = frac[cells] * h[cells]
    snow[cells, cat[cells], 0] = np.minimum(frac[cells] * hs[cells], 0.2 * vol[cells, cat[cells], 0])
    t["iceAreaCategory"][...] = cp.asarray(area)
    t["iceVolumeCategory"][...] = cp.asarray(vol)
    t["snowVolumeCategory"][...] = cp.asarray(snow)
    del nil, nsl, cv
    return {"initial_condition": INITIAL_CONDITION, "iced_cells": int(iced.sum()),
            "thickness_source": inputs.thickness.name, "thickness_given_cells": int((given & iced).sum()),
            "thickness_default_m": [inputs.thickness.default_north, inputs.thickness.default_south],
            "ice_area_m2": None, "categories": np.bincount(cat[iced], minlength=ncat).tolist()}


def _cice_default_only(pools: dict, configs: dict, state) -> None:
    """``init_ice_cice_default``'s kernel alone (no copy, no velocity, no aggregate)."""
    import cupy as cp

    from woof.hex.mpas_seaice import column_v842 as cv
    d = state.dims
    n_cells, n_solve, ncat = d["nCells"], d["nCellsSolve"], d["nCategories"]
    nil, nsl = d["nIceLayers"], d["nSnowLayers"]
    t, ocean, initial = pools["tracers"], pools["ocean_coupling"], pools["initial"]
    limits = initial["categoryThicknessLimits"]
    cat_area = cp.zeros(ncat, np.float64)
    cat_thickness = cp.zeros(ncat, np.float64)
    cv._function("seaice_initial_category_areas_v842")((1,), (1,), (cat_area, cat_thickness, limits, np.int32(ncat)))
    f64 = cv._f64
    cv._launch("seaice_init_cice_default_v842", n_solve, t["iceAreaCategory"], t["iceVolumeCategory"],
               t["snowVolumeCategory"], t["surfaceTemperature"], t["iceEnthalpy"], t["snowEnthalpy"],
               t["iceSalinity"], pools["atmos_coupling"]["airTemperature"], ocean["seaSurfaceTemperature"],
               ocean["seaFreezingTemperature"], ocean["landIceMask"], pools["mesh"]["latCell"],
               initial["initialSalinityProfile"], initial["initialMeltingTemperatureProfile"], cat_area,
               cat_thickness, f64(configs["config_initial_latitude_north"]),
               f64(configs["config_initial_latitude_south"]), np.int32(n_solve), np.int32(ncat), np.int32(nil),
               np.int32(nsl), np.int32(state.ktherm), np.int32(state.calc_tsfc), np.int32(bool(state.heat_capacity)))
    del n_cells


def initialize(pools: dict, configs: dict, inputs: SeaIceStartInputs, *, sst=None, sss=None) -> dict:
    """``seaice_init``'s mesh and column steps with the named initial condition (module docstring);
    ``sst`` (deg C) and ``sss`` (psu), per ocean cell, are the ocean's surface at the start (the freezing
    point the kernel reads). Returns the receipt."""
    import cupy as cp

    from woof.hex.mpas_seaice import column_v842 as cv
    from woof.hex.mpas_seaice import mesh_init_v842
    mesh_init_v842.initialize(pools, configs)
    n_solve = int(pools["mesh"]["nCellsSolve"])
    oc = pools["ocean_coupling"]
    if sss is not None:
        oc["seaSurfaceSalinity"][:n_solve] = cp.asarray(np.asarray(sss, dtype=np.float64).reshape(-1))
    with cv.stage_context(configs, "init"):
        state = cv.init_parameters(pools, configs, biogeochemistry=True)
        cv.initialize_coupler_fields(pools, configs, state)
        if sst is not None:
            oc["seaSurfaceTemperature"][:n_solve] = cp.asarray(np.asarray(sst, dtype=np.float64).reshape(-1))
        cv.init_variables(pools, configs, state)
        receipt = woof_initial_condition(pools, configs, state, inputs)
        cv.init_ice_state(pools, {**configs, "config_initial_condition_type": "none"}, state)
        cv.reset_coupler_fluxes(pools, configs, state)
    area = cp.asnumpy(pools["tracers_aggregate"]["iceAreaCell"][:n_solve])
    receipt["ice_area_m2"] = float(np.dot(area, cp.asnumpy(pools["mesh"]["areaCell"][:n_solve])))
    return receipt


__all__ = ["CAP_CONFIGS", "COUPLED_CONFIGS", "DEFAULT_THICKNESS", "INITIAL_CONDITION", "SeaIceStartInputs",
           "ThicknessSource", "build_pools", "initialize", "seaice_configs", "woof_initial_condition"]
