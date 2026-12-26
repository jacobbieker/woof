"""WRF-Hydro coupled to the MPAS v8.4.2 suite route's Noah (``--wrf-hydro``, opt-in).

WRF built with ``WRF_HYDRO`` couples its LSM to WRF-Hydro's routing: the LSM reads the ponded head the routing
handed back (SFCHEADRT) and hands it the infiltration excess (INFXSRT) and soil drainage (SOLDRAIN); after the
surface driver the first RK step calls ``wrf_drv_HYDRO`` (dyn_em/module_first_rk_step_part1.F :1093-1097,
``HYDRO_dt = DTBL``), which exchanges SMOIS, SH2O and those planes with the routing.  The hex WOOF route
(R1, woof.hex.wrf_hydro_hex) carries that through WRF's own Noah/Noah-MP; this module carries it on the MPAS
v8.4.2 suite route (R2) for Noah, the hex port of MPAS's ``physics_wrf`` Noah:

* the land-surface slot runs WRF's ``-DWRF_HYDRO`` build of that Noah (woof.hex.mpasphys.noah_wrf_hydro_v842,
  graded word for word against WRF's ``-DWRF_HYDRO`` lsm by tests/test_hex_noah_wrf_hydro_v842_gpu.py) on
  the coupling's planes (``noah_v842.bind_native_pools`` hands them over).  It is compiled as the default
  build is: NVRTC on CUDA, and on Metal (``WOOF_BACKEND=mlx``) woof's CuPy facade translates the same unit to
  Metal Shading Language (woof.hex.metal_lane, docs/dev/mlx-backend.md), so the slot's ``hex-cuda`` port and
  this coupling run on either card;
* right after the land-surface block (Noah, sea ice, the surface diagnostics; driver_v842.begin_step, glue
  ``wrf_hydro``), on the steps the land surface runs, the planes and the owned cells' SMOIS/SH2O cross to the
  routing domain's LSM grid and back through R1's conservative cell <-> grid exchange
  (:class:`woof.hex.wrf_hydro_hex.HexWrfHydroSeam`, the same seam, weights and budget), and the opt-in's
  ``WrfHydroCoupled`` routes on that grid with ``HYDRO_dt`` the land surface's step.

The seam is built at the first land-surface call, from the pools as they stand then (the dominant land use
and soil class under each routing cell follow R1's rule); until the first exchange the planes are zero, as
WRF-Hydro starts them.  The planes are cell rows of the owned cells (``nCellsSolve``).

Noah-MP v5.0 (``sf_noahmp``) couples the same way when its opt-in package loads (``--licence-opt-in ucar-noahmp``,
optional/noahmp_v5 registers it, :func:`register_scheme`): its land-surface slot runs physics_noahmp's -DWRF_HYDRO
translation and reads and writes WRF's Noah-MP planes (sfcheadrt in; infxsrt, soldrain, qtiledrain out).

Refused by name (:func:`refusal`): a land surface other than Noah (and Noah-MP v5.0 with its package; Noah-MP's
WRF_HYDRO hooks are otherwise on R1, ``--physics-suite arwen_mpas_column``), MPAS's native Fortran land slot (it has no hook), config_pbl_interval
(the routing steps on the land surface's own step only when that is the dynamics step), native-file restarts,
checkpoints and moving regions (the routing state is not carried), and same-host ranks, local time stepping
and DA cycling (one card's owned cells).  Without ``--wrf-hydro`` nothing here runs and the route is the run
it was, word for word.  The routing is the opt-in under ``optional/wrf_hydro`` (``WOOF_ENABLE_WRF_HYDRO=1``),
reached only through woof.optin; this module carries no UCAR code.
"""
from __future__ import annotations

import os
from datetime import datetime
from types import SimpleNamespace

OPERATION = "wrf_hydro"
#: WRF's LSM with ported WRF_HYDRO hooks on this route: config_lsm_scheme -> WRF's sf_surface_physics
SCHEMES = {"sf_noah": 2}
#: config_lsm_scheme -> what the receipt says runs
BUILDS = {"sf_noah": "sf_noah (WRF_HYDRO build)"}


def register_scheme(scheme, lsm, build):
    """Couple ``scheme`` (WRF's sf_surface_physics ``lsm``) too: an opt-in package's port, when the package loads.

    woof.hex.licence_gate loads such a package only for a run that names its terms (Noah-MP v5.0,
    optional/noahmp_v5: sf_noahmp with physics_noahmp's -DWRF_HYDRO translation on the MPAS v8.4.2 row); no
    distribution carries one and nothing in woof calls this, so every other run couples Noah only, as before.
    """
    SCHEMES[scheme] = int(lsm)
    BUILDS[scheme] = str(build)


def refusal(arguments, config, layout, *, moving, execution) -> str | None:
    """Why this run cannot carry the coupling, or None (runtime_v842, before any state is built)."""
    from .driver_v842 import Backend, interval_seconds
    scheme = str(config.selectors.get("land_surface", "off"))
    if not config.active("land_surface"):
        return "--wrf-hydro couples the routing to the land surface, and this run has none (config_lsm_scheme = 'off')"
    if scheme not in SCHEMES:
        return (f"--wrf-hydro on the MPAS v8.4.2 suite route couples Noah (config_lsm_scheme = 'sf_noah') only; "
                f"{scheme!r} carries no WRF_HYDRO hook here (Noah-MP's are on the hex WOOF route, "
                "--physics-suite arwen_mpas_column, and, with --licence-opt-in ucar-noahmp in a source checkout, "
                "Noah-MP v5.0's on this route)")
    if scheme != "sf_noah" and getattr(config, "table_key", "mpasphys_v842") != "mpasphys_v842":
        return (f"--wrf-hydro with {scheme!r} couples MPAS v8.4.2's build of it (suite row mpasphys_v842); "
                f"this run's row is {config.table_key}")
    if config.backends.get("land_surface") != Backend.HEX_CUDA:
        return ("--wrf-hydro needs the land-surface slot on its GPU port (hex-cuda, on CUDA or Metal): the WRF_HYDRO "
                f"Noah build is that port's (this run has {config.backends.get('land_surface')})")
    if interval_seconds(config.options.get("config_pbl_interval", "none")) is not None:
        return ("--wrf-hydro with config_pbl_interval is refused: WRF-Hydro routes on the land surface's step, "
                "and this route couples it only where that is the dynamics step")
    if layout.configs.get("config_do_restart"):
        return ("--wrf-hydro with a native-file restart is refused: the routing state (soil and surface heads on "
                "the routing grid, channel, lakes, buckets) is not in the Registry restart stream")
    if moving is not None:
        from .clm_lake_v842 import route_cause, route_remedy
        return ("--wrf-hydro: " + route_cause(moving).removesuffix(":") + " carries no routing state (its "
                "checkpoints hold none); " + route_remedy(moving) + ", or drop --wrf-hydro")
    if execution is not None or getattr(arguments, "samehost_devices", None):
        return ("--wrf-hydro runs on one card's owned cells; same-host ranks, local time stepping and DA cycling "
                "do not carry the routing yet")
    return None


class WrfHydroService:
    """The ``wrf_hydro`` glue and the Noah slot's exchange planes on a physics session's device pool views."""

    def __init__(self, session, cells, *, namelist, start, lsm=2):
        self.session, self.cells, self.namelist = session, cells, namelist
        self.start, self.lsm = start, int(lsm)
        self.seam = None
        self.exchanges = 0

    @staticmethod
    def _soil(provider, name):
        field = provider.field("sfc_input", name)
        return field.reshape(field.shape[0], 1, field.shape[-1])

    def _attach(self, provider, fields):
        """R1's attach on the owned cells, as the pools stand at the first land-surface call."""
        from woof.ingest.soil import NOAH_LAYER_THICKNESS_M
        from woof.wrf_hydro_route import ENV_OUTPUT, gpu_exchange, version
        from ..wrf_hydro_hex import attach
        soil = {name: fields[name].reshape(fields[name].shape[0], 1, fields[name].shape[-1])
                for name in ("smois", "sh2o")}
        if "dzs" in fields:
            # The routing's soil column (zs, soil_centres) is Noah's four layers; MPAS's dzs must be them.
            import numpy as np
            # (Noah reads the first cell's column: run_mpas_surface's first-active-cell convention.)
            dzs = np.asarray(provider.cp.asnumpy(fields["dzs"]), np.float32).reshape(len(NOAH_LAYER_THICKNESS_M), -1)
            if not np.array_equal(dzs[:, 0], np.asarray(NOAH_LAYER_THICKNESS_M, np.float32)):
                raise ValueError("--wrf-hydro: MPAS's soil layers (dzs) are not Noah's 0.1/0.3/0.6/1.0 m, which "
                                 "the routing's soil column is built on")
        dt = float(provider["scalar_state"]["dt_pbl"])
        driver = SimpleNamespace(fields={**soil, "ivgtyp": fields["ivgtyp"], "isltyp": fields["isltyp"]},
                                 bldt_seconds=dt)
        self.seam = attach(driver, self.cells, namelist=self.namelist, start_time=self.start,
                           dzs=NOAH_LAYER_THICKNESS_M, lsm=self.lsm, output_dir=os.environ.get(ENV_OUTPUT),
                           gpu_exchange=gpu_exchange(), version=version())

    def planes(self, provider, fields):
        """The Noah slot's ``wrf_hydro`` planes (noah_v842.run_mpas_surface), attaching at the first call."""
        if self.seam is None:
            self._attach(provider, fields)
        return self.seam.planes

    def step(self, call):
        """wrf_drv_HYDRO after the land-surface block: the exchange with the routing on the owned cells."""
        if self.seam is None:
            raise RuntimeError("the WRF-Hydro exchange ran before the first land-surface call")
        provider = self.session.device_pools
        provider.begin(call, {})
        try:
            self.seam.exchange({name: self._soil(provider, name) for name in ("smois", "sh2o")})
        finally:
            provider.commit()
        self.exchanges += 1

    def receipt(self):
        if self.seam is None:
            return {"attached": False}
        return {"attached": True, "exchanges": self.exchanges, **self.seam.receipt()}

    def callbacks(self):
        return {OPERATION: self.step}


def attach(session, mesh, *, start, scheme, solve_cells=None) -> dict | None:
    """Put the coupling on ``session`` (its ``wrf_hydro_service`` and the ``wrf_hydro`` glue) when the launch
    asks for it (woof.wrf_hydro_route.configured); None, touching nothing, otherwise."""
    from woof.wrf_hydro_route import configured
    namelist = configured()
    if namelist is None:
        return None
    if getattr(session, "device_pools", None) is None:
        raise RuntimeError("--wrf-hydro on the MPAS suite route runs on the device pool views (CUDA or Metal); "
                           "this session has none")
    from woof import optin
    optin.load("wrf_hydro")  # the opt-in's refusal, by name, before the first step
    from ..hydro_remap import mesh_cells
    cells = mesh_cells(mesh)
    if solve_cells is not None and int(solve_cells) not in (len(cells.area), len(cells.area) + 1):
        raise ValueError(f"--wrf-hydro: the land surface runs on {int(solve_cells)} owned cells and the exchange "
                         f"is built on the mesh's {len(cells.area)}; a limited-area mesh whose owned cells are not "
                         "its cells is not coupled yet")
    when = datetime.strptime(str(start).strip(), "%Y-%m-%d_%H:%M:%S")
    service = WrfHydroService(session, cells, namelist=namelist, start=when,
                              lsm=SCHEMES[scheme])
    session.wrf_hydro_service = service
    session.hooks.external.update(service.callbacks())
    return {"namelist": namelist, "lsm": BUILDS[scheme], "start": when.isoformat()}


def enabled(session_or_hooks) -> bool:
    """The driver's test: the session bound the ``wrf_hydro`` glue (attach)."""
    return OPERATION in getattr(session_or_hooks, "external", {})
