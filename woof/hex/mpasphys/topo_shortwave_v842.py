"""WRF's ``slope_rad`` and ``topo_shading`` on the MPAS-A v8.4.2 physics path (WOOF-only, opt-in).

MPAS v8.4.2 has no slope or terrain-shadow option: its land surface reads the shortwave a flat cell receives.
These are WRF's ``&physics slope_rad`` / ``topo_shading`` / ``shadlen`` (WRF v4.7.1, Registry default 0, 0,
25000 m), given on this route as ``--physics slope_rad=1`` (and ``topo_shading=1``, ``shadlen=METRES``).  Off,
the default, the driver calls nothing and the receipt is unchanged.  The receipt of a run with them on names
them under ``topo_shortwave`` as WRF options.

The arithmetic is the WOOF column route's (hex R1), with no copy here: the slope statics and the shadow march
over the mesh's own neighbours are woof.hex.slope_statics and woof.hex.topo_shading, and the kernels are
woof.core.topo_radiation's (WRF's ``TOPO_RAD_ADJ_DRVR``, ``toposhad`` on the mesh, ``DIFFUSE_FRAC``).  This
module only hands MPAS's words to them, at three glue seats of the physics driver (driver_v842.begin_step):

``topo_sw_radiation``
    On each shortwave step, after the radiation slots and before any every-step shortwave service (FARMS,
    swint) rewrites the surface flux, as WRF's radiation driver computes them inside its radiation step
    (module_radiation_driver.F:2894-2927 and ``toposhad``): the diffuse fraction of the surface shortwave from
    the RRTMG call's ``swddif`` / ``swdnb``; the call's zenith cosine (MPAS's ``coszr``, at the radiation
    interval's midpoint as WRF's), its hour angle by the same statement, and its declination (MPAS's
    ``radconst``); with ``topo_shading = 1`` the terrain shadow mask on the mesh.  They are held until the next
    shortwave call, as WRF holds them.
``topo_sw_adjust`` / ``topo_sw_restore``
    Around the land surface and sea ice (and the CLM lake service), as WRF's surface driver scales SWDOWN and
    GSW before its land-surface calls and puts the flat values back after them
    (module_surface_driver.F:1920-1936, :4461-4481): ``swdnb`` and ``gsw`` become the flux on the cell's
    slope.  MPAS's Noah, Noah-MP, sea ice and the lake service read ``gsw`` (as ``gsw / (1 - sfc_albedo)``),
    so the adjustment is prognostic there, as in WRF; history keeps the flat flux.

WRF's own conditions carry over: the adjustment needs a longwave scheme on (WRF's ``radiation =
ra_lw_physics > 0``), a land surface to hand the flux to, and here the RRTMG shortwave, whose surface diffuse
flux sets the diffuse fraction.  ``topo_shading = 1`` (or ``shadlen``) without ``slope_rad = 1`` is refused:
WRF computes the mask only for the adjustment, so it would be accepted and never read.

MPAS's ocean mixed layer (the OML slot, and the PWP columns that run in it) reads ``gsw`` too.  WRF calls its
ocean driver inside the same bracket, after the land surface and before the restore
(module_surface_driver.F:4486-4506 in WRF 4.8.1, between the adjustment at :1987 and the restore at :4575), so
it reads the slope flux; MPAS calls the OML before the land surface, so the driver brackets the OML slot on its
own (``topo_sw_adjust`` / ``topo_sw_restore`` around it) and it reads the same slope flux as in WRF.

Limited-area meshes: one card owns every cell of a cull (the pools' garbage column comes after them), so the slope
fit and the march run on those cells.  The fit uses the neighbours present at the outer ring, and the march ends
at the boundary as WRF's ends at its domain edge: a cull's missing neighbours become ``OUTSIDE`` in the march's
table (woof.hex.topo_shading), exactly as on the column route.

Checkpoints: the held radiation call (diffuse fraction, zenith cosine, hour angle, declination, shadow mask) is
what the surface reads between two shortwave calls, so a checkpoint carrier holds it (``topo_shortwave``,
:meth:`TopoShortwaveService.restart_state`) and a resume puts it back (:func:`restore_carried`), as WRF's
restart carries them in its state.  The slope statics are the mesh fit on the init's terrain, rebuilt the same on
resume.  A resume whose slope settings differ from the checkpoint's, or that adds or drops slope_rad, is refused
by name (:func:`resume_refusal`).  Still refused by name (:func:`refusal`): a native restart file with no
continuation (exact mode), a moving region (its cells change), and a run split across ranks or LTS classes (the
shadow march reads one card's mesh).
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

F = np.float32
#: ``--physics`` spelling of WRF's options; engine extension, never a Registry key.
KEYS = ("slope_rad", "topo_shading", "shadlen")
#: WRF's Registry default for shadlen (metres).
SHADLEN_DEFAULT = 25000.0
OPERATIONS = ("topo_sw_radiation", "topo_sw_adjust", "topo_sw_restore")
#: The receipt's note on where the options come from.
ORIGIN = ("WRF &physics option (module_surface_driver.F TOPO_RAD_ADJ_DRVR, module_radiation_driver.F "
          "toposhad); MPAS v8.4.2 has no slope or terrain-shadow option")


def _switch(value: Any, key: str) -> int:
    text = str(value).strip().strip("\"'")
    if text not in ("0", "1"):
        raise ValueError(f"--physics {key}={value}: 0 (off) or 1 (on), as WRF's {key}")
    return int(text)


def enabled(config) -> bool:
    """Whether the run selects WRF's slope_rad on this route."""
    return bool(getattr(config, "topo_shortwave", None))


def configure(config, explicit: Mapping[str, Any] | None):
    """The route's DriverConfig with WRF's slope_rad / topo_shading laid on (``config.topo_shortwave``).

    Nothing named, or ``slope_rad = 0`` alone, returns ``config`` itself, so the receipt is word for word what it
    was."""
    explicit = {k: str(v).strip() for k, v in dict(explicit or {}).items()}
    if not explicit:
        return config
    unknown = sorted(set(explicit) - set(KEYS))
    if unknown:
        raise ValueError(f"unknown slope/shading options {unknown}; known: {list(KEYS)}")
    slope = _switch(explicit.get("slope_rad", 0), "slope_rad")
    shading = _switch(explicit.get("topo_shading", 0), "topo_shading")
    try:
        shadlen = float(explicit.get("shadlen", SHADLEN_DEFAULT))
    except ValueError:
        raise ValueError(f"--physics shadlen={explicit['shadlen']}: a distance in metres") from None
    if not (np.isfinite(shadlen) and shadlen > 0):
        raise ValueError(f"--physics shadlen={explicit['shadlen']}: a positive distance in metres")
    if (shading or "shadlen" in explicit) and not slope:
        raise ValueError("topo_shading and shadlen act only with slope_rad=1: WRF computes the terrain shadow for "
                         "the slope adjustment alone, so it would be accepted and never read")
    if "shadlen" in explicit and not shading:
        raise ValueError("shadlen is the shadow search distance of topo_shading=1; without it the distance "
                         "would be accepted and never read")
    if not slope:
        return config
    if not hasattr(config, "topo_shortwave"):
        raise ValueError(f"slope_rad=1 is carried by the MPAS v8.4.2 suites' driver; the suite route "
                         f"{getattr(config, 'suite', None)!r} has no seat for it")
    selectors, active = config.selectors, config.active
    if not active("radiation_sw") or selectors.get("radiation_sw") != "rrtmg_sw":
        raise ValueError("slope_rad=1 needs the RRTMG shortwave (config_radt_sw_scheme='rrtmg_sw'), whose surface "
                         f"diffuse flux sets the diffuse fraction; this run has radiation_sw="
                         f"{selectors.get('radiation_sw')!r}")
    if not active("radiation_lw"):
        raise ValueError("slope_rad=1 needs a longwave scheme on: WRF adjusts the surface shortwave only with "
                         "ra_lw_physics > 0 (module_surface_driver.F:1918)")
    if not active("land_surface"):
        raise ValueError("slope_rad=1 scales the shortwave the land surface reads, and this run has no land "
                         "surface scheme: it would be accepted and never read")
    from dataclasses import replace
    from types import MappingProxyType
    return replace(config, topo_shortwave=MappingProxyType(
        dict(slope_rad=1, topo_shading=shading, shadlen=shadlen)))


def receipt(config) -> dict[str, Any]:
    return {**dict(config.topo_shortwave), "origin": ORIGIN}


def refusal(arguments, config, layout, *, moving, execution) -> str | None:
    """Why this run cannot hold the slope state, or None (runtime_v842)."""
    if not enabled(config):
        return None
    lead = "--physics slope_rad=1 on the MPAS suite route"
    if layout.configs.get("config_do_restart") and getattr(moving, "carrier", None) is None:
        # A resume from a carrier (--restart-from, or a correct-mode native restart's continuation) marks the layout
        # as a restart itself (moving_v842.MovingRoute.mark_restart) and carries the held call; this is a native
        # restart file with no carrier: exact mode, or a file another engine wrote.
        return (f"{lead}: a native-file restart with no continuation beside it has no carrier for the radiation "
                "call's sun, diffuse fraction and shadow the surface reads between shortwave calls; resume a "
                "correct-mode continuation or --restart-from checkpoint, or run it from a cold start")
    if moving is not None and not getattr(moving, "fixed_mesh", False):
        # A checkpoint, restart or DA analysis on the run's own mesh carries the held call (restart_state); a move
        # would put it on another member's cells.
        from .clm_lake_v842 import route_cause, route_remedy
        return (f"{lead}: " + route_cause(moving).removesuffix(":") + " carries no slope state onto another mesh "
                "(the radiation call's sun, diffuse fraction and shadow are per cell); " + route_remedy(moving)
                + ", or drop slope_rad")
    from .features_v842 import splits_mesh
    if splits_mesh(execution) or getattr(arguments, "samehost_devices", None):
        return (f"{lead} with a same-host rank or LTS class: the slope fit and the shadow march read one card's "
                "whole mesh")
    return None


def _settings(block) -> dict[str, Any] | None:
    if not block:
        return None
    return {key: block.get(key) for key in KEYS}


def _describe(settings) -> str:
    if settings is None:
        return "without slope_rad"
    text = "slope_rad=1"
    if settings.get("topo_shading"):
        text += f", topo_shading=1, shadlen={float(settings['shadlen']):g}"
    return text


def resume_refusal(carried_config: Mapping[str, Any] | None, config: Mapping[str, Any] | None) -> str | None:
    """Why a resume cannot continue the checkpoint's slope settings, or None (checkpoint_v842.bind_inputs).

    Both arguments are physics receipts (DriverConfig.receipt) as JSON: the checkpoint's and this run's.  The held
    radiation call was made for the checkpoint's settings (a shadow mask exists only with topo_shading=1, for its
    shadlen), so a resume that adds, drops or changes them would read a held state no straight run has."""
    carried = _settings((carried_config or {}).get("topo_shortwave"))
    ours = _settings((config or {}).get("topo_shortwave"))
    if carried == ours:
        return None
    return (f"--physics slope_rad: the checkpoint ran {_describe(carried)} and this resume asks "
            f"{_describe(ours)}; the held radiation call (sun, diffuse fraction, shadow) belongs to the "
            "checkpoint's settings, so resume with the same slope_rad/topo_shading/shadlen")


def restore_carried(session, carrier: Mapping[str, Any]) -> dict[str, Any] | None:
    """Put a checkpoint's held radiation call back on ``session`` (runtime_v842, on a resume), or refuse by name
    when the carrier and this run disagree on slope_rad.  Returns the receipt row, or None when neither has it."""
    service = getattr(session, "topo_shortwave", None)
    carried = carrier.get("topo_shortwave")
    if service is None and carried is None:
        return None
    if service is None:
        raise ValueError(f"--physics slope_rad: the checkpoint ran {_describe(_settings(carried.get('settings')))}; "
                         "this run does not, and would "
                         "drop the held radiation call; resume with the same slope options")
    if carried is None:
        raise ValueError(f"--physics slope_rad: this run asks {_describe(service.settings)}, and the checkpoint "
                         "carries no held radiation call (it was sealed without slope_rad); resume without it")
    return service.restore_state(carried)


class TopoShortwaveService:
    """The three glue operations on a physics session's device pool views."""

    def __init__(self, session):
        self.session = session
        self.settings = dict(session.config.topo_shortwave)
        self.shading = bool(self.settings["topo_shading"])
        self.mesh = None
        self.statics = None
        self.held = None
        self.save = None
        #: WRF's SWNORM: the slope-affected SWDOWN of the last surface call (owned cells).
        self.swnorm = None

    def bind_mesh(self, mesh) -> None:
        """The run's mesh (woof.hex.mesh.Mesh), read once for the slope fit and the shadow statics."""
        self.mesh = mesh

    # -- the glue operations ---------------------------------------------------------------------------------
    def _pools(self, call, body):
        provider = self.session.device_pools
        provider.begin(call, {})
        try:
            nc = int(provider.session.layout.dimensions["nCellsSolve"])
            return body(provider, provider.cp, provider["diag_physics"], nc)
        finally:
            provider.commit()

    def _own(self, cp, array, nc):
        return cp.array(array[:nc], dtype=cp.float32, copy=True)

    def _ensure_statics(self, provider, cp, nc):
        if self.statics is not None:
            return self.statics
        if self.mesh is None:
            raise RuntimeError("slope_rad=1: the run's mesh was not bound to the slope service")
        from woof.hex.cuda_physics_v841 import _mesh_value
        cells = int(np.asarray(_mesh_value(self.mesh, "latCell")).size)
        if cells != nc:
            # A limited-area mesh on one card owns all its cells (nCellsSolve = nCells; the pools' garbage column
            # comes after them), so this is a mesh split across cards or ranks.
            raise ValueError(f"slope_rad=1: the mesh has {cells} cells and this card owns {nc}; the slope fit and "
                             "shadow march read one card's whole mesh, which a split run does not hold")
        mesh_pool, constants = provider["mesh"], provider["constants"]
        # The fit reads the host mesh and the pool's terrain: both must hold the cells in one order.
        host_lat = np.asarray(_mesh_value(self.mesh, "latCell"), dtype=np.float32).reshape(-1)
        if not np.array_equal(host_lat, cp.asnumpy(self._own(cp, mesh_pool["latCell"], nc))):
            raise ValueError("slope_rad=1: the run's mesh and the physics pools hold the cells in different "
                             "orders (or meshes); the slope fit would pair each cell with another's terrain")
        degrad = F(constants["degrad"])
        height = self._own(cp, mesh_pool["zgrid"][0], nc)
        from woof.hex.slope_statics import mesh_slope_aspect
        slope, azimuth = mesh_slope_aspect(self.mesh, cp.asnumpy(height).astype(np.float64))
        statics = dict(ht=height, slope=cp.asarray(slope), slp_azi=cp.asarray(azimuth),
                       # MPAS's own degrees, as its shortwave forms them (rrtmg_sw_v842.radiation_sw_from_MPAS)
                       xlat=cp.ascontiguousarray(self._own(cp, mesh_pool["latCell"], nc) / degrad),
                       xlong=cp.ascontiguousarray(self._own(cp, mesh_pool["lonCell"], nc) / degrad))
        if self.shading:
            from woof.hex.topo_shading import mesh_shadow_statics
            neighbours, geometry = mesh_shadow_statics(self.mesh)
            statics["shadow"] = (cp.asarray(neighbours.reshape(-1, nc)), cp.asarray(geometry.reshape(-1, nc)))
        self.statics = statics
        return statics

    def radiation(self, call):
        """``topo_sw_radiation``: what WRF's radiation driver leaves for the surface driver."""
        def body(provider, cp, diag, nc):
            from woof.core.topo_radiation import diffuse_fraction, mesh_terrain_shadow
            s = self._ensure_statics(provider, cp, nc)
            constants, scalars = provider["constants"], provider["scalar_state"]
            degrad, dpd = F(constants["degrad"]), F(constants["dpd"])
            def table(name):
                return provider.native.get_table("mpas_atmphys_manager." + name)[0][()]
            julian, gmt = table("curr_julday"), F(table("gmt"))
            engine = getattr(provider, "rrtmg_sw_v842_resources", None)
            if engine is None:
                raise RuntimeError("slope_rad=1 reads the RRTMG shortwave's declination, and the slot's engine "
                                   "is not bound on this session")
            declin, solcon = (F(v) for v in cp.asnumpy(engine.radconst(julian, degrad, dpd)))
            # mpas_atmphys_driver_radiation_sw.F (mpas_sw_driver_times): the call's xtime and radt in minutes.
            xtime = F(call.time_seconds) / F(60.0)
            radt = F(scalars["dt_radtsw"]) / F(60.0)
            # The radiation call's hour angle, statement for statement as mpas_sw_prep forms its coszr (WRF's
            # calc_coszen): the interval's midpoint.
            xt24 = np.fmod(F(xtime + radt * F(0.5)), F(1440.0))
            local = cp.add(F(gmt + xt24 / F(60.0)), cp.divide(s["xlong"], F(15.0)))
            hrang = cp.multiply(cp.multiply(F(15.0), cp.subtract(local, F(12.0))), degrad)
            coszen = self._own(cp, diag["coszr"], nc)
            swddif = self._own(cp, diag["swddif"], nc)
            frac = diffuse_fraction(coszen, self._own(cp, diag["swdnb"], nc), s["ht"], swddif,
                                    solcon=float(solcon), scheme_splits_direct_beam=True)
            mask = None
            if self.shading:
                mask, _ = mesh_terrain_shadow(s["ht"], s["xlat"], s["xlong"], *s["shadow"],
                                              xtime_minutes=float(xtime), gmt=float(gmt),
                                              radt_minutes=float(radt), declin=float(declin),
                                              shadlen=float(self.settings["shadlen"]))
            self.held = dict(coszen=coszen, hrang=cp.ascontiguousarray(hrang, dtype=cp.float32),
                             diffuse_frac=frac, declin=float(declin),
                             shadowmask=mask if mask is not None else cp.zeros(nc, dtype=cp.int32))
            return self.held
        return self._pools(call, body)

    def adjust(self, call):
        """``topo_sw_adjust``: WRF's TOPO_RAD_ADJ_DRVR on ``swdnb`` and ``gsw`` before the surface schemes."""
        def body(provider, cp, diag, nc):
            from woof.core.topo_radiation import adjust_surface_shortwave
            if self.held is None:
                raise RuntimeError("slope_rad=1: the surface runs before any shortwave call left its sun and "
                                   "diffuse fraction")
            if self.save is not None:
                raise RuntimeError("slope_rad=1: the surface shortwave is already adjusted")
            # A resumed run reaches its first surface step with the carried call and no statics yet.
            s, h = self._ensure_statics(provider, cp, nc), self.held
            swdown, gsw = self._own(cp, diag["swdnb"], nc), self._own(cp, diag["gsw"], nc)
            save = adjust_surface_shortwave(
                swdown, gsw, xlat=s["xlat"], coszen=h["coszen"], shadowmask=h["shadowmask"],
                diffuse_frac=h["diffuse_frac"], hrang=h["hrang"], slope=s["slope"], slp_azi=s["slp_azi"],
                declin=h["declin"])
            diag["swdnb"][:nc] = swdown
            diag["gsw"][:nc] = gsw
            self.save = save
        return self._pools(call, body)

    def restore(self, call):
        """``topo_sw_restore``: the flat ``swdnb``/``gsw`` back after the surface schemes; SWNORM is kept."""
        def body(provider, cp, diag, nc):
            from woof.core.topo_radiation import restore_surface_shortwave
            save, self.save = self.save, None
            if save is None:
                raise RuntimeError("slope_rad=1: nothing to restore; the surface shortwave was not adjusted")
            swdown, gsw = self._own(cp, diag["swdnb"], nc), self._own(cp, diag["gsw"], nc)
            self.swnorm = restore_surface_shortwave(swdown, gsw, save)
            diag["swdnb"][:nc] = swdown
            diag["gsw"][:nc] = gsw
        return self._pools(call, body)

    # -- checkpoints -----------------------------------------------------------------------------------------
    #: The held radiation call's per-cell words, in the carrier's order.
    HELD_ARRAYS = ("coszen", "hrang", "diffuse_frac", "shadowmask")

    def restart_state(self) -> dict[str, Any]:
        """The checkpoint carrier's ``topo_shortwave``: the settings and the held radiation call as host words.

        Sealed between steps, so no adjustment is open (``save`` is None) and SWNORM, which only the restore
        reads within one step, is not carried."""
        if self.save is not None:
            raise RuntimeError("slope_rad=1: a checkpoint was sealed with the surface shortwave still adjusted")
        held = None
        if self.held is not None:
            # The pool views' array module (CuPy, or the Metal and host facades): host copies for the carrier.
            cp = self.session.device_pools.cp
            held = {name: np.array(cp.asnumpy(self.held[name]), copy=True) for name in self.HELD_ARRAYS}
            held["declin"] = float(self.held["declin"])
        return dict(settings=dict(self.settings), held=held)

    def restore_state(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Put a carrier's held radiation call back (:func:`restore_carried`); the statics are rebuilt on the first
        call from the mesh and the init's terrain, as on a cold start."""
        settings = _settings(state.get("settings"))
        if settings != _settings(self.settings):
            raise ValueError(f"--physics slope_rad: the checkpoint ran {_describe(settings)} and this resume asks "
                             f"{_describe(self.settings)}")
        held = state.get("held")
        if held is None:
            self.held = None
            return dict(restored=False, reason="sealed before the first shortwave call")
        cp = self.session.device_pools.cp
        nc = int(self.session.device_pools.session.layout.dimensions["nCellsSolve"])
        restored = {}
        for name in self.HELD_ARRAYS:
            value = np.asarray(held[name])
            dtype = np.int32 if name == "shadowmask" else np.float32
            if value.shape != (nc,) or value.dtype != dtype:
                raise ValueError(f"--physics slope_rad: the checkpoint's held {name} is {value.dtype}{list(value.shape)}"
                                 f", this run's owned cells take {np.dtype(dtype)}[{nc}]")
            restored[name] = cp.asarray(np.ascontiguousarray(value))
        restored["declin"] = float(held["declin"])
        self.held = restored
        return dict(restored=True, cells=nc)

    def callbacks(self):
        return {"topo_sw_radiation": self.radiation, "topo_sw_adjust": self.adjust,
                "topo_sw_restore": self.restore}


__all__ = ["KEYS", "OPERATIONS", "ORIGIN", "TopoShortwaveService", "configure", "enabled", "receipt", "refusal",
           "restore_carried", "resume_refusal"]
