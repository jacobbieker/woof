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

What the held fields have no carrier for yet: a checkpoint or restart (``--checkpoint-hours``,
``--restart-from``, a native restart), a moving region, and a run split across ranks or LTS classes (the
shadow march reads the whole mesh) are refused by name (:func:`refusal`).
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
    if layout.configs.get("config_do_restart"):
        return (f"{lead}: a native-file restart has no carrier for the radiation call's sun, diffuse fraction and "
                "shadow the surface reads between shortwave calls; run it from a cold start")
    if moving is not None:
        from .clm_lake_v842 import route_cause, route_remedy
        return (f"{lead}: " + route_cause(moving).removesuffix(":") + " carries no slope state yet (the radiation "
                "call's sun, diffuse fraction and shadow); " + route_remedy(moving) + ", or drop slope_rad")
    from .features_v842 import splits_mesh
    if splits_mesh(execution) or getattr(arguments, "samehost_devices", None):
        return (f"{lead} with a same-host rank or LTS class: the slope fit and the shadow march read one card's "
                "whole mesh")
    return None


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
            raise ValueError(f"slope_rad=1: the mesh has {cells} cells and this card owns {nc}; the slope fit and "
                             "shadow march read one card's whole mesh (limited-area meshes are not carried yet)")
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
            s, h = self.statics, self.held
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

    def callbacks(self):
        return {"topo_sw_radiation": self.radiation, "topo_sw_adjust": self.adjust,
                "topo_sw_restore": self.restore}


__all__ = ["KEYS", "OPERATIONS", "ORIGIN", "TopoShortwaveService", "configure", "enabled", "receipt", "refusal"]
