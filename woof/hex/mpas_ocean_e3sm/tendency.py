"""E3SM v3.2.0 MPAS-Ocean: the momentum and thickness tendencies (``ocn_tend_vel``, ``ocn_tend_thick``).

E3SM's ``ocn_tend_vel`` and ``ocn_tend_thick`` (``mpas_ocn_tendency.F``)
call the same terms as v8.4.2's in the same order, with the arithmetic the
v8.4.2 kernels hold (:mod:`woof.hex.mpas_ocean.tend_v842`,
:mod:`~woof.hex.mpas_ocean.pgrad_hmix_v842`,
:mod:`~woof.hex.mpas_ocean.forcing_v842`), so the E3SM lane runs those
kernels with E3SM's inputs:

* the edge thicknesses by use: ``layerThickEdgeFlux`` for the Coriolis term,
  the vertical advection and the thickness flux divergence,
  ``layerThickEdgeMean`` for the surface stress, ``layerThickEdgeDrag`` for
  the explicit bottom drag;
* ``gravity`` as ``mpas_constants`` holds it (:mod:`.constants`) and
  ``rho_sw`` = SHR_CONST_RHOSW (``config_density0`` is not read);
* the zeroing over ``nEdgesAll``/``nCellsAll`` only (the missing element's
  row is left), and no ``viscosity`` diagnostic: E3SM's momentum mixing
  never writes it;
* the tendency scaled by ``1 - wettingVelocityFactor`` at the end;
* the momentum mixing (del2, Leith, del4, in that order) scaled by
  ``meshScalingDel2``/``meshScalingDel4`` (:func:`.mesh.mesh_scaling`):
  E3SM's Leith reads ``meshScalingDel2`` where v8.4.2's reads
  ``meshScaling``, and a del2 or del4 viscosity that is on but not positive
  stops E3SM's init (refused here).

The v8.4.2 kernels start every column at the top level, so the lane refuses
a mesh whose minimum levels are not 1 (:func:`check_mesh`).
"""
from __future__ import annotations

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean import forcing_v842, frazil_v842, pgrad_hmix_v842, tend_v842

from . import constants, cvmix
from . import diagnostics as e3diag
from . import forcing as surface
from . import frazil, land_ice, redi, tides

#: tendency options the E3SM lane does not carry yet, with the value it carries
NOT_CARRIED = {
    "config_use_manufactured_solution": False,
    "config_disable_vel_hadv": False,
}
#: v8.4.2 options E3SM v3.2.0 does not have (its terms are not in E3SM's
#: ocn_tend_vel): held off for the shared kernels
_V842_ONLY_OFF = ("config_use_mom_del2_tensor", "config_use_mom_del4_tensor", "config_Rayleigh_friction",
                  "config_Rayleigh_bottom_friction", "config_use_explicit_bottom_drag")

#: terms :mod:`.forcing` runs in E3SM's form: off in the shared kernels
_E3SM_OWN = ("config_use_bulk_wind_stress", "config_use_bulk_thickness_flux")


def check_config(configs: dict) -> None:
    surface.check_config(configs)
    land_ice.check_config(configs)
    frazil.check_config(configs)
    tides.check_config(configs)
    for knob, carried in NOT_CARRIED.items():
        value = configs.get(knob, carried)
        if isinstance(carried, str):
            value = str(value).strip()
        if value != carried:
            raise ConfigurationRefusal(knob=knob, value=value,
                                       reason="the E3SM lane's tendencies do not carry this option yet",
                                       declaration=f"{knob} = {carried!r}")
    # ocn_vel_hmix_del2_init / _del4_init: err = -1, which stops the init
    for use, coef in (("config_use_mom_del2", "config_mom_del2"), ("config_use_mom_del4", "config_mom_del4")):
        if configs.get(use, False) and not float(configs[coef]) > 0.0:
            raise ConfigurationRefusal(knob=coef, value=configs[coef],
                                       reason=f"E3SM's init stops when {use} is on with a viscosity that is not > 0",
                                       declaration=f"{coef} > 0 (or {use} = .false.)")


def check_mesh(mesh: dict) -> None:
    """Refuse a mesh with a column that does not start at the top level."""
    import cupy as cp
    for name, n in (("minLevelCell", int(mesh["nCells"])), ("minLevelEdgeBot", int(mesh["nEdges"])),
                    ("minLevelEdgeTop", int(mesh["nEdges"])), ("minLevelVertexBot", int(mesh["nVertices"])),
                    ("minLevelVertexTop", int(mesh["nVertices"]))):
        if int(cp.count_nonzero(mesh[name][:n] != 1)):
            raise ConfigurationRefusal(knob=name, value="> 1", reason="the E3SM lane's tendencies start every "
                                       "column at the top level (a land-ice cavity is carried as pressure, not as missing levels)",
                                       declaration=f"{name} = 1 everywhere")


def _cut(pool: dict, sizes: dict) -> dict:
    """The pool with every cell, edge and vertex array cut to the block's count."""
    out = {}
    for name, value in pool.items():
        on_device = value is not None and hasattr(value, "shape") and not isinstance(value, np.ndarray)
        n = sizes.get(int(value.shape[0])) if on_device and value.ndim else None
        out[name] = value[:n] if n is not None else value
    return out


def _tend_configs(configs: dict) -> dict:
    out = {k: configs[k] for k in (*forcing_v842.DEFAULT_CONFIGS, *forcing_v842.WOOF_OPT_INS,
                                   quirk_corrections.UMBRELLA, quirk_corrections.MODE_KEY) if k in configs}
    out["config_density0"] = constants.OCEAN["rho_sw"]
    for knob in _V842_ONLY_OFF + _E3SM_OWN:
        out[knob] = False
    return out


def tend_vel(*, mesh: dict, state: dict, diagnostics: dict, forcing: dict, tend, configs: dict,
             index_temperature: int, index_salinity: int, launch) -> None:
    """``ocn_tend_vel`` into ``tend(nVertLevels, nEdges+1)`` (rows 1..nEdgesAll).
    ``state`` holds the time level's ``normalVelocity``, ``activeTracers``
    and ``ssh``;
    ``launch`` is the split step's kernel launcher (the wetting factor)."""
    import cupy as cp
    m = mesh
    nc, ne, nv, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertices"]), int(m["nVertLevels"])
    sizes = {nc + 1: nc, ne + 1: ne, nv + 1: nv}
    mc, dc = _cut(m, sizes), _cut(diagnostics, sizes)
    c = forcing_v842._configs(_tend_configs(configs))
    gravity = constants.framework_constants(configs)["gravity"]
    t = tend[:ne]
    t.fill(0)
    forcing["surfaceStress"][:ne] = 0
    forcing["surfaceStressMagnitude"][:nc] = 0
    if c["config_disable_vel_all_tend"]:
        return
    surface.wind_stress(mesh=m, normal_velocity=state["normalVelocity"], diagnostics=diagnostics, forcing=forcing,
                        configs=configs, launch=launch)
    land_ice.vel_tend(mesh=m, diagnostics=diagnostics, forcing=forcing, configs=configs)
    u = state["normalVelocity"][:ne]
    tracers = state["activeTracers"][:nc]
    # E3SM's ocn_vel_hadv_coriolis_init: the planetary vorticity is off for
    # split_explicit_ab2 and split_implicit as for split_explicit (the step
    # adds the Coriolis term). RK4 carries it: E3SM adds the two vorticities
    # edge by edge (tmpVorticity) before the pair's mean, v8.4.2's kernel one
    # after the other, so the sum goes in as the relative vorticity.
    # config_disable_vel_coriolis takes out the planetary vorticity alone
    # (v8.4.2's takes out the whole term)
    vorticity = dc["normalizedRelativeVorticityEdge"]
    if str(c["config_time_integrator"]).strip() == "RK4" and not c["config_disable_vel_coriolis"]:
        vorticity = vorticity + dc["normalizedPlanetaryVorticityEdge"]
    tend_v842.vel_coriolis_tend(
        mesh=mc, normalized_relative_vorticity_edge=vorticity,
        normalized_planetary_vorticity_edge=dc["normalizedPlanetaryVorticityEdge"],
        layer_thickness_edge=dc["layerThicknessEdgeFlux"], normal_velocity=u,
        kinetic_energy_cell=dc["kineticEnergyCell"], tend=t,
        config_time_integrator="split_explicit")
    tend_v842.vel_vadv_tend(
        mesh=mc, normal_velocity=u, layer_thickness_edge=dc["layerThicknessEdgeFlux"],
        vert_ale_transport_top=dc["vertAleTransportTop"], tend=t,
        config_vert_coord_movement=c["config_vert_coord_movement"],
        config_disable_vel_vadv=c["config_disable_vel_vadv"])
    pgrad = e3diag.pressure_gradient_type(configs)
    edges_owned = int(m["nEdgesArray"][0])
    i32, real = np.int32, t.dtype.type
    if pgrad == "pressure_and_zmid":
        pgrad_hmix_v842.vel_pressure_grad_tend(
            mesh=mc, pressure=dc["pressure"], montgomery_potential=dc["montgomeryPotential"], z_mid=dc["zMid"],
            density=dc["density"], potential_density=dc["potentialDensity"], tracers=tracers,
            index_temperature=index_temperature, index_salinity=index_salinity, tend=t,
            config_pressure_gradient_type=c["config_pressure_gradient_type"],
            config_common_level_weight=c["config_common_level_weight"], config_density0=c["config_density0"],
            config_disable_vel_pgrad=c["config_disable_vel_pgrad"],
            in_situ_thermal_expansion_coeff=dc.get("inSituThermalExpansionCoeff"),
            in_situ_saline_contraction_coeff=dc.get("inSituSalineContractionCoeff"), gravity=gravity)
    elif not c["config_disable_vel_pgrad"]:
        # ocn_vel_pressure_grad_tend's other E3SM forms (not LTS), edges 1..nEdgesOwned
        if pgrad == "ssh_gradient":
            launch("ocn_pgrad_ssh_gradient_e3sm", edges_owned, (
                tend, state["ssh"], diagnostics["surfacePressure"], m["edgeMask"], m["cellsOnEdge"], m["dcEdge"],
                m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(edges_owned), i32(nl), real(gravity),
                real(1.0) / real(constants.OCEAN["rho_sw"])))
        else:
            launch("ocn_pgrad_constant_forced_e3sm", edges_owned, (
                tend, m["angleEdge"], m["edgeMask"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(edges_owned),
                i32(nl), real(gravity), real(configs["config_zonal_ssh_grad"]),
                real(configs["config_meridional_ssh_grad"])))
    tides.vel_potential_tend(mesh=m, ssh=state["ssh"], diagnostics=diagnostics, forcing=forcing, tend=tend,
                             configs=configs)
    # E3SM's momentum mixing writes no viscosity diagnostic, and its Leith
    # scales by meshScalingDel2 (v8.4.2: meshScaling)
    scratch_viscosity = cp.zeros((ne, nl), dtype=t.dtype)
    pgrad_hmix_v842.vel_hmix_tend(
        mesh={**mc, "meshScaling": mc["meshScalingDel2"]}, divergence=dc["divergence"], relative_vorticity=dc["relativeVorticity"], normal_velocity=u,
        tangential_velocity=dc.get("tangentialVelocity"), viscosity=scratch_viscosity, tend=t,
        **{k: c[k] for k in ("config_disable_vel_hmix", "config_use_mom_del2", "config_mom_del2",
                             "config_use_Leith_del2", "config_Leith_parameter", "config_Leith_dx",
                             "config_Leith_visc2_max", "config_use_mom_del4", "config_mom_del4",
                             "config_mom_del4_div_factor", "config_use_mom_del2_tensor", "config_mom_del2_tensor",
                             "config_use_mom_del4_tensor", "config_mom_del4_tensor",
                             pgrad_hmix_v842.DEL4_TENSOR_VISCOSITY_KEY)})
    # the surface stress on the mean edge thickness, then the explicit bottom
    # drag on layerThickEdgeDrag (ocn_vel_forcing_tend's order)
    forcing_v842.vel_forcing_tend(
        mesh=mc, normal_velocity=u, surface_flux_attenuation_coefficient=dc["surfaceFluxAttenuationCoefficient"],
        surface_stress=forcing["surfaceStress"][:ne], kinetic_energy_cell=dc["kineticEnergyCell"],
        layer_thickness_edge=dc["layerThicknessEdgeMean"], tend=t, configs=_tend_configs(configs))
    if str(configs.get("config_bottom_drag_mode", "implicit")).strip() == "explicit" \
            and not configs.get("config_disable_vel_explicit_bottom_drag", False):
        launch("ocn_vel_explicit_bottom_drag_e3sm", edges_owned, (
            tend, state["normalVelocity"], diagnostics["kineticEnergyCell"], diagnostics["layerThicknessEdgeDrag"],
            m["cellsOnEdge"], m["maxLevelEdgeTop"], i32(edges_owned), i32(nl),
            real(configs["config_explicit_bottom_drag_coeff"])))
    tides.wave_drag_tend(mesh=m, normal_velocity=state["normalVelocity"], diagnostics=diagnostics, tend=tend,
                         configs=configs)
    launch("ocn_ss_wetting_factor_e3sm", ne * nl, (tend, diagnostics["wettingVelocityFactor"], np.int32(ne),
                                                     np.int32(nl)))


def tend_thick(*, mesh: dict, diagnostics: dict, forcing: dict, tend, configs: dict, launch) -> None:
    """``ocn_tend_thick`` into ``tend(nVertLevels, nCells+1)`` (rows 1..nCellsAll);
    ``launch`` is the split step's kernel launcher (the bulk flux)."""
    m = mesh
    nc, ne, nv = int(m["nCells"]), int(m["nEdges"]), int(m["nVertices"])
    sizes = {nc + 1: nc, ne + 1: ne, nv + 1: nv}
    dc = _cut(diagnostics, sizes)
    dc["layerThicknessEdge"] = dc["layerThicknessEdgeFlux"]
    mc, fc, c, t = _cut(m, sizes), _cut(forcing, sizes), _tend_configs(configs), tend[:nc]
    runoff = land_ice.runoff_on(configs)
    if runoff:
        forcing["surfaceThicknessFluxSubglacialRunoff"][:nc] = 0
    if configs.get("config_disable_thick_all_tend", False) or not (
            surface.on(configs, "config_use_bulk_thickness_flux") or land_ice.fluxes_on(configs) or runoff
            or frazil.on(configs) or tides.source_on(configs)):
        # no land-ice term is left here, and v8.4.2 refuses E3SM's 'data' mode
        forcing_v842.tend_thick(mesh=mc, diagnostics=dc, forcing=fc, tend=t,
                                configs={**c, "config_land_ice_flux_mode": "off"})
        return
    # the same terms in the same order, with E3SM's own surface fluxes ahead of them
    t.fill(0)
    fc["surfaceThicknessFlux"].fill(0)
    fc["surfaceThicknessFluxRunoff"].fill(0)
    surface.thickness_flux(mesh=m, forcing=forcing, configs=configs, launch=launch)
    land_ice.runoff_thickness_flux(mesh=m, forcing=forcing, configs=configs)
    land_ice.thickness_flux(mesh=m, forcing=forcing, configs=configs)
    merged = forcing_v842._configs(c)
    tend_v842.thick_hadv_tend(mesh=mc, normal_velocity=dc["normalTransportVelocity"],
                              layer_thickness_edge=dc["layerThicknessEdge"], tend=t,
                              config_disable_thick_hadv=merged["config_disable_thick_hadv"])
    tend_v842.thick_vadv_tend(mesh=mc, vert_ale_transport_top=dc["vertAleTransportTop"], tend=t,
                              config_disable_thick_vadv=merged["config_disable_thick_vadv"])
    forcing_v842.thick_surface_flux_tend(
        mesh=mc, transmission_coefficients=fc["fractionAbsorbed"],
        transmission_coefficients_runoff=fc["fractionAbsorbedRunoff"],
        surface_thickness_flux=fc["surfaceThicknessFlux"],
        surface_thickness_flux_runoff=fc["surfaceThicknessFluxRunoff"], tend=t, configs=c)
    land_ice.runoff_thickness_tend(mesh=m, forcing=forcing, tend=tend, configs=configs)
    frazil_v842.layer_thickness_tend(mesh=m, forcing=forcing, tend=tend, configs=configs)
    tides.thickness_tend(mesh=m, forcing=forcing, tend=tend, configs=configs)


#: tracer options the E3SM lane's ``ocn_tend_tracer`` does not carry yet,
#: with the value it carries
TRACER_NOT_CARRIED = {
    "config_use_activeTracers": True,
    "config_use_idealAgeTracers": False,
    "config_use_freshwaterTracers": False,
    "config_use_debugTracers": False,
    "config_compute_active_tracer_budgets": False,
}


def check_tracer_config(configs: dict) -> None:
    for knob, carried in TRACER_NOT_CARRIED.items():
        value = configs.get(knob, carried)
        if isinstance(carried, str):
            value = str(value).strip()
        if value != carried:
            raise ConfigurationRefusal(knob=knob, value=value,
                                       reason="the E3SM lane's tracer tendency does not carry this option yet",
                                       declaration=f"{knob} = {carried!r}")


def tend_tracer(*, dt: float, mesh: dict, layer_thickness, tracers: dict, tracers_tend: dict,
                tracers_surface_flux: dict, diagnostics: dict, forcing: dict, configs: dict, launch,
                forcing_pools: dict) -> None:
    """``ocn_tend_tracer`` for ``activeTracers``: the tendency and the three
    surface fluxes zeroed over ``nCellsAll`` (E3SM zeroes the runoff and the
    removed flux whatever the forcing; v8.4.2 under the bulk forcing only),
    the thickness flux on ``layerThickEdgeFlux``, the advection, the
    horizontal mixing on ``layerThickEdgeMean`` (and Redi, :mod:`.redi`),
    then the surface and runoff fluxes into the column and the short-wave
    absorption (:mod:`.forcing`, as the bulk forcing, the restoring, the decay
    and the ages ahead of the advection; ``forcing_pools`` holds the shortwave
    pool and the tracers' forcing subpools); ``launch`` is the split step's
    kernel launcher."""
    import cupy as cp
    from woof.hex.mpas_ocean import tend_tracer_v842 as tt842
    from woof.hex.mpas_ocean import tracer_hmix_v842

    from . import tracer_advection
    check_tracer_config(configs)
    if configs.get("config_disable_tr_all_tend", False):
        return
    m, d, f = mesh, diagnostics, forcing
    nc, ne, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertLevels"])
    i32 = np.int32
    tend = tracers_tend["activeTracersTend"]
    flux = tracers_surface_flux["activeTracersSurfaceFlux"]
    runoff = tracers_surface_flux["activeTracersSurfaceFluxRunoff"]
    removed = tracers_surface_flux["activeTracersSurfaceFluxRemoved"]
    group = tracers["activeTracers"]
    nt = int(group.shape[2])
    # rows 1..nEdgesAll (the scratch's missing-edge row is never read)
    thickness_flux = cp.zeros_like(d["normalTransportVelocity"])
    precision = tt842._precision_of(layer_thickness)
    tt842._launch(precision, "ocn_tt_thickness_flux_v842", ne * nl, (
        thickness_flux, d["normalTransportVelocity"], d["layerThicknessEdgeFlux"], i32(ne * nl)))
    tend[:nc] = 0
    flux[:nc] = 0
    runoff[:nc] = 0
    removed[:nc] = 0
    index = {"index_temperature": int(tracers["index_temperature"])}
    surface.active_tracers(dt=dt, mesh=m, layer_thickness=layer_thickness, group=group, **index,
                           index_salinity=int(tracers["index_salinity"]), surface_flux=flux, runoff=runoff,
                           removed=removed, forcing=f, configs=configs, launch=launch)
    land_ice.runoff_tracer_flux(mesh=m, forcing=f, tracers_surface_flux=tracers_surface_flux, configs=configs)
    surface.tracer_forcings(mesh=m, layer_thickness=layer_thickness, group=group,
                            index_salinity=int(tracers["index_salinity"]), surface_flux=flux, tend=tend,
                            pools=forcing_pools, configs=configs, launch=launch)
    # (E3SM adds it right after the surface restoring, the only one of them on the surface flux)
    land_ice.heat_flux(mesh=m, forcing=f, surface_flux=flux, configs=configs)
    tracer_advection.tracer_advection_tend(
        tracers=group, normal_thickness_flux=thickness_flux, w=d["vertAleTransportTop"],
        layer_thickness=layer_thickness, dt=dt, mesh=m, tend=tend, configs=configs)
    tracer_hmix_v842.tracer_hmix_tend(tracers=group, layer_thickness_edge=d["layerThicknessEdgeMean"], mesh=m,
                                      tend=tend, configs=configs, diagnostics=d)
    if redi.on(configs) and not configs.get("config_disable_tr_hmix", False):
        redi.tracer_tend(dt=dt, mesh=m, layer_thickness=layer_thickness, group=group, tend=tend, diagnostics=d,
                         configs=configs, is_active=True, launch=launch)
    if not configs.get("config_disable_tr_sflux", False):
        n_owned = int(m["nCellsArray"][0])
        for sfc, fraction in ((flux, f["fractionAbsorbed"]), (runoff, f["fractionAbsorbedRunoff"])):
            tt842._launch(precision, "ocn_tt_surface_flux_v842", n_owned, (
                tend, sfc, fraction, m["maxLevelCell"], i32(n_owned), i32(nl), i32(nt)))
        land_ice.runoff_tracer_tend(mesh=m, forcing=f, tracers_surface_flux=tracers_surface_flux, tend=tend,
                                    configs=configs)
    surface.short_wave(mesh=m, layer_thickness=layer_thickness, tend=tend, **index, diagnostics=d, forcing=f,
                       sw_forcing=forcing_pools.get("swForcing"), configs=configs, launch=launch)
    cvmix.nonlocal_tend(mesh=m, tend=tend, tracers_surface_flux=tracers_surface_flux, diagnostics=d, configs=configs)
    frazil_v842.active_tracers_tend(mesh=m, forcing=f, tend=tend, **index,
                                    index_salinity=int(tracers["index_salinity"]), configs=configs)
    tides.tracer_tend(mesh=m, forcing=f, tracers=group, tend=tend, configs=configs)
