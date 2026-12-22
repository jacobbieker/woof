"""E3SM v3.2.0 MPAS-Ocean: one RK4 step (``ocn_time_integrator_rk4``).

:func:`rk4_step` is ``ocn_time_integrator_rk4``
(``mpas_ocn_time_integration_rk4.F``) for one block, on the split step's
pieces and v8.4.2's RK4 kernels (:mod:`woof.hex.mpas_ocean.rk4_v842`, whose
docstring has the scheme). What E3SM does differently from v8.4.2:

* the substep and the accumulated velocity are multiplied by ``edgeMask`` and
  by ``1 - wettingVelocityFactor`` on every level (``rk4.cu``);
* the substep's ``ocn_diagnostic_solve`` reads the provisional tracers for
  everything (v8.4.2 hands it the old state's for the surface values);
* with GM or the submesoscale eddies the thickness and tracer tendencies form
  the transport velocity again from the provisional velocity and the bolus
  and mixed-layer eddy velocities, which :func:`.eddy.pre_step` computed
  before the step (v8.4.2 computes the bolus velocity at every stage);
* ``forcingTimeIncrement`` holds each stage's time (0, dt/2, dt/2, dt);
* ``config_disable_tr_all_tend`` copies the old tracers back at the end (the
  stages have added the tendency pool's old words to them until then);
* ``config_filter_btr_mode`` takes the tendency's mean from sums that start
  at ``maxLevelEdgeBot`` and skip the top level; correction
  ``woof_e3sm_filter_btr_tend`` ('column', correct mode) starts them at the
  top level.

Held word for word to E3SM's routine compiled verbatim
(``tools/e3sm_ocean_oracle``, ``tests/test_e3sm_ocean_oracle.py``). Wetting
and drying, time-varying forcing and vertical remapping (which E3SM does not
support under RK4) are refused with the lane's other
options (:func:`.split_step.check_config`).
"""
from __future__ import annotations

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean import freq_filtered_thickness_v842 as fft
from woof.hex.mpas_ocean import rk4_v842, vert_transport_v842

from . import diagnostics as e3diag
from . import eddy, land_ice, tendency, tides, vmix

FILTER_TEND_KEY = "woof_e3sm_filter_btr_tend"


def filter_from_top(configs: dict) -> bool:
    """Correction ``woof_e3sm_filter_btr_tend``: whether the filtered
    tendency's vertical mean is the column's ('column', correct mode) or
    E3SM's, without the top level ('e3sm', exact mode)."""
    value = str(quirk_corrections.option(configs, FILTER_TEND_KEY)).strip()
    if value not in ("e3sm", "column"):
        raise ConfigurationRefusal(knob=FILTER_TEND_KEY, value=value, reason="not an option",
                                   declaration=f"{FILTER_TEND_KEY} = 'e3sm' | 'column'")
    return value == "column"


def rk4_step(*, dt: float, pools: dict, configs: dict, launch, surface_fields) -> None:
    """``ocn_time_integrator_rk4`` for one block, in place on the pools;
    :func:`.split_step.split_step` calls it with its kernel launcher and its
    end-of-step fields."""
    m, st, tr = pools["mesh"], pools["state"], pools["tracers"]
    d, f, td = pools["diagnostics"], pools["forcing"], pools["tend"]
    tt, tsf, vm = pools["tracersTend"], pools["tracersSurfaceFlux"], pools["verticalMesh"]
    eddy.check_pools(mesh=m, diagnostics=d, configs=configs)
    i32, real = np.int32, np.float64
    nc, ne, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertLevels"])
    nt = int(tr["activeTracers"].shape[2])
    on = {k: bool(configs.get(k, False)) for k in (
        "config_disable_thick_all_tend", "config_disable_vel_all_tend", "config_disable_tr_all_tend",
        "config_filter_btr_mode", "config_prescribe_velocity", "config_prescribe_thickness")}
    tracers_on = i32(bool(configs.get("config_use_activeTracers", True)))
    # the v8.4.2 divergence kernels end at maxLevelEdgeBot, E3SM's at
    # maxLevelEdgeTop: below it the first stage reads the caller's transport velocity
    edge_top = {**m, "maxLevelEdgeBot": m["maxLevelEdgeTop"]}
    zt = fft.active(configs)
    if zt:
        fft.check_pools(pools)
    index = {n: tr[n] for n in ("index_temperature", "index_salinity")}
    h_cur, u_cur, tr_cur = st["layerThickness"], st["normalVelocity"], tr["activeTracers"]
    h_new, u_new, tr_new = st["layerThickness@2"], st["normalVelocity@2"], tr["activeTracers@2"]
    h_tend, u_tend, tr_tend = td["layerThickness"], td["normalVelocity"], tt["activeTracersTend"]
    # mpas_pool_copy_pool(state, provis_state, 1)
    provis = {name: st[name].copy() for name in ("layerThickness", "normalVelocity", "ssh")
              + (fft.TWO_LEVEL if zt else ())}
    provis_tr = {"activeTracers": tr_cur.copy(), **index}
    new = {"layerThickness": h_new, "normalVelocity": u_new, "ssh": st["ssh@2"]}
    new_tr = {"activeTracers": tr_new, **index}

    def v842(name: str, n: int, args: tuple) -> None:
        rk4_v842._launch("r8", name, n, args)

    def diag(state: dict, tracers: dict) -> None:
        e3diag.diagnostic_solve(dt=dt, mesh=m, state={n: state[n] for n in ("layerThickness", "normalVelocity", "ssh")},
                                tracers=tracers, diagnostics=d, forcing=f, vertical_mesh=vm, configs=configs)

    def transport_velocity(u) -> None:
        # the velocity plus ocn_GM_add_to_transport_vel and ocn_MLE_add_to_transport_vel
        d["normalTransportVelocity"][:ne] = u[:ne]
        if eddy.gm_on(configs):
            d["normalTransportVelocity"][:ne] += d["normalGMBolusVelocity"][:ne]
        if eddy.submeso_on(configs):
            d["normalTransportVelocity"][:ne] += d["normalMLEvelocity"][:ne]

    def vert_transport(normal_velocity, weight) -> None:
        vert_transport_v842.vert_transport_velocity_top(
            mesh=edge_top, resting_thickness=vm["restingThickness"], old_layer_thickness=h_cur,
            layer_thickness_edge=d["layerThicknessEdgeFlux"], normal_velocity=normal_velocity, old_ssh=st["ssh"],
            dt=weight, vert_ale_transport_top=d["vertAleTransportTop"], configs=configs,
            new_high_freq_thickness=provis["highFreqThickness"] if zt else None)

    f["forcingTimeIncrement"][...] = 0
    v842("ocn_rk4_start_edges_v842", ne * nl, (u_new, u_cur, m["maxLevelEdgeTop"], i32(ne), i32(nl)))
    v842("ocn_rk4_start_cells_v842", nc * nl, (h_new, tr_new, h_cur, tr_cur, m["maxLevelCell"], i32(nc), i32(nl),
                                               i32(nt)))
    if zt:
        for name in fft.TWO_LEVEL:
            st[f"{name}@2"][:nc] = st[name][:nc]

    rdt = real(dt)
    rk_weights, substep_weights = rk4_v842.stage_weights(rdt)
    stage_times = (0.0, rdt / 2.0, rdt / 2.0, rdt)
    idle = (on["config_disable_thick_all_tend"] and on["config_disable_vel_all_tend"]
            and on["config_disable_tr_all_tend"])
    for stage in range(0 if idle else 4):
        weight = substep_weights[stage]
        if zt:
            fft.tend(mesh=edge_top, normal_velocity=provis["normalVelocity"], layer_thickness=provis["layerThickness"],
                     low_freq_divergence=provis["lowFreqDivergence"], high_freq_thickness=provis["highFreqThickness"],
                     layer_thickness_edge=d["layerThicknessEdgeFlux"],
                     tend_low_freq_divergence=td["lowFreqDivergence"],
                     tend_high_freq_thickness=td["highFreqThickness"], configs=configs)
            fft.axpy(provis["highFreqThickness"], st["highFreqThickness"], weight, td["highFreqThickness"], mesh=m,
                     to_max_level=False)
        f["forcingTimeIncrement"][...] = stage_times[stage]
        # the momentum tendency
        vert_transport(provis["normalVelocity"], weight)
        tendency.tend_vel(mesh=m, state={"normalVelocity": provis["normalVelocity"],
                                         "activeTracers": provis_tr["activeTracers"], "ssh": provis["ssh"]},
                          diagnostics=d, forcing=f, tend=u_tend, configs=configs,
                          index_temperature=int(tr["index_temperature"]), index_salinity=int(tr["index_salinity"]),
                          launch=launch)
        # the thickness tendency; the tracers' transport is the same words again
        if eddy.gm_on(configs) or eddy.submeso_on(configs):
            transport_velocity(provis["normalVelocity"])
        vert_transport(d["normalTransportVelocity"], weight)
        tendency.tend_thick(mesh=edge_top, diagnostics=d, forcing=f, tend=h_tend, configs=configs,
                            launch=launch)
        if not on["config_disable_tr_all_tend"]:
            if on["config_filter_btr_mode"]:
                launch("ocn_rk4_filter_btr_tend_e3sm", ne, (
                    u_tend, d["layerThicknessEdgeFlux"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"],
                    m["maxLevelEdgeBot"], i32(ne), i32(nl), i32(filter_from_top(configs))))
            tendency.tend_tracer(dt=dt, mesh=m, layer_thickness=provis["layerThickness"], tracers=provis_tr,
                                 tracers_tend=tt, tracers_surface_flux=tsf, diagnostics=d, forcing=f,
                                 configs=configs, launch=launch, forcing_pools=pools)
        if stage < 3:
            # the substep state y_n + a_j k_j, its diagnostics and transport velocity
            launch("ocn_rk4_edges_e3sm", ne * nl, (
                provis["normalVelocity"], u_cur, u_tend, m["edgeMask"], d["wettingVelocityFactor"], i32(ne), i32(nl),
                weight))
            v842("ocn_rk4_substep_cells_v842", nc * nl, (
                provis["layerThickness"], provis_tr["activeTracers"], h_cur, h_tend, tr_cur, tr_tend,
                m["maxLevelCell"], i32(nc), i32(nl), i32(nt), weight, tracers_on))
            if zt:
                fft.axpy(provis["lowFreqDivergence"], st["lowFreqDivergence"], weight, td["lowFreqDivergence"],
                         mesh=m, to_max_level=False)
            if on["config_prescribe_velocity"]:
                provis["normalVelocity"][:ne] = u_cur[:ne]
            if on["config_prescribe_thickness"]:
                provis["layerThickness"][:nc] = h_cur[:nc]
            diag(provis, provis_tr)
            transport_velocity(provis["normalVelocity"])
        # the accumulated update y_{n+1} += b_j k_j
        v842("ocn_rk4_accumulate_cells_v842", nc * nl, (
            h_new, tr_new, h_tend, tr_tend, m["maxLevelCell"], i32(nc), i32(nl), i32(nt), rk_weights[stage],
            tracers_on))
        launch("ocn_rk4_edges_e3sm", ne * nl, (
            u_new, u_new, u_tend, m["edgeMask"], d["wettingVelocityFactor"], i32(ne), i32(nl), rk_weights[stage]))
        if zt:
            for name in fft.TWO_LEVEL:
                fft.axpy(st[f"{name}@2"], st[f"{name}@2"], rk_weights[stage], td[name], mesh=m, to_max_level=False)

    # the cleanup: concentrations, diagnostics, implicit vertical mixing, then the new state's diagnostics
    v842("ocn_rk4_cleanup_cells_v842", nc * nl, (tr_new, h_new, m["maxLevelCell"], i32(nc), i32(nl), i32(nt)))
    diag(new, new_tr)
    vmix.vmix_implicit(dt=dt, mesh=m, state=new, tracers=new_tr, diagnostics=d, forcing=f, configs=configs,
                       launch=launch, tracers_level1=tr_cur, tracers_surface_flux=tsf, state_pool=pools["state"])
    if on["config_prescribe_velocity"]:
        u_new[:ne] = u_cur[:ne]
    if on["config_disable_tr_all_tend"]:
        tr_new[:nc] = tr_cur[:nc]
    if on["config_prescribe_thickness"]:
        h_new[:nc] = h_cur[:nc]
    tides.direct_thickness(mesh=m, vertical_mesh=vm, forcing=f, layer_thickness=h_new, configs=configs)
    diag(new, new_tr)
    transport_velocity(u_new)
    land_ice.effective_density(mesh=m, state=st, forcing=f, configs=configs)
    surface_fields(mesh=m, state=st, diagnostics=d, forcing=f, configs=configs)
    eddy.reconstruct(mesh=m, diagnostics=d, configs=configs)
