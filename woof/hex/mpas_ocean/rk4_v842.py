"""MPAS-Ocean v8.4.2: one RK4 step (``ocn_time_integrator_rk4``) on the GPU.

:func:`rk4_step` is ``ocn_time_integrator_rk4``
(``mpas_ocn_time_integration_rk4.F``) for one block, in the Fortran's order.
With the old state at time level 1 and ``y`` the thickness, velocity and
thickness-weighted tracers:

1. the start: the provisional state (``mpas_pool_clone_pool`` of the state at
   one time level, copied here), the new level started from the old (the
   velocity down to ``maxLevelEdgeTop``, the thickness and the tracers
   coupled to the thickness down to ``maxLevelCell``);
2. four stages ``rk_step = 1..4``, each: the vertical transport velocity top
   from the provisional velocity and the momentum tendency
   (:func:`~woof.hex.mpas_ocean.forcing_v842.tend_vel`), the vertical
   transport velocity top from the transport velocity and the thickness
   tendency (:func:`~woof.hex.mpas_ocean.forcing_v842.tend_thick`), the same
   again and the tracer tendency (:mod:`~woof.hex.mpas_ocean.tend_tracer_v842`)
   with ``config_filter_btr_mode``'s removal of the tendency's vertical mean;
   at stages 1-3 the substep state ``y_n + a_j k_j`` (``dt/2, dt/2, dt``) in the
   provisional state, ``ocn_diagnostic_solve`` on it and the transport velocity
   (with GM's bolus velocity added); at every stage the accumulated update
   ``y_{n+1} += b_j k_j`` (``dt/6, dt/3, dt/3, dt/6``);
3. the cleanup: the tracers back to concentrations, ``ocn_diagnostic_solve``
   and implicit vertical mixing on the new level, the prescribed velocity or
   thickness, the diagnostics again, the land-ice effective density, the
   transport velocity and GM's bolus velocity, and what the split step
   ends with (:func:`~woof.hex.mpas_ocean.split_step_v842.surface_fields`).

Two properties of v8.4.2 are kept word for word. The substep's
``ocn_diagnostic_solve`` is handed the *old* state's tracers pool
(``tracersPool``): the surface values, the KPP layer values and the
sentinels read the old tracers at time level 1, while the equation of state and
the land-ice fluxes read the provisional state's own tracers
(``eos_tracers``). And the provisional ``ssh`` is a copy of the old one that
``ocn_diagnostic_solve`` overwrites.

The pools are those of :mod:`~woof.hex.mpas_ocean.split_step_v842`. Every
loop is one thread per output (``rk4_v842.cu``), the pieces are the split
step's, and the whole step is held word for word to v8.4.2's
``ocn_time_integrator_rk4`` compiled verbatim with gfortran
``-O0 -ffp-contract=off`` at RKIND 4 and 8
(``tools/mpas_ocean_oracle/run_forward.F90``,
``tests/test_mpas_ocean_forward_rk4_parity.py``).

The frequency-filtered thickness (``config_use_freq_filtered_thickness``,
z-tilde; :mod:`~woof.hex.mpas_ocean.freq_filtered_thickness_v842`) runs where
v8.4.2 runs it: its tendencies from the provisional state at the top of each
stage and the provisional high-frequency thickness ``y_n + a_j k_j`` (which
the stage's three ALE thicknesses add), the provisional low-frequency
divergence with the substep state, and both accumulated with the rest; over
whole columns of cells 1..nCells, as the Fortran's ``(:, iCell)`` loops.

Refused by name, beyond what the pieces refuse: the thickness filter on pools
without its fields, and the sphere's reconstruction at RKIND 8 without the
glibc 2.39 opt-in.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ice import rkind

from . import diagnostics_v842, forcing_v842, gm_v842, land_ice_v842, split_step_v842, tend_tracer_v842, tend_v842
from . import pgrad_hmix_v842, vert_transport_v842, vmix_v842
from . import freq_filtered_thickness_v842 as fft
from .tend_v842 import COMPILE_OPTIONS, PRECISIONS, _precision_of, launch_options

SOURCE_FILES = (
    "src/core_ocean/mode_forward/mpas_ocn_time_integration_rk4.F:25-1370",
    "src/core_ocean/shared/mpas_ocn_diagnostics.F:1209-1280",
) + split_step_v842.SOURCE_FILES[2:]
MODULE_OPTIONS = COMPILE_OPTIONS
_BLOCK = 128


def module_source(precision: str = "r4") -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    body = files("woof.hex.mpas_ocean").joinpath("rk4_v842.cu").read_text(encoding="utf-8")
    return ("#define MPAS_RKIND8 1\n" if precision == "r8" else "") + body


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision), options, None, f"ocn_rk4_v842_{precision}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(precision: str, name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, precision, launch_options()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def check_config(configs: dict, precision: str, mesh: dict) -> None:
    """Refuse, by name, what this step does not carry."""
    if configs["config_time_integrator"] != "RK4":
        raise ConfigurationRefusal(knob="config_time_integrator", value=configs["config_time_integrator"],
                                   reason="rk4_step integrates config_time_integrator = 'RK4' only",
                                   declaration="config_time_integrator = 'RK4'")
    vmix_v842.check_config(configs, precision)
    if configs.get("config_use_debugTracers", False):
        # tend_tracer and vmix_implicit carry the debug tracers; this step's pools the active tracers only
        raise ConfigurationRefusal(knob="config_use_debugTracers", value=True,
                                   reason="the time step carries the active tracers only (the debug tracers' "
                                          "tendency and vertical mixing are ported, their time levels are not)",
                                   declaration="config_use_debugTracers = .false.")
    pgrad_hmix_v842.refuse_tensor_without_vectors(configs, mesh)
    if configs.get("mesh:on_a_sphere", False) and precision == "r8" and not rkind.trig64():
        raise ConfigurationRefusal(
            knob="on_a_sphere", value=True, reason=rkind.trig_refusal("mpas_reconstruct calls glibc's double cos and sin"),
            declaration="on_a_sphere = .false. at RKIND 8, or WOOF_GLIBC239_LIBM64=1")


def stage_weights(dt) -> tuple[list, list]:
    """``rk_weights`` (``dt/6., dt/3., dt/3., dt/6.``) and ``rk_substep_weights``
    (``dt/2., dt/2., dt, dt``), in ``dt``'s precision: ``dt/6.`` divides by the
    default real 6, which is exact in either precision."""
    real = type(dt)
    return ([dt / real(6.0), dt / real(3.0), dt / real(3.0), dt / real(6.0)],
            [dt / real(2.0), dt / real(2.0), dt, dt])


def rk4_step(*, dt: float, pools: dict, configs: dict, t0_kelvin: float = split_step_v842.T0_KELVIN) -> None:
    """``ocn_time_integrator_rk4`` for one block, in place on the pools."""
    m, st, tr = pools["mesh"], pools["state"], pools["tracers"]
    d, f, td = pools["diagnostics"], pools["forcing"], pools["tend"]
    tt, tsf, vm = pools["tracersTend"], pools["tracersSurfaceFlux"], pools["verticalMesh"]
    precision = _precision_of(st["layerThickness"])
    real = PRECISIONS[precision]
    check_config(configs, precision, m)
    i32 = np.int32
    nc, ne, nv, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertices"]), int(m["nVertLevels"])
    nt = int(tr["activeTracers"].shape[2])
    sizes = {nc + 1: nc, ne + 1: ne, nv + 1: nv}
    mesh_cut = split_step_v842._cut(m, sizes)
    tend_configs = {k: configs[k] for k in (*forcing_v842.DEFAULT_CONFIGS, *forcing_v842.WOOF_OPT_INS,
                                            quirk_corrections.UMBRELLA, quirk_corrections.MODE_KEY)
                    if k in configs}
    tracers_on = int(bool(configs.get("config_use_activeTracers", True)))
    gm = bool(configs.get("config_use_standardGM", False))
    zt = fft.active(configs)
    if zt:
        fft.check_pools(pools)

    # the provisional state: the old state at one time level
    provis = {name: st[name].copy() for name in ("layerThickness", "normalVelocity", "ssh")
              + (fft.TWO_LEVEL if zt else ())}
    provis_tr = {"activeTracers": tr["activeTracers"].copy(), "index_temperature": tr["index_temperature"],
                 "index_salinity": tr["index_salinity"]}
    old_tr = {"activeTracers": tr["activeTracers"], "index_temperature": tr["index_temperature"],
              "index_salinity": tr["index_salinity"]}
    new_state = {"layerThickness": st["layerThickness@2"], "normalVelocity": st["normalVelocity@2"],
                 "ssh": st["ssh@2"]}
    new_tr = {"activeTracers": tr["activeTracers@2"], "index_temperature": tr["index_temperature"],
              "index_salinity": tr["index_salinity"]}
    h_cur, u_cur, tr_cur = st["layerThickness"], st["normalVelocity"], tr["activeTracers"]
    h_new, u_new, tr_new = st["layerThickness@2"], st["normalVelocity@2"], tr["activeTracers@2"]
    h_tend, u_tend, tr_tend = td["layerThickness"], td["normalVelocity"], tt["activeTracersTend"]

    _launch(precision, "ocn_rk4_start_edges_v842", ne * nl, (u_new, u_cur, m["maxLevelEdgeTop"], i32(ne), i32(nl)))
    _launch(precision, "ocn_rk4_start_cells_v842", nc * nl, (
        h_new, tr_new, h_cur, tr_cur, m["maxLevelCell"], i32(nc), i32(nl), i32(nt)))
    if zt:
        for name in fft.TWO_LEVEL:
            st[f"{name}@2"][:nc] = st[name][:nc]

    rdt = real(dt)
    rk_weights, substep_weights = stage_weights(rdt)

    def vert_transport(normal_velocity, weight):
        vert_transport_v842.vert_transport_velocity_top(
            mesh=m, resting_thickness=vm["restingThickness"], old_layer_thickness=h_cur,
            layer_thickness_edge=d["layerThicknessEdge"], normal_velocity=normal_velocity, old_ssh=st["ssh"],
            dt=weight, vert_ale_transport_top=d["vertAleTransportTop"], configs=configs,
            new_high_freq_thickness=provis["highFreqThickness"] if zt else None)

    def halos():
        return tend_v842.halo_extents(cells=m["nCellsArray"], edges=m["nEdgesArray"], vertices=m["nVerticesArray"])

    for rk_step in range(4):
        if (configs.get("config_disable_thick_all_tend", False) and configs.get("config_disable_vel_all_tend", False)
                and configs.get("config_disable_tr_all_tend", False)):
            break
        weight = substep_weights[rk_step]

        if zt:
            # the filtered thickness's tendencies from the provisional state, then its y_n + a_j k_j
            fft.tend(mesh=m, normal_velocity=provis["normalVelocity"], layer_thickness=provis["layerThickness"],
                     low_freq_divergence=provis["lowFreqDivergence"], high_freq_thickness=provis["highFreqThickness"],
                     layer_thickness_edge=d["layerThicknessEdge"], tend_low_freq_divergence=td["lowFreqDivergence"],
                     tend_high_freq_thickness=td["highFreqThickness"], configs=configs)
            fft.axpy(provis["highFreqThickness"], st["highFreqThickness"], weight, td["highFreqThickness"], mesh=m,
                     to_max_level=False)
        # the momentum tendency
        vert_transport(provis["normalVelocity"], weight)
        with halos():
            forcing_v842.tend_vel(
                mesh=mesh_cut, state={"normalVelocity": provis["normalVelocity"][:ne],
                                      "activeTracers": provis_tr["activeTracers"][:nc]},
                diagnostics=split_step_v842._cut(d, sizes), forcing=split_step_v842._cut(f, sizes),
                tend=u_tend[:ne], configs=tend_configs, index_temperature=int(tr["index_temperature"]),
                index_salinity=int(tr["index_salinity"]))
        if not (configs.get("config_disable_vel_all_tend", False) or configs.get("config_disable_vel_hmix", False)):
            # ocn_vel_hmix_tend zeroes the whole viscosity array, the missing edge's row too
            d["viscosity"][ne:] = 0
        # the thickness tendency
        vert_transport(d["normalTransportVelocity"], weight)
        with halos():
            forcing_v842.tend_thick(mesh=mesh_cut, diagnostics=split_step_v842._cut(d, sizes),
                                    forcing=split_step_v842._cut(f, sizes), tend=h_tend[:nc], configs=tend_configs)
        # the tracer tendency
        vert_transport(d["normalTransportVelocity"], weight)
        if configs.get("config_filter_btr_mode", False):
            _launch(precision, "ocn_rk4_filter_btr_tend_v842", ne, (
                u_tend, d["layerThicknessEdge"], m["maxLevelEdgeTop"], i32(ne), i32(nl)))
        tend_tracer_v842.tend_tracer(dt=dt, mesh=m, state=provis, tracers=provis_tr, tracers_tend=tt,
                                     tracers_surface_flux=tsf, diagnostics=d, forcing=f, configs=configs,
                                     tracers_level1=provis_tr)

        if rk_step < 3:
            # the substep state y_n + a_j k_j, its diagnostics and the transport velocity
            _launch(precision, "ocn_rk4_substep_edges_v842", ne * nl, (
                provis["normalVelocity"], u_cur, u_tend, m["maxLevelEdgeTop"], i32(ne), i32(nl), weight))
            _launch(precision, "ocn_rk4_substep_cells_v842", nc * nl, (
                provis["layerThickness"], provis_tr["activeTracers"], h_cur, h_tend, tr_cur, tr_tend,
                m["maxLevelCell"], i32(nc), i32(nl), i32(nt), weight, i32(tracers_on)))
            if zt:
                fft.axpy(provis["lowFreqDivergence"], st["lowFreqDivergence"], weight, td["lowFreqDivergence"],
                         mesh=m, to_max_level=False)
            if configs.get("config_prescribe_velocity", False):
                provis["normalVelocity"][:ne] = u_cur[:ne]
            if configs.get("config_prescribe_thickness", False):
                provis["layerThickness"][:nc] = h_cur[:nc]
            diagnostics_v842.diagnostic_solve(dt=dt, mesh=m, state=provis, tracers=old_tr, diagnostics=d,
                                              forcing=f, configs=configs, eos_tracers=provis_tr)
            d["normalTransportVelocity"][:ne] = provis["normalVelocity"][:ne]
            if gm:
                gm_v842.compute_bolus_velocity(mesh=m, diagnostics=d, configs=configs)
                d["normalTransportVelocity"][:ne] += d["normalGMBolusVelocity"][:ne]

        # the accumulated update
        _launch(precision, "ocn_rk4_accumulate_cells_v842", nc * nl, (
            h_new, tr_new, h_tend, tr_tend, m["maxLevelCell"], i32(nc), i32(nl), i32(nt), rk_weights[rk_step],
            i32(tracers_on)))
        _launch(precision, "ocn_rk4_accumulate_edges_v842", ne * nl, (u_new, u_tend, i32(ne), i32(nl),
                                                                       rk_weights[rk_step]))
        if zt:
            for name in fft.TWO_LEVEL:
                fft.axpy(st[f"{name}@2"], st[f"{name}@2"], rk_weights[rk_step], td[name], mesh=m,
                         to_max_level=False)

    # the cleanup: the tracers back to concentrations, the new level's diagnostics, implicit vertical mixing
    _launch(precision, "ocn_rk4_cleanup_cells_v842", nc * nl, (
        tr_new, h_new, m["maxLevelCell"], i32(nc), i32(nl), i32(nt)))
    diagnostics_v842.diagnostic_solve(dt=dt, mesh=m, state=new_state, tracers=new_tr, diagnostics=d, forcing=f,
                                      configs=configs)
    vmix_v842.vmix_implicit(dt=dt, mesh=m, state=new_state, tracers=new_tr, diagnostics=d, configs=configs,
                            forcing=f, tracers_surface_flux=tsf)
    if configs.get("config_prescribe_velocity", False):
        u_new[:ne] = u_cur[:ne]
    if configs.get("config_prescribe_thickness", False):
        h_new[:nc] = h_cur[:nc]
    diagnostics_v842.diagnostic_solve(dt=dt, mesh=m, state=new_state, tracers=new_tr, diagnostics=d, forcing=f,
                                      configs=configs)
    land_ice_v842.effective_density_update(mesh=m, forcing=f, state=st, configs=configs)
    d["normalTransportVelocity"][:ne] = u_new[:ne]
    if gm:
        gm_v842.compute_bolus_velocity(mesh=m, diagnostics=d, configs=configs)
        d["normalTransportVelocity"][:ne] += d["normalGMBolusVelocity"][:ne]
    split_step_v842.surface_fields(mesh=m, state=st, diagnostics=d, forcing=f, configs=configs,
                                   t0_kelvin=t0_kelvin)
