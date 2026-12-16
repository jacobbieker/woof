"""E3SM v3.2.0 MPAS-Ocean's split-explicit steps (``ocn_time_integrator_split``, ``_split_ab2``) on the GPU.

:func:`split_step` is E3SM's ``'split_explicit'`` step on one block, or its
default ``'split_explicit_ab2'`` (AB2 on the baroclinic momentum, the
thickness recomputed from the mean of the new and current thicknesses;
:func:`split_init` is its init), word-exact in exact mode against the E3SM
oracle (``tools/e3sm_ocean_oracle``, ``tests/test_e3sm_ocean_oracle.py``). Where E3SM's step differs from
v8.4.2's (:mod:`woof.hex.mpas_ocean.split_step_v842`), this lane follows
E3SM:

* every level loop runs from the element's minimum level to its maximum,
  and the halo counts are ``nCellsHalo``/``nEdgesHalo`` as ``ocn_mesh``
  holds them (stage 2's ``neededHalos = 1 + n_btr_cor_iter`` and its
  decrement);
* the edge thickness is three fields (``layerThickEdgeFlux``, ``Mean``,
  ``Drag``; :mod:`.diagnostics`), each where E3SM reads it;
* stage 1 forms the vertical transport from the current velocity before
  the momentum tendency; the mid-step diagnostics (``full = .false.``) skip
  the Brunt-Vaisala frequency, the Richardson number, the attenuation
  coefficients and the pressure-adjusted SSH and its gradient;
* the momentum and thickness tendencies (:mod:`.tendency`) use
  ``mpas_constants``' gravity and ``rho_sw`` = SHR_CONST_RHOSW, zero over
  ``nEdgesAll``/``nCellsAll`` only, write no viscosity and end with the
  wetting factor; the tracer tendency zeroes the runoff and removed fluxes
  whatever the forcing, mixes on ``layerThickEdgeMean`` and advects with
  E3SM's monotone scheme (:mod:`.tracer_advection`);
* the implicit vertical mixing (:mod:`.vmix`) solves on
  ``layerThickEdgeMean`` with the bottom drag on ``layerThickEdgeDrag``;
* the end: the surface fields at ``minLevelCell`` and the coupler means
  with ``avgTotalFreshWaterTemperatureFlux``.

* the GM bolus and submesoscale eddy velocities (:mod:`.eddy`, computed
  before the step as ``ocn_forward_mode_run`` does) join the transport
  velocity, and the step ends with ``ocn_reconstruct_eddy_vectors``;
  Redi's slopes and k33 come from the same pre-step, its tracer tendency
  and vertical diffusivity (:mod:`.redi`) from the step.

Corrections (correct mode, the default): ``woof_e3sm_framework_constants``
(:mod:`.constants`), ``woof_e3sm_ri_unset_levels`` (:mod:`.diagnostics`),
``woof_e3sm_vmix_bottom_interface`` (:mod:`.vmix`) and
``woof_e3sm_eddy_mld_reference`` (:mod:`.eddy`); exact mode is E3SM's
arithmetic word for word. What the lane does not carry (CVMix, GOTM,
the bulk and land-ice forcing, short-wave absorption, KPP, the mesh-density
mixing scaling, tidal forcing, columns below the top) is refused by name (:func:`check_config`, :func:`tendency.check_mesh`).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ice import rkind
from woof.hex.mpas_ocean import vert_transport_v842
from woof.hex.mpas_ocean import split_step_v842 as v842
from woof.hex.mpas_ocean.tend_v842 import COMPILE_OPTIONS, launch_options

from . import constants
from . import diagnostics as e3diag
from . import eddy
from . import tendency, tracer_advection, vmix

#: E3SM options whose code the oracle does not compile (stand-ins that
#: refuse; tools/e3sm_ocean_oracle/stubs_unported.F90), with the value the
#: lane carries
NOT_COMPILED = {
    "config_use_cvmix": False,  # CVMix pin 52aac958: not built
    "config_use_gotm": False,
    "config_use_ecosysTracers": False,
    "config_use_DMSTracers": False,
    "config_use_MacroMoleculesTracers": False,
    "config_use_CFCTracers": False,
    "config_use_self_attraction_loading": False,
}
#: integrators the lane is built for
INTEGRATORS = ("split_explicit", "split_explicit_ab2")
MODULE_OPTIONS = COMPILE_OPTIONS
_BLOCK = 128


def check_config(configs: dict) -> None:
    """Refuse, by name, an E3SM option the lane has no code for."""
    for knob, carried in NOT_COMPILED.items():
        value = configs.get(knob, carried)
        if value != carried:
            raise ConfigurationRefusal(knob=knob, value=value,
                                       reason="the E3SM v3.2.0 ocean oracle does not compile this module",
                                       declaration=f"{knob} = {carried!r}")
    integrator = str(configs.get("config_time_integrator", "split_explicit_ab2")).strip()
    if integrator not in INTEGRATORS:
        raise ConfigurationRefusal(knob="config_time_integrator", value=integrator,
                                   reason="the E3SM lane carries the split-explicit steps only (split-implicit is "
                                   "plan item E4b)",
                                   declaration="config_time_integrator = 'split_explicit_ab2' or 'split_explicit'")
    if integrator == "split_explicit" and not configs.get("config_do_restart", False):
        raise ConfigurationRefusal(knob="config_do_restart", value=configs.get("config_do_restart", False),
                                   reason="ocn_time_integration_split_init's cold-start barotropic split is not "
                                   "ported for 'split_explicit' (it is for 'split_explicit_ab2')",
                                   declaration="config_do_restart = .true.")
    if configs.get("config_filter_btr_mode", False):
        movement = str(configs.get("config_vert_coord_movement", "uniform_stretching")).strip()
        if movement != "fixed":  # E3SM's ocn_mesh stops here
            raise ConfigurationRefusal(knob="config_vert_coord_movement", value=movement,
                                       reason="E3SM stops: filter_btr_mode has only been tested with "
                                       "config_vert_coord_movement=fixed",
                                       declaration="config_vert_coord_movement = 'fixed'")
    flow_id = int(configs.get("config_transport_tests_flow_id", 0))
    if flow_id > 0:
        raise ConfigurationRefusal(knob="config_transport_tests_flow_id", value=flow_id,
                                   reason="ocn_transport_test_velocity is not ported",
                                   declaration="config_transport_tests_flow_id = 0")
    method = str(configs.get("config_vert_advection_method", "flux-form")).strip()
    if method != "flux-form":
        raise ConfigurationRefusal(knob="config_vert_advection_method", value=method,
                                   reason="vertical remapping (PPR) is plan item E3",
                                   declaration="config_vert_advection_method = 'flux-form'")
    for knob in ("config_btr_solve_SSH2", "config_use_freq_filtered_thickness"):
        if configs.get(knob, False):
            raise ConfigurationRefusal(knob=knob, value=configs[knob],
                                       reason="the E3SM lane's barotropic stage does not carry this option yet",
                                       declaration=f"{knob} = .false.")
    v842.refuse_sphere_exact(configs, "r8")  # exact mode's sphere needs the glibc opt-in
    if e3diag.pressure_gradient_type(configs) == "constant_forced" and not rkind.trig64() \
            and not quirk_corrections.all_on(configs):
        raise ConfigurationRefusal(knob=quirk_corrections.MODE_KEY, value="exact",
                                   reason=rkind.trig_refusal("ocn_vel_pressure_grad's 'constant_forced' calls "
                                                             "glibc's double cos and sin"),
                                   declaration="config_physics_mode = 'correct' (correctly rounded cos and sin), "
                                   "or WOOF_GLIBC239_LIBM64=1 for word-exact parity")
    e3diag.check_config(configs)
    tendency.check_config(configs)
    tendency.check_tracer_config(configs)
    vmix.check_config(configs)
    tracer_advection.check_config(configs)
    eddy.check_config(configs)
    for knob, carried in AVERAGE_NOT_CARRIED.items():
        value = configs.get(knob, carried)
        if (str(value).strip() if isinstance(carried, str) else value) != carried:
            raise ConfigurationRefusal(knob=knob, value=value, reason="the E3SM lane's coupler means do not carry "
                                       "this option yet", declaration=f"{knob} = {carried!r}")


def module_source() -> str:
    """``split_step.cu``, ``eddy.cu`` and ``redi.cu`` after glibc's binary64 exp/log/pow (Arm optimized-routines,
    the algorithms glibc carries, MIT) and the cos/sin of 'constant_forced' and GM's ``betaEdge``: the
    opt-in glibc 2.39 ones (exact mode) or the correctly rounded ones."""
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    package = files("woof.hex.mpas_ocean_e3sm")
    body = "\n".join(package.joinpath(name).read_text(encoding="utf-8")
                     for name in ("split_step.cu", "eddy.cu", "redi.cu"))
    math = (root / "glibc_flt64.cuh").read_text(encoding="utf-8") + "\n"
    math += rkind.r8_trig_prelude() if rkind.trig64() else (root / "f64cr.cuh").read_text(encoding="utf-8") + "\n"
    return math + body


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...], trig64: bool):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(), options, None,
                                   f"ocn_split_step_e3sm{'_trig64' if trig64 else ''}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, launch_options(), rkind.trig64()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def integrator(configs: dict) -> str:
    """The case's ``config_time_integrator`` (E3SM's default, AB2, when absent)."""
    return str(configs.get("config_time_integrator", "split_explicit_ab2")).strip()


def split_init(*, pools: dict, configs: dict) -> None:
    """``ocn_time_integration_split_ab2_init``'s state preparation for one
    block, in place (``ocn_time_integration_split_init`` changes nothing on a
    restart, the only start the lane takes for 'split_explicit'). With
    ``config_do_restart`` the velocity is zeroed above ``minLevelEdgeBot`` and
    below ``maxLevelEdgeTop``; without it the velocity is split into its
    barotropic and baroclinic parts (``config_filter_btr_mode`` first resets
    the top layers' thickness and then drops the barotropic part)."""
    import cupy as cp
    if integrator(configs) != "split_explicit_ab2":
        return
    m, st = pools["mesh"], pools["state"]
    i32 = np.int32
    nc, ne, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertLevels"])
    if configs.get("config_do_restart", False):
        _launch("ocn_ab2_init_restart_e3sm", ne * nl, (
            st["normalVelocity"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(ne), i32(nl)))
        return
    filter_btr = bool(configs.get("config_filter_btr_mode", False))
    if filter_btr:
        _launch("ocn_ab2_init_filter_thickness_e3sm", nc, (
            st["layerThickness"], m["refBottomDepth"], m["minLevelCell"], i32(nc), i32(nl)))
    _launch("ocn_ab2_init_cold_e3sm", ne, (
        st["normalBarotropicVelocity"], st["normalBaroclinicVelocity"], st["normalVelocity"], st["layerThickness"],
        m["cellsOnEdge"], m["minLevelCell"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(ne), i32(nl)))
    if filter_btr:
        cp.copyto(st["normalVelocity"], st["normalBaroclinicVelocity"])
        st["normalBarotropicVelocity"].fill(0)


def split_step(*, dt: float, n_btr_subcycles: int, pools: dict, configs: dict, checkpoint=None,
               first_step: bool | None = None) -> None:
    """``ocn_time_integrator_split`` ('split_explicit') or
    ``ocn_time_integrator_split_ab2`` ('split_explicit_ab2', E3SM's default)
    for one block, in place on the pools; :func:`split_init` prepares the
    state once before the first step. ``first_step`` is whether this is the
    run's first step (E3SM's ``nowTimeStamp == initialTimeStamp``; required
    for 'split_explicit_ab2', so a multi-step driver cannot silently repeat
    the cold start): AB2's
    first step without ``config_do_restart`` is forward Euler with the
    configured iteration counts; every other AB2 step is one outer iteration
    of two baroclinic iterations on the old tendency and Coriolis term
    (``normalVelocityTendOld``, ``CoriolisTermOld``), and ends by recomputing
    the thickness from the mean of the new and current thicknesses.
    ``checkpoint(label)``, when given, is called where the dev trace dumps.
    With GM or the submesoscale eddies on, the caller runs :func:`eddy.init`
    once and :func:`eddy.pre_step` before each step (as :func:`run_case`
    does): the step reads their bolus and mixed-layer eddy velocities."""
    import cupy as cp
    ck = checkpoint or (lambda label: None)
    m, st, tr = pools["mesh"], pools["state"], pools["tracers"]
    d, f, td = pools["diagnostics"], pools["forcing"], pools["tend"]
    tt, tsf, vm = pools["tracersTend"], pools["tracersSurfaceFlux"], pools["verticalMesh"]
    check_config(configs)
    if integrator(configs) == "split_explicit_ab2" and first_step is None:
        raise TypeError("split_step: 'split_explicit_ab2' needs first_step (is this the run's first step?)")
    i32, real = np.int32, np.float64
    nc, ne, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertLevels"])
    me2 = int(m["edgesOnEdge"].shape[1])
    nt = int(tr["activeTracers"].shape[2])
    rdt = real(dt)
    gravity = real(constants.framework_constants(configs)["gravity"])
    split_fact = real(1.0)
    edges_owned = int(m["nEdgesArray"][0])
    n_halos = int(configs["config_num_halos"])
    if len(m["nEdgesArray"]) < n_halos + 2 or len(m["nCellsArray"]) < n_halos + 1:
        raise ConfigurationRefusal(knob="config_num_halos", value=n_halos,
                                   reason="the mesh's halo tables (nCellsArray, nEdgesArray) are sized for fewer halos",
                                   declaration=f"config_num_halos = {len(m['nEdgesArray']) - 2}")
    edges_bcl_thick = int(m["nEdgesArray"][n_halos + 1])

    def lv(pool: dict, name: str, level: int):
        return pool[name] if level == 1 else pool[f"{name}@2"]

    def state_at(level: int) -> dict:
        return {name: lv(st, name, level) for name in ("layerThickness", "normalVelocity", "ssh")}

    def tracers_at(level: int) -> dict:
        return {"activeTracers": lv(tr, "activeTracers", level), "index_temperature": tr["index_temperature"],
                "index_salinity": tr["index_salinity"]}

    def diag(level: int, full: bool = True) -> None:
        e3diag.diagnostic_solve(dt=dt, mesh=m, state=state_at(level), tracers=tracers_at(level), diagnostics=d,
                                forcing=f, vertical_mesh=vm, configs=configs, full=full)

    ab2 = integrator(configs) == "split_explicit_ab2"
    cold = ab2 and first_step and not configs.get("config_do_restart", False)

    # the preparation (AB2 leaves forcingTimeIncrement alone)
    if not ab2:
        f["forcingTimeIncrement"][...] = 0
    _launch("ocn_ss_prep_edges_e3sm", ne * nl, (
        st["normalBaroclinicVelocity"], st["normalVelocity@2"], st["normalBaroclinicVelocity@2"],
        st["normalVelocity"], st["normalBarotropicVelocity"], i32(ne), i32(nl)))
    _launch("ocn_ss_prep_cells_e3sm", nc, (
        st["ssh@2"], st["layerThickness@2"], tr["activeTracers@2"], st["ssh"], st["layerThickness"],
        tr["activeTracers"], m["minLevelCell"], m["maxLevelCell"], i32(nc), i32(nl), i32(nt)))

    n_ts = int(configs["config_n_ts_iter"])
    n_bcl = [int(configs["config_n_bcl_iter_mid"])] * n_ts
    n_bcl[0] = int(configs["config_n_bcl_iter_beg"])
    n_bcl[n_ts - 1] = int(configs["config_n_bcl_iter_end"])
    if ab2 and not cold:
        n_ts, n_bcl = 1, [2]
    u_temp = cp.zeros((ne + 1) * nl, dtype=real)
    bcl_thickness = cp.zeros(ne + 1, dtype=real)
    for step in range(1, n_ts + 1):
        level = min(step, 2)
        # stage 1: the vertical transport, the momentum tendency, the baroclinic iterations
        vert_transport_v842.vert_transport_velocity_top(
            mesh=m, resting_thickness=vm["restingThickness"], old_layer_thickness=st["layerThickness"],
            layer_thickness_edge=d["layerThicknessEdgeFlux"], normal_velocity=lv(st, "normalVelocity", level),
            old_ssh=st["ssh"], dt=dt, vert_ale_transport_top=d["vertAleTransportTop"], configs=configs)
        tendency.tend_vel(mesh=m, state={"normalVelocity": lv(st, "normalVelocity", level),
                                         "activeTracers": lv(tr, "activeTracers", level),
                                         "ssh": lv(st, "ssh", level)},
                          diagnostics=d, forcing=f, tend=td["normalVelocity"], configs=configs,
                          index_temperature=int(tr["index_temperature"]), index_salinity=int(tr["index_salinity"]),
                          launch=_launch)
        ck("tendvel")
        for j in range(n_bcl[step - 1]):
            _launch("ocn_ss_fuperp_e3sm", edges_owned * nl, (
                st["normalVelocity@2"], st["normalBaroclinicVelocity@2"], m["weightsOnEdge"], m["fEdge"],
                m["edgesOnEdge"], m["nEdgesOnEdge"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(edges_owned),
                i32(nl), i32(me2)))
            if ab2:
                # bcl_thickness is AB2's bottomDepthEdge
                _launch("ocn_ab2_bcl_e3sm", edges_owned, (
                    st["normalBaroclinicVelocity@2"], d["barotropicForcing"], u_temp, d["normalVelocityTendOld"],
                    d["CoriolisTermOld"], st["normalBaroclinicVelocity"], td["normalVelocity"],
                    st["normalVelocity@2"], st["ssh@2"], d["layerThicknessEdgeFlux"], m["dcEdge"], m["cellsOnEdge"],
                    m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(edges_owned), i32(nl), split_fact, rdt, gravity,
                    i32(0 if cold else (1 if j == 0 else 2)), i32(j == 0)))
                bcl_thickness.fill(0)
                _launch("ocn_ab2_bottom_depth_edge_e3sm", edges_bcl_thick, (
                    bcl_thickness, d["layerThicknessEdgeFlux"], st["ssh@2"], m["cellsOnEdge"], m["minLevelEdgeBot"],
                    m["maxLevelEdgeTop"], i32(edges_bcl_thick), i32(nl)))
                continue
            _launch("ocn_ss_bcl_e3sm", edges_owned, (
                st["normalBaroclinicVelocity@2"], d["barotropicForcing"], u_temp, st["normalBaroclinicVelocity"],
                td["normalVelocity"], st["normalVelocity@2"], st["ssh@2"], d["layerThicknessEdgeFlux"],
                m["dcEdge"], m["cellsOnEdge"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(edges_owned),
                i32(nl), split_fact, rdt, gravity))
            bcl_thickness.fill(0)
            _launch("ocn_ss_bcl_thickness_e3sm", edges_bcl_thick, (
                bcl_thickness, d["layerThicknessEdgeFlux"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"],
                i32(edges_bcl_thick), i32(nl)))
        ck("stage1")
        # stage 2: the barotropic velocity
        _barotropic_stage(dt=dt, n_btr_subcycles=n_btr_subcycles, mesh=m, state=st, diagnostics=d, tend=td,
                          configs=configs, bcl_thickness=bcl_thickness, gravity=gravity, ab2=ab2)
        ck("stage2")
        # stage 3
        vert_transport_v842.vert_transport_velocity_top(
            mesh=m, resting_thickness=vm["restingThickness"], old_layer_thickness=st["layerThickness"],
            layer_thickness_edge=d["layerThicknessEdgeFlux"], normal_velocity=d["normalTransportVelocity"],
            old_ssh=st["ssh"], dt=dt, vert_ale_transport_top=d["vertAleTransportTop"], configs=configs)
        tendency.tend_thick(mesh=m, diagnostics=d, forcing=f, tend=td["layerThickness"], configs=configs)
        ck("tendthick")
        tendency.tend_tracer(dt=dt, mesh=m, layer_thickness=st["layerThickness@2"], tracers=tracers_at(2),
                             tracers_tend=tt, tracers_surface_flux=tsf, diagnostics=d, forcing=f, configs=configs,
                             launch=_launch)
        ck("tendtracer")
        h_cur, h_new = st["layerThickness"], st["layerThickness@2"]
        tr_cur, tr_new = tr["activeTracers"], tr["activeTracers@2"]
        if step < n_ts:
            _launch("ocn_ss_mid_cells_e3sm", nc, (
                h_new, tr_new, h_cur, td["layerThickness"], tr_cur, tt["activeTracersTend"], m["minLevelCell"],
                m["maxLevelCell"], i32(nc), i32(nl), i32(nt), i32(tr["activeGRP_start"]), i32(tr["activeGRP_end"]),
                rdt))
            _launch("ocn_ss_mid_edges_e3sm", ne * nl, (
                st["normalVelocity@2"], st["normalBarotropicVelocity@2"], st["normalBaroclinicVelocity@2"],
                m["edgeMask"], i32(ne), i32(nl)))
            diag(2, full=False)
        else:
            _launch("ocn_ss_final_thickness_e3sm", nc, (
                h_new, h_cur, td["layerThickness"], m["minLevelCell"], m["maxLevelCell"], i32(nc), i32(nl), rdt))
            if ab2 and not cold:
                # AB2 after the first step: the thickness again, its flux on the mean of the new and current
                # thicknesses (the tracer tendency is the one above)
                _launch("ocn_ab2_thick_edge_e3sm", ne, (
                    d["layerThicknessEdgeFlux"], h_new, h_cur, m["cellsOnEdge"], m["minLevelEdgeBot"],
                    m["maxLevelEdgeTop"], i32(ne), i32(nl)))
                _transport_velocity(mesh=m, state=st, diagnostics=d, configs=configs,
                                    n_edges=_halo(m["nEdgesArray"], n_halos - 1), upwind=False)
                _launch("ocn_ab2_z_e3sm", nc, (
                    d["zMid"], d["zTop"], h_new, h_cur, m["bottomDepth"], m["minLevelCell"], m["maxLevelCell"],
                    i32(nc), i32(nl)))
                vert_transport_v842.vert_transport_velocity_top(
                    mesh=m, resting_thickness=vm["restingThickness"], old_layer_thickness=st["layerThickness"],
                    layer_thickness_edge=d["layerThicknessEdgeFlux"], normal_velocity=d["normalTransportVelocity"],
                    old_ssh=st["ssh"], dt=dt, vert_ale_transport_top=d["vertAleTransportTop"], configs=configs)
                tendency.tend_thick(mesh=m, diagnostics=d, forcing=f, tend=td["layerThickness"], configs=configs)
                _launch("ocn_ss_final_thickness_e3sm", nc, (
                    h_new, h_cur, td["layerThickness"], m["minLevelCell"], m["maxLevelCell"], i32(nc), i32(nl), rdt))
                ck("ab2thick")
            _launch("ocn_ss_final_tracers_e3sm", nc, (
                tr_new, tr_cur, tt["activeTracersTend"], h_cur, h_new, m["minLevelCell"], m["maxLevelCell"],
                i32(nc), i32(nl), i32(nt), i32(tr["index_salinity"]), rdt))
            _launch("ocn_ss_final_velocity_e3sm", ne * nl, (
                st["normalVelocity@2"], st["normalBarotropicVelocity@2"], st["normalBaroclinicVelocity@2"],
                st["normalBaroclinicVelocity"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(ne), i32(nl)))
        ck("loopend")

    diag(2)
    ck("diagA")
    vmix.vmix_implicit(dt=dt, mesh=m, state=state_at(2), tracers=tracers_at(2), diagnostics=d, forcing=f,
                       configs=configs, launch=_launch)
    ck("vmix")
    if configs.get("config_prescribe_velocity", False):
        st["normalVelocity@2"][:ne] = st["normalVelocity"][:ne]
    if configs.get("config_prescribe_thickness", False):
        st["layerThickness@2"][:nc] = st["layerThickness"][:nc]
    diag(2)
    ck("diagB")
    _surface_fields(mesh=m, state=st, diagnostics=d, forcing=f, configs=configs)
    eddy.reconstruct(mesh=m, diagnostics=d, configs=configs)
    ck("avg")


#: the coupler-mean options the lane does not carry, with the value it carries
AVERAGE_NOT_CARRIED = {"config_remove_ais_river_runoff": False, "config_remove_ais_ice_runoff": False,
                       "config_glc_thermal_forcing_coupling_mode": "off"}


def _surface_fields(*, mesh: dict, state: dict, diagnostics: dict, forcing: dict, configs: dict) -> None:
    """The step's end: the cell-centred velocity and SSH gradient
    (``mpas_reconstruct_gpu``, halos included), the coupler's surface fields
    at ``minLevelCell`` and ``ocn_time_average_coupled_accumulate`` (v8.4.2's
    means and ``avgTotalFreshWaterTemperatureFlux``)."""
    m, st, d, f = mesh, state, diagnostics, forcing
    i32 = np.int32
    nc, nl = int(m["nCells"]), int(m["nVertLevels"])
    me = int(m["edgesOnCell"].shape[1])
    sphere = i32(bool(configs.get("mesh:on_a_sphere", False)))
    for u, names, levels in ((st["normalVelocity@2"], ("velocityX", "velocityY", "velocityZ", "velocityZonal",
                                                        "velocityMeridional"), nl),
                             (d["gradSSH"], ("gradSSHX", "gradSSHY", "gradSSHZ", "gradSSHZonal",
                                             "gradSSHMeridional"), 1)):
        v842._launch("r8", "ocn_ss_reconstruct_v842", nc * levels, (
            *(d[n] for n in names), u, m["coeffs_reconstruct"], m["nEdgesOnCell"], m["edgesOnCell"], m["latCell"],
            m["lonCell"], i32(nc), i32(levels), i32(me), sphere, i32(levels), i32(levels)))
    _launch("ocn_ss_surface_e3sm", nc, (
        d["surfaceVelocity"], d["SSHGradient"], d["velocityZonal"], d["velocityMeridional"], d["gradSSHZonal"],
        d["gradSSHMeridional"], m["minLevelCell"], i32(nc), i32(nl), i32(d["index_surfaceVelocityZonal"]),
        i32(d["index_surfaceVelocityMeridional"]), i32(d["index_SSHGradientZonal"]),
        i32(d["index_SSHGradientMeridional"])))
    n_forcing, n_acc = int(f["nCells"]), int(f["nAccumulatedCoupled"])
    v842._launch("r8", "ocn_ss_time_average_v842", n_forcing, (
        f["avgTracersSurfaceValue"], f["avgSSHGradient"], f["avgSurfaceVelocity"], d["tracersSurfaceValue"],
        d["gradSSHZonal"], d["gradSSHMeridional"], d["surfaceVelocity"], i32(n_forcing),
        i32(f["avgTracersSurfaceValue"].shape[1]), i32(f["index_avgTemperatureSurfaceValue"]),
        i32(f["index_avgSSHGradientZonal"]), i32(f["index_avgSSHGradientMeridional"]), i32(n_acc),
        np.float64(constants.OCEAN["T0_Kelvin"])))
    _launch("ocn_ss_avg_fw_temperature_flux_e3sm", n_forcing, (
        f["avgTotalFreshWaterTemperatureFlux"], f["totalFreshWaterTemperatureFlux"], i32(n_forcing), i32(n_acc)))
    f["nAccumulatedCoupled"] = n_acc + 1


def _halo(counts, i: int) -> int:
    """``n*Halo(i)`` (ocn_mesh: owned count at i = 0)."""
    return int(counts[i])


def _transport_velocity(*, mesh: dict, state: dict, diagnostics: dict, configs: dict, n_edges: int,
                        upwind: bool) -> None:
    """The transport velocity on edges 1..n_edges: barotropic plus
    baroclinic (plus the eddy velocities), corrected to the barotropic
    thickness flux; ``upwind`` first resets the edge thickness upwind (flux
    type 'upwind')."""
    m, st, d = mesh, state, diagnostics
    i32, real = np.int32, np.float64
    use_correction = real(1.0 if configs.get("config_vel_correction", True) else 0.0)
    _launch("ocn_btr_transport_e3sm", n_edges, (
        d["normalTransportVelocity"], d["layerThicknessEdgeFlux"], st["normalBarotropicVelocity@2"],
        st["normalBaroclinicVelocity@2"], d["barotropicThicknessFlux"], st["layerThickness"], m["edgeMask"],
        m["cellsOnEdge"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(n_edges), i32(m["nVertLevels"]),
        i32(upwind), use_correction, d["normalGMBolusVelocity"], i32(eddy.gm_on(configs)),
        d["normalMLEvelocity"] if eddy.submeso_on(configs) else d["normalGMBolusVelocity"],
        i32(eddy.submeso_on(configs))))


def _barotropic_stage(*, dt: float, n_btr_subcycles: int, mesh: dict, state: dict, diagnostics: dict, tend: dict,
                      configs: dict, bcl_thickness, gravity, ab2: bool = False) -> None:
    """Stage 2 of E3SM's ``ocn_time_integrator_split`` ('split_explicit') or
    ``ocn_time_integrator_split_ab2`` (``ab2``), in place. AB2's water column
    on an edge is its bottom depth (``bcl_thickness``) plus the subcycle's
    SSH (split_explicit's: the baroclinic thickness plus the SSH change), and
    it accumulates and averages the barotropic velocity and flux on every
    edge (split_explicit: the owned ones)."""
    import cupy as cp
    m, st, d = mesh, state, diagnostics
    i32, real = np.int32, np.float64
    nc, ne, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertLevels"])
    me, me2 = int(m["edgesOnCell"].shape[1]), int(m["edgesOnEdge"].shape[1])
    cells, edges = m["nCellsArray"], m["nEdgesArray"]
    nh = int(configs["config_num_halos"])
    n_cor = int(configs["config_n_btr_cor_iter"])
    needed = 1 + n_cor
    decrement = nh % needed
    gam1, gam2 = real(configs["config_btr_gam1_velWt1"]), real(configs["config_btr_gam2_SSHWt1"])
    flux_type = e3diag.THICK_EDGE_FLUX[str(configs.get("config_thickness_flux_type", "centered")).strip()]
    rdt = real(dt)
    n_sub = n_btr_subcycles * int(configs["config_btr_subcycle_loop_factor"])
    ssh_new = st["ssh@2"]
    btr_new = st["normalBarotropicVelocity@2"]
    forcing, flux = d["barotropicForcing"], d["barotropicThicknessFlux"]
    ssh_sub = [st["sshSubcycle"], st["sshSubcycle@2"]]
    u_sub = [st["normalBarotropicVelocitySubcycle"], st["normalBarotropicVelocitySubcycle@2"]]

    if configs.get("config_filter_btr_mode", False):
        forcing[:ne] = 0
    ssh_sub[0][:nc] = st["ssh"][:nc]
    u_sub[0][:ne] = st["normalBarotropicVelocity"][:ne]
    btr_new[:ne] = st["normalBarotropicVelocity"][:ne]
    flux[:ne] = 0
    vel_temp = cp.zeros(ne + 1, dtype=real)
    wct = cp.zeros(ne + 1, dtype=real)
    delta = cp.zeros(nc, dtype=real)

    def edges_at(counter: int) -> int:
        return _halo(edges, 0) if counter <= 1 else _halo(edges, counter - 1)

    def cells_at(counter: int) -> int:
        return _halo(cells, 0) if counter <= 1 else _halo(cells, counter - 1)

    def velocity(new, cur, u_perp, ssh_cur, ssh_nxt, weighted: int, n_edges: int) -> None:
        _launch("ocn_btr_velocity_e3sm", n_edges, (
            new, cur, u_perp, ssh_cur, ssh_nxt, forcing, m["edgeMask"], m["cellsOnEdge"], m["nEdgesOnEdge"],
            m["edgesOnEdge"], m["weightsOnEdge"], m["fEdge"], m["dcEdge"], i32(n_edges), i32(nl), i32(me2), rdt,
            i32(n_btr_subcycles), gravity, i32(weighted), gam2))

    old, new = 0, 1
    cell_counter = edge_counter = 0
    for _ in range(n_sub):
        if cell_counter < needed:
            cell_counter = nh - decrement
            edge_counter = nh + 1 - decrement
        if gam1 > real(1.0e-12):
            velocity(u_sub[new], u_sub[old], u_sub[old], ssh_sub[old], ssh_sub[old], 0, edges_at(edge_counter))
        edge_counter -= 1
        n_cells, n_edges = cells_at(cell_counter), edges_at(edge_counter)
        _launch("ocn_btr_vel_temp_e3sm", ne, (vel_temp, u_sub[old], u_sub[new], gam1, i32(ne)))
        if not ab2:
            _launch("ocn_btr_delta_ssh_e3sm", nc, (delta, ssh_sub[old], ssh_new, i32(nc)))
        _launch("ocn_btr_wct_edge_e3sm", ne, (wct, vel_temp, ssh_sub[old] if ab2 else delta, bcl_thickness,
                                              m["cellsOnEdge"], m["maxLevelEdgeTop"], i32(ne), i32(flux_type)))
        _launch("ocn_btr_ssh_e3sm", n_cells, (
            ssh_sub[new], tend["ssh"], ssh_sub[old], vel_temp, wct, m["nEdgesOnCell"], m["edgesOnCell"],
            m["edgeSignOnCell"], m["maxLevelEdgeTop"], m["dvEdge"], m["areaCell"], i32(n_cells), i32(me), rdt,
            i32(n_btr_subcycles)))
        _launch("ocn_btr_flux_sum_e3sm", n_edges, (flux, vel_temp, wct, m["maxLevelEdgeTop"], i32(n_edges), i32(1)))
        cell_counter -= 1
        for _ in range(n_cor):
            n_copy = _halo(edges, min(edge_counter, nh)) + 1
            vel_temp[:n_copy] = u_sub[new][:n_copy]
            velocity(u_sub[new], u_sub[old], vel_temp, ssh_sub[old], ssh_sub[new], 1, edges_at(edge_counter))
            edge_counter -= 1
            cell_counter -= 1
        n_acc = ne if ab2 else _halo(edges, 0)
        _launch("ocn_btr_accumulate_e3sm", n_acc, (btr_new, u_sub[new], i32(n_acc)))
        old, new = new, old

    n_mean = ne if ab2 else _halo(edges, 0)
    _launch("ocn_btr_means_e3sm", n_mean, (flux, btr_new, i32(n_mean), i32(n_sub)))
    _transport_velocity(mesh=m, state=st, diagnostics=d, configs=configs, n_edges=_halo(edges, nh - 1),
                        upwind=flux_type == 3)


def run_case(case: dict, physics_mode: str = "exact") -> dict:
    """One step of an oracle case on the device, as ``run_split_step.F90``
    drives E3SM: the starting state's diagnostics (time level 1), then the
    step; every real and integer field back as a host array. ``physics_mode``
    is the case's ``config_physics_mode`` ('exact' by default: the oracle is
    held word for word in exact mode)."""
    import cupy as cp
    from woof.verify import e3sm_ocean_split_step_oracle as oracle
    from woof.verify import mpas_ocean_stream as stream

    configs = {**case["config"], "config_physics_mode": physics_mode}
    check_config(configs)
    dev = stream.on_device(oracle.FIELDS, case)
    tendency.check_mesh(dev["mesh"])
    split_init(pools=dev, configs=configs)  # the driver's ocn_time_integration_split*_init
    st, tr = dev["state"], dev["tracers"]
    e3diag.diagnostic_solve(dt=case["dt"], mesh=dev["mesh"],
                            state={n: st[n] for n in ("layerThickness", "normalVelocity", "ssh")},
                            tracers={n: tr[n] for n in ("activeTracers", "index_temperature", "index_salinity")},
                            diagnostics=dev["diagnostics"], forcing=dev["forcing"], vertical_mesh=dev["verticalMesh"],
                            configs=configs)
    # ocn_forward_mode_run before ocn_timestep (the driver's GM_init ran at its init)
    eddy.init(mesh=dev["mesh"], diagnostics=dev["diagnostics"], configs=configs)
    eddy.pre_step(mesh=dev["mesh"], state={n: st[n] for n in ("layerThickness", "normalVelocity", "ssh")},
                  diagnostics=dev["diagnostics"], configs=configs,
                  tracers={n: tr[n] for n in ("activeTracers", "index_temperature", "index_salinity")})
    split_step(dt=case["dt"], n_btr_subcycles=int(configs["nBtrSubcycles"]), pools=dev, configs=configs,
               first_step=True)  # the driver runs the initial step
    return {f"{pool}/{name}": cp.asnumpy(dev[pool][name]) for pool, name, kind, _ in oracle.FIELDS
            if kind in (stream.REAL, stream.INT) and dev[pool][name] is not None}
