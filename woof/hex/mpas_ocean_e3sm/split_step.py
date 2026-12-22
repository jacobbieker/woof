"""E3SM v3.2.0 MPAS-Ocean's split steps (``ocn_time_integrator_split``, ``_split_ab2``, ``_si``) on the GPU.

:func:`split_step` is E3SM's ``'split_explicit'`` step on one block, its
default ``'split_explicit_ab2'`` (AB2 on the baroclinic momentum, the
thickness recomputed from the mean of the new and current thicknesses), or
``'split_implicit'`` (the barotropic SSH solved implicitly by E3SM's s-step
CG or BiCGStab with the RAS, block-Jacobi or Jacobi preconditioner or none
(RAS and block-Jacobi: Reference LAPACK's packed Cholesky inverse, DPPTRF
and DPPTRI, applied by DSPMV, each in its serial order); partition-match mode's
Knuth double-double reductions; in exact mode every reduction one thread's
sum in the oracle's serial order, in correct mode parallel block sums with the
solver's loop test on the device and a parallel packed inverse, user
decision 2026-12-17); :func:`split_init` is their init. Word-exact in exact
mode against the E3SM oracle (``tools/e3sm_ocean_oracle``, ``tests/test_e3sm_ocean_oracle.py``). Where E3SM's step differs from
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
  and vertical diffusivity (:mod:`.redi`) from the step;
* the frequency-filtered thickness (``config_use_freq_filtered_thickness``,
  z-tilde) runs in every integrator on v8.4.2's kernels
  (:mod:`woof.hex.mpas_ocean.freq_filtered_thickness_v842`), its
  divergence summed to ``maxLevelEdgeTop`` as E3SM's is;
* the bulk wind stress, thickness, heat and salt fluxes and the short-wave
  absorption are :mod:`.forcing`;
* the land-ice fluxes and the subglacial runoff are :mod:`.land_ice`
  (:func:`.land_ice.pre_step` before each step, as :func:`run_case` does);
* frazil ice is :mod:`.frazil` (:func:`.frazil.pre_step` before that);
* the tides and the topographic wave drag are :mod:`.tides`
  (:func:`.tides.wave_drag_init` once after the starting state's
  diagnostics, :func:`.tides.pre_step` after the land ice's);
* ``ocn_time_integrator_rk4`` ('RK4') is :mod:`.rk4`.

Corrections (correct mode, the default): ``woof_e3sm_framework_constants``
(:mod:`.constants`), ``woof_e3sm_ri_unset_levels`` (:mod:`.diagnostics`),
``woof_e3sm_vmix_bottom_interface`` (:mod:`.vmix`),
``woof_e3sm_eddy_mld_reference`` (:mod:`.eddy`), ``woof_exponential_decay``
(:func:`.forcing.tracer_forcings`) and
``woof_e3sm_ab2_filtered_thickness`` (AB2's recomputed thickness takes the
high-frequency thickness, which E3SM leaves out there though the tracer
tendency's vertical transport had it, so a uniform tracer would not stay
uniform); exact mode is E3SM's arithmetic word for word. What the lane does not carry (the full
self-attraction and loading, columns below the top) is refused by name (:func:`check_config`, :func:`tendency.check_mesh`).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ice import rkind
from woof.hex.mpas_ocean import freq_filtered_thickness_v842 as fft
from woof.hex.mpas_ocean import vert_transport_v842
from woof.hex.mpas_ocean import split_step_v842 as v842
from woof.hex.mpas_ocean.tend_v842 import COMPILE_OPTIONS, launch_options

from . import constants
from . import diagnostics as e3diag
from . import cvmix, eddy, frazil, land_ice, outside_columns, rk4, tides
from . import forcing as surface
from . import tendency, tracer_advection, vertical_remap, vmix

#: E3SM options whose code the oracle does not compile (stand-ins that
#: refuse; tools/e3sm_ocean_oracle/stubs_unported.F90), with the value the
#: lane carries
NOT_COMPILED = {
    "config_use_ecosysTracers": False,
    "config_use_DMSTracers": False,
    "config_use_MacroMoleculesTracers": False,
    "config_use_CFCTracers": False,
    "config_use_self_attraction_loading": False,
    "config_use_wetting_drying": False,  # RK4's drying limiter and check
    "config_use_time_varying_atmospheric_forcing": False,
    "config_use_time_varying_land_ice_forcing": False,
}
#: integrators the lane is built for
INTEGRATORS = ("split_explicit", "split_explicit_ab2", "split_implicit", "RK4")
#: config_btr_si_preconditioner values E3SM takes
SI_PRECONDITIONERS = ("ras", "block_jacobi", "jacobi", "none")
#: ocn_time_integrator_si_preconditioner's switch from 'ras'/'block_jacobi'
#: to Jacobi and 'scg' above this many cells per rank, in the CPU (LAPACK)
#: build the oracle compiles (OpenACC's is 2400, MAGMA's and CUBLAS's 4800)
SI_RAS_CELL_LIMIT = 1200
#: the SIvec_* work vectors E3SM keeps (diagnostics, semiImplicitTimePKG)
SI_VECTORS = ("ph0", "ph1", "q0", "qh0", "r0", "r00", "r1", "rh0", "rh1", "s0", "s1", "sh0", "sh1", "t0", "t1",
              "v0", "w0", "w1", "wh0", "wh1", "y0", "z0", "z1", "zh0", "zh1")
AB2_FILTER_KEY = "woof_e3sm_ab2_filtered_thickness"
MODULE_OPTIONS = COMPILE_OPTIONS
_BLOCK = 128
#: the parallel reductions' block size and most first-pass blocks (split_step.cu's SI_TPB)
_SI_TPB, _SI_GRID = 256, 256
#: the parallel route's solver iterations between the host's convergence reads
SI_CHECK_EVERY = 8


def check_config(configs: dict) -> None:
    """Refuse, by name, an E3SM option the lane has no code for."""
    outside_columns.mode(configs)
    for knob, carried in NOT_COMPILED.items():
        value = configs.get(knob, carried)
        if value != carried:
            raise ConfigurationRefusal(knob=knob, value=value,
                                       reason="the E3SM v3.2.0 ocean oracle does not compile this module",
                                       declaration=f"{knob} = {carried!r}")
    integrator = str(configs.get("config_time_integrator", "split_explicit_ab2")).strip()
    if integrator not in INTEGRATORS:
        raise ConfigurationRefusal(knob="config_time_integrator", value=integrator,
                                   reason="the E3SM lane carries E3SM's split steps and RK4 (not local time "
                                   "stepping)",
                                   declaration="config_time_integrator = " + " | ".join(repr(k) for k in INTEGRATORS))
    if integrator == "split_implicit":
        pre = str(configs.get("config_btr_si_preconditioner", "ras")).strip()
        match = bool(configs.get("config_btr_si_partition_match_mode", False))
        # partition match overwrites the preconditioner with 'jacobi' before E3SM reads it
        if not match and pre not in SI_PRECONDITIONERS:  # E3SM stops (MPAS_LOG_CRIT)
            raise ConfigurationRefusal(knob="config_btr_si_preconditioner", value=pre,
                                       reason="E3SM stops: not a split-implicit preconditioner",
                                       declaration="config_btr_si_preconditioner = "
                                       + " | ".join(repr(k) for k in SI_PRECONDITIONERS))
        n_large = int(configs.get("config_n_btr_si_large_iter", 1))
        if n_large < 1 and int(configs.get("config_n_ts_iter", 2)) != 1:
            raise ConfigurationRefusal(knob="config_n_btr_si_large_iter", value=n_large,
                                       reason="no large iteration: E3SM divides the time step by zero and skips "
                                       "the barotropic solve",
                                       declaration="config_n_btr_si_large_iter >= 1")
    if integrator in ("split_implicit", "RK4") and configs.get("config_btr_solve_SSH2", False):
        raise ConfigurationRefusal(knob="config_btr_solve_SSH2", value=configs["config_btr_solve_SSH2"],
                                   reason=f"E3SM's {integrator!r} step has no subcycled SSH corrector: it ignores this",
                                   declaration="config_btr_solve_SSH2 = .false.")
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
    vertical_remap.check_config(configs)
    ab2_filter(configs)
    knob = "config_use_highFreqThick_del2"
    if fft.active(configs) and configs.get(knob, False):
        raise ConfigurationRefusal(knob=knob, value=True,
                                   reason="E3SM crashes: ocn_high_freq_thickness_hmix_del2_tend reads areaCell, "
                                   "dvEdge, dcEdge and meshScalingDel2 through local pointers it never associates",
                                   declaration=f"{knob} = .false.")
    rk4.filter_from_top(configs)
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


def ab2_filter(configs: dict) -> bool:
    """Correction ``woof_e3sm_ab2_filtered_thickness``: whether AB2's
    recomputed thickness keeps the high-frequency thickness ('filtered',
    correct mode) or drops it ('e3sm', exact mode)."""
    value = str(quirk_corrections.option(configs, AB2_FILTER_KEY)).strip()
    if value not in ("e3sm", "filtered"):
        raise ConfigurationRefusal(knob=AB2_FILTER_KEY, value=value, reason="not an option",
                                   declaration=f"{AB2_FILTER_KEY} = 'e3sm' | 'filtered'")
    return value == "filtered"


def module_source() -> str:
    """``split_step.cu``, ``eddy.cu``, ``redi.cu``, ``rk4.cu``, ``vertical_remap.cu`` and ``forcing.cu`` after glibc's
    binary64 exp/log/pow (Arm optimized-routines, the algorithms glibc carries, MIT) and the cos/sin of 'constant_forced' and GM's ``betaEdge``: the
    opt-in glibc 2.39 ones (exact mode) or the correctly rounded ones."""
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    package = files("woof.hex.mpas_ocean_e3sm")
    body = "\n".join(package.joinpath(name).read_text(encoding="utf-8")
                     for name in ("split_step.cu", "eddy.cu", "redi.cu", "rk4.cu", "vertical_remap.cu",
                                  "forcing.cu"))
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


def _launch_shape(name: str, grid: int, block: int, args: tuple) -> None:
    import cupy as cp
    _module_on(cp.cuda.Device().id, launch_options(), rkind.trig64()).get_function(name)((grid,), (block,), args)


def si_parallel(configs: dict) -> bool:
    """Whether the split-implicit solver takes the parallel route: in correct
    (fast) mode, its reductions as parallel block sums and its loop test on
    the device (user decision 2026-12-17); in exact mode E3SM's serial sums
    and the host's test every iteration, word for word."""
    return quirk_corrections.default_umbrella(configs.get(quirk_corrections.MODE_KEY)) == "all"


def integrator(configs: dict) -> str:
    """The case's ``config_time_integrator`` (E3SM's default, AB2, when absent)."""
    return str(configs.get("config_time_integrator", "split_explicit_ab2")).strip()


def split_init(*, pools: dict, configs: dict, dt: float | None = None) -> None:
    """The integrator's init (:func:`_integrator_init`), with the values outside
    the columns set or refused around it (:mod:`.outside_columns`): call
    it once before the first step, with every integrator."""
    outside_columns.check_water(pools=pools, configs=configs, given=outside_columns.baroclinic_given(
        pools["mesh"], configs, integrator(configs)))
    outside_columns.define(pools=pools, configs=configs)
    outside_columns.check_water(pools=pools, configs=configs,
                                beside=outside_columns.beside_reads(configs, integrator(configs)),
                                cleared=outside_columns.edges_cleared(pools["mesh"], configs, integrator(configs)))
    _integrator_init(pools=pools, configs=configs, dt=dt)
    tides.init(pools=pools, configs=configs)
    outside_columns.clear_fill(pools=pools, configs=configs)


def _integrator_init(*, pools: dict, configs: dict, dt: float | None) -> None:
    """``ocn_time_integration_split_init`` ('split_explicit'),
    ``ocn_time_integration_split_ab2_init`` ('split_explicit_ab2') or
    ``ocn_time_integration_si_init`` ('split_implicit', which needs ``dt``)
    for one block, in place. 'split_explicit' changes nothing on a restart. Without ``config_do_restart`` the velocity is split
    into its barotropic and baroclinic parts (``config_filter_btr_mode`` first
    resets the top layers' thickness and then drops the barotropic part); AB2
    with it zeroes the velocity above ``minLevelEdgeBot`` and below
    ``maxLevelEdgeTop``. The split-implicit init then forms its solver's
    constants and preconditioner (:func:`_si_init`)."""
    kind = integrator(configs)
    if kind == "RK4":  # ocn_time_integration_rk4_init: the provisional state's pool, nothing else
        return
    if kind == "split_explicit" and configs.get("config_do_restart", False):
        return
    m, st = pools["mesh"], pools["state"]
    i32 = np.int32
    nc, ne, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertLevels"])
    if kind == "split_implicit":
        if dt is None:
            raise TypeError("split_init: 'split_implicit' needs dt (ocn_time_integration_si_init(domain, dt))")
        nh = int(configs["config_num_halos"])
        if len(m["nEdgesArray"]) < max(nh + 2, 3) or len(m["nCellsArray"]) < nh + 1:
            raise ConfigurationRefusal(knob="config_num_halos", value=nh,
                                       reason="the mesh's halo tables (nCellsArray, nEdgesArray) are sized for fewer "
                                       "halos, or ocn_time_integrator_si's nEdgesHalo(2) is missing",
                                       declaration=f"config_num_halos = {len(m['nEdgesArray']) - 2}")
        _si_preconditioner(configs, _halo(m["nCellsArray"], 0))  # refuse before the pools change
        if not configs.get("config_do_restart", False):
            _cold_split(pools=pools, configs=configs, n_cells=_halo(m["nCellsArray"], nh - 1),
                        n_edges=_halo(m["nEdgesArray"], nh))
        _si_init(dt=dt, pools=pools, configs=configs)
        return
    _refuse_ab2_ssh2_halos(m, configs)  # before the pools change
    if configs.get("config_do_restart", False):
        _launch("ocn_ab2_init_restart_e3sm", ne * nl, (
            st["normalVelocity"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(ne), i32(nl)))
        return
    _cold_split(pools=pools, configs=configs, n_cells=nc, n_edges=ne)


def _refuse_ab2_ssh2_halos(mesh: dict, configs: dict) -> None:
    if configs.get("config_btr_solve_SSH2", False) and integrator(configs) == "split_explicit_ab2" \
            and _halo(mesh["nCellsArray"], 0) < int(mesh["nCells"]):
        raise ConfigurationRefusal(knob="config_btr_solve_SSH2", value=True,
                                   reason="on a mesh with halo cells ocn_time_integrator_split_ab2's SSH corrector "
                                   "reads its work array sshTemp past the cells it wrote",
                                   declaration="config_btr_solve_SSH2 = .false., or a mesh without halo cells")


def _cold_split(*, pools: dict, configs: dict, n_cells: int, n_edges: int) -> None:
    """The inits' cold start on cells 1..n_cells and edges 1..n_edges: the
    velocity split into its barotropic and baroclinic parts
    (``config_filter_btr_mode`` first resets the top layers' thickness, then
    drops the barotropic part)."""
    import cupy as cp
    m, st = pools["mesh"], pools["state"]
    i32 = np.int32
    nl = int(m["nVertLevels"])
    filter_btr = bool(configs.get("config_filter_btr_mode", False))
    if filter_btr:
        _launch("ocn_ab2_init_filter_thickness_e3sm", n_cells, (
            st["layerThickness"], m["refBottomDepth"], m["minLevelCell"], i32(n_cells), i32(nl)))
    _launch("ocn_ab2_init_cold_e3sm", n_edges, (
        st["normalBarotropicVelocity"], st["normalBaroclinicVelocity"], st["normalVelocity"], st["layerThickness"],
        m["cellsOnEdge"], m["minLevelCell"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(n_edges), i32(nl)))
    if filter_btr:
        cp.copyto(st["normalVelocity"], st["normalBaroclinicVelocity"])
        st["normalBarotropicVelocity"].fill(0)


def _si_preconditioner(configs: dict, owned: int) -> tuple[str, str]:
    """``ocn_time_integrator_si_preconditioner``'s choice on one rank (where
    ``mean_num_cells`` is the owned cells): (preconditioner, algorithm).
    Partition match forces Jacobi and 'scg'; so do 'ras' and 'block_jacobi'
    above :data:`SI_RAS_CELL_LIMIT` cells."""
    pre = str(configs.get("config_btr_si_preconditioner", "ras")).strip()
    if bool(configs.get("config_btr_si_partition_match_mode", False)) or \
            (pre in ("ras", "block_jacobi") and owned > SI_RAS_CELL_LIMIT):
        return "jacobi", "scg"
    return pre, "sbicg"


def _si_init(*, dt: float, pools: dict, configs: dict) -> None:
    """``ocn_time_integration_si_init`` after the cold start and
    ``ocn_time_integrator_si_preconditioner`` on one rank: the RMS cell area
    and the tolerances, ``zTop`` and the new SSH (whose minimum below -10 m
    linearizes the solver about the bottom depth alone), the large-iteration
    count and time step, the solver's constants (glibc's pow, on the device)
    and the preconditioner. Partition match forces Jacobi and 'scg'; so do
    'ras' and 'block_jacobi' on more than 1200 cells, and below that they
    are the packed inverse of the operator on ``nCellsHalo(2)`` cells
    ('ras') or the owned cells ('block_jacobi'): DPPTRF and DPPTRI on one
    GPU thread, whose ``info`` E3SM's LAPACK build does not read (a pivot
    that is not positive leaves the factor as LAPACK does, and the step goes
    on with it). In correct mode the inverse is formed in parallel
    (:func:`_parallel_inverse`; LAPACK's routines when a pivot is not
    positive). The solver's state is kept in ``pools["_si"]``."""
    import cupy as cp
    m, st, d = pools["mesh"], pools["state"], pools["diagnostics"]
    i32, real = np.int32, np.float64
    nl = int(m["nVertLevels"])
    gravity = real(constants.framework_constants(configs)["gravity"])
    owned = _halo(m["nCellsArray"], 0)
    n_ts = int(configs["config_n_ts_iter"])
    n_large = 2 if n_ts == 1 else int(configs["config_n_btr_si_large_iter"])
    match = bool(configs.get("config_btr_si_partition_match_mode", False))
    tol_factor = 1.0e-8 if match else float(configs["config_btr_si_tolerance"])
    out = cp.zeros(10, dtype=real)
    _launch("ocn_si_init_scalars_e3sm", 1, (out, m["areaCell"], i32(owned), real(dt), gravity,
                                            i32(0 if n_ts == 1 else n_large), real(tol_factor)))
    (area_mean, mean_num_cells, tol_outer, tol_inner, dt_si, r1dts, r1dt, r1g, alpha1,
     alpha2) = (float(x) for x in cp.asnumpy(out))
    _launch("ocn_si_init_ztop_e3sm", owned, (d["zTop"], st["ssh@2"], st["layerThickness"], m["bottomDepth"],
                                             m["minLevelCell"], m["maxLevelCell"], i32(owned), i32(nl)))
    ismf = 0.0 if float(cp.min(st["ssh@2"])) < -10.0 else 1.0
    if int(mean_num_cells) != owned:
        raise AssertionError("mean_num_cells is not the owned cells on one rank")
    pre, algorithm = _si_preconditioner(configs, owned)
    for name in SI_VECTORS:  # E3SM's persistent work vectors (the stream's when it carries them)
        if d.get(f"SIvec_{name}") is None:
            d[f"SIvec_{name}"] = cp.zeros(int(m["nCells"]) + 1, dtype=real)
    prec, packed, n_prec = None, None, owned
    if pre in ("ras", "block_jacobi"):
        n_prec = _halo(m["nCellsArray"], 2) if pre == "ras" else owned
        n_packed = n_prec * (n_prec + 1) // 2
        packed, info = cp.zeros(n_packed, dtype=real), cp.zeros(2, dtype=i32)
        _launch("ocn_si_prec_ras_build_e3sm", n_prec, (
            packed, m["bottomDepth"], m["dvEdge"], m["dcEdge"], m["areaCell"], m["nEdgesOnCell"], m["edgesOnCell"],
            m["edgeSignOnCell"], m["cellsOnEdge"], i32(n_prec), i32(m["edgesOnCell"].shape[1]), gravity, real(dt)))
        _launch("ocn_si_negate_e3sm", n_packed, (packed, i32(n_packed)))
        if not (si_parallel(configs) and _parallel_inverse(packed, n_prec)):
            _launch("ocn_si_dpptrf_e3sm", 1, (packed, i32(n_prec), info[:1]))
            _launch("ocn_si_dpptri_e3sm", 1, (packed, i32(n_prec), info[1:]))
        _launch("ocn_si_negate_e3sm", n_packed, (packed, i32(n_packed)))
    elif pre == "jacobi":
        prec = cp.zeros(owned + 1, dtype=real)
        _launch("ocn_si_prec_jacobi_e3sm", owned, (
            prec, m["bottomDepth"], m["dvEdge"], m["dcEdge"], m["areaCell"], m["nEdgesOnCell"], m["edgesOnCell"],
            m["edgeSignOnCell"], m["cellsOnEdge"], i32(owned), i32(m["edgesOnCell"].shape[1]), gravity, real(dt)))
    pools["_si"] = {"dt": float(dt), "algorithm": algorithm, "prec": prec, "packed": packed, "knuth": match, "n_prec": n_prec, "n_owned": owned,
                    "n_large": n_large, "dt_si": dt_si, "ismf": ismf, "alpha1": alpha1, "alpha2": alpha2,
                    "r1dts": r1dts, "r1dt": r1dt, "r1g": r1g, "tol_outer": tol_outer, "tol_inner": tol_inner,
                    "max_iter": int(mean_num_cells * 5), "area_mean": area_mean,
                    "cst": cp.zeros(32, dtype=real), "parallel": si_parallel(configs),
                    "part": cp.zeros(_SI_NPAIR * _SI_GRID, dtype=real)}


def _parallel_inverse(packed, n: int) -> bool:
    """Correct mode's packed inverse of the SPD matrix ``packed`` (order
    ``n``), in place: the right-looking Cholesky factor (n + 1 launches),
    then inv(U) by columns and inv(U)*inv(U)**T, each in parallel. False,
    with ``packed`` as it came, when a pivot is not positive (the caller then
    takes LAPACK's DPPTRF and DPPTRI, whose result on such a matrix E3SM
    carries on with)."""
    import cupy as cp
    i32 = np.int32
    saved = packed.copy()
    piv, info = cp.zeros(n + 1, dtype=packed.dtype), cp.zeros(1, dtype=i32)
    for k in range(1, n + 2):
        m = max(n - k, 0)
        threads = m * m + (n - k + 2)
        _launch_shape("ocn_si_pchol_step_e3sm", -(-threads // _BLOCK), _BLOCK, (packed, piv, i32(n), i32(k), info))
    if int(info.get()[0]) != 0:
        cp.copyto(packed, saved)
        return False
    x = cp.empty_like(packed)
    _launch("ocn_si_ptri_cols_e3sm", n, (x, packed, i32(n)))
    _launch("ocn_si_pinv_prod_e3sm", n * n, (packed, x, i32(n)))
    return True


def split_step(*, dt: float, n_btr_subcycles: int, pools: dict, configs: dict, checkpoint=None,
               first_step: bool | None = None) -> None:
    """``ocn_time_integrator_split`` ('split_explicit'),
    ``ocn_time_integrator_split_ab2`` ('split_explicit_ab2', E3SM's default)
    or ``ocn_time_integrator_si`` ('split_implicit') for one block, in place
    on the pools; :func:`split_init` prepares the state once before the first
    step (for 'split_implicit', its solver: required). ``first_step`` is whether this is the
    run's first step (E3SM's ``nowTimeStamp == initialTimeStamp``; required
    for 'split_explicit_ab2', so a multi-step driver cannot silently repeat
    the cold start): AB2's
    first step without ``config_do_restart`` is forward Euler with the
    configured iteration counts; every other AB2 step is one outer iteration
    of two baroclinic iterations on the old tendency and Coriolis term
    (``normalVelocityTendOld``, ``CoriolisTermOld``), and ends by recomputing
    the thickness from the mean of the new and current thicknesses.
    ``checkpoint(label)``, when given, is called where the dev trace dumps.
    With land ice or subglacial runoff on, the caller runs
    :func:`land_ice.pre_step` before each step, ahead of the eddies'.
    With tides on, it runs :func:`tides.pre_step` too, and holds the days from
    the run's start to the step's in ``diagnostics/daysSinceStartOfSim``.
    With GM or the submesoscale eddies on, the caller runs :func:`eddy.init`
    once and :func:`eddy.pre_step` before each step (as :func:`run_case`
    does): the step reads their bolus and mixed-layer eddy velocities.
    'RK4' is :func:`.rk4.rk4_step`, which has no subcycles
    (``n_btr_subcycles``, ``first_step`` and ``checkpoint`` are not read)."""
    import cupy as cp
    ck = checkpoint or (lambda label: None)
    m, st, tr = pools["mesh"], pools["state"], pools["tracers"]
    d, f, td = pools["diagnostics"], pools["forcing"], pools["tend"]
    tt, tsf, vm = pools["tracersTend"], pools["tracersSurfaceFlux"], pools["verticalMesh"]
    check_config(configs)
    surface.check_pools(pools=pools, configs=configs)
    cvmix.check_pools(pools=pools, configs=configs)
    land_ice.check_pools(pools=pools, configs=configs)
    frazil.check_pools(pools=pools, configs=configs)
    tides.check_ready(pools=pools, configs=configs)
    outside_columns.define(pools=pools, configs=configs)
    if integrator(configs) == "RK4":
        rk4.rk4_step(dt=dt, pools=pools, configs=configs, launch=_launch, surface_fields=_surface_fields)
        return
    if integrator(configs) == "split_explicit_ab2" and first_step is None:
        raise TypeError("split_step: 'split_explicit_ab2' needs first_step (is this the run's first step?)")
    si = integrator(configs) == "split_implicit"
    if si and "_si" not in pools:
        raise TypeError("split_step: 'split_implicit' needs split_init(dt=...) first (ocn_time_integration_si_init)")
    if si and float(dt) != pools["_si"]["dt"]:
        raise ValueError(f"split_step: dt {dt} is not the {pools['_si']['dt']} the split-implicit init formed its "
                         "solver for (dt_si, the preconditioner)")
    _refuse_ab2_ssh2_halos(m, configs)
    eddy.check_pools(mesh=m, diagnostics=d, configs=configs)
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
        names = ("layerThickness", "normalVelocity", "ssh", *(("layerThicknessLag",) if remap else ()))
        return {name: lv(st, name, level) for name in names}

    def tracers_at(level: int) -> dict:
        return {"activeTracers": lv(tr, "activeTracers", level), "index_temperature": tr["index_temperature"],
                "index_salinity": tr["index_salinity"]}

    def diag(level: int, full: bool = True) -> None:
        e3diag.diagnostic_solve(dt=dt, mesh=m, state=state_at(level), tracers=tracers_at(level), diagnostics=d,
                                forcing=f, vertical_mesh=vm, configs=configs, full=full)

    remap = vertical_remap.on(configs)
    zt = fft.active(configs)
    if zt:
        fft.check_pools(pools)
        fft_mesh = {**m, "maxLevelEdgeBot": m["maxLevelEdgeTop"]}  # E3SM's edge loop ends at maxLevelEdgeTop

    def vert_transport(normal_velocity, filtered: bool = True) -> None:
        # ocn_vert_transport_velocity_top on the current thickness and SSH; none on Lagrangian layers
        if remap:
            d["vertAleTransportTop"][...] = 0
            return
        vert_transport_v842.vert_transport_velocity_top(
            mesh=m, resting_thickness=vm["restingThickness"], old_layer_thickness=st["layerThickness"],
            layer_thickness_edge=d["layerThicknessEdgeFlux"], normal_velocity=normal_velocity,
            old_ssh=st["ssh"], dt=dt, vert_ale_transport_top=d["vertAleTransportTop"],
            configs=configs if filtered else {**configs, "config_use_freq_filtered_thickness": False,
                                                     "package:thicknessFilterActive": False},
            new_high_freq_thickness=st["highFreqThickness@2"] if zt and filtered else None)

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
    if zt:
        for name in fft.TWO_LEVEL:
            st[f"{name}@2"][:nc] = st[name][:nc]
    if si:  # the subcycle's SSH starts at the current
        st["sshSubcycle"][:nc] = st["ssh"][:nc]
        st["sshSubcycle@2"][:nc] = st["ssh"][:nc]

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
        # stage 1: the filtered thickness's tendencies and h^{hf}_{n+1}, the vertical transport, the momentum
        # tendency, the baroclinic iterations
        if zt:
            fft.tend(mesh=fft_mesh, normal_velocity=lv(st, "normalVelocity", level),
                     layer_thickness=lv(st, "layerThickness", level),
                     low_freq_divergence=lv(st, "lowFreqDivergence", level),
                     high_freq_thickness=lv(st, "highFreqThickness", level),
                     layer_thickness_edge=d["layerThicknessEdgeFlux"],
                     tend_low_freq_divergence=td["lowFreqDivergence"],
                     tend_high_freq_thickness=td["highFreqThickness"], configs=configs)
            fft.axpy(st["highFreqThickness@2"], st["highFreqThickness"], rdt, td["highFreqThickness"], mesh=m,
                     to_max_level=True)
        vert_transport(lv(st, "normalVelocity", level))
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
            # split_implicit's iteration is split_explicit's (its SSH gradient has no splitFact, 1 here), then
            # bcl_thickness is its bottomDepthEdge
            _launch("ocn_ss_bcl_e3sm", edges_owned, (
                st["normalBaroclinicVelocity@2"], d["barotropicForcing"], u_temp, st["normalBaroclinicVelocity"],
                td["normalVelocity"], st["normalVelocity@2"], st["ssh@2"], d["layerThicknessEdgeFlux"],
                m["dcEdge"], m["cellsOnEdge"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(edges_owned),
                i32(nl), split_fact, rdt, gravity))
            bcl_thickness.fill(0)
            if si:
                _launch("ocn_ab2_bottom_depth_edge_e3sm", edges_bcl_thick, (
                    bcl_thickness, d["layerThicknessEdgeFlux"], st["ssh@2"], m["cellsOnEdge"], m["minLevelEdgeBot"],
                    m["maxLevelEdgeTop"], i32(edges_bcl_thick), i32(nl)))
                continue
            _launch("ocn_ss_bcl_thickness_e3sm", edges_bcl_thick, (
                bcl_thickness, d["layerThicknessEdgeFlux"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"],
                i32(edges_bcl_thick), i32(nl)))
        ck("stage1")
        # stage 2: the barotropic velocity
        if si:
            _si_barotropic_stage(step=step, mesh=m, state=st, diagnostics=d, configs=configs,
                                 bottom_depth_edge=bcl_thickness, gravity=gravity, si=pools["_si"], tide_forcing=f)
            _transport_velocity(mesh=m, state=st, diagnostics=d, configs=configs,
                                n_edges=_halo(m["nEdgesArray"], n_halos - 1), upwind=False)
        else:
            _barotropic_stage(dt=dt, n_btr_subcycles=n_btr_subcycles, mesh=m, state=st, diagnostics=d, tend=td,
                              configs=configs, bcl_thickness=bcl_thickness, gravity=gravity, ab2=ab2,
                              tide_forcing=f)
        ck("stage2")
        # stage 3
        vert_transport(d["normalTransportVelocity"])
        tendency.tend_thick(mesh=m, diagnostics=d, forcing=f, tend=td["layerThickness"], configs=configs,
                            launch=_launch)
        ck("tendthick")
        tendency.tend_tracer(dt=dt, mesh=m, layer_thickness=st["layerThickness@2"], tracers=tracers_at(2),
                             tracers_tend=tt, tracers_surface_flux=tsf, diagnostics=d, forcing=f, configs=configs,
                             launch=_launch, forcing_pools=pools)
        ck("tendtracer")
        h_cur, h_new = st["layerThickness"], st["layerThickness@2"]
        tr_cur, tr_new = tr["activeTracers"], tr["activeTracers@2"]
        if step < n_ts:
            _launch("ocn_ss_mid_cells_e3sm", nc, (
                h_new, tr_new, h_cur, td["layerThickness"], tr_cur, tt["activeTracersTend"], m["minLevelCell"],
                m["maxLevelCell"], i32(nc), i32(nl), i32(nt), i32(tr["activeGRP_start"]), i32(tr["activeGRP_end"]),
                rdt))
            if zt:
                fft.split_mid(mesh=m, hhf_new=st["highFreqThickness@2"], lfd_new=st["lowFreqDivergence@2"],
                              hhf_cur=st["highFreqThickness"], lfd_cur=st["lowFreqDivergence"],
                              lfd_tend=td["lowFreqDivergence"], dt=rdt)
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
                vert_transport(d["normalTransportVelocity"], filtered=ab2_filter(configs))
                tendency.tend_thick(mesh=m, diagnostics=d, forcing=f, tend=td["layerThickness"], configs=configs,
                                    launch=_launch)
                _launch("ocn_ss_final_thickness_e3sm", nc, (
                    h_new, h_cur, td["layerThickness"], m["minLevelCell"], m["maxLevelCell"], i32(nc), i32(nl), rdt))
                ck("ab2thick")
            _launch("ocn_ss_final_tracers_e3sm", nc, (
                tr_new, tr_cur, tt["activeTracersTend"], h_cur, h_new, m["minLevelCell"], m["maxLevelCell"],
                i32(nc), i32(nl), i32(nt), i32(tr["index_salinity"]), rdt))
            if zt:
                fft.axpy(st["lowFreqDivergence@2"], st["lowFreqDivergence"], rdt, td["lowFreqDivergence"], mesh=m,
                         to_max_level=True)
            _launch("ocn_ss_final_velocity_e3sm", ne * nl, (
                st["normalVelocity@2"], st["normalBarotropicVelocity@2"], st["normalBaroclinicVelocity@2"],
                st["normalBaroclinicVelocity"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(ne), i32(nl)))
        ck("loopend")

    diag(2)
    ck("diagA")
    vmix.vmix_implicit(dt=dt, mesh=m, state=state_at(2), tracers=tracers_at(2), diagnostics=d, forcing=f,
                       configs=configs, launch=_launch, tracers_level1=tr["activeTracers"], tracers_surface_flux=tsf,
                       state_pool=st)
    ck("vmix")
    if remap:
        vertical_remap.remap_state(mesh=m, state=st, tracers=tr["activeTracers@2"], vertical_mesh=vm, diagnostics=d,
                                   configs=configs, launch=_launch)
        ck("remap")
    if configs.get("config_prescribe_velocity", False):
        st["normalVelocity@2"][:ne] = st["normalVelocity"][:ne]
    if configs.get("config_prescribe_thickness", False):
        st["layerThickness@2"][:nc] = st["layerThickness"][:nc]
    tides.direct_thickness(mesh=m, vertical_mesh=vm, forcing=f, layer_thickness=st["layerThickness@2"],
                           configs=configs)
    diag(2)
    ck("diagB")
    land_ice.effective_density(mesh=m, state=st, forcing=f, configs=configs)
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
    land_ice.coupler_means(state=st, diagnostics=d, forcing=f, n_cells=n_forcing, n_accumulated=n_acc,
                           configs=configs, launch=_launch)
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
                      configs: dict, bcl_thickness, gravity, tide_forcing: dict, ab2: bool = False) -> None:
    """Stage 2 of E3SM's ``ocn_time_integrator_split`` ('split_explicit') or
    ``ocn_time_integrator_split_ab2`` (``ab2``), in place. AB2's water column
    on an edge is its bottom depth (``bcl_thickness``) plus the subcycle's
    SSH (split_explicit's: the baroclinic thickness plus the SSH change), and
    it accumulates and averages the barotropic velocity and flux on every
    edge (split_explicit: the owned ones). With ``config_btr_solve_SSH2`` each
    subcycle ends with the SSH corrector (the velocity weighted by
    ``config_btr_gam3_velWt2``, the SSH by ``config_btr_gam2_SSHWt1``), and the
    thickness flux is accumulated there, on the halo counter's edges (those
    without a level included), in place of the predictor's."""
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
    ssh2, gam3 = bool(configs.get("config_btr_solve_SSH2", False)), real(configs["config_btr_gam3_velWt2"])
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

    def with_tides(ssh, level: str):
        return tides.subcycle_ssh(ssh, level, mesh=m, forcing=tide_forcing, configs=configs)

    def water_column(ssh) -> None:
        _launch("ocn_btr_wct_edge_e3sm", ne, (wct, vel_temp, ssh, bcl_thickness, m["cellsOnEdge"],
                                              m["maxLevelEdgeTop"], i32(ne), i32(flux_type)))

    def subcycle_ssh(n_cells: int) -> None:
        _launch("ocn_btr_ssh_e3sm", n_cells, (
            ssh_sub[new], tend["ssh"], ssh_sub[old], vel_temp, wct, m["nEdgesOnCell"], m["edgesOnCell"],
            m["edgeSignOnCell"], m["maxLevelEdgeTop"], m["dvEdge"], m["areaCell"], i32(n_cells), i32(me), rdt,
            i32(n_btr_subcycles)))

    def flux_sum(n_edges: int, wet: int) -> None:
        _launch("ocn_btr_flux_sum_e3sm", n_edges, (flux, vel_temp, wct, m["maxLevelEdgeTop"], i32(n_edges),
                                                   i32(wet)))

    def weighted_ssh() -> None:
        # the corrector's sshTemp, (1-gam2)*old + gam2*new (split_explicit: less the baroclinic SSH)
        _launch("ocn_btr_vel_temp_e3sm", nc, (delta, ssh_sub[old], ssh_sub[new], gam2, i32(nc)))
        if not ab2:
            _launch("ocn_btr_delta_ssh_e3sm", nc, (delta, delta, ssh_new, i32(nc)))

    old, new = 0, 1
    cell_counter = edge_counter = 0
    for _ in range(n_sub):
        if cell_counter < needed:
            cell_counter = nh - decrement
            edge_counter = nh + 1 - decrement
        if gam1 > real(1.0e-12):
            tidal = with_tides(ssh_sub[old], "Cur")
            velocity(u_sub[new], u_sub[old], u_sub[old], tidal, tidal, 0, edges_at(edge_counter))
        edge_counter -= 1
        n_cells, n_edges = cells_at(cell_counter), edges_at(edge_counter)
        _launch("ocn_btr_vel_temp_e3sm", ne, (vel_temp, u_sub[old], u_sub[new], gam1, i32(ne)))
        if not ab2:
            _launch("ocn_btr_delta_ssh_e3sm", nc, (delta, ssh_sub[old], ssh_new, i32(nc)))
        water_column(ssh_sub[old] if ab2 else delta)
        subcycle_ssh(n_cells)
        if not ssh2:
            flux_sum(n_edges, 1)
        cell_counter -= 1
        for _ in range(n_cor):
            n_copy = _halo(edges, min(edge_counter, nh)) + 1
            vel_temp[:n_copy] = u_sub[new][:n_copy]
            velocity(u_sub[new], u_sub[old], vel_temp, with_tides(ssh_sub[old], "Cur"), with_tides(ssh_sub[new], "New"),
                     1, edges_at(edge_counter))
            edge_counter -= 1
            cell_counter -= 1
        if ssh2:
            # the SSH corrector: the subcycle's SSH again from the corrected velocity, then the flux on
            # the water column of that SSH
            weighted_ssh()
            _launch("ocn_btr_vel_temp_e3sm", ne, (vel_temp, u_sub[old], u_sub[new], gam3, i32(ne)))
            water_column(delta)
            subcycle_ssh(cells_at(cell_counter))
            weighted_ssh()
            water_column(delta)
            flux_sum(edges_at(edge_counter), 0)
            edge_counter = nh + 1
        n_acc = ne if ab2 else _halo(edges, 0)
        _launch("ocn_btr_accumulate_e3sm", n_acc, (btr_new, u_sub[new], i32(n_acc)))
        old, new = new, old

    n_mean = ne if ab2 else _halo(edges, 0)
    _launch("ocn_btr_means_e3sm", n_mean, (flux, btr_new, i32(n_mean), i32(n_sub)))
    _transport_velocity(mesh=m, state=st, diagnostics=d, configs=configs, n_edges=_halo(edges, nh - 1),
                        upwind=flux_type == 3)


def _si_barotropic_stage(*, step: int, mesh: dict, state: dict, diagnostics: dict, configs: dict,
                         bottom_depth_edge, gravity, si: dict, tide_forcing: dict) -> None:
    """Stage 2 of E3SM's ``ocn_time_integrator_si`` (iteration ``step``), in
    place: per large iteration (from the second iteration on, the subcycle's
    SSH half-way back to the current and the barotropic velocity the
    subcycle's mean) the Coriolis term, the outer solve for the subcycle's SSH
    on the current SSH, the predicted barotropic velocity and its Coriolis
    term, the inner solve linearized about the outer solve's SSH, the
    corrected velocity, its mean and the barotropic thickness flux. In
    correct mode (:func:`si_parallel`) the solver's reductions are parallel
    block sums and its loop test runs on the device, read back every
    :data:`SI_CHECK_EVERY` iterations; exact mode keeps E3SM's serial sums
    and tests every iteration."""
    import cupy as cp
    m, st, d = mesh, state, diagnostics
    i32, real = np.int32, np.float64
    nc, ne, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertLevels"])
    me, me2 = int(m["edgesOnCell"].shape[1]), int(m["edgesOnEdge"].shape[1])
    edges = m["nEdgesArray"]
    nh = int(configs["config_num_halos"])
    if len(edges) < 3:
        raise ConfigurationRefusal(knob="config_num_halos", value=nh,
                                   reason="ocn_time_integrator_si reads nEdgesHalo(2)",
                                   declaration="config_num_halos >= 2")
    forcing, cor, flux = d["barotropicForcing"], d["barotropicCoriolisTerm"], d["barotropicThicknessFlux"]
    ssh_cur, ssh_new = st["ssh"], st["ssh@2"]
    sub_cur, sub_new = st["sshSubcycle"], st["sshSubcycle@2"]
    if step > 1 and tides.si_shifts(configs):  # the pointer the first iteration left (tides.si_shift)
        sub_new = tide_forcing["sshSubcycleCurWithTides"]
    btr_cur, btr_new = st["normalBarotropicVelocity"], st["normalBarotropicVelocity@2"]
    bsub_cur, bsub_new = st["normalBarotropicVelocitySubcycle"], st["normalBarotropicVelocitySubcycle@2"]
    bde = bottom_depth_edge
    n_prec, n_owned, cst = si["n_prec"], si["n_owned"], si["cst"]
    ismf, r1dts = real(si["ismf"]), real(si["r1dts"])
    jacobi = si["prec"] is not None
    v = {name[len("SIvec_"):]: d[name] for name in d if isinstance(name, str) and name.startswith("SIvec_")}
    cell_mesh = (m["nEdgesOnCell"], m["edgesOnCell"], m["edgeSignOnCell"], m["cellsOnEdge"], m["maxLevelEdgeTop"],
                 m["dcEdge"], m["dvEdge"], m["areaCell"])

    def precond(out, inp) -> None:
        if si["packed"] is not None:
            _launch("ocn_si_precond_ras_e3sm", n_prec, (out, inp, si["packed"], i32(n_prec)))
            return
        _launch("ocn_si_precond_e3sm", n_prec, (out, inp, si["prec"] if jacobi else inp, i32(n_prec),
                                                i32(jacobi)))

    def matvec(out, inp, ssh) -> None:
        _launch("ocn_si_matvec_e3sm", n_prec, (out, inp, ssh, bde, *cell_mesh, i32(n_prec), i32(me), ismf, r1dts))

    parallel = si["parallel"]
    grid = max(1, min(_SI_GRID, -(-n_owned // _SI_TPB)))
    n_pairs = 0

    def reduce(*pairs) -> None:
        nonlocal n_pairs
        if parallel:  # pass 1 here, pass 2 in scalars()
            n_pairs = len(pairs)
            flat = [x for pair in pairs for x in pair]
            flat += flat[:2] * (_SI_NPAIR - len(pairs))
            _launch_shape("ocn_si_dot_par_e3sm", grid, _SI_TPB, (si["part"], *flat, i32(n_pairs), i32(n_owned)))
            return
        for i, (a, b) in enumerate(pairs):
            _launch("ocn_si_dot_e3sm", 1, (cst[_SI_G + i:], a, b, i32(n_owned), i32(si["knuth"])))

    def scalars(kind: int, tolerance: float = 0.0) -> None:
        if parallel and kind != 4:
            _launch_shape("ocn_si_fold_scalars_e3sm", 1, _SI_TPB, (
                cst, si["part"], i32(n_pairs), i32(grid), i32(kind), real(tolerance), i32(kind >= 2)))
            return
        _launch("ocn_si_scalars_e3sm", 1, (cst, i32(kind), real(tolerance)))

    def coriolis(a, b, n_edges: int, half: int) -> None:
        _launch("ocn_si_coriolis_e3sm", n_edges, (cor, a, b, m["nEdgesOnEdge"], m["edgesOnEdge"], m["weightsOnEdge"],
                                                  m["fEdge"], i32(n_edges), i32(me2), i32(half)))

    def velocity(a, b, n_edges: int, temp: int) -> None:
        _launch("ocn_si_btr_update_e3sm", n_edges, (
            bsub_new, btr_new, btr_cur, cor, forcing, a, b, m["edgeMask"], m["cellsOnEdge"], m["dcEdge"],
            i32(n_edges), i32(nl), real(si["dt_si"]), gravity, i32(temp)))

    def residual(lag, lagged: int) -> None:
        _launch("ocn_si_residual_e3sm", n_prec, (
            v["r0"], v["r00"], v["s0"], v["z0"], sub_cur, lag, btr_cur, cor, forcing, bde, m["nEdgesOnCell"],
            m["edgesOnCell"], m["edgeSignOnCell"], m["cellsOnEdge"], m["maxLevelEdgeTop"], m["dcEdge"], m["dvEdge"],
            m["areaCell"], i32(n_prec), i32(me), i32(lagged), ismf, real(si["alpha1"]), real(si["alpha2"]), gravity,
            r1dts, real(si["r1dt"]), real(si["r1g"])))

    def start(ssh) -> None:
        precond(v["rh0"], v["r0"])
        matvec(v["w0"], v["rh0"], ssh)
        if si["algorithm"] == "sbicg":
            precond(v["wh0"], v["w0"])
            matvec(v["t0"], v["wh0"], ssh)
            reduce((v["r00"], v["r0"]), (v["r00"], v["w0"]))
            scalars(0)
        else:
            reduce((v["r0"], v["rh0"]), (v["w0"], v["rh0"]))
            scalars(1)

    def iteration(solved, ssh) -> None:
        # one solver iteration; on the parallel route its head, scalar
        # kernel and tail do nothing once the device's loop test fails (the
        # preconditioner and matvec then rewrite the words they hold)
        gated = i32(parallel)
        if si["algorithm"] == "scg":
            _launch("ocn_si_scg_update_e3sm", n_prec, (
                v["z1"], v["s1"], solved, v["r1"], v["rh0"], v["z0"], v["w0"], v["s0"], v["r0"], cst,
                i32(n_prec), gated))
            precond(v["rh1"], v["r1"])
            matvec(v["w1"], v["rh1"], ssh)
            reduce((v["r1"], v["rh1"]), (v["w1"], v["rh1"]), (v["r1"], v["r1"]))
            scalars(2)
            _launch("ocn_si_scg_shift_e3sm", n_prec, (
                v["r0"], v["s0"], v["w0"], v["z0"], v["rh0"], v["r1"], v["s1"], v["w1"], v["z1"], v["rh1"], cst,
                i32(n_prec), gated))
        else:
            _launch("ocn_si_sbicg_update1_e3sm", n_prec, (
                v["ph1"], v["s1"], v["sh1"], v["z1"], v["q0"], v["qh0"], v["y0"], v["rh0"], v["ph0"], v["sh0"],
                v["w0"], v["s0"], v["z0"], v["wh0"], v["zh0"], v["t0"], v["v0"], v["r0"], cst, i32(n_prec), gated))
            precond(v["zh1"], v["z1"])
            matvec(v["v0"], v["zh1"], ssh)
            r00, q0, y0 = v["r00"], v["q0"], v["y0"]
            reduce((r00, v["s1"]), (r00, v["z1"]), (q0, y0), (y0, y0), (r00, q0), (r00, y0), (r00, v["t0"]),
                   (r00, v["v0"]), (q0, q0))
            scalars(3)
            _launch("ocn_si_sbicg_update2_e3sm", n_prec, (
                solved, v["r0"], v["rh0"], v["w0"], v["s0"], v["z0"], v["sh0"], v["ph0"], v["zh0"], v["ph1"],
                v["qh0"], q0, y0, v["wh0"], v["zh1"], v["t0"], v["v0"], v["s1"], v["z1"], v["sh1"], cst,
                i32(n_prec), gated))
            precond(v["wh0"], v["w0"])
            matvec(v["t0"], v["wh0"], ssh)

    def too_many(it: int) -> RuntimeError:  # E3SM stops (MPAS_LOG_CRIT)
        return RuntimeError(f"split-implicit {si['algorithm']}: {it} iterations exceed E3SM's maximum "
                            f"{si['max_iter']} (int(mean_num_cells*5))")

    def solve(solved, ssh, tolerance: float) -> None:
        scalars(4, tolerance)
        if parallel:  # SI_CHECK_EVERY iterations per host read; the device counts the ones that ran
            while True:
                for _ in range(SI_CHECK_EVERY):
                    iteration(solved, ssh)
                held = cp.asnumpy(cst[:_SI_ITER + 1])
                resid, it = float(held[_SI_RESID]), float(held[_SI_ITER])
                if it > si["max_iter"]:
                    raise too_many(int(it))
                if not _sqrt(resid) > tolerance:
                    return
        resid = float(cst[_SI_RESID].get())
        it = 0
        while _sqrt(resid) > tolerance:
            it += 1
            iteration(solved, ssh)
            resid = float(cst[_SI_RESID].get())
            if it > si["max_iter"]:
                raise too_many(it)

    if configs.get("config_filter_btr_mode", False):
        forcing[:_halo(edges, nh)] = 0
    for large in range(1, si["n_large"] + 1):
        # stage 2.1 (E3SM's test is splitImplicitStep == 2, not >= 2: a third iteration does not halve)
        if step == 2 or large > 1:
            _launch("ocn_si_halve_ssh_e3sm", nc, (sub_new, sub_cur, ssh_cur, i32(nc)))
            btr_cur[:ne] = bsub_cur[:ne]
        coriolis(btr_cur, btr_cur, ne, 0)
        # the tidal potential: E3SM's shifted SSH, or its gradient in the forcing
        sub_new = tides.si_shift(sub_cur=sub_cur, sub_new=sub_new, mesh=m, forcing=tide_forcing, configs=configs)
        forcing = tides.si_forcing(d["barotropicForcing"], ssh=sub_cur, mesh=m, forcing=tide_forcing, configs=configs,
                                   gravity=gravity)
        # stages 2.2 and 2.3: the outer solve on the subcycle's current SSH
        residual(sub_cur, 0)
        start(sub_cur)
        solve(sub_new, sub_cur, si["tol_outer"])
        # stage 2.4
        ssh_new[:nc] = sub_new[:nc]
        velocity(ssh_new, sub_cur, _halo(edges, nh), 1)
        coriolis(bsub_new, btr_cur, _halo(edges, 2), 1)
        velocity(ssh_new, sub_cur, _halo(edges, 2), 0)
        coriolis(bsub_new, btr_cur, _halo(edges, 0), 1)
        # stages 2.5 and 2.6: the inner solve linearized about the outer solve's SSH
        residual(ssh_new, 1)
        start(ssh_new)
        solve(sub_new, ssh_new, si["tol_inner"])
        # stage 2.7
        velocity(sub_new, sub_cur, _halo(edges, 2), 1)
        coriolis(bsub_new, btr_cur, _halo(edges, 1), 1)
        velocity(sub_new, sub_cur, _halo(edges, 0), 0)
        _launch("ocn_si_btr_final_e3sm", _halo(edges, 0), (
            bsub_cur, flux, bsub_new, btr_cur, sub_cur, sub_new, bde, m["cellsOnEdge"], m["maxLevelEdgeTop"],
            i32(_halo(edges, 0))))
        btr_new[:ne] = bsub_cur[:ne]


#: ocn_si_scalars_e3sm's cst slots (split_step.cu's SI_RESID, SI_G, SI_ITER)
_SI_RESID, _SI_G, _SI_ITER = 9, 10, 21
#: the most sums one reduction takes (split_step.cu's SI_NPAIR)
_SI_NPAIR = 9


def _sqrt(x: float) -> float:
    """Fortran's dsqrt: NaN below zero (the solver's loop then ends)."""
    import math
    return math.sqrt(x) if x >= 0.0 else float("nan")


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
    dev = stream.on_device(oracle.fields(case), case)
    tendency.check_mesh(dev["mesh"])
    split_init(pools=dev, configs=configs, dt=case["dt"])  # the driver's ocn_time_integration_*_init
    st, tr = dev["state"], dev["tracers"]
    e3diag.diagnostic_solve(dt=case["dt"], mesh=dev["mesh"],
                            state={n: st[n] for n in ("layerThickness", "normalVelocity", "ssh", "layerThicknessLag")},
                            tracers={n: tr[n] for n in ("activeTracers", "index_temperature", "index_salinity")},
                            diagnostics=dev["diagnostics"], forcing=dev["forcing"], vertical_mesh=dev["verticalMesh"],
                            configs=configs)
    tides.wave_drag_init(pools=dev, configs=configs)
    vmix.gotm_cold_start(mesh=dev["mesh"], state=st, configs=configs)
    # ocn_forward_mode_run before ocn_timestep (the driver's GM_init ran at its init)
    frazil.pre_step(dt=case["dt"], mesh=dev["mesh"], state=st, tracers=tr, diagnostics=dev["diagnostics"],
                    forcing=dev["forcing"], configs=configs)
    land_ice.pre_step(dt=case["dt"], mesh=dev["mesh"], state=st, diagnostics=dev["diagnostics"],
                      forcing=dev["forcing"], configs=configs)
    tides.pre_step(mesh=dev["mesh"], state=st, diagnostics=dev["diagnostics"], forcing=dev["forcing"], configs=configs)
    eddy.init(mesh=dev["mesh"], diagnostics=dev["diagnostics"], configs=configs)
    eddy.pre_step(mesh=dev["mesh"], state={n: st[n] for n in ("layerThickness", "normalVelocity", "ssh")},
                  diagnostics=dev["diagnostics"], configs=configs,
                  tracers={n: tr[n] for n in ("activeTracers", "index_temperature", "index_salinity")},
                  forcing=dev["forcing"])
    split_step(dt=case["dt"], n_btr_subcycles=int(configs["nBtrSubcycles"]), pools=dev, configs=configs,
               first_step=True)  # the driver runs the initial step
    return {f"{pool}/{name}": cp.asnumpy(dev[pool][name]) for pool, name, kind, _ in oracle.fields(case)
            if kind in (stream.REAL, stream.INT) and dev[pool][name] is not None}
