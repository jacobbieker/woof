"""E3SM v3.2.0 MPAS-Ocean's mesoscale and submesoscale eddy parameterizations (plan E2a).

What ``ocn_forward_mode_run`` computes before each ``ocn_timestep``
(mpas_ocn_forward_mode.F:729-744), in :func:`pre_step`:

* the mixed layer depth (``ocn_eddy_compute_mixed_layer_depth``: ``indMLD``,
  ``dThreshMLD``), every step whatever the options: the potential density's
  departure from a reference interpolated in pressure
  (``config_eddyMLD_use_old``) or at a fixed depth;
* the buoyancy gradient (``gradDensityEddy``) with GM or the submesoscale
  eddies;
* the submesoscale (Fox-Kemper et al. 2011) mixed-layer eddy velocity
  (``normalMLEvelocity``, ``config_submesoscale_enable``);
* the GM bolus velocity (``ocn_GM_compute_Bolus_velocity``): the closures
  ``config_GM_closure`` = 'constant', 'N2_dependent', 'Visbeck' and
  'EdenGreatbatch' (the baroclinic phase speed with
  ``config_GM_minBclModeSpeed_method``), the horizontal tapers 'none',
  'ramp' and 'RossbyRadius' (``config_GMRedi_Rossby_ramp_*``), the Redi
  kappa the GM closure sets ('equalGM', or 'constant' under the Rossby
  taper), and the streamfunction's tridiagonal solve.

:func:`init` is ``ocn_GM_init`` (``betaEdge``, the closure's starting
``gmBolusKappa``, ``gmHorizontalTaper``). In the step the bolus and
mixed-layer eddy velocities join the transport velocity (split_step.cu's
``ocn_btr_transport_e3sm``), :func:`vertical_velocities` is
``ocn_diagnostic_solve_GMvel`` / ``_MLEvel``, and :func:`reconstruct` is
``ocn_reconstruct_eddy_vectors`` at the step's end.

The kernels are eddy.cu, appended to split_step.cu's module. ``betaEdge``
calls glibc's binary64 cos: exact mode needs the opt-in glibc 2.39 trig
(``WOOF_GLIBC239_LIBM64=1``); correct mode takes the correctly rounded cos.

Correction ``woof_e3sm_eddy_mld_reference`` (the fixed-depth mixed layer
depth): E3SM's loop keeps the previous column's reference level and density
when a column is shallower than ``config_eddyMLD_reference_depth`` ('carry',
exact mode; the first such column reads an uninitialised value and is
refused); 'column' (correct mode) gives that column no reference, so its
mixed layer is the whole column.

With Redi on, :func:`init` runs ``ocn_tracer_hmix_Redi_init`` first (as
``ocn_forward_mode_init`` does) and :func:`bolus_velocity` the Redi slopes
and k33 (:mod:`.redi`) between its resets and GM.
"""
from __future__ import annotations

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ice import rkind

from . import constants, land_ice, redi

MLD_REFERENCE_KEY = "woof_e3sm_eddy_mld_reference"
MLD_REFERENCE_VALUES = ("carry", "column")
#: config_GM_closure -> the closure's switches (ocn_GM_init): lat_variable_c2
#: (1), kappa_lat_depth_variable (2), Visbeck (4), Eden-Greatbatch (8)
GM_CLOSURES = {"constant": 0, "N2_dependent": 1 | 2, "Visbeck": 1 | 4, "visbeck": 1 | 4,
               "EdenGreatbatch": 1 | 8, "edenGreatbatch": 1 | 8}
GM_TAPERS = ("none", "ramp", "RossbyRadius")
MIN_BCL_SPEED_METHODS = ("constant", "computed")


def _text(configs: dict, knob: str, default: str) -> str:
    return str(configs.get(knob, default)).strip()


def gm_on(configs: dict) -> bool:
    return bool(configs.get("config_use_GM", False))


def submeso_on(configs: dict) -> bool:
    return bool(configs.get("config_submesoscale_enable", False))


#: the eddy diagnostics the step's kernels dereference, by switch (Registry
#: packages gm, submeso, gm;submeso): (name, extra levels or None for a
#: single level, on edges); a missing pool would reach a kernel as a null
#: pointer
_POOLS = {
    "any": (("normalGMBolusVelocity", 0, 1),),
    "gm": (("vertGMBolusVelocityTop", 1, 0), ("gmStreamFuncTopOfEdge", 1, 1), ("GMBolusVelocityZonal", 0, 0),
           ("GMBolusVelocityMeridional", 0, 0), ("gmBolusKappa", None, 1), ("gmHorizontalTaper", None, 1),
           ("gmKappaScaling", 1, 1), ("cGMphaseSpeed", None, 1)),
    "bolus": (("k33", 1, 0), ("RediKappaSfcTaper", 1, 0)),
    "redi": (("RediKappa", None, 1), ("RediHorizontalTaper", None, 1)),
    "submeso": (("normalMLEvelocity", 0, 1), ("vertMLEBolusVelocityTop", 1, 0)),
    "either": (("gradDensityEddy", 0, 1), ("eddyVelocityX", 0, 0), ("eddyVelocityY", 0, 0),
               ("eddyVelocityZ", 0, 0), ("mleVelocityZonal", 0, 0), ("mleVelocityMeridional", 0, 0)),
}
_KNOBS = {"any": "config_use_GM", "gm": "config_use_GM", "bolus": "config_use_GM", "redi": "config_use_Redi",
          "submeso": "config_submesoscale_enable", "either": "config_use_GM"}


def check_pools(*, mesh: dict, diagnostics: dict, configs: dict) -> None:
    """Refuse a missing or short GM / Redi / submesoscale diagnostic pool."""
    gm, sub, redi_on = gm_on(configs), submeso_on(configs), bool(configs.get("config_use_Redi", False))
    on = {"any": gm or sub or redi_on, "gm": gm, "bolus": gm or redi_on, "redi": redi_on, "submeso": sub,
          "either": gm or sub}
    nl = int(mesh["nVertLevels"])
    counts = (int(mesh["nCells"]), int(mesh["nEdges"]))
    for package, fields in _POOLS.items():
        if not on[package]:
            continue
        for name, extra, edges in fields:
            a = diagnostics.get(name)
            need = (1 if extra is None else nl + extra) * counts[edges]
            size = 0 if a is None else int(getattr(a, "size", 0))
            if a is None or size < need:
                have = "missing" if a is None else f"{size} elements"
                raise ConfigurationRefusal(
                    knob=_KNOBS[package] if package != "any" or gm else
                    ("config_submesoscale_enable" if sub else "config_use_Redi"), value=True, reason=f"diagnostics pool {name!r} is {have}, needs {need}",
                    declaration=f"diagnostics[{name!r}] allocated as its Registry field")


def mld_reference(configs: dict) -> str:
    value = str(quirk_corrections.option(configs, MLD_REFERENCE_KEY)).strip()
    if value not in MLD_REFERENCE_VALUES:
        raise ConfigurationRefusal(knob=MLD_REFERENCE_KEY, value=value, reason="not an option",
                                   declaration=f"{MLD_REFERENCE_KEY} = 'carry' | 'column'")
    return value


def check_config(configs: dict) -> None:
    """Refuse, by name, an eddy option ``ocn_GM_init`` stops on or the lane
    cannot reproduce."""
    mld_reference(configs)
    redi.check_config(configs)
    if not (gm_on(configs) or configs.get("config_use_Redi", False)):
        return
    closure = _text(configs, "config_GM_closure", "EdenGreatbatch")
    if closure not in GM_CLOSURES:
        raise ConfigurationRefusal(knob="config_GM_closure", value=closure, reason="not an E3SM v3.2.0 GM closure",
                                   declaration="config_GM_closure = 'constant' | 'N2_dependent' | 'Visbeck' | "
                                   "'EdenGreatbatch'")
    taper = _text(configs, "config_GM_horizontal_taper", "ramp")
    if taper not in GM_TAPERS:
        raise ConfigurationRefusal(knob="config_GM_horizontal_taper", value=taper,
                                   reason="not an E3SM v3.2.0 GM taper",
                                   declaration="config_GM_horizontal_taper = 'none' | 'ramp' | 'RossbyRadius'")
    method = _text(configs, "config_GM_minBclModeSpeed_method", "constant")
    if method not in MIN_BCL_SPEED_METHODS:
        raise ConfigurationRefusal(knob="config_GM_minBclModeSpeed_method", value=method,
                                   reason="ocn_GM_init stops on it",
                                   declaration="config_GM_minBclModeSpeed_method = 'constant' | 'computed'")
    if not rkind.trig64() and not quirk_corrections.all_on(configs):
        raise ConfigurationRefusal(knob="config_use_GM" if gm_on(configs) else "config_use_Redi", value=True,
                                   reason=rkind.trig_refusal("ocn_GM_init's betaEdge calls glibc's double cos"),
                                   declaration="config_physics_mode = 'correct' (the correctly rounded cos), "
                                   "or WOOF_GLIBC239_LIBM64=1 for word-exact parity")


def _counts(mesh: dict, name: str) -> list[int]:
    return [int(x) for x in mesh[name]]


def init(*, mesh: dict, diagnostics: dict, configs: dict) -> None:
    """``ocn_GM_init`` (with GM or Redi on): ``betaEdge``, the closure's
    starting ``gmBolusKappa`` and ``gmHorizontalTaper`` on edges 1..nEdges."""
    from .split_step import _launch
    if not (gm_on(configs) or configs.get("config_use_Redi", False)):
        return
    check_config(configs)
    redi.init(mesh=mesh, diagnostics=diagnostics, configs=configs, launch=_launch)
    m, d = mesh, diagnostics
    real = np.float64
    ne = int(m["nEdges"])
    if "mesh:sphere_radius" not in configs:
        raise ConfigurationRefusal(knob="mesh:sphere_radius", value=None,
                                   reason="ocn_GM_init's betaEdge divides by the sphere radius",
                                   declaration="mesh:sphere_radius = <the mesh's radius, m>")
    closure = _text(configs, "config_GM_closure", "EdenGreatbatch")
    kappa = configs["config_GM_constant_kappa"] if closure == "constant" \
        else configs["config_GM_spatially_variable_max_kappa"]
    ramp = _text(configs, "config_GM_horizontal_taper", "ramp") == "ramp"
    _launch("ocn_gm_init_e3sm", ne, (
        d["betaEdge"], d["gmBolusKappa"], d["gmHorizontalTaper"], m["latEdge"], m["dcEdge"], np.int32(ne),
        real(constants.framework_constants(configs)["omega"]), real(configs["mesh:sphere_radius"]), real(kappa),
        np.int32(ramp), real(configs["config_GM_horizontal_ramp_min"]),
        real(configs["config_GM_horizontal_ramp_max"])))


def mixed_layer_depth(*, mesh: dict, layer_thickness, diagnostics: dict, configs: dict,
                      forcing: dict | None = None) -> None:
    """``ocn_eddy_compute_mixed_layer_depth`` on cells 1..nCellsAll. Under
    land ice (``forcing``'s ``landIcePressure``) ``config_eddyMLD_use_old``
    takes the ice's pressure and draft out."""
    import cupy as cp

    from .split_step import _launch
    m, d = mesh, diagnostics
    i32, real = np.int32, np.float64
    nc, nl = _counts(m, "nCellsArray")[-1], int(m["nVertLevels"])
    threshold = real(configs["config_eddyMLD_dens_threshold"])
    if configs.get("config_eddyMLD_use_old", True):
        ice = land_ice.pressure_on(configs)
        if ice and forcing is None:
            raise TypeError("eddy.pre_step: the mixed layer under land ice needs forcing (landIcePressure)")
        _launch("ocn_eddy_mld_old_e3sm", nc, (
            d["dThreshMLD"], d["indMLD"], d["pressure"], d["potentialDensity"], d["zMid"], m["maxLevelCell"],
            i32(nc), i32(nl), real(configs["config_eddyMLD_reference_pressure"]), threshold,
            forcing["landIcePressure"] if ice else d["dThreshMLD"], d["landIceDraftForSsh"] if ice else d["dThreshMLD"],
            i32(ice)))
        return
    found = cp.zeros(nc, dtype=np.int32)
    level = cp.zeros(nc, dtype=np.int32)
    density = cp.zeros(nc, dtype=real)
    flag = cp.zeros(nc, dtype=np.int32)
    _launch("ocn_eddy_mld_fixed_ref_e3sm", nc, (
        found, level, density, layer_thickness, d["potentialDensity"], m["maxLevelCell"], i32(nc), i32(nl),
        real(configs["config_eddyMLD_reference_depth"])))
    carry = mld_reference(configs) == "carry"
    _launch("ocn_eddy_mld_fixed_e3sm", nc, (
        d["dThreshMLD"], d["indMLD"], flag, found, level, density, layer_thickness, d["potentialDensity"],
        m["maxLevelCell"], i32(nc), i32(nl), threshold, i32(carry)))
    if carry and int(cp.count_nonzero(flag)):
        raise ConfigurationRefusal(
            knob=MLD_REFERENCE_KEY, value="carry",
            reason="a column shallower than config_eddyMLD_reference_depth comes before any deeper one: E3SM's "
            "fixed-depth mixed layer depth reads its uninitialised reference there",
            declaration=f"{MLD_REFERENCE_KEY} = 'column' (correct mode)")


def buoyancy_gradient(*, mesh: dict, diagnostics: dict) -> None:
    """``ocn_eddy_compute_buoyancy_gradient``: ``gradDensityEddy`` on edges
    1..nEdgesHalo(2)."""
    import cupy as cp

    from .split_step import _launch
    m, d = mesh, diagnostics
    i32 = np.int32
    nl = int(m["nVertLevels"])
    cells = _counts(m, "nCellsArray")[-1]
    edges = _counts(m, "nEdgesArray")[2]
    ddz = cp.zeros((int(m["nCells"]) + 1) * nl, dtype=np.float64)
    _launch("ocn_eddy_ddz_cell_e3sm", cells, (
        ddz, d["displacedDensity"], d["density"], d["zMid"], m["minLevelCell"], m["maxLevelCell"], i32(cells),
        i32(nl)))
    _launch("ocn_eddy_buoyancy_gradient_e3sm", edges, (
        d["gradDensityEddy"], ddz, d["density"], d["zMid"], d["layerThicknessEdgeMean"], m["cellsOnEdge"],
        m["dcEdge"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(edges), i32(nl)))


def submesoscale_velocity(*, mesh: dict, diagnostics: dict, configs: dict) -> None:
    """``ocn_submesoscale_compute_velocity``: ``normalMLEvelocity`` on edges
    1..nEdgesHalo(2)."""
    import cupy as cp

    from .split_step import _launch
    m, d = mesh, diagnostics
    real = np.float64
    nl = int(m["nVertLevels"])
    edges = _counts(m, "nEdgesArray")[2]
    work = cp.zeros(edges * (nl + 1), dtype=real)
    _launch("ocn_submeso_velocity_e3sm", edges, (
        d["normalMLEvelocity"], work, d["BruntVaisalaFreqTop"], d["layerThicknessEdgeMean"], d["gradDensityEddy"],
        d["dThreshMLD"], d["indMLD"], m["cellsOnEdge"], m["minLevelCell"], m["minLevelEdgeTop"],
        m["minLevelEdgeBot"], m["maxLevelEdgeTop"], m["fEdge"], m["dcEdge"], np.int32(edges), np.int32(nl),
        real(constants.framework_constants(configs)["gravity"]), real(constants.OCEAN["rho_sw"]),
        real(configs["config_submesoscale_tau"]), real(configs["config_submesoscale_Ce"]),
        real(configs["config_submesoscale_Lfmin"]), real(configs["config_submesoscale_ds_max"])))


def bolus_velocity(*, mesh: dict, state: dict, diagnostics: dict, configs: dict, tracers: dict | None = None) -> None:
    """``ocn_GM_compute_Bolus_velocity`` (time level 1): the resets, Redi's
    slopes and k33 (with Redi on), then GM's closures, tapers and bolus
    velocity on edges 1..nEdgesHalo(2). ``state`` holds ``layerThickness``
    and ``normalVelocity`` (and ``ssh`` with Redi); ``tracers`` (with Redi)
    ``activeTracers`` and the temperature and salinity indices."""
    import cupy as cp

    from .split_step import _launch
    m, d = mesh, diagnostics
    i32, real = np.int32, np.float64
    nl = int(m["nVertLevels"])
    cells_all, edges_all = _counts(m, "nCellsArray")[-1], _counts(m, "nEdgesArray")[-1]
    disable_k33 = bool(configs.get("config_disable_redi_k33"))
    _launch("ocn_gm_reset_edges_e3sm", edges_all * nl, (d["normalGMBolusVelocity"], i32(edges_all), i32(nl)))
    _launch("ocn_gm_reset_cells_e3sm", cells_all + 1, (
        d["k33"], d["RediKappaSfcTaper"], i32(cells_all), i32(nl), i32(disable_k33 and not redi.on(configs))))
    if redi.on(configs):
        if tracers is None:
            raise ValueError("Redi's slopes need time level 1's activeTracers")
        redi.slopes(mesh=m, state=state, tracers=tracers, diagnostics=d, configs=configs, launch=_launch)
        if disable_k33:
            d["k33"][:cells_all] = 0
    if not gm_on(configs):
        return
    edges = _counts(m, "nEdgesArray")[2]
    closure = GM_CLOSURES[_text(configs, "config_GM_closure", "EdenGreatbatch")]
    rossby = (int(_text(configs, "config_GM_horizontal_taper", "ramp") == "RossbyRadius")
              | 2 * int(_text(configs, "config_Redi_horizontal_taper", "ramp") == "RossbyRadius"))
    redi_closure = _text(configs, "config_Redi_closure", "constant")
    redi_mode = 1 if redi_closure == "equalGM" else (2 if redi_closure == "constant" and rossby & 2 else 0)
    computed = _text(configs, "config_GM_minBclModeSpeed_method", "constant") == "computed"
    constant_speed = real(configs["config_GM_constant_bclModeSpeed"])
    work = cp.zeros(edges * 4 * nl, dtype=real)
    c = {k: real(configs[k]) for k in (
        "config_GM_spatially_variable_min_kappa", "config_GM_spatially_variable_max_kappa",
        "config_GM_spatially_variable_baroclinic_mode", "config_GM_Visbeck_alpha", "config_GM_Visbeck_max_depth",
        "config_GM_EG_riMin", "config_GM_EG_kappa_factor", "config_GM_EG_Rossby_factor",
        "config_GM_EG_Rhines_factor", "config_GMRedi_Rossby_ramp_min", "config_GMRedi_Rossby_ramp_max",
        "config_Redi_constant_kappa")}
    _launch("ocn_gm_bolus_e3sm", edges, (
        d["normalGMBolusVelocity"], d["gmStreamFuncTopOfEdge"], d["gmKappaScaling"], d["cGMphaseSpeed"],
        d["gmBolusKappa"], d["gmHorizontalTaper"], d["RediHorizontalTaper"], d["RediKappa"], d["RossbyRadius"],
        work, state["layerThickness"], state["normalVelocity"], d["tangentialVelocity"], d["BruntVaisalaFreqTop"],
        d["RiTopOfCell"], d["layerThicknessEdgeMean"], d["gradDensityEddy"], d["betaEdge"], m["fEdge"],
        m["dcEdge"], m["cellsOnEdge"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(edges), i32(nl),
        i32(closure), i32(rossby), i32(redi_mode), real(constants.framework_constants(configs)["gravity"]),
        real(constants.OCEAN["rho_sw"]), real(constants.OCEAN["pi"]),
        c["config_GM_spatially_variable_min_kappa"], c["config_GM_spatially_variable_max_kappa"],
        c["config_GM_spatially_variable_baroclinic_mode"],
        real(0.0) if computed else constant_speed, real(1.0) if computed else real(0.0), constant_speed,
        c["config_GM_Visbeck_alpha"], c["config_GM_Visbeck_max_depth"], c["config_GM_EG_riMin"],
        c["config_GM_EG_kappa_factor"], c["config_GM_EG_Rossby_factor"], c["config_GM_EG_Rhines_factor"],
        c["config_GMRedi_Rossby_ramp_min"], c["config_GMRedi_Rossby_ramp_max"], c["config_Redi_constant_kappa"]))


def pre_step(*, mesh: dict, state: dict, diagnostics: dict, configs: dict, tracers: dict | None = None,
             forcing: dict | None = None) -> None:
    """What ``ocn_forward_mode_run`` computes before ``ocn_timestep``
    (time level 1's ``layerThickness``, ``normalVelocity`` and ``ssh`` in
    ``state``, its ``activeTracers`` and their indices in ``tracers``; the
    diagnostics of that state; ``forcing`` with land ice only)."""
    check_config(configs)
    check_pools(mesh=mesh, diagnostics=diagnostics, configs=configs)
    mixed_layer_depth(mesh=mesh, layer_thickness=state["layerThickness"], diagnostics=diagnostics, configs=configs,
                      forcing=forcing)
    if gm_on(configs) or submeso_on(configs):
        buoyancy_gradient(mesh=mesh, diagnostics=diagnostics)
    if submeso_on(configs):
        submesoscale_velocity(mesh=mesh, diagnostics=diagnostics, configs=configs)
    if gm_on(configs) or configs.get("config_use_Redi", False):
        bolus_velocity(mesh=mesh, state=state, diagnostics=diagnostics, configs=configs, tracers=tracers)


def vertical_velocities(*, mesh: dict, diagnostics: dict, configs: dict, launch) -> None:
    """``ocn_diagnostic_solve_GMvel`` and ``_MLEvel``: ``vertGMBolusVelocityTop``
    and ``vertMLEBolusVelocityTop`` on cells 1..nCellsOwned; ``launch`` is
    the split step's kernel launcher."""
    import cupy as cp
    m, d = mesh, diagnostics
    nl = int(m["nVertLevels"])
    owned = int(m["nCellsArray"][0])
    me = int(m["edgesOnCell"].shape[1])
    for on, normal, vertical in ((gm_on(configs), "normalGMBolusVelocity", "vertGMBolusVelocityTop"),
                                 (submeso_on(configs), "normalMLEvelocity", "vertMLEBolusVelocityTop")):
        if not on or not owned:
            continue
        div = cp.zeros(owned * nl, dtype=np.float64)
        launch("ocn_eddy_vert_velocity_e3sm", owned, (
            d[vertical], div, d[normal], d["layerThicknessEdgeFlux"], m["nEdgesOnCell"], m["edgesOnCell"],
            m["edgeSignOnCell"], m["dvEdge"], m["areaCell"], m["minLevelCell"], m["maxLevelCell"], np.int32(owned),
            np.int32(nl), np.int32(me)))


def reconstruct(*, mesh: dict, diagnostics: dict, configs: dict) -> None:
    """``ocn_reconstruct_eddy_vectors`` (with GM or the submesoscale eddies):
    the transport, bolus and mixed-layer eddy velocities and the GM
    streamfunction at cell centres, over every cell (``mpas_reconstruct``)."""
    from woof.hex.mpas_ocean import split_step_v842 as v842
    if not (gm_on(configs) or submeso_on(configs)):
        return
    m, d = mesh, diagnostics
    i32 = np.int32
    nc, nl = int(m["nCells"]), int(m["nVertLevels"])
    me = int(m["edgesOnCell"].shape[1])
    sphere = i32(bool(configs.get("mesh:on_a_sphere", False)))
    jobs = [("normalTransportVelocity", "transportVelocity", ("X", "Y", "Z", "Zonal", "Meridional"), nl)]
    if gm_on(configs):
        jobs += [("normalGMBolusVelocity", None, ("eddyVelocityX", "eddyVelocityY", "eddyVelocityZ",
                                                  "GMBolusVelocityZonal", "GMBolusVelocityMeridional"), nl),
                 ("gmStreamFuncTopOfEdge", "GMStreamFunc", ("X", "Y", "Z", "Zonal", "Meridional"), nl + 1)]
    if submeso_on(configs):
        jobs.append(("normalMLEvelocity", None, ("eddyVelocityX", "eddyVelocityY", "eddyVelocityZ",
                                                 "mleVelocityZonal", "mleVelocityMeridional"), nl))
    for field, prefix, names, levels in jobs:
        outs = [d[prefix + n] for n in names] if prefix else [d[n] for n in names]
        v842._launch("r8", "ocn_ss_reconstruct_v842", nc * levels, (
            *outs, d[field], m["coeffs_reconstruct"], m["nEdgesOnCell"], m["edgesOnCell"], m["latCell"],
            m["lonCell"], i32(nc), i32(levels), i32(me), sphere, i32(levels), i32(levels)))
