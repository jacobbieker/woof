"""E3SM v3.2.0 MPAS-Ocean: the implicit vertical mixing (``ocn_vmix_implicit``).

* ``ocn_vmix_coefs`` zeroes levels 1..nVertLevels of ``vertViscTopOfEdge``
  (edges 1..nEdgesHalo(1)) and ``vertDiffTopOfCell`` (cells 1..nCellsHalo(1)):
  the bottom interface's row keeps what the pool held (v8.4.2 zeroes it;
  so does correction ``woof_e3sm_vmix_bottom_interface = 'zero'``).
  E3SM has no constant, tanh or Richardson mixing; CVMix (:mod:`.cvmix`)
  and GOTM build the rest, and Redi adds its k33 term (:mod:`.redi`;
  GM alone adds nothing here). E3SM builds GOTM's last, which wipes Redi's
  term: correction ``woof_e3sm_gotm_redi`` ('keep') builds it first.
* GOTM (``config_use_gotm``) is under the GNU GPL, an add-on outside every
  package: ``WOOF_ENABLE_GOTM=1`` in a source checkout (``optional/gotm``).
* the velocity solve (``ocn_vel_vmix_tend_implicit`` and its forms) runs on
  ``layerThickEdgeMean`` with the bottom drag on ``layerThickEdgeDrag``
  (``split_step.cu``); v8.4.2's forms its own centred edge thickness and
  writes it into the diagnostic. ``config_implicit_bottom_drag_type``:
  'constant' (with the implicit top drag, which acts under land ice only:
  ``landIceEdgeFraction`` is 0 without a land-ice mode), 'constant_and_rayleigh',
  'loglaw' (raises ``vertViscTopOfEdge`` near the bed), 'spatially-variable'
  (``bottomDrag``) and 'mannings' (``bottomDrag`` as Manning's n, the
  vegetation's roughness with ``config_use_vegetation_drag``: it rewrites
  ``vegetationManning`` and ``vegetationMask``). ``config_bottom_drag_mode
  = 'explicit'`` solves with no bottom drag (the tendency carries it).
* the tracer solve (``ocn_tracer_vmix_tend_implicit``) is v8.4.2's
  arithmetic word for word, so v8.4.2's kernel runs it.
"""
from __future__ import annotations

import numpy as np

from woof import optin, quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean import vmix_v842

from . import cvmix, land_ice, redi

#: correction key: the coefficients' bottom interface (level nVertLevels+1)
BOTTOM_INTERFACE_KEY = "woof_e3sm_vmix_bottom_interface"

#: correction key: whether Redi's k33 term survives GOTM
GOTM_REDI_KEY = "woof_e3sm_gotm_redi"
#: correction key: the coefficients GOTM leaves at the surface itself
GOTM_SURFACE_KEY = "woof_e3sm_gotm_surface"
#: correction key: Bougeault and Andre's length where GOTM's is negative
GOTM_LENGTH_KEY = "woof_e3sm_gotm_length"
#: correction key: where Bougeault and Andre's two searches end
GOTM_LENGTH_SEARCH_KEY = "woof_e3sm_gotm_length_search"

#: vertical-mixing options the E3SM lane does not carry yet, with the value it carries
NOT_CARRIED: dict = {}
#: the vegetation drag's forcing fields (vegetationDragPKG)
VEGETATION_FIELDS = ("bottomDrag", "vegetationManning", "vegetationMask", "vegetationHeight", "vegetationDiameter",
                     "vegetationDensity")
#: config_implicit_bottom_drag_type -> ocn_vmix's dragType
DRAG_TYPES = {"constant": 0, "constant_and_rayleigh": 1, "loglaw": 2, "spatially-variable": 3, "mannings": 4}


def drag_type(configs: dict) -> int:
    """``ocn_vmix_init``'s dragType: 'explicit' mode solves as 'constant'
    with no coefficient."""
    mode = str(configs.get("config_bottom_drag_mode", "implicit")).strip()
    if mode not in ("implicit", "explicit"):
        raise ConfigurationRefusal(knob="config_bottom_drag_mode", value=mode, reason="not an E3SM v3.2.0 mode",
                                   declaration="config_bottom_drag_mode = 'implicit' | 'explicit'")
    kind = str(configs.get("config_implicit_bottom_drag_type", "constant")).strip()
    top = bool(configs.get("config_use_implicit_top_drag", False))
    if top and (mode != "implicit" or kind != "constant"):
        # ocn_vmix_init stops: top drag needs the constant implicit bottom drag
        raise ConfigurationRefusal(knob="config_use_implicit_top_drag", value=True,
                                   reason="E3SM's implicit top drag needs the 'constant' implicit bottom drag",
                                   declaration="config_bottom_drag_mode = 'implicit' and "
                                   "config_implicit_bottom_drag_type = 'constant'")
    if mode == "explicit":
        return 0
    if kind not in DRAG_TYPES:
        raise ConfigurationRefusal(knob="config_implicit_bottom_drag_type", value=kind,
                                   reason="not an E3SM v3.2.0 implicit bottom drag",
                                   declaration="config_implicit_bottom_drag_type = " + " | ".join(
                                       repr(v) for v in DRAG_TYPES))
    if kind in ("spatially-variable", "mannings") and not configs.get("config_use_variable_drag", False):
        # bottomDrag is allocated with variableBottomDragPKG only
        raise ConfigurationRefusal(knob="config_use_variable_drag", value=False,
                                   reason=f"the '{kind}' bottom drag reads bottomDrag, which E3SM allocates only "
                                   "with config_use_variable_drag", declaration="config_use_variable_drag = .true.")
    return DRAG_TYPES[kind]


def bottom_interface(configs: dict) -> str:
    """``woof_e3sm_vmix_bottom_interface``: 'keep' leaves level
    nVertLevels+1 of both coefficient arrays at what the pool held, as E3SM's
    ``ocn_vmix_coefs`` (its zeroing loops stop at nVertLevels); 'zero'
    (correct mode) zeroes it with the rest, as v8.4.2 does. The solves never
    read it; the field written out does."""
    value = str(quirk_corrections.option(configs, BOTTOM_INTERFACE_KEY)).strip()
    if value not in ("keep", "zero"):
        raise ConfigurationRefusal(knob=BOTTOM_INTERFACE_KEY, value=value, reason="not an option",
                                   declaration=f"{BOTTOM_INTERFACE_KEY} = 'keep' | 'zero'")
    return value


def gotm(configs: dict):
    """The GOTM add-on, or None without ``config_use_gotm``."""
    if not configs.get("config_use_gotm", False):
        return None
    try:
        return optin.load("gotm")
    except optin.OptInUnavailable as error:
        raise ConfigurationRefusal(knob="config_use_gotm", value=True, reason=str(error),
                                   declaration="WOOF_ENABLE_GOTM=1 with optional/gotm present (its README.md), or "
                                   "config_use_gotm = .false.") from None


def _corrected(configs: dict, key: str, e3sm: str, corrected: str) -> bool:
    value = str(quirk_corrections.option(configs, key)).strip()
    if value not in (e3sm, corrected):
        raise ConfigurationRefusal(knob=key, value=value, reason="not an option",
                                   declaration=f"{key} = '{e3sm}' | '{corrected}'")
    return value == corrected


def gotm_keeps_redi(configs: dict) -> bool:
    """``woof_e3sm_gotm_redi``: 'lost' (E3SM) or 'keep'."""
    return _corrected(configs, GOTM_REDI_KEY, "lost", "keep")


def gotm_clears_surface(configs: dict) -> bool:
    """``woof_e3sm_gotm_surface``: 'module' (E3SM) or 'zero'."""
    return _corrected(configs, GOTM_SURFACE_KEY, "module", "zero")


def gotm_length_in_layer(configs: dict) -> bool:
    """``woof_e3sm_gotm_length``: 'negative' (E3SM) or 'layer'."""
    return _corrected(configs, GOTM_LENGTH_KEY, "negative", "layer")


def gotm_length_by_energy(configs: dict) -> bool:
    """``woof_e3sm_gotm_length_search``: 'gotm' (E3SM) or 'energy'."""
    return _corrected(configs, GOTM_LENGTH_SEARCH_KEY, "gotm", "energy")


def gotm_cold_start(*, mesh: dict, state: dict, configs: dict) -> None:
    """GOTM's starting turbulence, for a run that is no restart (``ocn_vmix_gotm_init``)."""
    closure = gotm(configs)
    if closure is not None and not configs.get("config_do_restart", False):
        closure.cold_start(mesh=mesh, state=state, configs=configs)


def check_config(configs: dict) -> None:
    bottom_interface(configs)
    gotm_keeps_redi(configs)
    gotm_clears_surface(configs)
    gotm_length_in_layer(configs)
    gotm_length_by_energy(configs)
    closure = gotm(configs)
    if closure is not None:
        closure.check_config(configs)
    drag_type(configs)
    cvmix.check_config(configs)
    for knob, carried in NOT_CARRIED.items():
        value = configs.get(knob, carried)
        if isinstance(carried, str):
            value = str(value).strip()
        if value != carried:
            raise ConfigurationRefusal(knob=knob, value=value,
                                       reason="the E3SM lane's vertical mixing does not carry this option yet",
                                       declaration=f"{knob} = {carried!r}")


def check_forcing(forcing: dict, configs: dict) -> None:
    """Refuse a drag whose forcing fields are not in the pool."""
    kind = drag_type(configs)
    use_vegetation = kind == 4 and bool(configs.get("config_use_vegetation_drag", False))
    needed = (("bottomDrag",) if kind in (3, 4) else ()) + (VEGETATION_FIELDS if use_vegetation else ())
    missing = [name for name in needed if name not in forcing]
    if missing:
        raise ConfigurationRefusal(
            knob="config_use_vegetation_drag" if use_vegetation else "config_implicit_bottom_drag_type",
            value=True if use_vegetation else str(configs.get("config_implicit_bottom_drag_type")).strip(),
            reason="the forcing pool lacks " + ", ".join(missing) + " (E3SM reads them from the "
            "variableBottomDragPKG / vegetationDragPKG streams)", declaration="the drag's fields in the forcing pool")
    if use_vegetation and forcing["vegetationMask"].dtype != np.int32:
        raise ConfigurationRefusal(knob="config_use_vegetation_drag", value=True,
                                   reason="vegetationMask must be int32 (E3SM's integer field)",
                                   declaration="vegetationMask as int32")


def vmix_implicit(*, dt: float, mesh: dict, state: dict, tracers: dict, diagnostics: dict, forcing: dict,
                  configs: dict, launch, tracers_level1, tracers_surface_flux: dict, state_pool: dict) -> None:
    """``ocn_vmix_implicit`` in place on ``state["normalVelocity"]``, the
    tracers and the two coefficient arrays (and the vegetation's Manning n
    and mask in ``forcing``); ``state`` holds the time level's
    ``normalVelocity``, ``layerThickness`` and ``ssh``; ``launch`` is the
    split step's kernel launcher; KPP reads time level 1's ``activeTracers``
    (``tracers_level1``) and the tracers' surface fluxes, GOTM its turbulence
    in ``state_pool`` (time level 1, writing ``@2``)."""
    from . import constants
    import cupy as cp
    check_config(configs)
    m, d = mesh, diagnostics
    i32, real = np.int32, np.float64
    nl = int(m["nVertLevels"])
    cells = [int(x) for x in m["nCellsArray"]]
    edges = [int(x) for x in m["nEdgesArray"]]
    h, u = state["layerThickness"], state["normalVelocity"]
    visc, diff = d["vertViscTopOfEdge"], d["vertDiffTopOfCell"]
    top = nl + 1 if bottom_interface(configs) == "zero" else nl
    visc[: edges[1], :top] = 0
    diff[: cells[1], :top] = 0
    closure = gotm(configs)

    def gotm_coefs() -> None:
        closure.coefs_build(mesh=m, state=state_pool, velocity=u, layer_thickness=h, diagnostics=d, configs=configs,
                            dt=dt, clear_surface=gotm_clears_surface(configs),
                            length_layer=gotm_length_in_layer(configs),
                            length_search=gotm_length_by_energy(configs))

    if cvmix.kpp_on(configs) or closure is not None:
        cvmix.mixing_inputs(mesh=m, layer_thickness=h, tracers=tracers, tracers_level1=tracers_level1,
                            tracers_surface_flux=tracers_surface_flux, diagnostics=d, forcing=forcing, configs=configs)
    if cvmix.on(configs):
        cvmix.coefs_build(mesh=m, state=state, diagnostics=d, forcing=forcing, configs=configs)
    keep_redi = gotm_keeps_redi(configs)
    if closure is not None and keep_redi:
        gotm_coefs()
    if redi.on(configs):
        redi.vmix_coefs(mesh=m, diagnostics=d, launch=launch)
    if closure is not None and not keep_redi:
        gotm_coefs()
    if cvmix.on(configs) or closure is not None:
        cvmix.visc_to_edges(mesh=m, diagnostics=d)
    rdt = real(dt)
    vel_on = not (configs.get("config_disable_vel_vmix", False) or configs.get("config_disable_vel_all_tend", False))
    tr_on = not (configs.get("config_disable_tr_vmix", False) or configs.get("config_disable_tr_all_tend", False))
    kind = drag_type(configs)
    implicit = str(configs.get("config_bottom_drag_mode", "implicit")).strip() == "implicit"
    gravity = real(constants.framework_constants(configs)["gravity"])
    use_vegetation = kind == 4 and bool(configs.get("config_use_vegetation_drag", False))
    check_forcing(forcing, configs)
    if vel_on and use_vegetation and cells[0]:
        launch("ocn_vmix_vegetation_manning_e3sm", cells[0], (
            forcing["vegetationManning"], forcing["vegetationMask"], forcing["bottomDrag"],
            forcing["vegetationHeight"], forcing["vegetationDiameter"], forcing["vegetationDensity"],
            m["bottomDepth"], state["ssh"], i32(cells[0]), gravity, real(configs["config_vegetation_drag_coefficient"])))
    if vel_on and edges[0]:
        work = cp.zeros((edges[0], 4 * nl), dtype=real)
        bottom = real(configs["config_implicit_constant_bottom_drag_coeff"]) if implicit and kind in (0, 1) else real(0)
        top = real(configs["config_implicit_top_drag_coeff"]) if configs.get("config_use_implicit_top_drag") \
            else real(0)
        rayleigh = kind == 1
        variable = forcing["bottomDrag"] if kind in (3, 4) else u
        vegetation = forcing["vegetationManning"] if use_vegetation else u
        harmonic = str(configs.get("config_thickness_drag_type", "centered")).strip() == "harmonic-mean"
        launch("ocn_vmix_vel_implicit_e3sm", edges[0], (
            u, work, d["layerThicknessEdgeMean"], d["layerThicknessEdgeDrag"], visc, d["kineticEnergyCell"],
            m["cellsOnEdge"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(edges[0]), i32(nl), rdt, i32(kind),
            bottom, top, variable, vegetation, state["ssh"], m["bottomDepth"], d["zMid"], i32(harmonic),
            i32(use_vegetation), gravity,
            real(configs["config_Rayleigh_damping_coeff"]) if rayleigh else real(0),
            real(configs["config_Rayleigh_bottom_damping_coeff"])
            if rayleigh and configs.get("config_Rayleigh_bottom_friction") else real(0),
            real(1.0 if rayleigh and configs.get("config_Rayleigh_damping_depth_variable") else 0.0),
            real(configs["config_loglaw_bottom_drag_min"]), real(configs["config_loglaw_bottom_drag_max"]),
            real(configs["config_loglaw_layer_depth_max"]), real(configs["config_loglaw_bottom_roughness"]),
            forcing["landIceFraction"] if land_ice.pressure_on(configs) else u, i32(land_ice.pressure_on(configs))))
    if tr_on and cells[0]:
        group = tracers["activeTracers"]
        nt = int(group.shape[2])
        work = cp.zeros((cells[0], (4 + 2 * nt) * nl), dtype=real)
        # KPP's non-local flux in the right-hand side
        implicit_kpp = cvmix.kpp_on(configs) and bool(configs.get("config_cvmix_kpp_nonlocal_with_implicit_mix", False))
        nonlocal_flux, surface_flux = (d["vertNonLocalFlux"], tracers_surface_flux["nonLocalSurfaceTracerFlux"]) \
            if implicit_kpp else (group, group)
        vmix_v842._launch("r8", "ocn_vmix_tracer_implicit_v842", cells[0], (
            group, work, h, diff, m["maxLevelCell"], i32(cells[0]), i32(nl), i32(nt), rdt, nonlocal_flux,
            i32(nonlocal_flux.shape[-1] if implicit_kpp else 0), surface_flux, i32(implicit_kpp)))
