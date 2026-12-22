"""Cases and the stream layout for the E3SM v3.2.0 MPAS-Ocean split-explicit step oracle.

``tools/e3sm_ocean_oracle/run_split_step.F90`` drives one step of E3SM
v3.2.0's ``ocn_time_integrator_split`` (``mpas_ocn_time_integration_split.F``
and every module it reaches compiled verbatim, with E3SM's cpp switches:
``MPAS_ESM_SHR_CONST``, ``CORE_OCEAN``, ``EXCLUDE_INIT_MODE``) with gfortran
-O0 -ffp-contract=off at RKIND 8. The stream is
:mod:`woof.verify.mpas_ocean_stream`'s; a field's time level 2 is the entry
``NAME@2``.

A case is the v8.4.2 split-step oracle's case on the same random mesh
(:func:`woof.verify.mpas_ocean_split_step_oracle.make_case`), with the
fields E3SM reads that v8.4.2 does not (the mesh masks and minimum levels
``ocn_meshCreate`` reads, the diagnostics E3SM keeps in
``ocn_diagnostics_variables``) and E3SM's configs: every non-analysis-member
option of E3SM's Registry.xml (``woof/hex/mpas_ocean_e3sm/data/
registry-defaults.json``) at its default, the options both versions share at
the v8.4.2 case's values, and the E3SM-only options the v8.4.2 case's
physics needs (:data:`E3SM_BASE`). The configs also carry the v8.4.2 case's
own options, which no E3SM routine reads (``case["v842_case"]`` names it).

The mesh cases (:data:`MESH_CASES`) run ``ocn_meshCreate`` alone (the
driver's ``mesh`` mode) on a split case's mesh with every field it derives
scrambled; :func:`mesh_create_host` is the port's rederivation, held
word-exact against them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_split_step_oracle as _v842
from woof.verify import mpas_ocean_stream as _stream
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify.measure_common import measure_report

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "e3sm_ocean_split_step"
REGISTRY_DEFAULTS_PATH = (Path(__file__).resolve().parents[1] / "hex" / "mpas_ocean_e3sm" / "data"
                          / "registry-defaults.json")
CASES_PER_PRECISION = True
PRECISIONS = ("r8", "r4")
REAL, INT, DIM, DIMS, SCRATCH = _stream.REAL, _stream.INT, _stream.DIM, _stream.DIMS, _stream.SCRATCH
_PY = {"real": float, "integer": int, "logical": bool, "character": str}


def registry_defaults() -> dict:
    """E3SM v3.2.0's namelist defaults, name -> value (registry order)."""
    with open(REGISTRY_DEFAULTS_PATH) as fh:
        table = json.load(fh)
    return {name: row["default"] for name, row in table.items()}


def registry_types() -> dict:
    with open(REGISTRY_DEFAULTS_PATH) as fh:
        return {name: row["type"] for name, row in json.load(fh).items()}


#: E3SM-only options set for the v8.4.2 cases' physics: the step itself
#: (E3SM's default integrator is split_explicit_ab2), no CVMix (Lane B's
#: CVMix pin is not compiled; v8.4.2's cases mix with its own schemes or none),
#: and a restart start, so ocn_time_integration_split_init keeps the
#: stream's barotropic and baroclinic velocities.
E3SM_BASE = {
    "config_time_integrator": "split_explicit", "config_use_cvmix": False, "config_do_restart": True,
    "config_flux_limiter": "monotonic", "config_bottom_drag_mode": "implicit",
    "config_implicit_bottom_drag_type": "constant", "config_calendar_type": "gregorian_noleap",
}

EARTH_RADIUS = 6371229.0
#: the GM cases' common options: GM on, Redi off, the Earth's radius
GM_BASE = {"config_use_GM": True, "config_use_Redi": False, "mesh:sphere_radius": EARTH_RADIUS}
#: the Redi cases' common options (plan E2b): Redi on, the Earth's radius
#: (ocn_GM_init's beta), and a mesh whose edgesOnCell agree with cellsOnEdge
#: (``_cell_edges``: E3SM's Redi loops need it, :func:`_consistent_cell_edges`)
REDI_BASE = {"config_use_Redi": True, "mesh:sphere_radius": EARTH_RADIUS, "_cell_edges": True}

#: the reference-cell-width cases' common options (plan E2c): hmix
#: coefficients scaled by each edge's effective cell width over 20 km
REFWIDTH_BASE = {"config_hmix_scaleWithMesh": True, "config_hmix_use_ref_cell_width": True,
                 "config_hmix_ref_cell_width": 20000.0}

#: the AB2 cases' common option (plan E4a): E3SM's default integrator
AB2_BASE = {"config_time_integrator": "split_explicit_ab2"}

#: the split-implicit cases' common options (plan E4b): E3SM's
#: split-implicit step with the Jacobi preconditioner (its default, 'ras',
#: is the plan E4c cases')
SI_BASE = {"config_time_integrator": "split_implicit", "config_btr_si_preconditioner": "jacobi"}

#: the RK4 cases' common option (W04)
RK4_BASE = {"config_time_integrator": "RK4"}

#: the frequency-filtered thickness cases' common options (W04), and its
#: restoring (E3SM's diffusion, config_use_highFreqThick_del2, reads pointers
#: it never associates and crashes: refused, so no case)
ZTILDE_BASE = {"config_use_freq_filtered_thickness": True, "config_thickness_filter_timescale": 0.25}
ZTILDE_RESTORE = {"config_use_highFreqThick_restore": True, "config_highFreqThick_restore_time": 2.0}

#: the bulk forcing cases' common options (W03): wind stress, thickness
#: flux, heat and salt fluxes
BULK_BASE = {"config_use_bulk_wind_stress": True, "config_use_bulk_thickness_flux": True,
             "config_use_activeTracers_surface_bulk_forcing": True}

ALL_TRACER_FORCINGS = {f"config_use_activeTracers_{ending}": True for ending in (
    "surface_restoring", "interior_restoring", "exponential_decay", "idealAge_forcing", "ttd_forcing")}

#: the KPP cases' common options (W03): CVMix and KPP on the whole bulk
#: forcing, on a mesh whose edgesOnCell agree with cellsOnEdge
CVMIX_KPP = {**BULK_BASE, "config_sw_absorption_type": "jerlov", "config_use_cvmix": True,
             "config_use_cvmix_kpp": True, "_cell_edges": True}
THEORY_WAVE = {"config_cvmix_kpp_use_theory_wave": True}
ACTIVE_WAVE = {"config_use_active_wave": True, "config_cvmix_kpp_use_active_wave": True}

#: the land-ice cases' common options: melt under the ice from the ocean, a
#: tidal friction velocity, a boundary layer several levels deep with its
#: neighbours' share
LAND_ICE_BASE = {
    "config_land_ice_flux_mode": "standalone", "config_land_ice_flux_boundaryLayerThickness": 30.0,
    "config_land_ice_flux_boundaryLayerNeighborWeight": 0.3, "config_land_ice_flux_tidal_Jourdain_A0": 0.66,
    "config_land_ice_flux_tidal_Jourdain_alpha": 0.777}
#: and the subglacial runoff's: an attenuation length the layers resolve
RUNOFF_BASE = {"config_subglacial_runoff_mode": "data", "config_flux_attenuation_coefficient_subglacial_runoff": 40.0}

#: the frazil cases' common options: E3SM's own defaults (the v8.4.2 table's
#: freezing point of -1.8 C would come on top of E3SM's liquidus: no ice), and
#: a depth and a thickness limit that cut some of the ice
FRAZIL_BASE = {"config_use_frazil_ice_formation": True, "config_frazil_under_land_ice": False,
               "config_use_frazil_ice_porosity": False, "config_frazil_ice_porosity": 1.0,
               "config_open_ocean_freezing_temperature_coeff_0": 0.0,
               "config_frazil_maximum_depth": 150.0, "config_frazil_fractional_thickness_limit": 0.001}

#: the tidal potential's common options: a reference time between the
#: calendar's round numbers, and a ramp the case's time is part way up
TIDE_BASE = {"config_use_tidal_potential_forcing": True, "config_tidal_potential_ramp": 10.0,
             "config_tidal_potential_reference_time": "2012-10-29_07:00:00"}
#: and the topographic wave drag's: a cut-off among the top level's thicknesses
WAVE_DRAG_BASE = {"config_use_topographic_wave_drag": True, "config_topographic_wave_drag_cutoff_depth": 50.0,
                  "config_topographic_wave_drag_cutoff_width": 10.0}

#: (name, v8.4.2 case it steps, E3SM config overrides)
CASES = (
    ("e3sm_split_defaults", "split_defaults", {}),
    # plan E1: the equations of state, pressure gradients and drags E3SM adds
    ("e3sm_wright_sshgrad_rayleigh", "split_defaults", {
        "config_eos_type": "wright", "config_eos_wright_ref_pressure": 2.0e6,
        "config_pressure_gradient_type": "ssh_gradient",
        "config_implicit_bottom_drag_type": "constant_and_rayleigh", "config_Rayleigh_damping_coeff": 2.0e-4,
        "config_Rayleigh_bottom_friction": True, "config_Rayleigh_bottom_damping_coeff": 3.0e-4,
        "config_Rayleigh_damping_depth_variable": True, "config_thickness_drag_type": "harmonic-mean"}),
    ("e3sm_linear_forced_loglaw", "split_defaults", {
        "config_eos_type": "linear", "config_pressure_gradient_type": "constant_forced",
        "config_zonal_ssh_grad": 1.5e-6, "config_meridional_ssh_grad": -2.5e-6,
        "config_implicit_bottom_drag_type": "loglaw", "config_loglaw_bottom_roughness": 0.05,
        "config_loglaw_layer_depth_max": 300.0, "config_loglaw_bottom_drag_min": 1.0e-3,
        "config_loglaw_bottom_drag_max": 2.0e-2}),
    ("e3sm_variable_drag", "split_defaults", {
        "config_implicit_bottom_drag_type": "spatially-variable", "config_use_variable_drag": True}),
    ("e3sm_mannings_vegetation", "split_defaults", {
        "config_implicit_bottom_drag_type": "mannings", "config_use_variable_drag": True,
        "config_use_vegetation_drag": True, "config_vegetation_drag_coefficient": 1.09,
        "config_thickness_drag_type": "harmonic-mean"}),
    ("e3sm_explicit_drag", "split_defaults", {
        "config_bottom_drag_mode": "explicit", "config_explicit_bottom_drag_coeff": 2.5e-3}),
    # plan E2a: the GM bolus velocity's closures and tapers, the submesoscale
    # eddies, the mixed layer depth (a planar mesh with the Earth's radius,
    # so the closures' beta is finite)
    ("e3sm_gm_constant_ramp", "split_defaults", {
        **GM_BASE, "config_GM_closure": "constant", "config_GM_constant_kappa": 900.0,
        "config_GM_horizontal_taper": "ramp", "config_GM_horizontal_ramp_min": 15000.0,
        "config_GM_horizontal_ramp_max": 25000.0, "config_Redi_closure": "equalGM"}),
    ("e3sm_gm_n2_rossby", "split_defaults", {
        **GM_BASE, "config_GM_closure": "N2_dependent", "config_GM_horizontal_taper": "RossbyRadius",
        "config_GM_minBclModeSpeed_method": "computed", "config_Redi_horizontal_taper": "RossbyRadius",
        "config_Redi_closure": "constant"}),
    ("e3sm_gm_visbeck", "split_defaults", {
        **GM_BASE, "config_GM_closure": "Visbeck", "config_GM_horizontal_taper": "none",
        "config_GM_Visbeck_max_depth": 150.0}),
    ("e3sm_gm_eden_greatbatch_submeso", "split_defaults", {
        **GM_BASE, "config_GM_closure": "EdenGreatbatch", "config_submesoscale_enable": True,
        "config_eddyMLD_use_old": False, "config_eddyMLD_reference_depth": 15.0}),
    ("e3sm_submeso", "split_defaults", {
        "config_submesoscale_enable": True, "config_submesoscale_tau": 86400.0,
        "config_eddyMLD_reference_pressure": 2.0e5, "config_eddyMLD_dens_threshold": 1.0}),
    # plan E2b: Redi (its slopes and k33, the three horizontal terms, the
    # quasi-monotone limiter, the vertical diffusivity)
    ("e3sm_redi_constant_ramp", "split_defaults", {**REDI_BASE}),
    ("e3sm_redi_limiter", "split_defaults", {
        **REDI_BASE, "config_Redi_constant_kappa": 2.0e6, "config_Redi_horizontal_taper": "none",
        "config_Redi_min_layers_diag_terms": 3, "config_Redi_maximum_slope": 0.05,
        "config_Redi_quasi_monotone_safety_factor": 0.8}),
    ("e3sm_redi_untapered_floor", "split_defaults", {
        **REDI_BASE, "config_Redi_constant_kappa": 2.0e6, "config_Redi_horizontal_taper": "none",
        "config_Redi_use_quasi_monotone_limiter": False, "config_Redi_use_slope_taper": False,
        "config_Redi_use_surface_taper": False, "config_Redi_limit_term1": False, "config_disable_redi_k33": True,
        "config_Redi_min_layers_diag_terms": 4}),
    ("e3sm_gm_redi_equal_gm", "split_defaults", {
        **REDI_BASE, "config_use_GM": True, "config_GM_closure": "constant", "config_GM_constant_kappa": 1.5e5,
        "config_GM_horizontal_taper": "ramp", "config_GM_horizontal_ramp_min": 12000.0,
        "config_GM_horizontal_ramp_max": 22000.0, "config_Redi_closure": "equalGM",
        "config_Redi_horizontal_ramp_min": 15000.0, "config_Redi_horizontal_ramp_max": 25000.0}),
    ("e3sm_gm_redi_rossby", "split_defaults", {
        **REDI_BASE, "config_use_GM": True, "config_GM_closure": "N2_dependent",
        "config_GM_horizontal_taper": "RossbyRadius", "config_Redi_horizontal_taper": "RossbyRadius",
        "config_Redi_closure": "constant", "config_Redi_constant_kappa": 5.0e5,
        "config_eddyMLD_use_old": False, "config_eddyMLD_reference_depth": 15.0}),
    # plan E2c: the del2, Leith and del4 momentum and tracer mixing, scaled by
    # the reference cell width (the cells are 14 to 32 km wide)
    ("e3sm_hmix_refwidth_del2_leith", "split_defaults", {
        **REFWIDTH_BASE, "config_mom_del2": 50.0, "config_use_Leith_del2": True, "config_Leith_parameter": 1.2,
        "config_Leith_dx": 12000.0, "config_Leith_visc2_max": 400.0, "config_use_tracer_del2": True,
        "config_tracer_del2": 80.0}),
    ("e3sm_hmix_refwidth_del4", "split_defaults", {
        **REFWIDTH_BASE, "config_use_mom_del2": False, "config_use_mom_del4": True, "config_mom_del4": 2.0e12,
        "config_mom_del4_div_factor": 0.5, "config_use_tracer_del4": True, "config_tracer_del4": 1.0e11}),
    ("e3sm_hmix_unscaled_all", "split_defaults", {
        "config_mom_del2": 30.0, "config_use_Leith_del2": True, "config_use_mom_del4": True,
        "config_mom_del4": 1.0e12, "config_use_tracer_del2": True, "config_tracer_del2": 40.0,
        "config_use_tracer_del4": True, "config_tracer_del4": 5.0e10}),
    # plan E4a: split_explicit_ab2 on a restart (AB2 on the stream's old
    # tendency and Coriolis term, the recomputed thickness) and on a cold
    # start (the init's barotropic split, the forward-Euler first step)
    ("e3sm_ab2_defaults", "split_defaults", {**AB2_BASE}),
    ("e3sm_ab2_cold_start", "split_defaults", {**AB2_BASE, "config_do_restart": False}),
    ("e3sm_ab2_upwind_submeso", "split_defaults", {
        **AB2_BASE, "config_thickness_flux_type": "upwind", "config_submesoscale_enable": True,
        "config_btr_gam1_velWt1": 0.4, "config_btr_gam2_SSHWt1": 0.7, "config_n_btr_cor_iter": 1,
        "config_vel_correction": True}),
    ("e3sm_ab2_cold_filter_upwind", "split_defaults", {
        **AB2_BASE, "config_do_restart": False, "config_filter_btr_mode": True,
        "config_vert_coord_movement": "fixed",  # E3SM's init stops on the filter otherwise
        "config_thickness_flux_type": "upwind", "config_n_bcl_iter_beg": 2}),
    # plan E4b: split_implicit with the Jacobi preconditioner: the
    # communication-avoiding BiCGStab (sbicg) on a restart; partition-match
    # mode (the s-step CG with the reproducible double-double sums); no
    # preconditioner on a cold start with one outer iteration (two large
    # barotropic iterations), the filter and upwind thickness fluxes
    ("e3sm_si_jacobi_sbicg", "split_defaults", {**SI_BASE}),
    ("e3sm_si_partition_match", "split_defaults", {
        **SI_BASE, "config_btr_si_partition_match_mode": True, "config_do_restart": False}),
    ("e3sm_si_none_cold_filter", "split_defaults", {
        **SI_BASE, "config_btr_si_preconditioner": "none", "config_do_restart": False, "config_n_ts_iter": 1,
        "config_filter_btr_mode": True, "config_vert_coord_movement": "fixed",
        "config_thickness_flux_type": "upwind", "config_btr_si_tolerance": 1.0e-11}),
    # three iterations (the third does not halve the subcycle's SSH) of two large iterations each
    ("e3sm_si_three_iter_large2", "split_defaults", {
        **SI_BASE, "config_n_ts_iter": 3, "config_n_btr_si_large_iter": 2}),
    # plan E4c: E3SM's default preconditioner, 'ras' (the packed Cholesky
    # inverse on nCellsHalo(2) cells, DSPMV each application) under sbicg on
    # a restart; 'block_jacobi' (the owned cells) on a cold start with one
    # outer iteration (two large barotropic iterations)
    # E4b leftovers: above SI_RAS_CELL_LIMIT (1200) cells E3SM's LAPACK build
    # swaps 'ras' for Jacobi and s-step CG with serial sums (a 1210-cell draw
    # of the same mesh, the fixture keeping the step's state and the solver's
    # vectors); two iterations of one large iteration each with a cell whose
    # column top is 12 m down (ismf = 0, the solver about the bottom depth)
    ("e3sm_si_fallback_1210", "split_defaults", {
        "config_time_integrator": "split_implicit", "_n_cells": 1210,
        "_keep": ("state/ssh@2", "state/sshSubcycle@2", "state/normalBarotropicVelocity@2",
                  "state/normalVelocity@2", "state/layerThickness@2", "diagnostics/barotropicThicknessFlux",
                  "diagnostics/SIvec_r0", "diagnostics/SIvec_r1", "diagnostics/SIvec_rh1",
                  "diagnostics/SIvec_q0")}),
    ("e3sm_si_two_iter_large1_sunk", "split_defaults", {
        **SI_BASE, "config_n_ts_iter": 2, "config_n_btr_si_large_iter": 1, "_sunk_cell": 12.0}),
    ("e3sm_si_ras_sbicg", "split_defaults", {"config_time_integrator": "split_implicit"}),
    ("e3sm_si_block_jacobi_cold", "split_defaults", {
        "config_time_integrator": "split_implicit", "config_btr_si_preconditioner": "block_jacobi",
        "config_do_restart": False, "config_n_ts_iter": 1}),
    # W04: split_explicit's cold start (ocn_time_integration_split_init's
    # barotropic split, plain and with the barotropic filter), and the
    # barotropic SSH corrector (config_btr_solve_SSH2) under split_explicit
    # (centred and upwind fluxes, a partial gam3) and AB2
    ("e3sm_split_cold_start", "split_defaults", {"config_do_restart": False}),
    ("e3sm_split_cold_filter_upwind", "split_defaults", {
        "config_do_restart": False, "config_filter_btr_mode": True, "config_vert_coord_movement": "fixed",
        "config_thickness_flux_type": "upwind"}),
    ("e3sm_split_ssh2", "split_defaults", {"config_btr_solve_SSH2": True}),
    ("e3sm_split_ssh2_upwind_gam3", "split_defaults", {
        "config_btr_solve_SSH2": True, "config_thickness_flux_type": "upwind", "config_btr_gam3_velWt2": 0.6,
        "config_btr_gam2_SSHWt1": 0.7, "config_n_btr_cor_iter": 1}),
    ("e3sm_ab2_ssh2_gam3", "split_defaults", {
        **AB2_BASE, "config_btr_solve_SSH2": True, "config_btr_gam3_velWt2": 0.6}),
    # W04: the frequency-filtered thickness (config_use_freq_filtered_thickness)
    # in each integrator: plain, with its restoring over three
    # iterations (two half steps), under AB2 (a restart, one iteration, and a
    # cold start, two) and split-implicit
    ("e3sm_ztilde_split", "split_defaults", {**ZTILDE_BASE}),
    ("e3sm_ztilde_split_restore_iter3", "split_defaults", {
        **ZTILDE_BASE, **ZTILDE_RESTORE, "config_n_ts_iter": 3, "config_use_min_max_thickness": True}),
    ("e3sm_ztilde_ab2", "split_defaults", {**AB2_BASE, **ZTILDE_BASE, **ZTILDE_RESTORE}),
    ("e3sm_ztilde_ab2_cold", "split_defaults", {
        **AB2_BASE, **ZTILDE_BASE, **ZTILDE_RESTORE, "config_do_restart": False}),
    ("e3sm_ztilde_si", "split_defaults", {**SI_BASE, **ZTILDE_BASE}),
    # W04: RK4 (ocn_time_integrator_rk4): the defaults, GM with Redi, the
    # submesoscale eddies, the filtered thickness, the filtered barotropic mode
    # with upwind fluxes and explicit drag, a wetting factor, and the
    # prescribed velocity and thickness with the tracers' tendencies off
    ("e3sm_rk4_defaults", "split_defaults", {**RK4_BASE}),
    ("e3sm_rk4_gm_redi", "split_defaults", {
        **RK4_BASE, **REDI_BASE, "config_use_GM": True, "config_GM_closure": "constant",
        "config_GM_constant_kappa": 900.0, "config_Redi_closure": "equalGM"}),
    ("e3sm_rk4_submeso", "split_defaults", {
        **RK4_BASE, "config_submesoscale_enable": True, "mesh:sphere_radius": EARTH_RADIUS}),
    ("e3sm_rk4_ztilde", "split_defaults", {**RK4_BASE, **ZTILDE_BASE, **ZTILDE_RESTORE}),
    ("e3sm_rk4_filter_btr", "split_defaults", {
        **RK4_BASE, "config_filter_btr_mode": True, "config_vert_coord_movement": "fixed",
        "config_thickness_flux_type": "upwind", "config_bottom_drag_mode": "explicit",
        "config_explicit_bottom_drag_coeff": 2.5e-3}),
    ("e3sm_rk4_wetting_factor", "split_defaults", {**RK4_BASE, "_wetting_factor": 0.4}),
    ("e3sm_rk4_prescribed", "split_defaults", {
        **RK4_BASE, "config_prescribe_velocity": True, "config_prescribe_thickness": True,
        "config_disable_tr_all_tend": True}),
    # config_disable_vel_coriolis: the planetary vorticity alone
    ("e3sm_rk4_no_coriolis", "split_defaults", {**RK4_BASE, "config_disable_vel_coriolis": True}),
    ("e3sm_split_no_coriolis", "split_defaults", {"config_disable_vel_coriolis": True}),
    # W03: the bulk surface forcing and the short-wave absorption: every flux
    # with Jerlov's; the wind over the vertices' kites with the eddy-killing
    # correction, Ohlmann and Siegel's absorption and the energy fixer under
    # AB2; another water type and buoyancy depth under split_implicit; RK4;
    # the heat and salt fluxes alone (no thickness flux) with 'ohlmann00'
    ("e3sm_bulk_jerlov", "split_defaults", {**BULK_BASE, "config_sw_absorption_type": "jerlov"}),
    ("e3sm_bulk_ab2_eke_ohlmann", "split_defaults", {
        **AB2_BASE, **BULK_BASE, "config_bulk_wind_stress_interp_isotropic": True,
        "config_eke_correction_enable": True, "config_sw_absorption_type": "ohlmann00",
        "config_enable_shortwave_energy_fixer": True}),
    ("e3sm_bulk_si_jerlov", "split_defaults", {
        **SI_BASE, **BULK_BASE, "config_sw_absorption_type": "jerlov", "config_jerlov_water_type": 1, "config_surface_buoyancy_depth": 60.0}),
    ("e3sm_bulk_rk4_eke_jerlov", "split_defaults", {
        **RK4_BASE, **BULK_BASE, "config_eke_correction_enable": True, "config_sw_absorption_type": "jerlov",
        "config_jerlov_water_type": 5, "config_enable_shortwave_energy_fixer": True}),
    ("e3sm_bulk_heat_only", "split_defaults", {
        "config_use_activeTracers_surface_bulk_forcing": True, "config_sw_absorption_type": "ohlmann00"}),
    # W03: the active tracers' own forcings: both restorings, with the
    # monthly salinity restoring under AB2; the decay, the ages and the
    # transit-time distribution, in the split step and RK4
    ("e3sm_restoring_split", "split_defaults", {
        "config_use_activeTracers_surface_restoring": True, "config_use_activeTracers_interior_restoring": True}),
    ("e3sm_restoring_ab2_monthly", "split_defaults", {
        **AB2_BASE, "config_use_activeTracers_surface_restoring": True,
        "config_use_surface_salinity_monthly_restoring": True,
        "config_salinity_restoring_constant_piston_velocity": 3.0e-5}),
    ("e3sm_decay_split", "split_defaults", {"config_use_activeTracers_exponential_decay": True}),
    ("e3sm_ideal_age_split", "split_defaults", {"config_use_activeTracers_idealAge_forcing": True}),
    ("e3sm_ttd_split", "split_defaults", {"config_use_activeTracers_ttd_forcing": True}),
    ("e3sm_tracer_forcings_si", "split_defaults", {**SI_BASE, **ALL_TRACER_FORCINGS}),
    ("e3sm_tracer_forcings_rk4", "split_defaults", {**RK4_BASE, **ALL_TRACER_FORCINGS}),
    # W03: CVMix. KPP at its defaults with convection and Large's shear
    # mixing; 'MatchBoth' under AB2 with Bryan and Lewis's background, both
    # limits on the boundary layer and the non-local flux in the implicit
    # solve; 'ParabolicNonLocal' under split_implicit with PP shear and no
    # smoothing; a fixed boundary layer under RK4; KPP on Wright's equation of
    # state with Redi beside it, and on the linear one with 'MatchBoth' and
    # deep attenuation; and CVMix without KPP
    ("e3sm_cvmix_kpp_split", "split_defaults", {
        **CVMIX_KPP, "config_use_cvmix_convection": True, "config_use_cvmix_shear": True,
        "config_cvmix_shear_mixing_scheme": "KPP"}),
    ("e3sm_cvmix_kpp_ab2_match_both", "split_defaults", {
        **AB2_BASE, **CVMIX_KPP, "config_cvmix_kpp_matching": "MatchBoth",
        "config_cvmix_kpp_interpolationOMLType": "cubic", "config_cvmix_background_scheme": "BryanLewis",
        "config_cvmix_BryanLewis_transitionDepth": 60.0, "config_cvmix_BryanLewis_transitionWidth": 25.0,
        "config_cvmix_prandtl_number": 10.0, "config_cvmix_kpp_EkmanOBL": True, "config_cvmix_kpp_MonObOBL": True,
        "config_cvmix_kpp_nonlocal_with_implicit_mix": True, "config_use_cvmix_shear": True}),
    ("e3sm_cvmix_kpp_si_parabolic", "split_defaults", {
        **SI_BASE, **CVMIX_KPP, "config_cvmix_kpp_matching": "ParabolicNonLocal",
        "config_cvmix_kpp_interpolationOMLType": "linear", "config_cvmix_use_BLD_smoothing": False,
        "config_use_cvmix_shear": True, "config_use_cvmix_convection": True, "config_cvmix_num_ri_smooth_loops": 0}),
    ("e3sm_cvmix_kpp_rk4_fixed", "split_defaults", {
        **RK4_BASE, **CVMIX_KPP, "config_use_cvmix_fixed_boundary_layer": True,
        "config_cvmix_kpp_boundary_layer_depth": 25.0, "config_cvmix_kpp_surface_layer_averaging": 40.0}),
    ("e3sm_cvmix_kpp_wright_redi", "split_defaults", {
        **CVMIX_KPP, **REDI_BASE, "config_eos_type": "wright", "config_cvmix_background_scheme": "none",
        "config_disable_tr_nonlocalflux": True}),
    ("e3sm_cvmix_kpp_linear", "split_defaults", {
        **CVMIX_KPP, "config_eos_type": "linear", "config_cvmix_kpp_matching": "MatchBoth",
        "config_flux_attenuation_coefficient": 30.0, "config_flux_attenuation_coefficient_runoff": 12.0}),
    # a minimum depth under the ice below every column's last centre: the cut there, ahead of the smoothing
    ("e3sm_cvmix_kpp_deep_ice", "split_defaults", {
        **CVMIX_KPP, "configure_cvmix_kpp_minimum_OBL_under_sea_ice": 1.0e4}),
    ("e3sm_cvmix_no_kpp", "split_defaults", {
        "config_use_cvmix": True, "config_use_cvmix_shear": True, "config_use_cvmix_convection": True}),
    # zeros in the values no column owns (:func:`_zero_outside`), in an integrator that starts from a restart
    ("e3sm_outside_zero_split", "split_defaults", {**BULK_BASE, "_zero_outside": True}),
    ("e3sm_outside_zero_rk4", "split_defaults", {**RK4_BASE, "_zero_outside": True}),
    # Redi's along-layer term on edges with one level, which E3SM's top-level and bottom-level code both add
    ("e3sm_one_level_edges_redi", "split_defaults", {
        **REDI_BASE, "config_Redi_constant_kappa": 2.0e4, "config_Redi_horizontal_taper": "none",
        "config_Redi_min_layers_diag_terms": 100, "config_disable_tr_adv": True, "_one_level_cells": 5}),
    # land ice: each flux mode, melt formulation and draft over the four
    # integrators, then the subglacial runoff at each location with KPP
    ("e3sm_landice_jenkins_split", "split_defaults", {**LAND_ICE_BASE}),
    ("e3sm_landice_isomip_rk4", "split_defaults", {
        **RK4_BASE, **BULK_BASE, **LAND_ICE_BASE, "config_land_ice_flux_formulation": "ISOMIP",
        "config_land_ice_draft_mode": "data", "config_use_implicit_top_drag": True}),
    ("e3sm_landice_advdiff_ab2", "split_defaults", {
        **AB2_BASE, **LAND_ICE_BASE, "config_land_ice_flux_formulation": "HollandJenkins",
        "config_land_ice_flux_useHollandJenkinsAdvDiff": True, "config_land_ice_flux_tidal_Jourdain_alpha": 1.0}),
    ("e3sm_landice_coupled_si", "split_defaults", {
        **SI_BASE, **BULK_BASE, **LAND_ICE_BASE, "config_land_ice_flux_mode": "coupled",
        "config_land_ice_flux_boundaryLayerNeighborWeight": 0.0, "config_land_ice_flux_attenuation_coefficient": 25.0}),
    ("e3sm_landice_data_split", "split_defaults", {
        **BULK_BASE, **LAND_ICE_BASE, "config_land_ice_flux_mode": "data", "config_use_implicit_top_drag": True}),
    ("e3sm_landice_pressure_ab2", "split_defaults", {
        **AB2_BASE, "config_land_ice_flux_mode": "pressure_only", "config_use_implicit_top_drag": True,
        "config_land_ice_rho_ocean": 1020.0}),
    ("e3sm_runoff_bottom_kpp_split", "split_defaults", {
        **CVMIX_KPP, **RUNOFF_BASE, "config_land_ice_flux_mode": "pressure_only"}),
    ("e3sm_runoff_top_kpp_rk4", "split_defaults", {
        **RK4_BASE, **CVMIX_KPP, **RUNOFF_BASE, "config_sgr_flux_vertical_location": "top",
        "config_use_sgr_opt_temp_prescribed": True, "config_sgr_temperature_prescribed": 0.7,
        "config_use_sgr_opt_salt_prescribed": True, "config_sgr_salinity_prescribed": 1.3}),
    ("e3sm_runoff_uniform_kpp_ab2", "split_defaults", {
        **AB2_BASE, **CVMIX_KPP, **RUNOFF_BASE, **LAND_ICE_BASE, "config_sgr_flux_vertical_location": "uniform"}),
    ("e3sm_runoff_unmixed_kpp_si", "split_defaults", {
        **SI_BASE, **CVMIX_KPP, **RUNOFF_BASE, **LAND_ICE_BASE, "config_land_ice_flux_mode": "data",
        "config_use_sgr_opt_kpp": False}),
    # frazil ice: the open ocean, a porous ice on both sides of its reference
    # salinity, under floating land ice, and beside it without its weight
    ("e3sm_frazil_open_split", "split_defaults", {**FRAZIL_BASE}),
    ("e3sm_frazil_porous_ab2", "split_defaults", {
        **AB2_BASE, **FRAZIL_BASE, "config_use_frazil_ice_porosity": True, "config_frazil_ice_porosity": 0.115,
        "config_open_ocean_freezing_temperature_coeff_0": 0.05, "config_open_ocean_freezing_temperature_coeff_S": -1.0e-3,
        "config_open_ocean_freezing_temperature_coeff_p": -3.0e-8,
        "config_open_ocean_freezing_temperature_coeff_pS": -1.0e-10}),
    ("e3sm_frazil_land_ice_rk4", "split_defaults", {
        **RK4_BASE, **LAND_ICE_BASE, **FRAZIL_BASE, "config_frazil_under_land_ice": True,
        "config_use_frazil_ice_porosity": True, "config_frazil_ice_porosity": 0.5}),
    ("e3sm_frazil_kpp_si", "split_defaults", {
        **SI_BASE, **CVMIX_KPP, **LAND_ICE_BASE, **FRAZIL_BASE, "config_land_ice_flux_mode": "data",
        "config_frazil_use_surface_pressure": False}),
    # the tidal potential in each integrator, the tidal boundary by each
    # type and model, the topographic wave drag by each scheme
    ("e3sm_tide_potential_lgf_split", "split_defaults", {
        **TIDE_BASE, **WAVE_DRAG_BASE, "config_topographic_wave_drag_scheme": "LGF"}),
    ("e3sm_tide_direct_linear_split", "split_defaults", {
        "config_use_tidal_forcing": True, "config_tidal_forcing_type": "direct",
        "config_tidal_forcing_model": "linear", "config_tidal_forcing_linear_baseline": 0.4,
        "config_tidal_forcing_linear_rate": -0.3, "config_tidal_forcing_linear_min": -5.0}),
    ("e3sm_tide_direct_potential_zae_split", "split_defaults", {
        **TIDE_BASE, **WAVE_DRAG_BASE, "config_topographic_wave_drag_scheme": "ZAE",
        "config_btr_solve_SSH2": True, "config_use_tidal_forcing": True, "config_tidal_forcing_type": "direct",
        "config_tidal_forcing_model": "monochromatic", "config_tidal_forcing_monochromatic_phaseLag": 35.0,
        "config_use_tidal_potential_forcing_K2": False, "config_use_tidal_potential_forcing_P1": False}),
    ("e3sm_tide_source_jsl_ab2", "split_defaults", {
        **AB2_BASE, **TIDE_BASE, **WAVE_DRAG_BASE, "config_topographic_wave_drag_scheme": "JSL",
        "config_use_tidal_forcing": True, "config_tidal_forcing_type": "thickness_source",
        "config_tidal_forcing_model": "monochromatic", "config_tidal_forcing_monochromatic_baseline": 0.2,
        "config_tidal_potential_reference_time": "0001-01-01_00:00:00"}),
    ("e3sm_tide_source_si", "split_defaults", {
        **SI_BASE, **TIDE_BASE, "config_n_btr_si_large_iter": 2, "config_use_tidal_forcing": True,
        "config_tidal_forcing_type": "thickness_source", "config_tidal_forcing_model": "linear",
        "config_tidal_forcing_linear_min": -0.8, "config_use_tidal_forcing_tau": 3600.0}),
    ("e3sm_tide_direct_potential_lgf_rk4", "split_defaults", {
        **RK4_BASE, **TIDE_BASE, **WAVE_DRAG_BASE, "config_topographic_wave_drag_scheme": "LGF",
        "config_calendar_type": "gregorian", "config_tidal_potential_reference_time": "2016-12-31_23:00:00",
        "config_use_tidal_forcing": True, "config_tidal_forcing_type": "direct",
        "config_tidal_forcing_model": "monochromatic"}),
    # W03: CVMix's latitude-dependent background: beside PP shear and KPP at
    # the default latitude (50 S), and alone under RK4 with a northern one
    ("e3sm_latitude_background_split", "split_defaults", {
        **CVMIX_KPP, "config_cvmix_background_scheme": "latitude-dependent", "config_use_cvmix_shear": True}),
    ("e3sm_latitude_background_rk4", "split_defaults", {
        **RK4_BASE, "config_use_cvmix": True, "config_cvmix_background_scheme": "LatDep",
        "config_cvmix_background_diffusion": 3.0e-4, "config_cvmix_background_diffusion_max_latitude": 42.0}),
    # Langmuir turbulence with the waves of the wind (theory wave): every
    # mixing and entrainment option, both matchings, land ice, calm cells, a fixed boundary layer
    ("e3sm_theory_wave_lwf16_split", "split_defaults", {
        **CVMIX_KPP, **THEORY_WAVE, "config_cvmix_kpp_langmuir_mixing_opt": "LWF16",
        "config_cvmix_kpp_langmuir_entrainment_opt": "LWF16"}),
    ("e3sm_theory_wave_lf17_ab2", "split_defaults", {
        **AB2_BASE, **CVMIX_KPP, **THEORY_WAVE, "config_cvmix_kpp_matching": "MatchBoth",
        "config_cvmix_kpp_langmuir_mixing_opt": "LWF16", "config_cvmix_kpp_langmuir_entrainment_opt": "LF17",
        "config_use_cvmix_shear": True}),
    ("e3sm_theory_wave_rwhgk16_split", "split_defaults", {
        **CVMIX_KPP, **LAND_ICE_BASE, **THEORY_WAVE, "config_cvmix_kpp_matching": "MatchBoth",
        "config_cvmix_kpp_langmuir_mixing_opt": "RWHGK16", "config_cvmix_kpp_langmuir_entrainment_opt": "RWHGK16",
        "config_cvmix_use_BLD_smoothing": False}),
    ("e3sm_theory_wave_rk4_fixed", "split_defaults", {
        **RK4_BASE, **CVMIX_KPP, **THEORY_WAVE, "config_use_cvmix_fixed_boundary_layer": True,
        "config_cvmix_kpp_boundary_layer_depth": 25.0, "config_cvmix_kpp_langmuir_mixing_opt": "RWHGK16"}),
    # and with a wave model's Stokes drift, in 6, 4 and 3 wavenumber partitions
    ("e3sm_active_wave_lwf16_split", "split_defaults", {
        **CVMIX_KPP, **ACTIVE_WAVE, "config_cvmix_kpp_langmuir_mixing_opt": "LWF16",
        "config_cvmix_kpp_langmuir_entrainment_opt": "LWF16"}),
    ("e3sm_active_wave_4_land_ice", "split_defaults", {
        **CVMIX_KPP, **LAND_ICE_BASE, **ACTIVE_WAVE, "config_n_stokes_drift_wavenumber_partitions": 4,
        "config_cvmix_kpp_langmuir_mixing_opt": "RWHGK16", "config_cvmix_kpp_langmuir_entrainment_opt": "RWHGK16"}),
    ("e3sm_active_wave_3_rk4", "split_defaults", {
        **RK4_BASE, **CVMIX_KPP, **ACTIVE_WAVE, "config_n_stokes_drift_wavenumber_partitions": 3,
        "config_cvmix_kpp_langmuir_mixing_opt": "LWF16", "config_cvmix_kpp_langmuir_entrainment_opt": "LF17"}),
)


def _tracer_forcing_inputs(case: dict, config: dict) -> None:
    """The active tracers' own forcing fields, in the subpools of the options
    that are on (a stream of their own)."""
    rs = np.random.RandomState(case["seed"] + 79)
    n, nl = case["dims"]["nCells"] + 1, case["dims"]["nVertLevels"]
    monthly = config.get("config_use_surface_salinity_monthly_restoring")

    def drawn(low, high):  # temperature, salinity: a range each
        return np.stack([lo + (hi - lo) * rs.random_sample((n,)) for lo, hi in zip(low, high, strict=True)], axis=-1)

    for ending, values in (
            ("surface_restoring", lambda: (drawn((0.0, 0.0), (5.0e-5, 5.0e-5)), drawn(
                (-1.0, -2.0 if monthly else 30.0), (28.0, 2.0 if monthly else 37.0)))),
            ("interior_restoring", lambda: tuple(
                np.stack([drawn(low, high) for _ in range(nl)], axis=1)
                for low, high in (((0.0, 0.0), (2.0e-6, 2.0e-6)), ((0.0, 33.0), (28.0, 37.0))))),
            # one rate in s^-1 a decay would have, one far from zero
            ("exponential_decay", lambda: (np.array([1.0e-9, 0.75]),)),
            ("idealAge_forcing", lambda: ((rs.random_sample((n, 2)) < 0.6).astype(np.float64),)),
            ("ttd_forcing", lambda: ((rs.random_sample((n, 2)) < 0.5).astype(np.float64),))):
        if config.get("config_use_activeTracers_" + ending):
            for (pool, name, *_), value in zip(TRACER_FORCING_FIELDS[ending], values(), strict=True):
                case["pools"].setdefault(pool, {})[name] = value


def _cvmix_inputs(case: dict) -> None:
    """The previous step's boundary layer and non-local flux at an ocean's
    size, and sea ice on both sides of KPP's thresholds (a stream of their own)."""
    rs = np.random.RandomState(case["seed"] + 83)
    d, f, n = case["pools"]["diagnostics"], case["pools"]["forcing"], case["dims"]["nCells"] + 1
    for name in ("boundaryLayerDepth", "boundaryLayerDepthSmooth"):
        d[name] = 5.0 + 55.0 * rs.random_sample(n)
    flux = np.zeros(np.shape(d["vertNonLocalFlux"]))
    flux[:, 1:, 0] = rs.random_sample((n, flux.shape[1] - 1))
    d["vertNonLocalFlux"] = flux
    case["pools"]["tracersSurfaceFlux"]["nonLocalSurfaceTracerFlux"] = 1.0e-4 * (rs.random_sample((n, 2)) - 0.5)
    f["iceFraction"] = np.where(rs.random_sample(n) < 0.4, 0.4 * rs.random_sample(n), 0.0)
    f["significantWaveHeight"] = None
    case["pools"]["tracersSurfaceFlux"].setdefault("activeTracersSurfaceFluxSubglacialRunoff", None)
    f["langmuirNumber"] = 0.2 + 0.3 * rs.random_sample(n)


def _active_wave_inputs(case: dict, config: dict) -> None:
    """A wave model's Stokes drift, about 0.1 m/s at the surface in any direction, and wave heights from
    calm to above the boundary layer's depth over 4 (a stream of its own)."""
    rs = np.random.RandomState(case["seed"] + 97)
    f, n = case["pools"]["forcing"], case["dims"]["nCells"] + 1
    partitions = config.get("config_n_stokes_drift_wavenumber_partitions", 6)
    for name in ("stokesDriftZonalWavenumber", "stokesDriftMeridionalWavenumber"):  # no libm: any host draws these
        toward = 2.0 * rs.random_sample((n, 1)) - 1.0
        f[name] = 0.1 * rs.random_sample((n, partitions)) * (toward + 0.2 * rs.random_sample((n, partitions)))
    f["significantWaveHeight"] = np.where(rs.random_sample(n) < 0.2, 0.0, 20.0 * rs.random_sample(n) ** 2)
    f["stokesDriftZonalWavenumber"][::11] = f["stokesDriftMeridionalWavenumber"][::11] = 0.0


def _land_ice_inputs(case: dict, config: dict) -> None:
    """Land ice over about half the cells (some of it grounded: the floating
    mask is off there), the flux modes' own fields, and the subglacial runoff
    out of a few cells (a stream of its own)."""
    rs = np.random.RandomState(case["seed"] + 89)
    pools, n = case["pools"], case["dims"]["nCells"] + 1
    f = pools["forcing"]
    mode = str(config.get("config_land_ice_flux_mode", "off")).strip()

    def between(lo, hi, shape=n):
        return lo + (hi - lo) * rs.random_sample(shape)

    covered = rs.random_sample(n) < 0.5
    floating = covered & (rs.random_sample(n) < 0.8)
    fraction = np.where(covered, between(0.3, 1.0), 0.0)
    values = {
        ("forcing", "landIceFraction"): fraction,
        ("forcing", "landIceMask"): covered.astype(np.int32),
        ("forcing", "landIceFloatingMask"): floating.astype(np.int32),
        ("forcing", "landIceFloatingFraction"): np.where(floating, fraction * between(0.5, 1.0), 0.0),
        ("forcing", "landIcePressure"): np.where(covered, between(1.0e5, 3.0e6), 0.0),
        ("forcing", "landIceDraft"): np.where(covered, -between(10.0, 300.0), 0.0),
        ("forcing", "landIceSurfaceTemperature"): between(-25.0, -2.0),
        ("forcing", "landIceFreshwaterFlux"): between(-1.0e-4, 1.0e-3),
        ("forcing", "landIceHeatFlux"): between(-300.0, 30.0),
        ("forcing", "dataLandIceFreshwaterFlux"): np.where(floating, between(-1.0e-4, 1.0e-3), 0.0),
        ("forcing", "dataLandIceHeatFlux"): np.where(floating, between(-300.0, 30.0), 0.0),
        ("forcing", "avgEffectiveDensityInLandIce"): between(900.0, 1030.0),
        ("forcing", "subglacialRunoffFlux"): np.where(rs.random_sample(n) < 0.4, between(0.0, 5.0e-2), 0.0),
        ("diagnostics", "velocityTidalRMS"): between(0.0, 0.2),
        ("state", "accumulatedLandIceMass"): between(0.0, 1.0e3),
        ("state", "accumulatedLandIceHeat"): between(-1.0e8, 1.0e8),
        ("state", "effectiveDensityInLandIce"): between(900.0, 1030.0),
    }
    for (pool, name), value in values.items():
        if case_field_on(name, config):
            pools[pool][name] = value
    if mode != "off":
        pools["diagnostics"].update({name: at for name, at in _LAND_ICE_INDICES if "Interface" not in name})
        f.update({name: at for name, at in _LAND_ICE_INDICES if "Interface" in name})
        pools["diagnostics"]["kineticEnergyCell"] = np.array(pools["diagnostics"]["kineticEnergyCell"])
        pools["diagnostics"]["kineticEnergyCell"][-1] = 0.0  # row nCells+1, which the drag of a boundary edge reads
    if mode in ("standalone", "coupled"):  # a cavity's water, on both sides of its freezing point
        tracers = pools["tracers"]
        group = tracers["activeTracers"] = np.array(tracers["activeTracers"])
        group[:, :, int(tracers["index_temperature"]) - 1] = between(-3.5, 0.5)[:, None]
    for pool, name, kind, shape in land_ice_fields(config):
        if name in ("landIceBoundaryLayerTracers", "landIceTracerTransferVelocities") and mode not in (
                "standalone", "coupled"):
            pools[pool][name] = None
        elif kind == REAL and pools[pool].get(name) is None:
            base = name.split("@")[0]
            pools[pool][name] = (np.array(pools[pool][base]) if base != name and base in pools[pool]
                                 else between(-1.0, 1.0, _stream.shape(case, shape)))


def _frazil_inputs(case: dict) -> None:
    """Water about its freezing point, level by level, so ice forms and melts
    in one column; a third of the columns too warm to look at; a few columns
    fresher than the ice's reference salinity; the ice
    accumulated so far, another at each time level (a stream of its own)."""
    rs = np.random.RandomState(case["seed"] + 97)
    pools, n = case["pools"], case["dims"]["nCells"] + 1
    tracers = pools["tracers"]
    group = tracers["activeTracers"] = np.array(tracers["activeTracers"])
    cold = -1.9 + 0.35 * (rs.random_sample(group.shape[:2]) - 0.5)
    warm = 0.5 + 3.0 * rs.random_sample(group.shape[:2])
    group[:, :, int(tracers["index_temperature"]) - 1] = np.where(rs.random_sample(n)[:, None] < 0.33, warm, cold)
    fresh = rs.random_sample(n) < 0.15
    group[fresh, :, int(tracers["index_salinity"]) - 1] = 2.5 * rs.random_sample((int(fresh.sum()), group.shape[1]))
    for name, top in (("accumulatedFrazilIceMass", 50.0), ("accumulatedFrazilIceSalinity", 0.2),
                      ("accumulatedLandIceFrazilMass", 50.0)):
        for level in ("", "@2"):
            pools["state"][name + level] = top * rs.random_sample(n)
    pools["forcing"]["frazilSurfacePressure"] = 500.0 * rs.random_sample(n)
    pools["forcing"]["frazilIceFreshwaterFlux"] = -1.0e-3 * rs.random_sample(n)


def _tide_inputs(case: dict) -> None:
    """A time some days into the run, a boundary mask with a sponge's
    fractions beside the ones, and a sea bed's statistics, buoyancy
    frequencies above M2's and slopes for the wave drag (a stream of its own)."""
    rs = np.random.RandomState(case["seed"] + 101)
    f, d = case["pools"]["forcing"], case["pools"]["diagnostics"]
    n, ne = case["dims"]["nCells"] + 1, case["dims"]["nEdges"] + 1
    d["daysSinceStartOfSim"] = np.array(3.7)
    if case["config"].get("config_use_tidal_forcing") or f.get("tidalInputMask") is not None:
        pick, share = rs.random_sample(n), rs.random_sample(n)
        f["tidalInputMask"] = np.where(pick < 0.3, 1.0, np.where(pick < 0.6, share, 0.0))
    if d.get("bathy_stddev") is not None:
        for name, low, high in (("bathy_stddev", 0.0, 400.0), ("topo_buoyancy_N1B", 2.0e-4, 5.0e-3),
                                ("topo_buoyancy_N1V", 2.0e-4, 5.0e-3), ("bed_slope_edges", 0.0, 0.1),
                                ("lonGradEdge", -0.1, 0.1), ("latGradEdge", -0.1, 0.1)):
            d[name] = low + (high - low) * rs.random_sample(ne)


def case_field_on(name: str, config: dict) -> bool:
    """Whether a land-ice or runoff field is allocated (the v8.4.2 table's land-ice pressure fields too)."""
    for row in E3SM_PACKAGED:
        if row[1] == name:
            return package_active(row[4], config)
    return package_active("landIcePressurePKG", config)


def _physical_inputs(case: dict, config: dict) -> None:
    """Values in their physical ranges for the E1 drags' cell fields (the
    package-on fields are drawn in [-1, 1] otherwise): a drag coefficient,
    or Manning's n with the vegetation's height, diameter and density (some
    vegetated cells with a zero product, which the routine unmasks); AB2's
    old tendency and Coriolis term at a tendency's magnitude.  Streams of
    their own, so no other input moves."""
    pools = case["pools"]
    f = pools["forcing"]
    n = case["dims"]["nCells"] + 1
    rs = np.random.RandomState(case["seed"] + 23)
    kind = str(config.get("config_implicit_bottom_drag_type", "")).strip()
    if package_active("splitAB2TimeIntegrator", config):
        # AB2's previous step's momentum tendency and Coriolis term, a
        # tendency's magnitude (m s^-2; a stream of its own)
        ab2 = np.random.RandomState(case["seed"] + 41)
        shape = np.shape(pools["diagnostics"]["normalVelocityTendOld"])
        pools["diagnostics"]["normalVelocityTendOld"] = 2.0e-5 * (ab2.random_sample(shape) - 0.5)
        pools["diagnostics"]["CoriolisTermOld"] = 2.0e-5 * (ab2.random_sample(shape) - 0.5)
    if package_active("thicknessFilter", config):
        # the v8.4.2 table's fields, off in its cases: a high-frequency
        # thickness of decimetres, a low-frequency divergence of a thickness
        # flux divergence's size; level 2 and the tendencies are written
        # before they are read (a stream of its own)
        zt = np.random.RandomState(case["seed"] + 59)
        shape = np.shape(pools["state"]["layerThickness"])
        for pool, name, scale in (("state", "highFreqThickness", 0.6), ("state", "highFreqThickness@2", 0.6),
                                  ("state", "lowFreqDivergence", 4.0e-6), ("state", "lowFreqDivergence@2", 4.0e-6),
                                  ("tend", "highFreqThickness", 1.0), ("tend", "lowFreqDivergence", 1.0)):
            pools[pool][name] = scale * (zt.random_sample(shape) - 0.5)
    if any(config.get(k) for k in BULK_BASE):
        # the fields the v8.4.2 table lacks, and a salt flux out of some cells
        # beyond what their top layer holds (a stream of its own)
        bulk = np.random.RandomState(case["seed"] + 71)
        f["windSpeed10m"] = 20.0 * bulk.random_sample(n)
        f["iceFraction"] = np.where(bulk.random_sample(n) < 0.4, bulk.random_sample(n), 0.04 * bulk.random_sample(n))
        f["icebergHeatFlux"] = -20.0 * bulk.random_sample(n)
        f["icebergFreshWaterFlux"] = 2.0e-6 * bulk.random_sample(n)
        f["seaIceSalinityFlux"] = np.array(f["seaIceSalinityFlux"])
        f["seaIceSalinityFlux"][::7] = -1.0
    if str(config.get("config_sw_absorption_type")) == "ohlmann00":
        sw = np.random.RandomState(case["seed"] + 73)
        pools["swForcing"]["chlorophyllData"] = 0.03 + 3.0 * sw.random_sample(n)
        pools["swForcing"]["zenithAngle"] = sw.random_sample(n)
        pools["swForcing"]["clearSkyRadiation"] = 100.0 + 500.0 * sw.random_sample(n)
    _tracer_forcing_inputs(case, config)
    if config.get("config_use_cvmix"):
        _cvmix_inputs(case)
    if config.get("config_cvmix_kpp_use_theory_wave"):
        f["windSpeed10m"][::9] = 0.0
        if config.get("config_cvmix_kpp_langmuir_entrainment_opt") == "LF17":
            for name in ("windStressZonal", "windStressMeridional", "iceFraction"):  # no friction velocity
                f[name] = np.array(f[name])
                f[name][4::19] = 0.0
    if config.get("config_use_active_wave"):
        _active_wave_inputs(case, config)
    if land_ice_fields(config):
        _land_ice_inputs(case, config)
    if config.get("config_use_frazil_ice_formation"):
        _frazil_inputs(case)
    if any(config.get(f"config_use_{x}") for x in ("tidal_forcing", "tidal_potential_forcing",
                                                   "topographic_wave_drag")):
        _tide_inputs(case)
    if config.get("config_use_variable_drag"):
        lo, hi = (0.02, 0.035) if kind == "mannings" else (1.0e-3, 5.0e-3)
        f["bottomDrag"] = lo + (hi - lo) * rs.random_sample(n)
    if config.get("config_use_vegetation_drag"):
        f["vegetationMask"] = rs.randint(0, 2, n).astype(np.int32)
        f["vegetationHeight"] = 0.2 + 2.8 * rs.random_sample(n)
        f["vegetationDiameter"] = 0.002 + 0.02 * rs.random_sample(n)
        f["vegetationDensity"] = 50.0 + 950.0 * rs.random_sample(n)
        f["vegetationDensity"][::5] = 0.0
        f["vegetationManning"] = rs.random_sample(n)


def _owned(n: int) -> int:
    """The owned ones among ``n`` cells: about seven tenths."""
    return n - 3 * n // (10 * HALOS) * HALOS


def _halo_tables(case: dict) -> None:
    """A block with halo cells: about the last three tenths of the cells, with
    their edges and vertices, lie in its halo layers (one more layer of edges
    and vertices than of cells, as MPAS's block creator gives them). The
    driver's exchanges do nothing and the port makes none, so the owned part
    is linked to itself alone (``_owned``): its words are the step's, and a
    halo row's show how far each loop runs."""
    m, d = case["pools"]["mesh"], case["dims"]
    nc, owned = d["nCells"], _owned(d["nCells"])
    for kind, each, layers in (("Cells", 1, HALOS), ("Edges", 3, HALOS + 1), ("Vertices", 2, HALOS + 1)):
        first, halo = each * owned, each * (nc - owned)
        m[f"n{kind}Array"] = np.array([first + halo * i // layers for i in range(layers + 1)], np.int32)
        m[f"n{kind}Solve"] = first


def _sunk_cell(case: dict, depth: float) -> None:
    """Cell 1's layers thinned by one factor so that its column top (the
    sum of its thicknesses less the bottom depth, the split-implicit init's
    new SSH) sits ``depth`` m below the surface, with the SSH there too:
    below -10 m, ocn_time_integration_si_init linearizes the solver about the
    bottom depth alone (ismf = 0)."""
    m, st = case["pools"]["mesh"], case["pools"]["state"]
    h = st["layerThickness"]
    lo, hi = int(m["minLevelCell"][0]) - 1, int(m["maxLevelCell"][0])
    bottom = float(m["bottomDepth"][0])
    h[0, lo:hi] *= (bottom - depth) / float(np.sum(h[0, lo:hi]))
    st["ssh"][0] = -depth


def _one_level_cells(case: dict, every: int) -> None:
    """Every ``every``-th cell keeps only its top level, before
    :func:`_e3sm_mesh` rederives the edges' and vertices' levels."""
    m, st = case["pools"]["mesh"], case["pools"]["state"]
    nc = case["dims"]["nCells"]
    m["maxLevelCell"] = np.array(m["maxLevelCell"])
    m["maxLevelCell"][:nc:every] = 1
    last = np.asarray(m["maxLevelCell"])
    m["bottomDepth"] = np.array(m["bottomDepth"])
    m["bottomDepth"][:nc:every] = st["layerThickness"][:nc:every, 0]
    top = np.min(last[np.asarray(m["cellsOnEdge"]) - 1], axis=1)
    dry = np.arange(1, case["dims"]["nVertLevels"] + 1)[None, :] > top[:, None]
    for name in ("normalVelocity", "normalVelocity@2", "normalBaroclinicVelocity", "normalBaroclinicVelocity@2"):
        st[name] = np.where(dry, 0.0, st[name])


def _zero_outside(case: dict) -> None:
    """Zeros where E3SM's step reads outside the water
    (:mod:`woof.hex.mpas_ocean_e3sm.outside_columns`): below each cell's and
    each edge's last level, and in row nCells+1."""
    m, st, f = case["pools"]["mesh"], case["pools"]["state"], case["pools"]["forcing"]
    level = np.arange(1, case["dims"]["nVertLevels"] + 1)[None, :]
    for pool, name, last in ((st, "layerThickness", m["maxLevelCell"]), (st, "normalVelocity", m["maxLevelEdgeTop"])):
        pool[name] = np.where(level > np.asarray(last)[:, None], 0.0, pool[name])
    for pool, name in ((st, "layerThickness"), (st, "layerThickness@2"), (f, "windStressZonal"),
                       (f, "windStressMeridional")):
        if np.ndim(pool.get(name)):
            pool[name] = np.array(pool[name])
            pool[name][-1] = 0.0


def _consistent_cell_edges(case: dict, owned: int | None = None) -> None:
    """Each cell's edges are the edges it is on (cellsOnEdge's order, at
    most maxEdges), its neighbours the edges' other cells (the missing cell
    across a land edge); a new vertex slot gets a drawn vertex. The random
    mesh's edgesOnCell are drawn apart from cellsOnEdge, which E3SM's Redi
    loops cannot run on (:func:`woof.hex.mpas_ocean_e3sm.redi.check_mesh`).
    A stream of its own, so no other input moves."""
    m, d = case["pools"]["mesh"], case["dims"]
    nc, ne, nv = d["nCells"], d["nEdges"], d["nVertices"]
    rs = np.random.RandomState(case["seed"] + 31)
    cells_on_edge = np.asarray(m["cellsOnEdge"])
    n_edges, edges, neighbours = m["nEdgesOnCell"], m["edgesOnCell"], m["cellsOnCell"]
    vertices = m["verticesOnCell"]
    me = edges.shape[1]
    for c in range(nc):
        mine = [e for e in range(ne) if c + 1 in cells_on_edge[e]][:me]
        old = int(n_edges[c])
        n_edges[c] = len(mine)
        edges[c] = ne + 1
        neighbours[c] = nc + 1
        for i, e in enumerate(mine):
            c1, c2 = (int(x) for x in cells_on_edge[e])
            edges[c, i] = e + 1
            neighbours[c, i] = c2 if c1 == c + 1 else c1
        if len(mine) > old:
            lo, hi = (0, nv) if owned is None else (0, 2 * owned) if c < owned else (2 * owned, nv)
            vertices[c, old:len(mine)] = rs.randint(lo + 1, hi + 1, len(mine) - old)
        vertices[c, len(mine):] = nv + 1


def _btr_dt(dt: float, n_btr: int) -> str:
    seconds = dt / n_btr
    if seconds != int(seconds):
        raise ValueError(f"dt {dt} over {n_btr} subcycles is not whole seconds")
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def rounded_pools(pools: dict) -> dict:
    """The pools with every binary64 array and scalar rounded to binary32."""
    return {pool: {k: v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype == np.float64
                   else np.float32(v) if isinstance(v, np.float64) else v for k, v in fields.items()}
            for pool, fields in pools.items()}


def _rounded(case: dict) -> dict:
    """The RKIND 4 case: the r8 case with every real input rounded once to
    binary32 (the driver rounds the options, which the stream carries at r8)."""
    return {**case, "precision": "r4", "pools": rounded_pools(case["pools"])}


def make_case(name: str, v842_name: str, overrides: dict, precision: str = "r8") -> dict:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    if precision == "r4":
        return _rounded(make_case(name, v842_name, overrides))
    row = next(r for r in _v842.CASES if r[0] == v842_name)
    if overrides.get("_n_cells"):  # the v8.4.2 case's mesh drawn at another size (same seed)
        row = (row[0], row[1], int(overrides["_n_cells"]), *row[3:])
    if overrides.get("_halos"):  # and the owned cells linked among themselves
        row = (*row[:4], {**row[4], "_owned": _owned(row[2])})
    case = _v842.make_case(*row, precision=precision)
    case["name"], case["seed"] = name, row[1]
    v842cfg = case["config"]
    types = registry_types()
    config = registry_defaults()
    for key, value in v842cfg.items():
        if key in types:
            config[key] = _PY[types[key]](value)
    config.update(E3SM_BASE)
    if v842cfg.get("config_use_implicit_bottom_drag"):
        config["config_implicit_constant_bottom_drag_coeff"] = float(v842cfg["config_implicit_bottom_drag_coeff"])
    dt = case["dt"]
    config["config_dt"] = _btr_dt(dt, 1)
    config["config_btr_dt"] = _btr_dt(dt, int(v842cfg["nBtrSubcycles"]))
    config.update({k: v for k, v in overrides.items() if not k.startswith("_")})
    owned = _owned(case["dims"]["nCells"]) if overrides.get("_halos") else None
    if overrides.get("_cell_edges"):
        _consistent_cell_edges(case, owned)
    if overrides.get("_one_level_cells"):
        _one_level_cells(case, int(overrides["_one_level_cells"]))
    if overrides.get("_min_levels"):
        _deepen(case, int(overrides["_min_levels"]))
    _e3sm_mesh(case, config, owned)
    _physical_inputs(case, config)
    if overrides.get("_sunk_cell"):
        _sunk_cell(case, float(overrides["_sunk_cell"]))
    if overrides.get("_halos"):
        _halo_tables(case)
    if overrides.get("_wetting_factor"):  # a drawn wettingVelocityFactor (a stream of its own)
        factor = case["pools"]["diagnostics"]["wettingVelocityFactor"]
        factor[:] = overrides["_wetting_factor"] * np.random.RandomState(case["seed"] + 67).random_sample(factor.shape)
    if config["config_vert_advection_method"] == "remap":
        state = case["pools"]["state"]
        for level in ("layerThicknessLag", "layerThicknessLag@2"):
            state[level] = 1.01 * np.asarray(state["layerThickness"])
    if overrides.get("_zero_outside"):
        _zero_outside(case)
    if overrides.get("_keep"):  # the fields the fixture keeps (a large case's)
        case["keep"] = tuple(overrides["_keep"])
    # the v8.4.2 case's own options ride along; no E3SM routine reads them
    case["config"] = {**{k: v for k, v in v842cfg.items() if k not in types}, **config}
    case["v842_case"] = v842_name
    return case


#: what E3SM reads that the v8.4.2 table lacks: ocn_meshCreate's mesh
#: (ocn_mesh holds every array it reads), the reference profile
#: ocn_meshVertCoordInit writes
E3SM_FIELDS = (
    ("mesh", "maxEdges2", DIM, ()), ("mesh", "nVertLevelsP1", DIM, ()),
    *(("mesh", n, INT, ("C1",)) for n in ("minLevelCell", "indexToCellID")),
    *(("mesh", n, INT, ("E1",)) for n in ("minLevelEdgeTop", "minLevelEdgeBot", "indexToEdgeID")),
    *(("mesh", n, INT, ("V1",)) for n in ("minLevelVertexTop", "minLevelVertexBot", "indexToVertexID")),
    ("mesh", "cellMask", INT, ("L", "C1")), ("mesh", "vertexMask", INT, ("L", "V1")),
    ("mesh", "boundaryEdge", INT, ("L", "E1")), ("mesh", "boundaryVertex", INT, ("L", "V1")),
    *(("mesh", n, REAL, ("C1",)) for n in ("xCell", "yCell", "zCell", "fCell", "meshDensity", "distanceToCoast")),
    *(("mesh", n, REAL, ("E1",)) for n in ("latEdge", "lonEdge", "xEdge", "yEdge", "zEdge")),
    *(("mesh", n, REAL, ("V1",)) for n in ("latVertex", "lonVertex", "xVertex", "yVertex", "zVertex")),
    ("mesh", "edgeTangentVectors", REAL, (3, "E1")), ("mesh", "edgeNormalVectors", REAL, (3, "E1")),
    ("mesh", "localVerticalUnitVectors", REAL, (3, "C1")), ("mesh", "cellTangentPlane", REAL, (3, 2, "C1")),
    ("verticalMesh", "refLayerThickness", REAL, ("L",)), ("verticalMesh", "refZMid", REAL, ("L",)),
    ("diagnostics", "index_vertNonLocalFluxTemp", DIM, ()),
)
#: E3SM's diagnostics the v8.4.2 table lacks (ocn_diagnostics_variables_init
#: points its module arrays at them): (pool, name, kind, shape, packages)
#: from Registry.xml; a field whose packages are all off is absent
E3SM_PACKAGED = (
    ("forcing", "forcingTimeIncrement", REAL, (), 'forwardMode'),
    ("diagnostics", "indexBoundaryLayerDepth", REAL, ('C1',), 'forwardMode;analysisMode'),
    ("diagnostics", "wettingVelocityFactor", REAL, ('L', 'E1'), 'forwardMode'),
    ("diagnostics", "layerThicknessCellWetDry", REAL, ('L', 'C1'), 'forwardMode'),
    ("diagnostics", "sshCellWetDry", REAL, ('C1',), 'forwardMode'),
    ("diagnostics", "slopeTriadUp", REAL, ('L', 2, 'E1'), 'forwardMode;analysisMode'),
    ("diagnostics", "slopeTriadDown", REAL, ('L', 2, 'E1'), 'forwardMode;analysisMode'),
    ("diagnostics", "limiterUp", REAL, ('L', 2, 'E1'), 'forwardMode;analysisMode'),
    ("diagnostics", "limiterDown", REAL, ('L', 2, 'E1'), 'forwardMode;analysisMode'),
    ("diagnostics", "cGMphaseSpeed", REAL, ('E1',), 'gm'),
    ("diagnostics", "gmStreamFuncTopOfEdge", REAL, ('LP1', 'E1'), 'forwardMode;analysisMode'),
    ("diagnostics", "GMStreamFuncX", REAL, ('LP1', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "GMStreamFuncY", REAL, ('LP1', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "GMStreamFuncZ", REAL, ('LP1', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "GMStreamFuncZonal", REAL, ('LP1', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "GMStreamFuncMeridional", REAL, ('LP1', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "mleVelocityZonal", REAL, ('L', 'C1'), 'gm;submeso'),
    ("diagnostics", "mleVelocityMeridional", REAL, ('L', 'C1'), 'gm;submeso'),
    ("diagnostics", "eddyVelocityX", REAL, ('L', 'C1'), 'gm;submeso'),
    ("diagnostics", "eddyVelocityY", REAL, ('L', 'C1'), 'gm;submeso'),
    ("diagnostics", "eddyVelocityZ", REAL, ('L', 'C1'), 'gm;submeso'),
    ("diagnostics", "GMBolusVelocityZonal", REAL, ('L', 'C1'), 'gm;submeso'),
    ("diagnostics", "GMBolusVelocityMeridional", REAL, ('L', 'C1'), 'gm;submeso'),
    ("diagnostics", "normalMLEvelocity", REAL, ('L', 'E1'), 'submeso'),
    ("diagnostics", "vertMLEBolusVelocityTop", REAL, ('LP1', 'C1'), 'submeso'),
    ("diagnostics", "layerThicknessEdgeDrag", REAL, ('L', 'E1'), 'forwardMode;analysisMode'),
    ("diagnostics", "layerThicknessEdgeFlux", REAL, ('L', 'E1'), 'forwardMode;analysisMode'),
    ("diagnostics", "layerThicknessEdgeMean", REAL, ('L', 'E1'), 'forwardMode;analysisMode'),
    ("diagnostics", "vertDiffPassiveTopOfCell", REAL, ('LP1', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "transportVelocityX", REAL, ('L', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "transportVelocityY", REAL, ('L', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "transportVelocityZ", REAL, ('L', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "transportVelocityZonal", REAL, ('L', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "transportVelocityMeridional", REAL, ('L', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "bulkRichardsonNumber", REAL, ('L', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "bulkRichardsonNumberBuoy", REAL, ('L', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "bulkRichardsonNumberShear", REAL, ('L', 'C1'), 'forwardMode;analysisMode'),
    ("diagnostics", "surfaceBuoyancyForcing", REAL, ('C1',), 'forwardMode;analysisMode'),
    ("diagnostics", "surfaceFrictionVelocity", REAL, ('C1',), 'forwardMode;analysisMode'),
    ("diagnostics", "daysSinceStartOfSim", REAL, (), None),
    ("diagnostics", "Time", REAL, (), None),
    ("diagnostics", "Time_bnds", REAL, (2,), None),
    ("diagnostics", "surfaceFluxAttenuationCoefficientSubglacialRunoff", REAL, ('C1',), 'dataSubglacialRunoffFluxPKG'),
    ("diagnostics", "boundaryLayerDepth", REAL, ('C1',), None),
    ("diagnostics", "boundaryLayerDepthSmooth", REAL, ('C1',), None),
    ("diagnostics", "barotropicCoriolisTerm", REAL, ('E1',), 'semiImplicitTimePKG'),
    ("diagnostics", "betaEdge", REAL, ('E1',), None),
    ("diagnostics", "bottomLayerShortwaveTemperatureFlux", REAL, ('C1',), 'forwardMode;analysisMode'),
    ("diagnostics", "sshAdjustmentMask", INT, ('C1',), 'initMode'),
    ("diagnostics", "indMLD", INT, ('C1',), None),
    ("diagnostics", "dThreshMLD", REAL, ('C1',), None),
    ("diagnostics", "surfacePressure", REAL, ('C1',), None),
    ("diagnostics", "rx1InitSmoothingMask", INT, ('C1',), 'initMode'),
    ("diagnostics", "verticalStretch", REAL, ('L', 'C1'), 'initMode'),
    ("diagnostics", "CoriolisTermOld", REAL, ('L', 'E1'), 'splitAB2TimeIntegrator'),
    ("diagnostics", "RediHorizontalTaper", REAL, ('E1',), 'gm'),
    ("diagnostics", "RediKappa", REAL, ('E1',), 'gm'),
    ("diagnostics", "RediKappaSfcTaper", REAL, ('LP1', 'C1'), 'gm'),
    ("diagnostics", "RossbyRadius", REAL, ('E1',), 'gm'),
    ("diagnostics", "SIvec_ph0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_ph1", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_q0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_qh0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_r0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_r00", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_r1", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_rh0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_rh1", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_s0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_s1", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_sh0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_sh1", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_t0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_t1", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_v0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_w0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_w1", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_wh0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_wh1", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_y0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_z0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_z1", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_zh0", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("diagnostics", "SIvec_zh1", REAL, ('C1',), 'semiImplicitTimePKG'),
    ("state", "accumulatedFrazilIceMass", REAL, ('C1',), 'frazilIce'),
    ("state", "accumulatedFrazilIceSalinity", REAL, ('C1',), 'frazilIce'),
    ("state", "accumulatedLandIceFrazilMass", REAL, ('C1',), 'frazilIce'),
    ("state", "accumulatedLandIceHeat", REAL, ('C1',), 'landIceFluxesPKG;dataLandIceFluxesPKG'),
    ("state", "accumulatedLandIceMass", REAL, ('C1',), 'landIceFluxesPKG;dataLandIceFluxesPKG'),
    ("forcing", "areaIntegAnnMeanDataIcebergIceShelfFreshwaterFlux", REAL, (), 'scaledDISMFPKG;dataLandIceFluxesPKG'),
    ("forcing", "avgEffectiveDensityInLandIce", REAL, ('C1',), 'landIceCouplingPKG'),
    ("forcing", "avgLandIceFreshwaterFlux", REAL, ('C1',), None),
    ("forcing", "avgLandIceHeatFlux", REAL, ('C1',), None),
    ("forcing", "avgRemovedIceRunoffFlux", REAL, ('C1',), None),
    ("forcing", "avgRemovedIceRunoffHeatFlux", REAL, ('C1',), None),
    ("forcing", "avgRemovedRiverRunoffFlux", REAL, ('C1',), None),
    ("forcing", "avgThermalForcingAtZLevels", REAL, (1, 'C1'), 'landIceThermalForcing3DPKG'),  # nGlcZLevels: 1 (absent)
    ("forcing", "avgThermalForcingAtZLevelsMask", REAL, (1, 'C1'), 'landIceThermalForcing3DPKG'),  # nGlcZLevels: 1 (absent)
    ("forcing", "avgTotalFreshWaterTemperatureFlux", REAL, ('C1',), None),
    ("diagnostics", "bathy_stddev", REAL, ('E1',), 'topographicWaveDragPKG'),
    ("diagnostics", "bed_slope_edges", REAL, ('E1',), 'topographicWaveDragPKG'),
    ("forcing", "bottomDrag", REAL, ('C1',), 'variableBottomDragPKG'),
    ("swForcing", "chlorophyllData", REAL, ('C1',), 'variableShortwave'),
    ("swForcing", "clearSkyRadiation", REAL, ('C1',), 'variableShortwave'),
    ("forcing", "dataLandIceFreshwaterFlux", REAL, ('C1',), 'dataLandIceFluxesPKG'),
    ("forcing", "dataLandIceHeatFlux", REAL, ('C1',), 'dataLandIceFluxesPKG'),
    ("state", "effectiveDensityInLandIce", REAL, ('C1',), 'landIceCouplingPKG'),
    ("forcing", "ekeCorrection", REAL, ('E1',), None),
    ("forcing", "evapTemperatureFlux", REAL, ('C1',), None),
    ("forcing", "fractionAbsorbedSubglacialRunoff", REAL, ('L', 'C1'), 'dataSubglacialRunoffFluxPKG'),
    ("forcing", "frazilIceFreshwaterFlux", REAL, ('C1',), 'frazilIce'),
    ("forcing", "frazilLayerThicknessTendency", REAL, ('L', 'C1'), 'frazilIce'),
    ("forcing", "frazilSalinityTendency", REAL, ('L', 'C1'), 'frazilIce'),
    ("forcing", "frazilTemperatureTendency", REAL, ('L', 'C1'), 'frazilIce'),
    ("forcing", "glcZLevels", REAL, (1,), 'landIceThermalForcing3DPKG'),  # nGlcZLevels: 1 (absent)
    ("diagnostics", "globalRx1Max", REAL, (), 'initMode;debugDiagnosticsAMPKG'),
    ("diagnostics", "globalVerticalStretchMax", REAL, (), 'initMode'),
    ("diagnostics", "globalVerticalStretchMin", REAL, (), 'initMode'),
    ("diagnostics", "gmBolusKappa", REAL, ('E1',), 'gm'),
    ("diagnostics", "gmHorizontalTaper", REAL, ('E1',), 'gm'),
    ("diagnostics", "gmKappaScaling", REAL, ('LP1', 'E1'), 'gm'),
    ("diagnostics", "gradDensityEddy", REAL, ('L', 'E1'), 'gm;submeso'),
    ("forcing", "heatFluxToLandIce", REAL, ('C1',), 'landIceFluxesPKG'),
    ("forcing", "iceFraction", REAL, ('C1',), None),
    ("forcing", "icebergFreshWaterFlux", REAL, ('C1',), None),
    ("forcing", "icebergHeatFlux", REAL, ('C1',), 'activeTracersBulkRestoringPKG'),
    ("diagnostics", "landIceDraftForSsh", REAL, ('C1',), 'landIcePressurePKG'),
    ("forcing", "landIceFloatingFraction", REAL, ('C1',), 'landIcePressurePKG'),
    ("forcing", "landIceFloatingMask", INT, ('C1',), 'landIcePressurePKG'),
    ("forcing", "landIceFreshwaterFlux", REAL, ('C1',), 'landIceFluxesPKG;dataLandIceFluxesPKG'),
    ("forcing", "landIceFreshwaterFluxTotal", REAL, ('C1',), 'landIceFluxesPKG;dataLandIceFluxesPKG'),
    ("diagnostics", "landIceFrictionVelocity", REAL, ('C1',), 'landIceFluxesPKG'),
    ("forcing", "landIceHeatFlux", REAL, ('C1',), 'landIceFluxesPKG;dataLandIceFluxesPKG'),
    ("forcing", "landIceSurfaceTemperature", REAL, ('C1',), 'landIceFluxesPKG'),
    ("diagnostics", "latGradEdge", REAL, ('E1',), 'topographicWaveDragPKG'),
    ("state", "layerThicknessLag", REAL, ('L', 'C1'), 'verticalRemapPKG'),
    ("diagnostics", "lonGradEdge", REAL, ('E1',), 'topographicWaveDragPKG'),
    ("forcing", "lowSalinityFrazilIce", REAL, ('C1',), 'frazilIce'),
    ("diagnostics", "normalCoeffTWD", REAL, ('E1',), 'tidalPotentialForcingPKG'),
    ("diagnostics", "normalVelocityTendOld", REAL, ('L', 'E1'), 'splitAB2TimeIntegrator'),
    ("diagnostics", "pgf_sal", REAL, ('C1',), 'tidalPotentialForcingPKG'),
    ("forcing", "rainTemperatureFlux", REAL, ('C1',), None),
    ("diagnostics", "rediLimiterCount", INT, ('L', 'C1'), 'gm'),
    ("forcing", "removedIceRunoffFlux", REAL, ('C1',), 'thicknessBulkPKG;activeTracersBulkRestoringPKG'),
    ("forcing", "removedRiverRunoffFlux", REAL, ('C1',), 'thicknessBulkPKG'),
    ("forcing", "runningMeanRemovedIceRunoff", REAL, (), 'scaledDISMFPKG'),
    ("diagnostics", "rx1Cell", REAL, ('L', 'C1'), 'initMode'),
    ("diagnostics", "rx1Edge", REAL, ('L', 'E1'), 'initMode'),
    ("diagnostics", "rx1MaxCell", REAL, ('C1',), 'initMode;debugDiagnosticsAMPKG'),
    ("diagnostics", "rx1MaxEdge", REAL, ('E1',), 'initMode'),
    ("diagnostics", "salinitySurfaceRestoringTendency", REAL, ('C1',), 'activeTracersSurfaceRestoringPKG'),
    ("forcing", "seaIceTemperatureFlux", REAL, ('C1',), None),
    ("forcing", "sshSubcycleCurWithTides", REAL, ('C1',), 'tidalPotentialForcingPKG;tidalForcing'),
    ("forcing", "sshSubcycleNewWithTides", REAL, ('C1',), 'tidalPotentialForcingPKG;tidalForcing'),
    ("forcing", "stokesDriftMeridional", REAL, ('L', 'C1'), 'activeWavePKG'),
    ("forcing", "stokesDriftMeridionalWavenumber", REAL, (1, 'C1'), 'activeWavePKG'),  # nStokesDriftWavenumbers: 1 (absent)
    ("forcing", "stokesDriftSurfaceMeridional", REAL, ('C1',), 'activeWavePKG'),
    ("forcing", "stokesDriftSurfaceZonal", REAL, ('C1',), 'activeWavePKG'),
    ("forcing", "stokesDriftZonal", REAL, ('L', 'C1'), 'activeWavePKG'),
    ("forcing", "stokesDriftZonalWavenumber", REAL, (1, 'C1'), 'activeWavePKG'),  # nStokesDriftWavenumbers: 1 (absent)
    ("forcing", "subglacialRunoffFlux", REAL, ('C1',), 'dataSubglacialRunoffFluxPKG'),
    ("mesh", "subgridCellBathymetryMin", REAL, ('C1',), 'subgridWetDryPKG'),
    ("mesh", "subgridEdgeBathymetryMean", REAL, ('E1',), 'subgridWetDryPKG'),
    ("mesh", "subgridEdgeBathymetryMin", REAL, ('E1',), 'subgridWetDryPKG'),
    ("mesh", "subgridLayerThicknessDebug", REAL, ('C1',), 'subgridWetDryPKG'),
    ("mesh", "subgridSshCellTableRange", REAL, (3, 'C1'), 'subgridWetDryPKG'),
    ("mesh", "subgridSshEdgeTableRange", REAL, (3, 'E1'), 'subgridWetDryPKG'),
    ("mesh", "subgridSshVertexTableRange", REAL, (3, 'V1'), 'subgridWetDryPKG'),
    ("mesh", "subgridVertexBathymetryMean", REAL, ('V1',), 'subgridWetDryPKG'),
    ("mesh", "subgridVertexBathymetryMin", REAL, ('V1',), 'subgridWetDryPKG'),
    ("mesh", "subgridWetFractionCellTable", REAL, (1, 'C1'), 'subgridWetDryPKG'),  # nSubgridTableLevels: 1 (absent)
    ("mesh", "subgridWetFractionEdgeTable", REAL, (1, 'E1'), 'subgridWetDryPKG'),  # nSubgridTableLevels: 1 (absent)
    ("mesh", "subgridWetFractionVertexTable", REAL, (1, 'V1'), 'subgridWetDryPKG'),  # nSubgridTableLevels: 1 (absent)
    ("mesh", "subgridWetVolumeCellTable", REAL, (1, 'C1'), 'subgridWetDryPKG'),  # nSubgridTableLevels: 1 (absent)
    ("mesh", "subgridWetVolumeEdgeTable", REAL, (1, 'E1'), 'subgridWetDryPKG'),  # nSubgridTableLevels: 1 (absent)
    ("mesh", "subgridWetVolumeVertexTable", REAL, (1, 'V1'), 'subgridWetDryPKG'),  # nSubgridTableLevels: 1 (absent)
    ("forcing", "surfaceThicknessFluxSubglacialRunoff", REAL, ('C1',), 'dataSubglacialRunoffFluxPKG'),
    ("diagnostics", "tangentialCoeffTWD", REAL, ('E1',), 'tidalPotentialForcingPKG'),
    ("diagnostics", "temp_twd", REAL, ('E1',), 'tidalPotentialForcingPKG'),
    ("forcing", "tidalBCValue", REAL, ('C1',), 'tidalForcing'),
    ("forcing", "tidalInputMask", REAL, ('C1',), 'tidalForcing'),
    ("forcing", "tidalLayerThicknessTendency", REAL, ('L', 'C1'), 'tidalForcing'),
    ("forcing", "tidalPotentialConstituentAmplitude", REAL, (8,), 'tidalPotentialForcingPKG'),  # maxTidalConstituents
    ("forcing", "tidalPotentialConstituentAstronomical", REAL, (8,), 'tidalPotentialForcingPKG'),  # maxTidalConstituents
    ("forcing", "tidalPotentialConstituentFrequency", REAL, (8,), 'tidalPotentialForcingPKG'),  # maxTidalConstituents
    ("forcing", "tidalPotentialConstituentLoveNumbers", REAL, (8,), 'tidalPotentialForcingPKG'),  # maxTidalConstituents
    ("forcing", "tidalPotentialConstituentNodalAmplitude", REAL, (8,), 'tidalPotentialForcingPKG'),  # maxTidalConstituents
    ("forcing", "tidalPotentialConstituentNodalPhase", REAL, (8,), 'tidalPotentialForcingPKG'),  # maxTidalConstituents
    ("forcing", "tidalPotentialConstituentType", INT, (8,), 'tidalPotentialForcingPKG'),  # maxTidalConstituents
    ("forcing", "tidalPotentialEta", REAL, ('C1',), 'forwardMode'),
    ("forcing", "tidalPotentialLatitudeFunction", REAL, ('C1', 3), 'tidalPotentialForcingPKG'),
    ("diagnostics", "topDrag", REAL, ('E1',), 'landIceFluxesPKG;dataLandIceFluxesPKG'),
    ("diagnostics", "topDragMagnitude", REAL, ('C1',), 'landIceFluxesPKG;dataLandIceFluxesPKG'),
    ("diagnostics", "topo_buoyancy_N1B", REAL, ('E1',), 'topographicWaveDragPKG'),
    ("diagnostics", "topo_buoyancy_N1V", REAL, ('E1',), 'topographicWaveDragPKG'),
    ("diagnostics", "topo_rinv", REAL, ('E1',), 'topographicWaveDragPKG'),
    ("diagnostics", "topographicWaveDrag", REAL, ('E1',), 'tidalPotentialForcingPKG'),
    ("forcing", "totalFreshWaterTemperatureFlux", REAL, ('C1',), None),
    ("diagnostics", "upwindFactor", REAL, ('E1',), None),
    ("forcing", "vegetationDensity", REAL, ('C1',), 'vegetationDragPKG'),
    ("forcing", "vegetationDiameter", REAL, ('C1',), 'vegetationDragPKG'),
    ("forcing", "vegetationHeight", REAL, ('C1',), 'vegetationDragPKG'),
    ("forcing", "vegetationManning", REAL, ('C1',), 'vegetationDragPKG'),
    ("forcing", "vegetationMask", INT, ('C1',), 'vegetationDragPKG'),
    ("diagnostics", "velocityTidalRMS", REAL, ('C1',), 'landIceFluxesPKG'),
    ("forcing", "windSpeed10m", REAL, ('C1',), None),
    ("swForcing", "zenithAngle", REAL, ('C1',), 'variableShortwave'),
)


def package_active(packages: str | None, config: dict) -> bool:
    """Whether a Registry field is allocated: no package, or any of its
    packages on, as ocn_setup_packages (mpas_ocn_core_interface.F) sets them."""
    if not packages:
        return True
    c = config.get
    integrator = c("config_time_integrator")
    land_ice = c("config_land_ice_flux_mode", "off")
    switches = {
        "forwardMode": True, "analysisMode": False, "initMode": False,
        "splitTimeIntegrator": integrator in ("split_explicit", "unsplit_explicit", "split_implicit",
                                              "split_explicit_ab2"),
        "semiImplicitTimePKG": integrator == "split_implicit",
        "splitAB2TimeIntegrator": integrator == "split_explicit_ab2",
        "thicknessFilter": bool(c("config_use_freq_filtered_thickness")),
        "thicknessBulkPKG": bool(c("config_use_bulk_thickness_flux")),
        "windStressBulkPKG": bool(c("config_use_bulk_wind_stress")),
        "variableBottomDragPKG": bool(c("config_use_variable_drag")),
        "tracerBudget": bool(c("config_compute_active_tracer_budgets")),
        "variableShortwave": c("config_sw_absorption_type") == "ohlmann00",
        "landIcePressurePKG": land_ice in ("pressure_only", "data", "standalone", "coupled"),
        "dataLandIceFluxesPKG": land_ice == "data",
        "landIceFluxesPKG": land_ice in ("standalone", "coupled"),
        "landIceCouplingPKG": land_ice == "coupled",
        "landIceThermalForcing3DPKG": c("config_glc_thermal_forcing_coupling_mode") == "3d",
        "dataSubglacialRunoffFluxPKG": c("config_subglacial_runoff_mode", "off") == "data",
        "frazilIce": bool(c("config_use_frazil_ice_formation")),
        "tidalForcing": bool(c("config_use_tidal_forcing")),
        "tidalPotentialForcingPKG": bool(c("config_use_tidal_potential_forcing")),
        "vegetationDragPKG": bool(c("config_use_vegetation_drag")),
        "topographicWaveDragPKG": bool(c("config_use_topographic_wave_drag")),
        "gm": bool(c("config_use_GM") or c("config_use_Redi")),
        "submeso": bool(c("config_submesoscale_enable")),
        "timeVaryingAtmosphericForcingPKG": bool(c("config_use_time_varying_atmospheric_forcing")),
        "timeVaryingLandIceForcingPKG": bool(c("config_use_time_varying_land_ice_forcing")),
        "gotmPKG": bool(c("config_use_gotm")),
        "verticalRemapPKG": c("config_vert_advection_method") == "remap",
        "activeWavePKG": bool(c("config_use_active_wave")),
        "subgridWetDryPKG": bool(c("config_use_subgrid_wetting_drying")),
        "scaledDISMFPKG": bool(c("config_scale_dismf_by_removed_ice_runoff")),
        "scaledSFWFPKG": bool(c("config_use_precip_scaling")),
        "activeTracersPKG": bool(c("config_use_activeTracers", True)),
        "activeTracersBulkRestoringPKG": bool(c("config_use_activeTracers_surface_bulk_forcing")),
        "activeTracersSurfaceRestoringPKG": bool(c("config_use_activeTracers_surface_restoring")),
        "debugDiagnosticsAMPKG": False,
    }
    for name in packages.split(";"):
        if name not in switches:
            raise KeyError(f"package {name} has no switch here")
        if switches[name]:
            return True
    return False


#: MPAS's halo tables at config_num_halos = 3: nHalos+1 cell counts, nHalos+2
#: edge and vertex counts (the v8.4.2 table's four entries each are one short)
HALOS = 3
_HALO_TABLES = {"nCellsArray": (HALOS + 1,), "nEdgesArray": (HALOS + 2,), "nVerticesArray": (HALOS + 2,)}
FIELDS = (tuple((p, n, k, _HALO_TABLES.get(n, s) if k == DIMS else s) for p, n, k, s in _v842.FIELDS)
          + E3SM_FIELDS + tuple(row[:4] for row in E3SM_PACKAGED))
#: the remap's second time level, streamed only when it is on (the other cases' bytes stay)
REMAP_FIELDS = (("state", "layerThicknessLag@2", REAL, ("L", "C1")),)


#: the active tracers' own forcing subpools, in the stream of the cases that
#: switch each on only (so no other case's stream moves)
TRACER_FORCING_FIELDS = {
    "surface_restoring": (
        ("tracersSurfaceRestoringFields", "activeTracersPistonVelocity", REAL, ("T", "C1")),
        ("tracersSurfaceRestoringFields", "activeTracersSurfaceRestoringValue", REAL, ("T", "C1"))),
    "interior_restoring": (
        ("tracersInteriorRestoringFields", "activeTracersInteriorRestoringRate", REAL, ("T", "L", "C1")),
        ("tracersInteriorRestoringFields", "activeTracersInteriorRestoringValue", REAL, ("T", "L", "C1"))),
    "exponential_decay": (("tracersExponentialDecayFields", "activeTracersExponentialDecayRate", REAL, ("T",)),),
    "idealAge_forcing": (("tracersIdealAgeFields", "activeTracersIdealAgeMask", REAL, ("T", "C1")),),
    "ttd_forcing": (("tracersTTDFields", "activeTracersTTDMask", REAL, ("T", "C1")),),
}


#: and, with CVMix only, the Langmuir number and the absent fields its
#: routines ask the pools for
CVMIX_FIELDS = (
    ("forcing", "langmuirNumber", REAL, ("C1",)), ("forcing", "significantWaveHeight", REAL, ("C1",)),
    ("tracersSurfaceFlux", "activeTracersSurfaceFluxSubglacialRunoff", REAL, ("T", "C1")),
)

_LAND_ICE_INDICES = (("index_landIceBoundaryLayerTemperature", 1), ("index_landIceBoundaryLayerSalinity", 2),
                     ("index_landIceHeatTransferVelocity", 1), ("index_landIceSaltTransferVelocity", 2),
                     ("index_landIceInterfaceTemperature", 1), ("index_landIceInterfaceSalinity", 2))


def land_ice_fields(config: dict) -> tuple:
    """What the land-ice and runoff cases stream beside :data:`FIELDS`: the
    second time levels, the var_arrays and their indices."""
    mode = str(config.get("config_land_ice_flux_mode", "off")).strip()
    rows = []
    if mode != "off":
        rows += [("forcing" if "Interface" in name else "diagnostics", name, DIM, ()) for name, _ in _LAND_ICE_INDICES]
        # absent (not drawn) without landIceFluxesPKG, but asked for
        rows += [("diagnostics", "landIceBoundaryLayerTracers", REAL, (2, "C1")),
                 ("diagnostics", "landIceTracerTransferVelocities", REAL, (2, "C1"))]
    if mode in ("standalone", "coupled"):
        rows.append(("forcing", "landIceInterfaceTracers", REAL, (2, "C1")))
    if mode in ("standalone", "coupled", "data"):
        rows += [("state", f"accumulatedLandIce{x}@2", REAL, ("C1",)) for x in ("Mass", "Heat")]
    if mode == "coupled":
        rows += [("state", "effectiveDensityInLandIce@2", REAL, ("C1",)),
                 ("forcing", "avgLandIceBoundaryLayerTracers", REAL, (2, "C1")),
                 ("forcing", "avgLandIceTracerTransferVelocities", REAL, (2, "C1"))]
    if str(config.get("config_subglacial_runoff_mode", "off")).strip() == "data":
        rows.append(("tracersSurfaceFlux", "activeTracersSurfaceFluxSubglacialRunoff", REAL, ("T", "C1")))
    return tuple(rows)


#: the frazil's second time levels, streamed only when it is on
FRAZIL_FIELDS = tuple(("state", f"accumulated{x}@2", REAL, ("C1",)) for x in (
    "FrazilIceMass", "FrazilIceSalinity", "LandIceFrazilMass"))


def fields(case: dict) -> tuple:
    config, own = case["config"], FIELDS
    if config.get("config_use_active_wave"):
        partitions = config.get("config_n_stokes_drift_wavenumber_partitions", 6)
        own = tuple((pool, name, kind, (partitions, "C1") if name.endswith("alWavenumber") else shape)
                    for pool, name, kind, shape in FIELDS)
    return (own + (REMAP_FIELDS if config.get("config_vert_advection_method") == "remap" else ())
            + tuple(row for ending, rows in TRACER_FORCING_FIELDS.items()
                    if config.get("config_use_activeTracers_" + ending) for row in rows)
            + (tuple(row for row in CVMIX_FIELDS if row[1] not in {r[1] for r in land_ice_fields(config)})
               if config.get("config_use_cvmix") else ()) + land_ice_fields(config)
            + (FRAZIL_FIELDS if config.get("config_use_frazil_ice_formation") else ()))


def _claim_kites(m: dict, rs: np.random.RandomState, owned: int | None = None) -> None:
    """Give every (cell, vertex-on-cell) pair a cellsOnVertex slot naming the
    cell, so ocn_meshSignIndexFields finds a kite for each (the random
    connectivity rarely does; an unmatched kite index stays 0, which the
    diagnostics would read out of bounds).  A vertex whose slots are all
    taken is swapped for one with a free slot (on the same side of the first
    ``owned`` cells' vertices, where given)."""
    nec, voc, cov = m["nEdgesOnCell"], m["verticesOnCell"], m["cellsOnVertex"]
    nv1, vd = cov.shape
    owner = np.zeros((nv1, vd), np.int32)  # 0: free
    order = rs.permutation(nv1 - 1)
    # the cells' claimed vertices and the first vertex in `order` with a free
    # slot (slots are only ever taken, so that position only moves forward)
    claimed: list[set] = [set() for _ in range(len(nec) - 1)]
    first_spare = 0
    spares = order
    for c in range(len(nec) - 1):
        if owned is not None and c in (0, owned):
            first_spare, spares = 0, order[(order < 2 * owned) == (c < owned)]
        for i in range(int(nec[c])):
            v = int(voc[c, i]) - 1
            if v in claimed[c]:
                continue
            free = np.flatnonzero(owner[v] == 0)
            if not len(free):
                while first_spare < len(spares) and not (owner[spares[first_spare]] == 0).any():
                    first_spare += 1
                mine = min(claimed[c]) if claimed[c] else None
                v = mine if mine is not None else (int(spares[first_spare]) if first_spare < len(spares) else None)
                if v is None:
                    raise ValueError("no free vertex slot for a kite")
                voc[c, i] = v + 1
                if mine is not None:
                    continue
                free = np.flatnonzero(owner[v] == 0)
            j = int(free[0])
            owner[v, j] = c + 1
            cov[v, j] = c + 1
            claimed[c].add(v)


def _deepen(case: dict, levels: int) -> None:
    """Give every column ``levels`` or more, its bed lowered by what that adds."""
    m, h = case["pools"]["mesh"], case["pools"]["state"]["layerThickness"]
    m["maxLevelCell"], m["bottomDepth"] = np.array(m["maxLevelCell"]), np.array(m["bottomDepth"])
    for cell in np.flatnonzero(m["maxLevelCell"][: case["dims"]["nCells"]] < levels):
        m["bottomDepth"][cell] += h[cell, int(m["maxLevelCell"][cell]):levels].sum()
        m["maxLevelCell"][cell] = levels


def _e3sm_mesh(case: dict, config: dict, owned: int | None = None) -> None:
    """The case's mesh as ocn_meshCreate leaves it (so the oracle's
    rederivation changes nothing the stream gives) and E3SM's extra fields."""
    from woof.hex.mpas_ocean_e3sm import mesh as e3mesh

    pools, d = case["pools"], case["dims"]
    m, vm = pools["mesh"], pools.setdefault("verticalMesh", {})
    nc, ne, nv, nl = d["nCells"], d["nEdges"], d["nVertices"], d["nVertLevels"]
    real = np.float64
    rs = np.random.RandomState(case["seed"] + 7)
    _claim_kites(m, rs, owned)
    # v8.4.2's columns all start at the top level
    m["minLevelCell"] = np.ones(nc + 1, np.int32)
    # MPAS's block creator gives edges and vertices one halo layer more than
    # cells (nEdgesArray(nHalos+2)); E3SM's split step reads
    # nEdgesHalo(config_num_halos+1), past the end of a nHalos+1 table
    nh = int(config["config_num_halos"])
    if nh != HALOS:
        raise ValueError(f"the stream's halo tables are sized for config_num_halos = {HALOS}, not {nh}")
    m["nCellsArray"] = np.full(nh + 1, nc, np.int32)
    m["nEdgesArray"] = np.full(nh + 2, ne, np.int32)
    m["nVerticesArray"] = np.full(nh + 2, nv, np.int32)
    # the dummy cell's area as ocn_meshCreate leaves it, before the scaling
    # reads it: the stream is then a fixed point of the oracle's rederivation
    m["areaCell"] = np.array(m["areaCell"])
    m["areaCell"][-1] = e3mesh.DUMMY_AREA
    e3mesh.mesh_create(m, vm, config, nl)
    kite = m["kiteIndexOnCell"]
    for c in range(nc):
        if (kite[c, :int(m["nEdgesOnCell"][c])] == 0).any():
            raise ValueError(f"cell {c + 1} has a vertex without a kite")
    m["maxEdges2"], m["nVertLevelsP1"] = d["maxEdges2"], nl + 1
    pools["diagnostics"]["index_vertNonLocalFluxTemp"] = 1
    config["diagnostics:xtime"] = config["config_start_time"]
    config["diagnostics:simulationStartTime"] = config["config_start_time"]
    m["indexToCellID"] = np.arange(1, nc + 2, dtype=np.int32)
    m["indexToEdgeID"] = np.arange(1, ne + 2, dtype=np.int32)
    m["indexToVertexID"] = np.arange(1, nv + 2, dtype=np.int32)

    def uniform(lo, hi, shp):
        return lo + (hi - lo) * rs.random_sample(shp)

    radius = EARTH_RADIUS
    for where, n in (("Cell", nc), ("Edge", ne), ("Vertex", nv)):
        lat = m["latCell"] if where == "Cell" else uniform(-1.4, 1.4, n + 1)
        lon = m["lonCell"] if where == "Cell" else uniform(0.0, 6.28, n + 1)
        m[f"lat{where}"], m[f"lon{where}"] = np.asarray(lat, real), np.asarray(lon, real)
        # Cartesian positions drawn, not computed from lat/lon: the inputs
        # stay word-identical on every host (no libm)
        for axis in "xyz":
            m[f"{axis}{where}"] = uniform(-radius, radius, n + 1)
    m["fCell"] = uniform(-1.4e-4, 1.4e-4, nc + 1)
    m["meshDensity"] = np.ones(nc + 1, real)
    m["distanceToCoast"] = uniform(0.0, 1.0e6, nc + 1)
    m["edgeTangentVectors"] = uniform(-1.0, 1.0, (ne + 1, 3))
    m["edgeNormalVectors"] = uniform(-1.0, 1.0, (ne + 1, 3))
    m["localVerticalUnitVectors"] = uniform(-1.0, 1.0, (nc + 1, 3))
    m["cellTangentPlane"] = uniform(-1.0, 1.0, (nc + 1, 2, 3))
    # case["config"] is still the v8.4.2 case's here (make_case merges after)
    # (a planar case may name a radius: the GM closures' beta divides by it)
    config.setdefault("mesh:sphere_radius", radius if case["config"].get("mesh:on_a_sphere") else 0.0)

    # E3SM's own diagnostics: absent with their packages off; the ones the
    # step reads before it writes them get a state's values, the rest prior
    # words the step overwrites or keeps
    for pool, name, kind, fshape, packages in E3SM_PACKAGED:
        if not package_active(packages, config):
            # the stream has no absent scalar: a package-off scalar is 0
            value = np.array(0.0, real) if fshape == () else None
        elif name == "wettingVelocityFactor":
            value = np.zeros(_stream.shape(case, fshape), real)  # no wetting and drying
        elif name == "indMLD":
            value = np.ones(_stream.shape(case, fshape), np.int32)
        elif name == "gmKappaScaling":
            value = np.ones(_stream.shape(case, fshape), real)  # Registry's default_value, 1.0
        elif kind == INT:
            value = rs.randint(0, 2, _stream.shape(case, fshape)).astype(np.int32)
        elif fshape == ():
            value = np.array(0.0, real)
        else:
            value = uniform(-1.0, 1.0, _stream.shape(case, fshape))
        pools.setdefault(pool, {})[name] = value


#: ocn_meshCreate alone (the driver's "mesh" mode): (name, split case it
#: starts from, config overrides)
MESH_CASES = (
    ("e3sm_mesh_stretching", "e3sm_split_defaults", {"config_vert_coord_movement": "uniform_stretching"}),
    ("e3sm_mesh_fixed", "e3sm_split_defaults", {"config_vert_coord_movement": "fixed"}),
    # plan E2c: the reference-cell-width scaling, on positive scrambled areas
    # (the dummy cell's among them, so every edge's scaling is finite)
    ("e3sm_mesh_ref_cell_width", "e3sm_split_defaults", {**REFWIDTH_BASE, "_positive_area": True}),
    # plan S2b: the mesh-density scaling, densities 0.02 to 1 (16x in cell
    # width): the maximum from maxval(meshDensity) with the dummy cell's word
    # 0 (MPAS's fill), and a given maximum below the densest cells (scalings
    # above and below one) with a drawn dummy word
    ("e3sm_mesh_density", "e3sm_split_defaults", {"config_hmix_scaleWithMesh": True, "_density": "zero_dummy"}),
    ("e3sm_mesh_density_given_max", "e3sm_split_defaults", {
        "config_hmix_scaleWithMesh": True, "config_maxMeshDensity": 0.6, "_density": "drawn"}),
)

#: every field ocn_meshCreate writes
MESH_DERIVED = ("minLevelCell", "minLevelEdgeTop", "minLevelEdgeBot", "minLevelVertexTop", "minLevelVertexBot",
                "maxLevelEdgeTop", "maxLevelEdgeBot", "maxLevelVertexTop", "maxLevelVertexBot", "edgeMask",
                "cellMask", "vertexMask", "boundaryEdge", "boundaryCell", "boundaryVertex", "edgeSignOnCell",
                "edgeSignOnVertex", "kiteIndexOnCell", "meshScalingDel2", "meshScalingDel4",
                "refBottomDepthTopOfCell", "vertCoordMovementWeights", "areaCell")
#: the mesh cases' fixture fields (``pool/name``, as the oracle's outputs)
MESH_OUTPUTS = (*(f"mesh/{name}" for name in MESH_DERIVED), "verticalMesh/refLayerThickness",
                "verticalMesh/refZMid")


def make_mesh_case(name: str, split_name: str, overrides: dict, precision: str = "r8") -> dict:
    """A split case's inputs with the fields ocn_meshCreate derives scrambled
    (so each word the oracle returns is one that routine wrote), columns that
    start below the top (minLevelCell in 1..maxLevelCell), and the kites left
    as the random connectivity gives them (unmatched ones stay 0)."""
    row = next(r for r in CASES if r[0] == split_name)
    case = _v842.make_case(*next(r for r in _v842.CASES if r[0] == row[1]), precision=precision)
    split = make_case(*row, precision=precision)
    rs = np.random.RandomState(split["seed"] + 11)
    m = split["pools"]["mesh"]
    # the unclaimed connectivity
    m["cellsOnVertex"] = case["pools"]["mesh"]["cellsOnVertex"]
    m["verticesOnCell"] = case["pools"]["mesh"]["verticesOnCell"]
    mlc = np.asarray(m["maxLevelCell"])
    m["minLevelCell"] = np.array([rs.randint(1, max(int(k), 1) + 1) for k in mlc], np.int32)
    for field in MESH_DERIVED:
        if field == "minLevelCell":
            continue
        old = np.asarray(m[field])
        if old.dtype.kind == "i":
            m[field] = rs.randint(-3, 4, old.shape).astype(old.dtype)
        else:
            m[field] = (rs.random_sample(old.shape) - 0.5).astype(old.dtype)
    if overrides.get("_positive_area"):
        m["areaCell"] = 1.5e8 + 6.5e8 * rs.random_sample(np.shape(m["areaCell"]))
    if overrides.get("_density"):
        m["meshDensity"] = 0.02 + 0.98 * rs.random_sample(np.shape(m["meshDensity"]))
        if overrides["_density"] == "zero_dummy":
            m["meshDensity"][-1] = 0.0
    vm = split["pools"]["verticalMesh"]
    for field in ("refLayerThickness", "refZMid"):
        vm[field] = rs.random_sample(np.shape(vm[field]))
    split["config"].update({k: v for k, v in overrides.items() if not k.startswith("_")})
    # columns that start below the top no longer sum to bottomDepth: the
    # check only logs (an error the stubs stop on), so it is off
    split["config"]["config_check_ssh_consistency"] = False
    split["name"] = name
    return split


def mesh_cases(precision: str = "r8") -> list[dict]:
    return [make_mesh_case(*row, precision=precision) for row in MESH_CASES]


def mesh_create_host(case: dict) -> dict[str, np.ndarray]:
    """The host port's ocn_meshCreate on a mesh case: the fields it writes,
    keyed as the oracle's outputs."""
    import copy

    from woof.hex.mpas_ocean_e3sm import mesh as e3mesh

    pools = copy.deepcopy(case["pools"])
    e3mesh.mesh_create(pools["mesh"], pools["verticalMesh"], case["config"], case["dims"]["nVertLevels"])
    return {key: np.asarray(pools[key.split("/")[0]][key.split("/")[1]]) for key in MESH_OUTPUTS}


#: the cases the RKIND 4 oracle runs: each integrator that compiles at
#: RKIND 4 and each option family, not every r8 variant
R4_CASES = (
    "e3sm_split_defaults", "e3sm_ab2_defaults", "e3sm_rk4_defaults", "e3sm_ab2_upwind_submeso",
    "e3sm_gm_eden_greatbatch_submeso", "e3sm_gm_redi_rossby", "e3sm_redi_limiter", "e3sm_split_ssh2",
    "e3sm_split_cold_start", "e3sm_ztilde_split_restore_iter3", "e3sm_rk4_gm_redi",
)


def cases(precision: str = "r8") -> list[dict]:
    if precision == "r4":
        return [make_case(*row, precision="r4") for row in CASES if row[0] in R4_CASES]
    return [make_case(*row, precision=precision) for row in CASES]


#: cases run again on a block with halo cells (:func:`_halo_tables`): the
#: land-ice, frazil and tide options under each integrator. In a file of
#: their own and out of :data:`CASES`, as a halo row's words are E3SM's only
#: until its next exchange
HALO_CASES = ("e3sm_landice_jenkins_split", "e3sm_landice_advdiff_ab2", "e3sm_landice_coupled_si",
              "e3sm_landice_isomip_rk4", "e3sm_frazil_open_split", "e3sm_frazil_porous_ab2", "e3sm_frazil_kpp_si",
              "e3sm_frazil_land_ice_rk4", "e3sm_tide_potential_lgf_split", "e3sm_tide_direct_potential_zae_split",
              "e3sm_tide_source_jsl_ab2", "e3sm_tide_source_si", "e3sm_tide_direct_potential_lgf_rk4")
HALO_FILE = "oracle-r8-halo.npz"


def halo_case(name: str) -> dict:
    """The case ``name`` on a block with halo cells; keeps the state, the
    forcing and the land-ice diagnostics."""
    _, v842_name, overrides = next(row for row in CASES if row[0] == name)
    case = make_case(f"{name}_halo", v842_name, {**overrides, "_halos": True})
    case["keep"] = tuple(f"{pool}/{field}" for pool, field, *_ in fields(case)
                         if (pool == "state" and field.endswith("@2")) or pool in ("tracers", "forcing")
                         or field.startswith(("landIce", "topDrag")))
    return case


def owned_rows(case: dict, value: np.ndarray) -> np.ndarray:
    """The rows of the cells, edges or vertices the block owns."""
    m, d = case["pools"]["mesh"], case["dims"]
    for kind in ("Cells", "Edges", "Vertices"):
        if value.ndim and value.shape[0] in (d[f"n{kind}"], d[f"n{kind}"] + 1):
            return value[:int(m[f"n{kind}Array"][0])]
    return value


def input_bytes(case: dict) -> bytes:
    return _stream.input_bytes(fields(case), case)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    return _stream.read_outputs(fields(case), raw, case)


word_mismatches = _stream.word_mismatches


def load_fixture(precision: str = "r8") -> dict[str, dict[str, np.ndarray]]:
    """The r8 fixture files' cases, or the r4 one's (:func:`fixture_file`)."""
    out = _tend.load_fixture(precision, FIXTURE_DIR)
    if precision == "r4":
        return out
    for first in (W04_FIRST, W03_FIRST, LAND_ICE_FIRST, FRAZIL_FIRST, TIDE_FIRST, LATITUDE_FIRST, WAVE_FIRST):
        with np.load(FIXTURE_DIR / fixture_file(first, precision)) as npz:
            for key in npz.files:
                name, field = key.split("/", 1)
                out.setdefault(name, {})[field] = npz[key]
    return out


#: the cases from each of these on are in a file of their own, so adding a
#: case does not rewrite the 15 MB of the earlier ones
W04_FIRST, W03_FIRST = "e3sm_split_cold_start", "e3sm_bulk_jerlov"
LAND_ICE_FIRST, FRAZIL_FIRST = "e3sm_landice_jenkins_split", "e3sm_frazil_open_split"
TIDE_FIRST, LATITUDE_FIRST = "e3sm_tide_potential_lgf_split", "e3sm_latitude_background_split"
WAVE_FIRST = "e3sm_theory_wave_lwf16_split"


def fixture_file(name: str, precision: str = "r8") -> str:
    if precision == "r4":
        return "oracle-r4.npz"
    names = [row[0] for row in CASES]
    at = names.index(name) if name in names else -1  # a mesh case: the first file
    late = next((suffix for first, suffix in ((WAVE_FIRST, "-waves"), (LATITUDE_FIRST, "-latitude"), (TIDE_FIRST, "-tides"),
                                              (FRAZIL_FIRST, "-frazil"),
                                              (LAND_ICE_FIRST, "-landice"),
                                              (W03_FIRST, "-w03"), (W04_FIRST, "-w04"))
                 if at >= names.index(first)), "")
    return f"oracle-{precision}{late}.npz"


def measure(precision: str = "r8", reference: dict | None = None) -> dict[str, dict[str, int]]:
    from woof.hex.mpas_ocean_e3sm import split_step as e3

    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), e3.run_case, word_mismatches, reference)
