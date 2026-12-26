"""The umbrella over woof's corrections of WRF / MPAS quirks.

Every correction of a WRF 4.7.1 / MPAS v8.4.2 quirk that woof ports word
for word has its own named key. Since the upstream WOOF 1.1.7 sync the
corrections follow the physics mode (woof.correct_mode, ``physics.mode``):
in correct mode, the default, every one is on where its scheme runs; in
exact mode (``physics.mode = 'exact'``, the hex door's ``--physics-mode
exact``, an MPAS config dict's ``config_physics_mode = 'exact'``, or a
strict ``GPUWM_WRF_EXACT=1`` process) every one is off, so the run is
the oracle's arithmetic word for word. Parity gates run in exact mode.

The rules, the same on every route:

* Unset umbrella (the default): each correction takes the mode's value
  (correct: corrected; exact: WRF's / MPAS's), and a correction's own key,
  when set, wins: that is how one correction is turned off in correct
  mode, or on in exact mode.
* ``woof_quirk_corrections = 'all'`` / ``'none'``: every correction on /
  off whatever the mode. A key set the other way next to ``'all'`` is a
  conflict and is refused by name; next to ``'none'`` the key wins (that
  is how a single correction is run on its own).
* A correction is read only where its scheme runs (YSU's on a MYNN run,
  the MALI statistics' on a run without them, are inert). Where its
  scheme cannot carry it (YSU's with BEP/BEM, Noah's with a WRF-Hydro
  coupling, the MPAS-Seaice ``ice_velocity_at_cell`` without the
  velocity solver's pools) it stays off; the WRF route's run receipt
  lists such a finding as uncorrected (woof.correct_mode.uncorrected).
* On the WRF route the RunConfig keys are correct-mode findings FQ1-FQ13, FQ16-FQ23, FQ24, FQ25, FQ26, FQ28, FQ29, FQ31 and FQ33
  of woof.correct_mode: their defaults are ``CORRECT_KEYS_DEFAULT``,
  exact mode authors them off with every other correct-mode key, and the
  checkpoint echo binds one only where it is on and read.
* Each route's umbrella reaches the keys that route carries. The hex
  door's ``--quirk-corrections`` sets its own flag only: the RunConfig
  corrections (GF's, YSU's) are not hex flags. Where a hex route's
  drivers do not carry the undriven-species rule (the MPAS suite route,
  local time stepping, partial nest, the partitioned same-host executor)
  it stays off there, as a scheme the run does not carry. The MPAS-Seaice
  corrections are names, not keys: under ``'none'`` the ones named in
  ``woof_v842_corrections`` still apply, which is how a subset is run.

:data:`CORRECTIONS` is the ledger: one row per correction, with the route
and key that carries it. tests/test_quirk_corrections.py holds the code's
corrections, README.md and docs/public/CONFIGURATION.md to it, and checks
that exact mode turns every one off.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from woof import correct_mode as _correct_mode

#: The umbrella's key on every route (RunConfig field, MPAS config dicts,
#: and the hex door's ``--quirk-corrections``).
UMBRELLA = "woof_quirk_corrections"
#: Its values: 'none' and 'all' (unset, the default, follows the physics mode).
UMBRELLA_VALUES = ("none", "all")
#: The physics-mode key of the MPAS config dicts (MPAS's namelist spelling,
#: as MPAS-A's &nhyd_model config_physics_mode): 'correct' or 'exact'.
MODE_KEY = "config_physics_mode"

#: the routes, and where each carries its keys
ROUTES = {
    "wrf": "RunConfig field (TOML [shared] / [[domain]])",
    "hex": "woof.hex.forecast_door flag",
    "mpas_ocean": "MPAS-Ocean configs dict",
    "mali": "MALI (mpas_ice) config dict",
    "mpas_seaice": "MPAS-Seaice column configs['woof_v842_corrections'] name",
    "mpas_seaice_velocity": "MPAS-Seaice velocity solver set-up name (timestep basis_corrections / weak_corrections)",
}


@dataclass(frozen=True)
class QuirkCorrection:
    """One correction: ``key`` on ``route`` takes ``corrected`` in correct
    mode (and under 'all'); ``exact`` is the word-exact value, taken in
    exact mode (and under 'none').

    ``active`` (WRF route only) says whether a run carries the scheme:
    it takes ``get(name)``, the run's value of RunConfig field ``name``."""

    key: str
    route: str
    exact: object
    corrected: object
    scheme: str
    summary: str
    active: Callable[[Callable[[str], object]], bool] | None = field(default=None, compare=False, repr=False)


CORRECTIONS: tuple[QuirkCorrection, ...] = (
    # WRF route (woof.config.RunConfig)
    QuirkCorrection(
        "gf_deep_rain_evaporation_booking", "wrf", False, True, "cu_physics = 3",
        "Grell-Freitas deep rain no longer counts the downdraft evaporation it returns to vapour",
        active=lambda get: int(get("cu_physics")) == 3),
    QuirkCorrection(
        "ysu_surface_heat_exner", "wrf", False, True, "bl_pbl_physics = 1",
        "YSU takes the surface heat flux as HFX/pi(1), so the column gets HFX rather than HFX*pi",
        active=lambda get: int(get("bl_pbl_physics")) == 1),
    QuirkCorrection(
        "mynn_sfclay_psih_zolzt", "wrf", False, True, "sf_sfclay_physics = 5, mynn_sfclay_variant = wrf_461",
        "the MYNN surface layer's 2 m / 10 m heat profile is integrated from zt/L, as its log term is",
        # the gsl_wrf39 fork integrates from z0/L throughout: nothing to correct
        active=lambda get: int(get("sf_sfclay_physics")) == 5 and get("mynn_sfclay_variant") == "wrf_461"),
    QuirkCorrection(
        "noah_smc_floor_booking", "wrf", False, True, "sf_surface_physics = 2",
        "Noah's 0.02 soil-moisture floor takes the water it adds from the layer below, or RUNOFF3",
        active=lambda get: int(get("sf_surface_physics")) == 2),
    QuirkCorrection(
        "thompson_rain_snow_closure", "wrf", False, True, "mp_physics = 8, 28 or 38",
        "Thompson's rain-snow collection below 0 C makes graupel from what rain and snow lose after their limiters",
        active=lambda get: int(get("mp_physics")) in (8, 28, 38)),
    QuirkCorrection(
        "rrtmg_lw_model_top", "wrf", False, True, "ra_lw_physics = 4, ra_rrtmg_variant = rrtmg_legacy",
        "WRF's RRTMG longwave keeps the model-top interface and top layer temperatures when it matches the standard profile above the model top",
        # RTE+RRTMGP is another implementation: nothing to correct
        active=lambda get: (int(get("ra_physics") if int(get("ra_lw_physics")) == -1
                                else get("ra_lw_physics")) == 4
                            and get("ra_rrtmg_variant") == "rrtmg_legacy")),
    QuirkCorrection(
        "thompson_lamc_updated_rc", "wrf", False, True, "mp_physics = 28 or 38",
        "Thompson's cloud-water mass/number balance forms the cloud slope from the updated cloud mass, not the entry mass",
        active=lambda get: int(get("mp_physics")) in _correct_mode.THOMPSON_CLOUD_BALANCE_MP),
    QuirkCorrection(
        "noah_land_ice_rain_runoff", "wrf", False, True, "sf_surface_physics = 2, land-ice points",
        "Noah books the liquid rain that falls on land ice as surface runoff, where WRF's glacial arm drops it",
        active=lambda get: int(get("sf_surface_physics")) == 2),
    QuirkCorrection(
        "noah_snow_series_conductivity", "wrf", False, True, "sf_surface_physics = 2, snow-covered land points",
        "Noah blends the series snow-soil conductivity into the soil heat flux, where WRF computes it and uses the arithmetic mean",
        active=lambda get: int(get("sf_surface_physics")) == 2),
    QuirkCorrection(
        "mynn_sfclay_q2_land_cap", "wrf", False, True, "sf_sfclay_physics = 5, mynn_sfclay_variant = wrf_461",
        "the MYNN surface layer caps its 2 m mixing ratio at 1.05 times the lowest level over land only, as the surface driver does, not over water",
        # the gsl_wrf39 fork is another source: nothing to correct
        active=lambda get: int(get("sf_sfclay_physics")) == 5 and get("mynn_sfclay_variant") == "wrf_461"),
    QuirkCorrection(
        "kf_capped_downdraft_rain_floor", "wrf", False, True, "cu_physics = 1, 10 or 11",
        "Kain-Fritsch, KF-CuP and MSKF floor the capped downdraft's precipitation flux at zero, so convective rain is never negative",
        active=lambda get: int(get("cu_physics")) in (1, 10, 11)),
    QuirkCorrection(
        "diff_metrics_seam_slope", "wrf", False, True, "diff_opt = 1 or 2",
        "the diffusion metrics take the true terrain slope at a periodic axis's seam on the top w level, "
        "where WRF keeps a cold zero",
        active=lambda get: int(get("diff_opt")) in (1, 2)),
    QuirkCorrection(
        "pd_adv_west_courant", "wrf", False, True, "moist_adv_opt = 1, specified or nested",
        "the positive-definite transport's west face of a bounded x axis forms its Courant number "
        "in every other face's order, ru*dt/dx/mu, not WRF's (ru/mu)*dt/dx",
        active=lambda get: int(get("moist_adv_opt")) == 1),
    QuirkCorrection(
        "eps_deng_w_factor", "wrf", False, True, "shcu_physics = 5 under multi_perturb = 1 and pert_deng",
        "WRF-Solar EPS's Deng hook perturbs w with pert_deng_w on the way in, as it divides on the way "
        "out, not with the theta factor pert_deng_t",
        active=lambda get: (int(get("shcu_physics")) == 5 and int(get("multi_perturb")) == 1
                            and bool(get("pert_deng")))),
    QuirkCorrection(
        "rhs_ph_specified_x_fourth", "wrf", False, True, "h_sca_adv_order = 5 or 6, specified or nested",
        "rhs_ph gives a forced domain's x mass columns 2 and nx-3 the fourth-order geopotential advection "
        "y's rows get, where WRF gives them none",
        active=lambda get: int(get("h_sca_adv_order") or 0) in (5, 6)),
    QuirkCorrection(
        "afwa_ptype_cloud_top_intent", "wrf", False, True, "afwa_ptype_opt = 1",
        "AFWA precipitation type takes the cloud top at the first moist level from the top (rh > 80 and not "
        "already saturated), where WRF's .and./.eqv. precedence re-takes it at every level that is not a "
        "saturated continuation",
        active=lambda get: int(get("afwa_ptype_opt") or 0) == 1),
    QuirkCorrection(
        "rrtm_lw_cold_cloud_ice", "wrf", False, True, "ra_lw_physics = 1",
        "RRTM longwave radiates a scheme's cold cloud (WSM3, Eta Ferrier: no F_QI) as the ice its re-phasing "
        "branch meant, where WRF overwrites that ice with the zero dummy QI3D and radiates no cold cloud",
        active=lambda get: int(get("ra_physics") if int(get("ra_lw_physics")) == -1
                               else get("ra_lw_physics")) == 1),
    QuirkCorrection(
        "diff_6th_rate_per_second", "wrf", False, True, "diff_6th_opt = 1 or 2",
        "the sixth-order filter's factor is composed over WRF's step guideline (6 s per km), holding its "
        "damping per second fixed, where WRF's per-step fraction damps as 1/dt",
        active=lambda get: int(get("diff_6th_opt") or 0) in (1, 2)),
    QuirkCorrection(
        "wdm7_rain_fall_conserves_water", "wrf", False, True, "mp_physics = 26 with wdm7_version = \"wrf_481\"",
        "WDM7's rain fall hands each level the rain the level above gave up, where WRF 4.8.1 caps it by "
        "what that level still holds and loses the rest",
        active=lambda get: int(get("mp_physics") or 0) == 26 and get("wdm7_version") == "wrf_481"),
    QuirkCorrection(
        "nest_keeps_parent_ice", "wrf", False, True, "mp_physics = 1 or 4 on a nest (nested = true)",
        "a two-way Kessler nest leaves its Thompson parent's ice alone, and a WSM5 nest its parent's graupel and "
        "hail, with the parent's microphysics held on the columns it feeds back, where the zero of a species it "
        "lacks was written over the parent's",
        active=lambda get: int(get("mp_physics") or 0) in (1, 4) and bool(get("nested")) and bool(get("moist"))),
    QuirkCorrection(
        "bioemi_ket_added_once", "wrf", False, True, "bio_emiss_opt = 1 (RADM2, RADM2SORG)",
        "WRF-Chem's simple Guenther biogenics add RADM2's ket flux once, where WRF's add_biogenics adds it in "
        "its common block and again in its CRIMECH block",
        active=lambda get: int(get("bio_emiss_opt") or 0) == 1),
    QuirkCorrection(
        "thompson_warm_rime_to_rain", "wrf", False, True, "mp_physics = 8, 28 or 38",
        "Thompson's snow and graupel collecting cloud water at or above 0 C send it to rain (WRF's dt > 120 s "
        "branch at every dt) instead of frozen mass that melts with Lf cooling it never released",
        active=lambda get: int(get("mp_physics")) in (8, 28, 38)),
    QuirkCorrection(
        "noahmp_dvic_defined_start", "wrf", False, True, "sf_surface_physics = 4 with opt_run = 8",
        "Noah-MP's dynamic VIC runoff starts the depth its first saturation-excess call reads at MIN(I_MAX - I_0, "
        "DP), the value the sibling branch sets, where WRF reads an unassigned local",
        active=lambda get: int(get("sf_surface_physics") or 0) == 4 and int(get("opt_run") or 3) == 8),
    QuirkCorrection(
        "noahmp_dvic_capacity_base_floor", "wrf", False, True, "sf_surface_physics = 4 with opt_run = 8",
        "Noah-MP's dynamic VIC runoff floors its iteration-3 infiltration-curve base at 0, where WRF raises a "
        "negative base and the column's surface runoff turns NaN",
        active=lambda get: int(get("sf_surface_physics") or 0) == 4 and int(get("opt_run") or 3) == 8),
    QuirkCorrection(
        "noahmp_dvic_i0_moisture_floor", "wrf", False, True, "sf_surface_physics = 4 with opt_run = 8",
        "Noah-MP's dynamic VIC runoff floors the top-layer moisture its infiltration capacity is computed from at 0, "
        "where WRF raises a negative relative moisture to a fractional power and the column's runoff turns NaN",
        active=lambda get: int(get("sf_surface_physics") or 0) == 4 and int(get("opt_run") or 3) == 8),
    QuirkCorrection(
        "gf_thin_layer_downdraft", "wrf", False, True, 'cu_physics = 3 with cu_gf_version = "gfl_873b414"',
        "Grell-Freitas scales the downdraft's profile with a constant that does not overflow where WRF's gamma "
        "function does and returns NaN tendencies on thin layers",
        active=lambda get: int(get("cu_physics") or 0) == 3 and get("cu_gf_version") == "gfl_873b414"),
    QuirkCorrection(
        "temf_calm_exchange_floor", "wrf", False, True, 'sf_sfclay_physics = 10',
        "the TEMF surface layer's exchange coefficients take the velocity scale with its 0.01 m/s floor, where "
        "WRF floors only the carried value and still air gives zero coefficients and NaN over land",
        active=lambda get: int(get("sf_sfclay_physics") or 0) == 10),
    QuirkCorrection(
        "morrison_aero_vapour_limit", "wrf", False, True, 'mp_physics = 40',
        "aerosol-aware Morrison scales ice nucleation and deposition to the vapour a cell holds where they "
        "would take more, where WRF leaves vapour negative in very cold air",
        active=lambda get: int(get("mp_physics") or 0) == 40),
    # hex (MPAS) regional route
    QuirkCorrection(
        "undriven_species_boundary", "hex", "free", "wrf-flow-dependent", "regional mesh (--lbc-dir)",
        "the microphysics species the boundary stream does not drive take WRF's flow-dependent "
        "specified zone"),
    # MPAS-Ocean v8.4.2
    QuirkCorrection(
        "woof_land_ice_isomip_freezing_salinity", "mpas_ocean", "boundary_layer_temperature",
        "boundary_layer_salinity", "ISOMIP land-ice fluxes",
        "the ISOMIP freezing point takes the boundary layer's salinity, not its temperature"),
    QuirkCorrection(
        "woof_bottom_drag_dry_edges", "mpas_ocean", "refuse", "skip", "bottom drag / Rayleigh bottom friction",
        "no bottom drag on a dry edge (maxLevelEdgeTop = 0) instead of v8.4.2's level-0 read (refused)"),
    QuirkCorrection(
        "woof_rayleigh_bottom_friction", "mpas_ocean", "v842", "corrected", "config_Rayleigh_bottom_friction",
        "Rayleigh bottom friction uses config_Rayleigh_bottom_damping_coeff whenever it is on"),
    QuirkCorrection(
        "woof_redi_k33", "mpas_ocean", "v842", "kappa", "config_use_Redi",
        "Redi's vertical diffusion adds config_Redi_kappa * k33 (a diffusivity), not the bare slope k33"),
    QuirkCorrection(
        "woof_kpp_surface_flux_time_level", "mpas_ocean", "level1", "current", "config_use_cvmix_kpp",
        "KPP's non-local surface fluxes read the active tracers at the current time level, not at time "
        "level 1 (finding FQ14)"),
    QuirkCorrection(
        "woof_exponential_decay", "mpas_ocean", "v842", "rate", "config_use_<group>_exponential_decay",
        "the exponential decay tendency is -h * tracer * rate, not -h * tracer * exp(-rate)"),
    QuirkCorrection(
        "woof_ideal_age_mask", "mpas_ocean", "v842", "surface", "config_use_<group>_idealAge_forcing",
        "the ideal-age mask resets the top layer only (the Registry's surface mask), not every level"),
    QuirkCorrection(
        "woof_del4_tensor_viscosity", "mpas_ocean", "v842", "corrected", "config_use_mom_del4_tensor",
        "the del4 tensor form leaves viscosity (m^2/s) to the Laplacian forms, as the plain del4 does, instead "
        "of adding its biharmonic coefficient (m^4/s) at every level, land levels included"),
    QuirkCorrection(
        "woof_land_ice_hj_transfer_velocity", "mpas_ocean", "v842", "friction_velocity",
        "config_land_ice_flux_formulation = 'HollandJenkins'",
        "the Holland and Jenkins transfer velocities are u*/(Gamma_turb + Gamma_mole) (m/s), as Holland and "
        "Jenkins (1999) (14), not v8.4.2's dimensionless 1/(Gamma_turb + Gamma_mole)"),
    QuirkCorrection(
        "woof_land_ice_hj99_advdiff", "mpas_ocean", "refuse", "run", "config_land_ice_flux_useHollandJenkinsAdvDiff",
        "the Holland and Jenkins advection-diffusion melt fluxes run with their freezing scratch fields, which "
        "v8.4.2 looks up under names its Registry does not declare and dereferences null (refused)"),
    QuirkCorrection(
        "woof_global_stats_land_ice_area", "mpas_ocean", "v842", "zero", "config_AM_globalStats_enable with "
        "config_land_ice_flux_mode 'standalone' or 'coupled'",
        "globalStats's land-ice averages and rms over no floating land ice are 0, not v8.4.2's 0/0 (NaN)"),
    QuirkCorrection(
        "woof_layer_volume_max", "mpas_ocean", "v842", "max", "config_AM_layerVolumeWeightedAverage_enable",
        "layerVolumeWeightedAverage's volume maxima are the maximum of the layer maxima, not v8.4.2's maximum of "
        "the layer minima"),
    QuirkCorrection(
        "woof_surface_velocity_edges", "mpas_ocean", "v842", "all", "every diagnostic solve",
        "normalVelocitySurfaceLayer is copied from the top level on every edge, not on the first nCells local "
        "edges only (v8.4.2 reassigns nEdges from nCellsArray above the copy)"),
    QuirkCorrection(
        "woof_mld_density_gradient_fallback", "mpas_ocean", "v842", "gradient",
        "config_AM_mixedLayerDepths_Dgradient",
        "mixedLayerDepths' density-gradient MLD of a column where the gradient never reaches the threshold is zTop at "
        "the largest smoothed gradient (as the temperature path), not v8.4.2's maxloc of the level-index column "
        "(always the deepest filled level)"),
    QuirkCorrection(
        "woof_mld_quadratic_endpoints", "mpas_ocean", "v842", "endpoints",
        "config_AM_mixedLayerDepths_interp_method = 2",
        "mixedLayerDepths' quadratic interpolation passes through both bracketing points, not v8.4.2's reversed "
        "right-hand side (the value of the deeper point at the shallower one and the reverse)"),
    QuirkCorrection(
        "woof_time_series_stats_first_window", "mpas_ocean", "v842", "reset",
        "config_AM_timeSeriesStatsCustom_enable",
        "timeSeriesStats' first window of a cold start starts at its first sample, not v8.4.2's accumulation onto "
        "the bootstrap copy of the field (min, max, sum and sos take in the input's words or a Registry default "
        "that the counter does not count)"),
    QuirkCorrection(
        "woof_time_series_stats_duration_truncation", "mpas_ocean", "v842", "duration",
        "config_AM_timeSeriesStatsCustom_duration_intervals longer than its repeat interval",
        "timeSeriesStats truncates a duration interval longer than its repeat interval to the repeat interval, as "
        "its warning says, not v8.4.2's setting of the repeat interval to the reset interval"),
    QuirkCorrection(
        "woof_time_series_stats_reset_xtime_end", "mpas_ocean", "v842", "end",
        "config_AM_timeSeriesStatsCustom_enable",
        "timeSeriesStats sets a window's xtime_end at its first sample too, not v8.4.2's previous window's "
        "xtime_end (or a blank) until the second sample"),
    # MPAS-Ocean, E3SM v3.2.0 (woof.hex.mpas_ocean_e3sm)
    QuirkCorrection(
        "woof_e3sm_framework_constants", "mpas_ocean", "e3sm", "r8", "E3SM v3.2.0 ocean (every step)",
        "the framework constants (gravity, pi, omega, rv) are read at double precision as written, not as "
        "E3SM's mpas_constants.F unsuffixed (binary32) literals widened to RKIND 8"),
    QuirkCorrection(
        "woof_e3sm_ri_unset_levels", "mpas_ocean", "e3sm", "fill", "E3SM v3.2.0 ocean (every diagnostic solve)",
        "a level of RiTopOfCell that no edge reaches (the top interface) keeps its fill value 100, instead of "
        "E3SM's 100 divided by the empty norm 1e-12 (1e14)"),
    QuirkCorrection(
        "woof_e3sm_vmix_bottom_interface", "mpas_ocean", "keep", "zero", "E3SM v3.2.0 ocean (every step)",
        "ocn_vmix_coefs zeroes the coefficients' bottom interface (level nVertLevels+1) with the rest, instead "
        "of leaving the previous value there (E3SM's loops stop at nVertLevels)"),
    QuirkCorrection(
        "woof_e3sm_eddy_mld_reference", "mpas_ocean", "carry", "column",
        "config_eddyMLD_use_old = .false. (E3SM v3.2.0 ocean)",
        "a column shallower than config_eddyMLD_reference_depth takes no reference level and density (its mixed "
        "layer is the whole column), instead of the previous column's that E3SM's fixed-depth mixed layer depth "
        "carries over"),
    QuirkCorrection(
        "woof_e3sm_ab2_filtered_thickness", "mpas_ocean", "e3sm", "filtered",
        "config_use_freq_filtered_thickness with 'split_explicit_ab2' (E3SM v3.2.0 ocean)",
        "split_explicit_ab2's recomputed thickness takes the high-frequency thickness, as the vertical transport "
        "of the tracer tendency did; E3SM leaves it out there, so the tracers are divided by another thickness"),
    QuirkCorrection(
        "woof_e3sm_redi_short_edges", "mpas_ocean", "refuse", "column", "config_use_Redi (E3SM v3.2.0 ocean)",
        "an edge whose cells share one level or none carries only the Redi triads inside the two columns; E3SM "
        "reads level 0 or below the bottom there, which exact mode refuses"),
    QuirkCorrection(
        "woof_e3sm_redi_one_level_edges", "mpas_ocean", "twice", "once", "config_use_Redi (E3SM v3.2.0 ocean)",
        "an edge with one level gets Redi's along-layer flux once, as every other level and MPAS v8.4.2 do; "
        "E3SM's top-level and bottom-level code both add it there"),
    QuirkCorrection(
        "woof_e3sm_frazil_skipped_columns", "mpas_ocean", "e3sm", "carry",
        "config_use_frazil_ice_formation (E3SM v3.2.0 ocean)",
        "a column the frazil routine skips keeps its accumulated frazil mass and salinity and has no frazil "
        "freshwater flux, and an open-ocean column keeps its under-ice frazil mass; E3SM leaves time level 2 "
        "unwritten, so the values of two steps before come back"),
    QuirkCorrection(
        "woof_e3sm_tidal_reference_day", "mpas_ocean", "e3sm", "calendar",
        "config_use_tidal_potential_forcing (E3SM v3.2.0 ocean)",
        "the tides' phases are the reference time's; E3SM adds one to a day of the year that starts at 1 already, "
        "so its Moon and Sun are a day ahead (M2's phase 24.4 degrees, 50 minutes)"),
    QuirkCorrection(
        "woof_e3sm_tidal_ssh", "mpas_ocean", "e3sm", "once",
        "config_use_tidal_potential_forcing with 'split_implicit', or with a 'direct' tidal boundary "
        "(E3SM v3.2.0 ocean)",
        "the tide acts once, as a gradient; E3SM's split-implicit step takes it out of the sea surface height "
        "itself, one and a half times in the second iteration, and out of the water column"),
    QuirkCorrection(
        "woof_e3sm_tidal_source_tracers", "mpas_ocean", "e3sm", "carry",
        "config_tidal_forcing_type = 'thickness_source' (E3SM v3.2.0 ocean)",
        "the tidal boundary's water comes and goes with its layer's tracers; E3SM's has none, so it freshens and "
        "cools the boundary on the rise and salts it on the fall"),
    QuirkCorrection(
        "woof_e3sm_wave_drag_depth", "mpas_ocean", "e3sm", "column",
        "config_use_topographic_wave_drag with more than one layer (E3SM v3.2.0 ocean)",
        "the wave drag's cut-off and 'ZAE' take the water column's depth; E3SM takes the top layer's thickness, "
        "which turns the drag off everywhere in a layered ocean"),
    QuirkCorrection(
        "woof_e3sm_frazil_melt_heat", "mpas_ocean", "e3sm", "close",
        "config_use_frazil_ice_formation (E3SM v3.2.0 ocean)",
        "frazil that melts again in its column gives back the latent heat it took and no more; E3SM adds its water's "
        "freezing point, which no term took out when it formed"),
    QuirkCorrection(
        "woof_e3sm_pp_background", "mpas_ocean", "e3sm", "keep",
        "PP shear mixing with CVMix (E3SM v3.2.0 ocean)",
        "nothing is taken out of the shear mixing; E3SM takes out a constant background it never had, which cancels "
        "the 'constant' one and can leave a negative diffusivity beside the others"),
    QuirkCorrection(
        "woof_e3sm_langmuir_calm", "mpas_ocean", "e3sm", "no waves",
        "config_cvmix_kpp_use_theory_wave with 'LF17' or 'RWHGK16' entrainment, or config_cvmix_kpp_use_active_wave "
        "(E3SM v3.2.0 ocean)",
        "a cell without friction velocity has no Langmuir turbulence; E3SM's Langmuir number is zero there, the "
        "unresolved shear not a number and a wave model's enhancement infinite"),
    QuirkCorrection(
        "woof_e3sm_gotm_redi", "mpas_ocean", "lost", "keep",
        "config_use_gotm with config_use_Redi (E3SM v3.2.0 ocean)",
        "Redi's implicit vertical term is added after GOTM's diffusivity; E3SM adds it first and GOTM then zeroes it"),
    QuirkCorrection(
        "woof_e3sm_gotm_surface", "mpas_ocean", "module", "zero",
        "config_use_gotm with a second-order closure (E3SM v3.2.0 ocean)",
        "the mixing coefficients at the surface itself are zero; E3SM's come from another column, the last deeper "
        "one GOTM ran (no solve reads them, the output does)"),
    QuirkCorrection(
        "woof_e3sm_gotm_length", "mpas_ocean", "negative", "layer",
        "config_use_gotm with len_scale_method = 6 (E3SM v3.2.0 ocean)",
        "a parcel's rise that GOTM makes negative, where a layer is thicker than those the parcel crossed before it, "
        "ends inside that layer, where its energy is used up; E3SM's length is the root of a negative number there"),
    QuirkCorrection(
        "woof_e3sm_gotm_length_search", "mpas_ocean", "gotm", "energy",
        "config_use_gotm with len_scale_method = 6 (E3SM v3.2.0 ocean)",
        "the distances a parcel can rise and sink both end where its energy is used up, or with the last layer; E3SM's rise leaves out the "
        "layer it ends in, and its search downwards has the wrong sign and starts one layer too low, so that in "
        "stable water it runs almost to the bottom"),
    QuirkCorrection(
        "woof_e3sm_filter_btr_tend", "mpas_ocean", "e3sm", "column",
        "config_filter_btr_mode with 'RK4' (E3SM v3.2.0 ocean)",
        "RK4's filtered velocity tendency loses its thickness-weighted mean over the whole column; E3SM's sums "
        "leave out the top level and start at the bottom one, which they then count twice"),
    QuirkCorrection(
        "woof_e3sm_outside_columns", "mpas_ocean", "given", "fill",
        "a start whose velocity holds E3SM's fill below the sea bed (E3SM v3.2.0 ocean)",
        "the -1e34 that E3SM's start-up writes below both cells of an edge is set to zero before the first step; "
        "E3SM's vorticity reads it where the bed steps down, and every velocity becomes NaN"),
    # MALI v8.4.2
    QuirkCorrection(
        "woof_sgh_init_mask", "mali", "v842", "corrected", "config_SGH",
        "the subglacial hydrology's initial ocean pressure reads the computed cell mask"),
    QuirkCorrection(
        "woof_enthalpy_advection_units", "mali", "v842", "corrected", "enthalpy solver with advection",
        "advected enthalpy converts temperatures in Celsius, as the thermal solver does"),
    QuirkCorrection(
        "woof_simple_velocity_bed", "mali", "v842", "corrected", "simple velocity solver",
        "the simple velocity solver keeps the input bed (no circular-shelf test-case bed)"),
    QuirkCorrection(
        "woof_statistics_extrema", "mali", "v842", "ice", "global statistics",
        "the statistics' extrema are taken over ice only"),
    QuirkCorrection(
        "woof_analysis_empty", "mali", "v842", "corrected", "global/regional stats analysis members",
        "means and minimum thickness over no ice report 0, not NaN or the sentinel"),
    # MPAS-Seaice v8.4.2 column (woof_v842_corrections names)
    QuirkCorrection(
        "set_sfcflux_order", "mpas_seaice", False, True, "config_calc_surface_temperature = .false.",
        "set_sfcflux gets its coupled fluxes in its own order"),
    QuirkCorrection(
        "ice_velocity_at_cell", "mpas_seaice", False, True, "column with the velocity solver",
        "the atmosphere's relative wind uses the cell's ice velocity, both components"),
    QuirkCorrection(
        "ccsm3_absorbed_solar_layers", "mpas_seaice", False, True, "ccsm3 shortwave",
        "the CCSM3 penetrating shortwave is spread over nilyr layers, not ncat"),
    QuirkCorrection(
        "dedd_zero_volume_ice", "mpas_seaice", False, True, "delta-Eddington shortwave",
        "layers without thickness absorb no chlorophyll light (no NaN)"),
    QuirkCorrection(
        "zbgc_c2n_proteins", "mpas_seaice", False, True, "column z-BGC",
        "the diatoms and the proteins get their own carbon to nitrogen ratios"),
    QuirkCorrection(
        "bgc_inactive_diagnostics", "mpas_seaice", False, True, "column biogeochemistry",
        "only allocated BGC diagnostics are zeroed (no write to address 0)"),
    QuirkCorrection(
        "zsal_solve", "mpas_seaice", False, True, "config_use_vertical_zsalinity",
        "the vertical salinity is solved, as config_use_vertical_zsalinity asks"),
    QuirkCorrection(
        "bgc_snow_new_category", "mpas_seaice", False, True, "vertical tracers without the vertical thermodynamics",
        "a category without an initial area had no snow (no 0/0 NaN in oceanBioFluxes)"),
    QuirkCorrection(
        "subcycle_snow_ice_tracers", "mpas_seaice", False, True, "vertical tracers with dynamics subcycles",
        "the vertical tracers are separated after each subcycle, so the next combine keeps the ridging"),
    QuirkCorrection(
        "zap_snow_area", "mpas_seaice", False, True, "vertical tracers with the ITD cleanup (zap_small_areas)",
        "zap_small_areas hands zap_snow the category's area, so the snow surface layer's tracer reaches oceanBioFluxes"),
    QuirkCorrection(
        "zaero_snow_scavenging", "mpas_seaice", False, True, "z-aerosols",
        "each z-aerosol is scavenged from the melting snow with its own coefficient, not the table's first"),
    QuirkCorrection(
        "shortwave_bio_grid", "mpas_seaice", False, True, "shortwave bioabsorption of the z-aerosols",
        "the z-aerosols are remapped onto the shortwave grid from the biology interface grid"),
    QuirkCorrection(
        "total_chlorophyll", "mpas_seaice", False, True, "vertical biochemistry",
        "totalChlorophyll sums each category's chlorophyll once, not the running total per category"),
    QuirkCorrection(
        "shortwave_category_stop", "mpas_seaice", False, True, "shortwave bioabsorption of the z-aerosols",
        "one category's remap stop no longer zeroes the later categories' shortwave z-aerosol tracers"),
    QuirkCorrection(
        "lateral_melt_heat", "mpas_seaice", False, True, "lateral melt (frzmlt < 0; coupled: the ocean's frazil)",
        "lateral_melt's heat flux to the ocean takes the melted ice's and snow's volumes before the melt, as its "
        "water and salt do"),
    QuirkCorrection(
        "algae_without_nitrate", "mpas_seaice", False, True, "vertical biochemistry without the nitrate tracer",
        "algal_dyn runs without nitrate (no nitrate read, written or nitrified) instead of the config stop"),
    # MPAS-Seaice v8.4.2 velocity solver set-up (woof.hex.mpas_seaice.timestep_v842)
    QuirkCorrection(
        "planar_metric_terms", "mpas_seaice_velocity", False, True, "variational basis on a planar mesh",
        "the variational metric terms are zero on a plane (not the rotated z' or 0/0)"),
    QuirkCorrection(
        "periodic_local_coords", "mpas_seaice_velocity", False, True, "variational basis on a periodic plane",
        "the basis' vertex offsets are unwrapped across the period, as mpas_fix_periodicity does"),
    QuirkCorrection(
        "weak_ridge_delta", "mpas_seaice_velocity", False, True, "weak stress divergence with the column package",
        "each cell's ridgeShear takes its own Delta, not the last owned cell's"),
)

BY_KEY = {c.key: c for c in CORRECTIONS}
#: how each route spells "turn every correction on", for the refusals
UMBRELLA_SPELLING = {"hex": "--quirk-corrections all"}
#: how each route spells a key, for the refusals (default: the key itself)
KEY_SPELLING = {"undriven_species_boundary": "--undriven-species-boundary"}


def keys(route: str) -> tuple[str, ...]:
    """The correction keys ``route`` carries, in ledger order."""
    if route not in ROUTES:
        raise ValueError(f"route must be one of {sorted(ROUTES)}")
    return tuple(c.key for c in CORRECTIONS if c.route == route)


def default_umbrella(mode=None) -> str:
    """The umbrella an unset ``woof_quirk_corrections`` stands for under
    physics mode ``mode`` (None: this process's default mode, which is
    exact in a strict WRF process): 'all' in correct mode, 'none' in exact."""
    from woof import correct_mode
    if mode is None:
        mode = correct_mode.PHYSICS_MODE_DEFAULT
    if mode not in correct_mode.PHYSICS_MODES:
        raise ValueError(f"physics mode {mode!r} must be one of {list(correct_mode.PHYSICS_MODES)}")
    return "all" if mode == correct_mode.PHYSICS_MODE_CORRECT else "none"


def _refusal(knob: str, value, reason: str, declaration: str):
    from woof.hex.errors import ConfigurationRefusal
    return ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def umbrella_value(value) -> str:
    """``value`` checked as an umbrella value (refused by name otherwise)."""
    if value not in UMBRELLA_VALUES:
        raise ValueError(f"{UMBRELLA} = {value!r} must be 'none' or 'all' (or unset, to follow the physics mode)")
    return value


def _wanted(c: QuirkCorrection, umbrella: str):
    return c.corrected if umbrella == "all" else c.exact


def conflict_message(key: str, value, umbrella: str = "all") -> str:
    """Why ``key`` = ``value`` next to an explicit ``umbrella`` ('all' or
    'none') is refused, in the spelling of the route that carries ``key``."""
    c = BY_KEY[key]
    other = "none" if umbrella == "all" else "all"
    verb = "turns on" if umbrella == "all" else "turns off"
    if c.route == "hex":
        name = KEY_SPELLING.get(key, key)
        spelled = f"--quirk-corrections {umbrella}"
        setting, wanted = f"{name} {value}", f"{name} {_wanted(c, umbrella)}"
        drop = f"--quirk-corrections unset or {other} with {name}, or --quirk-corrections {umbrella} without {name}"
    else:
        spelled = f"{UMBRELLA} = {umbrella!r}"
        setting, wanted = f"{key} = {value!r}", f"{key} = {_wanted(c, umbrella)!r}"
        drop = f"{UMBRELLA} unset or {other!r} with {key}, or {umbrella!r} without {key}"
    return (f"{spelled} {verb} {wanted} ({c.summary}), but this run sets {setting}; drop one: {drop}")


def _umbrella(config: dict) -> tuple[str, bool]:
    """``(umbrella, explicit)`` for an MPAS config dict: its own
    ``woof_quirk_corrections`` when set, else the one its physics mode
    (``config_physics_mode``, else the process default) stands for."""
    if config.get(UMBRELLA) is not None:
        value = config[UMBRELLA]
        try:
            return umbrella_value(value), True
        except ValueError as error:
            raise _refusal(UMBRELLA, value, "the umbrella over the quirk corrections",
                           f"{UMBRELLA} = 'none' | 'all', or unset") from error
    mode = config.get(MODE_KEY)
    try:
        return default_umbrella(mode), False
    except ValueError as error:
        raise _refusal(MODE_KEY, mode, "the physics mode", f"{MODE_KEY} = 'correct' | 'exact'") from error


def all_on(config: dict) -> bool:
    """True when the MPAS config dict ``config`` takes every correction by
    default: ``woof_quirk_corrections = 'all'``, or unset in correct mode."""
    return _umbrella(config)[0] == "all"


def option(config: dict, key: str):
    """The value an MPAS config dict gives correction ``key``: its own key
    when set, else the corrected value in correct mode (or under 'all'),
    else the word-exact value (exact mode, or 'none'). A set key that
    conflicts with an explicit 'all' is refused by name."""
    c = BY_KEY[key]
    if c.route not in ("mpas_ocean", "mali"):
        raise ValueError(f"{key} is carried on the {c.route} route, not in an MPAS config dict")
    umbrella, explicit = _umbrella(config)
    if key in config:
        value = config[key]
        # (a value that is neither the exact nor the corrected one is the
        # port's own to refuse as not an option, with or without the umbrella)
        other = c.exact if umbrella == "all" else c.corrected
        if explicit and umbrella == "all" and value == other:
            raise _refusal(key, value, conflict_message(key, value, umbrella),
                           f"{key} = {_wanted(c, umbrella)!r} or unset, with {UMBRELLA} = {umbrella!r}")
        return value
    return _wanted(c, umbrella)


def with_options(config: dict, route: str) -> dict:
    """``config`` with every ``route`` correction key resolved by :func:`option`."""
    return {**config, **{key: option(config, key) for key in keys(route)}}


def apply_run_corrections(kw: dict) -> dict:
    """The WRF route's TOML readers: a RunConfig keyword dict with an
    explicit umbrella resolved.

    Under ``woof_quirk_corrections = 'all'`` every RunConfig correction is
    set true, and one set explicitly false where its scheme runs is refused
    by name (woof.config.ConfigurationRefused).  Under ``'none'`` every one
    not set explicitly is set false; one set explicitly keeps its value
    (as before the mode switch: 'none' with the individual keys).
    The returned dict is the input otherwise (unset: each key keeps its
    own value, whose default follows the physics mode).
    RunConfig.__post_init__ applies the same rule to a RunConfig built
    any other way (:func:`run_corrections_under`)."""
    from woof.config import ConfigurationRefused, RunConfig
    value = kw.get(UMBRELLA)
    if value is None:
        return kw
    try:
        umbrella_value(value)
    except ValueError as error:
        raise ConfigurationRefused(str(error)) from error
    out = dict(kw)
    for key, wanted in run_corrections_under(value).items():
        # a key whose scheme the domain does not run is never read; the
        # experiment reader writes such keys off on those domains
        if key in out and value == "none":
            continue  # 'none' with an individual key: the key wins
        if key in out and out[key] is not wanted and run_scheme_active(key, out, RunConfig):
            raise ConfigurationRefused(conflict_message(key, out[key], value))
        out[key] = wanted
    if value == "none":
        # every key is now explicit; RunConfig.__post_init__ would otherwise
        # write 'none' over the individual keys that won
        out[UMBRELLA] = None
    return out


#: Corrections added on by default after checkpoints existed that ran without
#: them.  A checkpoint without the key resumes without the correction.
RESUME_KEPT_KEYS = ("gf_thin_layer_downdraft", "temf_calm_exchange_floor",
                    "morrison_aero_vapour_limit")


def _without_newer_corrections(run, stored, written, said, told=None):
    """``run`` with each correction its checkpoint's echo ``stored`` lacks off."""
    from dataclasses import replace

    from woof.config import ConfigurationRefused
    from woof.explain import warn
    for key in RESUME_KEPT_KEYS:
        if stored.get(key, False) or not getattr(run, key) or not run_scheme_active(key, run):
            continue
        if key in written:
            raise ConfigurationRefused(
                f"{said} was written without {key} and this configuration turns it on; set "
                f"{key} = false, leave the key out, or start a new forecast")
        line = f"{said} was written without {key} and the resumed run stays without it."
        if told is None or line not in told:
            warn(line)
        if told is not None:
            told.add(line)
        run = replace(run, **{key: False})
    return run


def keep_checkpoint_corrections(experiment, restart):
    """The experiment a resume runs: a correction in RESUME_KEPT_KEYS that is
    on by default, or by ``woof_quirk_corrections = "all"``, stays off where
    the checkpoint ran without it.  A configuration that names the key and
    turns it on is refused."""
    if restart is None or not any(
            getattr(dc.run, key) and run_scheme_active(key, dc.run)
            for dc in experiment.domains for key in RESUME_KEPT_KEYS):
        return experiment
    from pathlib import Path

    from woof.io.restart import read_restart_header, tree_restart_members
    try:
        header = read_restart_header(Path(restart))
        parts = header.get("experiment_fingerprint_components") or {}
        # A sealed-extension leg stores its experiment under another name.
        identity = parts.get("experiment_identity") or parts.get("experiment")
        if identity:
            stored = {int(d["grid_id"]): d["run"] for d in identity["domains"]}
        elif len(experiment.domains) == 1:
            stored = {experiment.domains[0].grid_id: header["config"]}
        else:  # a nested `woof run`: each domain's file holds its own
            stored = {gid: read_restart_header(member)["config"]
                      for gid, member in tree_restart_members(restart).items()}
            # A nest not born yet, or retired, has no file: it does as its nearest ancestor with one, where that
            # ancestor runs the scheme (a domain that does not says nothing of the key).
            by_id = {dc.grid_id: dc for dc in experiment.domains}
            for dc in experiment.domains:
                above = by_id.get(dc.parent_id)
                while above is not None and above.grid_id not in stored:
                    above = by_id.get(above.parent_id) if above.parent_id != above.grid_id else None
                if dc.grid_id not in stored and above is not None:
                    stored[dc.grid_id] = {**stored[above.grid_id], **{
                        key: True for key in RESUME_KEPT_KEYS if not run_scheme_active(key, above.run)}}
    except (OSError, ValueError, KeyError, TypeError):
        # The restart guard reads the same file and names what is wrong.
        return experiment
    return keep_recorded_corrections(experiment, stored, str(restart))


def keep_recorded_corrections(experiment, stored, said, told=None):
    """``experiment`` with each correction in RESUME_KEPT_KEYS off where the
    recorded run did not have it; the same object when nothing changes.
    ``stored``: {grid_id: recorded RunConfig document}; ``said`` names the
    record; ``told`` holds the lines already printed (an ensemble's members)."""
    from dataclasses import replace
    written = set(getattr(experiment, "set_corrections", ()))
    domains = tuple(
        dc if dc.grid_id not in stored else replace(dc, run=_without_newer_corrections(
            dc.run, stored[dc.grid_id], {key for grid, key in written if grid == dc.grid_id},
            f"domain grid_id = {dc.grid_id}: {said}", told))
        for dc in experiment.domains)
    if all(new.run is old.run for new, old in zip(domains, experiment.domains)):
        return experiment
    return replace(experiment, domains=domains)


def _keys_set(text):
    """Every key a TOML document sets, at any depth and in any spelling; of a
    Fortran namelist, the names it assigns, in lower case."""
    import re
    import tomllib
    try:
        tables = [tomllib.loads(text)]
    except tomllib.TOMLDecodeError:
        return {name.lower() for name in re.findall(r"(?m)(?:^|,)[ \t]*(\w+)[ \t]*=", text)}
    found = set()
    while tables:
        value = tables.pop()
        if isinstance(value, dict):
            found.update(value)
            tables.extend(value.values())
        elif isinstance(value, list):
            tables.extend(value)
    return found


def keep_run_checkpoint_corrections(cfg, restart, config_path):
    """:func:`keep_checkpoint_corrections` for the routes that run one
    RunConfig from a file (``woof downscale --restart``, ``fire-ideal``)."""
    if restart is None or not any(
            getattr(cfg, key) and run_scheme_active(key, cfg) for key in RESUME_KEPT_KEYS):
        return cfg
    from pathlib import Path

    from woof.io.restart import read_restart_header
    try:
        stored = read_restart_header(Path(restart))["config"]
        text = Path(config_path).read_text(encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError):
        # The restart guard reads the same file and names what is wrong.
        return cfg
    written = {key for key in RESUME_KEPT_KEYS if key in _keys_set(text)}
    return _without_newer_corrections(cfg, stored, written, str(restart))


def run_scheme_active(key: str, cfg, defaults=None) -> bool:
    """Whether the run (a RunConfig, or a keyword dict over ``defaults``)
    carries the scheme RunConfig correction ``key`` corrects."""

    def get(name):
        if isinstance(cfg, dict):
            return cfg.get(name, getattr(defaults, name))
        return getattr(cfg, name)

    c = BY_KEY[key]
    if c.route != "wrf" or c.active is None:
        raise ValueError(f"{key} is not a RunConfig correction with a scheme predicate")
    return bool(c.active(get))


def run_corrections_due(cfg) -> tuple[str, ...]:
    """The RunConfig corrections ``cfg`` runs: on, and read by its schemes
    (:func:`run_reads`)."""
    return tuple(key for key in keys("wrf") if run_reads(cfg, key))


def run_corrections_under(umbrella: str) -> dict:
    """Every RunConfig correction's value under an explicit ``umbrella``:
    all true under 'all', all false under 'none' (RunConfig.__post_init__
    writes them for a RunConfig built in Python, where a key passed by name
    next to 'none' then wins, as it does on the TOML route, which resolves
    'none' first; each is read only where its scheme runs)."""
    umbrella_value(umbrella)
    return {key: _wanted(BY_KEY[key], umbrella) for key in keys("wrf")}


def run_reads(cfg, key: str) -> bool:
    """Whether RunConfig correction ``key`` reaches ``cfg``'s arithmetic:
    on, and read by the schemes it selects (woof.correct_mode.KEY_SCOPE,
    KEY_GENERATIONS and KEY_UNREAD, with this launch's WRF-Hydro coupling:
    correct_mode.launch_values). Every consumer asks this, so a key that is
    on by default (correct mode) is inert where it is not read."""
    from woof import correct_mode
    if BY_KEY[key].route != "wrf":
        raise ValueError(f"{key} is not a RunConfig correction")
    return (getattr(cfg, key, False) is True
            and correct_mode.key_in_scope(key, correct_mode.launch_values(cfg)))


def check_run_config(cfg) -> None:
    """validate_run_config's umbrella check: unset, 'none' or 'all'.
    (RunConfig.__post_init__ has already applied an explicit one.)"""
    from woof.config import ConfigurationRefused
    value = getattr(cfg, UMBRELLA)
    if value is None:
        return
    try:
        umbrella_value(value)
    except ValueError as error:
        raise ConfigurationRefused(str(error)) from error


def seaice_names(configs: dict) -> tuple[str, ...]:
    """The column corrections the umbrella adds to ``woof_v842_corrections``:
    every one under an explicit 'all', or in correct mode when
    ``woof_v842_corrections`` is unset; none under 'none' or in exact mode.
    A ``woof_v842_corrections`` given under the mode's default is the whole
    set (so naming fewer, or none, turns the others off)."""
    umbrella, explicit = _umbrella(configs)
    if umbrella != "all" or (not explicit and "woof_v842_corrections" in configs):
        return ()
    return keys("mpas_seaice")


def hex_umbrella(arguments) -> tuple[str, bool]:
    """``(umbrella, explicit)`` on the hex door: ``--quirk-corrections``
    when given, else the one ``--physics-mode`` (else the door's default,
    correct) stands for."""
    value = getattr(arguments, "quirk_corrections", None)
    if value is not None:
        return umbrella_value(value), True
    # unset: this process's default mode (exact in a strict WRF process)
    return default_umbrella(getattr(arguments, "physics_mode", None)), False


def hex_undriven_species_boundary(arguments, *, carried: bool = True) -> str | None:
    """The hex door's ``--undriven-species-boundary`` with the umbrella:
    the explicit flag when given, else ``wrf-flow-dependent`` on a regional
    run (``--lbc-dir``) whose route ``carried`` the rule, in correct mode
    or under ``--quirk-corrections all``, else None (``free``). An explicit
    flag that contradicts an explicit ``--quirk-corrections all`` on a
    regional run is refused by name."""
    mode = getattr(arguments, "undriven_species_boundary", None)
    umbrella, explicit = hex_umbrella(arguments)
    regional = getattr(arguments, "lbc_dir", None) is not None
    if not regional:
        return mode
    c = BY_KEY["undriven_species_boundary"]
    if mode is not None:
        if explicit and umbrella == "all" and carried and mode != c.corrected:
            raise ValueError(conflict_message("undriven_species_boundary", mode, umbrella))
        return mode
    if umbrella != "all" or not carried:
        # the umbrella leaves the rule off here (exact mode, or a route
        # whose drivers do not carry it)
        return None
    return c.corrected
