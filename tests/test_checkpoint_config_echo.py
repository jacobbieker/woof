"""A191: every checkpoint writer echoes a run's configuration the same way.

The breakage this prevents: the resident writer dropped nine default-off
RunConfig keys from a checkpoint's ``config`` echo and the streamed writer
wrote ``dataclasses.asdict(cfg)`` whole, so two checkpoints of one state,
one per memory road, compared unequal though every array matched
(tests/test_streamed_relocation_rebuild_gpu.py's
test_live_bounded_move_keeps_owner_and_continues_exactly failed on the
2.8.1 bench cards).  The out-of-core store writer had the same raw echo.

Each case writes the same NumPy-backed state through the resident writer
(``woof.io.restart.write_restart``), the streamed writer
(``tilestream.restart_stream.write_streamed_restart``) and the store writer
(``tilestream.checkpoint.write_store_restart``) and requires one echo from
all three, at the defaults and with each default-off field moved.  CPU only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import thompson_contract
from woof.core.thompson_contract import TableAsset
from woof.io import restart
from woof.physics_compat import THOMPSON_FORK_TABLE_ROOT_ENV

from woof import wrf_exact as _wrf_exact

_EXACT_REASON = ("corrected-mode defaults are pinned here; exact mode (GPUWM_WRF_EXACT=1) turns every correction off by design, so the defaults differ")
from test_restart import (
    _cfg, _fill_setup, _identity_bound_physics_state, _shim_driver_state)


@pytest.fixture(autouse=True)
def staged_fork_tables(tmp_path, monkeypatch):
    """A staged Thompson WRF 3.9 fork table set, pinned by its own sizes and SHA-256.

    An mp=28 checkpoint under thompson_version = "wrf_39_noaa" binds the fork's
    process tables (restart._thompson_fork_table_identity validates every asset).
    The v4.6.1 tables these tests bind come from the checkout's packaged root;
    the fork set has no checkout copy, so on a machine whose HOME had not staged
    it every fork row refused with a missing qr_acr_qg.dat.  Stand-ins pinned as
    tests/test_thompson_fork_restart_identity.py pins them keep the validation
    real and the rows independent of the machine.
    """
    fork = tmp_path / "staged-thompson-wrf39-noaa"
    fork.mkdir()
    assets = []
    for asset in thompson_contract.FORK_TABLE_ASSETS:
        payload = f"fork stand-in {asset.filename}".encode()
        (fork / asset.filename).write_bytes(payload)
        assets.append(TableAsset(asset.filename, len(payload),
                                 hashlib.sha256(payload).hexdigest()))
    monkeypatch.setattr(thompson_contract, "FORK_TABLE_ASSETS", tuple(assets))
    monkeypatch.setenv(THOMPSON_FORK_TABLE_ROOT_ENV, str(fork))
    return fork


#: development branch: bound wherever a land surface runs prognostic sea ice.
_SEAICE_BOUND = ("seaice_prognostic", "seaice_initial_thickness",
                 "seaice_new_ice_thickness", "seaice_ocean_heat_flux")

#: Every default-off field restart._drop_default_off_run_keys drops at its
#: default, moved, as (overrides, the keys the echo must then carry).
#: The default-off keys every Noah-MP row binds (sf_surface_physics = 4).
_NOAHMP_KEPT = ("noahmp_melt_reset_esat", "noahmp_snow_age", "noahmp_snow_tinit", "seaice_initial_thickness",
                "seaice_new_ice_thickness", "seaice_ocean_heat_flux", "seaice_prognostic")
#: What a Noah-MP opt_run = 8 run echoes: its correct-mode FQ28, FQ29, FQ31 keys and the keys Noah-MP always binds.
_DVIC_ECHO = {"noahmp_dvic_defined_start", "noahmp_dvic_capacity_base_floor", "noahmp_dvic_i0_moisture_floor",
              *_NOAHMP_KEPT}

MOVED = {
    "umove": (dict(umove=12.0), {"umove"}),
    "vmove": (dict(vmove=-8.0), {"vmove"}),
    "output_diagnostics": (dict(output_diagnostics=1), {"output_diagnostics", "diag_int", "wind_int"}),
    "diag_int": (dict(diag_int=30), {"diag_int"}),
    "wind_int": (dict(wind_int=10), {"wind_int"}),
    # Thompson runs in these rows, so its FQ5 correction (on by default) is
    # bound too.
    "thompson_version": (dict(mp_physics=28, moist=True, thompson_version="wrf_39_noaa"), {"thompson_version", "thompson_rain_snow_closure", "thompson_lamc_updated_rc", "thompson_warm_rime_to_rain"}),
    "thompson_fork_snow_fall": (dict(mp_physics=28, moist=True, thompson_version="wrf_39_noaa", thompson_fork_snow_fall="wrf_39_noaa"), {"thompson_version", "thompson_fork_snow_fall", "thompson_rain_snow_closure", "thompson_lamc_updated_rc", "thompson_warm_rime_to_rain"}),
    "upper_wind_limiter_form": (dict(upper_wind_limiter_form="noaa_wrf39"),
                                {"upper_wind_limiter_form"}),
    "adaptive_nest_lattice": (dict(adaptive_nest_lattice=True),
                              {"adaptive_nest_lattice"}),
    "zadvect_implicit": (dict(zadvect_implicit=1), {"zadvect_implicit"}),
    "zadvect_implicit_variant": (
        dict(zadvect_implicit=1, zadvect_implicit_variant="wrf_legacy"),
        {"zadvect_implicit", "zadvect_implicit_variant"}),
    "ruc_irrigation": (dict(ruc_irrigation="wrf_45"), {"ruc_irrigation"}),
    "ruc_qvg_cold_start": (dict(ruc_qvg_cold_start="air"),
                           {"ruc_qvg_cold_start"}),
    "ruc_2m_diagnostic": (dict(ruc_2m_diagnostic="log_profile"),
                          {"ruc_2m_diagnostic"}),
    "ruc_snow": (dict(ruc_snow="wrf_45"), {"ruc_snow"}),
    "w_crit_cfl": (dict(zadvect_implicit=1, w_crit_cfl=2.0),
                   {"zadvect_implicit", "w_crit_cfl"}),
    "slope_rad": (dict(slope_rad=1), {"slope_rad"}),
    "topo_shading": (dict(slope_rad=1, topo_shading=1, shadlen=20000.0),
                     {"slope_rad", "topo_shading", "shadlen"}),
    # YSU runs here, so its generation (default wrf_480, 2.9.0) is bound
    # too, and so is its correct-mode FQ2 correction (on by default).
    "topo_wind": (dict(bl_pbl_physics=1, sf_sfclay_physics=1, topo_wind=1),
                  {"topo_wind", "ysu_version", "ysu_surface_heat_exner"}),
    "gwd_opt": (dict(gwd_opt=1), {"gwd_opt"}),
    # Noah runs here, so development branch's default-on prognostic sea ice
    # and its parameters are read and bound too (_SEAICE_BOUND).
    "sf_surface_mosaic": (dict(sf_surface_physics=2, sf_surface_mosaic=1,
                               mosaic_cat=2),
                          {"sf_surface_mosaic", "mosaic_cat",
                           "noah_smc_floor_booking", "noah_land_ice_rain_runoff",
                           "noah_snow_series_conductivity", *_SEAICE_BOUND}),
    # The single-layer urban model runs here, so its water-balance
    # generation (default wrf_480, 2.9.0) is bound too.
    "mosaic_urban_canopy": (dict(sf_surface_physics=2, sf_urban_physics=1,
                                 sf_surface_mosaic=1,
                                 mosaic_urban_canopy="every_tile"),
                            {"sf_surface_mosaic", "mosaic_cat",
                             "urban_water_balance",
                             "mosaic_urban_canopy", "noah_smc_floor_booking",
                             "noah_land_ice_rain_runoff",
                             "noah_snow_series_conductivity", *_SEAICE_BOUND}),
    # diff_opt = 1 also echoes WRF 4.8.1's diffusion generation (R2).
    "diff_opt": (dict(diff_opt=1),
                 {"diff_opt", "mix_full_fields", "diffusion_generation"}),
    "mix_full_fields": (dict(diff_opt=1, mix_full_fields=False),
                        {"diff_opt", "mix_full_fields", "diffusion_generation"}),
    "diffusion_generation": (dict(diff_opt=1),
                             {"diff_opt", "mix_full_fields", "diffusion_generation"}),
    # grav_settling = 1 or 2 echoes WRF 4.8.1's fog settling generation (P7).
    "grav_settling": (dict(grav_settling=1), {"grav_settling", "fogdes_version"}),
    "fogdes_version": (dict(grav_settling=2, fogdes_version="wrf_471"),
                       {"grav_settling"}),
    "scalar_pblmix": (dict(scalar_pblmix=1), {"scalar_pblmix"}),
    "use_rap_aero_icbc": (dict(use_rap_aero_icbc=True), {"use_rap_aero_icbc"}),
    "sf_lake_physics": (dict(sf_lake_physics=1),
                        {"sf_lake_physics", "use_lakedepth",
                         "lakedepth_default", "lake_min_elev"}),
    "spp_conv": (dict(spp_conv=1), {"spp_conv"}),
    "spp_pbl": (dict(spp_pbl=1), {"spp_pbl"}),
    "ruc_soilprop": (dict(ruc_soilprop="wrf_461"), {"ruc_soilprop"}),
    # terrain_clock is no longer default-off: from 2.8.8 its default
    # ("local_face") is echoed and "measured" drops out
    # (test_the_terrain_clock_default_is_echoed_and_measured_drops_out).
    "bl_mynn_cloud_tendency_form": (
        dict(bl_mynn_version="gsd_41", bl_mynn_cloud_tendency_form="gsd_41"),
        {"bl_mynn_version", "bl_mynn_cloud_tendency_form"}),
    "bl_mynn_version": (dict(bl_mynn_version="gsd_41"), {"bl_mynn_version"}),
    "bl_mynn_gsd41_unsquared_qtke": (dict(bl_mynn_gsd41_unsquared_qtke=True),
                                     {"bl_mynn_gsd41_unsquared_qtke"}),
    "mynn_sfclay_variant": (dict(mynn_sfclay_variant="gsl_wrf39"),
                            {"mynn_sfclay_variant"}),
    # Correct-mode FQ1 (on by default): echoed only where Grell-Freitas
    # reads it, which is where gf_closed_column is off, so moving it means
    # running Grell-Freitas without that one (here under YSU, whose generation
    # and FQ2 correction are bound too, with WB4's dry-mass factor).
    "gf_deep_rain_evaporation_booking": (
        dict(cu_physics=3, bl_pbl_physics=1, sf_sfclay_physics=1,
             cudt_minutes=0.0, moist=True, cu_gf_version="wrf_461", gf_closed_column=False),
        {"gf_deep_rain_evaporation_booking", "ysu_version",
         "ysu_surface_heat_exner", "cumulus_dry_mass_coupling"}),
    "ysu_surface_heat_exner": (
        dict(bl_pbl_physics=1, sf_sfclay_physics=1, ysu_surface_heat_exner=True),
        {"ysu_surface_heat_exner", "ysu_version"}),
    # The umbrella itself is never echoed: the corrections it turned on are.
    "woof_quirk_corrections": (
        dict(bl_pbl_physics=1, sf_sfclay_physics=1, woof_quirk_corrections="all"),
        {"ysu_surface_heat_exner", "ysu_version"}),
    "mynn_sfclay_psih_zolzt": (
        dict(sf_sfclay_physics=5, bl_pbl_physics=5, mynn_sfclay_psih_zolzt=True),
        # MYNN PBL also binds upstream 1.1.7's default-on correct-mode keys.
        {"mynn_sfclay_psih_zolzt", "mynn_fixes_v61", "mynn_boulac_down_sign",
         "mynn_sfclay_q2_land_cap", "mynn_fill_heat_once"}),
    # Correct-mode FQ10 (on by default): echoed where the MYNN surface layer runs.
    "mynn_sfclay_q2_land_cap": (
        dict(sf_sfclay_physics=5, bl_pbl_physics=5),
        {"mynn_sfclay_q2_land_cap", "mynn_sfclay_psih_zolzt", "mynn_fixes_v61",
         "mynn_boulac_down_sign", "mynn_fill_heat_once"}),
    # Noah runs here, so its default-on prognostic sea ice is bound too.
    "noah_smc_floor_booking": (
        dict(sf_surface_physics=2, noah_smc_floor_booking=True),
        {"noah_smc_floor_booking", "noah_land_ice_rain_runoff",
         "noah_snow_series_conductivity", *_SEAICE_BOUND}),
    # Correct-mode FQ8 (on by default): echoed where Noah runs.
    "noah_land_ice_rain_runoff": (
        dict(sf_surface_physics=2, noah_land_ice_rain_runoff=True),
        {"noah_smc_floor_booking", "noah_land_ice_rain_runoff",
         "noah_snow_series_conductivity", *_SEAICE_BOUND}),
    # Correct-mode FQ9 (on by default): echoed where Noah runs.
    "noah_snow_series_conductivity": (
        dict(sf_surface_physics=2, noah_snow_series_conductivity=True),
        {"noah_smc_floor_booking", "noah_land_ice_rain_runoff",
         "noah_snow_series_conductivity", *_SEAICE_BOUND}),
    # Correct-mode FQ5 (on by default): echoed where Thompson runs.
    "thompson_rain_snow_closure": (
        dict(mp_physics=8),
        {"thompson_rain_snow_closure", "thompson_warm_rime_to_rain"}),
    # Correct-mode FQ7 (on by default): echoed where the aerosol-aware
    # Thompson runs (mp_physics = 28, 38).
    "thompson_lamc_updated_rc": (
        dict(mp_physics=28, moist=True),
        {"thompson_lamc_updated_rc", "thompson_rain_snow_closure",
         "thompson_warm_rime_to_rain"}),
    # Correct-mode FQ6 (on by default): echoed where the legacy RRTMG
    # longwave runs, whether it is named by ra_lw_physics or the aggregate.
    "rrtmg_lw_model_top": (
        dict(ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rrtmg_legacy"),
        {"rrtmg_lw_model_top"}),
    # Correct-mode FQ11: KF-eta floored unconditionally before the key, so
    # a header without it ran it on there and the echo carries it off.
    "kf_capped_downdraft_rain_floor": (
        dict(cu_physics=1, moist=True, kf_capped_downdraft_rain_floor=False),
        {"kf_capped_downdraft_rain_floor", "cumulus_dry_mass_coupling",
         "cumulus_rain_ends_with_hold", "kf_closed_heat"}),
    # Correct-mode FQ27 (on by default): echoed where KF runs under Noah.
    "kf_convective_snow_ratio": (
        dict(cu_physics=1, moist=True, sf_surface_physics=2, bl_pbl_physics=1,
             sf_sfclay_physics=1),
        {"kf_convective_snow_ratio", "ysu_surface_heat_exner", "ysu_version",
         "cumulus_dry_mass_coupling", "cumulus_rain_ends_with_hold", "kf_closed_heat",
         "noah_smc_floor_booking",
         "noah_land_ice_rain_runoff", "noah_snow_series_conductivity",
         *_SEAICE_BOUND}),
    # Correct-mode FQ12 (on by default): echoed where the mixing package
    # runs under diff_opt 1 or 2 on a periodic axis.
    "diff_metrics_seam_slope": (
        dict(diff_metrics_seam_slope=True, km_opt=4),
        {"diff_metrics_seam_slope"}),
    # Correct-mode FQ13 (on by default): echoed where the PD moisture
    # transport runs on a specified or nested domain.
    "pd_adv_west_courant": (
        dict(pd_adv_west_courant=True, specified=True),
        {"pd_adv_west_courant", "mu_relax_generation"}),
    # Correct-mode FQ16 (on by default): echoed where WRF-Solar EPS
    # perturbs Deng's inputs, beside the EPS keys that moved.
    "eps_deng_w_factor": (
        dict(shcu_physics=5, bl_pbl_physics=2, sf_sfclay_physics=2, moist=True, icloud=1, icloud_bl=0,
             multi_perturb=1, pert_deng=True, pert_deng_w=1.0),
        {"eps_deng_w_factor", "multi_perturb", "pert_deng", "pert_deng_w", "shcu_physics"}),
    # Correct-mode FQ17 (on by default): echoed where rhs_ph's sixth-order
    # branch runs on a forced domain.
    "rhs_ph_specified_x_fourth": (
        dict(h_sca_adv_order=5, specified=True),
        {"rhs_ph_specified_x_fourth", "mu_relax_generation", "pd_adv_west_courant"}),
    # Correct-mode FQ18 (on by default): echoed where AFWA's precipitation
    # type runs.
    "afwa_ptype_cloud_top_intent": (
        dict(afwa_diag_opt=1, afwa_ptype_opt=1, moist=True, output_interval_s=600),
        {"afwa_ptype_cloud_top_intent", "afwa_diag_opt", "afwa_ptype_opt", "afwa_ptype_ccn_tmp",
         "afwa_ptype_tot_melt", "afwa_therm_opt", "afwa_vil_opt", "afwa_radar_opt", "afwa_vis_opt"}),
    # Correct-mode FQ19 (on by default): echoed where the RRTM longwave runs.
    "rrtm_lw_cold_cloud_ice": (
        dict(ra_lw_physics=1, ra_sw_physics=1),
        {"rrtm_lw_cold_cloud_ice"}),
    # Correct-mode FQ20 (on by default): echoed where the sixth-order
    # filter runs.
    "diff_6th_rate_per_second": (
        dict(diff_6th_opt=2),
        {"diff_6th_rate_per_second"}),
    # Correct-mode FQ21 (on by default): echoed under WDM7 at wrf_481.
    "wdm7_rain_fall_conserves_water": (
        dict(mp_physics=26, moist=True),
        {"wdm7_rain_fall_conserves_water", "wdm7_version"}),
    # Correct-mode FQ22 (on by default): echoed on a Kessler nest.
    "nest_keeps_parent_ice": (
        dict(mp_physics=1, moist=True, nested=True),
        {"nest_keeps_parent_ice", "nest_accumulation_archive",
         "mu_relax_generation", "pd_adv_west_courant"}),
    # Correct-mode FQ23 (on by default): echoed where bio_emiss_opt = 1.
    "bioemi_ket_added_once": (
        dict(chem_sets="radm2", bio_emiss_opt=1),
        {"bioemi_ket_added_once", "chem_prep_version"}),
    # Correct-mode FQ28, FQ29 and FQ31 (on by default): echoed where Noah-MP
    # runs opt_run = 8, with Noah-MP's and its sea ice's own default-off keys
    # (absent at opt_run = 3, which binds the same set without these three).
    "noahmp_dvic_defined_start": (
        dict(sf_surface_physics=4, opt_run=8, opt_infdv=1),
        _DVIC_ECHO),
    "noahmp_dvic_capacity_base_floor": (
        dict(sf_surface_physics=4, opt_run=8, opt_infdv=1),
        _DVIC_ECHO),
    "noahmp_dvic_i0_moisture_floor": (
        dict(sf_surface_physics=4, opt_run=8, opt_infdv=1),
        _DVIC_ECHO),
    # Correct-mode FQ33 (on by default).
    "gf_thin_layer_downdraft": (
        dict(cu_physics=3, bl_pbl_physics=1, sf_sfclay_physics=1,
             cudt_minutes=0.0, moist=True),
        {"gf_closed_column", "cumulus_dry_mass_coupling", "cu_gf_version", "ysu_version",
         "ysu_surface_heat_exner",
         "gf_thin_layer_downdraft"}),
    # Correct-mode FQ24 (on by default).
    "temf_calm_exchange_floor": (
        dict(bl_pbl_physics=10, sf_sfclay_physics=10),
        {"temf_calm_exchange_floor"}),
    # Correct-mode FQ25 (on by default).
    "morrison_aero_vapour_limit": (
        dict(mp_physics=40, moist=True),
        {"morrison_aero_vapour_limit"}),
    # Correct-mode FQ32: the after-the-call eclipse transmission dimmed CAM,
    # FLG, RRTMG-K and GFDL Eta before the key, so a header without it ran
    # it on there and the echo carries it off.
    "eclipse_dims_every_shortwave": (
        dict(ra_lw_physics=3, ra_sw_physics=3, eclipse_dims_every_shortwave=False),
        {"eclipse_dims_every_shortwave", "cam_abs_freq_s"}),
    # WRF 4.8.1 R1: echoed at 'wrf_481' where a lateral relaxation runs.
    "mu_relax_generation": (
        dict(specified=True),
        {"mu_relax_generation", "pd_adv_west_courant"}),
    # The gridded urban morphology rides the single-layer UCM.
    "urban_param_file": (dict(sf_surface_physics=2, sf_urban_physics=1,
                              urban_param_file="geo_em.d01.nc"),
                         {"urban_param_file", "urban_water_balance",
                          "noah_smc_floor_booking", "noah_land_ice_rain_runoff",
                           "noah_snow_series_conductivity", *_SEAICE_BOUND}),
    "obstacle_opt": (dict(obstacle_opt=1, obstacle_file="city.nc",
                          dx=5.0, dy=5.0),
                     {"obstacle_opt", "obstacle_file"}),
    "obstacle_solid_fraction": (dict(obstacle_solid_fraction=0.25),
                                {"obstacle_solid_fraction"}),
    "obstacle_relax_factor": (dict(obstacle_relax_factor=4.0),
                              {"obstacle_relax_factor"}),
    "obstacle_drag_coefficient": (dict(obstacle_drag_coefficient=0.6),
                                  {"obstacle_drag_coefficient"}),
    "obstacle_wall_z0": (dict(obstacle_wall_z0=0.05), {"obstacle_wall_z0"}),
    # The obstacle heat exchange rides obstacle_opt = 1 (and its file).
    "obstacle_heat_opt": (dict(obstacle_opt=1, obstacle_file="city.nc",
                               dx=5.0, dy=5.0, obstacle_heat_opt=1,
                               obstacle_wall_temperature=300.0,
                               obstacle_roof_temperature=310.0),
                          {"obstacle_opt", "obstacle_file", "obstacle_heat_opt",
                           "obstacle_wall_temperature",
                           "obstacle_roof_temperature"}),
    # The obstacle diffusion closure rides obstacle_opt = 1 (and its file).
    "obstacle_diffusion_opt": (dict(obstacle_opt=1, obstacle_file="city.nc",
                                    dx=5.0, dy=5.0, obstacle_diffusion_opt=1),
                               {"obstacle_opt", "obstacle_file",
                                "obstacle_diffusion_opt"}),
    # The facet energy balance rides obstacle_opt = 1 (and its file) with
    # its surface temperatures.
    "obstacle_indoor_temperature": (
        dict(obstacle_opt=1, obstacle_file="city.nc", dx=5.0, dy=5.0,
             obstacle_heat_opt=2, obstacle_wall_temperature=300.0,
             obstacle_roof_temperature=300.0,
             obstacle_indoor_temperature=295.0,
             obstacle_wall_material="brick"),
        {"obstacle_opt", "obstacle_file", "obstacle_heat_opt",
         "obstacle_wall_temperature", "obstacle_roof_temperature",
         "obstacle_indoor_temperature", "obstacle_wall_material"}),
    # The nest-edge log-law share, on a nested domain.
    "nest_loglaw_fill": (dict(nested=True, nest_loglaw_fill=1,
                              nest_loglaw_z0=0.5),
                         {"nest_loglaw_fill", "nest_loglaw_z0",
                          # what a nested domain echoes beside them
                          "mu_relax_generation", "nest_accumulation_archive",
                          "pd_adv_west_courant"}),
    # On, all three keys are echoed (the mode at its default too).
    "solar_tsi_opt": (dict(solar_tsi_opt=1, solar_tsi_source="tsi.csv"),
                      {"solar_tsi_opt", "solar_tsi_source", "solar_tsi_mode"}),
    "solar_tsi_mode": (dict(solar_tsi_opt=1, solar_tsi_source="tsi.csv",
                            solar_tsi_mode="relative"),
                       {"solar_tsi_opt", "solar_tsi_source", "solar_tsi_mode"}),
    # MY1 (3.0.3): on by default, echoed only where the wrf_461 MYNN PBL
    # reads it, so moving it means running that PBL.  ML1 (the BouLac length
    # sign) is read by the same PBL and is echoed with it.
    "mynn_fixes_v61": (dict(bl_pbl_physics=5, sf_sfclay_physics=5),
                       {"mynn_fixes_v61", "mynn_boulac_down_sign",
                        "mynn_fill_heat_once", "mynn_sfclay_psih_zolzt",
                        "mynn_sfclay_q2_land_cap"}),
    # ML1's second key (3.0.3): on by default, echoed only where the BouLac
    # (8) or k-epsilon (17) PBL reads it, which from WRF 4.8.1 is the
    # wrf_471 generation alone (4.8.1 carries the fix itself).
    "pbl_boulac_down_sign": (dict(bl_pbl_physics=8, sf_sfclay_physics=1,
                                  boulac_generation="wrf_471"),
                             {"pbl_boulac_down_sign"}),
    # WRF 4.8.1's BouLac/k-epsilon generation: echoed under those PBLs at
    # 'wrf_481', where ML1's second key is not read.
    "boulac_generation": (dict(bl_pbl_physics=17, sf_sfclay_physics=1),
                          {"boulac_generation"}),
    # WRF 4.8.1's RUC generation: echoed under sf_surface_physics = 3 at
    # 'wrf_481', with the prognostic sea ice that land surface binds.
    "ruc_generation": (dict(sf_surface_physics=3),
                       {"ruc_generation", *_SEAICE_BOUND}),
    # MY2 (3.0.16): on by default, echoed only under a MYNN generation that
    # reads it.
    "mynn_column_mass": (dict(bl_pbl_physics=5, sf_sfclay_physics=5,
                              bl_mynn_version="gsd_41"),
                         {"mynn_column_mass", "mynn_boulac_down_sign",
                          "mynn_fill_heat_once", "bl_mynn_version",
                          # Fork: FQ3/FQ10, on by default under MYNN.
                          "mynn_sfclay_psih_zolzt", "mynn_sfclay_q2_land_cap"}),
    # MY3 (3.0.18): on by default, echoed only under a MYNN generation that
    # reads it (wrf_461 and gsd_41), with the other keys that PBL reads.
    "mynn_fill_heat_once": (dict(bl_pbl_physics=5, sf_sfclay_physics=5),
                            {"mynn_fixes_v61", "mynn_boulac_down_sign",
                             "mynn_fill_heat_once",
                             # Fork: FQ3/FQ10, on by default under MYNN.
                             "mynn_sfclay_psih_zolzt", "mynn_sfclay_q2_land_cap"}),
    "cycling": (dict(bl_mynn_version="gsd_41", cycling=True),
                {"bl_mynn_version", "cycling"}),
    "diff_6th_form": (dict(diff_6th_form="noaa_wrf39", diff_6th_factor2=0.04),
                      {"diff_6th_form", "diff_6th_factor2"}),
    "mp_zero_out": (dict(mp_zero_out=2),
                    {"mp_zero_out", "mp_zero_out_thresh", "mp_zero_out_all"}),
    "v_sca_adv_order": (dict(v_sca_adv_order=5), {"v_sca_adv_order"}),
    "v_mom_adv_order": (dict(v_mom_adv_order=5), {"v_mom_adv_order"}),
    "rrtmg_cloud_optics_form": (
        dict(rrtmg_cloud_optics_form="noaa_wrf39"),
        {"rrtmg_cloud_optics_form"}),
    "swint_opt": (dict(swint_opt=1), {"swint_opt"}),
    "aer_opt": (dict(aer_opt=3, mp_physics=28, moist=True,
                     ra_physics=4, ra_rrtmg_variant="rrtmg_legacy"),
                {"aer_opt", "thompson_rain_snow_closure", "thompson_lamc_updated_rc",
                 "thompson_warm_rime_to_rain", "rrtmg_lw_model_top"}),
    "rrtmg_aer3_type_source": (
        dict(aer_opt=3, mp_physics=28, moist=True, ra_physics=4,
             ra_rrtmg_variant="rrtmg_legacy",
             rrtmg_aer3_type_source="landmask"),
        {"aer_opt", "rrtmg_aer3_type_source", "thompson_rain_snow_closure",
         "thompson_lamc_updated_rc", "thompson_warm_rime_to_rain",
         "rrtmg_lw_model_top"}),
    "alb_sol": (dict(alb_sol=1), {"alb_sol"}),
}

#: The keys an echo at every default leaves out.
DEFAULT_OFF = frozenset({
    # The LES-nest box perturbation: absent while off.
    "box_perturbation", "box_perturbation_seed", "box_perturbation_faces",
    "box_perturbation_layers", "box_perturbation_offset",
    "box_perturbation_box_cells", "box_perturbation_depth",
    "box_perturbation_richardson", "box_perturbation_theta_ref",
    "box_perturbation_intensity",
    # The IFS gravity-wave drag: absent while off.
    "ifs_gwd", "ifs_spp", "ifs_spp_seed",
    "mfshconv",  # Read only by the active QNSE (PBL=4) package.
    "use_theta_m",
    # Added port controls are absent while their scheme or forcing is off.
    "bmj_rad_feedback", "cam_abs_freq_s", "co2tf", "ifsnow",
    "force_read_thompson", "write_thompson_mp38table", "write_thompson_tables",
    "gsfcgce_2ice", "gsfcgce_hail",
    "lagday", "sst_skin", "sst_update", "surface_analysis", "tmn_update",
    "mindeepfreq", "minshallowfreq", "numbins", "rbinsize", "shalconv",
    "shallowcu_forced_ra", "thbinsize",
    # Settings intake: neutral SMS controls and disabled averaged fluxes
    # preserve the pre-intake header bytes.
    "tke_adv_opt", "sfs_opt", "m_opt", "tke_mix2_off", "tke_mix6_off",
    "do_avgflx_em", "do_avgflx_cugd",
    "output_diagnostics", "diag_int", "wind_int",
    # 2.9.10: WRF's ghg_input at the engine's fixed gases (0), absent as in
    # a header written before the key (checkpoint_identity).
    "ghg_input",
    # 3.0.20: WRF's cloud overlap at the one every earlier run drew.
    "cldovrlp", "idcor",
    "rain_mix6_off",
    # Theta relaxed on inflow cells only (experimental): off is absent.
    "relax_theta_inflow_only",
    # The isobaric ground floor at its default is absent, as in every earlier header.
    "vinterp_ground_floor",
    # The outflow edge at its default ("model") is absent; "forcing" binds.
    "lbc_outflow",
    # 3.0.2: the boundary hydrometeor envelope at 25 km, the constant every
    # earlier run served with, is absent as in a header written before the
    # key (checkpoint_identity).
    "lbc_hydrometeor_envelope_km",
    "ruc_snow_closure",
    "qv_relaxation_mass",
    "umove", "vmove",
    # 2.9.11: the Fitch wind-farm controls with farm physics off
    # (labs/windfarm, woof.wind_table.drop_inert_config).
    "wind_farm_scheme", "wind_farms", "wind_farm_table",
    "windfarm_tke_factor", "wind_farm_max_dx_m",
    # The ocean mixed layer (2.9.1) off: dropped, as in a header written
    # before the keys existed.
    "sf_ocean_physics", "oml_hml0", "oml_gamma", "oml_relaxation_time",
    # Inactive G3 fields preserve pre-G3 checkpoint identities.
    "cugd_avedx",
    "maxiens",
    "maxens",
    "maxens2",
    "maxens3",
    "ensdim",
    "cu_diag",
    "convtrans_avglen_m",
    # Inactive New SAS knobs (read only by cu_physics = 96) preserve
    # pre-NSAS checkpoint identities.
    "nsas_dx_factor", "sas_pgcon",
    # The aer_opt = 2 controls and the lightning package (golden/ports-rad),
    # absent while unread, as in a 2.8.9 header
    # (config.drop_inactive_radiation_port_keys).
    "aer_type", "aer_aod550_opt", "aer_angexp_opt", "aer_ssa_opt",
    "aer_asy_opt", "aer_aod550_val", "aer_angexp_val", "aer_ssa_val",
    "aer_asy_val", "aer_auxinput15", "aer_auxinput15_interval",
    "lightning_option", "lightning_dt", "lightning_start_seconds",
    "flashrate_factor", "iccg_method", "iccg_prescribed_num",
    "iccg_prescribed_den", "cellcount_method", "cldtop_adjustment",
    "do_radar_ref",
    "thompson_version", "thompson_fork_snow_fall", "thompson_table_dir",
    "upper_wind_limiter_form",
    "adaptive_nest_lattice", "zadvect_implicit", "w_crit_cfl", "slope_rad",
    "topo_shading", "shadlen", "topo_wind", "gwd_opt", "sf_surface_mosaic",
    "mosaic_cat", "mosaic_urban_canopy", "diff_opt", "mix_full_fields",
    "zadvect_implicit_variant",
    # 2.8.5: post-PBL scalar diffusion, the analyzed aerosol start and the
    # CLM lake quartet, each absent at its default as in a 2.8.4 header.
    "scalar_pblmix", "use_rap_aero_icbc", "sf_lake_physics", "use_lakedepth",
    "lakedepth_default", "lake_min_elev",
    # MYNN-EDMF's split number-species mixing keys, absent at 0.
    "bl_mynn_mixaerosols", "bl_mynn_mixnumcon",
    "spp_conv", "spp_pbl",
    "ruc_soilprop",
    # terrain_clock left this set in 2.8.8: its default, "local_face",
    # is echoed, and "measured" (every earlier header's clock) drops out.
    "bl_mynn_version", "bl_mynn_gsd41_unsquared_qtke", "bl_mynn_cloud_tendency_form",
    "mynn_sfclay_variant",
    # The opt-in GF deep evaporation booking, absent while off.
    "gf_deep_rain_evaporation_booking",
    # The opt-in resolved obstacles, each absent at its default.
    *__import__("woof.config", fromlist=["x"]).OBSTACLE_RUN_DEFAULTS,
    # The opt-in obstacle heat exchange, each absent at its default.
    *__import__("woof.config", fromlist=["x"]).OBSTACLE_HEAT_RUN_DEFAULTS,
    # The opt-in obstacle diffusion closure, absent at its default.
    *__import__("woof.config", fromlist=["x"]).OBSTACLE_DIFFUSION_RUN_DEFAULTS,
    # The opt-in nest-edge log-law share, each absent at its default.
    *__import__("woof.config", fromlist=["x"]).NEST_LOGLAW_RUN_DEFAULTS,
    # The opt-in one-map urban scale rule, each absent at its default.
    *__import__("woof.config", fromlist=["x"]).URBAN_SCALE_RUN_DEFAULTS,
    # The opt-in facet energy balance's keys, each absent at its default.
    *__import__("woof.config", fromlist=["x"]).OBSTACLE_FACET_RUN_DEFAULTS,
    # The opt-in TSI forcing (woof.spacewx), absent while off.
    "solar_tsi_opt", "solar_tsi_source", "solar_tsi_mode",
    # The opt-in ionosphere history (woof.spacewx), absent while off.
    "spacewx_ionosphere_opt", "spacewx_f107_source", "spacewx_f107_mode",
    "spacewx_ionosphere_maps",
    # The opt-in auroral oval history (woof.spacewx), absent while off.
    "spacewx_aurora_opt", "spacewx_kp_source",
    # The opt-in solar band shares (woof.spacewx), absent while off.
    "solar_ssi_opt", "solar_ssi_source",
    # The opt-in solar-proton chemistry source (woof.spacewx), absent while off.
    "spacewx_epp_opt", "spacewx_epp_source",
    # The gridded urban morphology (woof.core.urban_param), absent unset.
    "urban_param_file",
    # The opt-in YSU surface heat flux on theta, absent while off.
    "ysu_surface_heat_exner",
    # The umbrella over the opt-in quirk corrections, never echoed.
    "woof_quirk_corrections",
    # The opt-in MYNN surface-layer 2 m / 10 m correction, absent while off.
    "mynn_sfclay_psih_zolzt",
    # The opt-in Noah soil-moisture floor booking, absent while off.
    "noah_smc_floor_booking",
    # The Noah land-ice rain runoff (FQ8), absent while off.
    "noah_land_ice_rain_runoff",
    # The Noah snow series conductivity (FQ9), absent while off.
    "noah_snow_series_conductivity",
    # The RRTMG longwave model-top correction (FQ6), absent while off or
    # while the legacy RRTMG longwave does not run.
    "rrtmg_lw_model_top",
    # The Thompson cloud slope from the updated mass (FQ7), absent while the
    # aerosol-aware Thompson does not run.
    "thompson_lamc_updated_rc",
    # The Kain-Fritsch capped-downdraft rain floor (FQ11), absent while off
    # or while KF-eta, KF-CuP and MSKF do not run.
    "kf_capped_downdraft_rain_floor",
    # KF's convective snow ratio for Noah (FQ27), absent while off or while
    # no KF-family scheme runs under Noah.
    "kf_convective_snow_ratio",
    # Shin-Hong's rural drag under BEP (FQ44), absent while off or while
    # Shin-Hong does not run under BEP/BEM.
    "shinhong_bep_rural_drag",
    # The diffusion-metrics seam correction (FQ12), absent while off or
    # while no mixing package runs on a periodic axis under diff_opt 1, 2.
    "diff_metrics_seam_slope",
    # The MYNN surface-layer Q2 land cap (FQ10), absent while off or while
    # the MYNN surface layer does not run.
    "mynn_sfclay_q2_land_cap",
    # The PD transport's west-face Courant order (FQ13), absent while off
    # or while no PD moisture transport meets a west boundary.
    "pd_adv_west_courant",
    # WRF 4.8.1's MU relaxation generation (R1), absent on a domain with
    # no lateral relaxation (neither specified nor nested).
    "mu_relax_generation",
    # WRF 4.8.1's diffusion generation (R2, R3), absent unless diff_opt = 1
    # or km_opt = 5 reads it.
    "diffusion_generation",
    # WRF 4.8.1's fog settling generation (P7), absent unless grav_settling
    # = 1 or 2 reads it.
    "fogdes_version",
    # WRF 4.8.0's chem_prep dry density (C1), absent unless chem runs.
    "chem_prep_version",
    # WRF v4.8.0 MYNN-SFC roughness keys, absent at their Registry defaults.
    "sf_mynn_sfcflux_land", "sf_mynn_sfcflux_water", "shalwater_z0",
    # The upstream MYNN v6.1 fixes (correct-mode MY1): default on, echoed
    # only under the wrf_461 MYNN PBL; this fixture runs no PBL.
    "mynn_fixes_v61",
    # WRF v4.8.0 assembly: dynamic lightning (option 0), the gwd_opt = 1
    # generation and its two keys (gwd_opt 0), and the Shin-Hong generation
    # and logicals (bl_pbl_physics != 11) are dropped while their scheme is off.
    "dyn_lightning_option", "coul_pos", "coul_neg", "coul_neu", "j_pos", "j_neg", "j_neu",
    "gwdo_version", "gwd_dx_factor", "gwd_if_nonhyd",
    "shinhong_version", "shinhong_nonlocal_flux", "shinhong_scu_mixing", "shinhong_ke_dissipation",
    # Noah-MP SNICAR optical sets and LAP controls: absent unless opt_alb = 3
    # selects them (woof.checkpoint_identity).
    "snicar_ice_ri_opt", "snicar_dust_optics_opt",
    "snicar_lap_opt", "snicar_lap_table", "snicar_lap_series",
    # SNICAR incident spectrum, band count and solver, and the Noah-MP wetland
    # option: absent at their defaults (fold/noahmp-clean wetland/spectra/Toon).
    "snicar_solarspec_opt", "snicar_bandnumber_opt", "snicar_solver_opt", "noahmp_wetland",
    # The experimental physics options, absent while off.
    "pbl3d_opt", "cloud_shadow_3d", "p3_wet_ice_refl",
    # Noah-MP snow conductivity at option 1 and the snow-layer cold-start
    # profile while Noah-MP is off: absent (woof.checkpoint_identity).
    "opt_tksno", "noahmp_snow_tinit",
    # The Thompson rain-snow collection closure (FQ5), absent while
    # Thompson does not run.
    "thompson_rain_snow_closure",
    # Thompson's warm rime to rain (FQ26), on the same terms.
    "thompson_warm_rime_to_rain",
    # TEMPO's optional coupling arms, absent while off.
    "tempo_ml_for_bl_nc", "tempo_surface_emission_before",
    # The TEMPO generation and its hail switch, absent unless TEMPO runs
    # v3.2.5 (a header without them ran v3.0.3).
    "tempo_version", "tempo_hailhyperaware",
    # TEMPO's limiter, absent at "auto".
    "tempo_rain_snow_limiter",
    # The SA-TKE-EDMF and GFS SAS column arithmetic, absent at "double".
    "satmedmf_precision", "gfs_sas_precision",
    # TEMPO's arithmetic, absent at "auto".
    "tempo_precision",
    # The phase-one physics order, absent at "wrf".
    "physics_order",
    # SA-TKE-EDMF's option set (absent at "hr4") and GFS photochemistry (absent off, "double").
    "satmedmf_options", "oz_phys_2015", "h2o_phys", "gfs_photochem_precision",
    # TEMPO's inner step (opt-in), absent at 0 (off).
    "tempo_inner_seconds",
    # TEMPO's sedimentation words (opt-in), absent at -1 (explicit) and 0 (decfl 10).
    "tempo_sedi_semi", "tempo_decfl", "tempo_profile",
    # The RUC sea-ice threshold switch, absent at 0 as in a 2.8.5 header.
    "fractional_seaice",
    # real.exe's seaice_threshold at its 100 K Registry default (converts
    # nothing), and the operational output controls while off.
    "seaice_threshold", "prec_acc_dt", "prec_acc_dt1", "gsd_diagnostics",
    "reset_interval1", "history_interval2_s", "history_interval_change_s",
    # The per-run smoke-off sentence, absent while empty.
    "smoke_off_reason",
    # The WRF v4.6.1 sixth-order filter form and no mp_zero_out pass.
    "diff_6th_form", "diff_6th_factor2",
    "mp_zero_out", "mp_zero_out_thresh", "mp_zero_out_all",
    "ruc_irrigation", "ruc_qvg_cold_start", "ruc_2m_diagnostic",
    "ruc_snow",
    # WRF's advection orders, dropped by the echo at their Registry
    # defaults (3, 3, 5) as in a header written before they existed.
    "v_sca_adv_order", "v_mom_adv_order", "h_mom_adv_order",
    "swint_opt", "aer_opt", "rrtmg_cloud_optics_form", "rrtmg_smoke_manifest",
    "alb_sol", "rrtmg_aer3_type_source",
    # Output-only surface energy carriers, dropped by the echo when off.
    "surface_energy_diag",
    "cycling",
    # 2.9.0 (golden/wrf-fixes).  WRF's only implemented scalar advection
    # operator and the WRF 4.7.1 urban canopy drop at their defaults; the
    # YSU, Noah-MP snow-aging and SLUCM water selectors are scheme-scoped
    # and absent while their scheme is off (this fixture runs none of
    # them).  solar_generation is NOT here: its default, "wrf_480", is
    # echoed, and "wrf_461" (every earlier header's sun) drops out.
    "scalar_adv_opt", "urban_ucm_generation", "urban_treeoption",
    "urban_ttscheme", "urban_fvg", "urban_table_dir", "ysu_version",
    "noahmp_snow_age", "urban_water_balance",
    # The NTU/UDM/WDM7 source generations (woof.mp_generations) are
    # scheme-scoped too; this fixture runs none of those schemes.
    "ntu_version", "udm_version", "wdm7_version",
    # 2.9.0 correct mode (woof/correct_mode.py): default on, but echoed only
    # where its scheme reads it; this fixture runs neither WSM6 nor New
    # Tiedtke, so both are absent, as in a 2.8.9 header.
    "wsm6_conservative_surface", "ntiedtke_dry_mass_coupling",
    "wdm6_conservative_surface", "thompson_cloud_surface_booking",
    "wsm3_conservative_surface", "wsm5_conservative_surface",
    "wsm7_conservative_surface",
    # 2.9.7 HN1 (hydrometeor handover numbers): read by Thompson and
    # Morrison only, so absent here, as in a 2.9.6 header.
    "hydrometeor_handover_numbers",
    # SN1 (Noah-MP snowmelt-reset ESTG): read by Noah-MP only, so absent here.
    "noahmp_melt_reset_esat",
    # 3.0.3 ML1 (MYNN BouLac downward length sign): read by MYNN only, so
    # absent here.
    "mynn_boulac_down_sign",
    # 3.0.3 ML1's second key (BouLac and k-epsilon PBL length sign): read by
    # those PBLs only, so absent here.
    "pbl_boulac_down_sign",
    # 3.0.16 MY2 (MYNN column water): read by MYNN only, so absent here.
    "mynn_column_mass",
    # 3.0.18 MY3 (MYNN repair fill heat): read by MYNN only, so absent here.
    "mynn_fill_heat_once",
    # WRF 4.8.1's BouLac/k-epsilon generation (P1, P2), absent unless
    # bl_pbl_physics = 8 or 17 reads it.
    "boulac_generation",
    # WRF 4.8.1's RUC generation (P12), absent unless sf_surface_physics = 3
    # reads it.
    "ruc_generation",
    # 3.0.20: WB4's second key, read by the cumulus schemes it scales.
    "cumulus_dry_mass_coupling",
    "cumulus_rain_ends_with_hold",
    # 3.0.20 GF1 (Grell-Freitas column): read by Grell-Freitas only, so absent here.
    "gf_closed_column",
    # 3.0.20 TK1: read by the original Tiedtke only, so absent here.
    "tiedtke_closed_budget",
    "kf_closed_heat",
    # 3.0.20: read by the Arakawa-Schubert and shallow schemes only, so absent here.
    "sas_closed_budget",
    "nscv_closed_budget",
    "shallow_dry_mass_coupling",
    "uwshcu_surface_rain",
    # 2.9.7 tc/nest: the nest accumulation archive is echoed only on a nested
    # domain with the archive on (restart._drop_inert_nest_archive); this
    # fixture is not nested, so it is absent, as in a 2.9.6 header.
    "nest_accumulation_archive",
    # 2.9.4 capabilities campaign, each absent at its default as in a 2.9.3
    # header: development branch's 3-D PWP controls (dropped with the
    # ocean off), development branch's default-on shadow (explicit 0 binds),
    # development branch's ocean door, development branch's output-only
    # HAILCAST selectors, development branch's keys (read only under a land
    # surface) and development branch's lake-state analysis.
    "ocean_levels", "ocean_analysis", "ocean_analysis_source",
    "ocean_mld_climatology", "omdt", "ocean_z", "ocean_t", "ocean_s",
    "ra_sw_eclipse", "ocean_config", "hailcast_opt", "haildt",
    # fix/hailcast: the HAILCAST generation, absent at its default like the
    # other output-only HAILCAST selectors.
    "hailcast_version",
    "seaice_prognostic", "seaice_initial_thickness",
    "seaice_new_ice_thickness", "seaice_ocean_heat_flux",
    "lake_state_source", "lake_state_path", "lake_state_accept_licence",
    # Qualified port controls absent while their feature is inactive.
    # The historical emitted-byte and checkpoint digest tests below
    # retain their original authorities. Active-feature tests bind these.
    'acc_phy_tend', 'accum_mode', 'aercu_fct', 'afwa_bad_data_check',
    'afwa_diag_opt', 'afwa_icing_opt', 'afwa_ptype_ccn_tmp', 'afwa_ptype_opt',
    'afwa_ptype_tot_melt', 'afwa_radar_opt', 'afwa_therm_opt', 'afwa_vil_opt',
    'afwa_vis_opt', 'aitken_mode', 'auxhist22_begin_s', 'auxhist22_end_s',
    'auxhist22_interval_s', 'auxhist22_outname', 'auxhist23_begin_s', 'auxhist23_end_s',
    'auxhist23_interval_s', 'auxhist23_outname', 'auxhist3_interval', 'bucket_j',
    'bucket_mm', 'coarse_mode', 'couple_farms', 'cu_rad_feedback',
    'dfi_bckstop_seconds', 'dfi_constant_bc', 'dfi_cutoff_seconds', 'dfi_fwdstop_seconds',
    'dfi_nfilter', 'dfi_opt', 'dfi_savehydmeteors', 'dfi_time_dim',
    'dfi_write_dfi_history', 'dfi_write_filtered_input', 'diurnal_diag', 'dm_has_traj',
    'extrap_below_grnd', 'fdda_end', 'fdda_start', 'fft_filter_lat',
    'frames_per_auxhist22', 'frames_per_auxhist23', 'io_form_sgfdda', 'max_obs',
    'max_ts_level', 'max_ts_locs', 'mean_diag', 'mean_freq',
    'mean_interval', 'mfshconv', 'moist_adv_dfi_opt', 'nssl_alphah',
    'nssl_alphahl', 'nssl_cccn', 'nssl_icdx', 'nssl_icdxhl',
    'ntu_ccnty', 'num_traj', 'obs_coef_mois', 'obs_coef_pstr',
    'obs_coef_temp', 'obs_coef_wind', 'obs_domain_id', 'obs_dpsmx',
    'obs_dtramp', 'obs_idynin', 'obs_inputfile', 'obs_ionf',
    'obs_ipf_errob', 'obs_ipf_in4dob', 'obs_ipf_init', 'obs_ipf_nudob',
    'obs_levelidn', 'obs_max_sndng_gap', 'obs_no_pbl_nudge_q', 'obs_no_pbl_nudge_t',
    'obs_no_pbl_nudge_uv', 'obs_npfi', 'obs_nudge_mois', 'obs_nudge_opt',
    'obs_nudge_pstr', 'obs_nudge_temp', 'obs_nudge_wind', 'obs_nudgezfullmin',
    'obs_nudgezfullr1_q', 'obs_nudgezfullr1_t', 'obs_nudgezfullr1_uv', 'obs_nudgezfullr2_q',
    'obs_nudgezfullr2_t', 'obs_nudgezfullr2_uv', 'obs_nudgezfullr4_q', 'obs_nudgezfullr4_t',
    'obs_nudgezfullr4_uv', 'obs_nudgezmax', 'obs_nudgezrampmin', 'obs_nudgezrampr1_q',
    'obs_nudgezrampr1_t', 'obs_nudgezrampr1_uv', 'obs_nudgezrampr2_q', 'obs_nudgezrampr2_t',
    'obs_nudgezrampr2_uv', 'obs_nudgezrampr4_q', 'obs_nudgezrampr4_t', 'obs_nudgezrampr4_uv',
    'obs_parent_grid_ratio', 'obs_prt_freq', 'obs_prt_max', 'obs_rinsig',
    'obs_rinxy', 'obs_scl_neg_qv_innov', 'obs_sfc_scheme_horiz', 'obs_sfc_scheme_vert',
    'obs_sfcfacr', 'obs_sfcfact', 'obs_stand_lon', 'obs_truelat1',
    'obs_truelat2', 'obs_twindo', 'p_lev_diags', 'p_lev_diags_dfi',
    'p_lev_interval_s', 'p_lev_missing', 'polar', 'press_levels',
    'pxlsm_modis_veg', 'pxlsm_smois_init', 'pxlsm_soil_nudge', 'rrtmg_aer3_source',
    'sgfdda_inname', 'sgfdda_interval_m', 'shcu_physics', 'solar_diagnostics',
    'td_cutinspeed', 'td_cutoutspeed', 'td_diameter', 'td_ewfx',
    'td_ewfy', 'td_hubheight', 'td_power', 'td_pwfx',
    'td_pwfy', 'td_stdthrcoef', 'td_turbgridid', 'td_turbpercell',
    'time_step_dfi', 'tracer_adv_opt', 'tracer_mix2_off', 'tracer_mix6_off',
    'tracer_opt', 'tracer_pblmix', 'traj_opt', 'trajectory_input',
    'ts_buf_size', 'tslist', 'tslist_unstagger_winds', 'use_tot_or_hyd_p',
    'windfarm_deg', 'windfarm_fitch_version', 'windfarm_ij', 'windfarm_induction', 'windfarm_overlap_method',
    'windfarm_wake_model', 'windturbines_spec', 'z_lev_diags', 'z_lev_diags_dfi',
    'z_lev_interval_s', 'z_lev_missing', 'z_levels',
    # The 3.0.0 port folds (WRF 4.7.1 options, irrigation, MAD-WRF, sea-ice
    # snow and thickness, SNICAR, the TC surface and waves, UH layers): each
    # control is dropped from the echo while it holds its default, so pre-3.0
    # headers keep their identities (woof/io/restart.py configuration_echo).
    '_legacy_h_sca', 'afwa_buoy_opt', 'afwa_severe_opt', 'afwa_turb_opt', 'diag_print',
    'grav_settling', 'irr_daily_amount', 'irr_end_julianday', 'irr_freq',
    'irr_num_hours', 'irr_ph', 'irr_start_hour', 'irr_start_julianday',
    'kfeta_trigger', 'madwrf_cldinit', 'madwrf_dt_nudge', 'madwrf_dt_relax',
    'madwrf_opt', 'momentum_adv_opt', 'opt_runsrf', 'opt_runsub', 'ra_call_offset', 'rk_ord',
    'seaice_albedo_opt', 'seaice_snowdepth_max', 'seaice_snowdepth_min',
    'seaice_snowdepth_opt', 'seaice_thickness_default', 'seaice_thickness_opt',
    'sf_surf_irr_scheme', 'snicar_bc_ppb', 'snicar_bubble_radius_um',
    'snicar_dust_ppm', 'snicar_fresh_grain_opt', 'snicar_ice_density', 'snicar_snowbc_intmix',
    'snicar_snowdust_intmix', 'snicar_snowshape_opt', 'tc_fetch_m',
    'tc_flux_curve', 'tc_horizontal_length_m', 'tc_spray', 'tc_spray_partition',
    'tc_wave_roughness', 'tc_wave_source', 'ua_phys', 'uh_layers', 'waves',
    'waves_options', 'wtddt',
    # The fork's keys, each dropped while off (woof/io/restart.py): WRF-Solar
    # EPS at its Registry defaults, RRTMG spectral output and the
    # woof.radtran diagnostic's keys.
    *__import__("woof.config", fromlist=["x"]).MULTI_PERTURB_ALL_RUN_DEFAULTS,
    # The Deng w factor correction (FQ16), absent unless pert_deng runs.
    "eps_deng_w_factor",
    # rhs_ph's forced x pickup (FQ17), absent unless the sixth-order branch
    # runs on a specified or nested domain.
    "rhs_ph_specified_x_fourth",
    # AFWA's precipitation-type cloud top (FQ18), absent unless
    # afwa_ptype_opt = 1.
    "afwa_ptype_cloud_top_intent",
    # RRTM longwave's cold cloud (FQ19), absent unless ra_lw_physics = 1.
    "rrtm_lw_cold_cloud_ice",
    # The per-second sixth-order filter (FQ20), absent unless
    # diff_6th_opt = 1 or 2.
    "diff_6th_rate_per_second",
    # WDM7's conserving rain fall (FQ21), absent unless mp_physics = 26.
    "wdm7_rain_fall_conserves_water",
    # The ice a Kessler nest leaves its parent (FQ22), absent off a nest.
    "nest_keeps_parent_ice",
    # The biogenic ket added once (FQ23), absent unless bio_emiss_opt = 1.
    "bioemi_ket_added_once",
    # DYNAMIC_VIC's defined YD start, floored RR2 base and floored I_0
    # moisture (FQ28, FQ29, FQ31), absent unless opt_run = 8.
    "noahmp_dvic_defined_start", "noahmp_dvic_capacity_base_floor",
    # WRF v4.8 TEMPO's switches (mp_physics = 88 door), absent while on.
    "tempo_aerosolaware", "tempo_hailaware",
    "noahmp_dvic_i0_moisture_floor",
    # Grell-Freitas' thin-layer downdraft (FQ33), absent unless cu_physics == 3.
    "gf_thin_layer_downdraft",
    # TEMF's calm-air exchange floor (FQ24), absent unless sf_sfclay_physics == 10.
    "temf_calm_exchange_floor",
    # Aerosol-aware Morrison's vapour limit (FQ25), absent unless mp_physics == 40.
    "morrison_aero_vapour_limit",
    # The eclipse dimming of the shortwave WRF leaves undimmed (FQ32),
    # absent while on (as before the key) or unread.
    "eclipse_dims_every_shortwave",
    "rrtmg_spectral_output", "radtran_wavelengths",
    "radtran_interval_s", "radtran_umu", "radtran_phi",
    "radtran_mol_abs_param", "radtran_solver", "radtran_streams",
    "radtran_pseudospherical", "radtran_aerosol",
    # WRF v4.8.0 kim_tofd (port/wrf-480 L07), absent while off.
    'kim_tofd', 'tofd_factor',
    # WRF v4.8.0 port: cu_physics=3's generation is dropped from the echo
    # unless cu_physics=3 runs GFL, so earlier headers keep their identities.
    'cu_gf_version',
    # Noah-MP snow compaction C_bd option, dropped at its WRF default 1.
    'opt_snow_compact',
    # Blowing-snow sublimation (opt-in), dropped at its default 'off'.
    'blowing_snow',
    # Per-cell cumulus spacing on hex meshes (opt-in), dropped when false.
    'cumulus_cell_dx',
    'physics_cell_dx',
    # Noah-MP scale-aware ground SCF selector, absent at its default 1.
    'opt_scf',
})


def _checkpoint_state(cfg, monkeypatch):
    """The same bound NumPy-backed setup for echo and restore witnesses."""
    # The WRF-Solar EPS generators are built on the card and rebuilt at resume, never written.
    monkeypatch.setattr("woof.core.wrfsolar_eps.active_switches", lambda cfg: ())
    state, driver = _shim_driver_state(cfg, monkeypatch)
    if cfg.ra_rrtmg_variant == "rrtmg_legacy" and (
            cfg.ra_physics > 0 or cfg.ra_lw_physics > 0 or cfg.ra_sw_physics > 0):
        # The selected legacy adapter has a real stock identity even though
        # these CPU tests never execute radiation. Bind its required setup
        # just as the restart identity fixture binds the modern adapter.
        from woof.core.rrtmg_legacy import RRTMGLegacyRadiation
        setup = _identity_bound_physics_state(cfg, monkeypatch)[1].radiation_callable
        radiation = object.__new__(RRTMGLegacyRadiation)
        for name in ("start_time", "latitude_deg", "longitude_deg"):
            setattr(radiation, name, getattr(setup, name))
        driver.radiation_callable = radiation
    elif cfg.ra_lw_physics == 1:
        # The FQ19 row runs RRTM + Dudhia; bind its stock adapter as the
        # identity fixture does (these CPU tests never execute radiation).
        from woof.core.rrtm_lw import RRTMDudhiaRadiation
        setup = _identity_bound_physics_state(cfg, monkeypatch)[1].radiation_callable
        # Its constructor uploads the site arrays; NumPy stands in for that one call.
        with monkeypatch.context() as host:
            host.setitem(sys.modules, "cupy", np)
            driver.radiation_callable = RRTMDudhiaRadiation(
                setup.start_time, setup.latitude_deg, setup.longitude_deg)
    if cfg.sf_surface_physics == 2:
        driver.noah_params = _identity_bound_physics_state(
            cfg, monkeypatch)[1].noah_params
    if cfg.cu_physics == 1 and getattr(driver, "cumulus_callable", None) is None:
        # The FQ11 row runs KF-eta; bind its stock adapter as the identity
        # fixture does (these CPU tests never execute the scheme).
        from woof.core.kf import KainFritsch
        driver.cumulus_callable = KainFritsch()
    if cfg.sf_surface_mosaic:
        # The tile identity a mosaic header binds, without the tiles: this
        # file reads the configuration echo, not the tile carriers
        # (tests/test_noah_mosaic_driver.py checkpoints those on a card).
        from woof.core.noah_mosaic import MosaicCategories
        driver.noah_mosaic = SimpleNamespace(
            mosaic_cat=cfg.mosaic_cat, xice_threshold=0.5,
            categories=MosaicCategories(isurban=13, isice=15, iswater=17,
                                        natural=7, lcz=()))
    _fill_setup(state)
    return state, driver


def _echoes(cfg, monkeypatch, tmp_path, *, surface_receipt=None) -> dict[str, dict]:
    """The ``config`` each of the three writers puts in its header."""
    from tilestream import checkpoint, physics_inventory, restart_stream

    state, _driver = _checkpoint_state(cfg, monkeypatch)
    if cfg.umove or cfg.vmove:
        # _fill_setup deliberately writes nonzero bytes into every setup
        # array; active moving-frame fixtures must represent flat ground.
        state.ht[...] = 0.0
    if surface_receipt is not None:
        state._ensemble_surface_state = surface_receipt
    paths = {"resident": restart.write_restart(
        tmp_path / "resident.npz", state, cfg)}
    # After the resident write, which seeds diff_opt = 1's thermal
    # reference on the state it checkpoints.
    store = {key: value.copy() for key, value in
             physics_inventory.carrier_manifest(state).items()}
    scalars = physics_inventory.carrier_scalars(state)
    paths |= {
        "streamed": restart_stream.write_streamed_restart(
            tmp_path / "streamed.npz", store, cfg, scalars=scalars,
            setup=restart_stream.capture_domain_setup(state),
            template_state=state, check_pinned=False).path,
        "store": checkpoint.write_store_restart(
            tmp_path / "store.npz", store, scalars,
            checkpoint.DomainSetup.capture(state, cfg), cfg),
    }
    return {road: restart.read_restart_header(path)["config"]
            for road, path in paths.items()}


def test_every_writer_echoes_the_defaults_alike(monkeypatch, tmp_path):
    cfg = _cfg()
    echoes = _echoes(cfg, monkeypatch, tmp_path)
    expected = restart.configuration_echo(cfg)
    for road, echo in echoes.items():
        assert echo == expected, road
        # Every writer encodes the header with this serializer. Keep the
        # configuration member's UTF-8 bytes and key order fixed too.
        assert json.dumps(echo, allow_nan=False).encode("utf-8") == \
            json.dumps(expected, allow_nan=False).encode("utf-8"), road
    # At the defaults every default-off key is absent, as in a header
    # written before the field existed, and every other field is echoed.
    assert not DEFAULT_OFF & set(expected)
    # Output export options are not checkpointed forecast settings.
    assert not {"grib2", "grib2_out", "verify_visuals"} & set(expected)
    from woof.config import CHEM_RUN_FIELDS, FIRE_RUN_FIELDS
    assert set(expected) == ({f.name for f in dataclasses.fields(cfg)}
                             - DEFAULT_OFF - {"aercu_opt", "kf_edrates"} - set(CHEM_RUN_FIELDS)
                             - set(FIRE_RUN_FIELDS))


def test_inactive_fire_does_not_change_prior_checkpoint_identity():
    """ifire 0 omits the whole fire block, so pre-fire headers still match."""
    from dataclasses import replace
    from woof.config import FIRE_RUN_FIELDS

    cfg = _cfg()
    prior = dataclasses.asdict(cfg)
    for name in FIRE_RUN_FIELDS:
        prior.pop(name)
    unused = replace(cfg, fire_num_ignitions=2, sr_x=4, sr_y=4)
    assert restart.configuration_echo(unused) == restart.configuration_echo(cfg)
    restart._require_config_match(prior, unused, "fire-off-checkpoint")


@pytest.mark.parametrize("live", [{"ifire": 2, "sr_x": 4, "sr_y": 4}])
def test_active_fire_refuses_a_fire_off_checkpoint_both_ways(live):
    from woof.config import FIRE_RUN_FIELDS

    off = restart.configuration_echo(_cfg())
    assert not set(FIRE_RUN_FIELDS) & set(off)
    on = _cfg(**live)
    with pytest.raises(restart.RestartMismatchError, match="ifire"):
        restart._require_config_match(off, on, "fire-off-to-on")
    on_echo = restart.configuration_echo(on)
    assert set(FIRE_RUN_FIELDS) <= set(on_echo)
    with pytest.raises(restart.RestartMismatchError, match="ifire"):
        restart._require_config_match(on_echo, _cfg(), "fire-on-to-off")


@pytest.mark.parametrize("fork", [{}, dict(simple_dir_fdb=1, enh_vermix=True,
                                         flam_part=0.75, aer_drydep_opt=111)])
def test_every_writer_echoes_active_chemistry_alike(monkeypatch, tmp_path, fork):
    from woof.config import CHEM_RUN_FIELDS

    # The smoke fork's keys (c363fd55ff, fc1e2df360) are absent at their
    # defaults so chem checkpoints written before them keep their digest
    # (tests/test_restart_287_header.py); stated, every writer echoes them.
    fork = restart.CHEM_FORK_RUN_DEFAULTS
    for cfg, fork_echoed in (
            (_cfg(chem_sets="tracer_test"), set()),
            (_cfg(chem_sets="tracer_test", aer_drydep_opt=111,
                  flam_part=0.5), {"aer_drydep_opt", "flam_part"})):
        expected = restart.configuration_echo(cfg)
        assert set(CHEM_RUN_FIELDS) - set(fork) <= expected.keys()
        assert set(fork) & expected.keys() == fork_echoed
        for road, echo in _echoes(cfg, monkeypatch, tmp_path).items():
            assert echo == expected, road


def test_inactive_chemistry_does_not_change_prior_checkpoint_identity():
    from dataclasses import replace
    from woof.config import CHEM_RUN_FIELDS

    cfg = _cfg()
    prior = dataclasses.asdict(cfg)
    for name in CHEM_RUN_FIELDS:
        prior.pop(name)
    unused = replace(cfg, chem_adv_opt=2, kemit=17, dust_alpha=3.0,
                     aer_ra_feedback=1)
    assert restart.configuration_echo(unused) == restart.configuration_echo(cfg)
    restart._require_config_match(prior, unused, "chemistry-off-checkpoint")


@pytest.mark.parametrize("chem_sets", ["", "tracer_test"])
def test_every_writer_default_fork_echo_is_admitted(
        monkeypatch, tmp_path, chem_sets):
    cfg = _cfg(chem_sets=chem_sets)
    for road, echo in _echoes(cfg, monkeypatch, tmp_path).items():
        restart._require_config_match(echo, cfg, tmp_path / f"{road}.npz")


def test_default_fork_checkpoint_restores_the_actual_resident_words(
        monkeypatch, tmp_path):
    from test_restart import _fill_serialized

    cfg = _cfg()
    state, _ = _shim_driver_state(cfg, monkeypatch)
    _fill_setup(state)
    _fill_serialized(state, seed=20261004)
    expected = {name: getattr(state, name).tobytes()
                for name in restart.serialized_state_attrs(state)
                if getattr(state, name, None) is not None}
    path = restart.write_restart(tmp_path / "default-fork.npz", state, cfg)
    header = restart.read_restart_header(path)
    assert not {"diff_6th_form", "diff_6th_factor2", "upper_wind_limiter_form",
                "mp_zero_out", "mp_zero_out_all", "mp_zero_out_thresh"} & set(header["config"])
    fresh, _ = _shim_driver_state(cfg, monkeypatch)
    _fill_setup(fresh)
    restart.restore_restart(path, fresh, cfg)
    for name, value in expected.items():
        assert getattr(fresh, name).tobytes() == value, name


@pytest.mark.parametrize("stored,live,field", [
    ({}, {"diff_6th_form": "noaa_wrf39"}, "diff_6th_form"),
    ({}, {"diff_6th_factor2": 0.04}, "diff_6th_factor2"),
    ({}, {"upper_wind_limiter_form": "noaa_wrf39"}, "upper_wind_limiter_form"),
    ({}, {"mp_zero_out": 1}, "mp_zero_out"),
    ({"mp_zero_out": 1}, {"mp_zero_out": 1, "mp_zero_out_all": 1}, "mp_zero_out_all"),
    ({"mp_zero_out": 1}, {"mp_zero_out": 1, "mp_zero_out_thresh": 2.0e-8}, "mp_zero_out_thresh"),
])
def test_nondefault_fork_checkpoint_changes_still_refuse(stored, live, field):
    echo = restart.configuration_echo(_cfg(**stored))
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(echo, _cfg(**live), "changed-fork-checkpoint")
    reverse = restart.configuration_echo(_cfg(**live))
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(reverse, _cfg(**stored), "changed-fork-checkpoint")


def test_inactive_zero_out_controls_follow_the_writer_omission_rule():
    cfg = _cfg(mp_zero_out=0, mp_zero_out_all=1, mp_zero_out_thresh=2.0e-8)
    echo = restart.configuration_echo(cfg)
    restart._require_config_match(echo, _cfg(), "inactive-zero-out-checkpoint")


@pytest.mark.parametrize("field,value", [("gsfcgce_hail", 1), ("gsfcgce_2ice", 1)])
def test_active_goddard_switch_changes_refuse_both_resume_directions(field, value):
    """The column-switch scope repair must keep active physics binding."""
    original = _cfg(moist=True, mp_physics=97)
    changed = _cfg(moist=True, mp_physics=97, **{field: value})
    for stored, live in ((original, changed), (changed, original)):
        with pytest.raises(restart.RestartMismatchError, match=field):
            restart._require_config_match(restart.configuration_echo(stored), live,
                                          "changed-goddard-checkpoint")


def test_old_inactive_column_switch_echo_resumes_but_active_one_still_binds():
    cfg = _cfg(moist=True, mp_physics=8)
    old_echo = restart.configuration_echo(cfg)
    old_echo.update(gsfcgce_hail=1, gsfcgce_2ice=1)
    restart._require_config_match(old_echo, cfg, "old-unscoped-column-switches")


@pytest.mark.parametrize("case", ["generic_dry", "non_feature_moist"])
@pytest.mark.parametrize("inactive_nondefaults", [False, True])
def test_chemistry_off_emitted_config_bytes_match_recovery_staging(
        case, inactive_nondefaults):
    """Actual checkpoint configuration JSON is unchanged by the opt-in block."""
    from woof.config import RunConfig

    baseline = json.loads((Path(__file__).parent / "data" /
                           "aq_off_emitted_config_bytes.json").read_text())
    assert baseline["staging_sha"] == "00bbfcf9a91723125b4a1328248e90b66e611256"
    row = baseline["cases"][case]
    # These bytes were pinned under the measured terrain clock, the default
    # until 2.8.8; the local-face default is echoed and is checked in
    # test_the_terrain_clock_default_is_echoed_and_measured_drops_out.
    # ... and under the WRF 4.6.1 solar generation, the default until 2.9.0;
    # the WRF 4.8 default is echoed (tests/test_restart.py
    # test_the_wrf480_solar_default_moves_only_the_solar_binding).
    # ... and before the 2.9.7 hydrometeor handover numbers (HN1), which
    # bind under the moist case's Thompson; off is every earlier header's ring.
    # ... and before the Thompson rain-snow collection closure (FQ5), which
    # binds there too; off is what every earlier header ran.
    # ... and before 3.0.20 opened the model top by default.
    cfg = RunConfig(**{"top_lid": True,
                       "terrain_clock": "measured",
                       "solar_generation": "wrf_461",
                       "hydrometeor_handover_numbers": False,
                       "thompson_rain_snow_closure": False,
                       "thompson_lamc_updated_rc": False,
                       "thompson_warm_rime_to_rain": False,
                       **row["constructor"]})
    if inactive_nondefaults:
        cfg = dataclasses.replace(cfg, chem_adv_opt=2, kemit=17,
                                  dust_alpha=3.0, aer_ra_feedback=1)
    encoded = json.dumps(restart.configuration_echo(cfg), sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    assert encoded == row["config_json"].encode()
    assert hashlib.sha256(encoded).hexdigest() == row["config_sha256"]
    digest = json.dumps(restart._configuration_digest_values(
        dataclasses.asdict(cfg)), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()
    assert digest == row["digest_json"].encode()


@pytest.mark.parametrize("field", ["tke_mix2_off", "tke_mix6_off"])
def test_sms_filter_default_omission_resumes_and_changes_refuse(field):
    cfg = _cfg(km_opt=5, bl_pbl_physics=0)
    old = restart.configuration_echo(cfg)
    for key in ("tke_adv_opt", "sfs_opt", "m_opt",
                "tke_mix2_off", "tke_mix6_off"):
        assert key not in old
    restart._require_config_match(old, cfg, "pre-sms-controls")
    changed = dataclasses.replace(cfg, **{field: True})
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(old, changed, "changed-sms-filter")
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(restart.configuration_echo(changed), cfg,
                                      "removed-sms-filter")


def test_every_writer_echoes_prescribed_source_identity_alike(monkeypatch, tmp_path):
    """Each memory road binds the same manifest and binary member hashes."""
    from test_rrtmg_smoke_manifest import _fixture
    from woof.core.rrtmg_smoke_identity import SMOKE_IDENTITY_KEY

    source = tmp_path / "source"
    source.mkdir()
    path, raw = _fixture(source)
    # Configuration serialization uses the existing NumPy state shim. The
    # source mode admission is covered by test_rrtmg_smoke_source_doors.
    cfg = _cfg(nz=2, rrtmg_smoke_manifest=str(path))
    echoes = _echoes(cfg, monkeypatch, tmp_path)
    expected = restart.configuration_echo(cfg)
    for road, echo in echoes.items():
        assert json.dumps(echo).encode() == json.dumps(expected).encode(), road
        assert echo[SMOKE_IDENTITY_KEY]["frames"][0]["value"]["sha256"] == \
            raw["frames"][0]["value"]["sha256"]


def test_member_surface_provenance_does_not_change_checkpoint_config_echo_bytes(monkeypatch, tmp_path):
    cfg = _cfg()
    receipt = {"identity": {"member_id": 7, "seed": 907,
               "options": {"kind": "surface-state", "sst_offset_k": 1.0}},
               "receipt": {"realized_fp32_hex": "0000803f0000803f"}}
    expected = json.dumps(restart.configuration_echo(cfg), allow_nan=False).encode("utf-8")
    for road, echo in _echoes(cfg, monkeypatch, tmp_path, surface_receipt=receipt).items():
        assert json.dumps(echo, allow_nan=False).encode("utf-8") == expected, road
        assert not {"ensemble", "perturbation", "seed", "member_id"} & echo.keys()


def _with_handover(cfg, kept):
    """HN1 (2.9.7) is default on and echoed where its scheme reads it
    (Thompson and Morrison), so a moved field selected under Thompson keeps
    it as well."""
    from woof.correct_mode import key_in_scope
    key = "hydrometeor_handover_numbers"
    if getattr(cfg, key) is True and key_in_scope(key, dataclasses.asdict(cfg)):
        return set(kept) | {key}
    return set(kept)


#: MOVED rows that run a cumulus scheme, which the fake checkpoint state
#: here carries no callable for; the digest test still covers their echo.
_NEEDS_CUMULUS_CALLABLE = frozenset({"gf_deep_rain_evaporation_booking", "gf_thin_layer_downdraft"})
#: MOVED rows that run RUC, whose checkpoint writer needs the RUC parameter
#: bundle initialize_physics builds; the digest test still covers their echo.
_NEEDS_RUC_BUNDLE = frozenset({"ruc_generation"})
#: MOVED rows that run a radiation scheme, which the fake checkpoint state
#: here carries no callable for; the digest test still covers their echo.
_NEEDS_RADIATION_CALLABLE = frozenset({"eclipse_dims_every_shortwave"})
#: MOVED rows that run Noah-MP, whose checkpoint writer needs the Noah-MP
#: parameter bundle initialize_physics builds; the digest test still covers
#: their echo.
_NEEDS_NOAHMP_BUNDLE = frozenset({"noahmp_dvic_defined_start", "noahmp_dvic_capacity_base_floor",
                                  "noahmp_dvic_i0_moisture_floor"})


@pytest.mark.skipif(_wrf_exact.ENABLED, reason=_EXACT_REASON)
@pytest.mark.parametrize("field", sorted(
    set(MOVED) - _NEEDS_CUMULUS_CALLABLE - _NEEDS_RUC_BUNDLE - _NEEDS_NOAHMP_BUNDLE
    - _NEEDS_RADIATION_CALLABLE))
def test_every_writer_echoes_a_moved_field_alike(monkeypatch, tmp_path, field):
    overrides, kept = MOVED[field]
    if overrides.get("obstacle_file"):
        # The checkpoint's physics identity binds the buildings product's
        # bytes, so the named product has to exist.
        monkeypatch.chdir(tmp_path)
        (tmp_path / overrides["obstacle_file"]).write_bytes(b"buildings")
    cfg = _cfg(**overrides)
    kept = _with_handover(cfg, kept)
    echoes = _echoes(cfg, monkeypatch, tmp_path)
    expected = restart.configuration_echo(cfg)
    for road, echo in echoes.items():
        assert echo == expected, road
        assert json.dumps(echo, allow_nan=False).encode("utf-8") == \
            json.dumps(expected, allow_nan=False).encode("utf-8"), road
    assert DEFAULT_OFF & set(expected) == kept
    for key in kept:
        assert expected[key] == getattr(cfg, key), key


@pytest.mark.skipif(_wrf_exact.ENABLED, reason=_EXACT_REASON)
def test_the_digest_drops_what_the_echo_drops():
    """The configuration digest reads the echo's drops, so a default-off
    field absent from one is absent from the other."""
    for overrides, kept in [({}, set())] + list(MOVED.values()):
        cfg = _cfg(**overrides)
        digest = restart._configuration_digest_values(dataclasses.asdict(cfg))
        assert DEFAULT_OFF & set(digest) == _with_handover(cfg, kept), overrides


@pytest.mark.parametrize("field", (
    "bl_mynn_version", "bl_mynn_gsd41_unsquared_qtke",
    "bl_mynn_cloud_tendency_form", "swint_opt", "aer_opt", "alb_sol",
    "obstacle_opt", "obstacle_relax_factor", "obstacle_heat_opt",
    "obstacle_diffusion_opt",
    "nest_loglaw_fill",
    "obstacle_indoor_temperature",
))
def test_inherited_default_off_fields_bind_both_restart_directions(field):
    """An old header may omit the default, never an active selector."""
    default = _cfg()
    legacy = restart.configuration_echo(default)
    assert field not in legacy
    restart._require_config_match(legacy, default, "legacy-default.npz")
    overrides, _kept = MOVED[field]
    changed = _cfg(**overrides)
    active = restart.configuration_echo(changed)
    assert active[field] == getattr(changed, field)
    restart._require_config_match(active, changed, "active-selector.npz")
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(legacy, changed, "legacy-default.npz")
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(active, default, "active-selector.npz")


def test_current_echo_resumes_with_omitted_fork_dycore_defaults():
    cfg = _cfg()
    echo = restart.configuration_echo(cfg)
    assert not {"diff_6th_form", "diff_6th_factor2", "upper_wind_limiter_form",
                "mp_zero_out", "mp_zero_out_thresh", "mp_zero_out_all"} & set(echo)
    restart._require_config_match(echo, cfg, "current.npz")


def test_unread_zero_out_knobs_do_not_refuse_continuation():
    stored = _cfg(mp_zero_out=0, mp_zero_out_thresh=2.0e-5, mp_zero_out_all=1)
    live = _cfg(mp_zero_out=0, mp_zero_out_thresh=1.0e-8, mp_zero_out_all=0)
    restart._require_config_match(dataclasses.asdict(stored), live, "off.npz")
    restart._require_config_match(restart.configuration_echo(stored), live, "off-echo.npz")


@pytest.mark.parametrize("name,value", [("mp_zero_out_thresh", 2.0e-5), ("mp_zero_out_all", 1)])
def test_active_zero_out_knobs_still_bind_continuation(name, value):
    stored = _cfg(mp_zero_out=1)
    live = _cfg(mp_zero_out=1, **{name: value})
    with pytest.raises(restart.RestartMismatchError, match=name):
        restart._require_config_match(restart.configuration_echo(stored), live, "on.npz")


@pytest.mark.parametrize("name", ["mp_zero_out_thresh", "mp_zero_out_all"])
def test_active_zero_out_cannot_restore_an_unrecorded_read_knob(name):
    cfg = _cfg(mp_zero_out=1)
    stored = restart.configuration_echo(cfg)
    stored.pop(name)
    with pytest.raises(restart.RestartMismatchError, match=name):
        restart._require_config_match(stored, cfg, "incomplete-on.npz")


@pytest.mark.parametrize("field", ["diff_6th_form", "mp_zero_out", "upper_wind_limiter_form"])
def test_omitted_dycore_default_still_refuses_an_active_selector(field):
    overrides, _kept = MOVED[field]
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(restart.configuration_echo(_cfg()), _cfg(**overrides), "default.npz")


@pytest.mark.parametrize("overrides", [{}, {"moist": True, "mp_physics": 6}])
@pytest.mark.parametrize("theme", ["paper", "woof-light", "woof-dark", "inherited"])
def test_renderer_environment_preserves_checkpoint_config_bytes(
        monkeypatch, tmp_path, overrides, theme):
    """Renderer settings must not enter any memory road's checkpoint echo."""
    cfg = _cfg(**overrides)
    before_root, after_root = tmp_path / "before", tmp_path / "after"
    before_root.mkdir()
    after_root.mkdir()
    before = _echoes(cfg, monkeypatch, before_root)
    if theme == "inherited":
        theme_file = tmp_path / "site-theme.json"
        theme_file.write_text(json.dumps({"extends": "woof-dark", "name": "site"}),
                              encoding="utf-8")
        theme = str(theme_file)
    for key, value in {
            "RUSTWX_THEME": theme, "RUSTWX_RADAR_COLORS": "nws",
            "RUSTWX_WIND_STREAMLINES": "1"}.items():
        monkeypatch.setenv(key, value)
    after = _echoes(cfg, monkeypatch, after_root)

    def payload(echo):
        return json.dumps(echo, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")

    expected = payload(restart.configuration_echo(cfg))
    assert {payload(echo) for echo in before.values()} == {expected}
    assert {payload(echo) for echo in after.values()} == {expected}


@pytest.mark.parametrize("overrides", [{}, {
    "diff_6th_form": "noaa_wrf39", "diff_6th_factor2": 0.04,
    "upper_wind_limiter_form": "noaa_wrf39", "mp_zero_out": 2,
    "mp_zero_out_all": 1, "mp_zero_out_thresh": 1.0e-8,
}])
def test_every_writer_echo_resumes_its_unchanged_dycore(
        monkeypatch, tmp_path, overrides):
    """A written echo must accept the configuration that produced it."""
    cfg = _cfg(**overrides)
    for road, echo in _echoes(cfg, monkeypatch, tmp_path).items():
        restart._require_config_match(echo, cfg, road)


@pytest.mark.parametrize("key,value", [
    ("diff_6th_form", "noaa_wrf39"),
    ("diff_6th_factor2", 0.04),
    ("upper_wind_limiter_form", "noaa_wrf39"),
    ("mp_zero_out", 2),
])
def test_omitted_dycore_default_refuses_an_enabled_or_changed_value(key, value):
    cfg = _cfg()
    echo = restart.configuration_echo(cfg)
    assert key not in echo
    restart._require_config_match(echo, cfg, "checkpoint")
    with pytest.raises(ValueError, match=key):
        restart._require_config_match(
            echo, dataclasses.replace(cfg, **{key: value}), "checkpoint")


def test_omitted_staged_dycore_defaults_restore_the_same_configuration(tmp_path):
    cfg = _cfg()
    restart._require_config_match(restart.configuration_echo(cfg), cfg, tmp_path / "state.npz")


@pytest.mark.parametrize("key,value", (
    ("diff_6th_form", "noaa_wrf39"), ("diff_6th_factor2", 0.04),
    ("mp_zero_out", 2), ("mp_zero_out_thresh", 1.0e-12),
    ("mp_zero_out_all", 1), ("upper_wind_limiter_form", "noaa_wrf39"),
))
def test_missing_staged_dycore_selector_refuses_a_changed_value(tmp_path, key, value):
    cfg = _cfg()
    header = restart.configuration_echo(cfg)
    overrides = {key: value}
    if key in ("mp_zero_out_thresh", "mp_zero_out_all"):
        overrides["mp_zero_out"] = 2
    changed = dataclasses.replace(cfg, **overrides)
    with pytest.raises(restart.RestartMismatchError, match=key):
        restart._require_config_match(header, changed, tmp_path / "state.npz")


def test_unread_zero_out_parameters_do_not_block_an_off_restart(tmp_path):
    cfg = _cfg(mp_zero_out=0, mp_zero_out_thresh=1.0e-12, mp_zero_out_all=1)
    restart._require_config_match(restart.configuration_echo(cfg), cfg, tmp_path / "state.npz")


@pytest.mark.parametrize("option,default", [("grib2", False), ("verify_visuals", True)])
def test_output_choices_preserve_every_actual_writer_echo(monkeypatch, tmp_path, option, default):
    """Output options stay outside the configuration in all three headers."""
    from woof.runplan import PLAN_SCHEMA, build_plan, resolve_plan
    from test_case_data import make_case_toml

    config = make_case_toml(tmp_path)
    document = {"schema": PLAN_SCHEMA, "name": "writer-output-choice", "route": "experiment",
                "config": {"path": str(config)}, "output_root": str(tmp_path / "run")}
    ordinary = build_plan(document, source="writer-output-choice", base_dir=tmp_path, sha256="0" * 64)
    assert ordinary.run_options[option] is default
    echoes = []
    for selected in (False, True):
        plan = build_plan({**document, "run_options": {option: selected}},
                          source="writer-output-choice", base_dir=tmp_path, sha256="0" * 64)
        assert plan.run_options[option] is selected
        _, experiment, _ = resolve_plan(plan, require_inputs=False)
        folder = tmp_path / str(selected)
        folder.mkdir()
        echoes.append(_echoes(experiment.domains[0].run, monkeypatch, folder))
    before, after = echoes
    for road in ("resident", "streamed", "store"):
        assert json.dumps(before[road], allow_nan=False).encode("utf-8") == \
            json.dumps(after[road], allow_nan=False).encode("utf-8"), road
        assert option not in before[road] and option not in after[road]


def test_the_terrain_clock_default_is_echoed_and_measured_drops_out():
    """From 2.8.8 the default terrain clock is "local_face", and it binds:
    a header without the key ran "measured" (every earlier header), so the
    echo keeps dropping "measured" and an earlier checkpoint resumes only
    under "measured".  Breakage the binding prevents: a head-bound tree
    re-derives its clock as each boundary interval arrives, so a resume
    under the other clock can take a different step later in the run."""
    from dataclasses import replace
    from woof.config import TERRAIN_CLOCK_RESTART_BREAK_NOTICE

    default = _cfg()
    assert default.terrain_clock == "local_face"
    echo = restart.configuration_echo(default)
    assert echo["terrain_clock"] == "local_face"
    measured = replace(default, terrain_clock="measured")
    legacy = restart.configuration_echo(measured)
    assert "terrain_clock" not in legacy
    pinned = restart.configuration_echo(replace(default, terrain_clock="pinned"))
    assert pinned["terrain_clock"] == "pinned"
    digest = restart._configuration_digest_values(dataclasses.asdict(measured))
    assert "terrain_clock" not in digest
    assert restart._configuration_digest_values(
        dataclasses.asdict(default))["terrain_clock"] == "local_face"
    # An earlier header resumes under "measured" and under nothing else;
    # the refusal under the new default says why and what to write.
    restart._require_config_match(legacy, measured, "earlier.npz")
    with pytest.raises(restart.RestartMismatchError,
                       match="terrain_clock") as caught:
        restart._require_config_match(legacy, default, "earlier.npz")
    assert TERRAIN_CLOCK_RESTART_BREAK_NOTICE in str(caught.value)
    with pytest.raises(restart.RestartMismatchError,
                       match="terrain_clock") as caught:
        restart._require_config_match(echo, measured, "new.npz")
    assert TERRAIN_CLOCK_RESTART_BREAK_NOTICE not in str(caught.value)
    restart._require_config_match(echo, default, "new.npz")
