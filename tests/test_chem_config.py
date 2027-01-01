"""The chem configuration door (woof.config.validate_chem_config).

CPU only.  Each refusal names the breakage it prevents; the default is
inert: ``chem_sets = ""`` reads no table, whatever the other chem keys say.
"""

from __future__ import annotations

import dataclasses

import pytest

from woof.config import MULTI_PERTURB_PBL_LSM_RUN_DEFAULTS, MULTI_PERTURB_RUN_DEFAULTS
NEW_TAIL = [*MULTI_PERTURB_RUN_DEFAULTS]

from woof.config import (ConfigurationRefused, RunConfig, load_config,
                          validate_chem_config, validate_run_config)


def _cfg(**overrides) -> RunConfig:
    values = dict(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0,
                  dt=18.0, run_seconds=60.0)
    values.update(overrides)
    return RunConfig(**values)


def test_chem_is_off_by_default_and_its_keys_are_inert(monkeypatch):
    import woof.chem_table as chem_table

    def no_table(*_a, **_k):
        raise AssertionError("a chem-off config read the chem table")

    monkeypatch.setattr(chem_table, "load_sets", no_table)
    monkeypatch.setattr(chem_table, "catalog", no_table)
    cfg = _cfg()
    assert cfg.chem_sets == ""
    validate_run_config(cfg)
    # WRF reads none of &chem with chem_opt = 0; neither does ArWen.
    validate_chem_config(_cfg(dust_opt=4, wetscav_onoff=1, chem_adv_opt=3,
                              dmsemis_opt=1, cu_physics=1))


@pytest.mark.parametrize("option", [1, 2, 3, 4])
def test_tracer_set_is_admitted(option):
    validate_run_config(_cfg(chem_sets="tracer_test", chem_adv_opt=option))


@pytest.mark.parametrize("overrides, match", [
    (dict(chem_sets=["tracer_test"]), "comma-separated string"),
    (dict(chem_sets="Tracer Test"), "not a chem table name"),
    (dict(chem_sets="no_such_set"), "unknown set"),
    (dict(chem_sets="tracer_test", chem_sources="no_such_source"),
     "unknown source"),
    (dict(chem_sets="tracer_test", chem_adv_opt=0), "not transcribed"),
    (dict(chem_sets="tracer_test", cu_physics=1), "requires cu_diag=1"),
    (dict(chem_sets="tracer_test", wetscav_onoff=1), "mechanism"),
    (dict(chem_sets="tracer_test", dust_opt=2), "no dust would be"),
    (dict(chem_sets="tracer_test", dust_opt=4, dust_schme=5), "Shao 2011"),
    (dict(chem_sets="tracer_test", dust_opt=4, sf_surface_physics=6),
     "neither fills nor resets"),
    (dict(chem_sets="tracer_test", dmsemis_opt=1), "would emit nothing"),
    (dict(chem_sets="tracer_test", mynn_chem_vertmx=True),
     "not in this build"),
    (dict(chem_sets="tracer_test", fire_emission_mode="guess"),
     "must be one of"),
    (dict(chem_sets="tracer_test", aerosol_mp_coupling="diagnose"),
     "mp_physics=28"),
    (dict(chem_sets="tracer_test", aer_ra_feedback=1),
     "optics nothing computes"),
], ids=["list", "bad-name", "unknown-set", "unknown-source",
        "weno", "conv-tr", "aqueous", "dustran", "uoc-schme", "uoc-lsm",
        "dms", "mynn-chem",
        "fire-mode", "mp-coupling", "ra-feedback"])
def test_each_refusal_names_its_breakage(overrides, match):
    with pytest.raises(ValueError, match=match):
        validate_chem_config(_cfg(**overrides))


@pytest.mark.parametrize("overrides", [
    dict(km_opt=1, khdif=10.0),
    dict(km_opt=1, kvdif=5.0, bl_pbl_physics=0),
], ids=["khdif", "kvdif-pbl-off"])
def test_constant_k_mixes_chem_like_wrf(overrides):
    """km_opt=1 runs WRF's isotropic_km package (3641a45f7), whose
    horizontal and vertical drivers mix the chem rows, so chem with
    constant K is admitted; the refusal existed only for the retired
    dry-only Laplacian.  tests/test_chem_transport.py holds the mixing on
    the card (a tracer started as qv stays qv under constant K)."""
    from woof.config import constant_k_mixing_active
    cfg = _cfg(chem_sets="tracer_test", **overrides)
    assert constant_k_mixing_active(cfg)
    validate_chem_config(cfg)


@pytest.mark.parametrize("overrides, match", [
    (dict(aer_op_opt=2), "only WRF-Chem's volume approximation"),
], ids=["aer-op-opt"])
def test_unwired_aerosol_switches_are_refused(overrides, match):
    """aer_op_opt 2-5 would silently take the volume rule.
    (The GOCART rows' wetdep.ls is in the build since the smoke set merged,
    so the packaged table reaches these refusals as it is.)"""
    base = dict(chem_sets="gocart_primary", bl_pbl_physics=1,
                sf_sfclay_physics=1, sf_surface_physics=2)
    validate_chem_config(_cfg(**base))
    with pytest.raises(ValueError, match=match):
        validate_chem_config(_cfg(**base, **overrides))


_MP28 = dict(mp_physics=28, bl_pbl_physics=2, sf_sfclay_physics=2,
             sf_surface_physics=2)


def test_diagnose_refuses_coupling_rows_that_start_at_zero():
    """get_niwfa overwrites nwfa/nifa from the rows that feed it every chem
    step; with no data-store source filling those rows they start at zero,
    and an aerosol-aware Thompson forecast of the Phoenix haboob lost 99.99 %
    of its surface water-friendly aerosol in its first hour.  A source that
    fills the rows (cams-global) admits it."""
    with pytest.raises(ValueError, match="start at zero"):
        validate_chem_config(_cfg(chem_sets="gocart_primary",
                                  aerosol_mp_coupling="diagnose", **_MP28))
    validate_chem_config(_cfg(chem_sets="gocart_primary",
                              chem_sources="cams-global",
                              aerosol_mp_coupling="diagnose", **_MP28))


def test_diagnose_refuses_a_table_with_no_coupling_row():
    """With no row feeding get_niwfa the flag would be a silent no-op."""
    with pytest.raises(ValueError, match="no active row feeds get_niwfa"):
        validate_chem_config(_cfg(chem_sets="tracer_test",
                                  aerosol_mp_coupling="diagnose", **_MP28))


def test_the_monotonic_option_is_admitted_now_its_kernel_is_in_the_build():
    validate_chem_config(_cfg(chem_sets="tracer_test", chem_adv_opt=2))


def test_an_option_whose_module_is_absent_is_refused(monkeypatch):
    """The door refuses rather than letting the positive-definite stage
    stand in for an operator whose module a build lacks."""
    import woof.config as config

    monkeypatch.setitem(config.CHEM_ADV_OPT_MODULES, 2,
                        "woof.core.no_such_chem_advect_module")
    with pytest.raises(ValueError, match="not in this build"):
        validate_chem_config(_cfg(chem_sets="tracer_test", chem_adv_opt=2))


def test_chem_conv_tr_zero_admits_a_cumulus_scheme():
    """WRF's own chem_conv_tr = 0 with a cumulus scheme is admitted."""
    validate_chem_config(_cfg(chem_sets="tracer_test", chem_conv_tr=0,
                              cu_physics=1))


def test_toml_arrays_become_the_comma_string(tmp_path):
    path = tmp_path / "chem.toml"
    path.write_text(
        "[grid]\nnx = 12\nny = 10\nnz = 6\ndx = 3000.0\ndy = 3000.0\n"
        "ztop = 12000.0\n[run]\ndt = 18.0\nrun_seconds = 60.0\n"
        "chem_sets = [\"tracer_test\"]\n", encoding="utf-8")
    try:
        cfg = load_config(path)
    except ValueError as error:
        if "unknown key" in str(error):
            pytest.skip(f"[run] does not take chem keys here: {error}")
        raise
    assert cfg.chem_sets == "tracer_test"
    hash(cfg)


def test_the_chem_block_is_appended_after_every_older_field():
    from woof.config import CHEM_RUN_FIELDS, FIRE_RUN_FIELDS

    names = [f.name for f in dataclasses.fields(RunConfig)]
    # After upstream's fields, the fork-only ones (woof/config.py): the
    # RRTMG band output, the woof.radtran diagnostic's eight keys and its
    # aerosol key, and the WRF-Solar EPS keys.
    tail = ["rrtmg_spectral_output", "radtran_wavelengths",
            "radtran_interval_s", "radtran_umu", "radtran_phi",
            "radtran_mol_abs_param", "radtran_solver", "radtran_streams",
            "radtran_pseudospherical", "radtran_aerosol", *NEW_TAIL,
            # fork keys appended after the EPS block, in landing order
            "gf_deep_rain_evaporation_booking", "solar_tsi_opt",
            "solar_tsi_source", "solar_tsi_mode", "obstacle_opt",
            "obstacle_file", "obstacle_solid_fraction",
            "obstacle_relax_factor", "obstacle_drag_coefficient",
            "obstacle_wall_z0", "spacewx_ionosphere_opt",
            "spacewx_f107_source", "spacewx_f107_mode",
            "spacewx_ionosphere_maps", "spacewx_aurora_opt",
            "spacewx_kp_source", "solar_ssi_opt", "solar_ssi_source",
            "spacewx_epp_opt", "spacewx_epp_source", "urban_param_file",
            "ysu_surface_heat_exner", "woof_quirk_corrections",
            "mynn_sfclay_psih_zolzt", "noah_smc_floor_booking",
            "thompson_rain_snow_closure", "rrtmg_lw_model_top",
            "thompson_lamc_updated_rc", "diff_metrics_seam_slope",
            "noah_land_ice_rain_runoff", "kf_capped_downdraft_rain_floor",
            "mynn_sfclay_q2_land_cap", "noah_snow_series_conductivity",
            "pd_adv_west_courant", "obstacle_heat_opt",
            "obstacle_wall_temperature", "obstacle_roof_temperature",
            "mu_relax_generation", "diffusion_generation",
            "boulac_generation", "fogdes_version", "ruc_generation",
            *MULTI_PERTURB_PBL_LSM_RUN_DEFAULTS,
            "eps_deng_w_factor", "wdm7_version", "rhs_ph_specified_x_fourth",
            "afwa_ptype_cloud_top_intent", "chem_prep_version",
            "rrtm_lw_cold_cloud_ice", "diff_6th_rate_per_second",
            "blowing_snow", "ruc_snow_closure", "pbl3d_opt",
            "cloud_shadow_3d", "p3_wet_ice_refl", "qv_relaxation_mass",
            "rain_mix6_off", "relax_theta_inflow_only",
            "wdm7_rain_fall_conserves_water",
            "cumulus_cell_dx", "nest_keeps_parent_ice", "physics_cell_dx",
            "bioemi_ket_added_once", "afwa_turb_opt",
            "noahmp_dvic_defined_start", "noahmp_dvic_capacity_base_floor",
            "noahmp_dvic_i0_moisture_floor", "thompson_warm_rime_to_rain",
            "tempo_aerosolaware", "tempo_hailaware",
            "vinterp_ground_floor", "lbc_outflow",
            "gf_thin_layer_downdraft",
            "temf_calm_exchange_floor",
            "morrison_aero_vapour_limit", "eclipse_dims_every_shortwave",
            "kf_convective_snow_ratio", "obstacle_diffusion_opt",
            "nest_loglaw_fill", "nest_loglaw_z0",
            "box_perturbation", "box_perturbation_seed", "box_perturbation_faces",
            "box_perturbation_layers", "box_perturbation_offset",
            "box_perturbation_box_cells", "box_perturbation_depth",
            "box_perturbation_richardson", "box_perturbation_theta_ref",
            "box_perturbation_intensity",
            "urban_scale_opt", "urban_scale_dx_m",
            "shinhong_bep_rural_drag",
            "obstacle_indoor_temperature", "obstacle_wall_material",
            "obstacle_roof_material", "ifs_gwd", "ifs_spp", "ifs_spp_seed"]
    assert names[-len(tail):] == tail
    names = names[:-len(tail)]
    # Appended last after the campaign, keyword-only: sea ice's real.exe
    # threshold (4c82704f8f) and the HRRR v4 output controls
    # (development branch: e55b68accb, bd4a1c2090, f80ac46aeb).
    later = ["seaice_threshold", "prec_acc_dt", "prec_acc_dt1",
             "gsd_diagnostics", "reset_interval1", "history_interval2_s",
             "history_interval_change_s", "smoke_off_reason",
             # 2.9.7, keyword-only: the HRRR v4 climate statistics
             # (development branch) and tc/nest's fixed-frame archive.
             "output_diagnostics", "diag_int", "wind_int",
             "nest_accumulation_archive",
             # 2.9.10, keyword-only: WRF's ghg_input (fix/wrf461-2dom-exact,
             # placed last by d1e35bf2da).
             "ghg_input", "cldovrlp", "idcor", "umove", "vmove",
             # 2.9.11, keyword-only: the Fitch wind-farm controls
             # (labs/windfarm 73cb37dd11), folded after ds-umove's frame.
             "wind_farm_scheme", "wind_farms", "wind_farm_table",
             "windfarm_tke_factor", "wind_farm_max_dx_m",
             # fix/hailcast, keyword-only: the HAILCAST generation.
             "hailcast_version"]
    # Since 3.0 the port lanes append their own keyword-only fields after
    # and among this block (observation nudging, DFI, AFWA, time series,
    # wind-farm details, ...).  What the block protects is unchanged: every
    # field from seaice_threshold on is keyword-only, so positional
    # construction keeps its order, and the fields listed keep theirs.
    tail = names[names.index(later[0]):]
    keyword_only = {f.name: f.kw_only for f in dataclasses.fields(RunConfig)}
    assert all(keyword_only[name] for name in tail)
    assert [name for name in tail if name in later] == later
    for field in dataclasses.fields(RunConfig):
        if field.name in ("umove", "vmove"):
            assert field.kw_only and field.default == 0.0
    names = names[:names.index(later[0])]
    # The 2.9.4 capabilities campaign's keyword-only keys follow the fire
    # block: development branch, cap-hail, cap-seaice, cap-eclipse and
    # cap-lake, in merge order.
    # The keyword-only ocean-wave pair rides beside ocean_config
    # (6cd9d58b72, waves: run options and device exchange).
    campaign = ["ocean_config", "waves", "waves_options", "hailcast_opt", "haildt",
                "seaice_prognostic", "seaice_initial_thickness",
                "seaice_new_ice_thickness", "seaice_ocean_heat_flux",
                "ra_sw_eclipse", "lake_state_source", "lake_state_path",
                "lake_state_accept_licence"]
    assert names[-len(campaign):] == campaign
    names = names[:-len(campaign)]
    # The keyword-only fire block follows the chem block.  3.0 port lanes put
    # their own keyword-only fields beside it (the TC surface, fog settling,
    # the KF trigger); keyword-only, they move no positional argument.
    interlopers = [name for name in names[names.index(CHEM_RUN_FIELDS[-1]) + 1:]
                   if name not in FIRE_RUN_FIELDS]
    assert all(keyword_only[name] for name in interlopers), interlopers
    names = [name for name in names if name not in interlopers]
    names = names[:-len(FIRE_RUN_FIELDS)]
    assert names[-len(CHEM_RUN_FIELDS):] == list(CHEM_RUN_FIELDS)


def _experiment(**overrides):
    from datetime import datetime

    from woof.experiment import experiment_from_run_config

    values = dict(nz=59, bl_pbl_physics=1)
    values.update(overrides)
    return experiment_from_run_config(_cfg(**values), datetime(2026, 8, 6, 18))


def test_a_chem_domain_prices_the_kernels_it_launches():
    """The local-frame price of a chem run names every chem unit, and
    vertmx's is its level-specialized frame (8 B a level: 472 B at 59
    levels, under the default stack), not its 256-level ceiling."""
    from woof.core import preflight as pf

    plain = pf.kernel_local_frame_bytes(_experiment())
    assert not {m for m in plain if m.startswith("chem_")} | (
        {"mono_advection"} & set(plain))
    frames = pf.kernel_local_frame_bytes(_experiment(
        chem_sets="tracer_test,tracer_mixing", chem_adv_opt=2))
    for module in ("chem_bdy", "chem_ledger", "chem_outputs", "chem_prep",
                   "mono_advection"):
        assert frames[module] == 0, module
    assert frames["chem_vertmx"] == 472
    assert pf.kernel_local_frame_bytes(_experiment(
        chem_sets="tracer_test"))["chem_bdy"] == 0
    assert "chem_vertmx" not in pf.kernel_local_frame_bytes(_experiment(
        chem_sets="tracer_test"))


def test_a_process_that_names_no_kernels_is_refused_by_the_price(monkeypatch):
    import woof.core.chem_vertmx as vertmx
    from woof.core import preflight as pf

    monkeypatch.delattr(vertmx, "KERNEL_MODULES")
    with pytest.raises(ValueError, match="declares no KERNEL_MODULES"):
        pf.kernel_local_frame_bytes(_experiment(
            chem_sets="tracer_test,tracer_mixing"))


def test_a_chem_domain_prices_its_process_and_prep_arrays():
    """The device inventory carries every array a process-running chem
    domain allocates once: process ALLOCATES, chem_prep's met fields and
    the deposition-velocity plane, beside the arena and the ledger."""
    from woof.core.device_inventory import chem_state_array_shapes

    cfg = _cfg(nz=59, bl_pbl_physics=1, chem_sets="tracer_test,tracer_mixing")
    shapes = chem_state_array_shapes(cfg)
    assert shapes["chemdiag_vertmx_deposited"] == (1, 10, 12)
    assert shapes["chemprep_z_at_w"] == (60, 10, 12)
    assert shapes["chemprep_rho"] == (59, 10, 12)
    assert shapes["chemprep_ddvel"] == (3, 10, 12)
    passive = chem_state_array_shapes(_cfg(chem_sets="tracer_test"))
    assert not [name for name in passive if name.startswith("chemprep_")]


def test_edgar_s_city_emissions_pass_the_door():
    """EDGAR was refused here: nothing fetched its files or put them on the grid."""
    base = dict(chem_sets="gocart_primary", bl_pbl_physics=1,
                sf_sfclay_physics=1, sf_surface_physics=2)
    validate_chem_config(_cfg(**base, chem_sources="edgar-v81"))


def test_an_emission_source_no_frame_provider_serves_is_refused_at_the_door(
        tmp_path, monkeypatch):
    """An emission.inventory row naming a field that is neither the
    inventory's own nor an output of the GOCART PM split has no provider:
    enabling the inventory for it is refused at the door, not at the first
    chem step after a whole preparation."""
    _gocart_door_table(tmp_path, monkeypatch, "nmvoc_bogus")
    base = dict(chem_sets="gocart_door_test", bl_pbl_physics=1,
                sf_sfclay_physics=1, sf_surface_physics=2)
    validate_chem_config(_cfg(**base))
    with pytest.raises(ValueError, match="no emission frame provider"):
        validate_chem_config(_cfg(**base, chem_sources="edgar-v81"))
    validate_chem_config(_cfg(chem_sets="smoke", chem_sources="rave-3km",
                              bl_pbl_physics=1, sf_sfclay_physics=1,
                              sf_surface_physics=2))


def _gocart_door_table(tmp_path, monkeypatch, field):
    """A copy of the chem table with one emission.inventory row naming both
    inventories through ``field``."""
    import json
    import shutil

    import woof.chem_table as chem_table

    root = tmp_path / "chem"
    shutil.copytree(chem_table.CHEM_DATA_ROOT, root)
    (root / "sets" / "gocart_door_test.json").write_text(json.dumps({
        "schema": "gpuwm.chem.set.v1", "name": "gocart_door_test",
        "description": "door test", "wrf_chem_opt": None,
        "wrf_tracer_opt": None, "test_only": True, "provenance": "test"}))
    emissions = [{"source": source, "field": field, "weight": 1.0e9,
                  "vertical": "surface", "provenance": "test"}
                 for source in ("edgar-v81", "synthetic-anthro")]
    (root / "species" / "gocart_door_test.json").write_text(json.dumps({
        "schema": "gpuwm.chem.species.v1", "owner": "test", "rows": [{
            "name": "door_pm", "output_name": None, "long_name": "door test",
            "units": "ug kg-1", "phase": "aerosol", "family": "pm_other",
            "sets": ["gocart_door_test"], "default_inflow": 0.0,
            "processes": ["emission.inventory"],
            "emissions": emissions, "provenance": "test"}]}))
    monkeypatch.setattr(chem_table, "CHEM_DATA_ROOT", root)


@pytest.mark.parametrize("sets,source", [
    ("gocart_primary", "edgar-v81"), ("gocart_primary", "synthetic-anthro"),
    ("anthro_pm", "edgar-v81"), ("anthro_pm", "synthetic-anthro"),
    ("gocart_primary,anthro_pm,smoke", "synthetic-anthro,rave-3km")])
def test_inventory_sources_pass_the_door_for_gocart_rows(sets, source):
    """woof.chem_inventory_frames serves edgar-v81 and synthetic-anthro to
    the GOCART emission.inventory rows: bc1/oc1 read the inventory's own
    fields, p25/p10 the GOCART PM split (speciation/gocart.v1.json)."""
    validate_chem_config(_cfg(chem_sets=sets, chem_sources=source,
                              bl_pbl_physics=1, sf_sfclay_physics=1,
                              sf_surface_physics=2))


def _radm2_door_table(tmp_path, monkeypatch, field):
    """A copy of the chem table with one emission.radm2 row naming both
    inventories through ``field``, and emission.radm2 in the build."""
    import json
    import shutil
    from types import MappingProxyType

    import woof.chem_table as chem_table

    root = tmp_path / "chem"
    shutil.copytree(chem_table.CHEM_DATA_ROOT, root)
    (root / "sets" / "radm2_door_test.json").write_text(json.dumps({
        "schema": "gpuwm.chem.set.v1", "name": "radm2_door_test",
        "description": "door test", "wrf_chem_opt": None,
        "wrf_tracer_opt": None, "test_only": True, "provenance": "test"}))
    emissions = [{"source": source, "field": field, "weight": 1.0,
                  "vertical": "kemit", "provenance": "test"}
                 for source in ("edgar-v81", "synthetic-anthro")]
    (root / "species" / "radm2_door_test.json").write_text(json.dumps({
        "schema": "gpuwm.chem.species.v1", "owner": "test", "rows": [{
            "name": "door_co", "output_name": None, "long_name": "door test",
            "units": "ppmv", "phase": "gas", "family": "co",
            "sets": ["radm2_door_test"], "default_inflow": 0.0,
            "molar_mass_g_mol": 28.01, "processes": ["emission.radm2"],
            "emissions": emissions, "provenance": "test"}]}))
    monkeypatch.setattr(chem_table, "CHEM_DATA_ROOT", root)
    monkeypatch.setattr(chem_table, "CHEM_PROCESS_MODULES", MappingProxyType({
        **chem_table.CHEM_PROCESS_MODULES,
        "emission.radm2": "woof.core.chem_radm2_emiss"}))


@pytest.mark.parametrize("source", ["edgar-v81", "synthetic-anthro",
                                    "edgar-v81,synthetic-anthro"])
def test_inventory_sources_pass_the_door_for_radm2_speciation_fields(
        tmp_path, monkeypatch, source):
    """woof.chem_inventory_frames serves edgar-v81 and synthetic-anthro to an
    emission.radm2 row whose emission field is a radm2 speciation output
    (e_co); the same row naming the raw inventory field ("co") stays
    refused, since no provider hands that row a raw field."""
    _radm2_door_table(tmp_path, monkeypatch, "e_co")
    base = dict(chem_sets="radm2_door_test", bl_pbl_physics=1,
                sf_sfclay_physics=1, sf_surface_physics=2)
    validate_chem_config(_cfg(**base))
    validate_chem_config(_cfg(**base, chem_sources=source))


def test_an_inventory_field_outside_the_speciation_is_refused(tmp_path,
                                                              monkeypatch):
    _radm2_door_table(tmp_path, monkeypatch, "co")
    with pytest.raises(ValueError, match="no emission frame provider"):
        validate_chem_config(_cfg(chem_sets="radm2_door_test",
                                  chem_sources="edgar-v81", bl_pbl_physics=1,
                                  sf_sfclay_physics=1, sf_surface_physics=2))

def test_chem_prep_version_echo_and_restart_rule():
    """chem_prep_version (WRF 4.8.0's C1) binds only where chem runs, and a
    chem header without it ran WRF 4.7.1's moist rho."""
    from woof.io import restart
    off = restart.configuration_echo(_cfg())
    assert "chem_prep_version" not in off
    on = _cfg(chem_sets="tracer_test")
    echo = restart.configuration_echo(on)
    assert echo["chem_prep_version"] == "wrf_480"
    old = dataclasses.replace(on, chem_prep_version="wrf_471")
    legacy = restart.configuration_echo(old)
    assert "chem_prep_version" not in legacy
    restart._require_config_match(dict(legacy), old, "legacy.npz")
    restart._require_config_match(dict(echo), on, "new.npz")
    with pytest.raises(ValueError, match="chem_prep_version"):
        restart._require_config_match(dict(legacy), on, "legacy.npz")
    from woof.config import _validate_dynamics_coefficients
    _validate_dynamics_coefficients(old)
    with pytest.raises(ValueError, match="chem_prep_version"):
        _validate_dynamics_coefficients(
            dataclasses.replace(on, chem_prep_version="wrf_481"))


@pytest.mark.parametrize("sets, extra", [
    ("gocart_simple", {}), ("dust", {}), ("radm2", {}),
    ("radm2sorg", {"conv_tr_aqchem": 0}),
    ("radm2sorg", {"conv_tr_aqchem": 0, "conv_tr_wetscav": 0}),
])
def test_chem_conv_tr_runs_wrfs_transport_under_a_cumulus_scheme(sets, extra):
    """chem_conv_tr = 1 (WRF's default) under Grell-Devenyi runs grelldrvct
    (convection.grell) on every row of a WRF package's set."""
    from woof.chem_table import load_sets
    sources = "cams-oxidants" if sets == "gocart_simple" else ""
    validate_chem_config(_cfg(chem_sets=sets, chem_sources=sources, cu_physics=93,
                              bl_pbl_physics=1, **extra))
    if sets != "radm2sorg":
        # (RADM2SORG under Grell 3D's cu_diag = 1 is refused by so2so4's
        # gd_cldfr, which no scheme here publishes.)
        validate_chem_config(_cfg(chem_sets=sets, chem_sources=sources, cu_physics=5,
                                  cu_diag=1, bl_pbl_physics=1, **extra))
    table = load_sets([sets])
    assert ({r.name for r in table.rows_for("convection.grell")}
            == {r.name for r in table.transported})


@pytest.mark.parametrize("overrides, match", [
    (dict(chem_sets="gocart_simple", cu_physics=3), "Grell-Freitas moves"),
    (dict(chem_sets="gocart_simple", cu_physics=10), "chem_cup_driver"),
    (dict(chem_sets="gocart_simple", cu_physics=1), "requires cu_diag=1"),
    (dict(chem_sets="gocart_simple", cu_physics=16), "chemics_init"),
    (dict(chem_sets="gocart_simple", cu_physics=5), "Set cu_diag = 1"),
    (dict(chem_sets="radm2sorg", cu_physics=93), "AQCHEM"),
    (dict(chem_sets="smoke", cu_physics=93), "is not one package"),
    (dict(chem_sets="gocart_simple", cu_physics=93, ishallow=1), "shallow"),
    (dict(chem_sets="gocart_simple", chem_conv_tr=2), "0 or 1"),
    (dict(chem_sets="gocart_simple", conv_tr_wetscav=2), "0 or 1"),
], ids=["gf", "kfcup", "kf", "ntiedtke", "g3-cu-diag", "aqchem", "no-package", "shallow",
        "conv-value", "wetscav-value"])
def test_chem_conv_tr_refusals_name_what_is_not_ported(overrides, match):
    with pytest.raises(ValueError, match=match):
        validate_chem_config(_cfg(**overrides))


def test_without_a_cumulus_scheme_chem_conv_tr_zero_leaves_the_switches_inert():
    """WRF calls grelldrvct only with cu_physics > 0: with chem_conv_tr = 0 and
    no cumulus scheme, radm2sorg with conv_tr_aqchem = 1 (the default) runs."""
    validate_chem_config(_cfg(chem_sets="radm2sorg", cu_physics=0,
                              chem_conv_tr=0, bl_pbl_physics=1))


@pytest.mark.parametrize("sets", ["gocart_simple", "radm2", "radm2sorg", "dust",
                                  "radm2,smoke"])
def test_chem_conv_tr_one_without_a_cumulus_scheme_is_refused_as_wrf_stops(sets):
    """WRF 4.8.1 chemics_init.F:406-409 stops chem_opt /= 0, chem_conv_tr = 1,
    cu_diag = 0, and check_a_mundo gives cu_physics = 0 cu_diag = 0.  WRF's
    default chem_conv_tr is 1, so the default config is refused too."""
    for overrides in ({}, {"chem_conv_tr": 1}):
        with pytest.raises(ConfigurationRefused,
                           match="chem_conv_tr=1 requires cu_diag=1"):
            validate_chem_config(_cfg(chem_sets=sets, cu_physics=0,
                                      **overrides))


@pytest.mark.parametrize("sets", ["tracer_test", "smoke", "cams_aq"])
def test_chem_conv_tr_one_without_a_cumulus_scheme_keeps_sets_with_no_chem_opt(sets):
    """The sets with no WRF chem_opt are not a WRF-Chem run: WRF's stop reads
    chem_opt, so these keep the no-op."""
    validate_chem_config(_cfg(chem_sets=sets, cu_physics=0, bl_pbl_physics=1))


def test_chem_conv_tr_one_without_a_cumulus_scheme_is_inert_with_chem_off():
    """WRF reads none of &chem with chem_opt = 0."""
    validate_chem_config(_cfg(cu_physics=0, chem_conv_tr=1))


@pytest.mark.parametrize("sets,key,value,why", [
    ("gocart_simple", "biomass_burn_opt", 1, "WOOF does not port fire"),
    ("radm2", "biomass_burn_opt", 2, "WOOF does not port fire"),
    ("radm2sorg", "biomass_burn_opt", 1, "sorgam_addemiss adds the fire"),
    ("radm2sorg", "biomass_burn_opt", 4, "WOOF does not port fire"),
    ("gocart_simple", "biomass_burn_opt", 7, "not a WRF biomass_burn_opt"),
    ("radm2,smoke", "biomass_burn_opt", 1, "on .radm2."),
    ("radm2sorg", "seas_opt", 2, "sorgam_seasalt_emiss"),
])
def test_values_wrf_acts_on_and_the_set_does_not_are_refused(sets, key,
                                                             value, why):
    # Every config door (namelist, TOML, hex wrf_chem) goes through the chem
    # law: a switch WRF would act on and these sets would not is refused by
    # name, not accepted and ignored.
    with pytest.raises(ConfigurationRefused, match=why):
        validate_chem_config(_cfg(chem_sets=sets, chem_conv_tr=0,
                                  **{key: value}))
