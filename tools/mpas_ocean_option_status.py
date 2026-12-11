"""The status column of the MPAS-Ocean option inventories (plan: hex-mpas-ocean-plan, section 1).

``G`` ported and gated (word-exact vs the v8.4.2 oracle), ``U`` ported but ungated or unread upstream,
``P`` partial (some value of the option is refused by name), ``M`` missing though v8.4.2 has it,
``E`` missing and only in E3SM v3.2.0 (the E3SM lane), ``W`` in neither upstream (woof-original).

The v8.4.2 table is by exception: an option in no set below is ``G`` (every such option is read by
``woof/hex/mpas_ocean/*.py``, which tests/test_mpas_ocean_option_status.py holds it to). The E3SM
table is derived: a name E3SM shares with v8.4.2 takes the v8.4.2 status, any other is ``E``.
"""

from __future__ import annotations

import re

STATUSES = ("G", "U", "P", "M", "E", "W")

#: init-mode options not yet ported (P1a carries the vertical grids, partial bottom cells, the cell
#: markers, the mesh scaling and three idealised cases; the rest is plan P1b)
_INIT = re.compile(
    r"config_(rx1_|iterative_init|expand_sphere|realistic_coriolis|write_cull|use_rx1|vert_levels)")

#: name -> note, the options v8.4.2 has and the port does not carry
_MISSING = {
    "config_use_tanh_visc": "tanh vmix (C3); refused by name",
    "config_use_tanh_diff": "tanh vmix (C3); refused by name",
    "config_max_visc_tanh": "tanh vmix (C3)", "config_min_visc_tanh": "tanh vmix (C3)",
    "config_max_diff_tanh": "tanh vmix (C3)", "config_min_diff_tanh": "tanh vmix (C3)",
    "config_zMid_tanh": "tanh vmix (C3)", "config_zWidth_tanh": "tanh vmix (C3)",
    "config_use_mom_del2_tensor": "tensor hmix (C4); refused by name",
    "config_use_mom_del4_tensor": "tensor hmix (C4); refused by name",
    "config_mom_del2_tensor": "tensor hmix (C4)", "config_mom_del4_tensor": "tensor hmix (C4)",
    "config_dzdk_positive": "tracer advection convention; refused by name",
    "config_use_cvmix_tidal_mixing": "a placeholder upstream (mpas_ocn_vmix_cvmix.F); refused in correct mode, "
                                     "the no-op kept in exact mode (D10)",
    "config_use_cvmix_double_diffusion": "a placeholder upstream (mpas_ocn_vmix_cvmix.F); refused in correct "
                                         "mode, the no-op kept in exact mode (D10)",
    "config_check_ssh_consistency": "init-routine check", "config_check_zlevel_consistency": "init-routine check",
    "config_check_tracer_monotonicity": "debug check", "config_conduct_tests": "debug tests",
    "config_test_tensors": "debug tests", "config_tensor_test_function": "debug tests",
    "config_stop_time": "driver / stream I/O (P2)", "config_run_duration": "driver / stream I/O (P2)",
    "config_restart_timestamp_name": "driver / stream I/O (P2)",
    "config_read_nearest_restart": "driver / stream I/O (P2)",
    "config_write_output_on_startup": "driver / stream I/O (P2)",
    "config_pio_num_iotasks": "driver / stream I/O (P2)", "config_pio_stride": "driver / stream I/O (P2)",
    "config_block_decomp_file_prefix": "driver / decomposition", "config_number_of_blocks": "driver / decomposition",
    "config_explicit_proc_decomp": "driver / decomposition", "config_proc_decomp_file_prefix": "driver / decomposition",
}
#: name -> note, ported with some valid value refused by name
_PARTIAL = {
    "config_ocean_run_mode": "forward, and the init mode's case setup (woof.hex.mpas_ocean.init_v842, P1a); "
                             "analysis refused (P3)",
    "config_init_configuration": "baroclinic_channel, lock_exchange, overflow (P1a); every other case refused "
                                 "by name (P1b)",
    "config_hmix_scaleWithMesh": "ocn_init_routines_compute_mesh_scaling ported and gated (init_v842); the "
                                 "forward step still refuses it by name (P1b)",
    "config_maxMeshDensity": "the forward mode's maximum mesh density ported and gated (init_v842); the forward "
                             "step refuses config_hmix_scaleWithMesh (P1b)",
    "config_do_restart": "the port restarts from its own restart; MPAS's restart stream refused (P2)",
    "config_monotonic": "config_monotonic = .false. refused",
    "config_sw_absorption_type": "ohlmann00 refused (C3)",
    "config_cvmix_kpp_EkmanOBL": "true refused (CVMix v0.84-beta words are not carried)",
    "config_cvmix_kpp_use_enhanced_diff": "false refused (CVMix v0.84-beta words are not carried)",
    "config_cvmix_prandtl_number": "non-default refused (the port does not read it)",
    "config_cvmix_kpp_stop_OBL_search": "non-default refused (the port does not read it)",
    "config_land_ice_flux_formulation": "Holland-Jenkins refused (C5)",
    "config_land_ice_flux_useHollandJenkinsAdvDiff": "true refused (C5)",
    "config_calendar_type": "gregorian and gregorian_noleap",
}
#: name -> note, registered upstream and read nowhere
_UNGATED = {
    "config_ssh_grad_relax_timescale": "registered upstream, read nowhere",
    "config_vert_tracer_adv": "registered upstream, read nowhere (the order is config_vert_tracer_adv_order)",
}


def v842_status(name: str) -> tuple[str, str]:
    """``(status, note)`` of a v8.4.2 option."""
    if name in _MISSING:
        return "M", _MISSING[name]
    if _INIT.match(name):
        return "M", "init mode (P1b)"
    if name in _PARTIAL:
        return "P", _PARTIAL[name]
    if name in _UNGATED:
        return "U", _UNGATED[name]
    return "G", ""


def e3sm_status(name: str, v842_names: set[str]) -> tuple[str, str]:
    """``(status, note)`` of an E3SM v3.2.0 option: v8.4.2's where the name is shared, else ``E``."""
    if name in v842_names:
        status, note = v842_status(name)
        return status, ("shared name with v8.4.2; " + note).rstrip("; ")
    return "E", RENAMED.get(name, "E3SM lane (E0-E10)")


#: E3SM names that replace a v8.4.2 name (status is E until the E3SM lane carries them)
RENAMED = {
    "config_use_GM": "renamed from config_use_standardGM (v8.4.2: G)",
    "config_GM_constant_kappa": "renamed from config_standardGM_tracer_kappa (v8.4.2: G)",
    "config_use_Redi": "split from config_use_standardGM (v8.4.2: G)",
    "config_Redi_constant_kappa": "renamed from config_Redi_kappa (v8.4.2: G)",
    "config_Redi_use_surface_taper": "renamed from config_use_Redi_surface_layer_tapering (v8.4.2: G)",
    "config_vert_advection_method": "replaces config_vert_tracer_adv (v8.4.2: U)",
    "config_vert_tracer_adv_flux_order": "renamed from config_vert_tracer_adv_order (v8.4.2: G)",
    "config_implicit_constant_bottom_drag_coeff": "renamed from config_implicit_bottom_drag_coeff (v8.4.2: G)",
    "config_implicit_bottom_drag_type": "replaces config_use_implicit_bottom_drag (v8.4.2: G)",
    "config_cvmix_background_scheme": "replaces config_use_cvmix_background (v8.4.2: G)",
    "config_flux_limiter": "replaces config_monotonic (v8.4.2: P)",
}
