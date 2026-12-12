"""Every ``__global__`` kernel of a regionally recorded module has a regional adjoint handler or is declared.

Breakage this prevents (#1064 -> #1070, 2026-12-06): FU-9 added ``rrtmgp_raise_top_interfaces`` to
rrtmgp_cloud.cu, a module the regional adjoint records.  No handler was added, the recorder refused the
launch by name (``RefusedKernel``), and ``woof adjoint-test storm32`` failed on the default path; only a GPU
run saw it.  This test needs no card: it reads the kernel sources and the family handler tables.

A module is regionally recorded when at least one of its kernels has a handler in a family of
``woof/ad/regional/families`` or is in ``PASSIVE_KERNELS``.  Each of its kernels must then be handled,
passive, or listed in ``NOT_ON_THE_RECORDED_PATH``: variants and options the recorded suite does not launch,
which the recorder refuses by name if a run does launch them.  A new kernel in such a module fails here until
its author writes the handler, makes it passive, or lists it here knowing it is refused.
"""
import importlib
import re
from functools import lru_cache
from pathlib import Path

from woof.ad.regional import session
from woof.ad.regional.recorder import PASSIVE_KERNELS

ROOT = Path(__file__).resolve().parents[1]
_KERNEL = re.compile(r"__global__\s+(?:(?:static|inline|__launch_bounds__\([^)]*\))\s*)*void\s+(\w+)")

#: file (relative to the repo) -> its kernels that have no regional handler and are not passive (snapshot of
#: 2026-12-06; a name here that gains a handler, or leaves the file, must be removed)
NOT_ON_THE_RECORDED_PATH = {
    "woof/core/kernels/acoustic.cu": [
        "advance_exact_frame_mu_t", "advance_w_phi_msf_kpar", "advance_specified_phi_w", "advance_nested_phi_w",
        "apply_emdiv", "update_mudf",
        # upstream 1.2.4's fast kernels: woof.core.dycore_fast refuses them while a launch observer is attached
        "advance_mu_th_msf_fast", "advance_w_phi_msf_fast"
    ],
    "woof/core/kernels/advection.cu": [
        "flux_div_scalar_shfl"   # GPUWM_DYCORE_FAST_ADVECTION only; refused under the adjoint tape (dycore_fast)
    ],
    "woof/core/kernels/pd_advection.cu": [
        "pd_scale_field", "pd_renorm_apply_scaled"   # the same switch; moist.py keeps pd_renorm_apply when recorded
    ],
    "woof/core/kernels/bandwidth_glue.cu": [
        "glue_add", "glue_capture_theta_forcing", "glue_accumulate_scaled_arrays", "glue_zero_frames",
        "glue_update_scalars"
    ],
    "woof/core/kernels/diagnostics.cu": [
        "calc_p_alpha_carried_muts"
    ],
    "woof/core/kernels/diff6.cu": [
        "diff6_multi"
    ],
    "woof/core/kernels/dycore.cu": [
        "slow_geopotential_vertical", "slow_geopotential_open", "slow_geopotential_faces"
    ],
    "woof/core/kernels/face_mass.cu": [
        "stage_mass_faces", "stage_mass_faces_wrf"
    ],
    "woof/core/kernels/hail.cu": [
        "hailcast_columns", "hailcast_columns_wrf481"
    ],
    "woof/core/kernels/lbc_flow.cu": [
        "zero_gradient_w"
    ],
    "woof/core/kernels/lbc_state.cu": [
        "couple_nest_field", "couple_nest_field_window", "couple_nest_field_frame", "uncouple_feedback_field",
        "finalize_state_multi", "state_relaxation_multi"
    ],
    "woof/core/kernels/noah.cu": [
        "noah_column_hydro", "noah_column_urban", "noah_column_fasdas", "noah_column_urban_fasdas",
        "noah_column_irrigation"
    ],
    "woof/core/kernels/openbc.cu": [
        "open_u_radiative", "open_v_radiative", "w_cfl_stat", "w_cfl_stat_window"
    ],
    "woof/core/kernels/rrtmg_legacy_solar.cu": [
        "rls_radconst_with_argument", "rls_calc_coszen"
    ],
    "woof/core/kernels/rrtmgp_cloud.cu": [
        "rrtmgp_finalize_cloud_lw", "rrtmgp_finalize_cloud_sw", "rrtmgp_append_profile_fp64"
    ],
    "woof/core/kernels/rrtmgp_gas.cu": [
        "rrtmgp_interpolation_inline_reference", "rrtmgp_gas_optics_reference", "rrtmgp_planck_sources"
    ],
    "woof/core/kernels/rrtmgp_gas_default.cu": [
        "rrtmgp_interpolation_inline_reference", "rrtmgp_gas_optics_reference", "rrtmgp_planck_sources"
    ],
    "woof/core/kernels/rrtmgp_rte_default.cu": [
        "rrtmgp_delta_scale", "rrtmgp_lw_noscat", "rrtmgp_lw_flux_reduce", "rrtmgp_sw_2stream",
        "rrtmgp_sw_flux_reduce"
    ],
    "woof/core/kernels/smag2d.cu": [
        "smag2d_km", "smag_hd_s", "smag_hd_u", "smag_hd_v", "smag_hd_w", "wrf_smag_uvhat",
        "wrf_smag_deform_hat", "wrf_smag_surface_u", "wrf_smag_surface_v", "wrf_smag_hd_w_cached",
        "wrf_smag_w_primitives", "wrf_smag_hd_w_stress", "wrf_smag_w_stress", "wrf_smag_flux_s_multi",
        "wrf_smag_hd_s_multi"
    ],
    "woof/core/kernels/thompson.cu": [
        "thompson_warm_saturation_adjust", "thompson_cloud_saturation_adjust",
        "thompson_cloud_saturation_adjust_with_density", "thompson_cloud_saturation_adjust_with_state",
        "thompson_cloud_saturation_adjust_with_history", "thompson_rain_sediment_64",
        "thompson_rain_sediment_256", "thompson_rain_sediment_64_with_density",
        "thompson_rain_sediment_256_with_density", "thompson_rain_sediment_64_with_presence",
        "thompson_rain_sediment_256_with_presence", "thompson_ice_sediment_64", "thompson_ice_sediment_256",
        "thompson_ice_sediment_64_with_density", "thompson_ice_sediment_256_with_density",
        "thompson_cloud_sediment_64", "thompson_cloud_sediment_256", "thompson_cloud_sediment_64_with_density",
        "thompson_cloud_sediment_256_with_density", "thompson_cloud_sediment_64_with_density_and_rain",
        "thompson_cloud_sediment_256_with_density_and_rain",
        "thompson_cloud_sediment_64_with_density_and_masks",
        "thompson_cloud_sediment_256_with_density_and_masks", "thompson_snow_sediment_64",
        "thompson_snow_sediment_256", "thompson_snow_sediment_64_with_melt_rain",
        "thompson_snow_sediment_256_with_melt_rain", "thompson_snow_sediment_64_with_density",
        "thompson_snow_sediment_256_with_density", "thompson_snow_sediment_64_with_melt_rain_and_density",
        "thompson_snow_sediment_256_with_melt_rain_and_density", "thompson_snow_sediment_64_with_state",
        "thompson_snow_sediment_256_with_state", "thompson_snow_sediment_64_with_melt_rain_and_state",
        "thompson_snow_sediment_256_with_melt_rain_and_state", "thompson_snow_sediment_64_with_state_and_boost",
        "thompson_snow_sediment_256_with_state_and_boost",
        "thompson_snow_sediment_64_with_melt_rain_and_state_and_boost",
        "thompson_snow_sediment_256_with_melt_rain_and_state_and_boost",
        "thompson_snow_sediment_64_with_rain_profile", "thompson_snow_sediment_256_with_rain_profile",
        "thompson_snow_sediment_64_with_rain_profile_and_presence",
        "thompson_snow_sediment_256_with_rain_profile_and_presence", "thompson_graupel_fallout_column_mask",
        "thompson_microphysics_columns", "thompson_classic_graupel_number_init", "thompson_graupel_sediment_64",
        "thompson_graupel_sediment_256", "thompson_graupel_sediment_64_with_number",
        "thompson_graupel_sediment_256_with_number", "thompson_graupel_sediment_64_with_density",
        "thompson_graupel_sediment_256_with_density", "thompson_graupel_sediment_64_with_number_and_density",
        "thompson_graupel_sediment_256_with_number_and_density",
        "thompson_graupel_sediment_64_with_density_and_column_mask",
        "thompson_graupel_sediment_256_with_density_and_column_mask",
        "thompson_graupel_sediment_64_with_density_and_column_mask_and_shadow",
        "thompson_graupel_sediment_256_with_density_and_column_mask_and_shadow", "thompson_warm_autoconversion",
        "thompson_rain_self_collection", "thompson_rain_evaporation", "thompson_rain_evaporation_with_density",
        "thompson_rain_evaporation_with_state",
        "thompson_rain_evaporation_with_density_and_graupel_melt_marker",
        "thompson_rain_evaporation_with_density_history", "thompson_snow_sublimation",
        "thompson_graupel_sublimation", "thompson_snow_melting", "thompson_graupel_melting",
        "thompson_warm_rain_collection", "thompson_warm_process_network", "thompson_final_phase_cleanup",
        "thompson_rain_freezing", "thompson_cloud_freezing", "thompson_graupel_cloud_riming",
        "thompson_snow_cloud_riming", "thompson_cold_cloud_source_network", "thompson_snow_rime_conversion",
        "thompson_snow_ice_collection", "thompson_rain_ice_collection", "thompson_rain_snow_collection",
        "thompson_rain_graupel_collection", "thompson_cold_rain_snow_graupel_network",
        "thompson_cold_rain_source_network", "thompson_ice_deposition", "thompson_frozen_vapor_network",
        "thompson_ice_nucleation", "thompson_ice_autoconversion"
    ],
    "woof/core/kernels/ysu_480.cu": [
        "ysu_column_bep", "ysu_column_topo"
    ],
    "woof/core/kernels/ysu_default.cu": [
        "ysu_column_bep", "ysu_column_topo"
    ],
}


@lru_cache(maxsize=1)
def _handled():
    names = set()
    for fam in session.FAMILIES:
        mod = importlib.import_module(f"woof.ad.regional.families.{fam}.handlers")
        names |= {k.split("::")[-1] for k in getattr(mod, "HANDLERS", {})}
    return frozenset(names)


def _kernels(path):
    text = re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
    text = re.sub(r"(?m)^\s*//[^\n]*", "", text)
    return _KERNEL.findall(text)


@lru_cache(maxsize=1)
def _recorded_modules():
    """{repo-relative file: [its kernels]} for every forward source with a handled or passive kernel."""
    handled = _handled()
    out = {}
    paths = [*ROOT.glob("woof/**/*.cu"), *ROOT.glob("woof/**/*.cuh"), *ROOT.glob("woof/core/**/*.py")]
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        if "/ad/" in rel or "/families/" in rel:
            continue
        kernels = _kernels(path)
        if any(k in handled or k in PASSIVE_KERNELS for k in kernels):
            out[rel] = kernels
    return out


def test_every_kernel_of_a_recorded_module_is_handled_passive_or_declared():
    handled = _handled()
    modules = _recorded_modules()
    assert "woof/core/kernels/rrtmgp_cloud.cu" in modules and "woof/core/noah_forcing.py" in modules
    undeclared = []
    for rel, kernels in modules.items():
        declared = set(NOT_ON_THE_RECORDED_PATH.get(rel, ()))
        undeclared += [f"{rel}::{k}" for k in kernels if k not in handled and k not in PASSIVE_KERNELS
                       and k not in declared]
    assert not undeclared, (
        "kernels of regionally recorded modules with no regional adjoint handler, not passive and not declared "
        "(the recorder refuses them by name at run time; add a handler in woof/ad/regional/families/*/handlers.py, "
        "or declare them in PASSIVE_KERNELS or NOT_ON_THE_RECORDED_PATH): " + ", ".join(undeclared))


def test_the_declared_kernels_are_still_unhandled_and_still_there():
    handled = _handled()
    modules = _recorded_modules()
    stale = []
    for rel, names in NOT_ON_THE_RECORDED_PATH.items():
        for k in names:
            if rel not in modules or k not in modules[rel] or k in handled or k in PASSIVE_KERNELS:
                stale.append(f"{rel}::{k}")
    assert not stale, ("declared but handled, passive or gone (remove from NOT_ON_THE_RECORDED_PATH): "
                       + ", ".join(stale))
