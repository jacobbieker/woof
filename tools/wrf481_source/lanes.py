"""Which oracle lanes carry over to WRF v4.8.1 unchanged, routine by routine.

A lane pinned to WRF 4.6.1, 4.7.1 or 4.8.0 stays word-exact against 4.8.1
when no WRF routine it exercises changed between its pin and 4.8.1.
Byte-identical files settle that at once.  For a file that differs, this
tool splits both versions into their SUBROUTINE / FUNCTION blocks and lists
the routines whose text changed (plus a flag for any change outside the
routines, a module's declarations).  A lane exercises a routine when its
own files (driver, capture, replay, README) name it, and every routine that
routine can call, transitively, over the WRF tree.  A lane whose
exercised set meets no changed routine is re-pinned to 4.8.1 by this
ledger, with its fixtures as they are.  Any other lane is held for the phase
that ports the change.

    python -m tools.wrf481_source.lanes build --tree 4.8.1=WRF481 \\
        --tree 4.8.0=WRF480 --tree 4.7.1=WRF471 --tree 4.6.1=WRF461

``build`` needs the four source trees (on the oracle host) and writes
``lanes-v4.8.1.json`` beside this file; the tests check the committed
ledger against the repository without the trees.  Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from tools.wrf481_source.manifest import CHANGES, EXCLUDED, ROOT, cited_paths

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "lanes-v4.8.1.json"

#: The F1 lanes (dycore, advection, diffusion, damping, nesting, DFI,
#: bookkeeping) of WRF-4.8.0-PLAN.md, with the release each is pinned to.
F1_LANES = {
    "tools/advect_wrf471_oracle": "4.7.1",
    "tools/bigstep_wrf471_oracle": "4.7.1",
    "tools/deng_wrf471": "4.7.1",
    "tools/dfi_wrf461_oracle": "4.6.1",
    "tools/dfi_wrf471_oracle": "4.7.1",
    "tools/diffopt1_wrf461_oracle": "4.6.1",
    "tools/farms_wrf471_oracle": "4.7.1",
    "tools/madwrf_wrf471_oracle": "4.7.1",
    "tools/ndown_wrf471_oracle": "4.7.1",
    "tools/partial_nest_wrf471_oracle": "4.7.1",
    "tools/relaxation_wrf461_oracle": "4.6.1",
    "tools/relaxation_wrf471_oracle": "4.7.1",
    "tools/sbu_ylin_wrf461_oracle": "4.6.1",
    "tools/sfc_irr_seaice_wrf471": "4.7.1",
    "tools/shcu_deng_wrf471_oracle": "4.7.1",
    "tools/smag2d_wrf461_oracle": "4.6.1",
    "tools/smallstep_wrf471_oracle": "4.7.1",
    # Records both releases since P1c (SMS_WRF_RELEASE=4.8.1, change R3).
    "tools/sms3dtke_wrf471_oracle": "4.8.1",
    "tools/tke_km2_wrf461_oracle": "4.6.1",
    "tools/tracer_wrf461_oracle": "4.6.1",
    "tools/trajectory_wrf461_oracle": "4.6.1",
    "tools/uh_wrf461_oracle": "4.6.1",
    "tools/vert_nest_wrf471_oracle": "4.7.1",
    "tools/wrf461_km3_oracle": "4.6.1",
    "tools/wrf461_nest_initial": "4.6.1",
    "tools/wrf480_capture": "4.8.0",
    "tools/wrf480_dycore_confirm": "4.8.0",
    "tools/wrf480_gate": "4.8.0",
    "tools/wrf481_dycore_confirm": "4.8.1",
    "tools/advect_wrf_exact": "4.7.1",
    "tools/advect_wrf_legacy_oracle": "4.7.1",
    "tools/fork_forms_oracle": "4.6.1",
    "tools/generate_grims_tables.py": "4.6.1",
    "tools/hrrr_single_domain_benchmark.py": "4.6.1",
    "tools/ieva_wrf_oracle": "4.7.1",
    "tools/port_dyn_options": "4.7.1",
    "tools/port_gecros": "4.7.1",
    "tools/wrf_diffopt1_oracle": "4.7.1",
    "tools/wrf_diffusion_oracle": "4.7.1",
    "tools/wrf_em_les_oracle": "4.6.1",
    "tools/wrf_eta_oracle.py": "4.6.1",
    "tools/wrf_exact_localize": "4.6.1",
    "tools/wrf_instrumented": "4.6.1",
}

#: The F6 lanes (radiation and solar) of WRF-4.8.0-PLAN.md.  Every radiation
#: scheme file is byte-identical 4.8.0 -> 4.8.1 except module_ra_rrtmg_lwf.F
#: (P14, tile padding; no lane runs ra_lw_physics=24); the driver's equation
#: of time changed 4.7.1 -> 4.8.0 (S13, ``solar_generation=wrf_480``).
F6_LANES = {
    "tools/aer_opt2_wrf461_oracle": "4.6.1",
    "tools/analytic_clear_sky_oracle": "4.6.1",
    "tools/build_rrtm_lw_statics.py": "4.6.1",
    "tools/cam_wrf461_oracle": "4.6.1",
    "tools/cldfra2_wrf461_oracle": "4.6.1",
    "tools/cldfra3_wrf471_oracle": "4.7.1",
    "tools/cu_rad_feedback_oracle": "4.7.1",
    "tools/dudhia_sw_wrf461_oracle": "4.6.1",
    "tools/flg_wrf461_oracle": "4.6.1",
    "tools/gsfcsw_wrf461_oracle": "4.6.1",
    "tools/hrrr_radiation_driver_oracle": "4.6.1",
    "tools/misc_radiation_wrf471": "4.7.1",
    "tools/radiation_call_wrf471": "4.7.1",
    "tools/rrtm_lw_wrf461_oracle": "4.6.1",
    "tools/rrtmg_k_column_oracle": "4.7.1",
    "tools/rrtmg_legacy_column_oracle": "4.6.1",
    "tools/rrtmg_wrf461_oracle": "4.6.1",
    "tools/solar_diag_wrf471_oracle": "4.7.1",
    "tools/solar_geometry_oracle": "4.8.0",
    "tools/swint_wrf461_oracle": "4.6.1",
    # Records native 4.8.1 as well since P2 (README, "WRF 4.8.1").
    "tools/wrf480_solar_replay": "4.8.1",
    "tools/wrf_rrtmg_snow_probe": "4.6.1",
    "tools/wrf_topo_radiation_v461_oracle": "4.6.1",
    "tools/wrf_topo_radiation_v471_oracle": "4.7.1",
    "tools/wrfsolar_eps_wrf471_oracle": "4.7.1",
}

#: The F3 lanes (cumulus and shallow convection) of WRF-4.8.0-PLAN.md, as
#: that table lists them (gfs_pbl_wrf461_oracle included).  4.8.1 changes
#: one cumulus routine, module_cu_gd.F gdinit (P5, restart only).
F3_LANES = {
    "tools/bmj_wrf461_oracle": "4.6.1",
    "tools/cammgmp_wrf461_oracle": "4.6.1",
    "tools/camzm_wrf461_oracle": "4.6.1",
    "tools/fog_kfeta_wrf471": "4.7.1",
    "tools/g3_wrf461_oracle": "4.6.1",
    "tools/gd_wrf461_oracle": "4.6.1",
    "tools/generate_kf_lutab.py": "4.6.1",
    "tools/gf_wrf461_oracle": "4.6.1",
    "tools/gfdleta_wrf461_oracle": "4.6.1",
    "tools/gfl_873b414": "4.8.0",
    "tools/gfs_pbl_wrf461_oracle": "4.6.1",
    "tools/kf_adaptive_wrf471_oracle": "4.7.1",
    "tools/kf_lutab_oracle.F90": "4.6.1",
    "tools/kf_old_wrf461_oracle": "4.6.1",
    "tools/kf_wrf461_oracle": "4.6.1",
    "tools/kfcup_wrf461_oracle": "4.6.1",
    "tools/ksas_wrf461_oracle": "4.6.1",
    "tools/mskf_wrf461_oracle": "4.6.1",
    "tools/nsas_wrf461_oracle": "4.6.1",
    "tools/ntiedtke_column_oracle": "4.6.1",
    "tools/ntiedtke_wrf461_oracle": "4.6.1",
    "tools/osas_wrf461_oracle": "4.6.1",
    "tools/sas_wrf461_oracle": "4.6.1",
    "tools/sas_wrf471_capture": "4.7.1",
    "tools/shallow_wrf471_aot_check.py": "4.7.1",
    "tools/shallow_wrf471_capture.py": "4.7.1",
    "tools/shallow_wrf471_compare.py": "4.7.1",
    "tools/shallow_wrf471_frames.py": "4.7.1",
    "tools/shallow_wrf471_nscv_witness.F90": "4.7.1",
    "tools/shallow_wrf471_nscv_witness.py": "4.7.1",
    "tools/shallow_wrf471_replay.py": "4.7.1",
    "tools/shallow_wrf471_timed_go.py": "4.7.1",
    "tools/tiedtke_wrf461_oracle": "4.6.1",
    "tools/uwshcu_wrf461_oracle": "4.6.1",
}

#: The F4 lanes (PBL, surface layer, gravity-wave and terrain drag) of
#: WRF-4.8.0-PLAN.md, as that table lists them, but for the BouLac 4.6.1
#: and k-epsilon 4.7.1 lanes, which carry 4.8.1 records and so pin 4.8.1.  4.8.1 changes BouLac and
#: k-epsilon (P1, P2, ported in P5a), Shin-Hong (P3, ported in P5b) and KIM
#: GWD (P4, ported in P5c).
F4_LANES = {
    "tools/acm2_wrf461_oracle": "4.6.1",
    # Records both releases since P5a (boulac/wrf481, change P1).
    "tools/boulac_wrf461_oracle": "4.8.1",
    "tools/boulac_wrf471_oracle": "4.7.1",
    "tools/ccpp_column_oracle": "4.7.1",
    "tools/gbmpbl_wrf461_oracle": "4.6.1",
    "tools/gsl_drag_wrf461_oracle": "4.6.1",
    "tools/gwdo_kim_wrf461_oracle": "4.6.1",
    # Records 4.8.1 as well since P5c (gwdo-kim480-wrf481-*, change P4).
    "tools/gwdo_kim_wrf480_oracle": "4.8.1",
    "tools/idealscm_wrf471_oracle": "4.7.1",
    "tools/keps_wrf461_oracle": "4.6.1",
    # Records both releases since P5a (wrf481.sh, change P2).
    "tools/keps_wrf471_oracle": "4.8.1",
    "tools/km5_wrf461_capture": "4.6.1",
    "tools/mrf_wrf461_oracle": "4.6.1",
    "tools/myj_wrf461_capture": "4.6.1",
    "tools/myjpbl_wrf461_oracle": "4.6.1",
    "tools/myjsfc_wrf461_oracle": "4.6.1",
    "tools/mynn_gsl_wrf39_oracle": "4.6.1",
    "tools/mynn_pbl_gsd41_oracle": "4.6.1",
    "tools/mynn_pbl_wrf461_oracle": "4.6.1",
    "tools/mynn_sfclay_wrf461_column_oracle": "4.6.1",
    "tools/mynn_surface_pairing_wrf461_oracle": "4.6.1",
    "tools/mynn_tkeadvect_oracles.sh": "4.7.1",
    "tools/mynn_wrf461_oracle": "4.6.1",
    "tools/mynn_wrf471_port": "4.7.1",
    "tools/mynn_wrf480_port": "4.8.0",
    "tools/mynnsfc_wrf480_oracle": "4.8.0",
    "tools/pxsfclay_wrf461_oracle": "4.6.1",
    "tools/qnse_wrf461_oracle": "4.6.1",
    "tools/qnsesfc_wrf461_oracle": "4.6.1",
    "tools/sfclay_classic_wrf461_oracle": "4.6.1",
    "tools/sfclay_noftz_check": "4.6.1",
    "tools/sfclayrev_wrf461_oracle": "4.6.1",
    "tools/sfclayrev_wrf480_oracle": "4.8.0",
    "tools/sfgfs_wrf461_oracle": "4.6.1",
    # Records 4.8.1 as well since P5b (corpus.wrf481-out.bin.gz, change P3).
    "tools/shinhong480_oracle": "4.8.1",
    "tools/shinhong_column_oracle": "4.6.1",
    "tools/shinhong_wrf461_oracle": "4.6.1",
    "tools/spp_wrf461_column_oracle": "4.6.1",
    "tools/spp_wrf461_oracle": "4.6.1",
    "tools/temf_sfclay_wrf461_oracle": "4.6.1",
    "tools/temf_wrf461_oracle": "4.6.1",
    "tools/terrain_drag_wrf471_oracle": "4.7.1",
    "tools/topo_wind_wrf461_oracle": "4.6.1",
    "tools/upper_damping_wrf461_oracle": "4.6.1",
    "tools/uwpbl_wrf461_verify": "4.6.1",
    "tools/uwpbl_wrf471_oracle": "4.7.1",
    "tools/ysu_generations_oracle": "4.6.1",
    "tools/ysu_wrf461_oracle": "4.6.1",
}

#: Every ledger lane, with its family.
#: The F7 lanes (wind farm, lightning, fire, diagnostics, time series, FDDA
#: and the hex diagnostics) of WRF-4.8.0-PLAN.md, as that table lists them,
#: but for solar_diag_wrf471_oracle, which F6 already holds.  4.8.1 changes
#: one F7 routine: module_fr_fire_core.F's fire_upwind_split = 1 x upwind
#: (P15, ported in P7).
F7_LANES = {
    "components/hex/tools/acc_wrf471_oracle": "4.7.1",
    "components/hex/tools/afwa_wrf471_oracle": "4.7.1",
    "components/hex/tools/plevel_wrf471_oracle": "4.7.1",
    "tools/clwrf_wrf461_oracle": "4.6.1",
    "tools/diag_wrf471_oracle": "4.7.1",
    "tools/dyn_lightning_480_replay.py": "4.8.0",
    "tools/dyn_lightning_480_timing.py": "4.8.0",
    "tools/fddaobs_wrf471_oracle": "4.7.1",
    "tools/fire_ros_wrf471_oracle": "4.7.1",
    "tools/lightning_wrf461_oracle": "4.6.1",
    "tools/sfire_coupled_ideal": "4.7.1",
    # Builds against 4.8.1 as well since P7 (SFIRE_WRF_RELEASE=4.8.1, P15).
    "tools/sfire_wrf471_oracle": "4.8.1",
    "tools/surface_diagnostics_wrf461_oracle": "4.6.1",
    "tools/tslist_bridge": "4.7.1",
    "tools/tslist_wrf471_oracle": "4.7.1",
    "tools/wind_legacy_wrf35_oracle": "4.7.1",
    "tools/wind_mav_wrf471_oracle": "4.7.1",
    "tools/windfarm_fitch_wrf471_oracle": "4.7.1",
    "tools/windfarm_layout_wrf471_oracle": "4.7.1",
    "tools/windfarm_reader_wrf471_oracle": "4.7.1",
    "tools/wrf_cpl_wrf461_oracle": "4.6.1",
    "tools/wrf_exact_diagnostics_oracle.py": "4.7.1",
}

#: The F8 lanes (WRF-Chem).  Lanes that cite no WRF source path (CAMS
#: fixtures, F2C transcriptions, modal optics, speciation tables) are not
#: listed: nothing in them compares to a release.
F8_LANES = {
    "tools/chem_ftuv": "4.7.1",
    "tools/chem_gas_profile": "4.7.1",
    "tools/chem_gocart": "4.7.1",
    "tools/chem_radm2": "4.7.1",
    "tools/chem_sorgam": "4.7.1",
    "tools/chem_wrf461_verify": "4.6.1",
    "tools/chem_wrf471_oracle": "4.7.1",
    "tools/chem_wrf481_oracle": "4.8.1",
}

#: The F2 lanes (microphysics).  As for F8, lanes that cite no WRF source
#: path (rcon_wrf471, nssl2_driver_wrf461, nssl2_wrf461_composed_replay,
#: morrison_constants, tempo_ref, thompson_generation_oracle) are not
#: listed.  The HRRR-fork lanes (thompson_fork_oracle,
#: gsd_initial_reflectivity_oracle) grade against NOAA-GSL's WRFV3.9
#: fork, not a WRF release, so they are not listed.
F2_LANES = {
    "tools/cam5_wrf471_oracle": "4.7.1",
    "tools/etanew_wrf461_oracle": "4.6.1",
    "tools/fast_sbm_host": "4.8.0",
    "tools/fast_sbm_wrf480_oracle": "4.8.0",
    "tools/ferrier_hires_wrf461_oracle": "4.6.1",
    "tools/fogdes_wrf461_oracle": "4.6.1",
    "tools/gsfcgce4ice_wrf461_oracle": "4.6.1",
    "tools/gsfcgce_wrf461_oracle": "4.6.1",
    "tools/hail_wrf461": "4.6.1",
    "tools/ishmael_wrf461_oracle": "4.6.1",
    "tools/kessler_wrf461_oracle": "4.6.1",
    "tools/lin_wrf461_oracle": "4.6.1",
    "tools/milbrandt2_wrf461_oracle": "4.6.1",
    "tools/morrison_aero_wrf461_oracle": "4.6.1",
    "tools/morrison_wrf461_oracle": "4.6.1",
    "tools/nssl2_wrf461_column_oracle": "4.6.1",
    "tools/nssl2_wrf461_fused_gs_oracle": "4.6.1",
    "tools/nssl2_wrf461_oracle": "4.6.1",
    "tools/nssl2_wrf461_production_oracle": "4.6.1",
    "tools/nssl2_wrf461_qvexcess_oracle": "4.6.1",
    "tools/nssl2_wrf461_variant_oracle": "4.6.1",
    "tools/ntu_wrf461_oracle": "4.6.1",
    "tools/ntu_wrf471_oracle": "4.7.1",
    "tools/ntu_wrf481_oracle": "4.8.1",
    "tools/p3_table_oracle": "4.8.0",
    "tools/p3_wrf461_oracle": "4.6.1",
    "tools/thompson_aerosol_column_oracle": "4.6.1",
    "tools/thompson_classic_constants": "4.6.1",
    "tools/thompson_collision_wrf461_oracle": "4.6.1",
    "tools/thompson_mp8_column_oracle": "4.6.1",
    "tools/thompson_real_column_parity": "4.6.1",
    "tools/thompson_wrf461_oracle": "4.6.1",
    "tools/udm_wrf471_oracle": "4.7.1",
    "tools/wdm5_wrf461_oracle": "4.6.1",
    "tools/wdm6_wrf461_oracle": "4.6.1",
    "tools/wdm7_wrf461_oracle": "4.6.1",
    "tools/wsm3_wrf461_column_oracle": "4.6.1",
    "tools/wsm5_wrf461_column_oracle": "4.6.1",
    "tools/wsm6_wrf461_column_oracle": "4.6.1",
    "tools/wsm6r_wrf461_column_oracle": "4.6.1",
    "tools/wsm7_wrf461_column_oracle": "4.6.1",
}
#: The F5 lanes (land, urban, lake, ocean mixed layer).  sstskin_wrf461,
#: urban_default and ruc_spp_wrf cite no WRF source path and are not listed.
#: noahmp_snow_age compares several releases; its first pin, v4.6.1, is
#: used (it is held for Noah-MP either way).  The HRRR-fork RUC
#: lanes (ruc_hrrr_fork_oracle; hf_space's fork columns) are not listed.
F5_LANES = {
    "tools/fdda_sfc_wrf461_oracle": "4.6.1",
    "tools/irrigation_wrf461_oracle": "4.6.1",
    "tools/lake_wrf461_oracle": "4.6.1",
    "tools/noah_mosaic_wrf461_oracle": "4.6.1",
    "tools/noah_mosaic_wrf471_oracle": "4.7.1",
    "tools/noah_seaice_wrf461_oracle": "4.6.1",
    "tools/noah_wrf461_oracle": "4.6.1",
    "tools/noahmp_options_wrf461_oracle": "4.6.1",
    "tools/noahmp_snow_age_oracle": "4.6.1",
    "tools/noahmp_soil4_wrf471_oracle": "4.7.1",
    "tools/noahmp_wrf461_oracle": "4.6.1",
    "tools/obstacle_heat_bep_oracle": "4.7.1",
    "tools/oml_wrf461_oracle": "4.6.1",
    "tools/pxlsm_wrf461_oracle": "4.6.1",
    "tools/ruc_lsm_gpu_oracle": "4.6.1",
    "tools/ruc_mosaic_wrf461_oracle": "4.6.1",
    "tools/ruc_soil_ingest_wrf461_oracle": "4.6.1",
    "tools/ruc_wrf461_oracle": "4.6.1",
    "tools/slab_wrf461_oracle": "4.6.1",
    "tools/ssib_wrf461_oracle": "4.6.1",
    "tools/sst_surface_wrf461_oracle": "4.7.1",
    "tools/surface_forcing_wrf461_oracle": "4.6.1",
    "tools/tmn_wrf461_oracle": "4.6.1",
    "tools/urban_bem_regime_oracle": "4.7.1",
    "tools/urban_bep_wrf461_oracle": "4.6.1",
    "tools/urban_slucm_regime_oracle": "4.7.1",
    "tools/urban_water_balance_oracle": "4.8.0",
    "tools/urban_wrf461_oracle": "4.6.1",
    "tools/urban_wrf471_oracle": "4.7.1",
    "tools/urban_wrf480_oracle": "4.8.0",
}

#: The WRFDA / WRFPLUS lanes (P9).  wrfda_oracle's referee is compiled
#: WRFDA 3D-Var (da_wrfvar.exe, gen_be, da_tune_obs_desroziers);
#: wrfplus_oracle's is the WRFPLUS routines its drivers call: TL/AD, plus
#: the NL diffusion, drag and Kessler routines (not NL advance_mu_t).
DA_LANES = {
    "tools/wrfda_oracle": "4.7.1",
    "tools/wrfplus_oracle": "4.7.1",
}

FAMILIES = {"F1": F1_LANES, "F3": F3_LANES, "F4": F4_LANES, "F6": F6_LANES,
            "F7": F7_LANES, "F8": F8_LANES, "DA": DA_LANES,
            "F2": F2_LANES, "F5": F5_LANES}
LANES = {lane: pin for table in FAMILIES.values() for lane, pin in table.items()}
FAMILY = {lane: family for family, table in FAMILIES.items() for lane in table}

#: Where routines are looked up for the call closure (Noah-MP v5 is never
#: read: tools/noahmp_options_wrf461_oracle/source_pin.json).
SCANNED = ("dyn_em", "share", "frame", "phys", "main")
#: The F8 (WRF-Chem) lanes also resolve calls into chem/.  Only they: the
#: other lanes' WRF builds have no WRF_CHEM, and a whole-model lane would
#: otherwise reach chem_driver through solve_em's #ifdef WRF_CHEM call.
SCANNED_CHEM = SCANNED + ("chem",)
CHEM_FAMILIES = ("F8",)
#: The DA lanes also resolve calls into WRFDA (var/da, var/gen_be) and
#: WRFPLUS's TL/AD (wrftladj).  var/external (CRTM, BUFR, ...) is not read.
SCANNED_DA = SCANNED + ("var/da", "var/gen_be", "wrftladj")
DA_FAMILIES = ("DA",)
_START = re.compile(
    r"^\s*(?:(?:RECURSIVE|PURE|ELEMENTAL|IMPURE)\s+)*"
    r"(?:(?:REAL|INTEGER|LOGICAL|COMPLEX|DOUBLE\s+PRECISION|CHARACTER)"
    r"(?:\s*\([^)]*\)|\*\d+)?\s+)?(SUBROUTINE|FUNCTION)\s+(\w+)", re.I)
_END = re.compile(r"^\s*END\s*(SUBROUTINE|FUNCTION)\b", re.I)
_WORD = re.compile(r"[A-Za-z_]\w*")
_SOURCE_SUFFIXES = (".F", ".F90", ".f90", ".inc", ".h")
#: 4.8.1's physics submodules carry an MPAS driver beside the WRF one
#: (phys/GFL/MPAS, phys/MYNN-EDMF/MPAS, phys/MYNN-SFC/MPAS).  The WRF build
#: compiles only the WRF side, so the MPAS side is no routine a lane runs.
_MPAS_ONLY = re.compile(r"^phys/[^/]+/MPAS/")


def _code(line: str) -> str:
    return line.split("!")[0]


def blocks(text: str, kinds: dict | None = None) -> tuple[dict[str, str], str]:
    """``({routine: its text}, the text outside every routine)``; ``kinds``,
    when given, collects routine -> "subroutine" / "function"."""
    found: dict[str, str] = {}
    stack: list[tuple[str, list[str]]] = []
    outside: list[str] = []
    for line in text.splitlines():
        code = _code(line)
        match = _START.match(code)
        if match and not re.match(r"^\s*END", code, re.I):
            stack.append((match.group(2).lower(), []))
            if kinds is not None:
                kinds[match.group(2).lower()] = match.group(1).lower()
        if stack:
            for _name, buf in stack:
                buf.append(line)
        else:
            outside.append(line)
        if _END.match(code) and stack:
            name, buf = stack.pop()
            found[name] = found.get(name, "") + "\n".join(buf)
    return found, "\n".join(outside)


def _words(text: str) -> set[str]:
    return {word.lower() for word in _WORD.findall(text)}


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def lane_words(lane: str) -> set[str]:
    """Every identifier the lane's tracked text files contain."""
    listed = subprocess.run(["git", "ls-files", "-z", "--", lane], cwd=ROOT,
                            capture_output=True, text=True, check=True)
    words: set[str] = set()
    for rel in filter(None, listed.stdout.split("\0")):
        path = ROOT / rel
        try:
            text = path.read_bytes().decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        words |= _words(text)
    return words


def _code_only(text: str) -> str:
    """Fortran code without comments or blank lines (what reaches words)."""
    lines = (_code(line).rstrip() for line in text.splitlines())
    return "\n".join(line for line in lines if line.strip())


_CALL = re.compile(r"\bCALL\s+(\w+)", re.I)
_USE = re.compile(r"^\s*USE\s+(\w+)", re.I | re.M)
_MODULE = re.compile(r"^\s*MODULE\s+(?!PROCEDURE\b)(\w+)", re.I | re.M)


class TreeIndex:
    """The routines of one WRF tree over :data:`SCANNED`.

    A routine is keyed ``(file, name)``: WRF defines ``gamma``, ``rslf``,
    ``tridi2n`` and many more in several schemes, and only the definition a
    caller resolves to is exercised.  ``defs``: key -> its code (comments
    aside); ``outside``: file -> its module-level code; ``graph``: key ->
    the keys it can call.  ``CALL x`` resolves to ``x`` in the same file,
    else to ``x`` in a module the file USEs, else to every ``x``; a word
    resolves only to a FUNCTION of the same file or of a USEd module (a
    bare identifier equal to some routine's name is not a call: ``beta``,
    ``gamma``, ``driver`` are variables across WRF).
    """

    def __init__(self, tree: Path, tops: tuple[str, ...] = SCANNED):
        self.defs: dict[tuple[str, str], str] = {}
        self.outside: dict[str, str] = {}
        kind: dict[tuple[str, str], str] = {}
        modules: dict[str, set[str]] = {}
        uses: dict[str, set[str]] = {}
        for top in tops:
            for path in sorted((tree / top).rglob("*")):
                rel = path.relative_to(tree).as_posix()
                if (not path.is_file() or path.suffix not in _SOURCE_SUFFIXES
                        or rel.startswith(EXCLUDED) or _MPAS_ONLY.match(rel)):
                    continue
                text = _read(path)
                kinds: dict[str, str] = {}
                found, outside = blocks(text, kinds)
                for name, body in found.items():
                    self.defs[rel, name] = _code_only(body)
                    kind[rel, name] = kinds[name]
                self.outside[rel] = _code_only(outside)
                stripped = _code_only(text)
                for module in _MODULE.findall(stripped):
                    modules.setdefault(module.lower(), set()).add(rel)
                uses[rel] = {m.lower() for m in _USE.findall(stripped)}
        by_name: dict[str, list[tuple[str, str]]] = {}
        for key in self.defs:
            by_name.setdefault(key[1], []).append(key)
        self.graph: dict[tuple[str, str], set[tuple[str, str]]] = {}
        for rel in self.outside:
            seen = {rel} | {f for m in uses[rel] for f in modules.get(m, ())}
            functions = {key[1]: key for key in self.defs
                         if key[0] in seen and kind[key] == "function"}
            for key, body in self.defs.items():
                if key[0] != rel:
                    continue
                edges = set()
                for callee in {c.lower() for c in _CALL.findall(body)}:
                    keys = by_name.get(callee, [])
                    edges |= ({k for k in keys if k[0] == rel}
                              or {k for k in keys if k[0] in seen} or set(keys))
                edges |= {functions[w] for w in _words(body) & functions.keys()}
                self.graph[key] = edges - {key}


def changed_routines(old: TreeIndex, new: TreeIndex) -> dict[tuple[str, str], str]:
    """key -> why the routine does not carry its words from ``old`` to ``new``.

    A routine's own code changed, it went, or it came (a 4.8.1 routine a
    caller now reaches); or its file's module-level code changed in a word
    the routine uses (a declaration, a USE list).  A module-level change in
    a word no routine of the file uses (a renamed USE-only import the file
    never references, a preprocessor guard) does not reach the routines.
    """
    why = {}
    for key, body in old.defs.items():
        if key not in new.defs:
            why[key] = "removed"
        elif new.defs[key] != body:
            why[key] = "changed"
    for key in new.defs.keys() - old.defs.keys():
        why[key] = "added"
    for rel, outside in old.outside.items():
        delta = _words(outside) ^ _words(new.outside.get(rel, ""))
        if not delta:
            continue
        for key, body in old.defs.items():
            used = _words(body) & delta
            if key[0] == rel and used:
                why.setdefault(key, f"module-level code of {rel} changed "
                                    f"({', '.join(sorted(used))})")
    return why


def closure(start: set, graph: dict) -> set:
    seen, todo = set(), [name for name in start if name in graph]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        todo.extend(graph.get(name, ()))
    return seen


def file_delta(old: Path, new: Path) -> dict:
    """Routine-level difference of one file between two releases."""
    a, a_out = blocks(_read(old)) if old.is_file() else ({}, "")
    b, b_out = blocks(_read(new)) if new.is_file() else ({}, "")
    code = lambda table: {n: _code_only(t) for n, t in table.items()}  # noqa: E731
    a, b = code(a), code(b)
    return {"changed": sorted(n for n in a.keys() & b.keys() if a[n] != b[n]),
            "added": sorted(b.keys() - a.keys()),
            "removed": sorted(a.keys() - b.keys()),
            "module_level_changed": _code_only(a_out) != _code_only(b_out)}


#: Lanes whose referee is a whole wrf.exe run (not a routine driven on its
#: own), so they exercise the model's top: the RK step and everything in it.
WHOLE_MODEL = {
    "tools/wrf480_gate": "compares a whole native wrf.exe forecast",
    "tools/wrf480_dycore_confirm": "replays the dycore of a native wrf.exe run",
    "tools/wrf481_dycore_confirm": "replays the dycore of a native wrf.exe run",
    "tools/wrf461_nest_initial": "compares a native wrf.exe nest history frame",
}
#: Cited files the path scan misses (a leading slash in a json audit).
EXTRA_CITED = {
    "tools/port_gecros": ("phys/module_sf_gecros.F",),
    # replay_mynnsfc.F90 USEs the MYNN-SFC driver and the surface driver's
    # mynn_seaice_wrapper by module name only (P5d).
    "tools/mynnsfc_wrf480_oracle": (
        "phys/MYNN-SFC/module_sf_mynnsfc.F90",
        "phys/MYNN-SFC/module_sf_mynnsfc_ice.F90",
        "phys/MYNN-SFC/module_sf_mynnsfc_land.F90",
        "phys/MYNN-SFC/module_sf_mynnsfc_water.F90",
        "phys/MYNN-SFC/WRF/module_sf_mynnsfc_common.F90",
        "phys/MYNN-SFC/WRF/module_sf_mynnsfc_driver.F90",
        "phys/module_surface_driver.F"),
    # WRFDA's sources are cited from woof/da (the port's docstrings), not
    # from the oracle's scripts; the gen_be programs and da_advance_time are
    # the executables run_gen_be.sh, run_hybrid.sh and link_gen_be.sh run.
    "tools/wrfda_oracle": (
        "var/da/da_main/da_solve.inc",
        "var/da/da_minimisation/da_minimise_cg.inc",
        "var/da/da_minimisation/da_transform_vtoy.inc",
        "var/da/da_obs/da_add_noise_to_ob.inc",
        "var/da/da_physics/da_pt_to_rho_lin.inc",
        "var/da/da_physics/da_tp_to_qs.inc",
        "var/da/da_setup_structures/da_setup_firstguess.inc",
        "var/da/da_tools/da_add_noise.inc",
        "var/da/da_tools/da_get_time_slots.inc",
        "var/da/da_transfer_model/da_transfer_wrftoxb.inc",
        "var/da/da_transfer_model/da_transfer_xatowrftl.inc",
        "var/da/da_vtox_transforms/da_transform_xtoxa.inc",
        "var/da/da_util/da_advance_time.f90",
        "var/gen_be/gen_be_ep2.f90",
        "var/gen_be/gen_be_stage0_wrf.f90",
        "var/gen_be/gen_be_stage1.f90",
        "var/gen_be/gen_be_stage2.f90",
        "var/gen_be/gen_be_stage2a.f90",
        "var/gen_be/gen_be_stage3.f90",
        "var/gen_be/gen_be_stage4_regional.f90",
        "var/gen_be/gen_be_diags.f90",
        "var/gen_be/gen_be_ensmean.f90"),
    # The WRFPLUS drivers USE the compiled libwrflib modules by name; these
    # are the files defining every routine they CALL.
    "tools/wrfplus_oracle": (
        "dyn_em/module_diffusion_em.F",
        "wrftladj/module_advect_em_ad.F",
        "wrftladj/module_advect_em_tl.F",
        "wrftladj/module_bc_ad.F",
        "wrftladj/module_bc_em_ad.F",
        "wrftladj/module_bc_em_tl.F",
        "wrftladj/module_bc_tl.F",
        "wrftladj/module_big_step_utilities_em_ad.F",
        "wrftladj/module_big_step_utilities_em_tl.F",
        "wrftladj/module_bl_surface_drag_ad.F",
        "wrftladj/module_bl_surface_drag_tl.F",
        "wrftladj/module_cu_du_ad.F",
        "wrftladj/module_cu_du_tl.F",
        "wrftladj/module_diffusion_em_ad.F",
        "wrftladj/module_diffusion_em_tl.F",
        "wrftladj/module_em_ad.F",
        "wrftladj/module_em_tl.F",
        "wrftladj/module_mp_mkessler_ad.F",
        "wrftladj/module_mp_mkessler_tl.F",
        "wrftladj/module_small_step_em_ad.F",
        "wrftladj/module_small_step_em_tl.F"),
}

#: Lanes held whatever the routine comparison says.
_NOAHMP_HOLD = ("runs the Noah-MP submodule (phys/noahmp: 848f54ad at "
                "4.6.1, e5c08598 at 4.7.1, 5da0b241 at 4.8.0, e7b26ca4 at "
                "4.8.1), which the ledger never opens (Noah-MP v5 licence; "
                "manifest.EXCLUDED), so nothing shows its words carry")

FORCED_HOLD = {
    **{lane: _NOAHMP_HOLD for lane in (
        "tools/noahmp_options_wrf461_oracle",
        "tools/noahmp_snow_age_oracle",
        "tools/noahmp_soil4_wrf471_oracle",
        "tools/noahmp_wrf461_oracle",
        "tools/urban_water_balance_oracle",
        "tools/urban_wrf480_oracle")},
    "tools/wrf480_capture": "its dumps come from a solve_em hook instrumented "
                            "into a 4.8.0 tree (instrument.py, targets-480.json) "
                            "of a native 4.8.0 run: relabelling would claim a "
                            "4.8.1 capture; rebuild it with the dycore ports",
    "tools/wrfda_oracle": "3D-Var carries: WRFDA 4.8.1's da_wrfvar.exe "
                          "reproduces the 4.7.1 tutorial word for word "
                          "(wrf481-3dvar-identity.json).  4D-Var does "
                          "not: its NL model is WRFPLUS's solve_em, which "
                          "picks up R1 at 4.8.1 while WRFPLUS's TL/AD stay "
                          "4.7.1's; rebuild the 4D-Var lanes with WRFPLUS "
                          "4.8.1 (DA worker)",
}
#: Lanes whose referee is WRF 4.8.1 itself (fixtures and native runs made
#: from the pinned 4.8.1 builds), so nothing has to carry over: the verdict
#: is "built 4.8.1" whatever the routine comparison would say.
BUILT_481 = {
    "tools/wrf481_dycore_confirm": "native WRF 4.8.1 and 4.7.1 scalar wrf.exe "
                                   "runs of one real.exe 4.8.1 case (P1b, R1; "
                                   "P1c diff_opt 1 and km_opt 5 arms, R2/R3)",
    "tools/sms3dtke_wrf471_oracle": "a second tile record from byte-unmodified "
                                    "WRF 4.8.1 (SMS_WRF_RELEASE=4.8.1) beside "
                                    "the 4.7.1 one, same cases (P1c, R3)",
    "tools/boulac_wrf461_oracle": "a WRF 4.8.1 record (tests/data/oracles/boulac/"
                                   "wrf481) built against the strict 4.8.1 "
                                   "wrf.exe's own module_bl_boulac object, beside "
                                   "the 4.6.1 one (P5a, P1)",
    "tools/sfire_wrf471_oracle": "builds against byte-unmodified WRF 4.8.1 "
                                  "(SFIRE_WRF_RELEASE=4.8.1, SOURCES-v4.8.1.sha256): "
                                  "the routine corpus is word-identical to 4.7.1's, "
                                  "and the regime corpus compiles 4.8.1's own "
                                  "fire_upwind_split = 1 x upwind, which the 4.7.1 "
                                  "regimes carried as a correction (P7, P15)",
    "tools/keps_wrf471_oracle": "a WRF 4.8.1 record (tests/data/oracles/keps481, "
                                 "wrf481.sh) from byte-unmodified 4.8.1 "
                                 "module_bl_keps.F beside the 4.7.1 one (P5a, P2)",
    "tools/shinhong480_oracle": "a WRF 4.8.1 record (shinhong480_columns/"
                                "corpus.wrf481-out.bin.gz) from the strict 4.8.1 "
                                "wrf.exe's own bl_shinhong and module_bl_shinhong "
                                "objects on the same 1,161 columns, beside the "
                                "4.8.0 ones (P5b, P3)",
    "tools/gwdo_kim_wrf480_oracle": "a WRF 4.8.1 record (gwdo_kim480/"
                                    "gwdo-kim480-wrf481-*, build481.sh) from "
                                    "the strict 4.8.1 build's own bl_gwdo "
                                    "code and module_bl_gwdo object on the "
                                    "same columns, beside the 4.8.0 ones "
                                    "(P5c, P4)",
    "tools/ntu_wrf481_oracle": "native WRF 4.8.1 NTU (stock gfortran 13.3 "
                               "build under glibc 2.43), batches A/C/D/E/L "
                               "(P3c, ntu_version=wrf_481)",
    "tools/chem_wrf481_oracle": "chem_prep from byte-unmodified WRF 4.8.1 "
                                "module_chem_utilities.F at use_theta_m 0 "
                                "and 1 (P8, C1 and C4)",
    "tools/wrf480_solar_replay": "the same calls through the radconst and "
                                 "calc_coszen object code of the strict "
                                 "WRF 4.8.1 serial build (P2, S13 carried "
                                 "as solar_generation=wrf_480)",
}
#: Changed routines a lane reaches only through a branch 4.8.1 did not
#: change, by lane, with the reason and the sha256 of the routine's 4.8.1
#: code (comments stripped) the reason was read from, and the ledger's own
#: reason for the hit.  A hit is inert only while both are unchanged, so a
#: later edit to the routine, or a module-level change in another word it
#: uses, holds the lane again.  A lane whose every hit is inert is re-pinned; the hits are
#: kept as ``inert_changed_routines``.
#: Why the RUC and SFCLAY sea-ice hits are inert for the MYNN-SFC lane.
_MYNNSFC_REPLAY_ONLY = (
    "reached only through surface_driver, which the lane names in "
    "locals_unread.py's prose about mynnsfc_driver's call site; "
    "replay_mynnsfc.F90 calls mynnsfc_driver and mynn_seaice_wrapper "
    "directly and never runs surface_driver")
#: Why the volcanic (C7) hits are inert for the GOCART lane.
_GOCART_NOT_VOLCANIC = (
    "C7: reached only through dry_dep_driver's CHEM_VOLC / CHEM_VASH "
    "branches (vash_settling_select, the new wesely + "
    "volc_ash_sulf_so2_drydep_driver arm); the lane's GOCART chem_opt "
    "takes the gocart_drydep_driver and gocart_settling branches, whose "
    "routines are byte-identical 4.7.1 -> 4.8.1")
_VASH = {
    "dry_depvel_ash_sulf_so2": ("added", "7187dbed02aee61a8daa27d6e7ca4a97ed273b198adc11a68aa57b989895b21f"),
    "sulf_settling": ("added", "cd31bdaac66547a99b0523b786b02f309babee69aa913ae1c0d6be699dbe07df"),
    "sulf_settling_driver": ("added", "26f476a8ddf016a65e4ac9dfa9095fce8f54e2cf85080b6fa88b1735a5745417"),
    "vash_settling_driver": ("changed", "6ebe3b5cf52c44aa1171965e6cd5e9a71b258ebc05a489dd9d8f17ed11dbc266"),
    "volc_ash_sulf_so2_drydep_driver": ("added", "90a5c0d9dd8ef4633cbaa4b45541ffce0aba6c908054cff974adfed712da7e58"),
    "vsettling": ("changed", "6ac7dfe47703859583b87e8f413760d2a8798b981a431792ae92082c421f0882"),
}
_RADAR_INIT = {
    "phys/module_mp_radar.F:radar_init": {
        "why": ("4.8.1's radar_init sets up the hail radar globals (xam_h, "
                "xbm_h, the _h mixing-rule strings, melt_outside_h; added "
                "after 4.6.1) and guards 1/xam_h, 1/xbm_h against an "
                "uninitialised zero (4.7.1 -> 4.8.1). The rain, snow and "
                "graupel set-up is the same statements. Only a scheme "
                "with hail reads the _h globals, and this lane's scheme "
                "file is unchanged since its pin, so it reads none of them"),
        "hit": "changed",
        "code_sha256_481": "7a49ee70c7b92d698cf6befddbacb1d8575fb669c711d57f4b07f25133815313",
    },
}
#: The F2 lanes whose only changed routine is radar_init (their scheme
#: files are unchanged since the pin).
_RADAR_LANES = (
    "tools/gsfcgce4ice_wrf461_oracle",
    "tools/gsfcgce_wrf461_oracle",
    "tools/lin_wrf461_oracle",
    "tools/morrison_aero_wrf461_oracle",
    "tools/morrison_wrf461_oracle",
    "tools/thompson_aerosol_column_oracle",
    "tools/thompson_classic_constants",
    "tools/thompson_collision_wrf461_oracle",
    "tools/thompson_mp8_column_oracle",
    "tools/thompson_real_column_parity",
    "tools/thompson_wrf461_oracle",
)

INERT_HITS = {
    **{lane: dict(_RADAR_INIT) for lane in _RADAR_LANES},
    "tools/chem_gocart": {
        "chem/dry_dep_driver.F:dry_dep_driver": {
            "why": ("C7: 4.8.1 renames ash_fall to volc_diags(num_volc_diags), "
                    "adds a CHEM_VOLC arm and excludes CHEM_VOLC from the "
                    "default Wesely branch; the GOCART branches (the GOCART chem_opt "
                    "values: gocart_drydep_driver, gocart_settling_driver) "
                    "are the same statements"),
            "hit": "changed",
            "code_sha256_481": "6db9e163192af93a69757094a08e27009b3a6557c85c8c1ae7ac16642d5ad1f3",
        },
        **{f"chem/module_vash_settling.F:{name}": {
            "why": _GOCART_NOT_VOLCANIC, "hit": hit, "code_sha256_481": sha}
           for name, (hit, sha) in _VASH.items()},
        # make_gocart_rows.py cites emissions_driver.F's GOCART_SIMPLE
        # emiss_opt = 6 block, which is the same text at 4.7.1 and 4.8.1.
        "chem/emissions_driver.F:emissions_driver": {
            "why": ("C7: 4.8.1 adds DY and the map factors to the argument "
                    "list (the volcanic cell area), emiss_opt_vol = 3 and the "
                    "vash PM fractions, all inside the emiss_opt_vol >= 1 "
                    "block. The CASE (GOCART_SIMPLE) emiss_opt = 6 block "
                    "the lane reads is the same statements"),
            "hit": "changed",
            "code_sha256_481": "e3bf1a7487b74b252e0a4d33522944797792bafe5f8c1a42737334b09108ce9c",
        },
        "chem/module_emissions_anthropogenics.F:add_anthropogenics": {
            "why": ("C7: the HCl/CH3Cl index guards. emissions_driver calls "
                    "it only from the RADM2-family and GOCARTRACM_KPP/"
                    "GOCARTRADM2 cases, not from GOCART_SIMPLE"),
            "hit": "changed",
            "code_sha256_481": "5b4f2dd051d567886b278e4ebc79edf30e977916403ab0625dfab3dd54a725cf",
        },
        "chem/module_uoc_dust.F:uoc_dust_driver": {
            "why": ("4.8.1 drops the Noah-MP DRYSMC table lookup; reached "
                    "only under dust_opt = 4 (DUSTUOC), which the lane "
                    "does not run"),
            "hit": "changed",
            "code_sha256_481": "b4120cfa8d6e21807fc0debdd0ec2f635b3864b35c00e61c608bb0b4bd56b50e",
        },
    },
    "tools/mynnsfc_wrf480_oracle": {
        "phys/module_surface_driver.F:mynn_seaice_wrapper": {
            "why": ("P13 makes USTM a required INTENT(INOUT) dummy and drops "
                    "the IF (PRESENT(USTM)) around its blend; WRF's one call "
                    "(surface_driver's sf_sfclay_physics = 5 branch) and the "
                    "replay both pass ustm=, so 4.8.0 already took the blend "
                    "and the wrapper's words are 4.8.1's"),
            "hit": "changed",
            "code_sha256_481": "258e7a6a32621a5015df454911ee2c841c7809416bf61cf2dd509944153f7715",
        },
        "phys/module_sf_ruclsm.F:snowseaice": {
            "why": _MYNNSFC_REPLAY_ONLY + " (P12, RUC)",
            "hit": "changed",
            "code_sha256_481": "66dd5634ac025a3bb8dfe35c3f888f5d586746837b359f1cb92a6989b26eb1c7",
        },
        "phys/module_sf_ruclsm.F:snowtemp": {
            "why": _MYNNSFC_REPLAY_ONLY + " (P12, RUC)",
            "hit": "changed",
            "code_sha256_481": "f359108aae7c7e2ab1b473af712a598533ff0280379c606af1c91bb896c1e07c",
        },
        "phys/module_surface_driver.F:sfclay_seaice_wrapper": {
            "why": _MYNNSFC_REPLAY_ONLY + " (P13, sf_sfclay_physics = 91)",
            "hit": "changed",
            "code_sha256_481": "a0c3f3bec9c23836b383533cad63e6530941a5244b6151be6ee69ea8390142a7",
        },
        "phys/module_surface_driver.F:sfclayrev_seaice_wrapper": {
            "why": _MYNNSFC_REPLAY_ONLY + " (P13, sf_sfclay_physics = 1)",
            "hit": "changed",
            "code_sha256_481": "6d5a2f922d6f25262e66bee4d91fe3f22d748c1ba34bcb7d2b778c834a007bc5",
        },
    },
    "tools/gd_wrf461_oracle": {
        "phys/module_cu_gd.F:gdinit": {
            "why": ("P5 moves the APR_* zeroing under IF (.NOT. restart); the "
                    "lane starts from gdinit's restart = .false. state "
                    "(run_gd.F90:101), where 4.8.0 and 4.8.1 zero the same "
                    "fields"),
            "hit": "changed",
            "code_sha256_481": "a33a156b184222a0ae37e8518c34657a2f2ef2d83f4746732dc280a7bcbcf01f",
        },
    },
    "tools/upper_damping_wrf461_oracle": {
        "dyn_em/module_big_step_utilities_em.F:w_damp": {
            "why": ("the module-level code differs 4.6.1 -> 4.8.1 in two "
                    "lines: 4.7.1's VPOW/VPOWX guard, #if (RWORDSIZE == 4) -> "
                    "#ifndef DOUBLE_PRECISION, which picks the same "
                    "single-precision routines, and the USE list's gfscheme "
                    "-> gflscheme (4.8.0 GFL); w_damp shares only the word "
                    "ifndef (its own OPTIMIZE_CFL_TEST guard) and calls "
                    "neither VPOW nor VPOWX"),
            "hit": "module-level code of dyn_em/module_big_step_utilities_em.F "
                   "changed (ifndef)",
            "code_sha256_481": "28beea2e12cbdfbee30281fa4d9db5c397941ee0511b2a0836b4b69e78304124",
        },
    },
}


def _code_sha(index: TreeIndex, hit: str) -> str | None:
    rel, name = hit.rsplit(":", 1)
    body = index.defs.get((rel, name))
    return None if body is None else hashlib.sha256(body.encode()).hexdigest()
NO_FILES_HOLD = ("cites no WRF source path the ledger can compare, so nothing "
                 "shows its words carry to 4.8.1")

ABSENT_481_HOLD = ("a WRF source path it pins is absent at 4.8.1, so nothing "
                   "shows its words carry to 4.8.1")
LANE_PIN_HOLD = ("its own SOURCES*.sha256 pins a cited file to bytes other "
                 "than the pin tree's, so the ledger compared a tree the "
                 "lane's build would refuse")


def lane_source_pins(lane: str) -> dict[str, str]:
    """The digests a lane's build enforces: its SOURCES*.sha256 files."""
    pins = {}
    for path in sorted((ROOT / lane).glob("SOURCES*.sha256")):
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2:
                pins[parts[1].lstrip("*")] = parts[0]
    return pins


WHOLE_MODEL_SEEDS = {"wrf_init", "wrf_run", "integrate", "solve_interface",
                     "start_domain", "med_initialdata_input"}


def build(trees: dict[str, Path]) -> dict:
    def scan(tops):
        index = {release: TreeIndex(tree, tops) for release, tree in trees.items()}
        changed = {release: changed_routines(index[release], index["4.8.1"])
                   for release in trees if release != "4.8.1"}
        return index, changed
    scans = {SCANNED: scan(SCANNED)}
    lanes = {}
    for lane, pin in LANES.items():
        if not (ROOT / lane).exists():
            continue
        tops = (SCANNED_CHEM if FAMILY[lane] in CHEM_FAMILIES
                else SCANNED_DA if FAMILY[lane] in DA_FAMILIES else SCANNED)
        if tops not in scans:
            scans[tops] = scan(tops)
        index, changed = scans[tops]
        graphs = {release: index[release].graph for release in trees}
        words = lane_words(lane)
        old_tree, new_tree = trees[pin], trees["4.8.1"]
        files = {}
        enforced = lane_source_pins(lane)
        for rel in [*cited_paths((lane,)), *EXTRA_CITED.get(lane, ())]:
            old, new = old_tree / rel, new_tree / rel
            sha_old, sha_new = _sha(old), _sha(new)
            if sha_old is None and sha_new is None:
                continue
            row = {"sha256_pin": sha_old, "sha256_v4.8.1": sha_new}
            if enforced.get(rel, sha_old) != sha_old:
                row["sha256_lane_sources"] = enforced[rel]
            if sha_old != sha_new:
                row["delta"] = (file_delta(old, new) if rel.endswith(_SOURCE_SUFFIXES)
                                else "not Fortran: compared as bytes only")
                row["changes_481"] = CHANGES.get(rel, [])
            files[rel] = row
        # The routines the lane names, among those of the WRF files it
        # pins: a word is a routine of the lane only inside its own scope.
        scope: set[tuple[str, str]] = set()
        for rel in files:
            for release in (pin, "4.8.1"):
                scope |= {key for key in index[release].defs if key[0] == rel}
        start = {key for key in scope if key[1] in words}
        if lane in WHOLE_MODEL:
            for release in (pin, "4.8.1"):
                start |= {key for key in index[release].defs
                          if key[1] in WHOLE_MODEL_SEEDS}
        named = {name for _rel, name in start}
        exercised = (closure(start, graphs[pin]) | closure(start, graphs["4.8.1"]))
        pin_changed = changed.get(pin, {})
        hits = {f"{rel}:{name}": pin_changed[rel, name]
                for rel, name in sorted(exercised & set(pin_changed))}
        inert = {hit: spec for hit, spec in INERT_HITS.get(lane, {}).items()
                 if hits.get(hit) == spec["hit"]
                 and _code_sha(index["4.8.1"], hit) == spec["code_sha256_481"]}
        hits = {hit: why for hit, why in hits.items() if hit not in inert}
        hold = (FORCED_HOLD.get(lane) or (None if files else NO_FILES_HOLD)
                or (ABSENT_481_HOLD if any(row["sha256_v4.8.1"] is None
                                           for row in files.values()) else None)
                or (LANE_PIN_HOLD if any("sha256_lane_sources" in row
                                         for row in files.values()) else None))
        if lane in BUILT_481:
            verdict, hold = "built 4.8.1", None
        else:
            verdict = "held" if hits or hold else "re-pinned 4.8.1"
        lanes[lane] = {"family": FAMILY[lane],
                       "pin": pin,
                       "verdict": verdict,
                       "built_because": BUILT_481.get(lane),
                       "held_because": hold,
                       "whole_model": WHOLE_MODEL.get(lane),
                       "named_routines": sorted(named),
                       "exercised_changed_routines": hits,
                       "inert_changed_routines": inert,
                       "files": files}
    return {"schema": "woof.wrf481-lanes.v1",
            "meaning": ("A lane is re-pinned to WRF 4.8.1 when no routine it "
                        "names, nor any routine those can call, has different "
                        "code (comments aside) at 4.8.1 than at its pin; its "
                        "fixtures are kept.  Any other lane is held for the "
                        "phase that ports the change."),
            "lanes": lanes}


def load() -> dict:
    return json.loads(LEDGER.read_text(encoding="utf-8"))


def repinned() -> list[str]:
    """The lanes the ledger re-pins to WRF 4.8.1, fixtures as they are."""
    return sorted(lane for lane, row in load()["lanes"].items()
                  if row["verdict"] == "re-pinned 4.8.1")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tree", action="append", required=True,
                   help="RELEASE=PATH, for 4.8.1, 4.8.0, 4.7.1 and 4.6.1")
    b.add_argument("--out", type=Path, default=LEDGER)
    sub.add_parser("show")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        trees = dict(item.split("=", 1) for item in args.tree)
        trees = {release: Path(path) for release, path in trees.items()}
        table = build(trees)
        args.out.write_text(json.dumps(table, indent=1) + "\n",
                            encoding="utf-8", newline="\n")
        repinned = sum(row["verdict"] == "re-pinned 4.8.1"
                       for row in table["lanes"].values())
        print(f"{len(table['lanes'])} lanes, {repinned} re-pinned 4.8.1 -> {args.out}")
        return 0
    for lane, row in load()["lanes"].items():
        why = ", ".join(row["exercised_changed_routines"]) or (row.get("held_because") or "")
        print(f"{lane}: {row['verdict']}" + (f" ({why})" if why else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
