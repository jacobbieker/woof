from __future__ import annotations
from contextvars import ContextVar
from functools import lru_cache
from woof.core.device_cache import cuda_cache
from pathlib import Path
from types import MappingProxyType

from woof.core.constants import CUDA_DEFINES

_KDIR = Path(__file__).parent

# Every read of a .cu/.cuh in this directory is UTF-8, named explicitly.
#
# These sources are the input to nvrtc AND to the pinned hash the kernel
# manifest records (certify/kernel_manifest.py::record_module digests exactly
# the string module_source returns).  Path.read_text() with no encoding
# decodes with the host's locale, which is cp1252 on a stock Windows box, and
# cp1252 does not fail on a UTF-8 em dash -- it silently turns the three bytes
# into three characters.  acoustic.cu, advection.cu and coriolis_map.cu all
# carry U+2014 in comments, so the same checkout produced two different
# source_sha256 values depending on the host, with nothing raising to say so.
# The Thompson translation units happen to be pure ASCII today, which is luck,
# not a property anyone is maintaining.
_ENCODING = "utf-8"

# Explicit, closed allow-list of modules that receive an extra device header
# prepended between the preamble and their own source.  There is no #include
# path under cupy.RawModule, so this is how the six aerosol-aware Thompson
# (mp_physics=28) translation units share one set of __device__ helpers.
#
# The mechanism is deliberately inert for everything else: a module absent
# from this dict contributes the empty string and therefore assembles a
# BYTE-IDENTICAL source to what it assembled before this hook existed.  That
# is what keeps woof/core/kernels/thompson.cu's compiled source string -- and
# so its PTX, register allocation and FP contraction -- unchanged by
# construction rather than by measurement.  tests/test_kernel_loader_inert.py
# proves it for every .cu file in this directory.
#
# This table must stay a literal name -> filenames mapping.  Do not give it
# filesystem probing, globbing, or any implicit fallback.
_EXTRA_HEADERS: dict[str, tuple[str, ...]] = {
    "morrison_aero": ("noahmp_leaves.cu",),
    "morrison_aero_refl": ("noahmp_leaves.cu", "refl.cu"),
    "udm": ("glibc_flt32.cuh", "glibc_flt64.cuh", "thompson_aerosol_libm.cuh", "thompson_column_support.cuh", "thompson_column_radar.cuh", "udm_math.cuh", "udm_generated.cuh"),
    "rcon": ("glibc_flt32.cuh", "glibc_flt64.cuh", "thompson_aerosol_libm.cuh", "thompson_column_support.cuh", "thompson_column_radar.cuh", "rcon_math.cuh", "rcon_generated.cuh"),
    "fogdes": ("glibc_flt32.cuh",),
    "madwrf": ("glibc_flt32.cuh",),
    "deng": ("glibc_flt32.cuh", "deng_support.cuh", "deng_column.cuh"),
    "grims": ("glibc_flt32.cuh",),
    "shcu_nscv": ("glibc_flt32.cuh",),
    "tc_mixing": ("glibc_flt32.cuh", "smag2d.cu"),
    "km5": ("glibc_flt32.cuh", "km5_math.cuh"),
    "km5_hex": ("glibc_flt32.cuh", "km5_math.cuh", "km5.cu"),
    "km5_geometry": ("glibc_flt32.cuh", "smag2d.cu"),
    "sfs_output": ("glibc_flt32.cuh", "smag2d.cu"),

    "flg_driver": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "flg_column": ("glibc_flt32.cuh", "flg_workspace_generated.cuh"),
    "flg": ("glibc_flt32.cuh",),
    "flg_gases": ("glibc_flt32.cuh", "flg_gases_generated.cuh"),
    "flg_streams": ("glibc_flt32.cuh", "flg_streams_generated.cuh"),
    "sas": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh",
            "atan_scalar_flt32.cuh", "wrf_atan_f32.cuh"),
    "gfdleta_init": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "gfdleta_lw_helpers": ("portable_libm64.cuh",),
    "gfdleta_tables": ("glibc_flt32.cuh", "gfdleta_table_coefficients.cuh"),
    "gfdleta_math_probe": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_trig_flt32.cuh", "portable_libm64.cuh", "gfdleta_support.cuh"),
    "gfdleta_co2_init": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_trig_flt32.cuh", "portable_libm64.cuh", "gfdleta_support.cuh", "gfdleta_co2_init.cuh"),
    "gfdleta_table_runtime": ("glibc_flt32.cuh",),
    "gfdleta_column": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_trig_flt32.cuh", "portable_libm64.cuh", "gfdleta_support.cuh", "gfdleta_column.cuh"),
    # The 256-layer storage tier of the two units above (woof/core/gfdleta_levels.py).
    "gfdleta_co2_init_l256": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_trig_flt32.cuh", "portable_libm64.cuh", "gfdleta_support.cuh", "gfdleta_co2_init_l256.cuh"),
    "gfdleta_column_l256": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_trig_flt32.cuh", "portable_libm64.cuh", "gfdleta_support.cuh", "gfdleta_column_l256.cuh"),
    "cam3_prepare": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh", "swint.cu"),
    "cam3_paths": ("glibc_flt64.cuh",),
    "cam3_emissivity": ("glibc_flt64.cuh",),
    "gsfcsw": ("glibc_flt32.cuh",),
    "boulac": ("glibc_flt32.cuh",),


    "keps": ("glibc_flt32.cuh", "mynn_pbl.cu"),

    "level_diagnostics": ("glibc_flt32.cuh",),
    "afwa_buoyancy": ("glibc_flt32.cuh",),
    "afwa_severe": ("glibc_flt32.cuh",),
    "afwa_diagnostics": ("glibc_flt32.cuh", "log10_flt32.cuh"),
    "afwa_turbulence": ("glibc_trig_flt32.cuh",),
    "nwp_windows": ("glibc_flt32.cuh",),
    "native_surface_diagnostics": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "nwp_hail": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_flt64.cuh", "nwp_hail_bins.cuh"),
    "dfi_reset": ("glibc_flt32.cuh",),

    "pxsfclay": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh", "scalar_atan.cuh"),

    "solar_eclipse": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "wrf_stock_aer3": ("glibc_flt32.cuh", "rrtmg_aer3.cu"),
    "cldfra3": ("glibc_flt32.cuh", "wrf471_log10f.cuh"),
    "farms": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh", "portable_libm64.cuh", "wrf471_log10f.cuh"),
    "global_ideal_init": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "global_polar": ("glibc_trig_flt32.cuh",),
    "global_hydrostatic": ("glibc_flt32.cuh",),
    "global_rotation": ("glibc_trig_flt32.cuh",),
    "global_geometry": ("glibc_flt32.cuh",),
    "idealized_forcing": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "trajectory": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_trig_flt32.cuh"),
    "tracer_pblmix": ("mynn_scalar_mix.cu",),
    "wind_mav": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_trig_flt32.cuh", "portable_libm64.cuh", "glibc_flt64.cuh"),
    # WRF v4.8.0 original Fitch + THRUST (windfarm_induction=0, wind_fitch_480.cu);
    # the same glibc asinf words wind_mav.cu's rotor-area integral uses.
    "wind_fitch_480": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "wind_legacy": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "gsd_helicity": ("gsd_helicity_helpers.cuh",),
    "gsd_diagnostics": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_flt64.cuh", "gsd_hail_bins.cuh"),
    # hailcast_version = "wrf_481" calls the glibc transcriptions
    # (hailcast_libm.cuh); wrf_461 and wrf_39_noaa keep CUDA's libm.
    "hail": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_flt64.cuh",
             "glibc_trig_flt32.cuh", "hailcast_support.cuh", "hailcast_libm.cuh",
             "hailcast_wrf.cuh", "hailcast_wrf39.cuh", "hailcast_wrf481.cuh"),
    "thompson_column": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                        "thompson_aerosol_libm.cuh", "thompson_column_support.cuh", "thompson_column_radar.cuh",
                        "thompson_column_generated.cuh"),
    "temf": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "temf_sfclay": ("glibc_flt32.cuh", "temf_log10_flt32.cuh"),
    "acoustic": ("glibc_trig_flt32.cuh",),
    # The partial-depth nest's top (Phase D2) composes acoustic.cu's own
    # device helpers ahead of its entry points; a new module, so the
    # acoustic unit and its launches keep their bytes.
    "nest_top": ("glibc_trig_flt32.cuh", "acoustic.cu"),
    "lin_refl": ("refl.cu",),
    "lin": ("glibc_flt32.cuh", "lin_support.cuh", "lin_wrf.cuh"),
    "goddard": ("glibc_flt32.cuh", "portable_libm64.cuh", "goddard_bands.cuh", "goddard_sounding.cuh"),
    # WOOF float32 math for the WRF aerosol column arithmetic.
    "aer_opt2": ("glibc_flt32.cuh",),
    "satmedmf": ("glibc_flt32.cuh", "glibc_flt64.cuh", "gfs_physcons.cuh", "satmedmf_common.cuh", "satmedmf_column.cuh"),
    # GFS v17 surface group (woof.core.gfs_surface): the SA-TKE-EDMF arithmetic words and fpvs.
    "gfs_surface": ("glibc_flt32.cuh", "glibc_flt64.cuh", "gfs_physcons.cuh", "satmedmf_common.cuh"),
    # RunConfig.satmedmf_options = "gfs_v17": the same unit over the GFS v17
    # transcription (satmedmf_column_gfsv17.cuh), with SM_GFS_V17's options.
    # GFS v17 interstitials after TEMPO (woof/core/gfs_mp_post.py): glibc exp/pow.
    "gfs_mp_post": ("glibc_flt32.cuh", "glibc_flt64.cuh"),
    "satmedmf_gfsv17": ("glibc_flt32.cuh", "glibc_flt64.cuh", "gfs_physcons.cuh", "satmedmf_common.cuh", "satmedmf_column_gfsv17.cuh"),
    # The GFS v17 physics group (woof.core.gfs_v17_bind): the same unit and options with GFS v17
    # TEMPO's tracer layout, ntke = ntrac - 1 (TKE at 9, ozone at 10, nvdiff == ntrac).
    "satmedmf_gfsv17_tempo": ("glibc_flt32.cuh", "glibc_flt64.cuh", "gfs_physcons.cuh", "satmedmf_common.cuh", "satmedmf_column_gfsv17.cuh"),
    "sstskin": ("glibc_flt32.cuh",),
    "upper_wind_limiter": ("glibc_flt32.cuh",),
    # WRF's ocean mixed layer (module_sf_oml.F) takes FSQRT from here.
    "oml": ("glibc_flt32.cuh",),
    # Reuse the scalar high-order helpers without moving the order-3 unit.
    "pd_vertical_sl": ("pd_advection.cu",),
    "sfire_coupling": ("glibc_trig_flt32.cuh",),
    "sfire_ideal": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh", "sfire_libm.cuh"),
    "sfire_ideal_atmos": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    # Reuse the existing FRH2O device function for cold-start soil water.
    # noah.cu needs the glibc header for its sea-ice column (below).
    "noah_init": ("glibc_flt32.cuh", "noah.cu"),
    "pxlsm_init": ("glibc_flt32.cuh", "noah.cu"),
    "pxlsm_driver": ("glibc_flt32.cuh",),
    # noah.cu carries noah_seaice_column (WRF's seaice_noah), which calls
    # glibc's float32 expf/powf (gfk_exp, gfk_pow) as gfortran's build
    # does.  The ordinary land column calls none of them.
    "noah": ("glibc_flt32.cuh",),
    "noah_seaice_options": ("glibc_flt32.cuh", "noah_seaice_options.cuh", "noah.cu"),
    "noah_fractional": ("glibc_flt32.cuh",),

    "noah_ua_sfcdiags": ("glibc_flt32.cuh",),
    "noah_ua": ("glibc_flt32.cuh", "noah_ua_plain.cuh", "noah_mosaic.cu", "noah_ua.cuh", "noah.cu"),
    "noah_mosaic_ua": ("glibc_flt32.cuh", "noah_ua.cuh", "noah_mosaic.cu"),
    "horizontal": ("portable_libm64.cuh",),
    "portable_libm64_grade": ("portable_libm64.cuh",),
    "vert_interp": ("glibc_flt32.cuh",),
    "thompson_collision": ("glibc_flt32.cuh", "glibc_flt64.cuh", "thompson_classic_constants.cuh", "thompson_collision_constants.cuh"),
    "thompson_cold_start": ("glibc_flt32.cuh", "portable_libm64.cuh"),
    "chem_prep": ("glibc_flt32.cuh",),
    "chem_dust": ("glibc_flt32.cuh",),
    # University of Cologne dust (dust_opt = 4), graded word for word against
    # the WRF v4.8.1 oracle (tests/test_chem_uoc_dust_wrf481_parity.py):
    # glibc's binary64 exp/log/pow and float32 powf.
    "chem_dust_uoc": ("glibc_flt32.cuh", "glibc_flt64.cuh"),
    # GOCART DMS ocean emission (dmsemis_opt = 1), graded word for word
    # against the WRF v4.8.1 oracle (tests/test_chem_dms_wrf481_parity.py):
    # glibc's binary64 pow.
    "chem_dms": ("glibc_flt32.cuh", "glibc_flt64.cuh"),
    "chem_seasalt": ("glibc_flt32.cuh",),
    "chem_rrtmgp_aerosol": ("glibc_flt32.cuh",),
    "chem_sulfur": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "chem_ageing": ("glibc_flt32.cuh",),
    "chem_settling": ("glibc_flt32.cuh",),
    "chem_drydep_gocart": ("glibc_flt32.cuh",),
    "chem_optics": ("glibc_flt32.cuh",),
    # RADM2 gas phase (chem_opt = 1/2), graded word for word against the
    # WRF v4.7.1 column oracle (tests/test_chem_radm2_wrf471_parity.py):
    # WOOF's glibc 2.39 float32 expf/powf and log10f.
    "chem_radm2": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh"),
    # MADE/SORGAM (chem_opt = 2, RPMARES branch), graded word for word against
    # the WRF v4.7.1 oracle (tests/test_chem_sorgam_wrf471_parity.py): WOOF's
    # glibc 2.39 float32 and binary64 exp/log/pow, correctly rounded binary64
    # acos/cos (CORE-MATH) and sin (f64cr).
    "chem_sorgam": ("glibc_flt32.cuh", "glibc_flt64.cuh", "f64cr.cuh"),
    # Fast-TUV photolysis (phot_opt = 3), graded word for word against the
    # WRF v4.7.1 oracle (tests/test_chem_ftuv_wrf471_parity.py): WOOF's glibc
    # 2.39 binary64 exp/log/pow, correctly rounded binary64 cos/acos
    # (CORE-MATH) and sin/atan/log10 (f64cr), FADD/DADD (glibc_flt32.cuh).
    "chem_ftuv": ("glibc_flt32.cuh", "glibc_flt64.cuh", "f64cr.cuh"),
    # The mp=28 units evaluate WRF's EXP/LOG/LOG10/** through WOOF's own
    # float32 and binary64 libm words (thompson_aerosol_libm.cuh),
    # measured equal to the gfortran oracle host's words; CUDA's
    # builtins are different functions and left no column of the 0 ULP
    # column oracle bit-identical (tools/thompson_aerosol_column_oracle).
    "thompson_aerosol_probe": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                               "thompson_aerosol_libm.cuh",
                               "thompson_aerosol_common.cuh"),
    "thompson_aerosol_state": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                               "thompson_aerosol_libm.cuh",
                               "thompson_aerosol_common.cuh"),
    "thompson_aerosol_sat": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                               "thompson_aerosol_libm.cuh",
                               "thompson_aerosol_common.cuh"),
    "thompson_aerosol_cold": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                               "thompson_aerosol_libm.cuh",
                               "thompson_aerosol_common.cuh"),
    "thompson_aerosol_warm": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                               "thompson_aerosol_libm.cuh",
                               "thompson_aerosol_common.cuh"),
    "thompson_aerosol_sed": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                               "thompson_aerosol_libm.cuh",
                               "thompson_aerosol_common.cuh"),
    # The LW solver derives the Planck sources itself instead of loading
    # what rrtmgp_planck_sources wrote; the helpers it needs live in a
    # header whose every FP op is pinned (HOWTO 13.6j).  rrtmgp_gas is
    # deliberately NOT listed -- it keeps its own helpers verbatim so its
    # assembled source and PTX stay byte-identical.
    # The strict process adds the exact chain's float32 libm header; a default
    # process composes rrtmgp_rte from rrtmgp_planck_common_default.cuh
    # (_extra_header_text), byte-identical to 2.9.1's helpers.
    "rrtmgp_rte": ("rrtmgp_libm.cuh", "rrtmgp_planck_common.cuh"),
    # glibc 2.39's own float32 expf/logf/powf words, which every kernel
    # graded bitwise against a gfortran oracle must call instead of CUDA's
    # builtins.  gf.cu owned the only copy until New Tiedtke (cu_physics=16)
    # needed the same three functions; the alternative was a THIRD
    # transcription beside gf's gfk_* and noahmp_leaves.cu's r_log/r_exp/
    # r_pow.  Listing gf here costs it the by-construction inertness the
    # unlisted modules keep, so it is bought with a measurement instead:
    # the lift leaves all seven gf entry points at byte-identical
    # local_size_bytes/num_regs/const_size_bytes, and the gf parity suites
    # still grade at max_ulp 0.  See glibc_flt32.cuh's header.
    # Noah mosaic uses scalar glibc float32 words for the WRF column oracle.
    "noah_mosaic": ("glibc_flt32.cuh",),
    # RUC: every EXP, LOG, LOG10, TANH and REAL**REAL of module_sf_ruclsm.F
    # takes WOOF's float32 words (gfk_* here, the log10/expm1/tanh routines in
    # ruc.cu) and the soil-resistance COS takes glibc_cosf, graded bitwise
    # against WRF v4.6.1 by tools/ruc_lsm_gpu_oracle.
    "ruc": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "lake": ("glibc_flt32.cuh", "f64cr.cuh", "lake_support.cuh", "lake_wrf.cuh"),
    # Strict GF adds the WRF normalization header; a default process keeps
    # glibc_flt32.cuh alone (_extra_header_text).
    "gf": ("glibc_flt32.cuh", "gf_wrf_normalization.cuh"),
    # Ferrier-Aligo (mp_physics=5): EXP, ALOG and REAL**REAL in
    # module_mp_fer_hires.F are the float32 libm calls its WRF v4.6.1 column
    # oracle makes, graded at 0 ULP in the strict build.
    "fer_hires": ("glibc_flt32.cuh",),
    # WOOF float32 powers for WRF lightning diagnostics.
    "lightning": ("glibc_flt32.cuh",),
    # Grell-Devenyi (cu_physics=93): EXP and ALOG are WOOF's own float32
    # exp/log (gfk_exp/gfk_log), graded word for word against the gfortran
    # WRF object by tests/test_gd_cu93.py.  A new module, so no existing
    # unit moves; the shared load_module_noftz compiles it.
    "gd": ("glibc_flt32.cuh",),
    # WRF-Chem Wesely gas dry deposition: rc/depvel read exp, log and pow,
    # and glibc's float forms are what the gfortran column oracle ran.
    "chem_drydep_wesely": ("glibc_flt32.cuh",),
    "chem_bioemi": ("glibc_flt32.cuh",),
    "chem_megan": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "chem_ctrans_grell": ("glibc_flt32.cuh",),
    # New Tiedtke: scale_fac reads log(dxref/dx), and glibc's logf is not
    # CUDA's.  Prep stage only so far; cumastrn will add exp and pow.
    "ntiedtke": ("glibc_flt32.cuh",),
    "kfcup": ("glibc_flt32.cuh", "kf_closed_heat.cuh"),
    "pxlsm": ("glibc_flt32.cuh",),
    # Original cu6 uses WOOF's own scalar math routines.
    "tiedtke": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh",
                "tiedtke_support.cuh", "tiedtke_routines.cuh"),
    # Grell 3D (cu_physics=5): EXP and ALOG in cup_env/cup_axx are WOOF's own
    # float32 routines, graded word for word against the gfortran column
    # oracle tools/g3_wrf461_oracle.  A new module, so no existing unit moves.
    "g3": ("glibc_flt32.cuh",),
    # Betts-Miller-Janjic (cu_physics=2): EXP, LOG, real ** real and GAMMA
    # in module_cu_bmj.F are WOOF's own float32 routines, graded at 0 ULP
    # against the gfortran WRF v4.6.1 column oracle
    # (tools/bmj_wrf461_oracle).  A new module, so no existing unit moves.
    "bmj": ("glibc_flt32.cuh",),

    # Previous KF (cu_physics=99) uses these EXP/ALOG/REAL**REAL helpers
    # for the strict WRF column proof. The fast default selects CUDA's
    # standard functions; the strict define is part of the image key.
    "kf_old": ("glibc_flt32.cuh", "kf_closed_heat.cuh"),
    # The single-layer urban canopy model (sf_urban_physics=1): EXP, ALOG
    # and every REAL**REAL in module_sf_urban.F are glibc calls in its WRF
    # v4.7.1 column oracle, graded bitwise.
    "urban_ucm": ("glibc_flt32.cuh",),
    "urban_ucm480": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh",
                     "urban_ucm.cu", "urban_ucm480_support.cuh", "urban_ucm480.cuh"),
    # Urban BEP (sf_urban_physics 2/3), graded bitwise against gfortran/glibc
    # WRF v4.7.1 column oracles: the column uses logf/powf and six trig
    # functions (glibc_trig_flt32.cuh), the surface coupling uses powf.
    "urban_bep": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "urban_bep_couple": ("glibc_flt32.cuh",),
    # MYJ under BEP (module_bl_myjurb.F), graded against gfortran/glibc:
    # EXP and REAL powers are glibc's expf/powf.
    "myjurb": ("glibc_flt32.cuh",),
    # MYJ PBL (module_bl_myjpbl.F): PRODQ2's two EXPs and the sea-QSFC EXP
    # are gfk_exp_fma (the contracted expf, flt32_expf_fma.cuh), THSK/
    # EXNSFC's (1.E5/PSFC)**CAPA is gfk_pow, graded bitwise against the
    # gfortran WRF v4.6.1 column oracle by tests/test_myjpbl_wrf461_parity.py
    # and over every float32 input by tools/myjpbl_wrf461_oracle/libm_sweep.py.
    "myjpbl": ("glibc_flt32.cuh", "flt32_expf_fma.cuh"),
    # QNSE PBL and its EDMF mass flux (bl_pbl_physics=4, mfshconv=1),
    # graded word for word against the gfortran WRF v4.6.1 column oracle
    # (tools/qnse_wrf461_oracle): EXP, LOG and every REAL**REAL but 2.0 are
    # WOOF's own gfk_exp/gfk_log/gfk_pow.  A new module.
    "qnsepbl": ("glibc_flt32.cuh",),
    # The QNSE surface layer (module_sf_qnsesfc.F, sf_sfclay_physics=4):
    # LOG is gfk_log, EXP gfk_exp_fma (the contracted form an FMA host's
    # expf evaluates) and REAL**REAL gfk_pow, graded word for word against
    # the WRF v4.6.1 column oracle by tests/test_qnsesfc_wrf461_parity.py.
    # A new module, so no existing unit moves.
    "qnsesfc": ("glibc_flt32.cuh", "flt32_expf_fma.cuh"),
    # topo_wind arm (ysu_column_topo): glibc powf for the paj TKE profile
    # and the Beljaars convective velocity, as bl_ysu.F90 evaluates them,
    # and the arm's own pieces (get_pblh, the 10 m blend), kept out of
    # ysu_default.cu so its cited line numbers stand.
    "ysu": ("glibc_flt32.cuh", "ysu_topo_default.cuh"),
    # Shin-Hong takes glibc's powf/expf (gfk_pow/gfk_exp) since
    # lane/parity-pbl-libm, graded by tests/test_shinhong_wrf461_parity.py.
    "shinhong": ("glibc_flt32.cuh",),
    # The WRF 4.8.0 Shin-Hong generation (physics_mmm bl_shinhong.F90),
    # graded word for word against the native WRF 4.8.0 strict objects by
    # tools/shinhong480_oracle.  It is composed on shinhong.cu, whose
    # partition functions, solver, mixlen, vdifq and tanhf 4.8.0 left
    # unchanged; a new module, so the 4.6.1 unit's assembled source and
    # cubin do not move.
    "shinhong_480": ("glibc_flt32.cuh", "shinhong.cu"),
    # Corrected generation reuses WOOF's own float32 math and the qualified
    # YSU driver arithmetic. The legacy module retains its original source.
    "ysu_480": ("glibc_flt32.cuh", "ysu_480_topo.cuh"),
    # The UW moist-turbulence PBL (bl_pbl_physics=9) computes in binary64
    # like the CAM code it transcribes: glibc's own binary64 exp/log/pow,
    # the rounding-pinned R8 vocabulary, then the CAM modules in call order
    # (saturation lookups, the implicit diffusion solver, exacol/zisocl/
    # compute_cubic, caleddy, compute_eddy_diff with trbintd/sfdiag and the
    # camuwpbl column driver).  A new module, so no existing unit moves.
    # woof's clean-room spectral discrete-ordinate solver (woof/radtran):
    # binary64 exp/cos through the word-exact ports, so CUDA, Metal and the
    # host build agree word for word.  A new module, so no existing unit moves.
    "radtran_disort": ("glibc_flt64.cuh",),
    "uwpbl": ("glibc_flt64.cuh", "uwpbl_common.cuh", "uwpbl_wvsat.cuh",
              "uwpbl_vdiff.cuh", "uwpbl_zisocl.cuh", "uwpbl_caleddy.cuh",
              "uwpbl_eddy.cuh", "uwpbl_driver.cuh"),
    # GFS SAS (cu_physics = 94, module_cu_sas.F) computes in binary64
    # (kind_phys) and is graded word for word against the built WRF trees
    # (tools/sas_wrf461_oracle): its funcphys tables and the scheme's EXP and
    # REAL powers call WOOF's own binary64 exp and pow from this header.  A
    # new module, so no existing unit moves.
    "gfs_sas": ("glibc_flt64.cuh",),

    # CAM5 Zhang-McFarlane deep convection (cu_physics = 7), graded word for
    # word against its WRF v4.6.1 gfortran column oracle
    # (tools/camzm_wrf461_oracle): binary64 like the CAM code, so it lists
    # the shared CAM5 layer -- WOOF's own binary64 exp/log/pow, the
    # rounding-pinned R8 vocabulary and wv_saturation lookups the UW PBL
    # established, and cam5_support.cuh (cldwat_fice, the WRF-facing float32
    # vocabulary) -- plus WOOF's own float32 expf/powf for get_tpert, which
    # works in WRF's default REAL.  A new module, so no existing unit moves.
    "camzm": ("glibc_flt32.cuh", "glibc_flt64.cuh", "uwpbl_common.cuh",
              "uwpbl_wvsat.cuh", "cam5_support.cuh"),
    # The UW shallow cumulus (shcu_physics=2) is the same CAM5 suite: it
    # reuses the UW PBL port's binary64 exp/log/pow, its rounding-pinned
    # R8 vocabulary, workspace pool and CAM constants, and its saturation
    # lookups (estblf, fqsatd), then adds CAM's erfc and the scheme's own
    # column.  A new module, so no existing unit moves.
    "uwshcu": ("glibc_flt64.cuh", "uwpbl_common.cuh", "uwpbl_wvsat.cuh",
               "cam5_error_function.cuh", "uwshcu_cam.cuh", "uwshcu_column.cuh"),
    # WRF swint_opt = 1 (module_radiation_driver.F radconst/calc_coszen,
    # update_swinterp_parameters, interp_sw_radiation of the operational
    # HRRR fork): LOG and ** are glibc's logf/powf, SIN/COS/ASIN glibc's
    # sinf/cosf/asinf, graded bitwise against the fork's gfortran/glibc
    # Fortran by tests/test_swint_interpolation.py.  A new module, so no
    # existing unit moves.
    "rrtmg_legacy_solar": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    "swint": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    # WRF-Solar FARMS (swint_opt = 2, phys/module_ra_farms.F): EXP, **,
    # ALOG10, COS, SIN, ACOS and SINH on REAL(4) are glibc's expf/powf/
    # log10f/cosf/sinf/acosf and the correctly rounded sinhf, graded bitwise
    # against WRF v4.7.1's gfortran Fortran by
    # tests/test_farms_wrf471_parity.py.  The fork's unit, kept beside
    # upstream's "farms" for the MPAS lane.
    "farms_wrf471": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh", "log10_flt32.cuh",
                     "sinhf_flt32.cuh"),
    # WRF aer_opt = 3 shortwave optics (gt_aod, calc_aerosol_rrtmg_sw of
    # the operational HRRR fork): EXP is glibc's expf, graded bitwise
    # against the fork's gfortran/glibc Fortran by
    # tests/test_rrtmg_aerosol_optics.py.  A new module.
    "rrtmg_aer3": ("glibc_flt32.cuh",),
    # Kessler warm rain (mp_physics=1): its six REAL**REAL powers and its
    # one EXP take WOOF's own float32 gfk_pow/gfk_exp, graded bitwise
    # against the WRF v4.6.1 column oracle by
    # tests/test_kessler_wrf461_parity.py.  With CUDA's powf/expf (and the
    # old qr shortcut) the strict build missed it by up to 42 ULP in qv and
    # 1 ULP in theta (lane/verify-kessler-mp1).
    "kessler": ("glibc_flt32.cuh",),
    # Dudhia shortwave (ra_sw_physics=1): REAL**0.635 is WOOF's own gfk_pow
    # and ALOG10 builds on gfk_log, graded bitwise against the WRF v4.6.1
    # column oracle by tests/test_dudhia_sw_wrf461_parity.py.  A new
    # module, so no existing unit moves.
    "dudhia_sw": ("glibc_flt32.cuh",),
    # Milbrandt-Yau (mp_physics = 9), graded bitwise against the WRF v4.6.1
    # gfortran column oracle (tools/milbrandt2_wrf461_oracle,
    # tests/test_milbrandt2_wrf461_exact_gpu.py): every EXP, LOG, LOG10 and
    # REAL**REAL in module_mp_milbrandt2mom.F is WOOF's own gfk_exp/gfk_log/
    # gfk_log10/gfk_pow, not CUDA's.  The radar operator's Z block is the
    # scheme's own and takes the same log10.
    "milbrandt2": ("glibc_flt32.cuh", "log10_flt32.cuh"),
    "milbrandt2_zet": ("glibc_flt32.cuh", "log10_flt32.cuh"),
    "rrtmg_aer1": (),
    # The GFS surface layer (sf_sfclay_physics=3, WRF v4.6.1
    # module_sf_gfs.F) computes in binary64 like the kind_phys column it
    # transcribes: EXP, LOG and every REAL power (PROGTM, FPVSX) are the
    # binary64 routines graded bitwise against its gfortran oracle
    # (tools/sfgfs_wrf461_oracle).  A new module, so no existing unit moves.
    "sf_gfs": ("glibc_flt64.cuh",),
    "real_init": ("real_init_common.cuh",),
    # The GFS nonlocal PBL (bl_pbl_physics=3): WOOF's own binary32 powf and
    # binary64 pow (the two real powers in BL_GFS), then the constants
    # generated from the pinned WRF source (tools/gfs_pbl_wrf461_oracle/
    # gen_constants.py).  A new module, so no existing unit moves.
    "gfs_pbl": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                "../../data/gfs_pbl/gfs_pbl_constants.cuh"),
    # REAL's float64 thermodynamics use the CPU portable library's bits.
    "real_init_math": ("real_init_common.cuh", "portable_libm64.cuh"),
    # Kain-Fritsch (cu_physics=1): EXP, ALOG and REAL**REAL in
    # module_cu_kfeta.F are glibc's expf/logf/powf in its WRF 4.6.1 column
    # oracle (tools/kf_wrf461_oracle), graded at 0 ULP by
    # tests/test_kf_wrf461_oracle.py.
    "kf": ("glibc_flt32.cuh", "kf_closed_heat.cuh"),
    # Deng shallow cumulus (shcu_physics=5): EXP, ALOG and REAL**REAL of
    # module_shcu_deng.F are the float32 libm words its WRF v4.7.1 oracle
    # links (tools/shcu_deng_wrf471_oracle/libm_shim.cpp).  A new module.
    "shcu_deng": ("glibc_flt32.cuh",),
    "mrf": ("glibc_flt32.cuh",),
    # SBU-YLin (mp_physics=13), graded bitwise against its gfortran WRF
    # v4.6.1 column oracle (tools/sbu_ylin_wrf461_oracle): every EXP and
    # REAL**REAL in module_mp_sbu_ylin.F is a float32 libm call there, so the
    # column calls WOOF's own gfk_exp/gfk_pow words.  A new module.
    "sbu_ylin": ("glibc_flt32.cuh",),
    "sbu_ylin_edge": ("glibc_flt32.cuh",),
    # ISHMAEL uses WOOF math and pinned compile-time constants.
    "ishmael": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh", "glibc_flt64.cuh",
                "flt32_log10_tanh.cuh", "ishmael_folded.cuh"),
    # WRF cu_physics = 95 (module_cu_osas.F) computes in binary64
    # (kind_phys): WOOF's own binary64 exp/log/pow and the rounding-pinned
    # R8 vocabulary, graded word for word against its gfortran WRF oracle
    # (tools/osas_wrf461_oracle).  A new module, so no existing unit moves.
    "cu_osas": ("glibc_flt64.cuh", "column_r8.cuh", "cu_osas_table_seeds.cuh"),
    # SSiB land surface (sf_surface_physics=8), graded bitwise against the
    # gfortran WRF v4.6.1 column oracle: EXP/ALOG/REAL**REAL are the float32
    # words, and the handful of DOUBLE PRECISION literals module_sf_ssib.F
    # mixes in (COMPACT, GETMET, SDSOL) make binary64 exp and pow calls.
    "ssib": ("glibc_flt32.cuh", "glibc_flt64.cuh"),
    "chem_fire": ("glibc_flt32.cuh",),
    # The slab land surface (sf_surface_physics=1): SLAB1D's EXP and
    # REAL**ROVCP are WOOF's own gfk_exp/gfk_pow words, graded word for
    # word against the gfortran -O0 module (tools/slab_wrf461_oracle).  A
    # new module, so no existing unit moves.
    "slab": ("glibc_flt32.cuh",),
    # NTU native WRF 4.7.1 arithmetic; strict first-call replay is qualified.
    "ntu": ("glibc_flt32.cuh", "glibc_flt64.cuh", "glibc_trig_flt32.cuh"),
    "chem_plumerise": ("glibc_flt32.cuh",),
    "wsm3": ("glibc_flt32.cuh",),
    # The km_opt=2/3 path (tke_km, calc_l_scale, tke_dissip, calculate_N2 and
    # phy_prep's p8w/t8w) takes REAL**REAL, EXP and LOG as gfk_pow/gfk_exp/
    # gfk_log, graded bitwise by tools/tke_km2_wrf461_oracle against the WRF
    # v4.6.1 Fortran.  CUDA's powf/expf/logf flipped calculate_N2's saturated
    # predicate there and moved the TKE coefficients by up to 34,746 ULP.
    "smag2d": ("glibc_flt32.cuh",),
    # use_theta_m = 1's diff_opt = 2 surface heat flux (vertical_diffusion_2
    # hflux, module_diffusion_em.F:4294-4318) composes smag2d.cu's own grid
    # helpers ahead of its two entry points; a new module, so the smag2d
    # unit and its launches keep their bytes.
    "smag2d_theta_m": ("glibc_flt32.cuh", "smag2d.cu"),
    # wrf_smag_hd_u / wrf_smag_hd_v with each horizontal stress coefficient
    # stored once (smag2d_uv_faces.cu); composes smag2d.cu the same way.
    "smag2d_uv_faces": ("glibc_flt32.cuh", "smag2d.cu"),
    # wrf_tke_rhs with each defor13 / defor23 face stored once
    # (smag2d_tke_faces.cu); composes smag2d.cu the same way.
    "smag2d_tke_faces": ("glibc_flt32.cuh", "smag2d.cu"),
    # wrf_smag_vd_s for several scalar rows per launch, the row-independent
    # metrics formed once (smag2d_vd_s_multi.cu); composes smag2d.cu the
    # same way.
    "smag2d_vd_s_multi": ("glibc_flt32.cuh", "smag2d.cu"),
    # The opt-in obstacle diffusion closure (obstacle_diffusion_opt = 1,
    # woof's own): the scalar flux zeroing and wrf_smag_vd_s with closed
    # w faces (obstacle_diffusion.cu); composes smag2d.cu the same way.
    "obstacle_diffusion": ("glibc_flt32.cuh", "smag2d.cu"),
    "myjsfc": ("glibc_flt32.cuh", "flt32_expf_fma.cuh"),
    "mynn_surface": ("mynn_libm.cuh", "surface_subnormal.cuh"),
    "sfclay": ("glibc_flt32.cuh", "sfclay_classic.cuh"),
    "sfclay_dx2d": ("glibc_flt32.cuh", "sfclay_classic.cuh", "sfclay_dx2d.cuh", "sfclay.cu"),
    # WRF v4.8.0 kim_tofd: sfclay.cu with GPUWM_SFCLAY_TOFD (and the dx plane).
    "sfclay_tofd": ("glibc_flt32.cuh", "sfclay_classic.cuh", "sfclay_tofd.cuh", "sfclay.cu"),
    # WSM6 (mp_physics = 6), graded word for word against its gfortran
    # column oracle by tests/test_wsm6_wrf461_column_exact.py: EXP, LOG and
    # REAL**REAL of mp_wsm6.F90 and mp_wsm6_effectRad.F90 are WOOF's own
    # float32 words (gfk_exp/gfk_log/gfk_pow), and refl10cm_wsm6's binary64
    # EXP, LOG and ** are WOOF's own binary64 words (glibc_flt64.cuh).
    "wsm6": ("glibc_flt32.cuh", "glibc_flt64.cuh"),
    # WDM6 (mp_physics=16): WOOF's own float32 exp/log/pow (gfk_exp,
    # gfk_log, gfk_pow), graded word for word against WRF v4.6.1's
    # module_mp_wdm6.F by the column oracle tools/wdm6_wrf461_oracle
    # (tests/test_wdm6_wrf461_oracle.py).
    "wdm6": ("glibc_flt32.cuh",),
    "wdm5": ("glibc_flt32.cuh", "wdm_shared.cuh", "wdm_common.cuh", "wdm_family_refl.cuh"),
    "wdm7": ("glibc_flt32.cuh", "wdm_shared.cuh"),
    "wdm7_refl": ("glibc_flt32.cuh", "glibc_flt64.cuh"),
    # WDM6's 10 cm reflectivity (refl10cm_wdm6 with the radar module's
    # melting-particle routines): WOOF's own float32 exp/pow and binary64
    # exp/log/pow (g64_exp, g64_log, g64_pow), graded against the same
    # oracle.
    "wdm6_refl": ("glibc_flt32.cuh", "glibc_flt64.cuh"),
    'nsas': ('glibc_flt32.cuh', 'nsas_constants.cuh'),
    # WSM5 (mp_physics = 4), graded word for word against the WRF v4.6.1
    # build trees' own objects by tests/test_wsm5.py: EXP, LOG and
    # REAL**REAL of module_mp_wsm5.F are WOOF's own float32 words (gfk_exp/
    # gfk_log/gfk_pow), and refl10cm_wsm5's binary64 EXP, LOG and ** are
    # WOOF's own binary64 words (glibc_flt64.cuh).  A new module.
    "wsm5": ("glibc_flt32.cuh", "glibc_flt64.cuh"),
    # WSM6R (mp_physics = 106), graded word for word against its gfortran
    # column oracle by tests/test_wsm6r_wrf461_column_exact.py: EXP, LOG and
    # REAL**REAL of module_mp_wsm6r.F are WOOF's own float32 words
    # (gfk_exp/gfk_log/gfk_pow), and smoothif's binary64 EXP is WOOF's own
    # binary64 word (glibc_exp).  A new module, so no existing unit moves.
    "wsm6r": ("glibc_flt32.cuh", "glibc_flt64.cuh"),
    # WSM7 (mp_physics = 24), graded word for word against its gfortran
    # column oracle by tests/test_wsm7_wrf461_column_exact.py: EXP, LOG and
    # REAL**REAL of module_mp_wsm7.F are WOOF's own float32 words
    # (gfk_exp/gfk_log/gfk_pow), and refl10cm_wsm7's binary64 EXP, LOG and
    # ** are WOOF's own binary64 words (glibc_flt64.cuh).  A new module, so
    # no existing unit moves; it compiles through woof/core/wsm_family.py.
    "wsm7": ("glibc_flt32.cuh", "glibc_flt64.cuh"),
    # The exact chain's units (intake 2.9.1).  physics_exner is the strict
    # moist_physics_prep_em Exner; thompson_classic and thompson_fork are the
    # strict mp=8 and mp=28 wrf_39_noaa transcriptions; rrtmgp_gas and the
    # nssl2 units take these headers only in a strict process.
    "physics_exner": ("glibc_flt32.cuh",),
    # The opt-in obstacle heat exchange (obstacle_heat_opt = 1, woof's own):
    # BEP+BEM's flux_wall/flux_flat with glibc's powf/logf words and the
    # strict Exner's gfk_pow, in every build.  A new module.
    "obstacle_heat": ("glibc_flt32.cuh",),
    # The opt-in facet energy balance (obstacle_heat_opt = 2, woof's own):
    # the facets' Louis wall function and slab conduction
    # (obstacle_facets.cu); composes obstacle_heat.cu for BEP+BEM's
    # flux_flat, which keeps its bytes.
    "obstacle_facets": ("glibc_flt32.cuh", "obstacle_heat.cu"),
    "topo_radiation": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh",
                       "atan_scalar_flt32.cuh"),
    "thompson_classic": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh",
                         "glibc_flt32_fma.cuh", "glibc_flt64.cuh",
                         "thompson_classic_constants.cuh"),
    "morrison": ("glibc_flt32.cuh", "glibc_flt32_extra.cuh", "glibc_flt64.cuh",
                 "glibc_trig_flt32.cuh", "morrison_constants.cuh"),
    "gsd_initial_reflectivity": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                                 "thompson_fork_constants.cuh", "thompson_fork.cu"),
    "thompson_fork": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                      "thompson_fork_constants.cuh"),
    "nssl2_nucond": ("glibc_flt32.cuh", "nssl2_wrf_math.cuh"),
    "nssl2": ("glibc_flt32.cuh", "nssl2_wrf_math.cuh"),
    "nssl2_fused_gs": ("glibc_flt32.cuh", "nssl2_wrf_math.cuh"),
    "nssl2_driver_support": ("glibc_flt32.cuh", "nssl2_wrf_math.cuh"),
    "nssl2_diagnostics": ("glibc_flt32.cuh", "nssl2_wrf_math.cuh"),
    "nssl2_shape_nucond": ("glibc_flt32.cuh", "nssl2_wrf_math.cuh"),
    "nssl2_shape_gs": ("glibc_flt32.cuh", "nssl2_wrf_math.cuh"),
    "nssl2_shape_driver": ("glibc_flt32.cuh", "nssl2_wrf_math.cuh"),
    "nssl2_shape_diagnostics": ("glibc_flt32.cuh", "nssl2_wrf_math.cuh"),

    "rrtmgp_gas": ("rrtmgp_libm.cuh", "rrtmgp_planck_common.cuh"),
    # WRF-Solar icloud = 3 (cal_cldfra3), the fork's WRF v4.7.1
    # transcription the MPAS lane and FARMS (farms_wrf471) use; upstream's
    # "cldfra3" unit is the WRF engine's: glibc 2.43's log10f and powf.
    "cldfra3_wrf471": ("glibc_flt32.cuh", "corem_log10f.cuh"),
    # WRF-Solar diagnostics (module_diag_solar.F): glibc 2.43's acosf.
    "solar_diag": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    # km_opt = 5, SMS-3DTKE (module_diffusion_em.F): REAL**REAL and EXP are
    # glibc's powf/expf (gfk_pow/gfk_exp), TANH glibc 2.43's correctly
    # rounded tanhf (sfire_tanhf), graded word for word against WRF
    # v4.7.1 by tests/test_sms3dtke_wrf471_parity.py.  A new module.
    "sms3dtke": ("glibc_flt32.cuh", "sfire_libm.cuh"),
    # WRF-Solar EPS (multi_perturb): the scheme hooks (FADD/FMUL/FDIV/FSUB)
    # and module_stoch's pattern arithmetic (expf, logf, cosf, sinf).
    "wrfsolar_eps": ("glibc_flt32.cuh", "glibc_trig_flt32.cuh"),
    # Goddard GCE (mp_physics=97): every REAL power and EXP in
    # module_mp_gsfcgce.F is WOOF's own float32 gfk_pow/gfk_exp, graded
    # bitwise against the WRF 4.6.1 column oracle
    # (tools/gsfcgce_wrf461_oracle).  A new module, so no existing unit moves.
    "gsfcgce": ("glibc_flt32.cuh",),
    # Its REFL_10CM reuses refl.cu's Blahak melting-particle machinery as
    # written instead of a third copy; refl.cu itself is not edited.
    "gsfcgce_refl": ("refl.cu",),
    "eeps": ("glibc_flt32.cuh",),
    # Goddard 4-ice (mp_physics=7), graded word for word against the scheme
    # strict object WRF's build produced: EXP/REAL**REAL use pinned host
    # libm; ALOG10 follows the referee's glibc generation. Production uses
    # CUDA float math; gammagce retains the pinned binary64 log.
    "gsfcgce4ice": ("glibc_flt32.cuh", "glibc_flt64.cuh", "gsfcgce4ice_log10.cuh"),
    "gsfcgce4ice_aux": ("glibc_flt32.cuh", "glibc_flt64.cuh", "gsfcgce4ice_log10.cuh",
                        "gsfcgce4ice.cu", "radar_backscatter_common.cuh"),


    # CAM5.1 Morrison-Gettelman (mp_physics=11) computes in binary64 like
    # the CAM code it transcribes, so it reuses the UW PBL's binary64
    # vocabulary unchanged: WOOF's float64 exp/log/pow/cos/acos, the
    # rounding-pinned R8 type with its column workspace, and wv_saturation's
    # estblf; then the scheme's own words, support functions, aerosol
    # activation and MG1 microphysics.  A new module, so no unit moves.
    "cammgmp": ("glibc_flt32.cuh", "glibc_flt64.cuh",
                "uwpbl_common.cuh", "uwpbl_wvsat.cuh", "cam5_error_function.cuh",
                "cammgmp_words.cuh", "cammgmp_support.cuh",
                "cammgmp_aero.cuh", "cammgmp_micro.cuh"),
    "mskf": ("glibc_flt32.cuh", "glibc_flt64.cuh", "mskf_aerosol.cuh", "kf_closed_heat.cuh"),
    "mskf_aerosol_replay": ("glibc_flt32.cuh", "glibc_flt64.cuh", "mskf_aerosol.cuh"),
}

# Content-addressed scalar coefficient headers in the packaged table tree.
# Kept outside CUDA units so each numerical setup carries its own asset pin.
_TABLE_HEADERS = {
    "mrf": ("mrf/constants.cuh", 1439, "c15be2603047c7eb2c9831afc3cd5b1b83e7bd5e5cb212823bb6cee3e72ddd1e"),
}


def _table_header_text(name: str, *, data_root=None) -> str:
    """Read the pinned table bytes once before assembling a CUDA module."""
    row = _TABLE_HEADERS.get(name)
    if row is None:
        return ""
    from woof.data_assets import package_data_root
    from woof.core.thompson_contract import TableAsset, read_validated_table_asset

    relative, size, digest = row
    path = Path(relative)
    root = package_data_root() if data_root is None else Path(data_root)
    asset = TableAsset(path.name, size, digest)
    try:
        return read_validated_table_asset(root / path.parent, asset).decode("utf-8")
    except (FileNotFoundError, ValueError) as error:
        raise type(error)(
            f"{name} coefficient table is unavailable or changed; using other "
            f"bytes would change the kernel's numerical setup: {error}") from error


#: Read-only view for tests and freeze receipts.
EXTRA_HEADERS = MappingProxyType(_EXTRA_HEADERS)


def _preamble(kernel_dir: Path = _KDIR) -> str:
    lines = [f"#define {k} {float(v)!r}f" for k, v in CUDA_DEFINES.items()]
    lines.append((Path(kernel_dir) / "common.cuh").read_text(encoding=_ENCODING))
    return "\n".join(lines) + "\n"


def _sas_strict_numerics() -> bool:
    from woof.numerics import mode
    from woof.wrf_exact import ENABLED
    return ENABLED or mode() == "strict"


def _flg_fast_math_aliases(*, rounded_operators: bool = False) -> str:
    """Fast float intrinsics; the column solve retains rounded operators."""
    elementary = ("\n#define gfk_exp expf\n#define gfk_log logf\n#define gfk_pow powf\n#define gfk_sqrt sqrtf\n"
                  "#define glibc_sinf sinf\n#define glibc_cosf cosf\n")
    if rounded_operators:
        return elementary
    return (elementary + "#define __fadd_rn(a,b) ((a)+(b))\n#define __fsub_rn(a,b) ((a)-(b))\n"
                         "#define __fmul_rn(a,b) ((a)*(b))\n#define __fdiv_rn(a,b) ((a)/(b))\n")


def _flg_column_noinline(text: str) -> str:
    return text.replace("__device__ void flg", "__device__ __noinline__ void flg")


def _sfs_smag_geometry_source(text: str) -> str:
    """The SFS diagnostic's exact, shared geometry-only header composition."""
    start = text.index("struct WrfSmagGrid {")
    end = text.index('extern "C" __global__', start)
    shear = text.index("real wrf_w_xavg(")
    shear = text.rfind("__device__", 0, shear)
    shear_end = text.index("real wrf_tau13(", shear)
    shear_end = text.rfind("__device__", 0, shear_end)
    return "typedef size_t SmagIndex;\n" + text[start:end] + text[shear:shear_end]


_CAPTURED_FAST_LIBM: ContextVar[bool | None] = ContextVar(
    "gpuwm_kernels_captured_fast_libm", default=None
)


#: Units that keep the ordinary float32 math on Metal, whoever asks for the fast one, and what the fast one does there.
_METAL_ORDINARY_LIBM = {
    "noah": "Metal's compiler loses Noah's liquid soil water in the fast form",
    "gd": "Grell-Devenyi's heating moved by 2 % of its largest value in the fast form",
}


def _is_fast_libm_eligible(name: str) -> bool:
    """Whether the unit ``name`` has a fast-libm form that this backend builds right.

    THE BREAKAGE THIS PREVENTS (1.2.13): with all of Noah's fast math in the unit the
    Metal compiler drops the liquid soil water (SH2O) of layers 2 to 4: it came out empty on warm land in the first step, and
    the latent heat with it.  Leaving out any one part (exp, log, pow or the 32-bit sums) gave the right water, so it is
    the compiler and not the arithmetic; the ordinary form is the one Metal runs had before.  Grell-Devenyi moved nine times
    as far as a last-digit change of its input moves it; its cause is not found."""
    from woof.core import regional_speed
    if name in _METAL_ORDINARY_LIBM:
        if regional_speed.on_metal():
            regional_speed.note_slow_path(regional_speed.FAST_LIBM_ENV, _METAL_ORDINARY_LIBM[name])
            return False
    return (
        name in regional_speed.ALL_KERNEL_FAST_LIBM_MODULES
        or name in regional_speed.LES_FAST_LIBM_MODULES
        or name.startswith("noahmp_")
    )


def _resolve_fast_libm(name: str, fast_libm: bool | None = None) -> bool:
    """Resolve fast_libm deterministically once; validate strict refusal before exact short-circuits.

    An explicit or captured ``True`` is refused in a WRF-exact process, as the
    environment switch is: explicit ``module_source(name, fast_libm=True)``
    otherwise composed fast source under GPUWM_WRF_EXACT=1.
    """
    from woof.core import regional_speed
    if fast_libm is not None:
        use = bool(fast_libm) and _is_fast_libm_eligible(name)
        if use:
            regional_speed.refuse_under_wrf_exact(f"fast_libm=True for {name!r}")
        return use
    captured = _CAPTURED_FAST_LIBM.get()
    if captured is not None:
        use = bool(captured) and _is_fast_libm_eligible(name)
        if use:
            regional_speed.refuse_under_wrf_exact(f"fast_libm=True for {name!r}")
        return use
    if name in regional_speed.LES_FAST_LIBM_MODULES:
        # Their own switch: WOOF_REGIONAL_FAST_LIBM / GPUWM_FWD_SPEED leave
        # the large-eddy closure as 3.0.9 compiled it.
        return regional_speed.les_fast_libm_enabled()
    # Always validate requested regional switches (no-op & zero numerics.mode()
    # touch when unset/0; raises ValueError if requested under strict/WRF_EXACT).
    if not regional_speed.fast_libm_enabled():
        return False
    return _is_fast_libm_eligible(name)


def _manifest_module_key(base_key: str, name: str, fast_libm: bool | None = None) -> str:
    if _resolve_fast_libm(name, fast_libm):
        base_key = f"{base_key}:fwd_speed_libm"
    # A fast run of physics.mode = "exact" compiles these units without their repairs: another text, another key.
    if name in _REPAIRED_UNITS and _exact_physics_text():
        return f"{base_key}:exact_physics"
    return base_key


def _exact_physics_text() -> bool:
    from woof.correct_mode import matched_text
    from woof.numerics import strict_promised
    return matched_text() and not strict_promised()


def _extra_header_text(name: str, kernel_dir: Path = _KDIR, *, fast_libm: bool | None = None) -> str:
    """Return the allow-listed headers for ``name``, or ``''`` for any other.

    The empty-string return for an unlisted module is the whole point: it
    makes the assembled source byte-identical to the pre-hook string.
    """
    headers = _EXTRA_HEADERS.get(name, ())
    from woof.wrf_exact import ENABLED, DIAGNOSTICS_ENABLED, DIFFUSION_ENABLED
    if name in ("level_diagnostics", "nwp_windows", "afwa_diagnostics") and not ENABLED:
        headers = ()
    if name == "nwp_hail" and not ENABLED:
        headers = ("nwp_hail_bins.cuh",)
    # A default process composes these units from their *_default sources
    # (see _DEFAULT_SOURCE_MODULES), the 2.9.1 default arithmetic; the exact
    # chain's strict sources and headers are a GPUWM_WRF_EXACT=1 process's.
    if not ENABLED and name in ("rrtmgp_gas", "rrtmgp_rte", "rrtmgp_cloud"):
        headers = {'rrtmgp_gas': (), 'rrtmgp_rte': ('rrtmgp_planck_common_default.cuh', 'rrtmgp_planck_staged_default.cuh'), 'rrtmgp_cloud': ()}[name]
    if name == "sas" and not _sas_strict_numerics():
        headers = ("sas_fast.cuh",)
    if not ENABLED and name == "gf":
        headers = ('glibc_flt32.cuh',)
    if not ENABLED and name in ('nssl2_nucond', 'nssl2', 'nssl2_fused_gs', 'nssl2_driver_support', 'nssl2_diagnostics'):
        headers = ()
    if DIAGNOSTICS_ENABLED and name == "diagnostics":
        headers += ("glibc_flt32.cuh",)
    if ENABLED and name == "tslist":
        headers += ("glibc_flt32.cuh",)
    parts = []
    if ENABLED and name in ("cldfra3", "farms"):
        from woof.wrf_exact import referee_glibc
        if referee_glibc() < (2, 41):
            # The strict GNU 13/Ubuntu 24.04 referee uses the older
            # binary32 LOG10, which differs from correctly rounded
            # CORE-MATH. Keep ordinary forecasts' source unchanged.
            headers = tuple("log10_flt32.cuh" if h == "wrf471_log10f.cuh"
                            else h for h in headers)
            parts.append("#define wrf471_log10f gfk_log10\n")
    if "gfdleta_support.cuh" in headers:
        from woof.wrf_exact import referee_glibc
        # The checked synthetic fixtures use 2.39; the real-input proof
        # uses 2.43. Keep their measured LOG10 bindings distinct.
        parts.append(f"#define GPUWM_GFDLETA_GLIBC243 {int(referee_glibc() >= (2, 43))}\n")
    use_fast_libm = _resolve_fast_libm(name, fast_libm)
    for header in headers:
        path = Path(kernel_dir) / header
        if header.startswith("../../data/"):
            from woof.table_assets import read_table_header
            parts.append(read_table_header(path))
        else:
            header_text = path.read_text(encoding=_ENCODING)
            if header == "thompson_aerosol_common.cuh":
                from woof.core import micro_w30, thompson_closed
                if micro_w30.enabled() or thompson_closed.enabled():
                    header_text = thompson_closed.patched(header, header_text)
            if use_fast_libm and header == "noahmp_leaves.cu":
                from woof.core import regional_speed
                header_text = regional_speed.rewrite_noahmp_fast_libm(header_text)
            if use_fast_libm and header in ("sfclay.cu", "sfclay_classic.cuh"):
                from woof.core import regional_speed
                header_text = regional_speed.rewrite_sfclay_rescue_fast_libm(header_text)
            if name == "sfs_output" and header == "smag2d.cu":
                # Reuse the production geometry verbatim without compiling
                # every diffusion entry point for a diagnostic-only module.
                # The complete header still binds the retained-image key.
                header_text = _sfs_smag_geometry_source(header_text)
            if not ENABLED and name == "flg_column" and header == "flg_workspace_generated.cuh":
                # The IR instability belongs to the stream solve. Keep
                # its rounded operators, while allowing ordinary fast
                # algebra in gas/cloud optics and column bookkeeping.
                stream = "// Generated from pristine WRF FLG stream solver statements."
                cloud = "// Generated from WRF module_ra_flg.F SHA256"
                if header_text.count(stream) != 1 or header_text.count(cloud) != 1:
                    raise ValueError("FLG stream rounding boundary changed")
                rounded = "\n#undef __fadd_rn\n#undef __fsub_rn\n#undef __fmul_rn\n#undef __fdiv_rn\n"
                header_text = ( _flg_fast_math_aliases() + header_text.replace(
                    stream, rounded + stream, 1).replace(
                    cloud, _flg_fast_math_aliases() + cloud, 1))
            parts.append(header_text)
        if not ENABLED and name == "flg_driver" and header == headers[-1]:
            # Packing retains its ordinary arithmetic.
            parts.append(_flg_fast_math_aliases())
        if not ENABLED and name == "flg_column" and header == "glibc_flt32.cuh":
            # Insert before the generated functions, not after their bodies.
            # Fast float elementary functions are safe with the stream
            # solver's separately rounded operators. Removing those
            # roundings destabilizes the real 49-level clear-sky IR solve.
            parts.append(_flg_fast_math_aliases(rounded_operators=True))
        if use_fast_libm:
            from woof.core import regional_speed
            fast_defs = regional_speed.fast_libm_defines_for_header(name, header)
            if fast_defs:
                parts.append(fast_defs)
    text = "".join(parts)
    if name == "flg_column":
        # Keep the complete column call tree from being inlined into each
        # stream arm. This affects only this unit and retains arithmetic.
        text = _flg_column_noinline(text)
    if name == "sas" and _sas_strict_numerics():
        from woof.wrf_exact import referee_correctly_rounded_trig
        if referee_correctly_rounded_trig():
            text += "\n#undef wrf_atan_f32\n#define wrf_atan_f32 glibc_atanf\n"
    if ENABLED and name == "cu_osas":
        text = "#define GPUWM_COLUMN_R8_STRICT 1\n" + text
    if name in _FAST_FIX_HEADER_DEFINES:
        from woof.physics_repairs import repairs_on
        if repairs_on():
            text = "".join(f"#define {macro} 1\n" for macro in _FAST_FIX_HEADER_DEFINES[name]) + text
    if not ENABLED and name == "wind_fitch_480":
        text += "#define GPUWM_WIND480_FAST 1\n#define glibc_sinf sinf\n#define glibc_cosf cosf\n#define glibc_asinf asinf\n"
    if not ENABLED and name in ("wind_mav", "wind_legacy"):
        text += "#define GPUWM_WIND_FAST 1\n#define glibc_sinf sinf\n#define glibc_cosf cosf\n#define glibc_asinf asinf\n#define glibc_acosf acosf\n#define gfk_exp expf\n#define plm_exp exp\n#define uw_acos acos\n"
    if name == "kfcup" and not _sas_strict_numerics():
        # Default forecasts use REAL32 CUDA arithmetic, including constant
        # divisor folding and contraction. Strict native replay, under
        # GPUWM_WRF_EXACT=1 or GPUWM_NUMERICS=strict, keeps the explicitly
        # rounded operators and software elementary functions its column
        # oracle grades word for word.
        text += ("#define gfk_exp expf\n#define gfk_log logf\n#define gfk_pow powf\n"
                 "#define __fadd_rn(a,b) ((a)+(b))\n#define __fsub_rn(a,b) ((a)-(b))\n"
                 "#define __fmul_rn(a,b) ((a)*(b))\n#define __fdiv_rn(a,b) ((a)/(b))\n")
    if not ENABLED and name == "smag2d":
        text = _smag2d_default_gfk_exp(text)
    if not ENABLED and name in ("ssib", "nssl2", "nssl2_shape_nucond", "nssl2_shape_gs", "nssl2_shape_driver", "nssl2_shape_diagnostics"):
        text += "#define gfk_pow powf\n#define gfk_exp expf\n#define gfk_log logf\n"
    # The NSSL shape units keep their __fdiv_rn spellings in every mode, as
    # nssl2.cu does: a fast alias to "/" let NVRTC turn constant divisors
    # into inexact reciprocal multiplies on compute_120 (A146).
    if name == "temf_sfclay":
        from woof.core.temf_constants import (cuda_table, table_sha256,
                                               TEMF_CONSTANTS_SHA256)
        if table_sha256() != TEMF_CONSTANTS_SHA256:
            raise ValueError("TEMF constant table hash mismatch")
        text += cuda_table()
    if name == "gfs_sas":
        from woof.numerics import is_strict
        text = f"#define SAS_STRICT {int(is_strict())}\n" + text
    if name in ("gsfcgce4ice", "gsfcgce4ice_aux"):
        from woof.wrf_exact import referee_glibc
        if referee_glibc() >= (2, 41):
            text = "#define GPUWM_G4_CORE_LOG10 1\n" + text
    if name == "keps":
        from woof.table_assets import kernel_parameter_source
        # Explicit kernel trees own their parameter sources as well.
        data_root = (None if Path(kernel_dir).resolve() == _KDIR.resolve()
                     else Path(kernel_dir).resolve().parents[1] / "data")
        text += kernel_parameter_source(name, data_root=data_root)
    data_root = (None if Path(kernel_dir).resolve() == _KDIR.resolve()
                 else Path(kernel_dir).resolve().parents[1] / "data")
    if ENABLED and name == "tslist":
        text += "#define TSLIST_LOG gfk_log\n#define TSLIST_EXP gfk_exp\n"
    from woof.core.pass_bound import bounded
    return bounded(text) + _table_header_text(name, data_root=data_root)


#: The exact chain FMA-fused glibc_flt32.cuh's gfk_exp (its comment block
#: starts with the first line below and the fused body ends with the second).
_GFK_EXP_FMA_FIRST = "    // The reference expf on an x86-64 host with FMA is the FMA build of this\n"
_GFK_EXP_FMA_LAST = "    return gfk_d2f_rn(DMUL(y, s));\n"
#: 2.9.1's separately rounded gfk_exp body, which smag2d's default
#: composition keeps.
_GFK_EXP_291 = (
    "    double xd = (double)x;\n"
    "    double z = DMUL(0x1.71547652b82fep+0 * 32.0, xd);\n"
    "    return gfk_d2f_rn(gfk_exp2_core(\n"
    "        z, GFK_EXP2F_SHIFT,\n"
    "        GFK_EXP2F_P0 / 32.0 / 32.0 / 32.0,\n"
    "        GFK_EXP2F_P1 / 32.0 / 32.0,\n"
    "        GFK_EXP2F_P2 / 32.0, 0ULL));\n")


def _smag2d_default_gfk_exp(text: str) -> str:
    """smag2d's default headers with 2.9.1's gfk_exp body, byte for byte.

    THE BREAKAGE THIS PREVENTS (2.9.1 integration): the exact chain
    FMA-fused gfk_exp in glibc_flt32.cuh, which moved smag2d's composed
    source; the GPU-measured assembled coordinate and driver proofs
    (tests/assembled_legacy_proofs.py) seal that source by hash on a card
    class the fleet no longer has.  A default process composes smag2d with
    the 2.9.1 body (the proofs' bytes); a strict process takes the chain's.
    The rewrite refuses rather than guess if the header no longer carries
    exactly one FMA block.
    """
    if text.count(_GFK_EXP_FMA_FIRST) != 1 or text.count(_GFK_EXP_FMA_LAST) != 1:
        raise RuntimeError("glibc_flt32.cuh no longer carries exactly one fused gfk_exp "
                           "block; smag2d's default composition cannot keep its sealed bytes")
    start = text.index(_GFK_EXP_FMA_FIRST)
    end = text.index(_GFK_EXP_FMA_LAST, start) + len(_GFK_EXP_FMA_LAST)
    return text[:start] + _GFK_EXP_291 + text[end:]


#: Units whose strict (GPUWM_WRF_EXACT=1) source is ``<name>.cu`` and whose
#: default source is ``<name>_default.cu``: the exact chain rewrote these for
#: WRF's scalar arithmetic, and a default process keeps the 2.9.1 unit (for
#: ysu, the default wrf_461 generation's retained kernel).
_DEFAULT_SOURCE_MODULES = frozenset({
    "rrtmgp_gas", "rrtmgp_rte", "ysu", "nssl2_nucond",
    "nssl2_fused_gs", "nssl2_driver_support", "nssl2_diagnostics"})


#: Microphysics units whose fast form corrects a fault of the WRF scheme it was transcribed from, each behind
#: a macro.  Strict numerics leaves the macro undefined and compiles WRF's statement.
#: morrison, morrison_aero, ishmael: water falls with the dry-air density its mixing ratios are per kg of (P3 the
#: same, in core/p3_device.py).
#: wdm6, wdm7: the background of 1e8 nuclei is owed to nuclei and droplets together, not to nuclei alone each step.
#: wdm5, wdm7: rain falls in steps its speed allows, melting is not divided by their number, and hail takes no more
#: cloud water than there is.
#: wdm5, wdm6, wdm7: the bound on drop size holds however few the drops, and the echo is of the scheme's own drops.
#: wsm5, wsm6, wsm7, wdm5, wdm6, wdm7 (and udm, in its generated header): a trace of cloud ice in dry air sublimates like any other ice, instead of
#: taking the whole deficit as if it grew and keeping the snow beside it from sublimating.
#: wdm5, wdm7: rain with a mass and no drops does not evaporate (as wdm6 and WRF's own UDM already have it), so no ice
#: grows on vapour it never gave.
#: sbu_ylin: a trace of snow in air above ice saturation no longer takes the whole excess of vapour in one step.
#: wdm5, wdm6, wdm7: a drop made from cloud is large enough to stay rain in the step that made it, and goes back to cloud only
#: in air dry enough to have shrunk it.
#: wsm6, wdm5, wdm6, wdm7: the two layers under the model top keep their water when something falls in the column
#: (wsm3, wsm5 and wsm7 do already).
#: wdm5, wdm7: what reaches the ground is the part of the lowest layer that has passed it, by the profile the rest of that
#: layer is kept with (the others have a RunConfig key for it, finding WB5).
#: milbrandt2: what falls out of a layer is what the next one, or the ground, receives.
#: udm: keeps its few binary64 words on a default run (woof.fp32.OWN_WIDTHS): the normaliser of its cloud drops,
#: nu!/lambda^(nu+1), and the square of its inverse leave the range of binary32, and with them went its warm rain.  It uses the dry-air
#: density it is given and does not take the vapour off again, and rain gets no more of the cloud that hail sheds than there is.
#: Snow, graupel and hail that melt under the cloud base cool the air there.
#: nssl2_fused_gs: the three WRF statements the exact unit already corrects, corrected in the default unit too; and what may
#: leave rain, snow and hail in a step counts what arrives in it, with every other sum told of it; snow, graupel and hail
#: shed no more cloud water than they are given.
#: nssl2_driver_support: cloud ice and cloud drops that settle on the ground are booked there, with snow and with rain.
#: nssl2_nucond: cloud that condenses in air that does not rise keeps its drops; WRF gave it none, so its water went back to
#: vapour and its heat stayed in the air.
#: fer_hires, etanew: ice that evaporates while it melts takes the heat of its melting as well as of its evaporation.
#: gsfcgce4ice: graupel that rain collects above 0 C melts at the air's expense, as snow does.
#: fast_sbm: the little that a cloud drop adds to a hailstone is worked out as itself; as the difference of two large numbers
#: 32 bit loses it.
#: cammgmp: rain is made from the mass of the air its contents are per kg of, and the freezing of very cold cloud is worked out
#: in an order that stays inside 32-bit range.
#: ishmael: contents are per kg of dry air, rain and ice fall through the air the layer holds at the start of the step, and
#: aggregates get the ice that crystals give and no more; water that ice collects above 0 C freezes with its heat, as it melts
#: with it.
#: rcon, thompson_column (mp_physics 8 with thompson_version = "wrf_44"): a collection takes from rain, ice and snow what it
#: gives to graupel (Thompson's closed limiter, which mp_physics 8, 28 and 38 have in woof.core.thompson_closed), and rain falls
#: through the air the column holds.
#: milbrandt2: melting ice is weighed against the vapour density of the air, as its wet growth is.  WRF's mixing ratio is a
#: fifth too small near the ground and twice too large at 400 hPa.
#: rcon: a cloud of drops too small to collide does not rain.
#: lbc_state: the vertical wind relaxed in a nest's edge is divided by the map factor, as the table it goes to is
#: (the regional adjoint's copy, families/diff_lbc, takes the same macro).
_FAST_FIX_DEFINES = {
    "morrison": ("MORR_DRY_DENSITY",),
    "morrison_aero": ("MORR_DRY_DENSITY",),
    "wdm6": ("WDM_CCN_TOTAL_FLOOR", "WDM_RAIN_HAS_DROPS", "WDM_CLOUD_MAKES_RAIN", "WSM_TRACE_ICE_SUBLIMES", "FALL_FINDS_LID"),
    "wdm5": ("WDM_CLOSED_WATER", "WDM_RAIN_HAS_DROPS", "WDM_CLOUD_MAKES_RAIN", "WDM_ECHO_OF_ITS_DROPS", "WSM_TRACE_ICE_SUBLIMES", "WDM_NO_DROPS_NO_EVAPORATION"),
    "wdm6_refl": ("WDM_ECHO_OF_ITS_DROPS",),
    "wdm7_refl": ("WDM_ECHO_OF_ITS_DROPS",),
    "wdm7": ("WDM_CCN_TOTAL_FLOOR", "WDM_CLOSED_WATER", "WDM_RAIN_HAS_DROPS", "WDM_CLOUD_MAKES_RAIN", "WSM_TRACE_ICE_SUBLIMES",
             "WDM_NO_DROPS_NO_EVAPORATION", "FALL_FINDS_LID", "FALL_GROUND_PROFILE"),
    "milbrandt2": ("MY2_CLOSED_FALL", "MY2_MELTS_BY_VAPOUR_DENSITY"),
    "nssl2_fused_gs": ("NSSL2_GS_CORRECTED", "NSSL2_LIMITS_COUNT_ARRIVALS", "NSSL2_SHED_WHAT_ARRIVES"),
    "nssl2_driver_support": ("NSSL2_GROUND_GETS_ALL",),
    "nssl2_shape_driver": ("NSSL2_GROUND_GETS_ALL",),
    "fast_sbm": ("FSBM_COLLISIONS_KEEP_DIGITS",),
    "nssl2_nucond": ("NSSL2_STILL_AIR_MAKES_DROPS",),
    "nssl2_shape_nucond": ("NSSL2_STILL_AIR_MAKES_DROPS",),
    "nssl2_shape_gs": ("NSSL2_LIMITS_COUNT_ARRIVALS", "NSSL2_SHED_WHAT_ARRIVES"),
    "udm": ("GPUWM_OWN_WIDTHS",),
    "wsm5": ("WSM_TRACE_ICE_SUBLIMES",),
    "wsm6": ("WSM_TRACE_ICE_SUBLIMES", "FALL_FINDS_LID"),
    "wsm7": ("WSM_TRACE_ICE_SUBLIMES",),
    "sbu_ylin": ("SBU_TRACE_SNOW_IS_NO_SINK",),
    "cammgmp": ("CAMMGMP_ONE_AIR_MASS",),
    "fer_hires": ("FERRIER_WET_ICE_HEAT",),
    "etanew": ("FERRIER_WET_ICE_HEAT",),
    "gsfcgce4ice": ("G4_COLLECTED_GRAUPEL_COOLS",),
    "gsfcgce4ice_aux": ("G4_COLLECTED_GRAUPEL_COOLS",),
    "ishmael": ("ISH_DRY_DENSITY", "ISH_FALL_BY_DRY_AIR", "ISH_AGGREGATES_GET_WHAT_IS_GIVEN",
                "ISH_COLLECTED_WATER_FREEZES_WITH_HEAT"),
    "lbc_state": ("LBC_W_OVER_MAP",),
    "thompson_aerosol_warm": ("THOMPSON_AA_COUNTS_ITS_DROPS",),
    "thompson_aerosol_sed": ("THOMPSON_AA_COUNTS_ITS_DROPS",),
    "temf_sfclay": ("TEMF_LAYER_KEEPS_UP",),
    "kf": ("KF_TABLE_GOES_ON",), "kfcup": ("KF_TABLE_GOES_ON",), "mskf": ("KF_TABLE_GOES_ON",),
    "mskf_aerosol_replay": ("KF_TABLE_GOES_ON",),
}
#: The same, where the statement sits in one of the unit's headers.
_FAST_FIX_HEADER_DEFINES = {"udm": ("UDM_DENSITY_AS_GIVEN", "UDM_CLOSED_WATER"), "rcon": ("RCON_CLOSED_WATER", "RCON_FALL_BY_DRY_AIR", "RCON_SMALL_DROPS_WAIT",
                                     "RCON_COUNTS_ITS_DROPS", "RCON_MELTS_BY_VAPOUR_DENSITY", "RCON_CLOUD_FALL_HELD"),
                            "wdm5": ("FALL_FINDS_LID", "FALL_GROUND_PROFILE"),
                            "thompson_column": ("THOMPSON44_CLOSED_WATER", "THOMPSON44_FALL_BY_DRY_AIR",
                                                "THOMPSON44_MELTS_BY_VAPOUR_DENSITY", "THOMPSON44_CLOUD_FALL_HELD")}


#: Every unit whose text loses a repair in ``physics.mode = "exact"``: the two tables', and those whose repair is an
#: exchange of words made in :func:`_unit_text`, :func:`_extra_header_text` or :func:`_strict_words`.
_REPAIRED_UNITS = frozenset({*_FAST_FIX_DEFINES, *_FAST_FIX_HEADER_DEFINES, "deng", "thompson", "thompson_aerosol_cold",
                             "thompson_aerosol_state", "mynn_pbl", "mynn_dmp_sibling", "mynn_surface", "noah",
                             "noah_mosaic", "ruc"})


def fast_fix_text(name: str) -> str:
    """The lines that switch on unit ``name``'s corrections: empty in strict numerics and in ``physics.mode = "exact"``,
    which run WRF's words (woof.physics_repairs.repairs_on)."""
    from woof.physics_repairs import repairs_on
    if name not in _FAST_FIX_DEFINES or not repairs_on():
        return ""
    return "".join(f"#define {macro} 1\n" for macro in _FAST_FIX_DEFINES[name])


def _unit_text(name: str, kernel_dir: Path = _KDIR, *, fast_libm: bool | None = None) -> str:
    """Read a CUDA unit and apply only the active set's registered literals."""
    from woof.physics_params import edit_kernel_source
    from woof.wrf_exact import ENABLED
    use_fast_libm = _resolve_fast_libm(name, fast_libm)
    if name == "mynn_pbl_v61":
        # RunConfig.mynn_fixes_v61: the frozen unit, with its registered
        # literals, plus the marked MYNN-V61 edits (woof/core/mynn_pbl_v61.py).
        from woof.core.mynn_pbl_v61 import mynn_v61_source
        return mynn_v61_source(_unit_text("mynn_pbl", kernel_dir, fast_libm=use_fast_libm))
    source_name = ("mynn_pbl" if name == "mynn_dmp_sibling"
                   else "satmedmf" if name in ("satmedmf_gfsv17", "satmedmf_gfsv17_tempo") else name)
    unit_path = Path(kernel_dir) / f"{source_name}.cu"
    if name == "gsfcsw":
        from woof.numerics import is_strict
        if not is_strict():
            # Same column physics with known horizontal dimensions and
            # fused independent flux-level passes; strict keeps its replay image.
            unit_path = Path(kernel_dir) / "gsfcsw_fast.cuh"
    if name == "ysu" or (not ENABLED and name in _DEFAULT_SOURCE_MODULES):
        default_path = Path(kernel_dir) / f"{name}_default.cu"
        if default_path.is_file():
            unit_path = default_path
    unit = unit_path.read_text(encoding=_ENCODING)
    from woof.core import micro_w30, thompson_closed
    if unit_path.name in thompson_closed.DIFF_UNITS or unit_path.name in micro_w30.DIFF_UNITS:
        # Thompson's closed limiter (default in fast numerics, woof.core.thompson_closed) and
        # WOOF_MICRO_W30=1 (experimental, opt-in, built on the closed form), both applied in
        # memory; the ordinary file is unchanged and is what strict numerics compiles.
        w30 = micro_w30.enabled()
        if w30 or thompson_closed.enabled():
            unit = thompson_closed.patched(unit_path.name, unit)
        if w30:
            unit = micro_w30.patched(unit_path.name, unit)
    source = edit_kernel_source(name, unit)
    if use_fast_libm and source_name == "mynn_pbl":
        from woof.core import regional_speed
        source = regional_speed.rewrite_mynn_pbl_fast_libm(source)
    elif source_name == "mynn_pbl":
        # WOOF_MYNN_W30=1 (experimental, opt-in): its own transport and plume kernels.
        from woof.core import mynn_w30
        source = mynn_w30.unit_source(source)
    elif use_fast_libm and source_name == "acoustic":
        from woof.core import regional_speed
        source = regional_speed.rewrite_acoustic_fast_libm(source)
    elif use_fast_libm and unit_path.name == "sfclay.cu":
        from woof.core import regional_speed
        source = regional_speed.rewrite_sfclay_rescue_fast_libm(source)
    if source_name == "mynn_pbl":
        # The buoyancy of the plumes' cloud (correct_mode MY10); WOOF_MYNN_W30=1 has its own condensation.
        from woof.core import mynn_plume_heat, mynn_w30
        if not mynn_w30.enabled():
            source = mynn_plume_heat.repaired(source_name, source)
    source = fast_fix_text(name) + source
    if name == "slab":
        from woof.numerics import is_strict
        source = f"#define GPUWM_SLAB_STRICT {int(is_strict())}\n" + source
    if name == "ruc":
        # The arm this process runs of each of the file's two guards; with
        # neither on, the text compiled before they existed.
        from woof.core.ruc_tier import resolve_ruc_guards
        source = resolve_ruc_guards(source)
    if name == "mynn_surface":
        # The z/L search (gsl_wrf39's and wrf_461's): solved where it gives up, in a
        # fast run only (no text added otherwise, so every other image is as before).
        from woof.core.mynn_surface import zolri_solve_enabled
        if zolri_solve_enabled():
            source = "#define MYNN_ZOLRI_SOLVE 1\n" + source
    if name == "ishmael":
        if ENABLED:
            from woof.wrf_exact import referee_glibc
            if referee_glibc() >= (2, 41):
                # Newer referees use CORE-MATH LOG10. The pinned GNU13 /
                # glibc2.39 referee uses the existing Sun reduction from
                # flt32_log10_tanh.cuh; forcing CORE-MATH changes radar words.
                log10 = Path(kernel_dir).parents[1] / "hydro/noahowp/log10.cu"
                source = log10.read_text(encoding=_ENCODING) + "\n#define gfk_log10 owp_log10\n" + source
        else:
            source = "#define ISHMAEL_FAST_NUMERICS 1\n" + source
    if name == "trajectory" and ENABLED:
        source = "#define WRF_EXACT 1\n" + source
    if name == "mynn_dmp_sibling":
        source = "#define MYNN_EXPORT_PLUME_EDGE 1\n" + source
    if name == "satmedmf_gfsv17":
        source = "#define SM_GFS_V17 1\n" + source
    if name == "satmedmf_gfsv17_tempo":
        # satmedmfvdifq_run is called by GFS v17 TEMPO with ntrac = nvdiff = 10 and ntke = 9 (TKE before
        # ozone, GFS_PBL_generic_pre's nvdiff == ntrac branch); the unit's two calls pass ntke = ntrac.
        # The scheme's own comment ("written assuming ntke=ntrac") is what GFS runs: TKE also enters
        # the ntrac1 tracer loops and ozone (slot 10) does not.  satmedmf.cu itself is unchanged.
        call = "sm_satmedmfvdifq_run(1,km,ntrac,2,3,4,ntrac,"
        if source.count(call) != 2:
            raise RuntimeError("satmedmf.cu no longer has the two satmedmfvdifq calls the GFS v17 TEMPO layout edits")
        source = "#define SM_GFS_V17 1\n" + source.replace(call, "sm_satmedmfvdifq_run(1,km,ntrac,2,3,4,ntrac-1,")
    if name == "noah":
        from woof.wrf_exact import ENABLED
        if ENABLED:
            # The strict referee is built at -O2, where GNU Fortran folds
            # CANRES's **2.0 to x*x. An -O0 native build calls powf there
            # and is not the referee recipe (tools/fdda_sfc_wrf461_oracle).
            source = "#define NOAH_WRF_SCALAR_RCT 1\n" + source
            from woof.wrf_exact import referee_glibc
            if referee_glibc() >= (2, 43):
                source = "#define NOAH_WRF_MODERN_LOG10 1\n" + source
    from woof.core.pass_bound import bounded
    return bounded(source)


def module_source(name: str, *, kernel_dir: Path = _KDIR, fast_libm: bool | None = None) -> str:
    """The exact source string :func:`load_module` hands to nvrtc.

    ``kernel_dir`` composes the same unit from another tree's kernel files:
    tools/literal_division_census.py gates the tree it scans, which need not
    be the imported package (A193).
    """
    if name == "thompson_f32":
        # WOOF_THOMPSON_F32's unit (opt-in, experimental): the classic Thompson
        # unit with binary32 tables, rates and literals; "thompson" is unchanged.
        from woof.core.thompson_f32 import rewrite_source
        return rewrite_source(module_source("thompson", kernel_dir=kernel_dir))
    if name == "smag2d_wfaces":
        # The default w stress's unit: smag2d's whole module
        # source, then the face-deformation W route, so the route reuses
        # smag2d's functions as smag2d compiles them; smag2d is unchanged.
        return (module_source("smag2d", kernel_dir=kernel_dir)
                + _unit_text(name, kernel_dir))
    from woof.cuda_subnormals import MARKER
    prefix = MARKER if name in _URBAN_NO_FTZ_MODULES else ""
    if name == "pxsfclay":
        from woof.core.pxsfclay import source_constant_prefix
        # Another tree's kernels take that tree's constants (A193).
        prefix += source_constant_prefix(
            None if Path(kernel_dir).resolve() == _KDIR.resolve()
            else Path(kernel_dir).resolve().parents[1] / "data" / "pxsfclay")

    if name == "deng":
        from woof.numerics import is_strict
        if not is_strict():
            prefix += "#define GPUWM_DENG_FAST 1\n"
        from woof.correct_mode import matched_text
        if not matched_text():
            prefix += "#define DENG_TABLE_GOES_ON 1\n"
    if name in {"mskf", "mskf_aerosol_replay"}:
        from woof.numerics import is_strict
        if not is_strict():
            prefix += "#define GPUWM_MSKF_FAST 1\n"
    use_fast_libm = _resolve_fast_libm(name, fast_libm)
    source = (prefix + _preamble(kernel_dir)
              + _extra_header_text(name, kernel_dir, fast_libm=use_fast_libm)
              + _unit_text(name, kernel_dir, fast_libm=use_fast_libm))
    from woof.core.noah_ice_snow import density_kept
    from woof.core.noah_precip_heat import counted_once
    from woof.core.noah_rain import limited
    # Lin in a GPUWM_WRF_EXACT=1 process: WRF's signed-zero clamps (lin_wetscav_text, unchanged otherwise)
    return lin_wetscav_text(name, limited(name, density_kept(name, counted_once(name, source))), ())


#: Units graded word for word against a WRF column oracle, which needs NVRTC
#: not to contract multiply-adds (WRF's reference is gfortran -O0, no FMA).
#: lake: the CLM lake oracle.  ysu and shinhong: the WRF 4.6.1 YSU and
#: Shin-Hong oracles (tests/test_ysu_wrf461_parity.py,
#: tests/test_shinhong_wrf461_parity.py), together with glibc's powf/expf
#: (gfk_pow/gfk_exp) in place of CUDA's.  mynn_pbl and its DMP sibling: the
#: WRF 4.6.1 MYNN oracles (tests/test_mynn_wrf461_exact_gpu.py), through
#: both loaders (the gsd_41 generation compiles mynn_pbl with an integer
#: define, :func:`load_module_int_defines`).  (Kain-Fritsch is graded the
#: same way but compiles on its own unflushed route, woof/core/kf.py.)
#: wsm6: the WRF 4.6.1 WSM6 column oracle
#: (tests/test_wsm6_wrf461_column_exact.py), at both WSM6_KMAX tiers.
#: kessler: the WRF 4.6.1
#: Kessler column oracle (tests/test_kessler_wrf461_parity.py); with
#: contraction on, a single call misses it in 49,927 of 130,000 qv words
#: (max 23 ULP), and in theta, qc, qr and RAINNCV.
#: myjpbl: the WRF 4.6.1 MYJ PBL
#: column oracle (tests/test_myjpbl_wrf461_parity.py).
#: milbrandt2 and its radar
#: operator milbrandt2_zet: the WRF 4.6.1 Milbrandt-Yau column oracle
#: (tests/test_milbrandt2_wrf461_exact_gpu.py), whose WRF object has no FMA
#: (baseline x86-64); with contraction the default build missed WRF in about
#: 15% of output words on the oracle columns, without it none.
#: wdm6 and wdm6_refl: the WRF
#: 4.6.1 WDM6 column oracle (tests/test_wdm6_wrf461_oracle.py), through both
#: loaders (nz above 64 compiles the WDM6_KMAX=80 tier, and reflectivity
#: compiles its REFL_KMAX tier).  noah: the exact chain's Noah words (glibc
#: transcendentals, integer powers, float32 NOAHRES) are WRF's only without
#: contraction; with it a default column read hfx 802 and noahres 606208 ULP
#: from WRF 4.6.1 and failed the WRF 4.7.1 urban hand-over oracle
#: (tests/test_noah_wrf461_parity.py, tests/test_urban_noah_hook_wrf471_parity.py).
#: climate_diagnostics: all 48 climate fields match the pinned gfortran
#: oracle only with separate rounding in strict mode; fast strips this option.
_NO_FMAD_MODULES = frozenset({"gfs_photochem", "deng", "thompson_collision", "soil_points", "gsfcsw", "gsfcgce", "gsfcgce_refl", "climate_diagnostics", "hail", "lake", "g3", "ysu", "shinhong", "shinhong_480", "mynn_pbl", "mynn_pbl_v61",
                              "radtran_disort",
                              "mynn_dmp_sibling", "wsm6", "kessler", "myjpbl",
                              "milbrandt2", "milbrandt2_zet", "wdm6",
                              "wdm6_refl", "wsm3", "wsm6r", "noah", "pxlsm", "mskf", "mskf_aerosol_replay", "cumulus_feedback", "cumulus_aerosol", "chem_convective",
                              # the words of uncontracted array arithmetic (woof.core.refl)
                              "morrison_refl_dry",
                              # WRF 4.8.1 AFWA turbulence (tools/afwa_turb_wrf481_oracle), as gfortran -O0
                              "afwa_turbulence"})


#: Modules whose strict-replay (``GPUWM_WRF_EXACT``) build, and only that
#: build, takes the direct no-FTZ compile.  ``load_module`` and
#: ``load_module_int_defines`` both route through
#: :func:`_strict_noftz_route`, so a compile-time tier of one of these
#: modules is built the way its plain module is.
_STRICT_NOFTZ_MODULES = frozenset({"boulac"})


def _strict_noftz_route(name: str) -> bool:
    if name not in _STRICT_NOFTZ_MODULES:
        return False
    from woof.wrf_exact import ENABLED
    return bool(ENABLED)


#: The solar geometry units (WRF 4.6.1 / 4.8.0 radconst + calc_coszen and the
#: swint_opt=1 interpolation) keep subnormals but not the no-FMA request: their
#: arithmetic is written with explicit round-to-nearest intrinsics, and they
#: were graded word for word against both releases' Fortran under exactly
#: these options (tests/test_solar_generation_gpu.py,
#: tools/solar_geometry_oracle/compare_versions.py).
_SOLAR_NO_FTZ_MODULES = frozenset({"rrtmg_legacy_solar", "swint", "cldfra3", "farms"})
#: ysu_480: the WRF 4.8 YSU generation (capped top-down entrainment), graded
#: word for word against WRF 4.8 MMM 550b5b4 bl_ysu.F90 by
#: tools/ysu_generations_oracle/gate.py in default and strict arithmetic.
#: The SLUCM/BEP units (WRF 4.7.1 water and canopy, WRF 4.8 full canopy):
#: urban rain clamps and small momentum terms need IEEE subnormals.  They keep
#: the urban lanes' own route (woof.cuda_subnormals marker on RawModule) and
#: options, under which their column oracles were graded
#: (tests/test_urban_water_balance_gpu.py, tests/test_urban480_gpu_oracle.py).
_URBAN_NO_FTZ_MODULES = frozenset({"urban_ucm", "urban_ucm480", "urban_bep",
                                   "urban_bep_couple"})
# aer_opt2: WRF keeps the aerosol optics' subnormal operands (port289-final 550349628).
# oml: graded word for word against WRF 4.6.1 OML1D (tools/oml_wrf461_oracle).
# Fork units (WRF v4.7.1 transcriptions kept beside upstream's):
# farms_wrf471 and cldfra3_wrf471, graded word for word against WRF 4.7.1
# (tools/farms_wrf471_oracle, tools/cldfra3_wrf471_oracle); tiny condensate
# words must not flush.  solar_diag: WRF 4.7.1 module_diag_solar.F
# (tools/solar_diag_wrf471_oracle).  theta_m: WRF 4.7.1's use_theta_m = 1
# conversions (tools/bigstep_wrf471_oracle/thetam_build.py); theta_m_cumulus:
# phy_prep_part2's use_theta_m = 1 RTHFTEN block
# (tools/bigstep_wrf471_oracle/thetam_ext_build.py).  wrfsolar_eps: the
# WRF 4.7.1 multi_perturb hooks (tools/wrfsolar_eps_wrf471_oracle):
# subnormal mixing ratios pass the multipliers unflushed.  sms3dtke: WRF
# 4.7.1 km_opt = 5 (tools/sms3dtke_wrf471_oracle); gfortran -O0 contracts
# nothing and keeps subnormal words.  New units, so every existing unit
# keeps its options.
_NO_FTZ_MODULES = frozenset({"deng", "grims", "shcu_nscv", "wind_mav", "wind_legacy", "wind_fitch_480", "gfs_pbl", "sf_gfs", "bmj", "gsfcsw", "wdm5", "wdm7", "wdm7_refl", "sbu_ylin", "sbu_ylin_edge", "kfcup", "gsfcgce", "gsfcgce_refl", "g3", "gd", "nsas", "sfclay", "sfclay_tofd", "myjsfc", "mynn_surface", "mynn_pbl",
                             "thompson_column", "rcon", "udm", "ysu_480", "shinhong_480", "wsm6r", "mynn_pbl_v61",
                             "aer_opt2", "oml", "kf_old", "clwrf", "fogdes",
                             "farms_wrf471", "cldfra3_wrf471", "solar_diag",
                             "theta_m", "theta_m_cumulus", "wrfsolar_eps",
                             "sms3dtke", "afwa_turbulence"}) | _SOLAR_NO_FTZ_MODULES

# The exact chain's strict intake contracts (GPUWM_WRF_EXACT=1): these units
# also compile without contraction in a strict process.  A default process
# keeps the grants above, so its options are 2.9.1's.
_STRICT_NO_FMAD_MODULES = frozenset({"udm", "rcon","ssib", "wdm5", "wdm7", "wdm7_refl", "morrison", "rrtmgp_rte", "noah_init", "pxlsm_init", "pxlsm_driver",
    "wdm6", "milbrandt2_zet", "wdm6_refl", "rrtmgp_gas", "milbrandt2",
    "rrtmgp_cloud", "noah", "myjsfc", "kessler", "thompson_classic",
    "myjpbl", "wsm6", "wind_farm"})


def _needs_no_fmad(name):
    from woof.wrf_exact import ENABLED
    return name in _NO_FMAD_MODULES or (ENABLED and name in _STRICT_NO_FMAD_MODULES)


_GFDLETA_MODULES = frozenset(('gfdleta_init', 'gfdleta_lw_helpers', 'gfdleta_tables', 'gfdleta_column', 'gfdleta_math_probe', 'gfdleta_co2_init', 'gfdleta_table_runtime',
                              'gfdleta_column_l256', 'gfdleta_co2_init_l256'))

# A146: these port units contain constant divisions that NVVM rewrites to
# rounded reciprocal multiplies under CuPy's appended -ftz=true. Use direct
# NVRTC in both ordinary and integer-tier loads. Preserve each unit's FMA
# policy; disabling FTZ alone keeps IEEE division on Blackwell. CAM's
# emissivity header shares this route so its binary64 expressions and dead
# float branch need no source-scan exception based on a particular compiler.
_PORT_IEEE_DIVISION_MODULES = _GFDLETA_MODULES | frozenset({
    "afwa_buoyancy", "afwa_severe", "misc_diag_print", "snow_papers",
    "cam3_emissivity", "eeps", "gsfcgce4ice_aux", "qnsepbl", "qnsesfc",
    "sas", "sstskin", "temf", "temf_sfclay", "idealscmsfclay",
    'pxsfclay', 'ssib', 'trajectory', 'tslist', 'wrf_stock_aer3',
    # New port quotients retain IEEE division through direct NVRTC.
    'gfs_photochem',
    'afwa_diagnostics', 'afwa_turbulence', 'dfi_reset', 'global_advection', 'global_geometry', 'global_hydrostatic', 'global_polar', 'level_diagnostics', 'nwp_windows', 'nssl2_shape_gs',
})



def module_options(name: str) -> tuple[str, ...]:
    """Compile options shared by runtime, oracle and division census."""
    if name == "deng":
        from woof.numerics import is_strict
        return (("-std=c++17", "--fmad=false", "--ftz=false") if is_strict()
                else ("-std=c++17", "--fmad=false", "--ftz=false", "-DGPUWM_ROUNDS_EACH_PRODUCT=1"))
    if name in ("noah_ua", "noah_mosaic_ua", "noah_ua_sfcdiags", "noah_seaice_options", "noah_fractional", "sfclay_dx2d",
                "chem_radm2", "chem_sorgam", "chem_ftuv", "chem_radm2_emiss",
                "chem_bioemi", "chem_ctrans_grell", "chem_megan"):
        return ("-std=c++17", "--fmad=false", "--ftz=false")
    if name == "eeps":
        from woof.wrf_exact import ENABLED
        if not ENABLED:
            return ("-std=c++17", "--ftz=false")
    if name == "keps":
        from woof.wrf_exact import ENABLED
        if not ENABLED:
            # Limit live register ranges without adding a local frame.
            return ("-std=c++17", "--maxrregcount=112")

    if name in {"temf", "temf_sfclay"}:
        from woof.wrf_exact import ENABLED
        return (("-std=c++17", "--ftz=false", "--fmad=false") if ENABLED
                else ("-std=c++17", "--ftz=false", "--fmad=true"))

    if name in ("flg", "flg_gases", "flg_streams", "flg_column", "flg_driver"):
        from woof.wrf_exact import ENABLED
        return (("-std=c++17", "--fmad=true", "--ftz=false")
                if name in ("flg_driver", "flg_column") and not ENABLED else UNFLUSHED_OPTIONS)

    if name in {"wdm5", "wdm7", "wdm7_refl"}:
        from woof.wrf_exact import ENABLED
        from woof.numerics import is_strict
        return (("-std=c++17", "--fmad=false", "--ftz=false") if ENABLED or is_strict()
                else ("-std=c++17", "--ftz=false"))
    if name == "sas":
        return (("-std=c++17", "--ftz=false", "--fmad=false")
                if _sas_strict_numerics() else ("-std=c++17", "--ftz=false"))
    if name in _GFDLETA_MODULES:
        from woof.wrf_exact import ENABLED
        return (("-std=c++17", "--ftz=false", "--fmad=false", "-DGPUWM_GFDLETA_STRICT=1")
                if ENABLED else ("-std=c++17", "--ftz=false"))
    if name == "ishmael":
        from woof.wrf_exact import ENABLED
        return (("-std=c++17", "--ftz=false", "--fmad=false") if ENABLED
                else ("-std=c++17", "--ftz=false"))
    if name in ("gfs_pbl", "sf_gfs", "rcon", "udm"):
        from woof.numerics import mode
        options = ("-std=c++17", "--ftz=false")
        # These columns switch their scalar helpers as well as contraction.
        # This define is local to the unit, not whole-model WRF replay.
        if mode() == "strict":
            options += ("--fmad=false", "-DGPUWM_WRF_EXACT=1")
        elif name == "udm":                                     # contracted, it makes rain (woof.numerics.effective_options)
            options += ("--fmad=false", "-DGPUWM_ROUNDS_EACH_PRODUCT=1")
        return options
    if name in {"qnsepbl", "qnsesfc"}:
        from woof.wrf_exact import ENABLED
        return (("-std=c++17", "--fmad=false", "--ftz=false",
                 "--prec-div=true", "--prec-sqrt=true", "-DGPUWM_QNSE_STRICT=1") if ENABLED
                else ("-std=c++17", "--ftz=false"))

    if name == "pxsfclay":
        from woof.wrf_exact import ENABLED
        return (("-std=c++17", "--fmad=false", "--ftz=false")
                if ENABLED else ("-std=c++17", "--ftz=false"))

    if name == "boulac":
        from woof.wrf_exact import ENABLED
        return (("-std=c++17", "--fmad=false", "--ftz=false")
                if ENABLED else ("-std=c++17",))

    if name in ("camzm", "cammgmp", "uwshcu"):
        from woof.numerics import is_strict
        return (("-std=c++17", "--fmad=false", "--ftz=false") if is_strict()
                else ("-std=c++17", "--ftz=false", "-DGPUWM_CAM_FAST=1"))

    if name in {"mskf", "mskf_aerosol_replay"}:
        from woof.wrf_exact import ENABLED
        # Native operation order protects threshold-sensitive aerosol numbers.
        # Default CUDA libm remains distinct from strict software libm.
        return ("-std=c++17", "--fmad=false", "--ftz=false", "-DGPUWM_MSKF_OPERATION_ORDER=1")

    if name == "kf_old":
        from woof.numerics import is_strict
        options = ("-std=c++17", "--fmad=false", "--ftz=false")
        return options + (("-DGPUWM_KF_OLD_STRICT=1",) if is_strict() else ())
    from woof.wrf_exact import ENABLED
    if name == "trajectory" and ENABLED:
        return ("-std=c++17", "--ftz=false", "--fmad=false")
    if name == "tslist":
        from woof.wrf_exact import ENABLED
        if ENABLED:
            return ("-std=c++17", "--ftz=false", "--fmad=false")
    if name in ("wind_mav", "wind_legacy", "wind_fitch_480"):
        from woof.wrf_exact import ENABLED
        return (("-std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
                if ENABLED else ("-std=c++17", "--ftz=false"))
    if name == 'nsas':
        return ('-std=c++17', '--ftz=false', '--fmad=false')
    if name == "urban_ucm480":
        return ("-std=c++17", "--ftz=false", "--fmad=false")
    if name in _URBAN_NO_FTZ_MODULES:
        return ("-std=c++17", "--ftz=false")
    if name in _SOLAR_NO_FTZ_MODULES:
        return ("-std=c++17", "--ftz=false")
    if name in ("lightning", "dyn_lightning", "native_surface_diagnostics"):
        from woof.wrf_exact import ENABLED
        return (("-std=c++17", "--ftz=false", "--fmad=false") if ENABLED
                else ("-std=c++17", "--ftz=false"))
    if name == "kfcup":
        return (("-std=c++17", "--fmad=false", "--ftz=false") if _sas_strict_numerics()
                else ("-std=c++17", "--fmad=true", "--ftz=false"))
    if name in _NO_FTZ_MODULES:
        return ("-std=c++17", "--fmad=false", "--ftz=false")
    if name in _DIFFUSION_MODULES:
        return DIFFUSION_OPTIONS
    if name in _PORT_IEEE_DIVISION_MODULES:
        return (("-std=c++17", "--fmad=false", "--ftz=false")
                if _needs_no_fmad(name) else ("-std=c++17", "--ftz=false"))
    return (("-std=c++17", "--fmad=false") if _needs_no_fmad(name)
            else ("-std=c++17",))


_DIFFUSION_MODULES = frozenset(("smag2d", "sfs_output", "km5", "km5_hex", "km5_geometry", "diffusion", "diff_opt1", "diff6", "diff6_seam",
                                "smag2d_theta_m",
                                "smag2d_uv_faces", "smag2d_tke_faces", "smag2d_wfaces",
                                "smag2d_vd_s_multi", "obstacle_diffusion"))

DIFFUSION_OPTIONS = ("-std=c++17", "--fmad=false", "--ftz=false",
                     "--prec-div=true", "--prec-sqrt=true",
                     "-DGPUWM_WRF_EXACT_C_DIFFUSION=1")
# Only the coefficient and w solve use this route in the acoustic unit.
# Other acoustic symbols keep their existing compiled module.
_DIFFUSION_FUNCTIONS = {
    "acoustic": frozenset(("calc_coefs", "advance_w_phi", "advance_w_phi_msf")),
    "dycore": frozenset(("w_damp", "w_cfl_stat")),
}


def diffusion_kernel(name: str, function: str) -> bool:
    # The default acoustic arm failed the real-column exactness gate.
    # Retain its existing strict opt-in compiler and the qualified diffusion
    # modules; an ordinary acoustic launch keeps its published arithmetic.
    if name == "acoustic":
        from woof.wrf_exact import ENABLED
        if not ENABLED:
            return False
    return name in _DIFFUSION_MODULES or function in _DIFFUSION_FUNCTIONS.get(name, ())


def function_options(name: str, function: str, options) -> tuple[str, ...]:
    """Keep scalar and batch diffusion on the same arithmetic route."""
    if not diffusion_kernel(name, function):
        return tuple(options)
    overridden = {"std", "fmad", "ftz", "prec-div", "prec-sqrt", "use_fast_math",
                  "DGPUWM_WRF_EXACT_C_DIFFUSION"}
    return tuple(o for o in options if o.lstrip("-").split("=", 1)[0] not in overridden) + DIFFUSION_OPTIONS


@cuda_cache(maxsize=None)
def compile_diffusion_source(source: str, key: str, options):
    """Load and record an IEEE diffusion image, including batch witnesses."""
    import cupy as cp
    from woof import nvrtc_ptx_cache as compiler
    from woof.kernel_compile_notice import observe_module_compile
    from woof.certify.kernel_manifest import record_module
    from types import SimpleNamespace
    from woof.wrf_exact import ENABLED, effective_options
    if ENABLED:
        options = effective_options(options)
    with observe_module_compile(key):
        binary, _ = compiler.compile_using_nvrtc(source, options=options)
        module = cp.cuda.function.Module()
        module.load(binary.encode() if isinstance(binary, str) else binary)
    image = binary.encode() if isinstance(binary, str) else binary
    kind = "cubin" if image.startswith(b"\x7fELF") else "ptx"
    record_module(key, source=source, options=options,
                  module=SimpleNamespace(**{kind: image}))
    return _DriverModule(module)


@cuda_cache(maxsize=None)
def _load_diffusion_module(name: str, defines=()):
    """Compile with IEEE arithmetic at NVRTC's final boundary.

    RawModule appends FTZ after caller options. Direct NVRTC keeps the
    requested --ftz=false and records the actual image and option tuple.
    The ordinary and integer-tier loaders share this one compile site.
    """
    from woof.wrf_exact import ENABLED, DIFFUSION_ENABLED, effective_options
    from woof.physics_params import note_compiled
    source = module_source_int_defines(name, defines) if defines else module_source(name)
    options = DIFFUSION_OPTIONS
    if not DIFFUSION_ENABLED:
        options = tuple(o for o in options if "DGPUWM_WRF_EXACT_C_DIFFUSION" not in o)
    if ENABLED:
        options = effective_options(options)
    tier = ",".join(f"{key}={value}" for key, value in defines)
    key = _manifest_module_key(f"{MODULE_KEY_ROOT}:{name}" + (f"[{tier}]" if tier else ""), name)
    from woof import backend
    if backend.active() != "cuda":
        return _translated_module(name, source, key=f"{name}[{tier}]" if tier else name, options=options)
    module = compile_diffusion_source(source, key, options)
    note_compiled(name, module)
    return module


class _DriverKernel:
    """A direct CUDA function with the loader's common kernel interface."""

    def __init__(self, function):
        self._function = function

    def __call__(self, *args, **kwargs):
        return self._function(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._function, name)

    @property
    def attributes(self):
        from cupy.cuda import driver
        names = ("max_threads_per_block", "shared_size_bytes", "const_size_bytes",
                 "local_size_bytes", "num_regs", "ptx_version", "binary_version",
                 "cache_mode_ca", "max_dynamic_shared_size_bytes",
                 "preferred_shared_memory_carveout")
        return {name: driver.funcGetAttribute(
            getattr(driver, "CU_FUNC_ATTRIBUTE_" + name.upper()), self._function.ptr)
            for name in names}


class _DriverModule:
    """A direct CUDA module; one :class:`_DriverKernel` per function name.

    THE BREAKAGE: :func:`get_kernel` promises one stable function per
    symbol, and the CuPy route keeps it (RawModule caches its functions).
    This route built a new wrapper, and asked the driver for the function
    again, on every lookup, so every no-FTZ unit (MYNN surface, YSU 4.8,
    the port IEEE-division units...) paid a cuModuleGetFunction per call
    and no two lookups were the same object.
    """

    def __init__(self, module):
        self._module = module
        self._functions = {}

    def get_function(self, name):
        function = self._functions.get(name)
        if function is None:
            function = self._functions[name] = _DriverKernel(
                self._module.get_function(name))
        return _watch(function, "", name)

    def __getattr__(self, name):
        return getattr(self._module, name)


def compile_noftz_module(name: str, src: str, key: str):
    """Compile the requested image without CuPy's appended FTZ option."""
    import cupy as cp
    from woof import nvrtc_ptx_cache as compiler
    from woof.kernel_compile_notice import observe_module_compile
    from woof.certify.kernel_manifest import record_module
    from woof.physics_params import note_compiled
    options = module_options(name)
    # Bind strict macros into the direct cache key as well as the compiler
    # request. Otherwise a default cached image could enter a strict run.
    from woof import wrf_exact
    if wrf_exact.ENABLED:
        options = wrf_exact.effective_options(options)
    effective_key = _manifest_module_key(key, name)
    with observe_module_compile(effective_key):
        image, _ = compiler.compile_using_nvrtc(src, options, None, name + ".cu")
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    note_compiled(name, module)
    record_module(effective_key, source=src, options=options, module=None)
    return _DriverModule(module)


def _load_urban_module_without_ftz(name: str, src: str):
    """Urban rain clamps and small momentum terms require IEEE subnormals."""
    import cupy as cp
    from woof.cuda_subnormals import install
    install()
    options = module_options(name)
    mod = cp.RawModule(code=src, options=options,
                       name_expressions=None)
    _compile_observed(mod, _manifest_module_key(f"{MODULE_KEY_ROOT}:{name}", name))
    from woof.physics_params import note_compiled
    note_compiled(name, mod)
    from woof.certify.kernel_manifest import record_module
    record_module(f"{MODULE_KEY_ROOT}:{name}", source=src,
                  options=options, module=mod)
    return mod


def _load_keps_register_limited(name: str, src: str):
    """Keep the BL17 speed lane's ordinary load and integer tiers alike."""
    import cupy as cp
    mod = cp.RawModule(code=src, options=("-std=c++17", "--maxrregcount=112"),
                       name_expressions=None)
    _compile_observed(mod, _manifest_module_key(f"{MODULE_KEY_ROOT}:{name}", name))
    from woof.physics_params import note_compiled
    note_compiled(name, mod)
    from woof.certify.kernel_manifest import record_module
    record_module(f"{MODULE_KEY_ROOT}:{name}", source=src,
                  options=("-std=c++17", "--maxrregcount=112"), module=mod)
    return mod


def _load_module_without_fmad(name: str, src: str, options: tuple[str, ...]):
    """The shared compile site for operation-order-pinned units.

    Its WRF column oracle is graded word for word, which needs NVRTC not to
    contract multiply-adds.  A separate site keeps load_module's call a
    literal tuple, so the FTZ route inventory still reads route R1's options.

    The site records what it compiled here, beside the compile, with the
    same literal tuple.  The breakage this prevents: the kernel manifest's
    audit pairs each compile with a record in the same function and
    compares their arguments as written; a record left in load_module named
    a variable, so the audit could no longer tell that the lake's manifest
    row states the options NVRTC was given.
    """
    import cupy as cp
    if options != ("-std=c++17", "--fmad=false"):
        raise ValueError(f"no kernel compile site takes options {options!r}")
    mod = cp.RawModule(code=src, options=("-std=c++17", "--fmad=false"),
                       name_expressions=None)
    effective_key = _manifest_module_key(f"{MODULE_KEY_ROOT}:{name}", name)
    _compile_observed(mod, effective_key)
    # The physics-parameter guard must see these units compile too:
    # mynn_pbl and mynn_dmp_sibling carry registered literals
    # (woof/physics_params_registry_v1.json), and a set declared after they
    # compiled would otherwise run under the set's name with the default
    # constants, the breakage physics_params.declare refuses.
    from woof.physics_params import note_compiled
    note_compiled(name, mod)
    from woof.certify.kernel_manifest import record_module
    record_module(effective_key, source=src,
                  options=("-std=c++17", "--fmad=false"), module=mod)
    return mod


def compile_ishmael_no_ftz(name: str, src: str, options: tuple[str, ...]):
    """Use the shared direct-NVRTC cache for kernels that retain subnormals.

    RawModule appends FTZ and changes closure decisions in G3. The existing
    exact-image cache preserves the explicitly requested arithmetic options.
    This entry also serves the oracle's planted-source control.
    """
    import cupy as cp
    from woof import nvrtc_ptx_cache
    from woof.kernel_compile_notice import observe_module_compile
    if "--ftz=false" not in options:
        raise ValueError("the no-FTZ route requires --ftz=false to retain subnormals")
    with observe_module_compile(f"{MODULE_KEY_ROOT}:{name}"):
        image, _mapping = nvrtc_ptx_cache.compile_using_nvrtc(
            src, options, None, f"{name}.cu")
        mod = cp.cuda.function.Module()
        mod.load(image.encode() if isinstance(image, str) else image)
    from woof.physics_params import note_compiled
    note_compiled(name, mod)
    from woof.certify.kernel_manifest import record_module
    record_module(f"{MODULE_KEY_ROOT}:{name}", source=src,
                  options=options, module=mod)
    return mod



def compile_cam_module_no_ftz(name: str, src: str, options: tuple[str, ...] | None = None,
                          *, suffix: str = ""):
    """Compile a CAM column or instrument without changing other loaders."""
    import cupy as cp
    from woof import nvrtc_ptx_cache
    from woof.kernel_compile_notice import observe_module_compile
    options = module_options(name) if options is None else options
    key = f"{MODULE_KEY_ROOT}:{name}{suffix}"
    if "--ftz=false" not in options:
        raise ValueError("the no-FTZ route requires --ftz=false to retain subnormals")
    with observe_module_compile(key):
        image, _mapping = nvrtc_ptx_cache.compile_using_nvrtc(
            src, options, None, f"{name}.cu")
        mod = cp.cuda.function.Module()
        mod.load(image.encode() if isinstance(image, str) else image)
    from woof.physics_params import note_compiled
    note_compiled(name)
    from woof.certify.kernel_manifest import record_module
    record_module(key, source=src,
                  options=options, module=mod)
    return mod



def _load_module_preserving_subnormals(name: str, src: str, options, key=None):
    """Use the shared direct NVRTC cache so CuPy cannot append FTZ=true."""
    import cupy as cp
    from woof import nvrtc_ptx_cache as compiler
    from woof.certify.kernel_manifest import record_module
    from woof.kernel_compile_notice import observe_module_compile
    from woof.physics_params import note_compiled

    key = key or f"{MODULE_KEY_ROOT}:{name}"
    with observe_module_compile(key):
        binary, _ = compiler.compile_using_nvrtc(src, options, None, f"{name}.cu")
        mod = cp.cuda.function.Module()
        mod.load(binary.encode() if isinstance(binary, str) else binary)
    record_module(key, source=src, options=options, module=None)
    note_compiled(name, mod)
    return mod
class _DirectNvrtcModule:
    """Shared-loader facade for the direct no-FTZ route and image receipt."""
    def __init__(self, native, image):
        self.module = native
        payload = image.encode() if isinstance(image, str) else image
        if payload.startswith(b"\x7fELF"):
            self.cubin = payload
        else:
            self.ptx = payload

    def get_function(self, name):
        return self.module.get_function(name)


def _translated_module(name: str, source: str, *, key: str | None = None, options=None):
    """Non-CUDA backends: the same unit, translated (woof.backend), with
    the options the CUDA route would hand NVRTC."""
    from woof import backend
    if backend.active() == "mlx":
        from woof.backend.metal.loader import load_unit
        from woof.certify.kernel_manifest import record_module
        options = module_options(name) if options is None else options
        module = load_unit(key or name, source, options=options)
        # the manifest describes the unit by its CUDA source and options, the
        # same entry the CUDA route records
        record_module(f"{MODULE_KEY_ROOT}:{key or name}", source=source, options=options, module=None)
        return module
    if backend.active() == "host":
        from woof.backend.host.loader import load_unit
        from woof.certify.kernel_manifest import record_module
        options = module_options(name) if options is None else options
        module = load_unit(key or name, source, options=options)
        record_module(f"{MODULE_KEY_ROOT}:{key or name}", source=source, options=options, module=None)
        return module
    raise backend.BackendUnavailable(f"backend {backend.active()!r} cannot load kernel units yet")


def compile_no_ftz(source: str, *, module_key: str, filename: str,
                   device: int):
    """Load a column unit without FTZ, honoring the selected numerics mode.

    Direct NVRTC compilation keeps these options last. RawModule adds
    FTZ after its caller's options, which loses subnormal tendencies.
    The manifest records both the exact source and the compiled image.
    """
    import cupy as cp
    from types import SimpleNamespace
    from woof import nvrtc_ptx_cache as compiler
    from woof.certify.kernel_manifest import record_module
    from woof.kernel_compile_notice import observe_module_compile

    from woof.numerics import effective_options
    options = effective_options(("-std=c++17", "--fmad=false", "--ftz=false"))
    with cp.cuda.Device(device), observe_module_compile(module_key):
        image, _ = compiler.compile_using_nvrtc(
            source, options, None, filename)
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    record_module(module_key, source=source, options=options,
                  module=SimpleNamespace(ptx=image))
    return module


def _strict_words(name: str, src: str) -> str:
    """``src`` as strict numerics and ``physics.mode = "exact"`` compile it.

    Default runs of classic Thompson and of the WRF 3.9 generation of mp_physics=28 let heavy ice fall at the speed of its
    capped number and freeze no droplets from a rounding remainder of cloud.  GPUWM_NUMERICS=strict without
    GPUWM_WRF_EXACT compiles the same units and keeps every word it had (tests/test_thompson_mp8_cold_cloud.py)."""
    from woof.physics_repairs import repairs_on
    if name in ("thompson", "thompson_aerosol_sed") and not repairs_on():
        return "#define THOMPSON_STRICT_ICE_FALL 1\n" + src
    return src


@cuda_cache(maxsize=None)
def load_module(name: str):
    from woof import backend
    if backend.active() != "cuda":
        if name in _DIFFUSION_MODULES:
            return _load_diffusion_module(name)
        if name in _UNFLUSHED_MODULES:
            return load_module_unflushed(name)
        return _translated_module(name, _strict_words(name, module_source(name)))
    import cupy as cp
    if name in _DIFFUSION_MODULES:
        return _load_diffusion_module(name)
    from woof.wrf_exact import ENABLED
    if name in _UNFLUSHED_MODULES:
        return load_module_unflushed(name)
    if name.startswith("noahmp_"):
        from woof.core.noahmp_kernel_sources import (
            NOAHMP_TRANSLATION_UNITS, compile_runtime_unit)
        # A standalone Noah-MP unit compiles through the one Noah-MP
        # RawModule site, so the source string a forecast hands NVRTC is
        # the one its frame recording was read from.  Fragments (which
        # fail alone, and must keep failing alone) and the generic C++17
        # VEGE_FLUX census stay on the plain route below: the runtime
        # VEGE_FLUX unit is C++14 without the preamble and has its own
        # factory.  tests/test_kernel_loader_inert.py asserts the two
        # routes assemble byte-identical source for every unit this
        # branch takes.
        if (name in NOAHMP_TRANSLATION_UNITS
                and len(NOAHMP_TRANSLATION_UNITS[name]) == 1
                and name != "noahmp_vegeflux"):
            return compile_runtime_unit(
                name, module_key=f"{MODULE_KEY_ROOT}:{name}",
                fast_libm=_resolve_fast_libm(name))
    if name == "ishmael":
        return compile_ishmael_no_ftz(name, module_source(name), module_options(name))
    if name == "fast_sbm":
        # FAST_SBM compiles through its own direct NVRTC loader (its own
        # options and include path), the one the forecast launches and
        # the G2 frame recording was read from; the plain route below
        # cannot build it, so a census through this function measured
        # nothing for the module the preflight table prices.
        from woof.core.fast_sbm_cuda import module as _fast_sbm_module
        return _fast_sbm_module(cp.cuda.Device().id)
    src = _strict_words(name, module_source(name))
    if name in _PORT_IEEE_DIVISION_MODULES:
        return compile_noftz_module(name, src, f"{MODULE_KEY_ROOT}:{name}")

    if _strict_noftz_route(name):
        return compile_noftz_module(name, src, f"{MODULE_KEY_ROOT}:{name}")

    if name == "fogdes":
        return compile_noftz_module(name, src, f"{MODULE_KEY_ROOT}:{name}")
    if name == "pxsfclay":
        return compile_noftz_module(name, src, f"{MODULE_KEY_ROOT}:{name}")
    if name == "tslist" and "--ftz=false" in module_options(name):
        return _load_module_preserving_subnormals(name, src, module_options(name))
    if name in _URBAN_NO_FTZ_MODULES:
        return _load_urban_module_without_ftz(name, src)
    if name in _NO_FTZ_MODULES or name in {"mskf", "mskf_aerosol_replay"}:
        return compile_noftz_module(name, src, f"{MODULE_KEY_ROOT}:{name}")
    options = module_options(name)
    if name in ("noah_ua", "noah_mosaic_ua", "noah_ua_sfcdiags", "noah_seaice_options", "noah_fractional", "sfclay_dx2d",
                "chem_radm2", "chem_sorgam", "chem_ftuv", "chem_radm2_emiss",
                "chem_bioemi", "chem_ctrans_grell", "chem_megan"):
        return _load_module_preserving_subnormals(name, src, options)

    if name in ("camzm", "cammgmp", "uwshcu"):
        return compile_cam_module_no_ftz(name, src, options)
    if name in _NO_FTZ_MODULES:
        return _load_module_preserving_subnormals(name, src, options)
    if name in ("lightning", "dyn_lightning", "native_surface_diagnostics") or (name == "trajectory" and ENABLED):
        from woof import nvrtc_ptx_cache as compiler
        from woof.kernel_compile_notice import observe_module_compile
        from woof.certify.kernel_manifest import record_module
        with observe_module_compile(f"{MODULE_KEY_ROOT}:{name}"):
            image, _ = compiler.compile_using_nvrtc(
                src, options,
                None, f"{name}.cu")
            native = cp.cuda.function.Module()
            native.load(image.encode() if isinstance(image, str) else image)
        mod = _DirectNvrtcModule(native, image)
        record_module(f"{MODULE_KEY_ROOT}:{name}", source=src,
                      options=options,
                      module=mod)
        return mod
    if name == "keps" and options == ("-std=c++17", "--maxrregcount=112"):
        return _load_keps_register_limited(name, src)
    if options != ("-std=c++17",):
        return _load_module_without_fmad(name, src, options)
    # The loader's literal tuple: tools/ftz_receipt reads it from this
    # call (route R1) and probes NVRTC's float behaviour under it.
    mod = cp.RawModule(code=src, options=("-std=c++17",), name_expressions=None)
    effective_key = _manifest_module_key(f"{MODULE_KEY_ROOT}:{name}", name)
    _compile_observed(mod, effective_key)
    from woof.physics_params import note_compiled
    note_compiled(name, mod)
    from woof.certify.kernel_manifest import record_module
    record_module(effective_key,
                  source=src, options=("-std=c++17",), module=mod)
    return mod


@cuda_cache(maxsize=None)
def load_module_int_defines(
        name: str, defines: tuple[tuple[str, int], ...]):
    """Compile one kernel source with a small, identity-bound integer tier.

    This keeps compile-time local-array bounds specialized without enlarging
    the common kernel.  Only uppercase C-preprocessor identifiers and positive
    integer values are accepted; callers cannot inject arbitrary source text.
    """
    import re
    import cupy as cp

    if name in _UNFLUSHED_MODULES:
        return load_module_unflushed(name, defines)

    normalized = tuple((str(key), int(value)) for key, value in defines)
    if normalized != defines:
        raise TypeError("kernel integer defines must be canonical (str, int) pairs")
    for key, value in normalized:
        if re.fullmatch(r"[A-Z][A-Z0-9_]*", key) is None:
            raise ValueError(f"invalid CUDA preprocessor identifier {key!r}")
        if isinstance(value, bool) or value < 1:
            raise ValueError(
                f"CUDA integer define {key} must be a positive integer")
    prefix = "\n".join(f"#define {key} {value}" for key, value in normalized)
    src = _strict_words(name, module_source_int_defines(name, normalized, prefix=prefix))
    from woof import backend
    if backend.active() != "cuda":
        tier = ",".join(f"{key}={value}" for key, value in normalized)
        return _translated_module(name, src, key=f"{name}[{tier}]")
    if (name in _NO_FTZ_MODULES | _PORT_IEEE_DIVISION_MODULES
            or name == "pxsfclay" or _strict_noftz_route(name)):
        tier = ",".join(f"{key}={value}" for key, value in normalized)
        return compile_noftz_module(name, src, f"{MODULE_KEY_ROOT}:{name}[{tier}]")
    if name in _DIFFUSION_MODULES:
        return _load_diffusion_module(name, normalized)
    if name in ("chem_ftuv", "chem_bioemi"):
        # solar_ssi_opt's GPUWM_FTUV_ETF tier and the biogenics'
        # BIOEMI_KET_ONCE (finding FQ23): the default module's options and
        # direct NVRTC route (no FMA contraction, subnormals kept).
        tier = ",".join(f"{key}={value}" for key, value in normalized)
        return _load_module_preserving_subnormals(
            name, src, module_options(name), key=f"{MODULE_KEY_ROOT}:{name}[{tier}]")
    if name in ("camzm", "cammgmp", "uwshcu"):
        tier = ",".join(f"{key}={value}" for key, value in normalized)
        return compile_cam_module_no_ftz(name, src, suffix=f"[{tier}]")
    if _needs_no_fmad(name):
        return _load_module_int_defines_without_fmad(name, src, normalized)
    options = module_options(name) if name == "keps" else ("-std=c++17",)
    mod = cp.RawModule(code=src, options=options, name_expressions=None)
    # The compile notice carries the key the manifest records (tier and
    # fast-libm suffix included); with the bare key a fast integer-tier YSU
    # compile was announced as the ordinary unit (Track 6 audit P2-1).
    tier = ",".join(f"{key}={value}" for key, value in normalized)
    effective_key = _manifest_module_key(f"{MODULE_KEY_ROOT}:{name}[{tier}]", name)
    _compile_observed(mod, effective_key)
    from woof.physics_params import note_compiled
    note_compiled(name, mod)
    from woof.certify.kernel_manifest import record_module
    record_module(effective_key,
                  source=src, options=options, module=mod)
    return mod


def _load_module_int_defines_without_fmad(name: str, src: str, normalized):
    """An integer-define tier of a no-FMA unit: the same literal tuple as
    :func:`_load_module_without_fmad`.

    The breakage this prevents: the gsd_41 MYNN generation compiles
    mynn_pbl through this loader; with the plain tuple NVRTC would contract
    its multiply-adds while the default build (load_module) does not, and
    the two builds of one source would round differently.  The record sits
    beside the compile with the same literal tuple, as the lake's does.
    """
    import cupy as cp
    mod = cp.RawModule(code=src, options=("-std=c++17", "--fmad=false"),
                       name_expressions=None)
    tier = ",".join(f"{key}={value}" for key, value in normalized)
    effective_key = _manifest_module_key(f"{MODULE_KEY_ROOT}:{name}[{tier}]", name)
    _compile_observed(mod, effective_key)
    from woof.physics_params import note_compiled
    note_compiled(name, mod)
    from woof.certify.kernel_manifest import record_module
    record_module(effective_key,
                  source=src, options=("-std=c++17", "--fmad=false"),
                  module=mod)
    return mod
#: The one option tuple of :func:`load_module_unflushed`: no multiply-add
#: contraction and no flush to zero.
UNFLUSHED_OPTIONS = ("-std=c++17", "--fmad=false", "--ftz=false")

#: Units compiled by :func:`load_module_unflushed`, closed and literal.
#: wsm5: the WRF v4.6.1 WSM5 column scheme, graded word for word against
#: WRF's own build (tests/test_wsm5.py), whose trajectories carry subnormal
#: hydrometeor words in the default arithmetic users run, not only under
#: GPUWM_WRF_EXACT=1.
#: gsd_initial_reflectivity: the pinned HRRR helper shares the fork's
#: radar transcription; retain IEEE subnormals in its PSD powers. Strict
#: tests disable contraction; the default numerics policy still permits FMA.
_UNFLUSHED_MODULES = frozenset({"wsm5", "gsd_initial_reflectivity", "flg", "flg_gases", "flg_streams", "flg_column", "flg_driver"})


@cuda_cache(maxsize=None)
def load_module_unflushed(name: str, defines: tuple[tuple[str, int], ...] = ()):
    """Compile a forecast unit unflushed and uncontracted, default-on.

    The breakage this prevents: ``cp.RawModule`` appends ``-ftz=true`` after
    any caller option (and NVRTC 13 refuses the duplicate an explicit
    ``--ftz=false`` would make), so a unit loaded by :func:`load_module` or
    :func:`load_module_int_defines` flushes every subnormal it computes --
    hydrometeor mixing ratios of 1e-40 and the surface increments they
    sediment -- in the default build, and only GPUWM_WRF_EXACT=1 would keep
    WRF's words.  This route hands NVRTC :data:`UNFLUSHED_OPTIONS` directly
    (CuPy injects no ``-ftz`` on it), so the default build and the strict
    build compile the same arithmetic.  ``defines`` is the same validated
    integer tier :func:`load_module_int_defines` takes; the module key
    carries it, and the record sits beside the compile with the same
    expressions.
    """
    import cupy as cp
    from woof import nvrtc_ptx_cache
    from woof.kernel_compile_notice import observe_module_compile

    if name not in _UNFLUSHED_MODULES:
        raise ValueError(
            f"{name!r} is not an unflushed unit; load_module_unflushed "
            f"compiles {sorted(_UNFLUSHED_MODULES)} only")
    normalized = _validated_int_defines(defines)
    source = (module_source_int_defines(name, normalized) if normalized
              else module_source(name))
    tier = ",".join(f"{key}={value}" for key, value in normalized)
    key = _manifest_module_key(
        f"{MODULE_KEY_ROOT}:{name}" + (f"[{tier}]" if tier else ""), name
    )
    options = module_options(name) if name.startswith("flg") else UNFLUSHED_OPTIONS
    from woof import backend
    if backend.active() != "cuda":
        return _translated_module(name, source, key=f"{name}[{tier}]" if tier else name,
                                  options=options)
    with observe_module_compile(key):
        image, _mapping = nvrtc_ptx_cache.compile_using_nvrtc(
            source, options, None, f"{name}.cu")
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    from woof.physics_params import note_compiled
    note_compiled(name, module)
    from woof.certify.kernel_manifest import record_module
    # Record the exact image returned by NVRTC and loaded above.
    from types import SimpleNamespace
    blob = image.encode() if isinstance(image, str) else image
    identity = (SimpleNamespace(cubin=blob) if blob.startswith(b"\x7fELF")
                else SimpleNamespace(ptx=blob))
    record_module(key, source=source, options=options, module=identity)
    return module


@cuda_cache(maxsize=None)
def get_kernel_unflushed(name: str, func: str,
                         defines: tuple[tuple[str, int], ...] = ()):
    """One stable function handle per unflushed-unit symbol and tier."""
    return _watch(load_module_unflushed(name, defines).get_function(func), name, func)


def _validated_int_defines(defines) -> tuple[tuple[str, int], ...]:
    """The integer-tier validation of :func:`load_module_int_defines`."""
    import re
    normalized = tuple((str(key), int(value)) for key, value in defines)
    if normalized != tuple(defines):
        raise TypeError("kernel integer defines must be canonical (str, int) pairs")
    for key, value in normalized:
        if re.fullmatch(r"[A-Z][A-Z0-9_]*", key) is None:
            raise ValueError(f"invalid CUDA preprocessor identifier {key!r}")
        if isinstance(value, bool) or value < 1:
            raise ValueError(
                f"CUDA integer define {key} must be a positive integer")
    return normalized


#: Manifest namespace for the translation units the loaders above compile.
#: Declared below them because the FTZ receipt pins their RawModule lines.
MODULE_KEY_ROOT = "woof.core.kernels"


def _watch(function, name: str, func: str):
    """The handle itself unless a launch observer is attached (woof.core.launch_observer)."""
    from woof.core import launch_observer
    if launch_observer.OBSERVER is None:
        return function
    return launch_observer.observed(function, f"{MODULE_KEY_ROOT}:{name}" if name else MODULE_KEY_ROOT, func)


# Headers that consume the loader integer tier.  pxsfclay's atan header reads the unit's constants, which its prefix defines.
_HEADERS_NEED_INT_DEFINES = frozenset({'goddard', 'cu_osas', 'km5_geometry', 'flg_column', 'flg', 'flg_gases', 'flg_streams', 'cammgmp', 'lin', 'pxsfclay'})

def module_source_int_defines(
        name: str, defines: tuple[tuple[str, int], ...],
        *, prefix: str | None = None, kernel_dir: Path = _KDIR,
        fast_libm: bool | None = None) -> str:
    """The exact source :func:`load_module_int_defines` hands to nvrtc.

    The allow-listed header, when present, goes immediately after the
    preamble, exactly as in :func:`module_source`; for every module absent
    from ``_EXTRA_HEADERS`` the inserted text is empty and the string is
    byte-identical to the pre-hook assembly.
    """
    if prefix is None:
        prefix = "\n".join(f"#define {key} {value}" for key, value in defines)
    if name == "pxsfclay":
        # The unit's constants, as module_source supplies them.
        from woof.core.pxsfclay import source_constant_prefix
        prefix = source_constant_prefix(
            None if Path(kernel_dir).resolve() == _KDIR.resolve()
            else Path(kernel_dir).resolve().parents[1] / "data" / "pxsfclay") + prefix
    if ("THOMPSON_AA_GRAPH_STEP", 1) in defines:
        from woof.core.thompson_f32 import GRAPH_STEP_DEFINE, _inject_graph_dt_override
        return _inject_graph_dt_override(module_source_int_defines(
            name, tuple(d for d in defines if d != GRAPH_STEP_DEFINE), prefix=prefix, kernel_dir=kernel_dir,
            fast_libm=fast_libm))
    time_reversed_upwind_unit(name, defines)
    vinterp_ground_floor_unit(name, defines)
    if name == "smag2d_wfaces":
        # Composed as in module_source: smag2d's tier source, then the route.
        return (module_source_int_defines("smag2d", defines, prefix=prefix,
                                          kernel_dir=kernel_dir)
                + _unit_text(name, kernel_dir))
    if name == "cam3_emissivity" and {'CAM_LONGWAVE_MODE','CAM_SHORTWAVE_MODE'} <= dict(defines).keys():
        from woof.numerics import is_strict
        if not is_strict():
            from woof.core.cam3_fast import fast_source
            # Fast CAM calls CUDA float math. The unused strict binary64
            # header also contains a host-only include, which makes the
            # direct NVRTC cache bypass every lookup.
            from woof.fp32 import OWN_WIDTHS
            return (_preamble(kernel_dir) + prefix + f"\n#define {OWN_WIDTHS[0]} {OWN_WIDTHS[1]}\n"
                    + fast_source(_unit_text(name, kernel_dir)))
    use_fast_libm = _resolve_fast_libm(name, fast_libm)
    if name in ("thompson_column", "rcon", "udm"):
        # This tier sizes the generated header's arrays as well as the unit.
        text = (_extra_header_text(name, kernel_dir, fast_libm=use_fast_libm)
                + _unit_text(name, kernel_dir, fast_libm=use_fast_libm))
        from woof.core import column_workspace
        given = dict(defines)
        if given.get(column_workspace.WORKSPACE_DEFINE):
            # Above 256 levels (3.0.18): the column arrays move to a device
            # workspace; with no such define the string is the shipped one.
            text = column_workspace.to_workspace(
                text, name, int(given[column_workspace.UNITS[name]]))[0]
        return _preamble(kernel_dir) + prefix + "\n" + text
    if name in _HEADERS_NEED_INT_DEFINES:
        from woof.core import column_workspace
        given = dict(defines)
        if (given.get(column_workspace.WORKSPACE_DEFINE)
                and name in column_workspace.FRAME_UNITS):
            return (_preamble(kernel_dir) + prefix + "\n"
                    + column_workspace.unit_to_workspace(
                        _extra_header_text(name, kernel_dir, fast_libm=use_fast_libm)
                        + _unit_text(name, kernel_dir, fast_libm=use_fast_libm),
                        name, int(given[column_workspace.FRAME_UNITS[name]]))[0])
        return (_preamble(kernel_dir) + prefix + "\n" + band_text(
            name, _extra_header_text(name, kernel_dir, fast_libm=use_fast_libm)
            + _unit_text(name, kernel_dir, fast_libm=use_fast_libm), defines))
    source = (_preamble(kernel_dir)
              + _extra_header_text(name, kernel_dir, fast_libm=use_fast_libm)
              + prefix + "\n" + wsm6_open_top_text(name, wsm6_fall_text(name, vinterp_ground_floor_text(name, time_reversed_upwind(name, lift_in_file_limits(
                  acoustic_deep_text(name, _unit_text(name, kernel_dir, fast_libm=use_fast_libm), defines),
                  defines), defines), defines), defines), defines))
    source = band_text(name, source, defines)
    from woof.core.kernel_shape import specialize_source
    source = specialize_source(name, source, tuple(defines))
    given = dict(defines)
    if "GPUWM_COLUMN_WORKSPACE" in given:
        from woof.core import column_workspace
        head = _preamble(kernel_dir)
        if name not in column_workspace.FRAME_UNITS or not source.startswith(head):
            raise ValueError(f"{name} has no column workspace route")
        return head + column_workspace.unit_to_workspace(
            source[len(head):], name,
            int(given[column_workspace.FRAME_UNITS[name]]))[0]
    return source


#: The deepest acoustic tier whose unit keeps ``advance_w_phi_msf_kpar``.
#: The entry shares ``WPHI_MAX_LEV x 32`` floats, and from the 385 tier that
#: is over CUDA's 48 KB, which fails the whole unit.  Asking for it there is
#: refused by name (woof.physics_vertical_contract.ACOUSTIC_KPAR_LABEL).
ACOUSTIC_KPAR_MAX_TIER = 257
_ACOUSTIC_KPAR_GUARD = (
    "#if !(GPUWM_WRF_EXACT || GPUWM_WRF_EXACT_C_BIGSTEP || "
    "GPUWM_WRF_EXACT_C_ADVECTION || GPUWM_WRF_EXACT_C_DIFFUSION || "
    "GPUWM_WRF_EXACT_D_DIAGNOSTICS)\n"
    "// ---- advance_w_phi_msf, level-parallel")


def acoustic_deep_text(name: str, text: str, defines) -> str:
    """``acoustic`` without its level-parallel entry above
    :data:`ACOUSTIC_KPAR_MAX_TIER`; every other text unchanged."""
    if (name != "acoustic"
            or int(dict(defines).get("WPHI_MAX_LEV", 0)) <= ACOUSTIC_KPAR_MAX_TIER):
        return text
    if text.count(_ACOUSTIC_KPAR_GUARD) != 1:
        raise ValueError("acoustic: the level-parallel entry's guard moved")
    return text.replace(_ACOUSTIC_KPAR_GUARD, "#if 0\n" + _ACOUSTIC_KPAR_GUARD.split("\n")[1])


#: The integer tier of a backward integration (dt < 0).  WRF module_advect_em.F
#: multiplies the upwind dissipation of every odd-order flux (flux3, flux5) and
#: the WENO stencil side by ``sign(1,time_step)``, so the dissipation keeps
#: damping in the direction the model integrates.  The digital filter's
#: backward pass (dfi_opt 2 and 3, WRF DFI_BCK) is the only such integration.
#: Without the sign the dissipation amplifies grid-scale noise at the rate it
#: damps it forward: both backward passes tried on real 3 km starts went to
#: not-a-number within 240 s.  The unit's text on disk, and so every forward
#: compile, is unchanged; this tier edits its upwind expressions in memory.
TIME_REVERSED_DEFINE = "GPUWM_ADV_TIME_REVERSED"

#: Each unit's in-memory edits for that tier: (text, replacement, count).  The
#: counts are exact: a unit whose upwind expressions moved stops the compile
#: instead of building a tier with some dissipation left forward-signed.
TIME_REVERSED_UPWIND_EDITS = {
    "advection": (
        # weno_momentum: WRF advect_weno_* test vel*sign(1,time_step) >= 0
        # (horizontal faces) and -vel*sign(1,time_step) >= 0 (vertical).
        ("bool positive = vertical ? -vel >= 0.0f : vel >= 0.0f;",
         "bool positive = vertical ? vel >= 0.0f : -vel >= 0.0f;", 1),
        # weno_scalar (GPUWM_WENO_SCALAR): WRF advect_scalar_weno's same tests.
        ("bool from_left = vertical ? -vel >= 0.0f : vel >= 0.0f;",
         "bool from_left = vertical ? vel >= 0.0f : -vel >= 0.0f;", 1),
        # The exact-C flux5, flux3, flux5v, flux3h and the third-order
        # tier's flux5: sign(1,time_step)*sign(1.,ua).
        ("copysignf(1.0f,vel)", "(-copysignf(1.0f,vel))", 1),
        ("copysignf(1.0f, vel)", "(-copysignf(1.0f, vel))", 4),
        # The default build's flux5, flux3, flux5v, flux3h and the fast
        # shuffle kernels' shfl_flux5 and shfl_flux3h: |vel| is
        # sign(1.,vel)*vel, so the same sign multiplies it.
        ("fabsf(vel)", "(-fabsf(vel))", 6),
    ),
    # WRF advect_scalar_pd (moist_adv_opt 1, the positive-definite transport
    # moist_adv_dfi_opt = 1 selects for the backward pass) carries the same
    # sign(1,time_step) on its flux3 and flux5 dissipation.  pd_flux5,
    # pd_flux3, pd_flux5v and pd_flux3h: the exact-C copysignf forms and the
    # default build's fabsf forms.  The default tier's own unit and the
    # open-edge corrected step (open_pd_fct) are built on this unit's text and
    # take the tier from it.  flux_upwind's donor side follows the signed
    # Courant number (vel*dt) by itself, as WRF's does.
    "pd_advection": (
        # pd_weno_scalar (GPUWM_WENO_SCALAR): WRF advect_scalar_wenopd's
        # vel*sign(1,time_step) >= 0 upwind tests.
        ("bool from_left = vertical ? -vel >= 0.0f : vel >= 0.0f;",
         "bool from_left = vertical ? vel >= 0.0f : -vel >= 0.0f;", 1),
        ("copysignf(1.0f,vel)", "(-copysignf(1.0f,vel))", 1),
        ("copysignf(1.0f, vel)", "(-copysignf(1.0f, vel))", 4),
        ("fabsf(vel)", "(-fabsf(vel))", 4),
    ),
}


def time_reversed_upwind_unit(name: str, defines) -> None:
    """Refuse the backward tier for a unit with no in-memory form of it."""
    if (TIME_REVERSED_DEFINE in {str(key) for key, _ in defines}
            and name not in TIME_REVERSED_UPWIND_EDITS):
        raise ValueError(
            f"{TIME_REVERSED_DEFINE}: kernel unit {name!r} has no backward "
            "(negative time step) form of its upwind dissipation")


def time_reversed_upwind(name: str, text: str, defines) -> str:
    """``text`` with WRF's ``sign(1,time_step) = -1`` on its upwind
    dissipation when ``defines`` asks for the backward tier, else ``text``."""
    if TIME_REVERSED_DEFINE not in {str(key) for key, _ in defines}:
        return text
    time_reversed_upwind_unit(name, defines)
    for old, new, count in TIME_REVERSED_UPWIND_EDITS[name]:
        found = text.count(old)
        if found != count:
            raise ValueError(
                f"{TIME_REVERSED_DEFINE}: expected {count} of {old!r} in kernel "
                f"unit {name!r}, found {found}")
        text = text.replace(old, new)
    return text


#: Level guards a unit defines without ``#ifndef``.  When the caller passes
#: one of these as an integer define (a column deeper than the shipped
#: guard), the unit's own ``#define KEY <n>`` line is dropped so the caller's
#: value stands.  With no such define the source is byte-identical, so every
#: run admitted before compiles exactly what it compiled (refusal audit,
#: 3 Dec 2026).
LIFTABLE_LIMIT_DEFINES = frozenset(("YSU_KMAX", "MSKF_KMAX",
                                    # Thompson fallout capacities above 256
                                    # levels (woof.core.thompson_deep, 3.0.18).
                                    "THOMPSON_KMAX_GENERIC",
                                    "THOMPSON_AA_KMAX_GENERIC"))


def lift_in_file_limits(text: str, defines) -> str:
    keys = {str(key) for key, _ in defines} & LIFTABLE_LIMIT_DEFINES
    if not keys:
        return text
    import re
    for key in sorted(keys):
        text, count = re.subn(r"(?m)^#define " + key + r" \d+[ \t]*$",
                              "/* " + key + ": set by the caller */", text)
        if count != 1:
            raise ValueError(f"expected one in-file #define {key}, found {count}")
    return text


#: ``RunConfig.vinterp_ground_floor`` (the default): the integer define that
#: selects its tier of the WRF-real vertical operator.  The tier is the
#: unit's text edited in memory, as the backward tier above is:
#: vert_interp.cu on disk, and so every module a strict run compiles, is
#: real.exe's stencil byte for byte.  On an isobaric source a level the
#: source places below the ground never enters the quadratic stencil of a
#: target above the ground (the upper parabola alone, as real.exe does
#: wherever the lower one does not fit); a target above the first source
#: level takes no parabola through a ground value closer under that level than
#: half the next gap; and a target whose stencil holds the ground value stays
#: between the two values around it;
#: woof.verify.npref.np_wrf_real_vert_interp is its float64 mirror.
VINTERP_GROUND_FLOOR_DEFINE = "WRF_VI_GROUND_FLOOR"

#: The tier's edits of vert_interp.cu: (text, replacement, count).  The
#: counts are exact, so a unit whose column assembly moved stops the compile
#: instead of building a tier with half the rule.
VINTERP_GROUND_FLOOR_EDITS = (
    # The surface pseudo-level's index in the assembled column (0 when the
    # surface is the column's lowest entry).
    ("    int count = 0;\n    if (m_above > 0) {\n",
     "    int count = 0;\n    int isfc = 0;\n    if (m_above > 0) {\n", 1),
    ("        if (__fsub_rn(ox[count - 1], psfc) < zap_close_levels) --count;\n"
     "        ox[count] = psfc;\n",
     "        if (__fsub_rn(ox[count - 1], psfc) < zap_close_levels) --count;\n"
     "        isfc = count;\n        ox[count] = psfc;\n", 1),
    # A target above the ground never takes the parabola through a level the
    # source placed below the ground.
    ("            bool fits_lower = found - 1 >= 0;\n",
     "            bool fits_lower = found - 1 >= (found >= isfc ? isfc : 0);\n"
     # Above the first source level, no parabola through a ground value that lies close under that level.
     "            if (fits_upper && found == isfc + 1\n"
     "                    && x[isfc] - x[found] < 0.5f * (x[found] - x[found + 1])) fits_lower = false;\n", 1),
    # A parabola through the ground value stays between the values around the target.
    ("                result = __int_as_float(0x7fc00000);  // all_dim >= 3 makes this unreachable.\n"
     "            }\n",
     "                result = __int_as_float(0x7fc00000);  // all_dim >= 3 makes this unreachable.\n"
     "            }\n"
     "            if (found >= isfc - 2 && found <= isfc + 1) {\n"
     "                real low = oy[found] < oy[found + 1] ? oy[found] : oy[found + 1];\n"
     "                real high = oy[found] < oy[found + 1] ? oy[found + 1] : oy[found];\n"
     "                if (result < low) result = low;\n"
     "                if (result > high) result = high;\n"
     "            }\n", 1),
)


def vinterp_ground_floor_unit(name: str, defines) -> None:
    """Refuse the ground-floor tier for a unit other than vert_interp."""
    if (VINTERP_GROUND_FLOOR_DEFINE in {str(key) for key, _ in defines}
            and name != "vert_interp"):
        raise ValueError(
            f"{VINTERP_GROUND_FLOOR_DEFINE}: kernel unit {name!r} has no "
            "ground-floor form; only vert_interp places isobaric levels")


def vinterp_ground_floor_text(name: str, text: str, defines) -> str:
    """``text`` with the ground-floor stencil rule when ``defines`` asks for
    its tier, else ``text`` unchanged."""
    if VINTERP_GROUND_FLOOR_DEFINE not in {str(key) for key, _ in defines}:
        return text
    vinterp_ground_floor_unit(name, defines)
    for old, new, count in VINTERP_GROUND_FLOOR_EDITS:
        found = text.count(old)
        if found != count:
            raise ValueError(
                f"{VINTERP_GROUND_FLOOR_DEFINE}: expected {count} of {old!r} in "
                f"kernel unit {name!r}, found {found}")
        text = text.replace(old, new)
    return text


#: The integer define of WSM6's fallout-measuring tier: the unit also writes,
#: per column, what each species loses by falling out of the levels at and
#: above ``fall_level[col]`` (woof.core.partial_nest_fall).  wsm6.cu on disk,
#: and so every module compiled without the define, is unchanged.
WSM6_FALL_DEFINE = "WSM6_FALL_LEVEL"

#: The tier's edits of wsm6.cu: (text, replacement, count, count in the fast
#: unit, which has a second entry).  No statement of the scheme changes.
WSM6_FALL_EDITS = (
    ("    float *wsb, int ws)\n{\n    float c[WSM6_NCOEF];\n",
     "    float *wsb, int ws, const int *fall_level, const float *fall_mass,\n"
     "    float *fallout)\n{\n    float c[WSM6_NCOEF];\n"
     "    const int kfall = fall_level[col];\n"
     "    float fell_r = 0.0f, fell_s = 0.0f, fell_g = 0.0f, fell_i = 0.0f;\n", 1, 1),
    ("            qrl[k] = wmax(rq1[k] / denk, 0.0f);\n"
     "            qsl[k] = wmax(rq2[k] / denk, 0.0f);\n"
     "            qgl[k] = wmax(rq3[k] / denk, 0.0f);\n",
     "            const float qr0 = qrl[k], qs0 = qsl[k], qg0 = qgl[k];\n"
     "            qrl[k] = wmax(rq1[k] / denk, 0.0f);\n"
     "            qsl[k] = wmax(rq2[k] / denk, 0.0f);\n"
     "            qgl[k] = wmax(rq3[k] / denk, 0.0f);\n"
     "            if (k >= kfall) {\n"
     "                fell_r += fall_mass[k] * (qr0 - qrl[k]);\n"
     "                fell_s += fall_mass[k] * (qs0 - qsl[k]);\n"
     "                fell_g += fall_mass[k] * (qg0 - qgl[k]);\n"
     "            }\n", 1, 1),
    ("        for (int k = 0; k < nz; ++k)\n"
     "            qil[k] = wmax(rq1[k] / denc[k * stride], 0.0f);\n",
     "        for (int k = 0; k < nz; ++k) {\n"
     "            const float qi0 = qil[k];\n"
     "            qil[k] = wmax(rq1[k] / denc[k * stride], 0.0f);\n"
     "            if (k >= kfall) fell_i += fall_mass[k] * (qi0 - qil[k]);\n"
     "        }\n"
     "        fallout[col] = fell_r;\n"
     "        fallout[col + stride] = fell_s;\n"
     "        fallout[col + 2 * stride] = fell_g;\n"
     "        fallout[col + 3 * stride] = fell_i;\n", 1, 1),
    ("    float *ws, int col0)\n",
     "    float *ws, int col0, const int *fall_level, const float *fall_mass,\n"
     "    float *fallout)\n", 1, 1),
    ("int nz, int ny, int nx, float *ws, int col0)\n",
     "int nz, int ny, int nx, float *ws, int col0,\n"
     "    const int *fall_level, const float *fall_mass, float *fallout)\n", 0, 1),
    ("wsb, (int)blockDim.x);\n",
     "wsb, (int)blockDim.x, fall_level, fall_mass, fallout);\n", 1, 2),
)


#: The integer define of the tier a WSM6 band runs.  WRF's nislfv_rain_plm
#: looks for the arrival cell above each level among za(1:km) and finds none
#: for the top two levels when water falls there, so that water is deleted.
#: The tier also looks at za(km+1) and the empty cell above it, which the
#: routine sets up (dza, qa, qmi and qpi at km+1).
WSM6_OPEN_TOP_DEFINE = "WSM6_OPEN_TOP"
WSM6_OPEN_TOP_EDIT = (
    "            for (int kk = kt; kk < km; ++kk)\n"
    "                if (zi[k + 1] <= za[kk]) { kt = kk; break; }\n"
    "            kt = kt - 1;\n",
    "            int kn = km + 1;\n"
    "            for (int kk = kt; kk <= km; ++kk)\n"
    "                if (zi[k + 1] <= za[kk]) { kn = kk; break; }\n"
    "            kt = kn - 1;\n")


#: Two tiers of the WDM units, as WSM6's: what each species loses by falling
#: out of the levels at and above ``fall_level[col]``, and a remap that keeps
#: what falls in a band's top two levels.  WSM3, WSM5 and WSM7 have the first;
#: their remaps keep that water.
BAND_FALL_DEFINE = "BAND_FALL_LEVEL"
BAND_OPEN_TOP_DEFINE = "BAND_OPEN_TOP"

#: ``band_fall_sum``: the column's mass-weighted sum above the level, taken off
#: ``fell`` before a fallout pass and added after it with the sign turned.
#: Rain number falls without the 1/rho its mass has, so what adds up is dz:
#: it is weighted at the density of the level it falls out of.
_BAND_FALL_SUM = (
    "template <class Q, class DEN>\n"
    "__device__ __forceinline__ float band_fall_sum(\n"
    "    Q q, DEN den, const float *mass, int kfall, int nz, bool number)\n"
    "{\n"
    "    float sum = 0.0f;\n"
    "    for (int k = kfall; k < nz; ++k)\n"
    "        sum += mass[k] * q[k] * (number ? den[kfall] / den[k] : 1.0f);\n"
    "    return sum;\n"
    "}\n\n")
_BAND_FALL_ARGS = "const int *fall_level, const float *fall_mass, float *fallout"


def _band_fall(sign: str, *species: tuple[int, str]) -> str:
    return "".join(
        f"        fell[{n}] {sign}= band_fall_sum({q}, den, fall_mass, kfall, nz, "
        f"{'true' if q == 'nr' else 'false'});\n" for n, q in species)


#: The same over a strided field ``a[k*st]``, for units that sum in place.
_BAND_FALL_SUM_AT = (
    "__device__ __forceinline__ float band_fall_sum_at(\n"
    "    const float *q, const float *mass, int kfall, int nz, int st)\n"
    "{\n"
    "    float sum = 0.0f;\n"
    "    for (int k = kfall; k < nz; ++k) sum += mass[k] * q[(size_t)k * st];\n"
    "    return sum;\n"
    "}\n\n")


def _field_fall(sign: str, species) -> str:
    return "".join(
        f"    fallout[col + {n} * ncol] {sign} band_fall_sum_at({q} + col, fall_mass, "
        "fall_level[col], nz, ncol);\n" for n, q in enumerate(species))


#: Lin's working columns count levels from 1.
_LIN_FALLS = ("qrz", "qsz", "qgz", "qiz")


def _column_fall(sign: str, species) -> str:
    return "".join(
        f"  fallout[{n} * ncol] {sign} band_fall_sum({q} + 1, rho + 1, fall_mass, kfall, *kte, "
        "false);\n" for n, q in enumerate(species))


def _wsm_fall_edits(unit, rain, *ice):
    """WSM3, WSM5 and WSM7: ``rain`` falls in one pass and ``ice`` after it."""
    n = len(rain) + len(ice)
    last = tuple(enumerate(ice, len(rain)))
    rain = tuple(enumerate(rain))
    first = "delqrs" if unit == "wsm3" else "delqrs1, delqrs2"
    first += ", delqrs3, delqrs4, unused" if unit == "wsm7" else ""

    def add(sign, species):
        return _band_fall(sign, *species).replace(", den,", ", denc,")
    end = "        const float fallc = (delqi / dz0) / dtcld;\n"
    call = "stride, col);\n"
    return (
        (f"__device__ void {unit}_column_impl(\n",
         _BAND_FALL_SUM + f"__device__ void {unit}_column_impl(\n"),
        ("    const float *__restrict__ coef, float delt, int nz, int stride, int col)\n{\n",
         "    const float *__restrict__ coef, float delt, int nz, int stride, int col,\n"
         f"    {_BAND_FALL_ARGS})\n{{\n    const int kfall = fall_level[col];\n"
         f"    float fell[{n}] = {{{', '.join(['0.0f'] * n)}}};\n"),
        (f"        float {first};\n", add("+", rain) + f"        float {first};\n"),
        ("        const float dz0 = dzc[0];\n",
         add("-", rain) + "        const float dz0 = dzc[0];\n"),
        ("        float delqi;\n", add("+", last) + "        float delqi;\n"),
        (end, add("-", last) + end
         + f"        for (int n = 0; n < {n}; ++n) fallout[col + n * stride] = fell[n];\n"),
        ("    const float *__restrict__ coef, float delt, int nz, int ny, int nx)\n",
         "    const float *__restrict__ coef, float delt, int nz, int ny, int nx,\n"
         f"    {_BAND_FALL_ARGS})\n"),
        (call, call[:-3] + ", fall_level, fall_mass, fallout);\n"),
    )


#: ``unit -> (text, replacement)``: each text stands once in the unit.
BAND_FALL_EDITS = {"wdm6": (
    ("__device__ unsigned int wdm6_column_impl(\n    float *theta, float *qv_g, float *qc_g,"
     " float *qi_g, float *qr_g,\n    float *qs_g, float *qg_g, float *nn_g, float *nc_g,"
     " float *nr_g,\n",
     _BAND_FALL_SUM
     + "__device__ unsigned int wdm6_column_impl(\n    float *theta, float *qv_g, float *qc_g,"
     " float *qi_g, float *qr_g,\n    float *qs_g, float *qg_g, float *nn_g, float *nc_g,"
     " float *nr_g,\n"),
    ("    const Wdm6Ws &ws)\n{\n    if (!isfinite(delt)",
     f"    const Wdm6Ws &ws, {_BAND_FALL_ARGS})\n{{\n"
     "    const int kfall = fall_level[col];\n"
     "    float fell[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
     "    if (!isfinite(delt)"),
    ("        float fall_r_sfc = 0.0f;                   // fall(i,kts,1)\n",
     _band_fall("+", (0, "qr"), (4, "nr"))
     + "        float fall_r_sfc = 0.0f;                   // fall(i,kts,1)\n"),
    ("        float ps_sfc_mass, pg_sfc_mass;\n",
     _band_fall("-", (0, "qr"), (4, "nr")) + _band_fall("+", (1, "qs"), (2, "qg"))
     + "        float ps_sfc_mass, pg_sfc_mass;\n"),
    ("        float fall2_sfc = ps_sfc_mass / delz[0] / dtcld;   // :881-884\n",
     _band_fall("-", (1, "qs"), (2, "qg"))
     + "        float fall2_sfc = ps_sfc_mass / delz[0] / dtcld;   // :881-884\n"),
    ("            float pi_ice = wdm6_sediment_ice(",
     _band_fall("+", (3, "qi")) + "            float pi_ice = wdm6_sediment_ice("),
    ("            float fallc_sfc = pi_ice / delz[0] / dtcld;    // :981-983\n",
     _band_fall("-", (3, "qi"))
     + "        for (int n = 0; n < 5; ++n) fallout[col + n * stride] = fell[n];\n"
     + "            float fallc_sfc = pi_ice / delz[0] / dtcld;    // :981-983\n"),
    ("    unsigned int *count_status, float *ws, int wskp, int col0)\n",
     "    unsigned int *count_status, float *ws, int wskp, int col0,\n"
     f"    {_BAND_FALL_ARGS})\n"),
    ("                     delt, hail_opt, nz, stride, col, lane);\n",
     "                     delt, hail_opt, nz, stride, col, lane,\n"
     "                     fall_level, fall_mass, fallout);\n"),
), "wdm5": (
    ("__device__ unsigned int wdm5_column_impl(\n",
     _BAND_FALL_SUM + "__device__ unsigned int wdm5_column_impl(\n"),
    ("    float delt, int nz, int stride, int col)\n{\n    if (!isfinite(delt)",
     f"    float delt, int nz, int stride, int col, {_BAND_FALL_ARGS})\n{{\n"
     "    const int kfall = fall_level[col];\n"
     "    float fell[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
     "    if (!isfinite(delt)"),
    ("        float fall_r = 0.0f;                           // fall(i,1,1)\n",
     _band_fall("+", (0, "qr"), (3, "nr"))
     + "        float fall_r = 0.0f;                           // fall(i,1,1)\n"),
    ("        float delqrs2 = wdm5_sediment_snow<WDM5_KMAX>(\n",
     _band_fall("-", (0, "qr"), (3, "nr")) + _band_fall("+", (1, "qs"))
     + "        float delqrs2 = wdm5_sediment_snow<WDM5_KMAX>(\n"),
    ("        float fall_s = delqrs2 / delz[0] / dtcld;     // :781\n",
     _band_fall("-", (1, "qs"))
     + "        float fall_s = delqrs2 / delz[0] / dtcld;     // :781\n"),
    ("        float delqi = wdm_sediment_ice<WDM5_KMAX>(",
     _band_fall("+", (2, "qi")) + "        float delqi = wdm_sediment_ice<WDM5_KMAX>("),
    ("        float fall_c = delqi / delz[0] / dtcld;       // :865\n",
     _band_fall("-", (2, "qi"))
     + "        for (int n = 0; n < 4; ++n) fallout[col + n * stride] = fell[n];\n"
     + "        float fall_c = delqi / delz[0] / dtcld;       // :865\n"),
    ("    float delt, int nz, int ny, int nx, unsigned int *count_status)\n",
     "    float delt, int nz, int ny, int nx, unsigned int *count_status,\n"
     f"    {_BAND_FALL_ARGS})\n"),
    ("        delt, nz, stride, col);\n",
     "        delt, nz, stride, col, fall_level, fall_mass, fallout);\n"),
), "wdm7": (
    ("__device__ unsigned int wdm6_column_impl(\n",
     _BAND_FALL_SUM + "__device__ unsigned int wdm6_column_impl(\n"),
    ("    float delt, int hail_opt, int nz, int stride, int col)\n{\n",
     "    float delt, int hail_opt, int nz, int stride, int col,\n"
     f"    {_BAND_FALL_ARGS})\n{{\n"
     "    const int kfall = fall_level[col];\n"
     "    float fell[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"),
    ("        float fall_r_sfc = 0.0f;                   // fall(i,kts,1)\n",
     _band_fall("+", (0, "qr"), (5, "nr"))
     + "        float fall_r_sfc = 0.0f;                   // fall(i,kts,1)\n"),
    ("        float ps_sfc_mass, pg_sfc_mass;\n",
     _band_fall("-", (0, "qr"), (5, "nr"))
     + _band_fall("+", (1, "qs"), (2, "qg"), (3, "qh"))
     + "        float ps_sfc_mass, pg_sfc_mass;\n"),
    ("                        / delz[0] / dtcld;                  // wdm7:897\n",
     "                        / delz[0] / dtcld;                  // wdm7:897\n"
     + _band_fall("-", (1, "qs"), (2, "qg"), (3, "qh"))),
    ("            float pi_ice = wdm6_sediment_ice(",
     _band_fall("+", (4, "qi")) + "            float pi_ice = wdm6_sediment_ice("),
    ("            float fallc_sfc = pi_ice / delz[0] / dtcld;    // :981-983\n",
     _band_fall("-", (4, "qi"))
     + "        for (int n = 0; n < 6; ++n) fallout[col + n * stride] = fell[n];\n"
     + "            float fallc_sfc = pi_ice / delz[0] / dtcld;    // :981-983\n"),
    ("    float delt, int nz, int ny, int nx, unsigned int *count_status)\n",
     "    float delt, int nz, int ny, int nx, unsigned int *count_status,\n"
     f"    {_BAND_FALL_ARGS})\n"),
    ("                     effc, effi, effs, delt, 0, nz, stride, col);\n",
     "                     effc, effi, effs, delt, 0, nz, stride, col,\n"
     "                     fall_level, fall_mass, fallout);\n"),
), "wsm3": _wsm_fall_edits("wsm3", ("qrs",), "qci"),
    "wsm5": _wsm_fall_edits("wsm5", ("qrl", "qsl"), "qil"),
    "wsm7": _wsm_fall_edits("wsm7", ("qrl", "qsl", "qgl", "qhl"), "qil"),
    "lin": (
        ("__device__ void lin_clphy1d(", _BAND_FALL_SUM + "__device__ void lin_clphy1d("),
        ("const int *kts, const int *kte, const int *i, const int *j)\n{\n",
         "const int *kts, const int *kte, const int *i, const int *j,\n"
         "    int kfall, const float *fall_mass, float *fallout, int ncol)\n{\n"),
        ("    L_54:\n    ;\n\n  }\n  t_del_tv = 0.0f;\n",
         "    L_54:\n    ;\n\n  }\n" + _column_fall("=", _LIN_FALLS) + "  t_del_tv = 0.0f;\n"),
        ("  L_89:\n  ;\n\n", "  L_89:\n  ;\n\n" + _column_fall("-=", _LIN_FALLS)),
        ("    float dt, int nz, int ncol) {\n",
         f"    float dt, int nz, int ncol, {_BAND_FALL_ARGS}) {{\n"),
        ("&svp1,&svp2,&svp3,&svpt0,&kts,&kte,&i,&j);\n",
         "&svp1,&svp2,&svp3,&svpt0,&kts,&kte,&i,&j,\n"
         "        fall_level[col],fall_mass,fallout+col,ncol);\n"),
    ), "sbu_ylin": (
        ('extern "C" __global__ void sbu_ylin_column(\n',
         _BAND_FALL_SUM_AT + 'extern "C" __global__ void sbu_ylin_column(\n'),
        ("        float dt, int nz, int ny, int nx)\n{\n    const int ncol = ny * nx;\n",
         f"        float dt, int nz, int ny, int nx,\n        {_BAND_FALL_ARGS})\n{{\n"
         "    const int ncol = ny * nx;\n"),
        ("    float pptrain = 0.0f, pptsnow = 0.0f, pptice = 0.0f;\n",
         _field_fall("=", ("qr", "qs", "qi"))
         + "    float pptrain = 0.0f, pptsnow = 0.0f, pptice = 0.0f;\n"),
        ("    // ---- :747-1444 microphysical processes, level by level",
         _field_fall("-=", ("qr", "qs", "qi"))
         + "    // ---- :747-1444 microphysical processes, level by level"),
    ), "gsfcgce": (
        ('extern "C" __global__ void gsfcgce_column(\n',
         _BAND_FALL_SUM_AT + 'extern "C" __global__ void gsfcgce_column(\n'),
        ("    const int nz, const int ny, const int nx)\n{\n"
         "    const int col = blockIdx.x * blockDim.x + threadIdx.x;\n"
         "    if (col >= ny * nx) return;\n    const int j = col / nx;\n"
         "    const int i = col - j * nx;\n\n"
         "    // ================= fall_flux (module_mp_gsfcgce.F:449-829) ============\n",
         f"    const int nz, const int ny, const int nx,\n    {_BAND_FALL_ARGS})\n{{\n"
         "    const int col = blockIdx.x * blockDim.x + threadIdx.x;\n"
         "    if (col >= ny * nx) return;\n    const int j = col / nx;\n"
         "    const int i = col - j * nx;\n    const int ncol = ny * nx;\n"
         + _field_fall("=", ("qr", "qs", "qg", "qi"))
         + "\n    // ================= fall_flux (module_mp_gsfcgce.F:449-829) ============\n"),
        ("    // ================= saticel_s (module_mp_gsfcgce.F:1531-2861) ==========\n",
         _field_fall("-=", ("qr", "qs", "qg", "qi"))
         + "    // ================= saticel_s (module_mp_gsfcgce.F:1531-2861) ==========\n"),
    ), "gsfcgce4ice": (
        ('extern "C" __global__ void gsfc4ice_column(\n',
         _BAND_FALL_SUM_AT + 'extern "C" __global__ void gsfc4ice_column(\n'),
        ("    float dt, float dx, int itimestep, int refl_due, int nz, int ncol)\n",
         "    float dt, float dx, int itimestep, int refl_due, int nz, int ncol,\n"
         f"    {_BAND_FALL_ARGS})\n"),
        ("    float pptrain = 0.f, pptsnow = 0.f, pptgraul = 0.f, ppthail = 0.f,\n",
         _field_fall("=", ("qr", "qs", "qg", "qh", "qi"))
         + "    float pptrain = 0.f, pptsnow = 0.f, pptgraul = 0.f, ppthail = 0.f,\n"),
        ("    snowncv[col] = pptsnow;\n",
         _field_fall("-=", ("qr", "qs", "qg", "qh", "qi")) + "    snowncv[col] = pptsnow;\n"),
    ),
}
_WDM_OPEN_TOP = (
    "        for (int kk = kt; kk < nz; ++kk) {\n"
    "            if (zi[k + 1] <= za[kk]) { kt = kk; break; }\n"
    "        }\n",
    "        int kn = nz + 1;\n"
    "        for (int kk = kt; kk <= nz; ++kk) {\n"
    "            if (zi[k + 1] <= za[kk]) { kn = kk; break; }\n"
    "        }\n"
    "        kt = kn;\n")

#: Schemes whose loops never let the last level fall.  Milbrandt-Yau reads the
#: level above each one, which is empty over the last.
_MY2_OPEN_TOP = (
    ("    float VVQ[KMAX];\n    float VVN[KMAX];\n",
     "    float VVQ[KMAX + 1];\n    float VVN[KMAX + 1];\n"),
    ("    for (int k = 0; k < nz; ++k) { VVQ[k] = 0.0f; VVN[k] = 0.0f; }\n",
     "    for (int k = 0; k <= nz; ++k) { VVQ[k] = 0.0f; VVN[k] = 0.0f; }\n"),
    ("            size_t o = (size_t)k * st, o1 = (size_t)(k + 1) * st;\n",
     "            size_t o = (size_t)k * st;\n"
     "            size_t o1 = k + 1 < nz ? (size_t)(k + 1) * st : o;\n"
     # A level's loss is divided by the gap above it: at the top the gap that
     # goes on with the stretching of the two below.  The closed fallout of
     # upstream 1.2.13 divides by the level's own thickness and needs none.
     "#ifdef MY2_CLOSED_FALL\n            float dtk = dtx;\n#else\n"
     "            float dtk = k + 1 < nz || k == 0 ? dtx : dtx * (iDZ[o] / iDZ[o - st]);\n#endif\n"),
    ("            QX[o] = QX[o] + dtx * iDE[o]\n", "            QX[o] = QX[o] + dtk * iDE[o]\n"),
    ("            NX[o] = NX[o] + dtx\n", "            NX[o] = NX[o] + dtk\n"),
    ("NX[o] = fmaxf(epsN, NX[(size_t)kk * st]);",
     "NX[o] = fmaxf(epsN, kk < nz ? NX[(size_t)kk * st] : 0.0f);"),
    ("    int k = ktop_sedi;\n", "    int k = ktop_sedi + 1;\n"),
)
#: ``unit -> (text, replacement)`` of the tier, as in :data:`BAND_FALL_EDITS`.
BAND_OPEN_TOP_EDITS = {
    **{unit: (_WDM_OPEN_TOP,) for unit in ("wdm5", "wdm6", "wdm7")},
    "milbrandt2": _MY2_OPEN_TOP,
    "lin": tuple((f"      {name} = (*kte) + (-1);\n", f"      {name} = (*kte);\n")
                 for name in ("D_5749", "D_5773", "D_5799", "D_5824")),
    "sbu_ylin": (("            for (int k = 0; k <= kte - 1; ++k) {\n",
                  "            for (int k = 0; k <= kte; ++k) {\n"),),
    "gsfcgce": (("        for (int k = 0; k < nz - 1; ++k) {\n",
                 "        for (int k = 0; k < nz; ++k) {\n"),),
    "gsfcgce4ice": (("        for (int k = 0; k <= kte - 1; ++k) {\n",
                     "        for (int k = 0; k <= kte; ++k) {\n"),),
}


def band_tiers(fallout, open_top) -> tuple:
    """A partial-depth band's defines (:mod:`woof.core.partial_nest_fall`)."""
    return ((((BAND_FALL_DEFINE, 1),) if fallout is not None else ())
            + (((BAND_OPEN_TOP_DEFINE, 1),) if open_top else ()))


#: The Lin unit's WRF-Chem variant (the define LIN_WETSCAV): the kernel ``lin_column_wet`` also writes the five
#: wet-scavenging planes lin_et_al fills in a WRF-Chem build (qlsink, precr, preci, precs, precg,
#: phys/module_mp_lin.F), and its plain species clamps amax1(0.0, q) keep a -0.0 q as gfortran -O0 does (the variable
#: on equality), which the fluxes rho*vt*q read.  Without the define the unit's text is untouched.
LIN_WETSCAV_DEFINE = "LIN_WETSCAV"
_LIN_WET_BLOCK = """    if (wet) {
        // WRF-Chem's wet-scavenging inputs (module_mp_lin.F lin_et_al, the qlsink/precr/preci/precs/precg block,
        // before ql is updated): qlsink = -preclw/ql where ql > 1e-20, else 0; the fallout fluxes of rain, ice,
        // snow and graupel.  Five (nz, ncol) planes.
        const long n = (long)nz * ncol;
        for (int k=1; k<=nz; ++k) {
            int at=(k-1)*ncol+col;
            float ql0=qc[at];
            wet[at] = ql0>1.e-20f ? lin_div(-preclw[k], ql0) : 0.f;
            wet[n+at]=precrz[k]; wet[2*n+at]=preciz[k]; wet[3*n+at]=precsz[k]; wet[4*n+at]=precgz[k];
        }
    }
"""
_LIN_MAXC = """// amax1(0.0, q) of a plain species q: gfortran -O0 returns the variable on equality (amax1(0.0, -0.0) is -0.0,
// checked with gfortran 13.3, the oracle's compiler).
// A bitwise select, so that no compiler turns it into a max that drops the zero's sign (Metal's did).
__device__ float lin_maxc(float variable, float constant) {
    const int pick = constant > variable;
    return __int_as_float((__float_as_int(constant) & -pick) | (__float_as_int(variable) & (pick - 1)));
}
"""


def lin_wetscav_text(name: str, text: str, defines) -> str:
    """The Lin unit's text for the LIN_WETSCAV variant (:data:`LIN_WETSCAV_DEFINE`) and, in a GPUWM_WRF_EXACT=1
    process, with WRF's signed-zero clamps (:func:`_lin_clamps`); else ``text`` unchanged."""
    if name != "lin":
        return text
    from woof.wrf_exact import ENABLED
    wet = LIN_WETSCAV_DEFINE in {str(k) for k, _ in defines}
    if not (wet or ENABLED):
        return text
    text = _lin_clamps(text)
    if not wet:
        return text

    def once(text, old, new):
        if text.count(old) != 1:
            raise ValueError(f"{LIN_WETSCAV_DEFINE}: expected one {old!r} in the Lin unit, found {text.count(old)}")
        return text.replace(old, new)
    text = once(text, 'extern "C" __global__ void lin_column(', 'extern "C" __global__ void lin_column_wet(')
    text = once(text, "    float dt, int nz, int ncol", "    float dt, int nz, int ncol, float* wet")
    return once(text, "    for (int k=1; k<=nz; ++k) {\n        int at=(k-1)*ncol+col;\n        th[at]=thz[k];",
                _LIN_WET_BLOCK + "    for (int k=1; k<=nz; ++k) {\n        int at=(k-1)*ncol+col;\n        th[at]=thz[k];")


def _lin_clamps(text: str) -> str:
    """The Lin unit with its eight plain species clamps amax1(0.0, q) (module_mp_lin.F:615-620 and the
    sedimentation's qi, qs, qg) keeping a -0.0 q, as gfortran -O0 does: WRF's words, zero signs included.  Fast and
    default numerics keep the unit's own text."""
    import re

    # the eight plain species clamps (module_mp_lin.F:615-620 and the sedimentation's qi, qs, qg)
    text, n = re.subn(r"((M_\d+) = 0\.0f;\n\s*(D_\d+) = q(?:l|i|s|r|g)z\[\(long long\) k\];\n\s*\2 = )lin_max\(\3, \2\);",
                      r"\1lin_maxc(\3, \2);", text)
    if n != 8:
        raise ValueError(f"{LIN_WETSCAV_DEFINE}: expected the eight plain species clamps, found {n}")
    if text.count("__device__ float lin_ggamma(") != 1:
        raise ValueError("the Lin unit's lin_ggamma is not where the clamps' helper goes")
    return text.replace("__device__ float lin_ggamma(", _LIN_MAXC + "__device__ float lin_ggamma(")


def band_text(name: str, text: str, defines) -> str:
    """``text`` with the band tiers that ``defines`` asks for, else unchanged (and the Lin unit's LIN_WETSCAV
    variant, :func:`lin_wetscav_text`, after them)."""
    return lin_wetscav_text(name, _band_text(name, text, defines), defines)


def _band_text(name: str, text: str, defines) -> str:
    asked = {str(key) for key, _ in defines} & {BAND_FALL_DEFINE, BAND_OPEN_TOP_DEFINE}
    if not asked:
        return text
    edits = ()
    for tier, table in ((BAND_FALL_DEFINE, BAND_FALL_EDITS), (BAND_OPEN_TOP_DEFINE, BAND_OPEN_TOP_EDITS)):
        if tier in asked:
            if name not in table:
                raise ValueError(f"{tier}: not a tier of kernel unit {name!r}")
            edits += table[name]
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"{sorted(asked)}: expected one {old!r} in kernel unit "
                             f"{name!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


def wsm6_open_top_text(name: str, text: str, defines) -> str:
    """``text`` with a remap that keeps the water in its top two levels when
    ``defines`` asks for the tier, else ``text`` unchanged."""
    if WSM6_OPEN_TOP_DEFINE not in {str(key) for key, _ in defines}:
        return text
    old, new = WSM6_OPEN_TOP_EDIT
    if name != "wsm6" or text.count(old) != 1:
        raise ValueError(f"{WSM6_OPEN_TOP_DEFINE}: kernel unit {name!r} has no such remap")
    return text.replace(old, new)


def wsm6_fall_text(name: str, text: str, defines, *, fast: bool = False) -> str:
    """``text`` with its fallout measured when ``defines`` asks for the tier,
    else ``text`` unchanged."""
    if WSM6_FALL_DEFINE not in {str(key) for key, _ in defines}:
        return text
    if name != "wsm6":
        raise ValueError(f"{WSM6_FALL_DEFINE}: kernel unit {name!r} measures no fallout")
    for old, new, plain, in_fast in WSM6_FALL_EDITS:
        found, count = text.count(old), in_fast if fast else plain
        if found != count:
            raise ValueError(f"{WSM6_FALL_DEFINE}: expected {count} of {old!r} in kernel "
                             f"unit {name!r}, found {found}")
        text = text.replace(old, new)
    return text


@cuda_cache(maxsize=None)
def get_kernel(name: str, func: str, shape: tuple[int, int, int] = ()):
    """Return one stable function per symbol and optional (nz, ny, nx)."""
    if shape:
        from woof.core.kernel_shape import shape_defines
        defines = shape_defines(name, func, shape)
        if defines:
            return get_kernel_int_defines(name, func, defines)
    if diffusion_kernel(name, func) and func in _DIFFUSION_FUNCTIONS.get(name, ()):
        return _load_diffusion_module(name).get_function(func)
    return _watch(load_module(name).get_function(func), name, func)


@cuda_cache(maxsize=None)
def get_kernel_int_defines(
        name: str, func: str, defines: tuple[tuple[str, int], ...],
        shape: tuple[int, int, int] = ()):
    """Return a cached kernel compiled with validated integer definitions."""
    if shape:
        from woof.core.kernel_shape import shape_defines
        defines = defines + shape_defines(name, func, shape)
    if diffusion_kernel(name, func) and func in _DIFFUSION_FUNCTIONS.get(name, ()):
        # Validate through the same public loader before selecting a tier.
        # The tier loader's validation remains the sole definition contract.
        if defines != tuple((str(key), int(value)) for key, value in defines):
            raise TypeError("kernel integer defines must be canonical (str, int) pairs")
        import re
        for key, value in defines:
            if re.fullmatch(r"[A-Z][A-Z0-9_]*", key) is None or isinstance(value, bool) or value < 1:
                raise ValueError(f"invalid CUDA integer define {key}={value!r}")
        return _load_diffusion_module(name, defines).get_function(func)
    return _watch(load_module_int_defines(name, defines).get_function(func), name, func)


def _compile_observed(module, module_key: str) -> None:
    """Compile ``module``, telling a watching run when it really compiled.

    :func:`woof.kernel_compile_notice.observe_module_compile` costs nothing
    when no run is watching; when one is, a module that wrote to the kernel
    cache (a compile, not a cache load) is published as progress.
    """
    from woof.kernel_compile_notice import observe_module_compile
    with observe_module_compile(module_key):
        module.compile()


def compile_module_no_ftz(name: str, src: str, options=None):
    """Column probes share E's direct cache and compiler receipt site."""
    if options is not None and set(options) != set(module_options("nsas")):
        raise ValueError("NSAS probes require the scheme compiler options to preserve subnormals and operation order")
    return compile_noftz_module(
        "nsas", src, f"{MODULE_KEY_ROOT}:{name}")
def _load_module_no_ftz(name: str, src: str):
    """Strict KSAS oracle probes use the same direct compiler as the scheme."""
    return compile_noftz_module("sas", src, f"{MODULE_KEY_ROOT}:{name}")


def kernel_local_size_bytes(function) -> int:
    """Read the actual driver frame from RawKernel or direct-NVRTC Function."""
    attributes = getattr(function, "attributes", None)
    if attributes is not None:
        return int(attributes["local_size_bytes"])
    from cupy.cuda import driver
    return int(driver.funcGetAttribute(
        driver.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function.ptr))


def compile_wdm5_no_ftz(source: str, module_key: str):
    """WDM5 column mutation control through the shared direct compiler.

    Named apart from :func:`compile_no_ftz`: sharing that name, this later
    definition replaced ACM2's keyword loader and every ACM2 compile raised
    TypeError ('filename').
    """
    return compile_noftz_module("wdm5", source, module_key)
@cuda_cache(maxsize=None)
def load_module_no_ftz(name: str, *, no_fmad: bool = False):
    """Shared direct NVRTC route retaining subnormal operands and results."""
    import cupy as cp
    from woof import nvrtc_ptx_cache as compiler
    from woof.certify.kernel_manifest import record_module
    from woof.kernel_compile_notice import observe_module_compile
    from woof.wrf_exact import ENABLED, effective_options
    source = module_source(name)
    options = ("-std=c++17", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
    if no_fmad:
        options += ("--fmad=false",)
    if ENABLED:
        options = effective_options(options)
    effective_key = _manifest_module_key(f"{MODULE_KEY_ROOT}:{name}", name)
    with observe_module_compile(effective_key):
        binary, _ = compiler.compile_using_nvrtc(source, options, None, name + ".cu")
        module = cp.cuda.function.Module()
        module.load(binary.encode() if isinstance(binary, str) else binary)
    record_module(effective_key, source=source,
                  options=options, module=None)
    return module


# DFI shares the same direct NVRTC cache and subnormal-preserving image.
compile_module_preserving_subnormals = compile_ishmael_no_ftz


# Watched modules: while a launch observer is attached (woof.core.launch_observer),
# the module loaders hand out modules whose function handles report each launch,
# so callers that fetch handles themselves are seen as get_kernel's are.  With
# the slot empty each loader returns its cached module itself.
def _mode_split_cache(cached, *, observe: bool = False):
    """Split a ``@cuda_cache`` factory into ordinary vs ``fast_libm`` caches.

    Preserves ``cuda_cache_parameters``, ``__wrapped__`` (with the exact public
    signature), ``cache_clear``, and combined ``cache_info``, while binding
    ``_CAPTURED_FAST_LIBM`` so mid-compile env flips cannot contaminate a cache
    entry (TOCTOU-proof).
    """
    import functools
    from collections import namedtuple

    _CacheInfo = namedtuple("CacheInfo", ("hits", "misses", "maxsize", "currsize"))
    raw_factory = getattr(cached, "__wrapped__", cached)
    params = getattr(cached, "cuda_cache_parameters", {"maxsize": None, "stream": False, "ready": False})

    @cuda_cache(**params)
    def _fast_cached(*args, **kwargs):
        token = _CAPTURED_FAST_LIBM.set(True)
        try:
            return raw_factory(*args, **kwargs)
        finally:
            _CAPTURED_FAST_LIBM.reset(token)

    @functools.wraps(raw_factory)
    def wrapper(name, *args, **kwargs):
        use_fast = _resolve_fast_libm(name)
        if use_fast:
            result = _fast_cached(name, *args, **kwargs)
        else:
            token = _CAPTURED_FAST_LIBM.set(False)
            try:
                result = cached(name, *args, **kwargs)
            finally:
                _CAPTURED_FAST_LIBM.reset(token)
        if observe:
            from woof.core import launch_observer
            if launch_observer.OBSERVER is not None:
                obs_key = _manifest_module_key(f"{MODULE_KEY_ROOT}:{name}", name, fast_libm=use_fast)
                return launch_observer.observed_module(result, obs_key)
        return result

    def _clear():
        cached.cache_clear()
        _fast_cached.cache_clear()

    def _info():
        a = cached.cache_info()
        b = _fast_cached.cache_info()
        return _CacheInfo(a.hits + b.hits, a.misses + b.misses, a.maxsize, a.currsize + b.currsize)

    wrapper.cache_clear = _clear
    wrapper.cache_info = _info
    wrapper.cuda_cache_parameters = dict(params)
    wrapper.__wrapped_loader__ = cached
    wrapper.__wrapped__ = raw_factory
    return wrapper


load_module = _mode_split_cache(load_module, observe=True)
load_module_int_defines = _mode_split_cache(load_module_int_defines, observe=True)
load_module_unflushed = _mode_split_cache(load_module_unflushed, observe=True)
load_module_no_ftz = _mode_split_cache(load_module_no_ftz, observe=True)
get_kernel = _mode_split_cache(get_kernel, observe=False)
get_kernel_int_defines = _mode_split_cache(get_kernel_int_defines, observe=False)
get_kernel_unflushed = _mode_split_cache(get_kernel_unflushed, observe=False)
