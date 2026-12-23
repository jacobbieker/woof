#!/usr/bin/env bash
# Build the E3SM v3.2.0 MPAS-Ocean forward-step oracle: one split step
# (ocn_time_integrator_split, ocn_time_integrator_split_ab2 or the
# split-implicit ocn_time_integrator_si) and ocn_meshCreate alone
# (run_split_step_{r8,r4} INPUT OUTPUT [mesh]).
#
#   bash tools/e3sm_ocean_oracle/build.sh E3SM_SOURCE_ROOT BUILD_DIR
#
# E3SM_SOURCE_ROOT is an E3SM tree at tag v3.2.0
# (648b167b7f95267a159a9fdee25faf604c2bfc4f); every file used is checked
# against SOURCES.sha256 before anything is built (a sparse checkout of
# components/mpas-ocean/src, components/mpas-framework/src and share/util
# is enough).
#
# - The ocean core's Registry.xml goes through the C preprocessor as E3SM's
#   build runs it (cpp -P -traditional -DEXCLUDE_INIT_MODE) and through the
#   framework's registry parser (tools/registry and ezxml, compiled here with
#   the C compiler), which writes the config_*.inc files mpas_ocn_config.F
#   includes.  registry_defaults.py reads the same processed registry into
#   woof/hex/mpas_ocean_e3sm/data/registry-defaults.json.
# - The framework's kind types, constants, hash, sort and operators, E3SM's
#   shr_kind_mod and shr_const_mod, and the ocean's forward-mode modules in
#   the order below are compiled verbatim with E3SM's ocean cpp switches
#   (MPAS_ESM_SHR_CONST, CORE_OCEAN, EXCLUDE_INIT_MODE; no _MPI, no
#   MPAS_OPENACC) at RKIND 8 (E3SM's ocean is double precision), and once
#   more at RKIND 4 (-DSINGLE_PRECISION, the framework's own switch) without
#   the split-implicit step, which does not compile there.
# - The rest of the framework is the v8.4.2 oracle's stubs.F90 (pools,
#   timekeeping, logging: no arithmetic); stubs_e3sm.F90 adds the stream
#   manager, forcing and global-sum stand-ins E3SM's routines name (with
#   the split-implicit step's one-rank reproducible sum and MPI_Allreduce,
#   mpif.h here; the LAPACK its 'ras' preconditioner calls is lapack/), and
#   stubs_unported.F90 the modules not compiled (CVMix without CVMIX_SOURCE, GOTM, the BGC tracer
#   groups, self-attraction and loading, vertical remapping), each refusing
#   when its option is on.
# - gfortran -O0 -ffp-contract=off; the objects must contain no FMA
#   instruction (checked with objdump when it is present).  On a host whose
#   libm is not glibc the oracle links tools/oracle_libm's transcriptions,
#   as the v8.4.2 oracle does (TOOLCHAIN.txt records which).
#
# With PPR_ROOT set to a checkout of https://github.com/dengwirda/PPR at
# 3c2246463d5de14f492139987bd84978b84e86ea (E3SM's submodule; its licence
# keeps it out of this repository), the RKIND 8 oracle compiles E3SM's own
# mpas_ocn_vertical_regrid.F and mpas_ocn_vertical_remap.F on it in place of
# their stand-in.
#
# With CVMIX_SOURCE set to the src/shared of https://github.com/CVMix/CVMix-src
# at 52aac958e05cdb2471dc73f9ef7fb4e816c550f2 (E3SM's submodule;
# CVMIX_SOURCES.sha256), the RKIND 8 oracle compiles it and E3SM's own
# mpas_ocn_vmix_cvmix.F in place of their stand-in.
#
# With GOTM_SOURCE set to a checkout of https://github.com/E3SM-Project/GOTMcode
# at cbdc189c27335be253bc0b9f2bde359a3586c9bf (E3SM's submodule; GPL;
# GOTM_SOURCES.sha256), the RKIND 8 oracle compiles its turbulence library and
# E3SM's own mpas_ocn_vmix_gotm.F in place of their stand-in.  Do not pass that
# binary on under other terms than the GPL's.
#
# gfortran, cpp and the C compiler are the mpas-oracle pixi environment's
# unless GFORTRAN / CPP / CC name others.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "usage: build.sh E3SM_SOURCE_ROOT BUILD_DIR" >&2
    exit 2
fi
e3sm=$(cd "$1" && pwd)
ppr=${PPR_ROOT:+$(cd "${PPR_ROOT}" && pwd)}
cvmix=${CVMIX_SOURCE:+$(cd "${CVMIX_SOURCE}" && pwd)}
gotm=${GOTM_SOURCE:+$(cd "${GOTM_SOURCE}" && pwd)}
mkdir -p "$2"
build_dir=$(cd "$2" && pwd)
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
v842_dir="${script_dir}/../mpas_ocean_oracle"
read -r -a fc <<< "${GFORTRAN:-gfortran}"
read -r -a cpp <<< "${CPP:-cpp}"
read -r -a cc <<< "${CC:-gcc}"

if command -v sha256sum >/dev/null; then sha=(sha256sum); else sha=(shasum -a 256); fi
( cd "${e3sm}" && grep -v '^#' "${script_dir}/SOURCES.sha256" | "${sha[@]}" -c --quiet - ) || {
    echo "an E3SM source differs from SOURCES.sha256; refusing to build" >&2
    exit 3
}

if [[ -n ${ppr} ]]; then
    found=$( ( export LC_ALL=C; cd "${ppr}/src" && cat *.f90 ) | "${sha[@]}" | cut -d' ' -f1)
    if [[ ${found} != 2f3bd58fc5a699335fb2454c2686bd8bb54734227b6bda91f7d71c01a7cfced1 ]]; then
        echo "PPR_ROOT's src/*.f90 are not those of PPR's commit 3c224646; refusing to build" >&2
        exit 3
    fi
fi

if [[ -n ${cvmix} ]]; then
    ( cd "${cvmix}" && grep -v '^#' "${script_dir}/CVMIX_SOURCES.sha256" | "${sha[@]}" -c --quiet - ) || {
        echo "a CVMix source differs from CVMIX_SOURCES.sha256; refusing to build" >&2
        exit 3
    }
fi

if [[ -n ${gotm} ]]; then
    ( cd "${gotm}" && grep -v '^#' "${script_dir}/GOTM_SOURCES.sha256" | "${sha[@]}" -c --quiet - ) || {
        echo "a GOTM source differs from GOTM_SOURCES.sha256; refusing to build" >&2
        exit 3
    }
fi

framework="${e3sm}/components/mpas-framework/src"
ocean="${e3sm}/components/mpas-ocean/src"

# the registry: the processed XML and the config include files
reg="${build_dir}/registry"
rm -rf "${reg}" && mkdir -p "${reg}/inc"
( cd "${reg}"
  "${cc[@]}" -O0 -c "${framework}/external/ezxml/ezxml.c" -o ezxml.o
  for unit in parse dictionary gen_inc fortprintf utility; do
      "${cc[@]}" -O0 -I"${framework}/external/ezxml" -c "${framework}/tools/registry/${unit}.c" -o "${unit}.o"
  done
  "${cc[@]}" -o parse parse.o dictionary.o gen_inc.o fortprintf.o utility.o ezxml.o
  ( cd "${ocean}" && "${cpp[@]}" -P -traditional -DEXCLUDE_INIT_MODE Registry.xml ) > Registry_processed.xml
  ( cd inc && ../parse ../Registry_processed.xml > parse.log 2>&1 ) || {
      echo "the registry parser failed; see ${reg}/inc/parse.log" >&2
      exit 4
  } )

# the ocean's forward-mode modules, in dependency order; STANDINS is
# stubs_unported.F90 (the modules not compiled, which vmix and tendency use)
units=(
    shared/mpas_ocn_diagnostics_variables shared/mpas_ocn_equation_of_state_jm
    shared/mpas_ocn_equation_of_state_linear shared/mpas_ocn_equation_of_state_wright
    shared/mpas_ocn_equation_of_state shared/mpas_ocn_mesh shared/mpas_ocn_submesoscale_eddies
    shared/mpas_ocn_gm shared/mpas_ocn_eddy_parameterization_helpers shared/mpas_ocn_subgrid shared/mpas_ocn_surface_land_ice_fluxes
    shared/mpas_ocn_thick_ale shared/mpas_ocn_vertical_advection shared/mpas_ocn_vel_pressure_grad
    shared/mpas_ocn_wetting_drying shared/mpas_ocn_diagnostics shared/mpas_ocn_effective_density_in_land_ice
    shared/mpas_ocn_forcing shared/mpas_ocn_framework_forcing shared/mpas_ocn_frazil_forcing
    shared/mpas_ocn_high_freq_thickness_hmix_del2 shared/mpas_ocn_manufactured_solution
    shared/mpas_ocn_surface_bulk_forcing shared/mpas_ocn_thick_hadv shared/mpas_ocn_thick_surface_flux
    shared/mpas_ocn_thick_vadv shared/mpas_ocn_tidal_forcing shared/mpas_ocn_tracer_advection_shared
    shared/mpas_ocn_tracer_advection_vert shared/mpas_ocn_tracer_advection_mono
    shared/mpas_ocn_tracer_advection_std shared/mpas_ocn_tracer_advection
    shared/mpas_ocn_tracer_exponential_decay shared/mpas_ocn_tracer_hmix_del2
    shared/mpas_ocn_tracer_hmix_del4 shared/mpas_ocn_tracer_hmix_redi shared/mpas_ocn_tracer_hmix
    shared/mpas_ocn_tracer_ideal_age shared/mpas_ocn_tracer_interior_restoring
    shared/mpas_ocn_tracer_nonlocalflux shared/mpas_ocn_tracer_short_wave_absorption_jerlov
    shared/mpas_ocn_tracer_short_wave_absorption_variable shared/mpas_ocn_tracer_short_wave_absorption
    shared/mpas_ocn_tracer_surface_flux_to_tend shared/mpas_ocn_tracer_surface_restoring
    shared/mpas_ocn_tracer_TTD shared/mpas_ocn_vel_forcing_explicit_bottom_drag
    shared/mpas_ocn_vel_forcing_surface_stress shared/mpas_ocn_vel_forcing_topographic_wave_drag
    shared/mpas_ocn_vel_forcing shared/mpas_ocn_vel_hadv_coriolis shared/mpas_ocn_vel_hmix_del2
    shared/mpas_ocn_vel_hmix_del4 shared/mpas_ocn_vel_hmix_leith shared/mpas_ocn_vel_hmix
    shared/mpas_ocn_vel_tidal_potential shared/mpas_ocn_vel_vadv shared/mpas_ocn_vmix_coefs_redi
    shared/mpas_ocn_stokes_drift STANDINS shared/mpas_ocn_vmix shared/mpas_ocn_tendency
    shared/mpas_ocn_time_average_coupled shared/mpas_ocn_transport_tests
    mode_forward/mpas_ocn_time_integration_split mode_forward/mpas_ocn_time_integration_split_ab2
    mode_forward/mpas_ocn_time_integration_si mode_forward/mpas_ocn_time_integration_rk4
)
# the split-implicit step as E3SM's LAPACK build compiles it (USE_LAPACK;
# no MAGMA, CUBLAS or GPU-aware MPI), on one thread:
# mpas_threading_get_thread_num() is 0 (the v8.4.2 stubs' mpas_threading has
# no such function; the source stays as pinned)
si_flags=(-DUSE_LAPACK "-Dmpas_threading_get_thread_num()=0")

# mpas_ocn_config.F includes ../inc/config_*.inc, as in E3SM's build tree
rm -rf "${build_dir}/inc" && mkdir -p "${build_dir}/inc" && cp "${reg}"/inc/config_*.inc "${build_dir}/inc/"
for precision in r8 r4; do
obj="${build_dir}/${precision}"
rm -rf "${obj}" && mkdir -p "${obj}" && cd "${obj}"
flags=(-c -cpp -O0 -ffp-contract=off -ffree-form -ffree-line-length-none
       -DMPAS_ESM_SHR_CONST -DCORE_OCEAN -DEXCLUDE_INIT_MODE -I. -I"${script_dir}")
[[ ${precision} == r4 ]] && flags+=(-DSINGLE_PRECISION)
remap=  # PPR's arrays are real(8), so RKIND 4 keeps the stand-in
[[ -n ${ppr} && ${precision} == r8 ]] && remap=1 && flags+=(-DE3SM_VERTICAL_REMAP)
mixing=  # CVMix's reals are real(8), as PPR's
[[ -n ${cvmix} && ${precision} == r8 ]] && mixing=1 && flags+=(-DE3SM_CVMIX)
closure=  # and GOTM's
[[ -n ${gotm} && ${precision} == r8 ]] && closure=1 && flags+=(-DE3SM_GOTM)
"${fc[@]}" "${flags[@]}" "${framework}/framework/mpas_kind_types.F"
"${fc[@]}" "${flags[@]}" -DMPAS_OCEAN_OPERATORS_VERBATIM -DMPAS_HASH_SORT_VERBATIM "${v842_dir}/stubs.F90"
"${fc[@]}" "${flags[@]}" "${framework}/framework/mpas_hash.F"
"${fc[@]}" "${flags[@]}" "${framework}/framework/mpas_sort.F"
"${fc[@]}" "${flags[@]}" "${script_dir}/stubs_e3sm.F90"
"${fc[@]}" "${flags[@]}" "${framework}/framework/mpas_constants.F"
"${fc[@]}" "${flags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
"${fc[@]}" "${flags[@]}" "${e3sm}/share/util/shr_const_mod.F90"
# -ffrontend-optimize inlines mpas_poly_fit_2's MATMUL: at -O0 it calls
# libgfortran's, whose variant (FMA or not) is picked by the CPU at run time
# (gfortran keeps that call for matrices over -finline-matmul-limit, which
# none here is; run_split_step.F90's _gfortran_matmul_r4/r8 stop a run that makes it)
for unit in mpas_matrix_operations mpas_vector_operations mpas_geometry_utils mpas_rbf_interpolation \
        mpas_spline_interpolation mpas_vector_reconstruction; do
    "${fc[@]}" "${flags[@]}" -ffrontend-optimize "${framework}/operators/${unit}.F"
done
"${fc[@]}" "${flags[@]}" "${ocean}/shared/mpas_ocn_config.F"
"${fc[@]}" "${flags[@]}" "${ocean}/shared/mpas_ocn_constants.F"
for unit in "${units[@]}"; do
    if [[ ${unit} == STANDINS ]]; then
        "${fc[@]}" "${flags[@]}" "${script_dir}/stubs_unported.F90"
        if [[ -n ${mixing} ]]; then
            for source in kinds_and_types utils math put_get background convection shear tidal ddiff kpp; do
                "${fc[@]}" "${flags[@]}" "${cvmix}/cvmix_${source}.F90"
            done
            "${fc[@]}" "${flags[@]}" "${ocean}/shared/mpas_ocn_vmix_cvmix.F"
        fi
        if [[ -n ${closure} ]]; then
            for source in util/util util/tridiagonal util/diff_face turbulence/turbulence \
                    $(sed -n 's|.* src/\(turbulence/.*\)\.F90$|\1|p' "${script_dir}/GOTM_SOURCES.sha256" \
                      | grep -v '^turbulence/turbulence$'); do
                "${fc[@]}" "${flags[@]}" -I"${gotm}/include" -o "gotm_$(basename "${source}").o" \
                    "${gotm}/src/${source}.F90"
            done
            "${fc[@]}" "${flags[@]}" "${ocean}/shared/mpas_ocn_vmix_gotm.F"
        fi
        if [[ -n ${remap} ]]; then
            "${fc[@]}" "${flags[@]}" -I"${ppr}/src" -o ppr_1d.o "${ppr}/src/ppr_1d.f90"
            "${fc[@]}" "${flags[@]}" "${ocean}/shared/mpas_ocn_vertical_regrid.F"
            "${fc[@]}" "${flags[@]}" "${ocean}/shared/mpas_ocn_vertical_remap.F"
        fi
    elif [[ ${unit} == mode_forward/mpas_ocn_time_integration_si ]]; then
        # its dsqrt calls take RKIND arguments: no compiler accepts it at RKIND 4
        [[ ${precision} == r4 ]] && continue
        "${fc[@]}" "${flags[@]}" "${si_flags[@]}" "${ocean}/${unit}.F"
    elif [[ ${unit} == shared/mpas_ocn_tracer_short_wave_absorption_variable ]]; then
        # it reads minLevelCell(iCell) ahead of its cell loop, iCell not yet
        # set: local integers start at 1 here, so the surface's fraction is
        # level minLevelCell(1)'s rather than whatever the stack held
        "${fc[@]}" "${flags[@]}" -finit-integer=1 "${ocean}/${unit}.F"
    else
        "${fc[@]}" "${flags[@]}" "${ocean}/${unit}.F"
    fi
done
# the packed-storage LAPACK and BLAS the 'ras' and 'block_jacobi'
# preconditioners call (DPPTRF, DPPTRI, DSPMV): Reference-LAPACK v3.12.0,
# verbatim in lapack/ (modified BSD, lapack/LICENSE), fixed form
( cd "${script_dir}/lapack" && "${sha[@]}" -c --quiet SHA256SUMS ) || {
    echo "a vendored LAPACK source differs from lapack/SHA256SUMS; refusing to build" >&2
    exit 3
}
for unit in lsame xerbla ddot dscal dspr dspmv dtpmv dtpsv dtptri dpptrf dpptri; do
    "${fc[@]}" -c -O0 -ffp-contract=off "${script_dir}/lapack/${unit}.f"
done
"${fc[@]}" "${flags[@]}" "${v842_dir}/oracle_stream.F90"
"${fc[@]}" "${flags[@]}" "${script_dir}/run_split_step.F90"
objects=(./*.o)
if command -v objdump >/dev/null; then
    # the disassembly goes to a file: grep -q on a pipe would SIGPIPE objdump,
    # and pipefail would read that as "no match"
    objdump -d "${objects[@]}" > disassembly.txt
    if grep -Eq '\bv?fn?m(add|sub)([0-9]|[[:space:]]|$)' disassembly.txt; then
        echo "an oracle object contains an FMA instruction; refusing" >&2
        exit 5
    fi
fi
bash "${script_dir}/../oracle_libm/build_host_libm.sh" > libm_objects.txt 2> libm.txt || {
    echo "the oracle libm did not build; see $(pwd)/libm.txt" >&2
    exit 6
}
libm_objects=()
while read -r object; do libm_objects+=("${object}"); done < libm_objects.txt
"${fc[@]}" -o "${build_dir}/run_split_step_${precision}" "${objects[@]}" ${libm_objects[@]+"${libm_objects[@]}"}
done
{
    echo "gfortran: $("${fc[@]}" --version | head -1)"
    echo "cc: $("${cc[@]}" --version | head -1)"
    echo "flags: ${flags[*]:1} (r8: without -DSINGLE_PRECISION); the operators add -ffrontend-optimize"
    echo "host: $(uname -srm)"
    cat libm.txt
} > "${build_dir}/TOOLCHAIN.txt"
echo "built ${build_dir}/run_split_step_{r8,r4}"
