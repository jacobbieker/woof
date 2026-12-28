#!/usr/bin/env bash
# Build the oracles of what E3SM's MALI adds to v8.4.2's: flux-corrected
# transport (run_e3sm_fct) and the ice-shelf melt parameterizations
# (run_e3sm_melt), at RKIND 4 and RKIND 8.
#
#   bash tools/mali_oracle/build_e3sm.sh E3SM_ROOT BUILD_DIR
#
# E3SM_ROOT is an E3SM tree at f5749c3cb458d5501309bf31148ff08ce2136696 (its
# components/mpas-albany-landice, components/mpas-framework and share/util are
# enough); BUILD_DIR should be new or an earlier build's. The files are
# compiled verbatim (checked against SOURCES-E3SM.sha256) with gfortran -O0
# -ffp-contract=off, except:
#
#   - four pieces cut verbatim out of modules that reach the whole model:
#     li_calving's li_flood_fill, li_ocean_extrap's li_is_tf_invalid, and
#     li_advection's advect_thickness_tracers_upwind and its choice of
#     transport (included by run_e3sm_fct.F90);
#   - E3SM builds MALI at RKIND 8 only and its shared constants are binary64
#     (share/util). At RKIND 4 they are compiled in binary32, so that the
#     model's constant expressions are RKIND expressions as v8.4.2's are.
#
# mpas_geometry_utils adds -ffrontend-optimize, which inlines mpas_poly_fit_2's
# MATMUL: at -O0 it calls libgfortran's, whose variant (FMA or not) the CPU picks
# at run time. RKIND 8 adds -fdefault-real-8 -fdefault-double-8, MPAS's own
# FFLAGS_PROMOTION: without it pi is 2.*asin(1.0) of a binary32 1.0.
#
# stubs.F90 and stubs_e3sm.F90 supply the framework types and the modules that
# only hold variables; the hash table's types are the framework's own
# (mpas_hash_types.inc). GFORTRAN names a compiler (default: gfortran).
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "usage: build_e3sm.sh E3SM_ROOT BUILD_DIR" >&2
    exit 2
fi
root=$(cd "$1" && pwd)
mkdir -p "$2"
build_dir=$(cd "$2" && pwd)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -r -a fc <<< "${GFORTRAN:-gfortran}"
( cd "${root}" && grep -v '^#' "${here}/SOURCES-E3SM.sha256" \
    | { command -v sha256sum >/dev/null && sha256sum -c --quiet - || shasum -a 256 -c --quiet -; } ) || {
    echo "an E3SM source differs from SOURCES-E3SM.sha256; refusing to build" >&2
    exit 3
}
li="${root}/components/mpas-albany-landice/src"
fw="${root}/components/mpas-framework/src"
util="${root}/share/util"

cut_routine() {   # FILE NAME: a subroutine or function, verbatim
    awk -v name="$2" '
        !on && tolower($0) ~ ("^[ a-z]*(subroutine|function) " tolower(name) "\\(") {on=1; found=1}
        on {print}
        on && tolower($0) ~ ("^ *end (subroutine|function) " tolower(name)) {exit}
        END {if (!found) exit 5}' "$1"
}
{
    printf 'module li_calving\n  use mpas_derived_types\n  use mpas_pool_routines\n  use mpas_dmpar\n  use mpas_timer\n'
    printf '  use mpas_log\n  use li_setup\n  implicit none\n  public\ncontains\n'
    cut_routine "${li}/mode_forward/mpas_li_calving.F" li_flood_fill
    # grounded_face_melt_ismip6's call; the driver never makes it
    cat <<'STUB'
  subroutine li_apply_front_ablation_velocity(meshPool, geometryPool, velocityPool, ablationThickness, &
       ablationVelocity, applyToGrounded, applyToFloating, applyToGroundingLine, domain, maxDt, CFLratio, &
       totalAblatedVolume, totalUnablatedVolume, err)
    type(mpas_pool_type), pointer, intent(in) :: meshPool, velocityPool
    type(mpas_pool_type), pointer, intent(inout) :: geometryPool
    logical, intent(in) :: applyToFloating, applyToGrounded, applyToGroundingLine
    type(domain_type), intent(inout) :: domain
    real(kind=RKIND), dimension(:), intent(inout) :: ablationVelocity
    real(kind=RKIND), dimension(:), intent(out) :: ablationThickness
    real(kind=RKIND), optional :: maxDt, CFLratio, totalAblatedVolume, totalUnablatedVolume
    integer, intent(out) :: err
    err = 1
    ablationThickness = 0.0_RKIND
    print *, 'oracle stub: li_apply_front_ablation_velocity is not part of this oracle'
    stop 6
  end subroutine li_apply_front_ablation_velocity
STUB
    printf 'end module li_calving\n'
} > "${build_dir}/li_calving_cut.F"
{
    printf 'module li_ocean_extrap\n  use mpas_derived_types\n  use mpas_pool_routines\n  use li_setup\n'
    printf '  implicit none\n  public\ncontains\n'
    cut_routine "${li}/mode_forward/mpas_li_ocean_extrap.F" li_is_tf_invalid
    printf 'end module li_ocean_extrap\n'
} > "${build_dir}/li_ocean_extrap_cut.F"
{
    printf 'module li_advection_upwind\n  use mpas_derived_types\n  use mpas_pool_routines\n  use mpas_log\n'
    printf '  use li_setup\n  use li_mask\n  use li_constants\n  implicit none\n  public\ncontains\n'
    cut_routine "${li}/mode_forward/mpas_li_advection.F" advect_thickness_tracers_upwind
    printf 'end module li_advection_upwind\n'
} > "${build_dir}/li_advection_upwind_cut.F"
awk '/! compute new values of layer thickness and tracers/{on=1}
     on && /if \(config_print_thickness_advection_info\) then/{exit}
     on{print}' "${li}/mode_forward/mpas_li_advection.F" > "${build_dir}/transport.inc"
grep -q "is not a supported combination" "${build_dir}/transport.inc"
awk '{print} /^module mpas_derived_types/{inside=1} inside && /^  public$/{print "#include \"mpas_hash_types.inc\""; inside=0}' \
    "${here}/stubs.F90" > "${build_dir}/stubs_hash.F90"

for precision in r4 r8; do
    mkdir -p "${build_dir}/${precision}" && cd "${build_dir}/${precision}"
    flags=(-c -cpp -O0 -ffp-contract=off -ffree-form -ffree-line-length-none "-I${fw}/framework" "-I${build_dir}")
    kind=12
    if [[ ${precision} == r4 ]]; then flags+=(-DSINGLE_PRECISION); kind=6
    else flags+=(-fdefault-real-8 -fdefault-double-8); fi
    for unit in shr_kind_mod pcd_const shr_const_mod; do
        sed "s/selected_real_kind(12)/selected_real_kind(${kind})/" "${util}/${unit}.F90" > "${unit}.F90"
        "${fc[@]}" "${flags[@]}" "${unit}.F90"
    done
    objects=()
    compile() { "${fc[@]}" "${flags[@]}" "${@:2}" "$1"; objects+=("$(basename "${1%.*}").o"); }
    compile "${fw}/framework/mpas_kind_types.F"
    compile "${build_dir}/stubs_hash.F90"
    compile "${here}/stubs_e3sm.F90"
    for unit in "${fw}/framework/mpas_constants" "${fw}/framework/mpas_hash" "${fw}/framework/mpas_sort" \
                "${fw}/operators/mpas_vector_operations" "${fw}/operators/mpas_matrix_operations"; do
        compile "${unit}.F"
    done
    compile "${fw}/operators/mpas_geometry_utils.F" -ffrontend-optimize
    if command -v nm >/dev/null && nm mpas_geometry_utils.o | grep -q matmul; then
        echo "mpas_geometry_utils still calls libgfortran's matmul; refusing" >&2
        exit 4
    fi
    for unit in "${li}/shared/mpas_li_constants" "${li}/shared/mpas_li_mask"; do
        compile "${unit}.F"
    done
    compile "${build_dir}/li_calving_cut.F"
    compile "${build_dir}/li_ocean_extrap_cut.F"
    compile "${build_dir}/li_advection_upwind_cut.F"
    for unit in mpas_li_advection_fct_shared mpas_li_advection_fct mpas_li_iceshelf_melt; do
        compile "${li}/mode_forward/${unit}.F"
    done
    objects+=(shr_kind_mod.o pcd_const.o shr_const_mod.o)
    if command -v objdump >/dev/null; then
        if objdump -d "${objects[@]}" | grep -Eq '\bv?fn?m(add|sub)([0-9]|[[:space:]]|$)'; then
            echo "an oracle object contains an FMA instruction; refusing" >&2
            exit 4
        fi
    fi
    for driver in run_e3sm_fct run_e3sm_melt; do
        "${fc[@]}" "${flags[@]}" "${here}/${driver}.F90"
        "${fc[@]}" -o "${build_dir}/${driver}_${precision}" "${driver}.o" "${objects[@]}"
    done
done
{
    echo "gfortran: $("${fc[@]}" --version | head -1)"
    echo "flags: -O0 -ffp-contract=off -cpp -ffree-form; -DSINGLE_PRECISION for RKIND 4, -fdefault-real-8 -fdefault-double-8 for RKIND 8; mpas_geometry_utils adds -ffrontend-optimize"
    echo "host: $(uname -srm); libm: $(ldd --version 2>/dev/null | head -1)"
    echo "libm calls: cosf/sinf/expf (RKIND 4), cos/sin/exp (RKIND 8), the host's"
} > "${build_dir}/TOOLCHAIN.txt"
echo "built run_e3sm_fct and run_e3sm_melt (_r4, _r8) in ${build_dir}"
