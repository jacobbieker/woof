#!/usr/bin/env bash
# Build the E3SM v3.2.0 coupler oracles: the ocean merge, prep_ocn_merge
# (run_ocean_merge), the sea ice's, prep_ice_merge (run_ice_merge), MPAS-Ocean's coupler import and export,
# ocn_import_mct and ocn_export_mct (run_ocean_coupling), and, given Icepack,
# MPAS-Seaice's, ice_import_mct and ice_export_mct (run_seaice_coupling),
# the coupler's surface fractions, seq_frac_set (run_seq_frac), and its
# atmosphere-ocean flux, seq_flux_atmocn_mct (run_flux_atmocn), its ocean
# albedos, seq_flux_ocnalb_mct (run_flux_ocnalb), and the ocean-input
# accumulation, prep_ocn_accum and prep_ocn_accum_avg (run_ocn_accum),
# its budget diagnostics, seq_diag_mct's atm/ocn/ice budgets, accumulation,
# sums and print (run_seq_diag),
# one coupler interval chaining them all (run_coupler_interval), and, given
# MPAS v8.4.2 (MPAS_V842_SOURCE_ROOT, MPAS_OCEAN_ORACLE_BUILD), the hybrid
# ocean: the MPAS v8.4.2 ocean under E3SM's ocean coupling
# (run_hybrid_ocean_{e3sm,mpas}), and, given MPAS_SEAICE_ORACLE_BUILD too,
# the hybrid sea ice: the MPAS v8.4.2 sea ice under E3SM's sea-ice coupling
# (run_hybrid_seaice).
#
#   bash tools/e3sm_coupler_oracle/build.sh E3SM_SOURCE_ROOT MCT_SOURCE_ROOT BUILD_DIR [ICEPACK_SOURCE_ROOT]
#
# ICEPACK_SOURCE_ROOT is Icepack at the commit v3.2.0 pins as
# components/mpas-seaice/src/icepack (cf1d460fbb6a13d28988f798b33734f46d70a9dc).
#
# E3SM_SOURCE_ROOT is an E3SM tree at tag v3.2.0
# (648b167b7f95267a159a9fdee25faf604c2bfc4f); MCT_SOURCE_ROOT is MCT at the
# commit that tag pins as externals/mct (82b0071e69d14330b75d23b0bc68543ebea9aadc).
# Both are checked against SOURCES.sha256 before anything is built.
#
# - MCT is built as it is (configure --enable-mpiserial, its own mpi-serial),
#   with the same gfortran, at -O0 -ffp-contract=off.  It only moves data:
#   the attribute vectors, their field lists, the shared-index copy and the
#   zeroing.
# - prep_ocn_merge is cut byte for byte out of driver-mct/main/prep_ocn_mod.F90
#   into a module (prep_ocn_merge_cut) whose head names the modules it uses.
#   shr_kind_mod is compiled verbatim.  mct_mod is written from the pinned
#   share/util/mct_mod.F90's own `use m_AttrVect ... =>` renames and its
#   mct_usevector flag; the rest of that file pulls in the MPI share layer.
#   e3sm_standins.F90 holds the rest (no arithmetic).
# - Compiled with gfortran -O0 -ffp-contract=off; the merge is real(r8).  The
#   objects must contain no FMA instruction (checked with objdump when it is
#   present).
#
# gfortran (and the C compiler MCT's mpi-serial needs) are the mpas-oracle
# pixi environment's unless GFORTRAN / CC name others.
set -euo pipefail
if [[ $# -ne 3 && $# -ne 4 ]]; then
    echo "usage: build.sh E3SM_SOURCE_ROOT MCT_SOURCE_ROOT BUILD_DIR [ICEPACK_SOURCE_ROOT]" >&2
    exit 2
fi
e3sm=$(cd "$1" && pwd)
mct=$(cd "$2" && pwd)
mkdir -p "$3"
build_dir=$(cd "$3" && pwd)
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -r -a fc <<< "${GFORTRAN:-gfortran}"
cc="${CC:-gcc}"

check() {
    ( cd "$1" && grep "^[0-9a-f]\{64\}  $2/" "${script_dir}/SOURCES.sha256" | sed "s#  $2/#  #" \
        | { command -v sha256sum >/dev/null && sha256sum -c --quiet - || shasum -a 256 -c --quiet -; } ) || {
        echo "a $2 source differs from SOURCES.sha256; refusing to build" >&2
        exit 3
    }
}
check "${e3sm}" e3sm
check "${mct}" mct
icepack=""
if [[ $# -eq 4 ]]; then
    icepack=$(cd "$4" && pwd)
    check "${icepack}" icepack
fi

# Apple clang (macOS) refuses mpi-serial's implicit declarations unless told they are warnings
cflags="-O0 -std=gnu89"
if "${cc}" --version 2>&1 | grep -q 'Apple clang'; then
    cflags+=" -Wno-error=implicit-function-declaration -Wno-error=int-conversion"
fi
# MCT, out of tree: a copy of the pinned sources, configured and built here;
# rebuilt whenever the compilers, the flags or the sources' digests change
stamp="FC=${fc[*]} $("${fc[@]}" --version | head -1) CC=${cc} $("${cc}" --version | head -1)"
stamp+=" FCFLAGS=-O0 -ffp-contract=off CFLAGS=${cflags} $(grep '  mct/' "${script_dir}/SOURCES.sha256" | cksum)"
if [[ ! -f "${build_dir}/mct/mct/libmct.a" || "$(cat "${build_dir}/mct.stamp" 2>/dev/null)" != "${stamp}" ]]; then
    rm -rf "${build_dir}/mct" "${build_dir}/mct.stamp" && cp -R "${mct}" "${build_dir}/mct"
    ( cd "${build_dir}/mct" && rm -f Makefile.conf config.h config.status config.log \
        && ./configure --enable-mpiserial FC="${fc[*]}" CC="${cc}" FCFLAGS="-O0 -ffp-contract=off" \
               CFLAGS="${cflags}" > configure.log 2>&1 \
        && make > make.log 2>&1 ) || { echo "MCT did not build; see ${build_dir}/mct/*.log" >&2; exit 4; }
    printf '%s' "${stamp}" > "${build_dir}/mct.stamp"
fi
mctinc=(-I"${build_dir}/mct/mct" -I"${build_dir}/mct/mpeu" -I"${build_dir}/mct/mpi-serial")
mctlib=("${build_dir}/mct/mct/libmct.a" "${build_dir}/mct/mpeu/libmpeu.a" "${build_dir}/mct/mpi-serial/libmpi-serial.a")

obj="${build_dir}/merge"
rm -rf "${obj}" && mkdir -p "${obj}" && cd "${obj}"
# mct_mod: the pinned wrapper's own renames of MCT's attribute-vector routines
{
    printf 'module mct_mod\n'
    grep -E '^ *use m_AttrVect +,only:' "${e3sm}/share/util/mct_mod.F90"
    printf '  implicit none\n'
    grep -E '^ *logical,public :: mct_usevector = \.false\.$' "${e3sm}/share/util/mct_mod.F90"
    printf 'end module mct_mod\n'
} > mct_mod.F90
# prep_ocn_merge, byte for byte, inside a module of its own
{
    printf 'module prep_ocn_merge_cut\n'
    printf '  use shr_kind_mod, only: r8 => SHR_KIND_R8, cs => SHR_KIND_CS, cl => SHR_KIND_CL\n'
    printf '  use shr_sys_mod, only: shr_sys_abort, shr_sys_flush\n'
    printf '  use seq_comm_mct, only: CPLID, logunit, seq_comm_setptrs\n'
    printf '  use seq_flds_mod\n  use mct_mod\n  implicit none\n  private\n  public :: prep_ocn_merge\ncontains\n'
    awk '/^  subroutine prep_ocn_merge\(/{on=1} on{print} /^  end subroutine prep_ocn_merge$/{on=0}' \
        "${e3sm}/driver-mct/main/prep_ocn_mod.F90"
    printf 'end module prep_ocn_merge_cut\n'
} > prep_ocn_merge_cut.F90
if [[ $(grep -c '^  subroutine prep_ocn_merge(' prep_ocn_merge_cut.F90) -ne 1 \
      || $(grep -c '^  end subroutine prep_ocn_merge$' prep_ocn_merge_cut.F90) -ne 1 ]]; then
    echo "prep_ocn_merge was not cut out of prep_ocn_mod.F90 whole" >&2
    exit 3
fi
flags=(-c -O0 -ffp-contract=off -ffree-line-length-none "${mctinc[@]}")
"${fc[@]}" "${flags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
"${fc[@]}" "${flags[@]}" "${script_dir}/e3sm_standins.F90"
"${fc[@]}" "${flags[@]}" mct_mod.F90
"${fc[@]}" "${flags[@]}" prep_ocn_merge_cut.F90
"${fc[@]}" "${flags[@]}" "${script_dir}/run_ocean_merge.F90"
"${fc[@]}" -o "${build_dir}/run_ocean_merge" run_ocean_merge.o prep_ocn_merge_cut.o mct_mod.o e3sm_standins.o \
    shr_kind_mod.o "${mctlib[@]}"
# the merge's own objects: no fused multiply-add (x86 vfmadd..., aarch64
# fmadd/fmsub/fnmadd/fnmsub) and no libm call (MCT's routines used here only
# zero and copy)
if command -v objdump >/dev/null; then
    objdump -d prep_ocn_merge_cut.o shr_kind_mod.o e3sm_standins.o run_ocean_merge.o > disassembly.txt
    if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly.txt > fma.txt; then
        echo "an object contains an FMA instruction (${obj}/fma.txt)" >&2
        exit 5
    fi
fi
nm -u prep_ocn_merge_cut.o > undefined.txt
if grep -E '\b(exp|log|pow|sqrt|sin|cos|tan|atan|asin|acos|cbrt|erf)[fl]?\b' undefined.txt; then
    echo "prep_ocn_merge calls libm" >&2
    exit 6
fi
echo "built ${build_dir}/run_ocean_merge"

# prep_ice_merge, byte for byte, inside a module of its own, in the same
# objects' directory (mct_mod, shr_kind_mod and e3sm_standins as above)
{
    printf 'module prep_ice_merge_cut\n'
    printf '  use shr_kind_mod, only: r8 => SHR_KIND_R8, cs => SHR_KIND_CS, cl => SHR_KIND_CL\n'
    printf '  use shr_sys_mod, only: shr_sys_abort, shr_sys_flush\n'
    printf '  use seq_comm_mct, only: CPLID, logunit, seq_comm_getData => seq_comm_setptrs\n'
    printf '  use mct_mod\n  implicit none\n  private\n  public :: prep_ice_merge\ncontains\n'
    awk '/^  subroutine prep_ice_merge\(/{on=1} on{print} /^  end subroutine prep_ice_merge$/{on=0}' \
        "${e3sm}/driver-mct/main/prep_ice_mod.F90"
    printf 'end module prep_ice_merge_cut\n'
} > prep_ice_merge_cut.F90
if [[ $(grep -c '^  subroutine prep_ice_merge(' prep_ice_merge_cut.F90) -ne 1 \
      || $(grep -c '^  end subroutine prep_ice_merge$' prep_ice_merge_cut.F90) -ne 1 ]]; then
    echo "prep_ice_merge was not cut out of prep_ice_mod.F90 whole" >&2
    exit 3
fi
"${fc[@]}" "${flags[@]}" prep_ice_merge_cut.F90
"${fc[@]}" "${flags[@]}" "${script_dir}/run_ice_merge.F90"
"${fc[@]}" -o "${build_dir}/run_ice_merge" run_ice_merge.o prep_ice_merge_cut.o mct_mod.o e3sm_standins.o \
    shr_kind_mod.o "${mctlib[@]}"
if command -v objdump >/dev/null; then
    objdump -d prep_ice_merge_cut.o run_ice_merge.o > disassembly_ice.txt
    if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly_ice.txt > fma_ice.txt; then
        echo "an object contains an FMA instruction (${obj}/fma_ice.txt)" >&2
        exit 5
    fi
fi
nm -u prep_ice_merge_cut.o > undefined_ice.txt
if grep -E '\b(exp|log|pow|sqrt|sin|cos|tan|atan|asin|acos|cbrt|erf)[fl]?\b' undefined_ice.txt; then
    echo "prep_ice_merge calls libm" >&2
    exit 6
fi
echo "built ${build_dir}/run_ice_merge"

# ---------------------------------------------------------------- the ocean's import and export
# ocn_import_mct and ocn_export_mct are cut byte for byte out of
# components/mpas-ocean/driver/ocn_comp_mct.F into a module
# (ocn_comp_mct_cut) whose head names the modules they use and carries the
# host module's own declarations of the variables they read (lines 107-109,
# 119, 125-127 and 129 of the pinned file).  ocn_freezing_temperature is cut
# the same way out of mpas_ocn_equation_of_state.F.  Compiled verbatim:
# shr_kind_mod, shr_const_mod, glc_zocnclass_mod (with NDEBUG), MPAS's
# mpas_kind_types and mpas_constants, mpaso_cpl_indices.F and
# mpas_ocn_constants.F (with MPAS_ESM_SHR_CONST, as E3SM builds MPAS).  The
# MPAS framework is tools/mpas_ocean_oracle/stubs.F90 (pools by name, one
# block, halo exchanges the identity); ocean_standins.F90 and
# e3sm_standins.F90 hold the rest.  real(RKIND) is real(8), as E3SM runs.
obj="${build_dir}/ocean"
rm -rf "${obj}" && mkdir -p "${obj}" && cd "${obj}"
src="${e3sm}/components/mpas-ocean"
oflags=(-c -cpp -O0 -ffp-contract=off -ffree-line-length-none -DNDEBUG -I"${e3sm}/share/include" "${mctinc[@]}")
mpas=(-ffree-form)
cp "${obj}/../merge/mct_mod.F90" mct_mod.F90
{
    printf 'module ocn_equation_of_state\n  use mpas_kind_types\n  use ocn_config\n  implicit none\n  private\n'
    printf '  public :: ocn_freezing_temperature\ncontains\n'
    awk '/^    real \(kind=RKIND\) function ocn_freezing_temperature\(/{on=1} on{print} /^    end function ocn_freezing_temperature!/{on=0}' \
        "${src}/src/shared/mpas_ocn_equation_of_state.F"
    printf 'end module ocn_equation_of_state\n'
} > ocn_freezing_cut.F90
host=$(sed -n '107,109p;119p;125,127p;129p' "${src}/driver/ocn_comp_mct.F")
{
    printf 'module ocn_comp_mct_cut\n'
    printf '  use seq_flds_mod\n  use seq_infodata_mod\n  use mpaso_cpl_indices\n  use mpas_derived_types\n'
    printf '  use mpas_pool_routines\n  use mpas_kind_types\n  use mpas_dmpar\n  use mpas_constants\n'
    printf '  use ocn_constants\n  use ocn_config\n  use ocn_equation_of_state\n  use ocn_diagnostics_variables\n'
    printf '  implicit none\n  public\n'
    printf '%s\n' "${host}"
    printf 'contains\n'
    awk '/^ subroutine ocn_import_mct\(/{on=1} on{print} /^ end subroutine ocn_import_mct!/{on=0}' "${src}/driver/ocn_comp_mct.F"
    awk '/^ subroutine ocn_export_mct\(/{on=1} on{print} /^ end subroutine ocn_export_mct!/{on=0}' "${src}/driver/ocn_comp_mct.F"
    printf 'end module ocn_comp_mct_cut\n'
} > ocn_comp_mct_cut.F90
for want in 'subroutine ocn_import_mct(' 'end subroutine ocn_import_mct!' 'subroutine ocn_export_mct(' \
            'end subroutine ocn_export_mct!' 'function ocn_freezing_temperature(' 'end function ocn_freezing_temperature!'; do
    if [[ $(cat ocn_comp_mct_cut.F90 ocn_freezing_cut.F90 | grep -cF "${want}") -ne 1 ]]; then
        echo "a routine was not cut out whole (${want})" >&2
        exit 3
    fi
done
if [[ $(printf '%s\n' "${host}" | grep -cE 'saved_accumulatedFrazilIceMass\(:\)$|saved_frazil_allocated_size = 0$|saved_frazil_initialized = \.false\.$|pointer :: infodata$|pointer:: domain$|itimestep, &|ocn_cpl_dt +!|:: precFactor $') -ne 8 ]]; then
    echo "ocn_comp_mct.F's module declarations moved" >&2
    exit 3
fi
"${fc[@]}" "${oflags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
"${fc[@]}" "${oflags[@]}" "${e3sm}/share/util/shr_const_mod.F90"
"${fc[@]}" "${oflags[@]}" "${mpas[@]}" "${e3sm}/components/mpas-framework/src/framework/mpas_kind_types.F"
"${fc[@]}" "${oflags[@]}" "${script_dir}/../mpas_ocean_oracle/stubs.F90"
"${fc[@]}" "${oflags[@]}" "${mpas[@]}" "${e3sm}/components/mpas-framework/src/framework/mpas_constants.F"
"${fc[@]}" "${oflags[@]}" "${script_dir}/e3sm_standins.F90"
"${fc[@]}" "${oflags[@]}" "${script_dir}/ocean_standins.F90"
"${fc[@]}" "${oflags[@]}" mct_mod.F90
"${fc[@]}" "${oflags[@]}" "${e3sm}/driver-mct/shr/glc_zocnclass_mod.F90"
"${fc[@]}" "${oflags[@]}" "${mpas[@]}" "${src}/driver/mpaso_cpl_indices.F"
"${fc[@]}" "${oflags[@]}" "${mpas[@]}" -DMPAS_ESM_SHR_CONST "${src}/src/shared/mpas_ocn_constants.F"
"${fc[@]}" "${oflags[@]}" ocn_freezing_cut.F90
"${fc[@]}" "${oflags[@]}" ocn_comp_mct_cut.F90
"${fc[@]}" "${oflags[@]}" "${script_dir}/run_ocean_coupling.F90"
"${fc[@]}" -o "${build_dir}/run_ocean_coupling" ./*.o "${mctlib[@]}"
if command -v objdump >/dev/null; then
    objdump -d ocn_comp_mct_cut.o ocn_freezing_cut.o mpas_ocn_constants.o run_ocean_coupling.o > disassembly.txt
    if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly.txt > fma.txt; then
        echo "an object contains an FMA instruction (${obj}/fma.txt)" >&2
        exit 5
    fi
fi
# the import's sqrt (the 10 m wind speed) is IEEE's correctly rounded square
# root, an instruction or glibc's; nothing else may reach libm
nm -u ocn_comp_mct_cut.o ocn_freezing_cut.o > undefined.txt
if grep -E '\b(exp|log|pow|sin|cos|tan|atan|asin|acos|cbrt|erf)[fl]?\b' undefined.txt; then
    echo "the ocean's import or export calls libm" >&2
    exit 6
fi
echo "built ${build_dir}/run_ocean_coupling"

# ---------------------------------------------------------------- the hybrid ocean (E3SM coupler, MPAS v8.4.2 ocean)
# "E3SM v3.2.0 coupler with MPAS v8.4.2 components, not an E3SM
# configuration" (woof.hex.coupled.hybrid_ocean).  Built when
# MPAS_V842_SOURCE_ROOT names an MPAS-Model v8.4.2 tree and
# MPAS_OCEAN_ORACLE_BUILD the BUILD_DIR of tools/mpas_ocean_oracle/build.sh
# over it (its r8 objects and modules: the forward mode, every module
# verbatim).  The cut above (ocn_comp_mct_cut.F90: ocn_import_mct and
# ocn_export_mct, verbatim) is compiled again against the component's
# modules: v8.4.2's ocn_constants, ocn_equation_of_state (its
# ocn_freezing_temperature), mpas_constants and the same framework stubs;
# ocean_standins.F90 and e3sm_standins.F90 hold the rest.  v8.4.2's
# mpas_ocn_constants.F is compiled twice, as E3SM builds MPAS
# (-DMPAS_ESM_SHR_CONST, shr_const_mod's constants: run_hybrid_ocean_e3sm)
# and as v8.4.2 builds itself (run_hybrid_ocean_mpas).
if [[ -z "${MPAS_V842_SOURCE_ROOT:-}" || -z "${MPAS_OCEAN_ORACLE_BUILD:-}" ]]; then
    echo "no MPAS_V842_SOURCE_ROOT / MPAS_OCEAN_ORACLE_BUILD: the hybrid ocean oracle is not built"
else
    mpas_src=$(cd "${MPAS_V842_SOURCE_ROOT}" && pwd)
    ( cd "${mpas_src}" && grep '  src/core_ocean/shared/mpas_ocn_constants.F$' "${script_dir}/../mpas_ocean_oracle/SOURCES.sha256" \
        | { command -v sha256sum >/dev/null && sha256sum -c --quiet - || shasum -a 256 -c --quiet -; } ) || {
        echo "MPAS's mpas_ocn_constants.F differs from SOURCES.sha256; refusing to build" >&2
        exit 3
    }
    # the component at RKIND 8, as E3SM runs, and at RKIND 4 (_r4), where
    # x2o and o2x are RKIND too, as ocn_import_mct and ocn_export_mct take them
    for precision in r8 r4; do
    suffix=""; [[ ${precision} == r4 ]] && suffix=_r4
    mpas_obj=$(cd "${MPAS_OCEAN_ORACLE_BUILD}/${precision}" && pwd)
    obj="${build_dir}/hybrid_ocean${suffix}"
    rm -rf "${obj}" && mkdir -p "${obj}/shr" && cd "${obj}"
    hflags=(-c -cpp -O0 -ffp-contract=off -ffree-line-length-none -DNDEBUG -I"${mpas_obj}/eos" -I"${mpas_obj}"
            -I"${e3sm}/share/include" "${mctinc[@]}")
    [[ ${precision} == r4 ]] && hflags+=(-DSINGLE_PRECISION)
    cp "${build_dir}/merge/mct_mod.F90" mct_mod.F90
    cp "${build_dir}/ocean/ocn_comp_mct_cut.F90" ocn_comp_mct_cut.F90
    "${fc[@]}" "${hflags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
    "${fc[@]}" "${hflags[@]}" "${e3sm}/share/util/shr_const_mod.F90"
    "${fc[@]}" "${hflags[@]}" "${script_dir}/e3sm_standins.F90"
    "${fc[@]}" "${hflags[@]}" "${script_dir}/ocean_standins.F90"
    "${fc[@]}" "${hflags[@]}" mct_mod.F90
    "${fc[@]}" "${hflags[@]}" "${e3sm}/driver-mct/shr/glc_zocnclass_mod.F90"
    "${fc[@]}" "${hflags[@]}" -ffree-form "${src}/driver/mpaso_cpl_indices.F"
    "${fc[@]}" "${hflags[@]}" ocn_comp_mct_cut.F90
    "${fc[@]}" "${hflags[@]}" "${script_dir}/run_hybrid_ocean.F90"
    ( cd shr && "${fc[@]}" "${hflags[@]}" -I.. -ffree-form -DMPAS_ESM_SHR_CONST \
        "${mpas_src}/src/core_ocean/shared/mpas_ocn_constants.F" )
    libm_objects=()
    while read -r object; do libm_objects+=("${object}"); done \
        < <(bash "${script_dir}/../oracle_libm/build_host_libm.sh" 2> libm.txt)
    component=("${mpas_obj}"/eos/ocn_timestep_cut.o "${mpas_obj}"/eos/oracle_stream.o "${mpas_obj}"/eos/ocn_split_step_cut.o
               "${mpas_obj}"/eos/mpas_ocn_time_integration_rk4.o
               "${mpas_obj}"/eos/mpas_ocn_gm.o "${mpas_obj}"/eos/ocn_gm_vectors_cut.o
               "${mpas_obj}"/eos/mpas_vector_reconstruction_cut.o "${mpas_obj}"/eos/stubs_split.o
               "${mpas_obj}"/eos/mpas_ocn_time_average_coupled.o "${mpas_obj}"/eos/mpas_ocn_effective_density_in_land_ice.o
               "${mpas_obj}"/eos/mpas_ocn_tendency.o "${mpas_obj}"/eos/mpas_ocn_surface_bulk_forcing.o
               "${mpas_obj}"/eos/mpas_ocn_frazil_forcing.o "${mpas_obj}"/eos/mpas_ocn_surface_land_ice_fluxes.o
               "${mpas_obj}"/eos/mpas_ocn_tracer_*.o "${mpas_obj}"/mpas_ocn_tracer_*.o
               "${mpas_obj}"/eos/mpas_tracer_advection_helpers_cut.o
               "${mpas_obj}"/eos/ocn_diagnostics_cut.o "${mpas_obj}"/eos/mpas_ocn_diagnostics_routines.o
               "${mpas_obj}"/eos/mpas_ocn_thick_ale.o "${mpas_obj}"/eos/mpas_ocn_vmix*.o "${mpas_obj}"/eos/stubs_vmix.o
               "${mpas_obj}"/eos/mpas_ocn_equation_of_state*.o "${mpas_obj}"/mpas_ocn_vel_*.o
               "${mpas_obj}"/mpas_ocn_thick_hadv.o "${mpas_obj}"/mpas_ocn_thick_vadv.o
               "${mpas_obj}"/mpas_ocn_thick_surface_flux.o "${mpas_obj}"/mpas_ocn_forcing.o
               "${mpas_obj}"/mpas_ocn_high_freq_thickness_hmix_del2.o "${mpas_obj}"/mpas_constants.o
               "${mpas_obj}"/stubs_unported.o "${mpas_obj}"/stubs.o "${mpas_obj}"/mpas_kind_types.o)
    coupler=(run_hybrid_ocean.o ocn_comp_mct_cut.o mpaso_cpl_indices.o glc_zocnclass_mod.o mct_mod.o ocean_standins.o
             e3sm_standins.o shr_const_mod.o shr_kind_mod.o)
    "${fc[@]}" -o "${build_dir}/run_hybrid_ocean_e3sm${suffix}" "${coupler[@]}" shr/mpas_ocn_constants.o "${component[@]}" \
        "${mctlib[@]}" ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_hybrid_ocean_mpas${suffix}" "${coupler[@]}" "${mpas_obj}"/mpas_ocn_constants.o \
        "${component[@]}" "${mctlib[@]}" ${libm_objects[@]+"${libm_objects[@]}"}
    if command -v objdump >/dev/null; then
        objdump -d ocn_comp_mct_cut.o run_hybrid_ocean.o shr/mpas_ocn_constants.o > disassembly.txt
        if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly.txt > fma.txt; then
            echo "an object contains an FMA instruction (${obj}/fma.txt)" >&2
            exit 5
        fi
    fi
    done
    echo "built ${build_dir}/run_hybrid_ocean_{e3sm,mpas}{,_r4}"
fi

# ---------------------------------------------------------------- the hybrid sea ice (E3SM coupler, MPAS v8.4.2 sea ice)
# "E3SM v3.2.0 coupler with MPAS v8.4.2 components, not an E3SM
# configuration" (woof.hex.coupled.hybrid_seaice).  Built when
# MPAS_V842_SOURCE_ROOT names an MPAS-Model v8.4.2 tree and
# MPAS_SEAICE_ORACLE_BUILD the BUILD_DIR of tools/mpas_seaice_oracle/build.sh
# over it (its column oracle's objects and modules, BUILD_DIR/column: the
# column package with the stand-alone build's cice constants and v8.4.2's
# time step, every module verbatim, at RKIND 8).  E3SM's ice_import_mct,
# ice_export_mct, basal_pressure and frazil_mass are cut byte for byte out of
# ice_comp_mct.F as for run_seaice_coupling, with the host's use lines for
# seaice_constants and seaice_mesh pointed at hybrid_seaice_constants and
# hybrid_seaice_mesh (renames only), and compiled against v8.4.2's modules:
# hybrid_seaice_shims.F90 gives E3SM's three extra constants and Icepack's
# three functions from v8.4.2's column package; hybrid_seaice_mesh is
# v8.4.2's mpas_seaice_mesh.F rotation routines, cut byte for byte.
# v8.4.2's post_atmospheric_coupling and post_oceanic_coupling
# (mpas_seaice_forcing.F) and seaice_init_post_clock_advance
# (mpas_seaice_initialize.F) are cut byte for byte into hybrid_seaice_forcing.
if [[ -z "${MPAS_V842_SOURCE_ROOT:-}" || -z "${MPAS_SEAICE_ORACLE_BUILD:-}" ]]; then
    echo "no MPAS_V842_SOURCE_ROOT / MPAS_SEAICE_ORACLE_BUILD: the hybrid sea-ice oracle is not built"
else
    mpas_src=$(cd "${MPAS_V842_SOURCE_ROOT}" && pwd)
    col_obj=$(cd "${MPAS_SEAICE_ORACLE_BUILD}/column" && pwd)
    ( cd "${mpas_src}" && grep -E '  src/core_seaice/shared/mpas_seaice_(mesh|forcing|initialize)\.F$' \
        "${script_dir}/../mpas_seaice_oracle/SOURCES.sha256" \
        | { command -v sha256sum >/dev/null && sha256sum -c --quiet - || shasum -a 256 -c --quiet -; } ) || {
        echo "MPAS's sea-ice mesh, forcing or initialize differs from SOURCES.sha256; refusing to build" >&2
        exit 3
    }
    v842="${mpas_src}/src/core_seaice/shared"
    isrc="${e3sm}/components/mpas-seaice"
    obj="${build_dir}/hybrid_seaice"
    rm -rf "${obj}" && mkdir -p "${obj}" && cd "${obj}"
    hcut() {  # hcut FILE ROUTINE...: the routines, verbatim
        local file=$1; shift
        for routine in "$@"; do
            awk -v r="${routine}" '$0 ~ "^ *subroutine +" r "\\(" {on=1} on {print} on && $0 ~ "^ *end subroutine +" r "([^a-zA-Z_0-9]|$)" {on=0}' "${file}"
        done
    }
    rot=(seaice_latlon_vector_rotation_backward seaice_latlon_vector_rotation_forward seaice_grid_rotation_forward
         seaice_latlon_from_xyz latlon_vector_to_xyz_vector xyz_vector_rotation_backward xyz_vector_rotation_forward
         xyz_vector_to_latlon_vector)
    { printf 'module hybrid_seaice_mesh\n  use mpas_kind_types\n  implicit none\n  public\ncontains\n'
      hcut "${v842}/mpas_seaice_mesh.F" "${rot[@]}"
      printf 'end module hybrid_seaice_mesh\n'; } > hybrid_seaice_mesh.F90
    { printf 'module hybrid_seaice_forcing\n  use mpas_derived_types\n  use mpas_pool_routines\n'
      printf '  use mpas_timekeeping\n  use mpas_kind_types\n  implicit none\n  public\ncontains\n'
      hcut "${v842}/mpas_seaice_forcing.F" post_atmospheric_coupling post_oceanic_coupling \
          | sed 's/^\( *use \)seaice_mesh, only:/\1hybrid_seaice_mesh, only:/'
      hcut "${v842}/mpas_seaice_initialize.F" seaice_init_post_clock_advance
      printf 'end module hybrid_seaice_forcing\n'; } > hybrid_seaice_forcing.F90
    host_use=$(sed -n '58,68p;75p;78p' "${isrc}/driver/ice_comp_mct.F" \
        | sed -e 's/^\( *use \)seaice_constants, only:/\1hybrid_seaice_constants, only:/' \
              -e 's/^\( *use \)seaice_mesh, only:/\1hybrid_seaice_mesh, only:/')
    host_decl=$(sed -n '124p' "${isrc}/driver/ice_comp_mct.F")
    {
        printf 'module ice_comp_mct_cut\n'
        printf '  use seq_flds_mod\n  use mpassi_cpl_indices\n  use mpas_derived_types\n  use mpas_pool_routines\n'
        printf '  use mpas_kind_types\n  use mpas_dmpar\n'
        printf '%s\n' "${host_use}"
        printf '  implicit none\n  public\n'
        printf '%s\n' "${host_decl}"
        printf 'contains\n'
        awk '/^ subroutine ice_import_mct\(/{on=1} on{print} /^ end subroutine ice_import_mct!/{on=0}' "${isrc}/driver/ice_comp_mct.F"
        awk '/^ subroutine ice_export_mct\(/{on=1} on{print} /^ end subroutine ice_export_mct!/{on=0}' "${isrc}/driver/ice_comp_mct.F"
        awk '/^   subroutine basal_pressure\(/{on=1} on{print} /^   end subroutine basal_pressure!/{on=0}' "${isrc}/driver/ice_comp_mct.F"
        awk '/^   subroutine frazil_mass\(/{on=1} on{print} /^   end subroutine frazil_mass!/{on=0}' "${isrc}/driver/ice_comp_mct.F"
        printf 'end module ice_comp_mct_cut\n'
    } > ice_comp_mct_cut.F90
    for want in ice_import_mct:ice_comp_mct_cut.F90 ice_export_mct:ice_comp_mct_cut.F90 \
                basal_pressure:ice_comp_mct_cut.F90 frazil_mass:ice_comp_mct_cut.F90 \
                post_atmospheric_coupling:hybrid_seaice_forcing.F90 post_oceanic_coupling:hybrid_seaice_forcing.F90 \
                seaice_init_post_clock_advance:hybrid_seaice_forcing.F90 "${rot[@]/%/:hybrid_seaice_mesh.F90}"; do
        IFS=: read -r r file <<< "${want}"
        if [[ $(grep -cE "^ *(end )?subroutine ${r}([( !]|$)" "${file}") -ne 2 ]]; then
            echo "${r} was not cut out whole (${file})" >&2
            exit 3
        fi
    done
    if [[ $(printf '%s\n' "${host_use}" | grep -cE 'use hybrid_seaice_constants, only: coupleAlarmID|^ +pii$|use hybrid_seaice_mesh, only: seaice_latlon_vector_rotation_backward$|use icepack_intfc, only: icepack_sea_freezing_temperature$') -ne 4 \
          || "${host_decl}" != "   type (domain_type), pointer :: domain" \
          || $(grep -c 'use hybrid_seaice_mesh, only:' hybrid_seaice_forcing.F90) -ne 2 ]]; then
        echo "ice_comp_mct.F's or mpas_seaice_forcing.F's use lines moved" >&2
        exit 3
    fi
    hflags=(-c -cpp -O0 -ffp-contract=off -ffree-form -ffree-line-length-none -DNDEBUG -I"${col_obj}"
            -I"${e3sm}/share/include" "${mctinc[@]}")
    cp "${build_dir}/merge/mct_mod.F90" mct_mod.F90
    "${fc[@]}" "${hflags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
    "${fc[@]}" "${hflags[@]}" "${script_dir}/e3sm_standins.F90"
    "${fc[@]}" "${hflags[@]}" mct_mod.F90
    "${fc[@]}" "${hflags[@]}" "${isrc}/driver/mpassi_cpl_indices.F"
    "${fc[@]}" "${hflags[@]}" "${script_dir}/hybrid_seaice_shims.F90"
    "${fc[@]}" "${hflags[@]}" hybrid_seaice_mesh.F90
    "${fc[@]}" "${hflags[@]}" hybrid_seaice_forcing.F90
    "${fc[@]}" "${hflags[@]}" ice_comp_mct_cut.F90
    "${fc[@]}" "${hflags[@]}" "${script_dir}/run_hybrid_seaice.F90"
    component=(seaice_time_integration_cut.o mpas_seaice_velocity_solver.o seaice_diagnostics_cut.o
               mpas_seaice_advection.o mpas_seaice_advection_incremental_remap.o
               mpas_seaice_advection_incremental_remap_tracers.o rbf_standins.o
               mpas_seaice_velocity_solver_variational.o mpas_seaice_velocity_solver_constitutive_relation.o
               mpas_seaice_velocity_solver_wachspress.o mpas_seaice_velocity_solver_pwl.o
               mpas_seaice_velocity_solver_variational_shared.o mpas_seaice_numerics.o
               mpas_seaice_velocity_solver_weak.o step_standins.o seaice_mesh_interpolation.o mpas_seaice_column.o remap_standins.o
               mpas_seaice_constants.o "ice_*.o" oracle_stream.o stubs.o mpas_kind_types.o)
    comp_paths=()
    for o in "${component[@]}"; do for f in "${col_obj}"/${o}; do comp_paths+=("${f}"); done; done
    libm_objects=()
    while read -r object; do libm_objects+=("${object}"); done \
        < <(bash "${script_dir}/../oracle_libm/build_host_libm.sh" 2> libm.txt)
    "${fc[@]}" -o "${build_dir}/run_hybrid_seaice" run_hybrid_seaice.o ice_comp_mct_cut.o hybrid_seaice_forcing.o \
        hybrid_seaice_mesh.o hybrid_seaice_shims.o mpassi_cpl_indices.o mct_mod.o e3sm_standins.o shr_kind_mod.o \
        "${comp_paths[@]}" "${mctlib[@]}" \
        ${libm_objects[@]+"${libm_objects[@]}"}
    if command -v objdump >/dev/null; then
        objdump -d ice_comp_mct_cut.o hybrid_seaice_forcing.o hybrid_seaice_mesh.o run_hybrid_seaice.o > disassembly.txt
        if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly.txt > fma.txt; then
            echo "an object contains an FMA instruction (${obj}/fma.txt)" >&2
            exit 5
        fi
    fi
    echo "built ${build_dir}/run_hybrid_seaice"
fi

# ---------------------------------------------------------------- the surface fractions
# seq_frac_set and seq_frac_check are cut byte for byte out of
# driver-mct/main/seq_frac_mct.F90 into a module of the same name whose head
# is the host module's own (lines 143-182 and 184-228: its use lines, its
# switches, eps_* and the mapper pointers; seq_frac_init's public line left
# out, as it is not cut) plus a harness setter for the private
# seq_frac_dead.  seq_map_map, seq_map_avNormAvF and seq_map_avNormArr are
# cut the same way out of seq_map_mod.F90 into a module of that name whose
# head is the host's use lines (14-17 and 19-23; shr_mct_mod's map-file
# readers are not reached) and its seq_map_avNorm interface (41-44).
# seq_map_type_mod is the pinned type seq_map, cut out of its file.
# mct_mod is written from the pinned share/util/mct_mod.F90's own `use m_*,
# only:` renames, its two flags and its mct_rearr_rearrange_fldlist (cut
# verbatim), over the pinned MCT and the share layer's stand-ins.
# Compiled verbatim: shr_kind_mod and shr_const_mod.  frac_standins_base.F90
# and frac_standins.F90 hold the rest (no arithmetic).
obj="${build_dir}/frac"
rm -rf "${obj}" && mkdir -p "${obj}" && cd "${obj}"
drv="${e3sm}/driver-mct/main"
cut() {  # cut FILE NAME KIND: a routine of that kind, from its first line to its end line
    awk -v r="$2" -v k="$3" '$0 ~ "^ *"k" "r"\\(" {on=1} on{print} $0 ~ "^ *end "k" "r"( |$)" {on=0}' "$1"
}
{
    printf 'module mct_mod\n'
    grep -E '^ *use (shr_mpi_mod|shr_sys_mod) ' "${e3sm}/share/util/mct_mod.F90"
    grep -E '^ *use m_[A-Za-z0-9_]+ +,only:' "${e3sm}/share/util/mct_mod.F90"
    printf '  use shr_kind_mod, only: IN => SHR_KIND_IN\n  implicit none\n'
    grep -E '^ *logical,public :: mct_use(alltoall|vector) = \.false\.$' "${e3sm}/share/util/mct_mod.F90"
    printf 'contains\n'
    cut "${e3sm}/share/util/mct_mod.F90" mct_rearr_rearrange_fldlist subroutine
    printf 'end module mct_mod\n'
} > mct_mod.F90
{
    printf 'module seq_map_type_mod\n'
    sed -n '/^ *use shr_kind_mod *, only: R8/p;/^ *use shr_kind_mod *, only: CL/p' "${drv}/seq_map_type_mod.F90"
    printf '  use mct_mod\n  implicit none\n'
    awk '/^ *type seq_map *$/{on=1} on{print} /^ *end type seq_map *$/{on=0}' "${drv}/seq_map_type_mod.F90"
    printf 'end module seq_map_type_mod\n'
} > seq_map_type_cut.F90
{
    printf 'module seq_map_mod\n'
    sed -n '14,17p;19,23p' "${drv}/seq_map_mod.F90"
    printf '  implicit none\n  save\n  private\n  public :: seq_map_map\n'
    sed -n '41,44p' "${drv}/seq_map_mod.F90"
    printf 'contains\n'
    for r in seq_map_map seq_map_avNormAvF seq_map_avNormArr; do cut "${drv}/seq_map_mod.F90" "${r}" subroutine; done
    printf 'end module seq_map_mod\n'
} > seq_map_cut.F90
{
    sed -n '143,182p;184,228p' "${drv}/seq_frac_mct.F90"
    printf '  public seq_frac_oracle_set_dead\n'
    sed -n '229p' "${drv}/seq_frac_mct.F90"
    for r in seq_frac_set seq_frac_check; do cut "${drv}/seq_frac_mct.F90" "${r}" subroutine; done
    printf '  ! the harness: seq_frac_init sets this from the coupler (dead models)\n'
    printf '  subroutine seq_frac_oracle_set_dead(dead)\n    logical, intent(in) :: dead\n'
    printf '    seq_frac_dead = dead\n  end subroutine seq_frac_oracle_set_dead\n'
    printf 'end module seq_frac_mct\n'
} > seq_frac_cut.F90
for want in 'subroutine mct_rearr_rearrange_fldlist:mct_mod.F90' 'type seq_map:seq_map_type_cut.F90' \
            'subroutine seq_map_map:seq_map_cut.F90' 'subroutine seq_map_avNormAvF:seq_map_cut.F90' \
            'subroutine seq_map_avNormArr:seq_map_cut.F90' 'subroutine seq_frac_set:seq_frac_cut.F90' \
            'subroutine seq_frac_check:seq_frac_cut.F90'; do
    if [[ $(grep -cE "^ *(end )?${want%%:*}( |\\(|$)" "${want##*:}") -ne 2 ]]; then
        echo "a routine was not cut out whole (${want%%:*})" >&2
        exit 3
    fi
done
if [[ "$(sed -n '143p;183p;229p' "${drv}/seq_frac_mct.F90" | tr -d ' ')" != $'moduleseq_frac_mct\npublicseq_frac_init\ncontains' \
      || "$(sed -n '18p;41p;44p' "${drv}/seq_map_mod.F90" | tr -s ' ')" != \
         $' use shr_mct_mod, only: shr_mct_sMatPInitnc, shr_mct_queryConfigFile\n interface seq_map_avNorm\n end interface seq_map_avNorm' ]]; then
    echo "seq_frac_mct.F90's or seq_map_mod.F90's module head moved" >&2
    exit 3
fi
fflags=(-c -cpp -O0 -ffp-contract=off -ffree-line-length-none "${mctinc[@]}")
"${fc[@]}" "${fflags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
"${fc[@]}" "${fflags[@]}" "${e3sm}/share/util/shr_const_mod.F90"
"${fc[@]}" "${fflags[@]}" "${script_dir}/frac_standins_base.F90"
"${fc[@]}" "${fflags[@]}" mct_mod.F90
"${fc[@]}" "${fflags[@]}" seq_map_type_cut.F90
"${fc[@]}" "${fflags[@]}" "${script_dir}/frac_standins.F90"
"${fc[@]}" "${fflags[@]}" seq_map_cut.F90
"${fc[@]}" "${fflags[@]}" seq_frac_cut.F90
"${fc[@]}" "${fflags[@]}" "${script_dir}/run_seq_frac.F90"
"${fc[@]}" -o "${build_dir}/run_seq_frac" ./*.o "${mctlib[@]}"
if command -v objdump >/dev/null; then
    objdump -d seq_frac_cut.o seq_map_cut.o mct_mod.o "${build_dir}/mct/mct/m_MatAttrVectMul.o" \
        "${build_dir}/mct/mct/m_Rearranger.o" > disassembly.txt
    if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly.txt > fma.txt; then
        echo "an object contains an FMA instruction (${obj}/fma.txt)" >&2
        exit 5
    fi
fi
nm -u seq_frac_cut.o seq_map_cut.o > undefined.txt
if grep -E '\b(exp|log|pow|sqrt|sin|cos|tan|atan|atan2|asin|acos|cbrt|erf)[fl]?\b' undefined.txt; then
    echo "seq_frac_set or seq_map_map calls libm" >&2
    exit 6
fi
echo "built ${build_dir}/run_seq_frac"

# ---------------------------------------------------------------- the atmosphere-ocean flux
# seq_flux_init_mct, seq_flux_ocnalb_mct and seq_flux_atmocn_mct are cut
# byte for byte out of driver-mct/main/seq_flux_mct.F90 into a module of the
# same name whose head is the host module's own (lines 1-23 and 32-214: its
# use lines, its private data and the index variables; of its public lines
# only those of the three routines cut, 24, 28 and 30) plus harness setters
# for the private seq_flux_atmocn_minwind and seq_flux_mct_albdif/albdir
# (seq_flux_readnl_mct reads them from the namelist).
# Compiled verbatim: shr_kind_mod, shr_const_mod, shr_orb_mod,
# water_isotopes and shr_flux_mod.  mct_mod is written as for the fractions, with its
# `use shr_const_mod` (seq_flux_mct takes SHR_CONST_PI through it).
# flux_standins_base.F90 and flux_standins.F90 hold the rest (no
# arithmetic).
obj="${build_dir}/flux"
rm -rf "${obj}" && mkdir -p "${obj}" && cd "${obj}"
{
    printf 'module mct_mod\n'
    grep -E '^ *use (shr_mpi_mod|shr_sys_mod|shr_const_mod) ' "${e3sm}/share/util/mct_mod.F90"
    grep -E '^ *use m_[A-Za-z0-9_]+ +,only:' "${e3sm}/share/util/mct_mod.F90"
    printf '  use shr_kind_mod, only: IN => SHR_KIND_IN\n  implicit none\n'
    grep -E '^ *logical,public :: mct_use(alltoall|vector) = \.false\.$' "${e3sm}/share/util/mct_mod.F90"
    printf 'end module mct_mod\n'
} > mct_mod.F90
{
    sed -n '1,23p;24p;28p;30p' "${drv}/seq_flux_mct.F90"
    printf '  public seq_flux_oracle_set_minwind, seq_flux_oracle_set_albedos\n'
    sed -n '32,214p' "${drv}/seq_flux_mct.F90"
    for r in seq_flux_init_mct seq_flux_ocnalb_mct seq_flux_atmocn_mct; do
        cut "${drv}/seq_flux_mct.F90" "${r}" subroutine
    done
    printf '  ! the harness: seq_flux_readnl_mct sets this from the namelist\n'
    printf '  subroutine seq_flux_oracle_set_minwind(minwind)\n    real(r8), intent(in) :: minwind\n'
    printf '    seq_flux_atmocn_minwind = minwind\n  end subroutine seq_flux_oracle_set_minwind\n'
    printf '  ! the harness: seq_flux_readnl_mct sets these from the namelist\n'
    printf '  subroutine seq_flux_oracle_set_albedos(albdif, albdir)\n    real(r8), intent(in) :: albdif, albdir\n'
    printf '    seq_flux_mct_albdif = albdif\n    seq_flux_mct_albdir = albdir\n'
    printf '  end subroutine seq_flux_oracle_set_albedos\n'
    printf 'end module seq_flux_mct\n'
} > seq_flux_cut.F90
for want in 'seq_flux_init_mct' 'seq_flux_ocnalb_mct' 'seq_flux_atmocn_mct'; do
    if [[ $(grep -cE "^ *(end )?subroutine ${want}( |\\(|$)" seq_flux_cut.F90) -ne 2 ]]; then
        echo "a routine was not cut out whole (${want})" >&2
        exit 3
    fi
done
if [[ "$(sed -n '1p;24,26p;28p;30,31p;214p' "${drv}/seq_flux_mct.F90" | tr -d ' ')" != \
      $'moduleseq_flux_mct\npublicseq_flux_init_mct\npublicseq_flux_readnl_mct\npublicseq_flux_initexch_mct\npublicseq_flux_ocnalb_mct\npublicseq_flux_atmocn_mct\npublicseq_flux_atmocnexch_mct\ncontains' ]]; then
    echo "seq_flux_mct.F90's module head moved" >&2
    exit 3
fi
fflags=(-c -cpp -O0 -ffp-contract=off -ffree-line-length-none "${mctinc[@]}")
"${fc[@]}" "${fflags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
"${fc[@]}" "${fflags[@]}" "${e3sm}/share/util/shr_const_mod.F90"
"${fc[@]}" "${fflags[@]}" "${script_dir}/flux_standins_base.F90"
"${fc[@]}" "${fflags[@]}" "${e3sm}/share/util/shr_orb_mod.F90"
"${fc[@]}" "${fflags[@]}" "${e3sm}/share/util/water_isotopes.F90"
"${fc[@]}" "${fflags[@]}" "${e3sm}/share/util/shr_flux_mod.F90"
"${fc[@]}" "${fflags[@]}" mct_mod.F90
"${fc[@]}" "${fflags[@]}" "${script_dir}/flux_standins.F90"
"${fc[@]}" "${fflags[@]}" seq_flux_cut.F90
"${fc[@]}" "${fflags[@]}" "${script_dir}/run_flux_atmocn.F90"
"${fc[@]}" "${fflags[@]}" "${script_dir}/run_flux_ocnalb.F90"
"${fc[@]}" "${fflags[@]}" "${script_dir}/probe_glibc_trig.F90"
# The orbital albedo's sin, cos, asin and pow (shr_orb_decl, shr_orb_cosz, cosz**1.7) are glibc's words.
# On a glibc host gfortran's calls reach glibc itself; elsewhere (Apple's libm differs on ~4% of
# arguments) glibc_trig_host.cpp, the repository's transcriptions compiled for the host, is linked
# into run_flux_ocnalb and takes the calls' place.
trig_objects=()
if getconf GNU_LIBC_VERSION >/dev/null 2>&1; then
    echo "libm: host glibc ($(getconf GNU_LIBC_VERSION))" > libm.txt
else
    read -r -a cxx <<< "${CXX:-c++}"
    "${cxx[@]}" -w -c -O0 -ffp-contract=off -std=c++17 -fno-exceptions -fno-rtti -I"${script_dir}/../../woof/backend/host" \
        -I"${script_dir}/../../woof/core/kernels" -I"${script_dir}/../glibc239_libm_gpu" \
        "${script_dir}/glibc_trig_host.cpp" -o glibc_trig_host.o
    trig_objects=(glibc_trig_host.o)
    echo "libm: tools/e3sm_coupler_oracle/glibc_trig_host.cpp (glibc 2.39 transcriptions; host libm is not glibc)" > libm.txt
fi
"${fc[@]}" -o "${build_dir}/run_flux_atmocn" $(ls ./*.o | grep -v 'run_flux_ocnalb.o\|probe_glibc_trig.o\|glibc_trig_host.o') "${mctlib[@]}"
"${fc[@]}" -o "${build_dir}/run_flux_ocnalb" $(ls ./*.o | grep -v 'run_flux_atmocn.o\|probe_glibc_trig.o\|glibc_trig_host.o') \
    "${mctlib[@]}" ${trig_objects[@]+"${trig_objects[@]}"}
"${fc[@]}" -o "${build_dir}/probe_glibc_trig" probe_glibc_trig.o ${trig_objects[@]+"${trig_objects[@]}"}
# the calls reached glibc's words (arguments where Apple's libm differs)
{
    "${build_dir}/probe_glibc_trig" sin -2.2040142060146204
    "${build_dir}/probe_glibc_trig" cos -0.85980855263532252
    "${build_dir}/probe_glibc_trig" asin -0.92312369864367438
    "${build_dir}/probe_glibc_trig" pow 0.3 1.7
} > probe.txt
if ! cmp -s probe.txt "${script_dir}/glibc_trig_probe.expected"; then
    echo "gfortran's sin, cos, asin or pow did not return glibc's words (${obj}/probe.txt)" >&2
    exit 6
fi
if command -v objdump >/dev/null; then
    objdump -d seq_flux_cut.o shr_flux_mod.o > disassembly.txt
    if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly.txt > fma.txt; then
        echo "an object contains an FMA instruction (${obj}/fma.txt)" >&2
        exit 5
    fi
fi
if command -v objdump >/dev/null && objdump --version 2>&1 | grep -q 'GNU objdump'; then
    # the functions shr_flux_atmOcn calls (its relocations): of libm exactly
    # exp, log, atan and pow (x**0.5), and libgcc's __powidf2 (x**4)
    objdump -dr --no-show-raw-insn --disassemble=__shr_flux_mod_MOD_shr_flux_atmocn shr_flux_mod.o \
        | grep -oE 'R_X86_64_PLT32\s+\S+' | awk '{print $2}' | sed 's/-0x4$//' | sort -u > atmocn_calls.txt
    if [[ "$(grep -xE '(exp|log|pow|sqrt|sin|cos|tan|atan|atan2|asin|acos|cbrt|erf|tanh|log10|__powidf2)[fl]?' \
             atmocn_calls.txt | tr '\n' ' ')" != '__powidf2 atan exp log pow ' ]]; then
        echo "shr_flux_atmOcn's maths calls changed (${obj}/atmocn_calls.txt)" >&2
        exit 6
    fi
    # the other schemes' (COARE, UA, the diurnal cycle) and their functions'
    for want in "shr_flux_atmocn_ua:__powidf2 log pow " "shr_flux_atmocn_diurnal:__powidf2 atan exp log pow " \
                "psi_ua:atan log pow " "qsat_ua:exp " "rough_ua:exp pow " "cuberoot:pow " \
                "cor30a:__powidf2 exp log pow " "psiuo:atan exp log pow " "psit_30:atan exp log pow "; do
        fn=${want%%:*}
        objdump -dr --no-show-raw-insn --disassemble=__shr_flux_mod_MOD_${fn} shr_flux_mod.o \
            | grep -oE 'R_X86_64_PLT32\s+\S+' | awk '{print $2}' | sed 's/-0x4$//' | sort -u > "${fn}_calls.txt"
        if [[ "$(grep -xE '(exp|log|pow|sqrt|sin|cos|tan|atan|atan2|asin|acos|cbrt|erf|tanh|log10|__powidf2)[fl]?' \
                 "${fn}_calls.txt" | tr '\n' ' ')" != "${want#*:}" ]]; then
            echo "${fn}'s maths calls changed (${obj}/${fn}_calls.txt)" >&2
            exit 6
        fi
    done
fi
# the cut's only libm call is seq_flux_ocnalb_mct's cosz**1.7 (pow); shr_orb_mod's (compiled verbatim, all
# its routines) are trig: the albedo reaches shr_orb_decl's and shr_orb_cosz's sin, cos and asin
# (floor, when it is a call, is exact)
nm -u seq_flux_cut.o shr_orb_mod.o > undefined.txt
if [[ "$(sed 's/^ *\(U \)\{0,1\}_\{0,1\}//; s/@.*//' undefined.txt | grep -xE '(exp|log|sqrt|sin|cos|tan|atan|atan2|asin|acos|cbrt|erf|pow)[fl]?' \
         | sort -u | tr '\n' ' ')" != 'acos asin atan cos pow sin tan ' ]] \
   || nm -u seq_flux_cut.o | sed 's/^ *\(U \)\{0,1\}_\{0,1\}//; s/@.*//' | grep -xE '(exp|log|sqrt|sin|cos|tan|atan|atan2|asin|acos|cbrt|erf)[fl]?'; then
    echo "the cut's libm calls changed (${obj}/undefined.txt)" >&2
    exit 6
fi
echo "built ${build_dir}/run_flux_atmocn"
echo "built ${build_dir}/run_flux_ocnalb"

# ---------------------------------------------------------------- the ocean-input accumulation
# prep_ocn_accum and prep_ocn_accum_avg are cut byte for byte out of
# driver-mct/main/prep_ocn_mod.F90 into a module of that name whose head is
# the host's own lines for what they use (3, 8, 17, 18, 20 and 21: r8, the
# instance count, the timers, mct_mod, the component getters and
# components) and declare (106-107: the accumulator and its count; 110:
# mpicom_CPLID), with the accumulator made public for the driver (it is
# private in E3SM; prep_ocn_init sets it up, as the driver does).
# mct_mod is written from the pinned share/util/mct_mod.F90's own `use m_*,
# only:` renames and flags with its mct_avect_accum and mct_aVect_avg cut
# verbatim.  Compiled verbatim: shr_kind_mod.  accum_standins.F90 holds the
# rest (no arithmetic).
obj="${build_dir}/accum"
rm -rf "${obj}" && mkdir -p "${obj}" && cd "${obj}"
{
    printf 'module mct_mod\n'
    grep -E '^ *use m_[A-Za-z0-9_]+ +,only:' "${e3sm}/share/util/mct_mod.F90"
    printf '  use shr_kind_mod, only: R8 => SHR_KIND_R8, IN => SHR_KIND_IN\n  implicit none\n'
    grep -E '^ *logical,public :: mct_use(alltoall|vector) = \.false\.$' "${e3sm}/share/util/mct_mod.F90"
    printf '  private :: R8, IN\ncontains\n'
    cut "${e3sm}/share/util/mct_mod.F90" mct_avect_accum subroutine
    cut "${e3sm}/share/util/mct_mod.F90" mct_aVect_avg subroutine
    printf 'end module mct_mod\n'
} > mct_mod.F90
host=$(sed -n '3p;8p;17p;18p;20p;21p' "${drv}/prep_ocn_mod.F90")
decl=$(sed -n '106,107p;110p' "${drv}/prep_ocn_mod.F90")
if [[ "${host}" != *'r8 => SHR_KIND_R8'* || "${host}" != *'num_inst_ocn'* || "${host}" != *'use t_drv_timers_mod'* \
      || "${host}" != *'use mct_mod'* || "${host}" != *'component_get_x2c_cx'* || "${host}" != *'only: ocn,'* \
      || "${decl}" != *':: x2oacc_ox(:)'* || "${decl}" != *':: x2oacc_ox_cnt'* || "${decl}" != *':: mpicom_CPLID'* ]]; then
    echo "prep_ocn_mod.F90's head is not where the cut expects it" >&2
    exit 3
fi
{
    printf 'module prep_ocn_mod\n'
    printf '%s\n' "${host}"
    printf '  implicit none\n  save\n  private\n'
    printf '  public :: prep_ocn_accum, prep_ocn_accum_avg\n'
    printf '  ! the harness: prep_ocn_init sets these up\n  public :: x2oacc_ox, x2oacc_ox_cnt\n'
    printf '%s\n' "${decl}"
    printf 'contains\n'
    for r in prep_ocn_accum prep_ocn_accum_avg; do cut "${drv}/prep_ocn_mod.F90" "${r}" subroutine; done
    printf 'end module prep_ocn_mod\n'
} > prep_ocn_accum_cut.F90
for want in 'prep_ocn_accum:prep_ocn_accum_cut.F90' 'prep_ocn_accum_avg:prep_ocn_accum_cut.F90' \
            'mct_avect_accum:mct_mod.F90' 'mct_aVect_avg:mct_mod.F90'; do
    if [[ $(grep -cE "^ *(end )?subroutine ${want%%:*}( |\\(|$)" "${want#*:}") -ne 2 ]]; then
        echo "a routine was not cut out whole (${want})" >&2
        exit 3
    fi
done
aflags=(-c -cpp -O0 -ffp-contract=off -ffree-line-length-none "${mctinc[@]}")
"${fc[@]}" "${aflags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
"${fc[@]}" "${aflags[@]}" mct_mod.F90
"${fc[@]}" "${aflags[@]}" "${script_dir}/accum_standins.F90"
"${fc[@]}" "${aflags[@]}" prep_ocn_accum_cut.F90
"${fc[@]}" "${aflags[@]}" "${script_dir}/run_ocn_accum.F90"
"${fc[@]}" -o "${build_dir}/run_ocn_accum" ./*.o "${mctlib[@]}"
if command -v objdump >/dev/null; then
    objdump -d mct_mod.o prep_ocn_accum_cut.o > disassembly.txt
    if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly.txt > fma.txt; then
        echo "an object contains an FMA instruction (${obj}/fma.txt)" >&2
        exit 5
    fi
fi
nm -u mct_mod.o prep_ocn_accum_cut.o > undefined.txt
if grep -E '\b(exp|log|pow|sqrt|sin|cos|tan|atan|atan2|asin|acos|cbrt|erf)[fl]?\b' undefined.txt; then
    echo "the accumulation calls libm" >&2
    exit 6
fi
echo "built ${build_dir}/run_ocn_accum"

# ---------------------------------------------------------------- the budget diagnostics
# seq_diag_zero_mct, seq_diag_accum_mct, seq_diag_sum0_mct, seq_diag_atm_mct,
# seq_diag_ocn_mct, seq_diag_ice_mct and seq_diag_print_mct are cut byte for
# byte out of driver-mct/main/seq_diag_mct.F90 into a module of the same
# name whose head is the host module's own (lines 29-63: its use lines;
# 64-65 and 69-73: the public lines of the routines cut, those of the land,
# runoff, land-ice and aVect-dump routines left out as they are not cut;
# 77-453: its constants, the budget tables, the index variables and
# `contains`).  mct_mod is written from the pinned share/util/mct_mod.F90's
# own `use m_*, only:` renames and flags.  Compiled verbatim: shr_kind_mod
# and shr_const_mod.  diag_standins_base.F90 and diag_standins.F90 hold the
# rest (no arithmetic).
obj="${build_dir}/diag"
rm -rf "${obj}" && mkdir -p "${obj}" && cd "${obj}"
{
    printf 'module mct_mod\n'
    grep -E '^ *use (shr_mpi_mod|shr_sys_mod) ' "${e3sm}/share/util/mct_mod.F90"
    grep -E '^ *use m_[A-Za-z0-9_]+ +,only:' "${e3sm}/share/util/mct_mod.F90"
    printf '  implicit none\n'
    grep -E '^ *logical,public :: mct_use(alltoall|vector) = \.false\.$' "${e3sm}/share/util/mct_mod.F90"
    printf 'end module mct_mod\n'
} > mct_mod.F90
diag_src="${drv}/seq_diag_mct.F90"
if [[ "$(sed -n '29p;56p;64p;65p;66p;68p;69p;73p;74p;76p;453p' "${diag_src}" | tr -s ' ')" != \
      $'module seq_diag_mct\n private\n public seq_diag_zero_mct\n public seq_diag_atm_mct\n public seq_diag_lnd_mct\n public seq_diag_glc_mct\n public seq_diag_ocn_mct\n public seq_diag_print_mct\n public seq_diag_avect_mct\n public seq_diag_avdiff_mct\ncontains' ]]; then
    echo "seq_diag_mct.F90's module head moved" >&2
    exit 3
fi
{
    sed -n '29,65p;69,73p;77,453p' "${diag_src}"
    for r in seq_diag_zero_mct seq_diag_accum_mct seq_diag_sum0_mct seq_diag_atm_mct seq_diag_ocn_mct \
             seq_diag_ice_mct seq_diag_print_mct; do
        # seq_diag_print_mct opens with an upper-case SUBROUTINE
        awk -v r="${r}" 'tolower($0) ~ "^ *subroutine "r"\\(" {on=1} on{print} $0 ~ "^ *end subroutine "r"( |$)" {on=0}' \
            "${diag_src}"
    done
    printf 'end module seq_diag_mct\n'
} > seq_diag_cut.F90
for r in seq_diag_zero_mct seq_diag_accum_mct seq_diag_sum0_mct seq_diag_atm_mct seq_diag_ocn_mct \
         seq_diag_ice_mct seq_diag_print_mct; do
    if [[ $(grep -ciE "^ *(end )?subroutine ${r}( |\\(|$)" seq_diag_cut.F90) -ne 2 ]]; then
        echo "a routine was not cut out whole (${r})" >&2
        exit 3
    fi
done
dflags=(-c -cpp -O0 -ffp-contract=off -ffree-line-length-none "${mctinc[@]}")
"${fc[@]}" "${dflags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
"${fc[@]}" "${dflags[@]}" "${e3sm}/share/util/shr_const_mod.F90"
"${fc[@]}" "${dflags[@]}" "${script_dir}/diag_standins_base.F90"
"${fc[@]}" "${dflags[@]}" mct_mod.F90
"${fc[@]}" "${dflags[@]}" "${script_dir}/diag_standins.F90"
"${fc[@]}" "${dflags[@]}" seq_diag_cut.F90
"${fc[@]}" "${dflags[@]}" "${script_dir}/run_seq_diag.F90"
"${fc[@]}" -o "${build_dir}/run_seq_diag" ./*.o "${mctlib[@]}"
if command -v objdump >/dev/null; then
    objdump -d seq_diag_cut.o > disassembly.txt
    if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly.txt > fma.txt; then
        echo "an object contains an FMA instruction (${obj}/fma.txt)" >&2
        exit 5
    fi
fi
nm -u seq_diag_cut.o > undefined.txt
if grep -E '\b(exp|log|pow|sqrt|sin|cos|tan|atan|atan2|asin|acos|cbrt|erf)[fl]?\b' undefined.txt; then
    echo "the budget diagnostics call libm" >&2
    exit 6
fi
echo "built ${build_dir}/run_seq_diag"

# ---------------------------------------------------------------- one coupler interval, chained
# The coupler's own sequence over one or more coupler steps (cime_comp_mod's
# RASM_OPTION1 order, aoflux_grid 'ocn'; the components are scripted from
# the stream): prep_ocn_calc_i2x_ox, seq_flux_atmocn_mct, prep_ocn_mrg,
# prep_ocn_accum and seq_flux_ocnalb_mct; on the ocean's run alarm
# prep_ocn_accum_avg; on the sea ice's prep_ice_calc_o2x_ix,
# prep_ice_calc_a2x_ix and prep_ice_mrg; then seq_frac_set.  Every routine is
# the single-routine oracles' cut, byte for byte, linked together:
# prep_ocn_mod and prep_ice_mod hold the host's use lines (prep_ocn_mod.F90
# 3-21, prep_ice_mod.F90 3-20) and module data (81-113; 62-78), made public
# for the driver (prep_ocn_init and prep_ice_init set them up, as the driver
# does), and their routines and getters; seq_flux_mct, seq_frac_mct,
# seq_map_mod and seq_map_type_mod as in the flux and fractions sections;
# mct_mod from the pinned wrapper's renames with its
# mct_rearr_rearrange_fldlist, mct_avect_accum and mct_aVect_avg cut
# verbatim.  Compiled verbatim: shr_kind_mod, shr_const_mod,
# water_isotopes and shr_flux_mod.  chain_standins_base.F90 and
# chain_standins.F90 hold the rest (no arithmetic).
obj="${build_dir}/interval"
rm -rf "${obj}" && mkdir -p "${obj}" && cd "${obj}"
{
    printf 'module mct_mod\n'
    grep -E '^ *use (shr_mpi_mod|shr_sys_mod|shr_const_mod) ' "${e3sm}/share/util/mct_mod.F90"
    grep -E '^ *use m_[A-Za-z0-9_]+ +,only:' "${e3sm}/share/util/mct_mod.F90"
    printf '  use shr_kind_mod, only: R8 => SHR_KIND_R8, IN => SHR_KIND_IN\n  implicit none\n'
    grep -E '^ *logical,public :: mct_use(alltoall|vector) = \.false\.$' "${e3sm}/share/util/mct_mod.F90"
    printf 'contains\n'
    for r in mct_rearr_rearrange_fldlist mct_avect_accum mct_aVect_avg; do
        cut "${e3sm}/share/util/mct_mod.F90" "${r}" subroutine
    done
    printf 'end module mct_mod\n'
} > mct_mod.F90
cp "${build_dir}/frac/seq_map_type_cut.F90" "${build_dir}/frac/seq_map_cut.F90" "${build_dir}/frac/seq_frac_cut.F90" .
cp "${build_dir}/flux/seq_flux_cut.F90" .
ocn_use=$(sed -n '3,21p' "${drv}/prep_ocn_mod.F90")
ocn_data=$(sed -n '81,113p' "${drv}/prep_ocn_mod.F90")
ice_use=$(sed -n '3,20p' "${drv}/prep_ice_mod.F90")
ice_data=$(sed -n '62,78p' "${drv}/prep_ice_mod.F90")
if [[ "$(printf '%s\n' "${ocn_use}" | head -1)" != *'r8 => SHR_KIND_R8'* \
      || "$(printf '%s\n' "${ocn_use}" | tail -1)" != *'only: ocn, atm, ice, rof, wav, glc'* \
      || "$(printf '%s\n' "${ocn_data}" | head -1 | tr -d ' ')" != '!mappers' \
      || "$(printf '%s\n' "${ocn_data}" | tail -1)" != *':: x2o_average'* \
      || "$(printf '%s\n' "${ice_use}" | head -1)" != *'r8 => SHR_KIND_R8'* \
      || "$(printf '%s\n' "${ice_use}" | tail -1)" != *'only: ice, atm, ocn, glc, rof, wav'* \
      || "$(printf '%s\n' "${ice_data}" | head -1 | tr -d ' ')" != '!mappers' \
      || "$(printf '%s\n' "${ice_data}" | tail -1)" != *':: mpicom_CPLID'* ]]; then
    echo "prep_ocn_mod.F90's or prep_ice_mod.F90's head is not where the cut expects it" >&2
    exit 3
fi
ocn_routines=(prep_ocn_mrg prep_ocn_merge prep_ocn_accum prep_ocn_accum_avg prep_ocn_calc_i2x_ox)
ocn_getters=(prep_ocn_get_mapper_Fa2o prep_ocn_get_mapper_SFi2o)
ice_routines=(prep_ice_mrg prep_ice_merge prep_ice_calc_a2x_ix prep_ice_calc_o2x_ix)
ice_getters=(prep_ice_get_mapper_SFo2i)
{
    printf 'module prep_ocn_mod\n'
    printf '%s\n' "${ocn_use}"
    printf '  implicit none\n  save\n  private\n'
    printf '  public :: %s\n' "${ocn_routines[@]}" "${ocn_getters[@]}"
    printf '  ! the harness: prep_ocn_init sets these up\n'
    printf '  public :: mapper_SFi2o, mapper_Fa2o, a2x_ox, r2x_ox, i2x_ox, g2x_ox, w2x_ox\n'
    printf '  public :: x2oacc_ox, x2oacc_ox_cnt, mpicom_CPLID, x2o_average\n'
    printf '%s\n' "${ocn_data}"
    printf 'contains\n'
    for r in "${ocn_routines[@]}"; do cut "${drv}/prep_ocn_mod.F90" "${r}" subroutine; done
    for r in "${ocn_getters[@]}"; do cut "${drv}/prep_ocn_mod.F90" "${r}" function; done
    printf 'end module prep_ocn_mod\n'
} > prep_ocn_cut.F90
{
    printf 'module prep_ice_mod\n'
    printf '%s\n' "${ice_use}"
    printf '  implicit none\n  save\n  private\n'
    printf '  public :: %s\n' "${ice_routines[@]}" "${ice_getters[@]}"
    printf '  ! the harness: prep_ice_init sets these up\n'
    printf '  public :: mapper_SFo2i, a2x_ix, o2x_ix, g2x_ix, r2x_ix, w2x_ix, mpicom_CPLID\n'
    printf '%s\n' "${ice_data}"
    printf 'contains\n'
    for r in "${ice_routines[@]}"; do cut "${drv}/prep_ice_mod.F90" "${r}" subroutine; done
    for r in "${ice_getters[@]}"; do cut "${drv}/prep_ice_mod.F90" "${r}" function; done
    printf 'end module prep_ice_mod\n'
} > prep_ice_cut.F90
for want in "${ocn_routines[@]/%/:subroutine:prep_ocn_cut.F90}" "${ocn_getters[@]/%/:function:prep_ocn_cut.F90}" \
            "${ice_routines[@]/%/:subroutine:prep_ice_cut.F90}" "${ice_getters[@]/%/:function:prep_ice_cut.F90}" \
            mct_rearr_rearrange_fldlist:subroutine:mct_mod.F90 mct_avect_accum:subroutine:mct_mod.F90 \
            mct_aVect_avg:subroutine:mct_mod.F90; do
    IFS=: read -r r kind file <<< "${want}"
    if [[ $(grep -cE "^ *(end )?${kind} ${r}( |\\(|$)" "${file}") -ne 2 ]]; then
        echo "a routine was not cut out whole (${r})" >&2
        exit 3
    fi
done
iflags=(-c -cpp -O0 -ffp-contract=off -ffree-line-length-none "${mctinc[@]}")
"${fc[@]}" "${iflags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
"${fc[@]}" "${iflags[@]}" "${e3sm}/share/util/shr_const_mod.F90"
"${fc[@]}" "${iflags[@]}" "${script_dir}/chain_standins_base.F90"
"${fc[@]}" "${iflags[@]}" "${e3sm}/share/util/water_isotopes.F90"
"${fc[@]}" "${iflags[@]}" "${e3sm}/share/util/shr_flux_mod.F90"
"${fc[@]}" "${iflags[@]}" mct_mod.F90
"${fc[@]}" "${iflags[@]}" seq_map_type_cut.F90
"${fc[@]}" "${iflags[@]}" "${script_dir}/chain_standins.F90"
"${fc[@]}" "${iflags[@]}" seq_map_cut.F90
"${fc[@]}" "${iflags[@]}" prep_ocn_cut.F90
"${fc[@]}" "${iflags[@]}" prep_ice_cut.F90
"${fc[@]}" "${iflags[@]}" seq_frac_cut.F90
"${fc[@]}" "${iflags[@]}" seq_flux_cut.F90
"${fc[@]}" "${iflags[@]}" "${script_dir}/run_coupler_interval.F90"
"${fc[@]}" -o "${build_dir}/run_coupler_interval" ./*.o "${mctlib[@]}"
if command -v objdump >/dev/null; then
    objdump -d prep_ocn_cut.o prep_ice_cut.o seq_frac_cut.o seq_map_cut.o seq_flux_cut.o shr_flux_mod.o mct_mod.o \
        > disassembly.txt
    if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly.txt > fma.txt; then
        echo "an object contains an FMA instruction (${obj}/fma.txt)" >&2
        exit 5
    fi
fi
nm -u prep_ocn_cut.o prep_ice_cut.o seq_frac_cut.o seq_map_cut.o mct_mod.o > undefined.txt
if grep -E '\b(exp|log|pow|sqrt|sin|cos|tan|atan|atan2|asin|acos|cbrt|erf)[fl]?\b' undefined.txt; then
    echo "the merges, the accumulation, the mapping or the fractions call libm" >&2
    exit 6
fi
echo "built ${build_dir}/run_coupler_interval"

# ---------------------------------------------------------------- the sea ice's import and export
# ice_import_mct, ice_export_mct, basal_pressure and frazil_mass are cut byte
# for byte out of components/mpas-seaice/driver/ice_comp_mct.F into a module
# (ice_comp_mct_cut) whose head names the modules they use (the host
# module's own use lines for seaice_constants, seaice_mesh and icepack_intfc,
# lines 58-68, 75 and 78) and carries the host module's declaration of the
# domain (line 124).  seaice_latlon_vector_rotation_backward and the five
# routines it calls are cut the same way out of mpas_seaice_mesh.F into
# seaice_mesh.  Compiled verbatim: mpassi_cpl_indices.F,
# mpas_seaice_constants.F (with CCSMCOUPLED, as E3SM builds it, so its
# constants are shr_const_mod's) and Icepack's columnphysics (every module,
# as icepack_intfc uses them all).  The MPAS framework is
# tools/mpas_ocean_oracle/stubs.F90.
if [[ -z "${icepack}" ]]; then
    echo "no ICEPACK_SOURCE_ROOT: the sea ice's import and export oracle is not built"
    exit 0
fi
obj="${build_dir}/seaice"
rm -rf "${obj}" && mkdir -p "${obj}" && cd "${obj}"
src="${e3sm}/components/mpas-seaice"
cp "${obj}/../merge/mct_mod.F90" mct_mod.F90
{
    printf 'module seaice_mesh\n  use mpas_kind_types\n  implicit none\n  public\ncontains\n'
    for r in seaice_latlon_vector_rotation_backward seaice_grid_rotation_forward seaice_latlon_from_xyz \
             latlon_vector_to_xyz_vector xyz_vector_rotation_backward xyz_vector_to_latlon_vector; do
        awk -v r="${r}" '$0 ~ "^  subroutine "r"\\(" {on=1} on{print} $0 ~ "^  end subroutine "r"!" {on=0}' \
            "${src}/src/shared/mpas_seaice_mesh.F"
    done
    printf 'end module seaice_mesh\n'
} > seaice_mesh_cut.F90
host_use=$(sed -n '58,68p;75p;78p' "${src}/driver/ice_comp_mct.F")
host_decl=$(sed -n '124p' "${src}/driver/ice_comp_mct.F")
{
    printf 'module ice_comp_mct_cut\n'
    printf '  use seq_flds_mod\n  use mpassi_cpl_indices\n  use mpas_derived_types\n  use mpas_pool_routines\n'
    printf '  use mpas_kind_types\n  use mpas_dmpar\n'
    printf '%s\n' "${host_use}"
    printf '  implicit none\n  public\n'
    printf '%s\n' "${host_decl}"
    printf 'contains\n'
    awk '/^ subroutine ice_import_mct\(/{on=1} on{print} /^ end subroutine ice_import_mct!/{on=0}' "${src}/driver/ice_comp_mct.F"
    awk '/^ subroutine ice_export_mct\(/{on=1} on{print} /^ end subroutine ice_export_mct!/{on=0}' "${src}/driver/ice_comp_mct.F"
    awk '/^   subroutine basal_pressure\(/{on=1} on{print} /^   end subroutine basal_pressure!/{on=0}' "${src}/driver/ice_comp_mct.F"
    awk '/^   subroutine frazil_mass\(/{on=1} on{print} /^   end subroutine frazil_mass!/{on=0}' "${src}/driver/ice_comp_mct.F"
    printf 'end module ice_comp_mct_cut\n'
} > ice_comp_mct_cut.F90
for r in ice_import_mct ice_export_mct basal_pressure frazil_mass; do
    if [[ $(grep -cE "^ *subroutine ${r}\(" ice_comp_mct_cut.F90) -ne 1 \
          || $(grep -cE "^ *end subroutine ${r}!" ice_comp_mct_cut.F90) -ne 1 ]]; then
        echo "${r} was not cut out of ice_comp_mct.F whole" >&2
        exit 3
    fi
done
for r in seaice_latlon_vector_rotation_backward seaice_grid_rotation_forward seaice_latlon_from_xyz \
         latlon_vector_to_xyz_vector xyz_vector_rotation_backward xyz_vector_to_latlon_vector; do
    if [[ $(grep -cE "^  (end )?subroutine ${r}[(!]" seaice_mesh_cut.F90) -ne 2 ]]; then
        echo "${r} was not cut out of mpas_seaice_mesh.F whole" >&2
        exit 3
    fi
done
if [[ $(printf '%s\n' "${host_use}" | grep -cE 'use seaice_constants, only: coupleAlarmID|^ +pii$|use seaice_mesh, only: seaice_latlon_vector_rotation_backward$|use icepack_intfc, only: icepack_sea_freezing_temperature$') -ne 4 \
      || "${host_decl}" != "   type (domain_type), pointer :: domain" ]]; then
    echo "ice_comp_mct.F's module use lines or declarations moved" >&2
    exit 3
fi
# seaice_constants' coupleAlarmID is a character parameter of the host; nothing here reads it
"${fc[@]}" "${oflags[@]}" "${e3sm}/share/util/shr_kind_mod.F90"
"${fc[@]}" "${oflags[@]}" "${e3sm}/share/util/shr_const_mod.F90"
"${fc[@]}" "${oflags[@]}" "${mpas[@]}" "${e3sm}/components/mpas-framework/src/framework/mpas_kind_types.F"
"${fc[@]}" "${oflags[@]}" "${script_dir}/../mpas_ocean_oracle/stubs.F90"
"${fc[@]}" "${oflags[@]}" "${script_dir}/e3sm_standins.F90"
"${fc[@]}" "${oflags[@]}" mct_mod.F90
"${fc[@]}" "${oflags[@]}" "${mpas[@]}" "${src}/driver/mpassi_cpl_indices.F"
"${fc[@]}" "${oflags[@]}" "${mpas[@]}" -DCCSMCOUPLED "${src}/src/shared/mpas_seaice_constants.F"
# Icepack's columnphysics: compiled in dependency order (each pass compiles what it can)
pending=("${icepack}"/columnphysics/icepack_*.F90)
while ((${#pending[@]})); do
    left=()
    for f in "${pending[@]}"; do
        "${fc[@]}" "${oflags[@]}" "${f}" 2>/dev/null || left+=("${f}")
    done
    if ((${#left[@]} == ${#pending[@]})); then
        "${fc[@]}" "${oflags[@]}" "${left[0]}"
        echo "Icepack did not build" >&2
        exit 4
    fi
    pending=("${left[@]}")
done
"${fc[@]}" "${oflags[@]}" seaice_mesh_cut.F90
"${fc[@]}" "${oflags[@]}" ice_comp_mct_cut.F90
"${fc[@]}" "${oflags[@]}" "${script_dir}/run_seaice_coupling.F90"
"${fc[@]}" -o "${build_dir}/run_seaice_coupling" ./*.o "${mctlib[@]}"
if command -v objdump >/dev/null; then
    objdump -d ice_comp_mct_cut.o seaice_mesh_cut.o icepack_mushy_physics.o icepack_therm_shared.o \
        run_seaice_coupling.o > disassembly.txt
    if grep -iE '\s(v?fn?m(add|sub)[0-9a-z]*|fn?m(add|sub))\s' disassembly.txt > fma.txt; then
        echo "an object contains an FMA instruction (${obj}/fma.txt)" >&2
        exit 5
    fi
fi
# the import and export reach no libm; the rotation's sin, cos, asin and
# atan2 are glibc's (the port takes their words, which the driver records)
nm -u ice_comp_mct_cut.o > undefined.txt
if grep -E '\b(exp|log|pow|sqrt|sin|cos|tan|atan|atan2|asin|acos|cbrt|erf)[fl]?\b' undefined.txt; then
    echo "the sea ice's import or export calls libm" >&2
    exit 6
fi
echo "built ${build_dir}/run_seaice_coupling"
