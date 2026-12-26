#!/usr/bin/env bash
# Build MPAS-Model v8.4.2's ocean core natively (ocean_model: init and forward
# modes, MPAS's own stream layer over PnetCDF), at RKIND 8 and 4, with the
# oracle's arithmetic flags (-O0 -ffp-contract=off) in place of the gfortran
# target's -O3, plus -ffrontend-optimize: it inlines MATMUL as a plain loop
# (each element summed from zero in index order). At -O0 MATMUL is a call to
# libgfortran, whose x86-64 build picks a variant by CPU at run time (on an
# AVX2 host matmul_r8_avx2, compiled with -ffast-math and FMA), so its words
# would depend on the host; mpas_poly_fit_2 (derivTwo) multiplies with MATMUL.
# The front end's other rewrites (identical function calls evaluated once,
# TRIM and logical short cuts) change no arithmetic. The ocean's particle code
# passes integer communicators, so the build uses the mpi module, not mpi_f08.
#
#   pixi run --manifest-path tools/mpas_ocean_native/pixi.toml -e build \
#       bash tools/mpas_ocean_native/build.sh <MPAS-Model v8.4.2 checkout> <build dir>
#
# The checkout must be MPAS-Dev/MPAS-Model at v8.4.2 (f34984b2; its core_ocean
# Registry.xml is checked against the pin below). The build fetches CVMix
# v0.84-beta and Ocean-BGC 9c31e70 as core_ocean's own get_cvmix.sh and
# get_BGC.sh do. Linux x86-64 (pb); the fixtures are generated there.
set -euo pipefail
src=${1:?MPAS-Model v8.4.2 checkout}
out=${2:?build dir}
registry_sha=818ffa800ef3a9140a4d75b2db63089dfb2088ede8e3a8157236da037e2ea50e
echo "${registry_sha}  ${src}/src/core_ocean/Registry.xml" | sha256sum -c -
: "${CONDA_PREFIX:?run inside the pixi build environment}"
mkdir -p "${out}"
for precision in ${PRECISIONS:-double single}; do
  dir="${out}/${precision}"
  rm -rf "${dir}"
  cp -a "${src}" "${dir}"
  range=""
  # MPAS's single build assigns huge(0D0) to RKIND arrays (mpas_ocn_gm.F),
  # which converts to +Inf only with -fno-range-check (as the oracle builds it)
  [[ ${precision} == single ]] && range=" -fno-range-check"
  sed -i \
    -e "s|\"FFLAGS_OPT = -O3 -ffree-line-length-none -fconvert=big-endian -ffree-form\"|\"FFLAGS_OPT = -O0 -ffp-contract=off -ffrontend-optimize -ffree-line-length-none -fconvert=big-endian -ffree-form${range}\"|" \
    -e '/^gfortran:/,/BUILD_TARGET/ s|"CFLAGS_OPT = -O3"|"CFLAGS_OPT = -O0 -ffp-contract=off"|' \
    -e '/^gfortran:/,/BUILD_TARGET/ s|"CXXFLAGS_OPT = -O3"|"CXXFLAGS_OPT = -O0 -ffp-contract=off"|' \
    -e '/^gfortran:/,/BUILD_TARGET/ s|"LDFLAGS_OPT = -O3"|"LDFLAGS_OPT = -O0"|' \
    "${dir}/Makefile"
  grep -q -- "FFLAGS_OPT = -O0 -ffp-contract=off -ffrontend-optimize" "${dir}/Makefile"
  # fetch CVMix and BGC as the core's Makefile would, then make their
  # Python 2 dependency scripts (build tooling only) run under Python 3
  (cd "${dir}/src/core_ocean" && bash get_cvmix.sh && bash get_BGC.sh) > "${dir}/fetch.log" 2>&1
  sed -i -E "s/^( *)print (.*)$/\1print(\2)/" "${dir}/src/core_ocean/.cvmix_all/src/shared/makedep.py" \
    "${dir}/src/core_ocean/.BGC_all/makedep.py"
  if [[ ${precision} == single ]]; then
    # v8.4.2's single build does not compile as released: CVMix's real kind
    # is always binary64 (cvmix_r8) and mpas_ocn_vmix_cvmix.F passes RKIND
    # reals to it. CVMix is built with cvmix_r8 = RKIND 4; no RKIND 4
    # case runs CVMix (the port refuses it at RKIND 4, as the oracle stubs it).
    kinds="${dir}/src/core_ocean/.cvmix_all/src/shared/cvmix_kinds_and_types.F90"
    sed -i 's|cvmix_r8     = selected_real_kind(15, 307)|cvmix_r8     = selected_real_kind(6)|' "${kinds}"
    grep -q "cvmix_r8     = selected_real_kind(6)" "${kinds}"
    # The same holds for the BGC library (BGC_r8, DMS_r8, MACROS_r8 pointers
    # are bound to RKIND pool arrays); no RKIND 4 case runs ecosys either.
    for m in BGC DMS MACROS; do
      parms="${dir}/src/core_ocean/.BGC_all/${m}_parms.F90"
      sed -i "s|${m}_r8             = selected_real_kind(13)|${m}_r8             = selected_real_kind(6)|" "${parms}"
      grep -q "${m}_r8             = selected_real_kind(6)" "${parms}"
    done
    # okubo_weiss's interfaces to its C eigenvalue solver say c_double,
    # whose real is float in the single build (mpas_ocn_okubo_weiss_eigenvalues.c)
    ow="${dir}/src/core_ocean/analysis_members/mpas_ocn_okubo_weiss.F"
    sed -i 's/c_double/c_float/g' "${ow}"
    if grep -q c_double "${ow}"; then exit 1; fi
  fi
  (cd "${dir}" && make gfortran CORE=ocean PRECISION=${precision} OPENMP=false USE_PIO2=false MPAS_MPI_F08=0 \
      PNETCDF="${CONDA_PREFIX}" > build.log 2>&1) || { tail -40 "${dir}/build.log"; exit 1; }
  test -x "${dir}/ocean_model"
  echo "built ${dir}/ocean_model"
done
