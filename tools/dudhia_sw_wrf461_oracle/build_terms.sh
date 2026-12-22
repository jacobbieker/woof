#!/usr/bin/env bash
# Aerosol and eclipse extension of the Dudhia shortwave column oracle.
#
#   build_terms.sh WRF_SOURCE_ROOT BUILD_DIR
#
# BUILD_DIR must hold a finished build.sh run (its module objects, inputs
# and dudhia-wrf-O0.bin).  Compiles run_swrad_terms.F90 against the same
# -O0 reference object and writes into BUILD_DIR:
#   dudhia-terms.bin / .npz      make_terms.py's pm2_5_dry, pm2_5_water, obscur
#   dudhia-terms-wrf-O0.bin      SWRAD with those terms, reference of record
#   dudhia-terms-zero-wrf-O0.bin SWRAD with the terms present and all +0;
#                                must be byte-identical to dudhia-wrf-O0.bin
#   terms-sha256sums.txt
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: build_terms.sh WRF_SOURCE_ROOT BUILD_DIR" >&2
    exit 2
fi
source_root=$(realpath "$1")
build_dir=$(realpath "$2")
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python3}

pinned_commit="d66e442fccc04111067e29274c9f9eaccc3cef28"
head_commit=$(git -C "${source_root}" rev-parse HEAD)
if [[ "${head_commit}" != "${pinned_commit}" ]]; then
    echo "WRF tree is at ${head_commit}, not pinned ${pinned_commit}" >&2
    exit 3
fi
if ! git -C "${source_root}" diff --quiet HEAD -- \
        share/module_model_constants.F phys/module_ra_sw.F; then
    echo "a compiled WRF Dudhia dependency differs from pinned HEAD" >&2
    exit 3
fi
cd "${build_dir}"
for f in module_model_constants.o module_ra_sw_O0.o module_ra_sw.mod \
        dudhia-inputs.bin dudhia-inputs.npz dudhia-wrf-O0.bin; do
    test -f "$f" || { echo "missing ${f}: run build.sh first" >&2; exit 4; }
done

"${python}" "${script_dir}/make_terms.py" "${build_dir}"
"${python}" "${script_dir}/make_terms.py" "${build_dir}" --zero

fflags=(-O0 -ffp-contract=off -cpp -ffree-form -ffree-line-length-none)
gfortran -c "${fflags[@]}" -I "${build_dir}" \
    "${script_dir}/run_swrad_terms.F90"
gfortran -o run_swrad_terms_O0 module_model_constants.o module_ra_sw_O0.o \
    run_swrad_terms.o

./run_swrad_terms_O0 dudhia-inputs.bin dudhia-terms.bin \
    dudhia-terms-wrf-O0.bin
./run_swrad_terms_O0 dudhia-inputs.bin dudhia-terms-zero.bin \
    dudhia-terms-zero-wrf-O0.bin
if ! cmp -s dudhia-terms-zero-wrf-O0.bin dudhia-wrf-O0.bin; then
    echo "zero aerosol / no eclipse differs from the base oracle" >&2
    exit 5
fi
echo "zero terms: byte-identical to the base oracle"
if cmp -s dudhia-terms-wrf-O0.bin dudhia-wrf-O0.bin; then
    echo "the terms changed no word" >&2
    exit 5
fi

sha256sum "${source_root}/phys/module_ra_sw.F" \
    "${script_dir}/make_terms.py" "${script_dir}/run_swrad_terms.F90" \
    dudhia-inputs.bin dudhia-terms.bin dudhia-terms.npz \
    dudhia-terms-wrf-O0.bin > terms-sha256sums.txt
cat terms-sha256sums.txt
