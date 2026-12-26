#!/usr/bin/env bash
# Build and run the convective chem transport oracle (chem_conv_tr = 1,
# grelldrvct) against WRF v4.8.1, once per chem package.
#
#   bash tools/chem_wrf471_oracle/ctrans/build.sh WRF_SRC BUILD_DIR [FIXTURE_ROOT]
#
# share/module_model_constants.F, phys/module_cu_gd.F and
# chem/module_ctrans_grell.F compile whole and unchanged.  stub_ctrans.F90
# supplies only the Registry-generated module_state_description for one
# package (-DPKG_*) and stand-ins for modules only untaken branches reach.
# -O0, and the build fails if any -O0 object imports a libmvec _ZGV* symbol
# (positive control included).
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "usage: build.sh WRF_SRC BUILD_DIR [FIXTURE_ROOT]" >&2
    exit 2
fi
src=$(realpath "$1")
build=$(realpath -m "$2")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fixtures=$(realpath -m "${3:-${build}/fixtures}")

while read -r sum rel; do
    [[ -z "${sum}" || "${sum}" == \#* ]] && continue
    got=$(sha256sum "${src}/${rel}" | cut -d' ' -f1)
    if [[ "${got}" != "${sum}" ]]; then
        echo "${rel}: sha256 ${got}, pinned ${sum}" >&2
        exit 3
    fi
done < "${here}/SOURCES.sha256"

defines="-DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4 -DDWORDSIZE=8 -DLWORDSIZE=4 -DWRF_CHEM=1"
free="-ffree-form -ffree-line-length-none -fallow-argument-mismatch"
mkdir -p "${build}" "${fixtures}"
: > "${build}/undefined-O0.txt"

printf 'subroutine control(x, n)\n integer :: n, i\n real :: x(n)\n do i = 1, n\n  x(i) = exp(x(i))\n end do\nend subroutine\n' > "${build}/control.f90"
gfortran -c -Ofast -ftree-vectorize -o "${build}/control.o" "${build}/control.f90"
nm -u "${build}/control.o" | grep -q '_ZGV' || {
    echo "libmvec positive control produced no _ZGV symbol; the guard is vacuous" >&2; exit 5; }

for pkg in radm2 radm2sorg gocart_simple dust; do
    dir="${build}/${pkg}"
    mkdir -p "${dir}"
    cd "${dir}"
    fc="gfortran -c -O0 -cpp ${defines} -DPKG_${pkg^^} ${free} -I ${dir}"
    guard() {
        nm -u "$1" | sed 's/^ *//' | sort > "undefined-$1.txt"
        cat "undefined-$1.txt" >> "${build}/undefined-O0.txt"
        if grep -q '_ZGV' "undefined-$1.txt"; then
            echo "-O0 object $1 pulled in a libmvec vector symbol" >&2
            exit 4
        fi
    }
    ${fc} "${here}/stub_ctrans.F90"; guard stub_ctrans.o
    ${fc} "${here}/../oracle_io.F90"; guard oracle_io.o
    objs=(stub_ctrans.o oracle_io.o)
    for rel in share/module_model_constants.F phys/module_cu_gd.F chem/module_ctrans_grell.F; do
        obj=$(basename "${rel}" .F).o
        ${fc} -o "${obj}" "${src}/${rel}"
        guard "${obj}"
        objs+=("${obj}")
    done
    ${fc} -o run_ctrans.o "${here}/run_ctrans.F90"; guard run_ctrans.o
    gfortran -o run_ctrans "${objs[@]}" run_ctrans.o
    rm -rf "${fixtures:?}/${pkg}"
    mkdir -p "${fixtures}/${pkg}"
    ./run_ctrans "${fixtures}/${pkg}" > run_ctrans-stdout.txt
    mv "${fixtures}/${pkg}/case"/* "${fixtures}/${pkg}/" && rmdir "${fixtures}/${pkg}/case"
done
(cd "${fixtures}" && find . \( -name '*.bin' -o -name MANIFEST.txt \) \
    | LC_ALL=C sort | xargs sha256sum > oracle-sha256sums.txt)

{
    echo "# gfortran: $(gfortran --version | head -1)"
    echo "# glibc:    $(ldd --version 2>&1 | head -1 || true)"
    echo "# -O0 libm symbols the reference calls:"
    grep -E 'expf|powf|logf|log10f|sqrtf|exp$|log$|pow$|__powi|_ZGV' "${build}/undefined-O0.txt" | sort -u || true
} > "${build}/libm-report.txt"
cat "${here}/SOURCES.sha256" > "${build}/oracle-source-sha256sums.txt"
(cd "${here}" && sha256sum ./*.F90 ./*.py ./build.sh | sed 's#  \./#  tools/chem_wrf471_oracle/ctrans/#') >> "${build}/oracle-source-sha256sums.txt"
echo "ctrans oracle built in ${build}; fixtures in ${fixtures}"
