#!/usr/bin/env bash
# WOOF-OPTIN: wrfchem_pnnl
# Build and run the MOSAIC v1 box oracle against WRF v4.8.1.
#
#   bash optional/wrfchem_pnnl/oracle/mosaic/build.sh WRF_SRC BUILD_DIR [FIXTURE_ROOT]
#
# The MOSAIC files in SOURCES.sha256 compile whole and unchanged, from YOUR tree, into BUILD_DIR; nothing of
# them is committed to WOOF.  stub_wrf.F90 supplies wrf_message / wrf_error_fatal / wrf_debug and
# stub_state.F90 the one Registry name (param_first_scalar = 2).  -O0, and the build fails if any -O0 object
# imports a libmvec _ZGV* symbol.  Every case runs in a fresh process; then all of them run in turn in one
# process, as WRF's column loop calls them.  Each set is stacked into FIXTURE_ROOT/cases and
# FIXTURE_ROOT/sequential: one file per array, the case the last dimension.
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

mkdir -p "${build}" "${fixtures}"
cd "${build}"
defines="-DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4 -DDWORDSIZE=8 -DLWORDSIZE=4 -DWRF_CHEM=1"
free="-ffree-form -ffree-line-length-none -fallow-argument-mismatch"
# -finit-local-zero: mesa_estimate_eleliquid reads its local nc(jc_h) before setting it, so plain -O0 gives
# whatever the stack held; every local starts at zero here, and the kernel does the same.
fc="gfortran -c -O0 -finit-local-zero ${ORACLE_COVERAGE:+--coverage} -cpp ${defines} ${free} -I ${build} -I ${here}"

: > undefined-O0.txt
guard() {
    nm -u "$1" | sed 's/^ *//' | sort > "undefined-$1.txt"
    cat "undefined-$1.txt" >> undefined-O0.txt
    if grep -q '_ZGV' "undefined-$1.txt"; then
        echo "-O0 object $1 pulled in a libmvec vector symbol" >&2
        exit 4
    fi
}
objs=()
for f in "${here}/stub_wrf.F90" "${here}/../activate/oracle_io.F90" "${here}/stub_state.F90"; do
    o=$(basename "${f%.*}").o
    ${fc} -o "${o}" "${f}"; guard "${o}"; objs+=("${o}")
done
while read -r _sum rel; do
    [[ -z "${_sum}" || "${_sum}" == \#* ]] && continue
    o=$(basename "${rel%.*}").o
    ${fc} -o "${o}" "${src}/${rel}"; guard "${o}"; objs+=("${o}")
done < "${here}/SOURCES.sha256"

printf 'subroutine control(x, n)\n integer :: n, i\n real :: x(n)\n do i = 1, n\n  x(i) = exp(x(i))\n end do\nend subroutine\n' > control.f90
gfortran -c -Ofast -ftree-vectorize -o control.o control.f90
nm -u control.o | grep -q '_ZGV' || {
    echo "libmvec positive control produced no _ZGV symbol; the guard is vacuous" >&2; exit 5; }

${fc} -o run_mosaic.o "${here}/run_mosaic.F90"; guard run_mosaic.o
gfortran ${ORACLE_COVERAGE:+--coverage} -o run_mosaic "${objs[@]}" run_mosaic.o

rm -rf "${fixtures:?}/cases" "${fixtures:?}/sequential" boxes
mkdir -p "${fixtures}/cases" "${fixtures}/sequential" boxes/cases boxes/sequential
: > run_mosaic-stdout.txt
: > run_mosaic-sequential-stdout.txt
ncase=$(sed -n 's/^ *integer, parameter :: ncase = \([0-9]*\).*/\1/p' "${here}/run_mosaic.F90")
for c in $(seq 1 "${ncase}"); do
    ./run_mosaic boxes/cases "${c}" >> run_mosaic-stdout.txt 2>&1
done
./run_mosaic boxes/sequential 0 >> run_mosaic-sequential-stdout.txt 2>&1
# stack the boxes along a last (case) dimension: one file per array, as oracle_io writes one case
for set in cases sequential; do
    : > "${fixtures}/${set}/MANIFEST.txt"
    while read -r name kind rank dims; do
        cat boxes/${set}/c*/"${name}.bin" > "${fixtures}/${set}/${name}.bin"
        echo "${name} ${kind} $((rank + 1)) ${dims:+${dims} }${ncase}" >> "${fixtures}/${set}/MANIFEST.txt"
    done < boxes/${set}/c001/MANIFEST.txt
done
(cd "${fixtures}" && find cases sequential \( -name '*.bin' -o -name MANIFEST.txt \) \
    | LC_ALL=C sort | xargs sha256sum > oracle-sha256sums.txt)

{
    echo "# gfortran: $(gfortran --version | head -1)"
    echo "# glibc:    $(ldd --version 2>&1 | head -1 || true)"
    echo "# -O0 libm symbols the reference calls:"
    grep -E 'expf?$|powf?$|logf?$|log10f?$|sqrtf?$|acos$|cos$|__powi|_ZGV' undefined-O0.txt | sort -u || true
} > libm-report.txt
cat "${here}/SOURCES.sha256" > oracle-source-sha256sums.txt
(cd "${here}" && sha256sum ./*.F90 ./*.inc ./build.sh | sed 's#  \./#  optional/wrfchem_pnnl/oracle/mosaic/#') >> oracle-source-sha256sums.txt
echo "mosaic oracle built in ${build}; fixtures in ${fixtures}"
