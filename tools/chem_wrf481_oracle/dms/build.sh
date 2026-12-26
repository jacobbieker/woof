#!/usr/bin/env bash
# Build and run the WRF v4.8.1 GOCART DMS ocean emission (dmsemis_opt = 1)
# column oracle.
#
#   bash tools/chem_wrf481_oracle/dms/build.sh WRF481_SOURCE_ROOT BUILD_DIR
#
# The WRF files compiled must match SOURCES.sha256 or nothing is compiled;
# module_gocart_dmsemis.F is compiled byte for byte.  stub_dms.F90 stands in
# for the registry-generated modules.  -O0, WRF's -r4 flags; the build fails
# if an -O0 object pulls a libmvec vector symbol.  Fixtures land in
# BUILD_DIR/fixtures; publish them under tests/data/oracles/chem/dms/.
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: build.sh WRF481_SOURCE_ROOT BUILD_DIR" >&2; exit 2; }
src=$(realpath "$1"); out=$(realpath -m "$2")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
shared="${here}/../../chem_wrf471_oracle/gocart"
(cd "${src}" && sha256sum -c --quiet "${here}/SOURCES.sha256")
mkdir -p "${out}" && cd "${out}"
free=(-ffree-form -ffree-line-length-none -fallow-argument-mismatch)
fc=(gfortran -c -O0 -cpp -DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4
    -DDWORDSIZE=8 -DLWORDSIZE=4 -DWRF_CHEM=1 "${free[@]}" -I "${out}")
objs=()
build() { "${fc[@]}" -o "$1.o" "$2"; objs+=("$1.o"); }
build stub_dms "${here}/stub_dms.F90"
build oracle_io "${shared}/oracle_io.F90"
build module_model_constants "${src}/share/module_model_constants.F"
build module_data_gocartchem "${src}/chem/module_data_gocartchem.F"
build module_gocart_dmsemis "${src}/chem/module_gocart_dmsemis.F"
for o in "${objs[@]}"; do
    if nm -u "${o}" | grep -q _ZGV; then echo "${o} pulled libmvec" >&2; exit 4; fi
done
{
    echo "# gfortran: $(gfortran --version | head -1)"
    echo "# glibc:    $(ldd --version | head -1)"
    echo "# libm symbols module_gocart_dmsemis.o calls (THE REFERENCE):"
    nm -u module_gocart_dmsemis.o | awk '{print $2}' | grep -E '^(exp|log|pow|sqrt|sin|cos)f?$' | sort -u
} > libm-report.txt
cat libm-report.txt
"${fc[@]}" -o run_dms.o "${here}/run_dms.F90"
gfortran -o run_dms run_dms.o "${objs[@]}"
mkdir -p fixtures
(cd fixtures && "${out}/run_dms" "${out}/fixtures" > "${out}/run-stdout.txt")
(cd fixtures && find . -name '*.bin' -o -name MANIFEST.txt | sort | xargs sha256sum > oracle-sha256sums.txt)
echo "dms oracle: $(find fixtures -name MANIFEST.txt | wc -l) cases in ${out}/fixtures"
