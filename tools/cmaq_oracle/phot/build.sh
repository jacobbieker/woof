#!/usr/bin/env bash
# Build CMAQ's in-line photolysis, byte-unmodified (checked against tools/chem_cmaq/SOURCES.phot.sha256), at -O0.
#   build.sh CCTM_SRC MECH BUILD_DIR
# Run it in a container without network: the CMAQ checkout is untrusted input.
set -euo pipefail
src=$(realpath "$1"); mech=$2; build=$(realpath -m "$3")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
(cd "$src" && grep -v '^#' "$here/../../chem_cmaq/SOURCES.phot.sha256" | sha256sum --quiet -c -)
mkdir -p "$build"; cd "$build"
fc=(gfortran -c -O0 -cpp -Dmpas -I . "-DSUBST_CONST=\"$src/ICL/fixed/const/CONST.EXT\"" '-DSUBST_FILES_ID="empty.ext"')
: > empty.ext
run() { "${fc[@]}" $1 -o "$(basename "${2%.*}").o" "$2"; }
free="-ffree-form -ffree-line-length-none"
run "$free" "$here/stubs.F90"
run "$free" "$src/MECHS/$mech/RXNS_DATA_MODULE.F90"
for f in CSQY_DATA.F CLOUD_OPTICS.F PHOT_MET_DATA.F PHOT_MOD.F PHOTOLYSIS_ALBEDO.F SEAS_STRAT_O3_MIN.F o3totcol.f phot.F; do
    run "-ffixed-form -ffixed-line-length-132" "$src/phot/inline/$f"
done
run "$free" "$here/run_phot.F90"
gfortran -o run_phot ./*.o
if nm -u ./*.o | grep -q _ZGV; then echo "a vector libm symbol at -O0" >&2; exit 4; fi
gfortran --version | head -1; ldd --version | head -1
