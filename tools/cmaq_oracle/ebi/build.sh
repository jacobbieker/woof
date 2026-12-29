#!/usr/bin/env bash
# Build CMAQ's EBI solver, byte-unmodified (checked against tools/chem_cmaq/SOURCES.<mech>.sha256), at -O0.
#   build.sh CCTM_SRC MECH BUILD_DIR
# Run it in a container without network: the CMAQ checkout is untrusted input.
set -euo pipefail
src=$(realpath "$1"); mech=$2; build=$(realpath -m "$3")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
(cd "$src" && grep -v '^#' "$here/../../chem_cmaq/SOURCES.$mech.sha256" | sha256sum --quiet -c -)
mkdir -p "$build"; cd "$build"
gas=$src/gas/ebi_$mech
inc=$src/ICL/fixed/const/CONST.EXT
fc=(gfortran -c -O0 -cpp -Dmpas -I . "-DSUBST_CONST=\"$inc\"" '-DSUBST_FILES_ID="empty.ext"' "-DSUBST_EMISPRM=\"$src/ICL/fixed/emctrl/EMISPRM.EXT\"")
: > empty.ext
run() { "${fc[@]}" $1 -o "$(basename "${2%.*}").o" "$2"; }
free="-ffree-form -ffree-line-length-none"
run "$free" "$here/stubs.F90"
run "$free" "$src/MECHS/$mech/RXNS_DATA_MODULE.F90"
run "$free" "$src/MECHS/$mech/RXNS_FUNC_MODULE.F90"
for f in hrdata_mod hrinit hrrates hrg1 hrg2 hrg3 hrg4 hrprodloss hrsolver hrdriver; do
    run "-ffixed-form -ffixed-line-length-132" "$gas/$f.F"
done
run "$free" "$here/run_ebi.F90"
gfortran -o run_ebi ./*.o
if nm -u ./*.o | grep -q _ZGV; then echo "a vector libm symbol at -O0" >&2; exit 4; fi
gfortran --version | head -1; ldd --version | head -1
