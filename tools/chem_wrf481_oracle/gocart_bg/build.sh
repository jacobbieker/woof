#!/usr/bin/env bash
# Build and run the WRF v4.8.1 GOCART background oracle: convert_emiss.F's
# read of prep_chem_sources' wrf_gocart_backg and its vertical
# interpolation of OH, H2O2 and NO3 onto the WRF levels (the fields
# convert_emiss writes to wrfchemi_gocart_bg_d<nn> and real.exe reads into
# wrfinput, main/real_em.F:542-546).
#
#   bash tools/chem_wrf481_oracle/gocart_bg/build.sh WRF481_SRC BUILD_DIR CASES_DIR
#
# The two sources must match SOURCES.sha256.  convert_emiss.F lines 382-460
# (the read) and 496-602 (the interpolation) are copied byte for byte into
# two include files; the line numbers are checked against the text they
# must start and end on.  Flags are WRF's gfortran ones that matter here:
# -r4 words, BYTESWAPIO = -fconvert=big-endian -frecord-marker=4
# (arch/configure.defaults:78), so the unformatted file is read big-endian
# as WRF reads it; -O0, and the build fails if an object pulls libmvec.
# Every CASES_DIR/case*/ holds dims.txt, znu.f32, ht.f32 and
# wrf_gocart_backg (tools/chem_wrf481_oracle/gocart_bg/make_cases.py); the
# outputs land beside them.
set -euo pipefail
[[ $# -eq 3 ]] || { echo "usage: build.sh WRF481_SRC BUILD_DIR CASES_DIR" >&2; exit 2; }
src=$(realpath "$1"); out=$(realpath -m "$2"); cases=$(realpath "$3")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
(cd "${src}" && sha256sum -c --quiet "${here}/SOURCES.sha256")
mkdir -p "${out}" && cd "${out}"
emiss="${src}/chem/convert_emiss.F"
cut_lines() {  # first last first-text last-text file
    sed -n "$1,$2p" "${emiss}" | tr -d '\r' > "$5"
    head -1 "$5" | grep -qF "$3" || { echo "line $1 is not '$3'" >&2; exit 3; }
    tail -1 "$5" | grep -qF "$4" || { echo "line $2 is not '$4'" >&2; exit 3; }
}
cut_lines 382 460 "if(config_flags%chem_opt == GOCART_SIMPLE" "CLOSE(19)" gocart_bg_read.inc
cut_lines 496 602 "idum1 = 1" "ENDIF ! chem_opt gocart_simple or gocartracm" gocart_bg_interp.inc
flags=(-O0 -cpp -DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4
       -DDWORDSIZE=8 -DLWORDSIZE=4 -DWRF_CHEM=1 -ffree-form
       -ffree-line-length-none -fconvert=big-endian -frecord-marker=4
       -I "${out}")
guard() { if nm -u "$1" | grep -q _ZGV; then echo "$1 pulled libmvec" >&2; exit 4; fi; }
gfortran -c "${flags[@]}" -o module_model_constants.o "${src}/share/module_model_constants.F"
guard module_model_constants.o
gfortran -c "${flags[@]}" "${here}/stub_gocart_bg.F90"; guard stub_gocart_bg.o
gfortran -c "${flags[@]}" "${here}/run_gocart_bg.F90"; guard run_gocart_bg.o
gfortran -o run_gocart_bg run_gocart_bg.o stub_gocart_bg.o module_model_constants.o
gfortran --version | head -1 > toolchain.txt
ldd --version | head -1 >> toolchain.txt
for case in "${cases}"/case*/; do
    (cd "${case}" && "${out}/run_gocart_bg" > oracle.log)
    echo "ran ${case}"
done
