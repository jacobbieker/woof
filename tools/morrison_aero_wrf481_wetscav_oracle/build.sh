#!/usr/bin/env bash
# WRF-Chem's wet-scavenging inputs (QLSINK, PRECR, PRECI, PRECS, PRECG) from byte-unmodified WRF v4.8.1's Morrison
# two-moment scheme with prescribed aerosol (mp_physics = 40): tools/morrison_aero_wrf461_oracle's -O0 build, inputs
# and six configurations with run_morrison_aero_wet.F90.
#
#   tools/morrison_aero_wrf481_wetscav_oracle/build.sh WRF481_SOURCE_ROOT BUILD_DIR OUT_DIR
#
# OUT_DIR gets pinned-TAG-levels.csv and pinned-TAG-surface.csv (the old oracle's columns plus five per level);
# gzip -9 -n them there, then pack.py OUT_DIR writes tests/data/oracles/morrison/aero-wrf481-wetscav.npz.  The three WRF files are pinned by SOURCES.sha256.
set -euo pipefail
[[ $# -eq 3 ]] || { echo "usage: build.sh WRF481_SOURCE_ROOT BUILD_DIR OUT_DIR" >&2; exit 2; }
src=$(realpath "$1")
build=$(realpath -m "$2")
out=$(realpath -m "$3")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
old=${here}/../morrison_aero_wrf461_oracle
(cd "${src}" && sha256sum -c "${here}/SOURCES.sha256")
mkdir -p "${build}" "${out}"
cd "${build}"
ff=(-cpp -ffree-form -ffree-line-length-none)
gfortran -c -O0 "${ff[@]}" "${old}/stub_wrf_error.F90"
gfortran -c -O0 "${ff[@]}" "${src}/share/module_model_constants.F"
gfortran -c -O0 "${ff[@]}" -I "${build}" "${src}/phys/module_mp_radar.F"
gfortran -c -O0 "${ff[@]}" -DWRF_CHEM=0 -fallow-argument-mismatch -I "${build}" -o aero.o \
    "${src}/phys/module_mp_morr_two_moment_aero.F"
gfortran -c -O0 "${ff[@]}" -I "${build}" -o run.o "${here}/run_morrison_aero_wet.F90"
gfortran -o run_morrison_aero_wet stub_wrf_error.o module_model_constants.o module_mp_radar.o aero.o run.o
nm -u aero.o | sed 's/^ *//' | sort > undefined.txt
if grep -q '_ZGV' undefined.txt; then echo "libmvec vector symbol linked" >&2; exit 5; fi
for m in "1 0 20.0" "0 0 20.0" "1 0 60.0" "1 2 20.0" "0 2 30.0" "1 1 20.0"; do
    read -r rimed aercu dt <<< "${m}"
    tag="r${rimed}a${aercu}dt${dt%.*}"
    ./run_morrison_aero_wet "${rimed}" "${aercu}" "${dt}" batch "${out}/pinned-${tag}-levels.csv" \
        "${out}/pinned-${tag}-surface.csv"
done
{ gfortran --version | head -1; ldd --version | head -1; } > "${out}/toolchain.txt"
echo "mp_physics=40 wet-scavenging oracle written to ${out}"
