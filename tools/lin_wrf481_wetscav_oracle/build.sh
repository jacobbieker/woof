#!/usr/bin/env bash
# WRF-Chem's wet-scavenging inputs (qlsink, precr, preci, precs, precg) from byte-unmodified WRF v4.8.1's Purdue Lin
# (mp_physics = 2): tools/lin_wrf461_oracle's build and inputs with run_lin_wet.F90, then the fixture.
#
#   tools/lin_wrf481_wetscav_oracle/build.sh WRF481_SOURCE_ROOT BUILD_DIR [FIXTURE]
#
# The three WRF files are pinned by SOURCES.sha256.  -O0, scalar libm (the libmvec guard as there).
set -euo pipefail
[[ $# -ge 2 && $# -le 3 ]] || { echo "usage: build.sh WRF481_SOURCE_ROOT BUILD_DIR [FIXTURE]" >&2; exit 2; }
src=$(realpath "$1")
build=$(realpath -m "$2")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
lin=${here}/../lin_wrf461_oracle
fixture=${3:-${here}/../../tests/data/oracles/lin/lin-wrf481-wetscav.npz}
(cd "${src}" && sha256sum -c "${here}/SOURCES.sha256")
mkdir -p "${build}"
cd "${build}"
fflags=(-O0 -cpp -ffree-form -ffree-line-length-none)
gfortran -c "${fflags[@]}" "${lin}/stub_wrf.F90"
gfortran -c "${fflags[@]}" "${src}/share/module_model_constants.F"
gfortran -c "${fflags[@]}" -I "${build}" "${src}/phys/module_mp_radar.F"
gfortran -c "${fflags[@]}" -I "${build}" -o module_mp_lin_O0.o "${src}/phys/module_mp_lin.F" 2> lin-compile-warnings.txt
gfortran -c "${fflags[@]}" -I "${build}" "${here}/run_lin_wet.F90"
gfortran -o run_lin_wet stub_wrf.o module_model_constants.o module_mp_radar.o module_mp_lin_O0.o run_lin_wet.o
nm -u module_mp_lin_O0.o | sed 's/^ *//' | sort > undefined-O0.txt
if grep -q '_ZGV' undefined-O0.txt; then echo "-O0 Lin object pulled in a libmvec symbol" >&2; exit 4; fi
[[ -f lin-inputs.bin ]] || "${PYTHON:-python3}" "${lin}/make_lin_inputs.py" "${build}"
./run_lin_wet lin-inputs.bin lin-outputs.bin
# the signed-zero case: every zero input -0.0 (pack.py's signed_zero_inputs)
"${PYTHON:-python3}" -c "import sys; sys.path.insert(0, '${here}'); from pathlib import Path; import pack; pack.signed_zero_inputs(Path('.'))"
./run_lin_wet linz-inputs.bin linz-outputs.bin
{ gfortran --version | sed -n '1p'; ldd --version | sed -n '1p'; } > toolchain.txt
[[ -n "${NO_PACK:-}" ]] || "${PYTHON:-python3}" "${here}/pack.py" "${build}" "${fixture}"
echo "Lin wet-scavenging oracle built in ${build}"
