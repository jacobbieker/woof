#!/usr/bin/env bash
# Build the CRTM all-sky oracle (oracle.f90) against CRTM v2.4.1's own objects.
#
#   tools/crtm_allsky_oracle/build.sh CRTM_SRC OUT_DIR
#
# CRTM_SRC is a JCSDA CRTM v2.4.1-jedi.2 checkout (CC0).  The objects come from
# woof's builder (python -m woof.rtm.crtm_build --source CRTM_SRC --out OUT_DIR/crtm),
# which keeps them and their .mod files in OUT_DIR/crtm/obj; the oracle links them
# without woof's shim.  Needs gfortran and netCDF-Fortran (pixi exec -s netcdf-fortran
# -s gfortran -- bash tools/crtm_allsky_oracle/build.sh ...).
set -euo pipefail
src=$1
out=$2
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
if [ ! -f "$out/crtm/obj/crtm_module.mod" ]; then
  WOOF_CRTM_IN_PIXI=1 python -m woof.rtm.crtm_build --source "$src" --out "$out/crtm" >/dev/null
fi
objects=$(ls "$out"/crtm/obj/*.o | grep -v woof_crtm_shim.o)
gfortran -O2 -fopenmp -ffree-line-length-none -I"$out/crtm/obj" $(nf-config --fflags) \
  "$here/oracle.f90" $objects $(nf-config --flibs) -o "$out/crtm_allsky_oracle"
echo "$out/crtm_allsky_oracle"
