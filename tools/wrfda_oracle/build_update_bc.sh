#!/bin/bash
# da_update_bc.exe from a WRFDA source tree's var/da/da_update_bc (a standalone
# program: netCDF and two of its own modules), built with the 4D-Var build's
# flags (gfortran, -fdefault-real-8 as WRFDA's 4dvar configure sets PROMOTION),
# inside the oracle container.  run_4dvar.sh's VAR4D_LBC=1 lane runs it.
#
# usage: build_update_bc.sh SRC_TREE OUT_DIR
#   SRC_TREE  e.g. /d/scratch/wrfda/src/WRFV4.8.1 (its var/da/da_update_bc)
#   OUT_DIR   a new or empty directory; da_update_bc.exe is written there
set -eux
SRC=${1:?usage: build_update_bc.sh SRC_TREE OUT_DIR}
OUT=${2:?usage: build_update_bc.sh SRC_TREE OUT_DIR}
[ -s "$SRC/var/da/da_update_bc/da_update_bc.f90" ] || { echo "$SRC has no var/da/da_update_bc" >&2; exit 2; }
SRC=$(cd "$SRC" && pwd)   # absolute: the build runs in OUT
mkdir -p "$OUT"; cd "$OUT"
cp "$SRC"/var/da/da_update_bc/*.f90 "$SRC"/var/da/da_update_bc/*.inc .
F="gfortran -O2 -fdefault-real-8 -w -ffree-form -ffree-line-length-none -fconvert=big-endian -frecord-marker=4
   -fallow-argument-mismatch -fallow-invalid-boz -cpp -I. -I/usr/include"
$F -c da_netcdf_interface.f90
$F -c da_module_couple_uv.f90
$F -c da_update_bc.f90
$F -o da_update_bc.exe da_update_bc.o da_module_couple_uv.o da_netcdf_interface.o -lnetcdff -lnetcdf
sha256sum "$SRC/var/da/da_update_bc/da_update_bc.f90" da_update_bc.exe
