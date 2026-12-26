#!/bin/sh
# build.sh WRF_SOURCE OUT: WRF 4.8.1's landuse_init with the driver beside this file, and its words in OUT/words.txt
set -e
H=$(cd "$(dirname "$0")" && pwd); W=$1; O=$2; mkdir -p "$O"; cd "$O"
{ echo 'module landuse_mod'; echo 'contains'
  sed -n '/^ *SUBROUTINE landuse_init/,/END SUBROUTINE landuse_init/p' "$W/phys/module_physics_init.F"
  echo 'end module'; } > landuse_mod.F90
sed -n '1,/^end module/p' "$H/landuse_init_driver.F90" > stub.F90
sed '1,/^end module/d' "$H/landuse_init_driver.F90" > main.F90
gfortran -O2 -ffp-contract=off -ffree-line-length-none -fallow-argument-mismatch -DIWORDSIZE=4 -DRWORDSIZE=4 -DLWORDSIZE=4 \
  stub.F90 landuse_mod.F90 main.F90 -o landuse_init
cp "$W/run/LANDUSE.TBL" .
{ echo 23; for c in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do echo "$c. 0. 0."; done
  echo '10. 1. 0.'; echo '17. 0. 0.6'; echo '17. 1. 0.03'; } > columns.txt
./landuse_init > words.txt
