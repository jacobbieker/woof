#!/usr/bin/env bash
# Shin-Hong under BEP/BEP+BEM against the native WRF v4.8.1 objects.
#
#   build_bep.sh WRF_481_BUILD OUT_DIR IN.bin     (inside the referee image)
#
# WRF_481_BUILD is the WRF v4.8.1 serial build with the referee's FCOPTIM
# (-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize, GNU Fortran 13).
# The stock arm links run_shinhong_bep_columns.F90 against that tree's own
# phys/module_bl_shinhong.o, phys/physics_mmm/bl_shinhong.o and
# phys/ccpp_kind_types.o, unmodified.
#
# The rural-drag arm (RunConfig.shinhong_bep_rural_drag) recompiles the
# tree's preprocessed bl_shinhong.tmp.f90 with the tree's own command after
# one token change at :1560, the first-level drag under BEP: the
# ``frc_urb1d(i)*`` factor goes, so the scheme removes the whole of its own
# surface drag and the drag enters once, through a_u_bep/a_v_bep, where
# the BEP couple folded the rural share in.  The same command on the
# unpatched file must give the tree's object byte for byte (checked), so
# the two arms differ by that token only.
set -euo pipefail
B=$(realpath "$1")
O=$(realpath -m "$2")
IN=$(realpath "$3")
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$O"
test "$(sha256sum "$B/phys/physics_mmm/bl_shinhong.F90" | cut -d" " -f1)" = 3ccc0f2322e5d1f637ca22d97b3950a0ec9c51a86f61c47fb07ce3d996f7f936
test "$(sha256sum "$B/phys/module_bl_shinhong.F" | cut -d" " -f1)" = a32f17d8011a0d50af0145745d3a87e4b44aef967006761651758c24e6292e11
grep -q -- '-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize' "$B/configure.wrf"
FFLAGS="-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -w -ffree-form -ffree-line-length-none -fconvert=big-endian -frecord-marker=4 -fallow-argument-mismatch -fallow-invalid-boz"
cd "$O"
gfortran -O0 -ffree-form -ffree-line-length-none -I "$B/phys" \
    -c "$here/run_shinhong_bep_columns.F90" -o run_shinhong_bep_columns.o
gfortran -o run_shinhong_bep_columns run_shinhong_bep_columns.o \
    "$B/phys/module_bl_shinhong.o" "$B/phys/physics_mmm/bl_shinhong.o" \
    "$B/phys/ccpp_kind_types.o"

for arm in stock fix; do
  mkdir -p "$arm/physics_mmm"
  cp "$B/phys/physics_mmm/bl_shinhong.tmp.f90" "$arm/physics_mmm/"
  cp "$B/phys/ccpp_kind_types.mod" "$arm/"
done
sed -i '1560s/bepswitch\*frc_urb1d(i)\*/bepswitch*/' fix/physics_mmm/bl_shinhong.tmp.f90
test "$(diff stock/physics_mmm/bl_shinhong.tmp.f90 fix/physics_mmm/bl_shinhong.tmp.f90 | grep -c '^[<>]')" = 2
for arm in stock fix; do
  ( cd "$arm" && gfortran -o physics_mmm/bl_shinhong.o -c $FFLAGS physics_mmm/bl_shinhong.tmp.f90 )
done
cmp stock/physics_mmm/bl_shinhong.o "$B/phys/physics_mmm/bl_shinhong.o"
gfortran -o run_shinhong_bep_columns_fix run_shinhong_bep_columns.o \
    "$B/phys/module_bl_shinhong.o" fix/physics_mmm/bl_shinhong.o \
    "$B/phys/ccpp_kind_types.o"

./run_shinhong_bep_columns "$IN" corpus-bep.wrf481-out.bin
./run_shinhong_bep_columns_fix "$IN" corpus-bep.wrf481-fix-out.bin
{
  gfortran --version | head -1
  ldd --version | head -1
  sha256sum "$B/phys/physics_mmm/bl_shinhong.F90" "$B/phys/module_bl_shinhong.F" \
      "$B/phys/physics_mmm/bl_shinhong.o" "$B/phys/module_bl_shinhong.o" \
      "$B/main/wrf.exe" "$here/run_shinhong_bep_columns.F90" \
      fix/physics_mmm/bl_shinhong.o "$IN" \
      corpus-bep.wrf481-out.bin corpus-bep.wrf481-fix-out.bin
  grep -E '^(FCOPTIM|PROMOTION)' "$B/configure.wrf"
  diff stock/physics_mmm/bl_shinhong.tmp.f90 fix/physics_mmm/bl_shinhong.tmp.f90 || true
} > receipt-bep.txt
cat receipt-bep.txt
