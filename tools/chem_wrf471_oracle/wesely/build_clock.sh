#!/usr/bin/env bash
# Wesely dry deposition through WRF 4.8.1's clock (run_wesely_clock.F90).
#
#   bash tools/chem_wrf471_oracle/wesely/build_clock.sh WRF_4.8.1_SRC BUILD_DIR
#
# Every WRF file in SOURCES-clock.sha256 is copied from the source tree and
# checked before compiling; none is edited.  chem/module_dep_simple.F is the
# LF file (identical in 4.7.1 and 4.8.1).  external/esmf_time_f90 is
# WRF's own time manager, preprocessed as its Makefile does (the quote
# strip of SED_FTN, then cpp -P -nostdinc -traditional -I.).  -O0, and no
# object may import a libmvec _ZGV* symbol.  The fixtures land in
# BUILD_DIR/fixtures/clock/case_*; copy them to
# tests/data/oracles/chem/wesely_clock.
set -euo pipefail
[[ $# == 2 ]] || { echo 'usage: build_clock.sh WRF_SOURCE_ROOT BUILD_DIR' >&2; exit 2; }
source_root=$(realpath "$1")
build_dir=$(realpath -m "$2")
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$build_dir"
cd "$build_dir"
while read -r sum rel; do
 [[ -z "$sum" || "$sum" == \#* ]] && continue
 mkdir -p "$(dirname "$rel")"
 cp "$source_root/$rel" "$rel"
done < "$script_dir/SOURCES-clock.sha256"
sha256sum -c "$script_dir/SOURCES-clock.sha256"
defines='-Dwrfmodel -DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4 -DDWORDSIZE=8 -DLWORDSIZE=4'
flags="-O0 -fno-fast-math -cpp -ffree-form -ffree-line-length-none -fallow-argument-mismatch $defines"
fc=/usr/bin/gfortran
objs=()
( cd external/esmf_time_f90
  for m in ESMF_Base ESMF_BaseTime ESMF_Fraction ESMF_Calendar ESMF_TimeInterval \
           ESMF_Stubs ESMF_Time ESMF_Alarm ESMF_Clock ESMF_AlarmClock Meat ESMF_Mod \
           module_symbols_util module_utility; do
   sed -e "/\!.*'/s/'//g" "$m.F90" > "$m.b"
   cpp -P -nostdinc -traditional -I. $defines "$m.b" > "$m.f"
   $fc -O0 -fno-fast-math -ffree-form -ffree-line-length-none -J "$build_dir" -I "$build_dir" \
       -c "$m.f" -o "$build_dir/$m.o"
  done )
for m in ESMF_Base ESMF_BaseTime ESMF_Fraction ESMF_Calendar ESMF_TimeInterval \
         ESMF_Stubs ESMF_Time ESMF_Alarm ESMF_Clock ESMF_AlarmClock Meat ESMF_Mod \
         module_symbols_util module_utility; do objs+=("$m.o"); done
$fc $flags -c "$script_dir/stub_wesely.F90"
$fc $flags -c share/module_model_constants.F
$fc $flags -c frame/module_wrf_error.F
$fc $flags -c chem/module_dep_simple.F
$fc $flags -c "$script_dir/oracle_io.F90" "$script_dir/run_wesely_clock.F90"
for obj in "${objs[@]%.o}" stub_wesely module_model_constants module_wrf_error module_dep_simple oracle_io run_wesely_clock; do
 nm -u "$obj.o" > "undefined-$obj.txt"
 if grep -q '_ZGV' "undefined-$obj.txt"; then echo "libmvec forbidden in $obj" >&2; exit 4; fi
done
$fc -Ofast -ftree-vectorize -c "$script_dir/libmvec_positive_control.F90"
nm -u libmvec_positive_control.o > undefined-control.txt
grep -q '_ZGV' undefined-control.txt || { echo 'positive control did not emit _ZGV' >&2; exit 5; }
$fc -o run_wesely_clock stub_wesely.o module_model_constants.o module_wrf_error.o \
 module_dep_simple.o oracle_io.o run_wesely_clock.o "${objs[@]}"
./run_wesely_clock > run-wesely-clock.log
{
 echo '# WRF v4.8.1 Wesely dry deposition through WRF'"'"'s clock'
 $fc --version | sed -n 1p
 ldd --version | sed -n 1p
 echo "Flags: $flags"
 echo "Command: nice -n 15 bash $script_dir/build_clock.sh $source_root $build_dir"
 cat "$script_dir/SOURCES-clock.sha256"
 echo 'No NETCDF; non-MOZART path only. No GPU used.'
 echo 'Scalar objects have no _ZGV symbol. Positive control:'
 cat undefined-control.txt
} > fixtures/clock/PROVENANCE.md
