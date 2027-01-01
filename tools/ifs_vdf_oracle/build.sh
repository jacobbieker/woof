#!/usr/bin/env bash
# Builds libvdfdump.so: OpenIFS CY48R1.1 VDFMAIN with recording calls (instrument.py), compiled with
# exactly the flags CMake gave libarpifs.DP's own vdfmain.F90.o (build type Bit: gfortran 13.4 -O2,
# x86-64 baseline, -finit-real=snan, FP traps), against the objects of tools/openifs_scm_oracle/build.sh.
# Preloaded into MASTER_scm.DP (LD_PRELOAD), it takes VDFOUTER's calls to VDFMAIN.
#   tools/ifs_vdf_oracle/build.sh <scm-work-dir>     # leaves <scm-work-dir>/ifs_vdf/libvdfdump.so
set -euo pipefail
work=$(realpath "${1:?usage: build.sh <scm-work-dir>}")
here=$(cd "$(dirname "$0")" && pwd)
pixi=${PIXI:-$HOME/.pixi/bin/pixi}
set +u; eval "$(cd "$work/env" && "$pixi" shell-hook --frozen)"; set -u
b="$work/build"
fm="$b/ifs_dp/CMakeFiles/arpifs.DP.dir/flags.make"
src="$work/src/openifs/ifs-source/arpifs/phys_ec/vdfmain.F90"
test -f "$b/lib/libarpifs.DP.so" && test -f "$fm" && test -f "$src"
get() { sed -n "s|^$1 = ||p" "$fm"; }
custom=$(sed -n 's|^# Custom flags: ifs_dp/CMakeFiles/arpifs.DP.dir/arpifs/phys_ec/vdfmain.F90.o_FLAGS = ||p' "$fm")
test -n "$custom"
o="$work/ifs_vdf"
mkdir -p "$o/mod"
python -I "$here/instrument.py" "$src" "$o/vdfmain_dump.F90"
# shellcheck disable=SC2086
mpifort $(get Fortran_DEFINES) $(get Fortran_INCLUDES) $(get Fortran_FLAGS | sed "s|-J[^ ]*||") $custom -J"$o/mod" -I"$o/mod" \
  -c "$here/vdfdump.F90" -o "$o/vdfdump.o"
# shellcheck disable=SC2086
mpifort $(get Fortran_DEFINES) $(get Fortran_INCLUDES) $(get Fortran_FLAGS | sed "s|-J[^ ]*||") $custom -J"$o/mod" -I"$o/mod" \
  -c "$o/vdfmain_dump.F90" -o "$o/vdfmain_dump.o"
mpifort -shared -fopenmp -o "$o/libvdfdump.so" "$o/vdfdump.o" "$o/vdfmain_dump.o" \
  -L"$b/lib" -Wl,-rpath,"$b/lib" -larpifs.DP -lifsaux.DP -lfiat -lparkind_dp
echo "$o/libvdfdump.so"
