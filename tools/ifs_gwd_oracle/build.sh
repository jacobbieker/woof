#!/usr/bin/env bash
# Builds run_ifs_gwd against the OpenIFS CY48R1.1 objects of tools/openifs_scm_oracle/build.sh.
#   tools/ifs_gwd_oracle/build.sh <scm-work-dir>     # leaves <scm-work-dir>/ifs_gwd/run_ifs_gwd
# The driver is compiled with the flags CMake gave libarpifs.DP's own files (build type Bit:
# gfortran 13.4 -O2, x86-64 baseline, -finit-real=snan, FP traps) less -fconvert (its stream
# I/O is native-endian), and links those objects unchanged.
set -euo pipefail
work=$(realpath "${1:?usage: build.sh <scm-work-dir>}")
here=$(cd "$(dirname "$0")" && pwd)
pixi=${PIXI:-$HOME/.pixi/bin/pixi}
set +u; eval "$(cd "$work/env" && "$pixi" shell-hook --frozen)"; set -u
b="$work/build"
test -f "$b/lib/libarpifs.DP.so"
mkdir -p "$work/ifs_gwd"
cd "$work/ifs_gwd"
mpifort -m64 -fPIC -fopenmp -fno-range-check -ffree-line-length-none \
  -fno-second-underscore -ffpe-trap=invalid,zero,overflow -fallow-argument-mismatch \
  -fallow-invalid-boz -finit-real=snan -g -O2 -cpp \
  -I"$b/ifs_dp/module" -I"$b/module/fiat" -I"$b/module/parkind_dp" \
  -I"$b/ifs_dp/arpifs/interfaces/include" \
  "$here/run_ifs_gwd.F90" -o run_ifs_gwd \
  -L"$b/lib" -Wl,-rpath,"$b/lib" -larpifs.DP -lifsaux.DP -lalgor.DP -lfiat -lparkind_dp
printf '&NAMSCEN\n/\n&NAMGWD\n/\n&NAMGWWMS\n/\n' > namelist
echo "$work/ifs_gwd/run_ifs_gwd"
