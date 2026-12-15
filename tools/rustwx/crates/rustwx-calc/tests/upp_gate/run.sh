#!/bin/sh
# Gate for rustwx-calc ptype against the real UPP Fortran (NOAA-EMC/UPP, public
# domain): builds CALWXT_RAMER.f and CALWXT_BOURG.f from a fresh download with
# the stubs here (Bourgouin's seeded random draw is replaced by the file of
# uniforms the Rust side supplies) and runs the Rust comparison.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
work=${1:?usage: run.sh WORKDIR (an empty directory)}
mkdir -p "$work" && cd "$work"
base=https://raw.githubusercontent.com/NOAA-EMC/UPP/develop/sorc/ncep_post.fd
curl -fsSL "$base/CALWXT_RAMER.f" -o CALWXT_RAMER.f
curl -fsSL "$base/CALWXT_BOURG.f" -o CALWXT_BOURG.f
sed -e '/call random_seed/d' -e '/allocate(rn_seed/d' -e '/rn_seed = iseed/d' \
    -e 's/call random_number(rn)/call fill_rn(rn)/' CALWXT_BOURG.f > bourg_mod.f
gfortran -O0 -ffree-form -ffree-line-length-none -fno-range-check \
    "$here/stubs.f90" CALWXT_RAMER.f bourg_mod.f "$here/driver.f90" -o gate
cd "$here/../.." && UPP_GATE_EXE="$work/gate" UPP_GATE_DIR="$work" \
    cargo test -p rustwx-calc --test ptype_upp_gate -- --ignored --nocapture
