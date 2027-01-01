#!/usr/bin/env bash
# Builds and runs define_spp_ifs against the OpenIFS CY48R1.1 objects of tools/openifs_scm_oracle/build.sh and
# writes its table:   tools/ifs_spp_oracle/build.sh <scm-work-dir> > tests/data/ifs_spp_oracle/define_spp_ifs.txt
set -euo pipefail
work=$(realpath "${1:?usage: build.sh <scm-work-dir>}")
here=$(cd "$(dirname "$0")" && pwd)
pixi=${PIXI:-$HOME/.pixi/bin/pixi}
set +u; eval "$(cd "$work/env" && "$pixi" shell-hook --frozen)"; set -u
b="$work/build"
mkdir -p "$work/ifs_spp"
cd "$work/ifs_spp"
mpifort -m64 -fPIC -fopenmp -ffree-line-length-none -O2 -g \
  -I"$b/ifs_dp/module" -I"$b/module/fiat" -I"$b/module/parkind_dp" \
  "$here/define_spp_ifs.F90" -o define_spp_ifs \
  -L"$b/lib" -Wl,-rpath,"$b/lib" -larpifs.DP -lifsaux.DP -lalgor.DP -lfiat -lparkind_dp >&2
./define_spp_ifs
