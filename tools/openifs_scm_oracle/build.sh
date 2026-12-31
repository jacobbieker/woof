#!/usr/bin/env bash
# The OpenIFS CY48R1.1 single-column model (SCM) WOOF's IFS column-physics lanes are graded against.
#
# Builds MASTER_scm.DP (double precision) from the public OpenIFS repository (Apache-2.0, ECMWF;
# licenses/LICENSE-OpenIFS-Apache-2.0.txt and NOTICE-ECMWF-OpenIFS.txt) at tag openifs-48r1.1_20261116, commit 91bac08f.  The only source
# change is the SCM's netCDF writer: it writes binary64 instead of rounding every value to
# binary32 (three lines in ifs-source/scmec/source, applied by sed below and checked).  No
# physics source is touched, and nothing it builds or fetches is committed: the oracle's words
# live in tests/data/openifs_scm_oracle (generate.py).  The Meteo-France-owned DDH and FULLPOS
# parts of OpenIFS are not copied into WOOF and are not used by the SCM runs.
#
# Toolchain: a pixi env made from pixi.toml here (gfortran/gcc 13, OpenMPI, boost, netCDF,
# cmake 3.31), no system packages.  ecbundle fetches the bundle's other projects (ecbuild,
# eccodes, eckit, fckit, metkit, fdb5, atlas, multio, fcm) at the versions bundle.yml pins.
# Build type Bit: gfortran -O2, x86-64 baseline (no FMA), -finit-real=snan.  About an hour on
# 6 threads; the build tree is 1.1 GB and the env 1.8 GB.  Run it under a memory cap, e.g.
#
#   systemd-run --user --scope -p MemoryMax=16G tools/openifs_scm_oracle/build.sh <work-dir>
#   tools/openifs_scm_oracle/run_cases.sh <work-dir>
#   <work-dir>/env/.pixi/envs/default/bin/python -I tools/openifs_scm_oracle/generate.py <work-dir>
set -euo pipefail
work=$(realpath -m "${1:?usage: build.sh <work-dir>}")
here=$(cd "$(dirname "$0")" && pwd)
tag=openifs-48r1.1_20261116
commit=91bac08fda7c75d984332f480a5f3babf5d47299
jobs=${JOBS:-6}
pixi=${PIXI:-$HOME/.pixi/bin/pixi}
mkdir -p "$work/env" "$work/src"
cp "$here/pixi.toml" "$here/pixi.lock" "$work/env/"
(cd "$work/env" && "$pixi" install --frozen)
set +u; eval "$(cd "$work/env" && "$pixi" shell-hook --frozen)"; set -u

src="$work/src/openifs"
[ -d "$src" ] || git clone --quiet --depth 1 --branch "$tag" https://github.com/ecmwf-ifs/openifs "$src"
test "$(git -C "$src" rev-parse HEAD)" = "$commit"

# binary64 netCDF output (the writer's only change; physics untouched)
scm="$src/ifs-source/scmec/source"
sed -i 's/^\( *\)IACCUR=NF_FLOAT/\1IACCUR=NF_DOUBLE/' "$scm/sud1c_nc.F90" "$scm/sup1c_nc.F90"
sed -i -e 's/^real(KIND=JPRM)     :: zvar1d_temp(nlev)/REAL(KIND=JPRB)     :: zvar1d_temp(nlev)/' \
       -e 's/NF_PUT_VARA_REAL(kncid/NF_PUT_VARA_DOUBLE(kncid/' "$scm/varwrite1c_nc.F90"
test "$(git -C "$src" diff --numstat | awk '{a+=$1; d+=$2} END {print a" "d}')" = "4 4"
test "$(git -C "$src" diff --name-only | sort | tr '\n' ' ')" = \
  "ifs-source/scmec/source/sud1c_nc.F90 ifs-source/scmec/source/sup1c_nc.F90 ifs-source/scmec/source/varwrite1c_nc.F90 "

export FC=mpifort CC=mpicc CXX=mpicxx CMAKE_PREFIX_PATH="$CONDA_PREFIX" OIFS_HOME="$src"
cd "$src"
./openifs-bundle create --threads="$jobs" --shallow --update
# CMAKE_SKIP_INSTALL_RULES: atlas 0.44's bundled hic/pluto export sets do not generate under
# the bundle's ecbuild 3.7.2; nothing is installed, so the install rules are not needed.
# ENABLE_JPG=OFF: eccodes' JPEG packing needs jasper, which the SCM never reads.
./openifs-bundle build --threads="$jobs" --without-single-precision --init-snan --openifs-only \
  --with-scmec --without-ifs-test --build-dir="$work/build" \
  --cmake="CMAKE_SKIP_INSTALL_RULES=ON ENABLE_JPG=OFF CURSES_NEED_NCURSES=ON CURSES_LIBRARY=$CONDA_PREFIX/lib/libncurses.so"
test -x "$work/build/bin/MASTER_scm.DP"
echo "$work/build/bin/MASTER_scm.DP"
