#!/usr/bin/env bash
# ecRad 1.8.0, the standalone offline driver WOOF's ecRad port is graded against.
#
# Clones github.com/ecmwf-ifs/ecrad at tag 1.8.0 (commit 16cdc967, Apache-2.0, ECMWF; its ifsrrtm
# gas optics and RADRRTM/RADSRTM tables are AER's RRTMG, 3-clause BSD; licenses/LICENSE-ecRad-
# Apache-2.0.txt, licenses/NOTICE-ECMWF-ecRad.txt) and builds bin/ecrad with its own Makefile
# (PROFILE=gfortran) unchanged except: -O2 (as the OpenIFS SCM oracle's Bit build) and OpenMP off.
# No ecRad source is modified, and nothing it builds is committed: the oracle's words live in
# tests/data/ecrad_oracle (generate.py).
#
# Toolchain: the pixi env of the OpenIFS SCM oracle (tools/openifs_scm_oracle/build.sh; gfortran
# 13.4, netCDF-Fortran 4.6.1), x86-64 baseline (no FMA).  A minute on 4 threads.
#
#   systemd-run --user --scope -p MemoryMax=16G tools/ecrad_oracle/build.sh <scm-work> <work-dir>
#   <scm-work>/env/.pixi/envs/default/bin/python -I tools/ecrad_oracle/generate.py <scm-work> <work-dir>
set -euo pipefail
scm=$(realpath "${1:?usage: build.sh <scm-work> <work-dir>}")
work=$(realpath -m "${2:?usage: build.sh <scm-work> <work-dir>}")
tag=1.8.0
commit=16cdc96755b0c303b7fe8b76b647ee772314e4b6
env="$scm/env/.pixi/envs/default"
test -x "$env/bin/gfortran"
mkdir -p "$work"
src="$work/ecrad"
[ -d "$src" ] || git clone --quiet --depth 1 --branch "$tag" https://github.com/ecmwf-ifs/ecrad "$src"
test "$(git -C "$src" rev-parse HEAD)" = "$commit"
test -z "$(git -C "$src" status --porcelain --untracked-files=no)"
export PATH="$env/bin:$PATH" LD_LIBRARY_PATH="$env/lib"
make -C "$src" -j"${JOBS:-4}" PROFILE=gfortran OPTFLAGS=-O2 OMPFLAG=-DNO_OPENMP
test -x "$src/bin/ecrad"
echo "$src/bin/ecrad"
