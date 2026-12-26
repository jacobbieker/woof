#!/usr/bin/env bash
# The WRF v4.8.1 NTU (mp_physics = 56) column oracle (ntu_version = "wrf_481").
#
#   build.sh TREE_481 SRC_480 OUT_DIR
#
# TREE_481 is a native WRF v4.8.1 serial build (tag v4.8.1, e209f84a; GNU
# Fortran 13.3.0, FCOPTIM -O2 -fno-fast-math -ffp-contract=off
# -fno-tree-vectorize).  module_mp_ntu.F is compiled here with the build's
# own flags twice: from TREE_481 (the object must disassemble identically to
# the tree's own phys/module_mp_ntu.o, which this script checks) and from
# SRC_480, WRF v4.8.0's phys/module_mp_ntu.F, the control arm that
# ntu_version = "wrf_480" must reproduce before the v4.8.1 words are
# trusted.  Three executables are linked:
#
#   run480    v4.8.0 module, tools/ntu_wrf461_oracle/run_ntu.F90
#   run481    v4.8.1 module, run_ntu481.F90 (stock: the C library's lgammaf)
#   run481cr  the same objects plus cr_gamma.c, which interposes binary64-
#             rounded-once lgammaf/tgammaf (the pinned-gamma arm)
#
# Run it inside the recipe's container (glibc 2.39, GNU Fortran 13.3.0):
#
#   docker run --rm -u $(id -u):$(id -g) -v $TREE:/r:ro -v $SRC480:/s:ro \
#     -v $TOOLS:/t:ro -v $D:/d wrf-oracle:u2404 \
#     bash /t/ntu_wrf481_oracle/build.sh /r /s/phys/module_mp_ntu.F /d
#
# with TOOLS = the repository's tools/ directory.  run.py drives the
# executables over the column batches.
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "usage: build.sh TREE_481 SRC_480 OUT_DIR" >&2
    exit 2
fi
r=$(realpath "$1"); src480=$(realpath "$2"); out=$(realpath -m "$3")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "$(gfortran --version | sed -n 1p)" in *"13.3.0"*) ;; *)
    echo "REFUSED: the v4.8.1 objects were built by GNU Fortran 13.3.0" >&2
    exit 3 ;; esac
fl="-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -w -ffree-form
    -ffree-line-length-none -fconvert=big-endian -frecord-marker=4
    -fallow-argument-mismatch -fallow-invalid-boz"
# WRF's own preprocessing of phys/*.F (the tree's make rule, with its
# configure.wrf defines): the result for v4.8.1 must equal the tree's
# phys/module_mp_ntu.f90 byte for byte.
defs="-DEM_CORE=1 -DNMM_CORE=0 -DNMM_MAX_DIM=2600 -DDA_CORE=0 -DWRFPLUS=0
    -DIWORDSIZE=4 -DDWORDSIZE=8 -DRWORDSIZE=4 -DLWORDSIZE=4
    -DNONSTANDARD_SYSTEM_SUBR -DWRF_USE_CLM -DUSE_NETCDF4_FEATURES
    -DWRFIO_NCD_LARGE_FILE_SUPPORT -DDM_PARALLEL -DSTUBMPI -DNETCDF
    -DLANDREAD_STUB=1 -DUSE_ALLOCATABLES -Dwrfmodel -DGRIB1 -DINTIO
    -DKEEP_INT_AROUND -DLIMIT_ARGS -DBUILD_RRTMG_FAST=0 -DBUILD_RRTMK=0
    -DBUILD_SBM_FAST=1 -DSHOW_ALL_VARS_USED=0 -DCONFIG_BUF_LEN=65536
    -DMAX_DOMAINS_F=21 -DMAX_HISTORY=25 -DNMM_NEST=0"
for g in 480 481; do
    b="$out/build$g"; mkdir -p "$b"
    src=$src480; [[ $g == 481 ]] && src="$r/phys/module_mp_ntu.F"
    sed -e "s/^\!.*'.*//" -e "s/^ *\!.*'.*//" "$src" > "$b/module_mp_ntu.G"
    # shellcheck disable=SC2086
    /lib/cpp -P -nostdinc -I"$r/inc" $defs -I. -traditional-cpp \
        -DUSE_NETCDF4_FEATURES -DWRFIO_NCD_LARGE_FILE_SUPPORT \
        "$b/module_mp_ntu.G" > "$b/module_mp_ntu.bb"
    "$r/tools/standard.exe" "$b/module_mp_ntu.bb" | /lib/cpp -P -nostdinc \
        -traditional-cpp -DUSE_NETCDF4_FEATURES \
        -DWRFIO_NCD_LARGE_FILE_SUPPORT > "$b/module_mp_ntu.f90"
    # shellcheck disable=SC2086
    gfortran -c $fl -I "$r/frame" -I "$r/share" -J "$b" \
        "$b/module_mp_ntu.f90" -o "$b/module_mp_ntu.o"
    if nm -u "$b/module_mp_ntu.o" | grep -q '_ZGV'; then
        echo "REFUSED: module_mp_ntu.o ($g) pulls a libmvec vector symbol" >&2
        exit 5
    fi
    gfortran -c -O0 -J "$b" "$here/stub_wrf_error.F90" -o "$b/stub_wrf_error.o"
done
if ! cmp -s "$r/phys/module_mp_ntu.f90" "$out/build481/module_mp_ntu.f90"; then
    echo "REFUSED: WRF's preprocessing of the v4.8.1 module was not reproduced" >&2
    exit 4
fi
dis() { objdump -d "$1" | tail -n +4 | sha256sum | cut -d' ' -f1; }
if [[ $(dis "$r/phys/module_mp_ntu.o") != $(dis "$out/build481/module_mp_ntu.o") ]]; then
    echo "REFUSED: the recompiled 4.8.1 module_mp_ntu.o differs from the tree's" >&2
    exit 4
fi
drv="-O0 -ffp-contract=off -ffree-form -ffree-line-length-none"
# shellcheck disable=SC2086
gfortran $drv -J "$out/build480" -I "$out/build480" \
    "$here/../ntu_wrf461_oracle/run_ntu.F90" "$out/build480/module_mp_ntu.o" \
    "$out/build480/stub_wrf_error.o" -o "$out/run480"
# shellcheck disable=SC2086
gfortran $drv -J "$out/build481" -I "$out/build481" "$here/run_ntu481.F90" \
    "$out/build481/module_mp_ntu.o" "$out/build481/stub_wrf_error.o" \
    -o "$out/run481"
gcc -O2 -fno-fast-math -ffp-contract=off -c "$here/cr_gamma.c" -o "$out/cr_gamma.o"
# shellcheck disable=SC2086
gfortran $drv -J "$out/build481" -I "$out/build481" "$here/run_ntu481.F90" \
    "$out/build481/module_mp_ntu.o" "$out/build481/stub_wrf_error.o" \
    "$out/cr_gamma.o" -lm -o "$out/run481cr"
for e in run480 run481 run481cr; do sha256sum "$out/$e"; done
echo "ntu481 oracle: built $out/run480 $out/run481 $out/run481cr"
