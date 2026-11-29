#!/usr/bin/env bash
# WRF 4.8.1 arm of the RUC driver oracle (WRF 4.8.1 change P12: ilnb=1
# before the snow-layer branch in SNOWSEAICE and SNOWTEMP).
#
# Self-contained, like build_lsmruc_frac.sh: compiles each unmodified module
# itself.  For each of the two pinned sources it runs
#
#   run_lsmruc       the lsmruc.csv driver (zeroed stack, then stack-filled)
#   run_lsmruc_ilnb  the thin-snow variant (zeroed stack, then stack-filled):
#                    two thin-snow columns, one land and one sea ice, straight
#                    after a deep two-layer pack in the same LSMRUC call
#
# and writes them under BUILD_DIR/wrf481 and BUILD_DIR/wrf471.  4.6.1, 4.7.1
# and 4.8.0 ship one byte-identical module_sf_ruclsm.F (pinned_471 below), so
# the wrf471 arm is the generation woof calls "wrf_471".
#
# usage: build_wrf481.sh WRF481_SOURCE_ROOT WRF471_SOURCE_ROOT BUILD_DIR [FC]
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: build_wrf481.sh WRF481_SOURCE_ROOT WRF471_SOURCE_ROOT BUILD_DIR [FC]" >&2
    exit 2
fi

root_481=$(realpath "$1")
root_471=$(realpath "$2")
build_dir=$(realpath -m "$3")
fc=${4:-gfortran}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# phys/module_sf_ruclsm.F of the v4.8.1 tag, and of v4.6.1 / v4.7.1 / v4.8.0.
pinned_481=2e4e94255a841c72459522bb4d7462280b295f6a7ddb7622611a35cdb753666e
pinned_471=3265f810d08dcbddfaf198371dc7f652e78e8d3a788f703a515c555a3bbb2a12

build_arm() {
    local name=$1 root=$2 pinned=$3
    local src="${root}/phys/module_sf_ruclsm.F"
    local actual
    actual=$(sha256sum "${src}" | awk '{print $1}')
    if [[ "${actual}" != "${pinned}" ]]; then
        echo "${src} is ${actual}, not the pinned ${pinned}" >&2
        exit 1
    fi
    mkdir -p "${build_dir}/${name}"
    (
        cd "${build_dir}/${name}"
        "${fc}" -c -O0 -cpp -ffree-form -ffree-line-length-none \
            "${script_dir}/stub_wrf.F90"
        "${fc}" -c -O0 -cpp -DEM_CORE=0 -Dwrf_chem=0 \
            -fallow-argument-mismatch -ffree-form -ffree-line-length-none \
            -I . "${src}"
        for driver in run_lsmruc run_lsmruc_ilnb; do
            "${fc}" -c -O0 -ffree-form -ffree-line-length-none \
                -I . "${script_dir}/${driver}.F90"
            "${fc}" -o "${driver}" stub_wrf.o module_sf_ruclsm.o "${driver}.o"
        done
        cp "${root}/run/VEGPARM.TBL" "${root}/run/SOILPARM.TBL" \
            "${root}/run/GENPARM.TBL" .
        ./run_lsmruc lsmruc.csv
        ./run_lsmruc lsmruc_stackfill.csv 12345.0
        ./run_lsmruc_ilnb lsmruc_ilnb.csv
        ./run_lsmruc_ilnb lsmruc_ilnb_stackfill.csv 12345.0
        "${fc}" --version | head -1 > compiler.txt
        sha256sum "${src}" "${script_dir}/stub_wrf.F90" \
            "${script_dir}/run_lsmruc.F90" "${script_dir}/run_lsmruc_ilnb.F90" \
            "${script_dir}/build_wrf481.sh" \
            VEGPARM.TBL SOILPARM.TBL GENPARM.TBL \
            lsmruc.csv lsmruc_stackfill.csv \
            lsmruc_ilnb.csv lsmruc_ilnb_stackfill.csv > SHA256SUMS
    )
}

build_arm wrf481 "${root_481}" "${pinned_481}"
build_arm wrf471 "${root_471}" "${pinned_471}"

# The fix removes WRF's only uninitialised read the stack fill can reach on
# these fixtures: under 4.8.1 the stack-filled runs are byte-identical.
cmp "${build_dir}/wrf481/lsmruc.csv" "${build_dir}/wrf481/lsmruc_stackfill.csv"
cmp "${build_dir}/wrf481/lsmruc_ilnb.csv" \
    "${build_dir}/wrf481/lsmruc_ilnb_stackfill.csv"
# lsmruc.csv's thin-snow columns inherit ilnb <= 1 under 4.7.1 too, so the
# two releases write the same file there; the thin-snow variant is where
# they part.
cmp "${build_dir}/wrf481/lsmruc.csv" "${build_dir}/wrf471/lsmruc.csv"
if cmp -s "${build_dir}/wrf481/lsmruc_ilnb.csv" \
        "${build_dir}/wrf471/lsmruc_ilnb.csv"; then
    echo "the thin-snow variant does not discriminate 4.8.1 from 4.7.1" >&2
    exit 1
fi
echo "wrf481 RUC oracle arm: OK"
