#!/usr/bin/env bash
# The WRF 4.8.1 arm of the KEPS lane (P2, wrf-model/WRF PR 2431).
#
#   bash wrf481.sh WRF471_SOURCE_ROOT WRF481_SOURCE_ROOT BUILD_DIR
#
# Builds native_replay.py's single-call harness from the byte-unmodified
# phys/module_bl_keps.F of each release (and its "defined" diagnostic copy,
# which changes only the two native undefined reads, ttke and radsum), with
# the WRF scalar build's flags, and runs every entry state through all four:
#
#   real/      the seven real-forecast captures (woof/data/keps/wrf471)
#   constant/  constant_theta.py columns that reach boulac_length's linear
#              branch (seed 2431), and a control whose columns never do
#
# Output BUILD_DIR/<release>-<variant>/<name>.bin are full captures (entry
# words, then WRF's exit words).  The 4.7.1 harness must reproduce the
# committed real captures byte for byte (reproduction.txt).
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "usage: wrf481.sh WRF471_SOURCE_ROOT WRF481_SOURCE_ROOT BUILD_DIR" >&2
    exit 2
fi
src471=$(realpath "$1")/phys/module_bl_keps.F
src481=$(realpath "$2")/phys/module_bl_keps.F
build=$(realpath -m "$3")
lane=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "${lane}/../.." && pwd)
unxz() { python3 -c 'import lzma,sys; sys.stdout.buffer.write(lzma.decompress(open(sys.argv[1],"rb").read()))' "$1"; }
flags="-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -cpp -ffree-form -ffree-line-length-none"

mkdir -p "${build}/entries/real" "${build}/entries/constant"
for xz in "${root}"/woof/data/keps/wrf471/original/*.bin.xz; do
    unxz "${xz}" > "${build}/entries/real/$(basename "${xz}" .xz)"
done
python3 "${lane}/constant_theta.py" "${build}/entries/constant/keps-constant-2431.bin" --seed 2431
python3 "${lane}/constant_theta.py" "${build}/entries/constant/keps-control-2431.bin" --seed 2431 --control

for release in 471 481; do
    src=src${release}
    for variant in original defined; do
        dir="${build}/${release}-${variant}"
        extra=()
        [[ "${variant}" == defined ]] && extra=(--defined-undefined)
        (cd "${lane}" && python3 native_replay.py "${!src}" "${dir}" "${extra[@]}")
        (cd "${dir}" &&
            gfortran -c ${flags} -o module_bl_keps.o module_bl_keps.F &&
            gfortran -c ${flags} -I . driver.F90 &&
            gfortran -o replay module_bl_keps.o driver.o &&
            nm -u module_bl_keps.o | sed 's/^ *//' | sort > undefined.txt)
        for set in real constant; do
            mkdir -p "${dir}/${set}"
            for entry in "${build}/entries/${set}"/*.bin; do
                "${dir}/replay" "${entry}" "${dir}/${set}/$(basename "${entry}")"
            done
        done
    done
done

{
    echo "# gfortran: $(gfortran --version | head -1)"
    echo "# glibc:    $(ldd --version | head -1)"
    sha256sum "${src471}" "${src481}"
    for variant in original defined; do
        for xz in "${root}"/woof/data/keps/wrf471/${variant}/*.bin.xz; do
            name=$(basename "${xz}" .xz)
            same=yes
            unxz "${xz}" | cmp -s - "${build}/471-${variant}/real/${name}" || same=no
            echo "471-${variant} reproduces committed ${name}: ${same}"
        done
    done
    for set in real constant; do
        for f in "${build}/471-original/${set}"/*.bin; do
            name=$(basename "${f}")
            for variant in original defined; do
                same=yes
                cmp -s "${build}/471-${variant}/${set}/${name}" \
                    "${build}/481-${variant}/${set}/${name}" || same=no
                echo "${set}/${name} ${variant}: 4.8.1 byte-identical to 4.7.1: ${same}"
            done
        done
    done
} > "${build}/reproduction.txt"
cat "${build}/reproduction.txt"
if grep -q "reproduces committed .*: no" "${build}/reproduction.txt"; then
    echo "the 4.7.1 harness no longer reproduces the committed captures" >&2
    exit 5
fi
