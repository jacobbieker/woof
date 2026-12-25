#!/usr/bin/env bash
# Build the diffusive-wave oracle for woof.hex.flood.diffusive_wave: the pinned
# t-route diffusive.f90 (NOAA-OWP/t-route 12a8eae0cdfed437143c590659fa7077605a5e70,
# src/kernel/diffusive/diffusive.f90, Apache-2.0) compiled with its makefile's
# gfortran flags (-g -O2 -fPIC -fbounds-check) on x86-64 Linux (glibc libm, no
# FMA), plus run_diffusive_wave.F90.  The upstream file is read at build time and
# is not copied into the tree; fetch it with
#   curl -fsSLO https://raw.githubusercontent.com/NOAA-OWP/t-route/12a8eae0cdfed437143c590659fa7077605a5e70/src/kernel/diffusive/diffusive.f90
# usage: build.sh DIFFUSIVE_F90 BUILD_DIR
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "usage: build.sh DIFFUSIVE_F90 BUILD_DIR" >&2
    exit 2
fi
source_file=$(realpath "$1")
build_dir=$(realpath -m "$2")
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pinned_sha256="f63dc35b6634eeb1f97929705f69598c14885e7540fe4957633db661b478591b"
if [[ "$(sha256sum "${source_file}" | cut -d' ' -f1)" != "${pinned_sha256}" ]]; then
    echo "diffusive.f90 is not the pinned t-route file (sha256 ${pinned_sha256})" >&2
    exit 3
fi
if [[ "$(uname -m)" != "x86_64" ]]; then
    echo "the oracle is defined on x86-64 (no FMA in the baseline ISA)" >&2
    exit 3
fi
FC=${FC:-gfortran}
flags=(-g -O2 -fPIC -fbounds-check)
mkdir -p "${build_dir}"
cd "${build_dir}"
"${FC}" "${flags[@]}" -c -o diffusive.o "${source_file}"
"${FC}" "${flags[@]}" -c -o run_diffusive_wave.o "${script_dir}/run_diffusive_wave.F90"
"${FC}" "${flags[@]}" -o run_diffusive_wave diffusive.o run_diffusive_wave.o
nm -u diffusive.o | awk '{print $NF}' | sort -u > undefined-diffusive.txt
if grep -q '_ZGV' undefined-diffusive.txt; then
    echo "the build pulled in a libmvec symbol" >&2
    exit 4
fi
if objdump -d diffusive.o | grep -qiE '\bvfn?m(add|sub)'; then
    echo "the build contains fused multiply-adds" >&2
    exit 4
fi
{
    echo "compiler: $("${FC}" --version | head -1)"
    echo "flags: ${flags[*]}"
    echo "libc: $(ldd --version 2>&1 | head -1)"
    echo "libm calls: $(grep -E '^(pow|fmod|sqrt|floor)$' undefined-diffusive.txt | tr '\n' ' ')"
    sha256sum "${source_file}" "${script_dir}/run_diffusive_wave.F90" "${script_dir}/build.sh" \
        "${script_dir}/gen_cases.py" \
        | sed "s#${source_file}#<t-route-12a8eae>/src/kernel/diffusive/diffusive.f90#; s#${script_dir}/#tools/flood_oracle/diffusive_wave/#"
} > oracle-build.txt
cat oracle-build.txt
echo "oracle built in ${build_dir}"
