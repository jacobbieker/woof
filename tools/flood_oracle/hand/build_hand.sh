#!/usr/bin/env bash
# Build and run the HAND oracles for woof.hex.flood.hand.
#
# EF5 method: HyDROSLab/EF5 (public domain, the Unlicense;
# ../../../woof/hex/flood/EF5-NOTICE.txt) is read at build time from a checkout
# at the pin and compiled unmodified: the basin carving (BasicGrids.cpp), the
# kinematic routing's channel flag (KinematicRoute.cpp), the simple inundation
# (SimpleInundation.cpp) and the configuration, gauge and grid-reader sources
# they need.  hand_harness.cpp drives them as EF5's Simulator does; hand_cases.py
# writes the synthetic inputs and packs the dumps.
#
# FIM method: NOAA-OWP/inundation-mapping (Apache-2.0;
# ../../../woof/hex/flood/OWP-INUNDATION-LICENSE.txt) tools/inundation.py at its
# pin: owp_cases.py copies the two numeric functions verbatim into the build
# directory and runs them there with python -I (nothing runs from the checkout).
#
# g++ at -O0 and -O2 (byte-identical dumps required), x86-64 without -march, so
# no FMA contraction; the libm report lists the math symbols and the powf call
# site as GCC resolved it.  Numpy's np.interp on x86-64 evaluates
# slope*(x - xp[j]) + fp[j] with two roundings (no FMA in the baseline build).
set -euo pipefail
if [[ $# -ne 4 ]]; then
    echo "usage: build_hand.sh EF5_CHECKOUT INUNDATION_MAPPING_CHECKOUT BUILD_DIR PYTHON" >&2
    exit 2
fi
source_root=$(realpath "$1")
owp_root=$(realpath "$2")
build_dir=$(realpath -m "$3")
python=$4
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pinned_commit="d71621b948c9e13c4d74c4cd69e11bdf6c09c50a"
owp_commit="afce9e4e44ec800767c308cf331f5d25662dbe35"
units=(BasicGrids KinematicRoute SimpleInundation GaugeConfigSection GaugeMap
       BasinConfigSection BasicConfigSection LAEAProjection AscGrid)
unit_files=("${units[@]/%/.cpp}")
for u in "${units[@]}"; do test -f "${source_root}/src/${u}.cpp"; done
if [[ "$(git -C "${source_root}" rev-parse HEAD)" != "${pinned_commit}" ]]; then
    echo "EF5 checkout is not at the pinned ${pinned_commit}" >&2
    exit 3
fi
if ! git -C "${source_root}" diff --quiet HEAD -- src LICENSE; then
    echo "the EF5 sources differ from the pinned commit" >&2
    exit 3
fi
if [[ "$(git -C "${owp_root}" rev-parse HEAD)" != "${owp_commit}" ]]; then
    echo "inundation-mapping checkout is not at the pinned ${owp_commit}" >&2
    exit 3
fi
if ! git -C "${owp_root}" diff --quiet HEAD -- tools/inundation.py LICENSE; then
    echo "the inundation-mapping sources differ from the pinned commit" >&2
    exit 3
fi
mkdir -p "${build_dir}"
cd "${build_dir}"
for opt in O0 O2; do
    mkdir -p "obj-${opt}"
    objs=()
    for u in "${units[@]}"; do
        g++ -c "-${opt}" -I "${source_root}/src" "${source_root}/src/${u}.cpp" -o "obj-${opt}/${u}.o" \
            $([[ ${opt} == O0 ]] && echo "-fdump-tree-gimple-lineno")
        objs+=("obj-${opt}/${u}.o")
    done
    g++ -c "-${opt}" -I "${source_root}/src" "${script_dir}/hand_harness.cpp" -o "obj-${opt}/hand_harness.o"
    g++ -o "hand_harness-${opt}" "obj-${opt}/hand_harness.o" "${objs[@]}"
done
rm -rf cases cases-O2
"${python}" -I "${script_dir}/hand_cases.py" write cases
cp -r cases cases-O2
for d in cases/*/; do
    name=$(basename "${d}")
    ./hand_harness-O0 "cases/${name}" > "cases/${name}/stdout.txt"
    ./hand_harness-O2 "cases-O2/${name}" > "cases-O2/${name}/stdout.txt"
    for f in nodes.bin depth.bin; do
        cmp "cases/${name}/${f}" "cases-O2/${name}/${f}"
    done
done
{
    echo "# compiler: $(g++ --version | head -1)"
    echo "# libc:     $(ldd --version | head -1)"
    echo "# cpu:      $(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //')"
    echo "# fma:      $(grep -m1 -o -w fma /proc/cpuinfo || echo none)"
    echo "# flags:    g++ -O0 (and -O2, byte-identical dumps), no -march, no -ffast-math"
    echo "# python:   $("${python}" -I -c 'import sys, numpy, pandas, platform; print(sys.version.split()[0], "numpy", numpy.__version__, "pandas", pandas.__version__, platform.machine())')"
    echo "# -O0 math symbols (nm -u):"
    echo "SimpleInundation.o: $(nm -u "obj-O0/SimpleInundation.o" | awk '{print $2}' | grep -E '^(pow|powf|exp|expf|log|logf|sqrt|sqrtf|fabs|fabsf)$' | tr '\n' ' ')"
    echo "# pow/powf call sites (gimple, file:line callee -> libm symbol):"
    grep -hoE "src/SimpleInundation\.cpp:[0-9]+:[0-9]+\] [^ ]+ = (std::pow <[a-z]+, [a-z]+>|std::pow<[a-z]+, [a-z]+>|std::pow|powf|pow) \(" \
        "obj-O0/SimpleInundation.cpp.007t.gimple" \
        | sed -E 's/^(src\/[^:]+:[0-9]+):[0-9]+\] [^ ]+ = (.*) \($/\1 \2/' \
        | awk '{callee=$0; sub(/^[^ ]+ /, "", callee); sym=(callee=="std::pow" || callee=="powf") ? "powf" : "pow"; print $1, callee, "->", sym}'
} > libm-report.txt
mkdir -p "${build_dir}/fixtures"
"${python}" -I "${script_dir}/hand_cases.py" pack . fixtures
"${python}" -I "${script_dir}/owp_cases.py" extract "${owp_root}/tools/inundation.py" owp_core.py
"${python}" -I "${script_dir}/owp_cases.py" run owp_core.py fixtures fixtures
( cd fixtures && sha256sum ./*.npz ) > fixtures-sha256.txt
{
    sha256sum "${unit_files[@]/#/${source_root}/src/}" \
        "${source_root}/src/"{BasicGrids,KinematicRoute,SimpleInundation,GridNode,ModelBase,Model,Defines,Grid}.h \
        "${source_root}/LICENSE" \
        | sed "s#${source_root}/#<ef5-${pinned_commit:0:12}>/#"
    sha256sum "${owp_root}/tools/inundation.py" "${owp_root}/LICENSE" owp_core.py \
        | sed "s#${owp_root}/#<inundation-mapping-${owp_commit:0:12}>/#"
    sha256sum "${script_dir}/hand_harness.cpp" "${script_dir}/hand_cases.py" "${script_dir}/owp_cases.py" \
        "${script_dir}/build_hand.sh" | sed "s#${script_dir}/#tools/flood_oracle/hand/#"
    sed 's#  \./#  #' fixtures-sha256.txt
    sed 's/^/# /' libm-report.txt
} > oracle-sha256sums.txt
echo "oracle built in ${build_dir}"
