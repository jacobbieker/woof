#!/usr/bin/env bash
# Build and run the EF5 CREST oracle for woof.hex.flood.crest.
#
# HyDROSLab/EF5 (public domain, the Unlicense; ../../../woof/hex/flood/EF5-NOTICE.txt)
# is read at build time from a checkout at the pin and compiled unmodified:
# the basin carving (BasicGrids.cpp), the CREST water balance (CRESTModel.cpp),
# kinematic-wave and linear-reservoir routing (KinematicRoute.cpp,
# LinearRoute.cpp) and the configuration, gauge and grid-reader sources they
# need.  crest_harness.cpp drives them as EF5's Simulator does; crest_cases.py
# writes the synthetic inputs and packs the dumps into tests/fixtures/flood/crest.
#
# g++ at -O0 (EF5's own build is the autoconf default -O2: the build also runs
# an -O2 copy and requires byte-identical dumps), x86-64 without -march, so no
# FMA contraction; the libm report lists the math symbols and every pow/powf
# call site as GCC resolved the overloads (gimple dump).
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "usage: build_crest.sh EF5_CHECKOUT BUILD_DIR PYTHON" >&2
    exit 2
fi
source_root=$(realpath "$1")
build_dir=$(realpath -m "$2")
python=$3
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pinned_commit="d71621b948c9e13c4d74c4cd69e11bdf6c09c50a"
units=(BasicGrids CRESTModel KinematicRoute LinearRoute GaugeConfigSection GaugeMap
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
    g++ -c "-${opt}" -I "${source_root}/src" "${script_dir}/crest_harness.cpp" -o "obj-${opt}/crest_harness.o"
    g++ -o "crest_harness-${opt}" "obj-${opt}/crest_harness.o" "${objs[@]}"
done
rm -rf cases cases-O2
"${python}" "${script_dir}/crest_cases.py" write cases
cp -r cases cases-O2
for d in cases/*/; do
    name=$(basename "${d}")
    ./crest_harness-O0 "cases/${name}" > "cases/${name}/stdout.txt"
    ./crest_harness-O2 "cases-O2/${name}" > "cases-O2/${name}/stdout.txt"
    for f in nodes.bin steps.bin; do
        cmp "cases/${name}/${f}" "cases-O2/${name}/${f}"
    done
done
{
    echo "# compiler: $(g++ --version | head -1)"
    echo "# libc:     $(ldd --version | head -1)"
    echo "# cpu:      $(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //')"
    echo "# fma:      $(grep -m1 -o -w fma /proc/cpuinfo || echo none)"
    echo "# flags:    g++ -O0 (and -O2, byte-identical dumps), no -march, no -ffast-math"
    echo "# -O0 math symbols (nm -u):"
    for u in CRESTModel KinematicRoute LinearRoute BasicGrids LAEAProjection; do
        echo "${u}.o: $(nm -u "obj-O0/${u}.o" | awk '{print $2}' | grep -E '^(pow|powf|exp|expf|log|logf|sqrt|sqrtf|cos|cosf|sin|sinf|fabs|fabsf)$' | tr '\n' ' ')"
    done
    echo "# pow/powf call sites (gimple, file:line callee -> libm symbol):"
    for u in CRESTModel KinematicRoute LinearRoute; do
        grep -hoE "src/${u}\.cpp:[0-9]+:[0-9]+\] [^ ]+ = (std::pow <[a-z]+, [a-z]+>|std::pow<[a-z]+, [a-z]+>|std::pow|pow) \(" \
            "obj-O0/${u}.cpp.007t.gimple" \
            | sed -E 's/^(src\/[^:]+:[0-9]+):[0-9]+\] [^ ]+ = (.*) \($/\1 \2/' \
            | awk '{callee=$0; sub(/^[^ ]+ /, "", callee); sym=(callee=="std::pow") ? "powf" : "pow"; print $1, callee, "->", sym}'
    done
} > libm-report.txt
mkdir -p "${build_dir}/fixtures"
"${python}" "${script_dir}/crest_cases.py" pack . fixtures
( cd fixtures && sha256sum ./*.npz ) > fixtures-sha256.txt
{
    sha256sum "${unit_files[@]/#/${source_root}/src/}" \
        "${source_root}/src/"{BasicGrids,CRESTModel,KinematicRoute,LinearRoute,GridNode,ModelBase,Defines,Grid}.h \
        "${source_root}/LICENSE" \
        "${script_dir}/crest_harness.cpp" "${script_dir}/crest_cases.py" "${script_dir}/build_crest.sh" \
        | sed "s#${source_root}/#<ef5-${pinned_commit:0:12}>/#; s#${script_dir}/#tools/flood_oracle/crest/#"
    sed 's#  \./#  #' fixtures-sha256.txt
    sed 's/^/# /' libm-report.txt
} > oracle-sha256sums.txt
echo "oracle built in ${build_dir}"
