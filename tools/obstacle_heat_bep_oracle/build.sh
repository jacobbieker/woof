#!/usr/bin/env bash
# The obstacle heat exchange's Fortran oracle: WRF v4.7.1 BEP+BEM flux_wall
# and flux_flat on the samples of cases.py, word for word.
#
#   bash tools/obstacle_heat_bep_oracle/build.sh WRF_SOURCE_ROOT BUILD_DIR
#
# Run inside the wrf-oracle:u2404 image (Ubuntu 24.04, gfortran 13, glibc
# 2.39: the glibc whose powf/logf woof's glibc_flt32.cuh transcribes).
# WRF_SOURCE_ROOT is the v4.7.1 tree tools/urban_wrf471_oracle builds from;
# the six sources compiled here are checked against that lane's
# SOURCES.sha256 (module_sf_bep_bem.F is byte-identical in v4.8.1).  -O0,
# no contraction, WRF's own phys/ defines, as that lane.  Writes
# BUILD_DIR/outputs.txt (one int32 bit pattern per sample); collect.py
# turns inputs and outputs into tests/data/obstacle_heat_bep_oracle.json.
set -euo pipefail
source_root=$(realpath "$1")
build_dir=$(realpath -m "$2")
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
lane="${script_dir}/../urban_wrf471_oracle"
core=(
    share/module_model_constants.F
    frame/module_wrf_error.F
    phys/module_sf_urban.F
    phys/module_bep_bem_helper.F
    phys/module_sf_bem.F
    phys/module_sf_bep_bem.F
)
for rel in "${core[@]}"; do
    want=$(awk -v r="${rel}" '$2 == r {print $1}' "${lane}/SOURCES.sha256")
    have=$(sha256sum "${source_root}/${rel}" | cut -d' ' -f1)
    if [[ -z "${want}" || "${have}" != "${want}" ]]; then
        echo "${rel}: sha256 ${have}, pinned ${want:-nothing}" >&2
        exit 3
    fi
done
mkdir -p "${build_dir}"
cd "${build_dir}"
defines="-Dwrfmodel -DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4"
defines="${defines} -DDWORDSIZE=8 -DLWORDSIZE=4"
free="-ffree-form -ffree-line-length-none"
fc="gfortran -c -O0 -cpp ${defines} ${free} -fallow-argument-mismatch -I ${build_dir}"
gfortran -c -O0 -cpp ${free} -fallow-argument-mismatch "${lane}/stub_wrf.F90"
objects=(stub_wrf.o)
for rel in "${core[@]}"; do
    base=$(basename "${rel}"); base="${base%.*}"
    ${fc} -o "${base}.o" "${source_root}/${rel}"
    objects+=("${base}.o")
done
${fc} "${script_dir}/run_obstacle_heat_flux.F90"
gfortran -o run_obstacle_heat_flux "${objects[@]}" run_obstacle_heat_flux.o
python3 "${script_dir}/cases.py" inputs.txt
./run_obstacle_heat_flux < inputs.txt > outputs.txt
{
    gfortran --version | head -1
    ldd --version | head -1
    sha256sum "${script_dir}"/*.F90 "${script_dir}"/*.py "${script_dir}/build.sh"
} > provenance.txt
echo "outputs in ${build_dir}/outputs.txt"
