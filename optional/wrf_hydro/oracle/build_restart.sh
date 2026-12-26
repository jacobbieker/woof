#!/usr/bin/env bash
# Build and run the WRF-Hydro restart oracle: the coupled oracle's build
# (build_coupled.sh: WRF 4.7.1's, or with wrf_481 WRF 4.8.1's, whole hydro/
# tree and wrf_cpl_HYDRO, MPP_LAND on one MPI process, -O0) driven by
# restart_harness.F90 over the two runs gen_restart_inputs.py wrote into
# BUILD_DIR for one CASE: BUILD_DIR/a runs cycles 1-4 and writes
# HYDRO_RST files at 00:02 and 00:04 (RESTART_OUT_nc); BUILD_DIR/b reads a's
# 00:02 file back (RESTART_IN_nc with the case's rst_typ, GW_RESTART and
# RSTRT_SWC), runs cycles 3-4 and writes its own 00:04 file.  Part of the
# WRF-Hydro opt-in (../LICENSE): the pinned source is read at build time and
# none of it is copied.
#
#   python optional/wrf_hydro/oracle/gen_restart_inputs.py BUILD_DIR CASE
#   optional/wrf_hydro/oracle/build_restart.sh WRF_SOURCE_ROOT BUILD_DIR [wrf_471|wrf_481]
#
# Needs mpif90 and netCDF-Fortran (nf-config), as build_coupled.sh.
set -euo pipefail
if [[ $# -ne 2 && $# -ne 3 ]]; then
    echo "usage: build_restart.sh WRF_SOURCE_ROOT BUILD_DIR [wrf_471|wrf_481]" >&2
    exit 2
fi
version="${3:-wrf_471}"
source_root=$(realpath "$1")
build_dir=$(realpath -m "$2")
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "${version}" in
    wrf_471) pinned_commit="f52c197ed39d12e087d02c50f412d90d418f6186"; label="wrf-4.7.1"
             extra_dirs=() ;;
    wrf_481) pinned_commit="e209f84a1a811424990a8f2f373a0b77c0d35f0d"; label="wrf-4.8.1"
             extra_dirs=(utils/fortglob Routing/Diversions) ;;
    *) echo "VERSION is wrf_471 or wrf_481, not ${version}" >&2; exit 2 ;;
esac
if [[ "$(git -C "${source_root}" rev-parse HEAD)" != "${pinned_commit}" ]]; then
    echo "WRF tree is not at the pinned ${pinned_commit}" >&2
    exit 3
fi
for run in a b; do
    if [[ ! -f "${build_dir}/${run}/restart-run.txt" ]]; then
        echo "${build_dir}/${run} has no restart-run.txt: run gen_restart_inputs.py first" >&2
        exit 2
    fi
done
hydro="${source_root}/hydro"
# a case with a &NUDGING_nlist group builds with WRF_HYDRO_NUDGING (build_coupled.sh)
nudging_dirs=()
nudging_flag=()
if grep -qi '^ *&NUDGING_nlist' "${build_dir}/a/hydro.namelist" 2> /dev/null; then
    nudging_dirs=(nudging/io nudging)
    nudging_flag=(-DWRF_HYDRO_NUDGING)
fi
dirs=(MPP utils IO OrchestratorLayer Debug_Utilities Routing/Overland Routing/Subsurface
      Routing/Reservoirs Routing/Reservoirs/Level_Pool
      Routing/Reservoirs/Persistence_Level_Pool_Hybrid Routing/Reservoirs/RFC_Forecasts
      Data_Rec "${extra_dirs[@]}" "${nudging_dirs[@]}" Routing HYDRO_drv)
sources=()
for d in "${dirs[@]}"; do
    while read -r f; do sources+=("${d}/${f}"); done < <(
        grep -v '^ *#' "${hydro}/${d}/CMakeLists.txt" | grep -o '[A-Za-z0-9_]*\.F90')
done
sources+=(CPL/WRF_cpl/module_wrf_HYDRO.F90)
if ! git -C "${source_root}" diff --quiet HEAD -- \
        "${sources[@]/#/hydro/}"; then
    echo "a WRF-Hydro source differs from the pinned commit" >&2
    exit 3
fi
mkdir -p "${build_dir}/obj"
cd "${build_dir}/obj"
flags=(-c -O0 -cpp -DMPP_LAND "${nudging_flag[@]}" -ffree-form -ffree-line-length-none
       "-DWRF_HYDRO_VERSION=\"v5.4.0-${label/wrf-/wrf}\"" "-DNWM_VERSION=\"undefined\""
       $(nf-config --fflags) -I .)
mpif90 "${flags[@]}" "${script_dir}/coupled_wrf_stubs.F90"
if [[ "${version}" == wrf_481 ]]; then
    mpicc -c -O0 "${hydro}/utils/fortglob/libfortglob.c"
fi
pending=("${sources[@]}")
for pass in $(seq 1 12); do
    left=()
    for rel in "${pending[@]}"; do
        if ! mpif90 "${flags[@]}" "${hydro}/${rel}" > /dev/null 2> "$(basename "${rel}").err"; then
            left+=("${rel}")
        fi
    done
    [[ ${#left[@]} -eq 0 ]] && break
    if [[ ${#left[@]} -eq ${#pending[@]} ]]; then
        echo "no progress compiling: ${left[*]}" >&2
        cat "$(basename "${left[0]}").err" >&2
        exit 5
    fi
    pending=("${left[@]}")
done
mpif90 "${flags[@]}" "${script_dir}/restart_harness.F90"
mpif90 -o ../run_restart *.o $(nf-config --flibs)
nm -u ./*.o | sed 's/^ *//' | sort -u > ../undefined-O0-restart.txt
if grep -q '_ZGV' ../undefined-O0-restart.txt; then
    echo "-O0 build pulled in a libmvec symbol" >&2
    exit 4
fi
run() {
    cd "${build_dir}/$1"
    cp "${hydro}/template/HYDRO/CHANPARM.TBL" CHANPARM.TBL.template
    OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 mpirun --oversubscribe -np 1 \
        ../run_restart > run-restart-stdout.txt 2>&1 || { cat run-restart-stdout.txt >&2; exit 7; }
    if grep -q "FATAL ERROR\|stopped due to\|HYDRO_stop" run-restart-stdout.txt; then
        cat run-restart-stdout.txt >&2
        exit 7
    fi
}
run a
for stamp in 00:02 00:04; do
    [[ -f "${build_dir}/a/HYDRO_RST.2020-01-01_${stamp}_DOMAIN1" ]] || {
        echo "run a wrote no HYDRO_RST at ${stamp}" >&2; exit 8; }
done
cp "${build_dir}/a/HYDRO_RST.2020-01-01_00:02_DOMAIN1" "${build_dir}/b/"
# temporalPersistence: HYDRO_rst_out also wrote nudgingLastObs.<date>.nc
# (output_nudging_last_obs), which b's init_stream_nudging reads at 00:02
lastobs=()
if [[ -f "${build_dir}/a/nudgingLastObs.2020-01-01_00:02:00.nc" ]]; then
    cp "${build_dir}/a/nudgingLastObs.2020-01-01_00:02:00.nc" "${build_dir}/b/"
    lastobs=(restart-a-lastobs-0002.nc restart-a-lastobs-0004.nc restart-b-lastobs-0004.nc)
fi
run b
[[ -f "${build_dir}/b/HYDRO_RST.2020-01-01_00:04_DOMAIN1" ]] || {
    echo "run b wrote no HYDRO_RST at 00:04" >&2; exit 8; }
cd "${build_dir}"
cp a/HYDRO_RST.2020-01-01_00:02_DOMAIN1 restart-a-0002.nc
cp a/HYDRO_RST.2020-01-01_00:04_DOMAIN1 restart-a-0004.nc
cp b/HYDRO_RST.2020-01-01_00:04_DOMAIN1 restart-b-0004.nc
cp b/restart-steps.csv restart-b-steps.csv
if [[ ${#lastobs[@]} -gt 0 ]]; then
    cp a/nudgingLastObs.2020-01-01_00:02:00.nc restart-a-lastobs-0002.nc
    cp a/nudgingLastObs.2020-01-01_00:04:00.nc restart-a-lastobs-0004.nc
    cp b/nudgingLastObs.2020-01-01_00:04:00.nc restart-b-lastobs-0004.nc
fi
(cd "${hydro}" && sha256sum "${sources[@]}") | sed "s#^\([0-9a-f]*\)  #\1  <${label}-checkout>/hydro/#" > restart-sha256sums.txt
sha256sum "${script_dir}/restart_harness.F90" "${script_dir}/coupled_wrf_stubs.F90" \
    "${script_dir}/build_restart.sh" "${script_dir}/gen_restart_inputs.py" \
    "${script_dir}/gen_coupled_inputs.py" \
    a/coupled-inputs.txt a/hydro.namelist b/hydro.namelist \
    restart-a-0002.nc restart-a-0004.nc restart-b-0004.nc restart-b-steps.csv "${lastobs[@]}" \
    | sed "s#${script_dir}/#<oracle-workspace>/optional/wrf_hydro/oracle/#" >> restart-sha256sums.txt
echo "restart oracle built in ${build_dir}"
