#!/bin/bash
# H5c J-hex lane: MPAS-JEDI 4.0.1 3D-Var on a HEX forecast's JEDI background (same mesh as the hex run):
#   tools/mpasjedi_oracle/dump_h5c.sh DATA [ROOT]
# DATA holds the hex inputs: init0.nc (the mesh and its invariant fields), mpasout.f001.nc (a
# `woof hex forecast --jedi-background` state valid 2022-09-24_01 on x1.40962) and obs/ (synthetic
# IODA from `woof hex var-osse obs`, *_2022092401.nc4; no station data).  The run writes DATA/out:
# inc1/inc2 (each outer loop's increment), an.* (the analysis), obsout_* and jhex.run/.run.ref.
# B is MPASstatic (no BUMP files exist for this mesh); 2 x 10 DRPCG.  1 MPI task, OMP_NUM_THREADS=1.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$(cd "${1:?usage: dump_h5c.sh DATA [ROOT]}" && pwd)
ROOT=${2:-/mnt/NVME1/woof-work/mpasjedi}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
B=${BUILD:-build}
cp "$HERE/h5c/jhex.yaml" "$HERE/h5c/namelist.atmosphere" "$DATA/"
sed -e 's#./Data/480km/bg/mpasout.$Y-$M-$D_$h.$m.$s.nc#/jhex/mpasout.f001.nc#' \
    -e 's#./Data/480km/bg/x1.2562.invariant.nc#/jhex/init0.nc#' \
    "$ROOT/src/mpas-jedi/test/testinput/namelists/480km/streams.atmosphere" > "$DATA/streams.atmosphere"
rm -rf "$DATA/out"; mkdir -p "$DATA/out"; touch "$DATA/out/jhex.ref"
run() {
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e OMP_NUM_THREADS=1 \
    -e GFORTRAN_CONVERT_UNIT=big_endian:101-200 -v "$ROOT":/work -v "$DATA":/jhex -w /work/$B/mpas-jedi/test \
    "$IMAGE" /opt/views/view/bin/mpiexec -n 1 /work/$B/bin/mpasjedi_variational.x /jhex/jhex.yaml > "$DATA/out/$1.log" 2>&1
}
# OOPS needs a reference for its test channel: the first run writes it, the second must reproduce it
run run1 || true
[ -s "$DATA/out/jhex.run.ref" ] || { tail -30 "$DATA/out/run1.log"; exit 1; }
cp "$DATA/out/jhex.run.ref" "$DATA/out/jhex.ref"
run run2 || { tail -30 "$DATA/out/run2.log"; exit 1; }
ls "$DATA/out"
