#!/bin/bash
# H2c oracle lane for woof.hex.var (UFO QC in a 3D-Var):
#   tools/mpasjedi_oracle/dump_h2c.sh [ROOT] [OUT]   (OUT default ROOT/dumps/h2c)
# Runs h2c/3dvar_h2c.yaml through the built MPAS-JEDI 4.0.1 (build.sh; 1 MPI task,
# OMP_NUM_THREADS=1) from the ctest directory, then copies what it writes to OUT:
#   states/mpas.h2c_3dvar.*  analysis and the increment of each outer loop
#   h2c_3dvar.run, .run.ref  the log (16-digit Jo per obs space and quadratic J per iteration)
#                            and the test channel
#   os/obsout_h2c_3dvar_*    IODA output: EffectiveQC0/1/2 and EffectiveError0/1/2 (the QC flags
#                            and errors after the filters of iterations 0, 1 and the final 2),
#                            hofx0/1/2, ombg/oman
# plus manifest.sha256 (as dump.sh).  Needs run_ctest.sh's Data/bump files.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}
OUT=${2:-$ROOT/dumps/h2c}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
B=${BUILD:-build}
T=$ROOT/$B/mpas-jedi/test
mkdir -p "$OUT" "$T/testinput/h2c"
cp "$HERE"/h2c/*.yaml "$T/testinput/h2c/"
rm -rf "$T"/Data/states/mpas.h2c_* "$T"/Data/os/obsout_h2c_* "$OUT/states" "$OUT/os" "$OUT/manifest.sha256"
run() {  # app yaml
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e OMP_NUM_THREADS=1 \
    -e GFORTRAN_CONVERT_UNIT=big_endian:101-200 -v "$ROOT":/work -w /work/$B/mpas-jedi/test \
    "$IMAGE" /opt/views/view/bin/mpiexec -n 1 "/work/$B/bin/$1" "testinput/h2c/$2.yaml" \
    > "$OUT/$2.log" 2>&1
}
# OOPS needs a reference file for the test channel; the first run writes it (and fails the
# comparison), the second run must reproduce it under OOPS's compare.
rm -f "$T/testoutput/h2c_3dvar.ref" "$T/testoutput/h2c_3dvar.run.ref"
touch "$T/testoutput/h2c_3dvar.ref"
run mpasjedi_variational.x 3dvar_h2c || true
[ -s "$T/testoutput/h2c_3dvar.run.ref" ] || { tail -30 "$OUT/3dvar_h2c.log"; exit 1; }
cp "$T/testoutput/h2c_3dvar.run.ref" "$T/testoutput/h2c_3dvar.ref"
run mpasjedi_variational.x 3dvar_h2c || { tail -30 "$OUT/3dvar_h2c.log"; exit 1; }
mkdir -p "$OUT/states" "$OUT/os"
cp "$T"/Data/states/mpas.h2c_* "$OUT/states/"
cp "$T"/Data/os/obsout_h2c_* "$OUT/os/"
cp "$T/testoutput/h2c_3dvar.run" "$T/testoutput/h2c_3dvar.run.ref" "$OUT/"
docker run --rm -u "$(id -u):$(id -g)" -v "$OUT":/d -w /d "$IMAGE" bash -c '
  set -eo pipefail
  for f in $(find . -type f ! -name "*.log" ! -name "*.run" ! -name manifest.sha256 | sort); do
    case $f in
      *.nc|*.nc4) h=$(ncdump $f | grep -v "^[[:space:]]*:file_id\|^[[:space:]]*:history\|^netcdf" | sha256sum | cut -d" " -f1);;
      *) h=$(sha256sum $f | cut -d" " -f1);;
    esac
    echo "$h  $f"
  done > manifest.sha256.partial
  mv manifest.sha256.partial manifest.sha256'
wc -l "$OUT/manifest.sha256"
