#!/bin/bash
# H1 oracle lanes for woof.hex.var (variable change, psi/chi, analysis update):
#   tools/mpasjedi_oracle/dump_h1.sh [ROOT] [OUT]   (OUT default ROOT/dumps/h1)
# Runs the YAMLs in h1/ through the built MPAS-JEDI 4.0.1 (build.sh; 1 MPI task,
# OMP_NUM_THREADS=1) from the ctest directory, then copies what they write to OUT:
#   dirac_id                 the 22 Dirac inputs (B = I), so a reader knows the cells
#   dirac_c2a_*              K K^T delta with K = Control2Analysis (psi/chi, pseudo-RH, u/v)
#   3dvar_bumpcov_inc        3dvar_bumpcov with one outer loop: the increment the minimiser
#                            produced (control stream) and the analysis add_incr made from it
# plus manifest.sha256 (as dump.sh: ncdump text minus file_id/history).  Needs the
# 3dvar_bumpcov prerequisites (parameters are read from Data/bump, run_ctest.sh made them).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}
OUT=${2:-$ROOT/dumps/h1}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
T=$ROOT/${BUILD:-build}/mpas-jedi/test
mkdir -p "$OUT" "$T/testinput/h1"
cp "$HERE"/h1/*.yaml "$T/testinput/h1/"
rm -rf "$T"/Data/states/mpas.h1_* "$OUT/states" "$OUT/manifest.sha256"
run() {  # app yaml
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e OMP_NUM_THREADS=1 \
    -e GFORTRAN_CONVERT_UNIT=big_endian:101-200 -v "$ROOT":/work -w /work/${BUILD:-build}/mpas-jedi/test \
    "$IMAGE" /opt/views/view/bin/mpiexec -n 1 "/work/${BUILD:-build}/bin/$1" "testinput/h1/$2.yaml" \
    > "$OUT/$2.log" 2>&1 || { tail -30 "$OUT/$2.log"; exit 1; }
}
for y in dirac_id dirac_c2a_psichi_u dirac_c2a_psichi_v dirac_c2a_psichi_rh dirac_c2a_uv_rh; do
  run mpasjedi_error_covariance_toolbox.x "$y"
done
run mpasjedi_variational.x 3dvar_bumpcov_inc
mkdir -p "$OUT/states"
cp "$T"/Data/states/mpas.h1_* "$OUT/states/"
docker run --rm -u "$(id -u):$(id -g)" -v "$OUT":/d -w /d "$IMAGE" bash -c '
  set -eo pipefail
  for f in $(find states -type f | sort); do
    ncdump $f > /tmp/dump.cdl || { echo "ncdump failed on $f" >&2; exit 1; }
    h=$(grep -v "^[[:space:]]*:file_id\|^[[:space:]]*:history\|^netcdf" /tmp/dump.cdl | sha256sum | cut -d" " -f1)
    echo "$h  $f"
  done > manifest.sha256.partial
  mv manifest.sha256.partial manifest.sha256'
wc -l "$OUT/manifest.sha256"
