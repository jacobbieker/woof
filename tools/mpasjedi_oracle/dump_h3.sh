#!/bin/bash
# H3 oracle lanes for woof.hex.var (static B and 3D-Var):
#   tools/mpasjedi_oracle/dump_h3.sh [ROOT] [OUT]   (OUT default ROOT/dumps/h3)
# Runs the YAMLs in h3/ through the built MPAS-JEDI 4.0.1 (build.sh; 1 MPI task,
# OMP_NUM_THREADS=1) from the ctest directory, then copies what they write to OUT:
#   states/mpas.h3_dirac_bumpcov_{t,q,u,v,ps}_SABER.*  B delta, B = Sigma C Sigma (BUMP_NICAS
#                            univariate + StdDev, the dirac_bumpcov ctest), 22 Diracs per variable
#   bump/mpas_h3_vbal_*      the vertical balance BUMP calibrates from the ctest ensemble
#                            (parameters_vbal.yaml) and its local sampling
#   states/mpas.h3_dirac_vbal_{t,u}_SABER.*  B delta, outer blocks [BUMP_VerticalBalance, StdDev]
#                            (innermost first): B = Sigma K C K^T Sigma
#   states/mpas.h3_3dvar.*   3dvar_h3.yaml (3dvar_bumpcov's conventional + GNSS-RO obs spaces, no
#                            UFO filter, 2 x 10 DRPCG): analysis, increment of each outer loop
#   h3_3dvar.run, .run.ref   the log (16-digit quadratic J per iteration) and the test channel
#   os/obsout_h3_3dvar_*     IODA output (ombg/oman)
# plus manifest.sha256 (as dump.sh: ncdump text minus file_id/history; raw bytes otherwise; the
# .run log holds timings and is not hashed).  Needs run_ctest.sh's Data/bump files.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}
OUT=${2:-$ROOT/dumps/h3}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
B=${BUILD:-build}
T=$ROOT/$B/mpas-jedi/test
mkdir -p "$OUT" "$T/testinput/h3"
cp "$HERE"/h3/*.yaml "$T/testinput/h3/"
rm -rf "$T"/Data/states/mpas.h3_* "$T"/Data/bump/mpas_h3_* "$T"/Data/os/obsout_h3_* \
  "$OUT/states" "$OUT/bump" "$OUT/os" "$OUT/manifest.sha256"
run() {  # app yaml
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e OMP_NUM_THREADS=1 \
    -e GFORTRAN_CONVERT_UNIT=big_endian:101-200 -v "$ROOT":/work -w /work/$B/mpas-jedi/test \
    "$IMAGE" /opt/views/view/bin/mpiexec -n 1 "/work/$B/bin/$1" "testinput/h3/$2.yaml" \
    > "$OUT/$2.log" 2>&1
}
for y in dirac_bumpcov_t dirac_bumpcov_q dirac_bumpcov_u dirac_bumpcov_v dirac_bumpcov_ps parameters_vbal \
         dirac_vbal_t dirac_vbal_u; do
  run mpasjedi_error_covariance_toolbox.x "$y" || { tail -30 "$OUT/$y.log"; exit 1; }
done
# OOPS needs a reference file for the test channel; the first run writes it (and fails the
# comparison), the second run must reproduce it under OOPS's compare.
rm -f "$T/testoutput/h3_3dvar.ref" "$T/testoutput/h3_3dvar.run.ref"
touch "$T/testoutput/h3_3dvar.ref"
run mpasjedi_variational.x 3dvar_h3 || true
[ -s "$T/testoutput/h3_3dvar.run.ref" ] || { tail -30 "$OUT/3dvar_h3.log"; exit 1; }
cp "$T/testoutput/h3_3dvar.run.ref" "$T/testoutput/h3_3dvar.ref"
run mpasjedi_variational.x 3dvar_h3 || { tail -30 "$OUT/3dvar_h3.log"; exit 1; }
mkdir -p "$OUT/states" "$OUT/bump" "$OUT/os"
cp "$T"/Data/states/mpas.h3_* "$OUT/states/"
cp "$T"/Data/bump/mpas_h3_* "$OUT/bump/"
cp "$T"/Data/os/obsout_h3_* "$OUT/os/"
cp "$T/testoutput/h3_3dvar.run" "$T/testoutput/h3_3dvar.run.ref" "$OUT/"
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
