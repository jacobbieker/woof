#!/bin/bash
# H7 oracle lanes for woof.hex.var (3D/4DEnVar and hybrid):
#   tools/mpasjedi_oracle/dump_h7.sh [ROOT] [OUT]   (OUT default ROOT/dumps/h7)
# Runs h7/{3denvar,3dhybrid,4denvar,4dhybrid}_h7.yaml (the 3denvar_bumploc,
# 3dhybrid_bumpcov_bumploc, 4denvar_bumploc and 4dhybrid_bumpcov_bumploc ctests, outputs renamed,
# each outer loop's increment written; the 4D lanes on one MPI task with parallel subwindows
# off) through the built MPAS-JEDI 4.0.1 (1 MPI task, OMP_NUM_THREADS=1) from the ctest directory.
# Every input is a file (backgrounds, ensemble members, BUMP NICAS), so nothing is preloaded,
# patched or rebuilt: the runs are the ctests' own code paths.  Copied to OUT:
#   states/mpas.h7_<lane>.*            analysis, each outer loop's increment (inc1, inc2) and the
#                                      total increment (inc); the 4D lanes one file per sub-window
#   h7_<lane>.run, h7_<lane>.run.ref   the log (16-digit quadratic J per iteration) and the test
#                                      channel (nonlinear Jo per obs space, Jb, J)
#   os/obsout_h7_<lane>_*              IODA output (EffectiveQC*/EffectiveError*, hofx*)
# plus manifest.sha256 (as dump.sh: ncdump text minus file_id/history; raw bytes otherwise; the
# .run log holds timings and is not hashed).  Needs run_ctest.sh's Data/bump files
# (mpas_bumploc_*, mpas_bumpcov_*, mpas.stddev.*).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}
OUT=${2:-$ROOT/dumps/h7}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
B=${BUILD:-build}
T=$ROOT/$B/mpas-jedi/test
mkdir -p "$OUT" "$T/testinput/h7"
cp "$HERE"/h7/*.yaml "$T/testinput/h7/"
rm -rf "$T"/Data/states/mpas.h7_* "$T"/Data/os/obsout_h7_* "$OUT/states" "$OUT/os" "$OUT/manifest.sha256"
run() {  # lane
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e OMP_NUM_THREADS=1 \
    -e GFORTRAN_CONVERT_UNIT=big_endian:101-200 -v "$ROOT":/work -w /work/$B/mpas-jedi/test \
    "$IMAGE" /opt/views/view/bin/mpiexec -n 1 "/work/$B/bin/mpasjedi_variational.x" "testinput/h7/$1_h7.yaml" \
    > "$OUT/$1_h7.log" 2>&1
}
for k in 3denvar 3dhybrid 4denvar 4dhybrid; do
  ref=$T/testoutput/h7_$k
  rm -f "$ref.ref" "$ref.run.ref"
  touch "$ref.ref"
  # OOPS needs a reference file for the test channel: the first run writes the channel (and fails
  # the comparison with the empty reference); the second must reproduce it (a determinism check)
  run $k || true
  [ -s "$ref.run.ref" ] || { tail -30 "$OUT/${k}_h7.log"; exit 1; }
  cp "$ref.run.ref" "$ref.ref"
  run $k || { tail -30 "$OUT/${k}_h7.log"; echo "$k: the rerun did not reproduce the test channel"; exit 1; }
  cp "$ref.run" "$ref.run.ref" "$OUT/"
done
mkdir -p "$OUT/states" "$OUT/os"
cp "$T"/Data/states/mpas.h7_* "$OUT/states/"
cp "$T"/Data/os/obsout_h7_* "$OUT/os/"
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
