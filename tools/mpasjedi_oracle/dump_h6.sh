#!/bin/bash
# H6 oracle lane for woof.hex.var (FGAT):
#   tools/mpasjedi_oracle/dump_h6.sh [ROOT] [OUT]   (OUT default ROOT/dumps/h6)
# Builds h6/dump_traj.cc into an LD_PRELOAD shim (in the container, against the built tree's
# headers; nothing in MPAS-JEDI is patched or rebuilt) and runs h6/3dfgat_h6.yaml and
# h6/4dfgat_h6.yaml (the 3dfgat and 4dfgat ctests, outputs renamed; 1 MPI task,
# OMP_NUM_THREADS=1) from the ctest directory.  Each runs first without the shim (its test
# channel becomes the reference) and then with it; the two test channels must be byte-identical,
# so writing the trajectory does not move the run.  Copied to OUT:
#   states/mpas.h6_{3dfgat,4dfgat}.*   analysis and the increment of each outer loop
#   traj/{3dfgat,4dfgat}/traj<run>.*.f64   the nonlinear trajectory in binary64 (dump_traj.cc
#                                      layout): the window start, then every 45 min model step;
#                                      run 1 = the first outer loop, 4dfgat's runs 2 and 3 = the
#                                      second loop and the final evaluation
#   h6_*.run, h6_*.run.ref             the log and the test channel (16-digit Jo per obs space)
#   os/obsout_h6_*                     IODA output (EffectiveQC*/EffectiveError*, hofx*)
# plus manifest.sha256 (as dump.sh: ncdump text minus file_id/history; raw bytes otherwise).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}
OUT=${2:-$ROOT/dumps/h6}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
B=${BUILD:-build}
T=$ROOT/$B/mpas-jedi/test
mkdir -p "$OUT" "$T/testinput/h6" "$ROOT/tools/h6"
cp "$HERE"/h6/*.yaml "$T/testinput/h6/"
cp "$HERE"/h6/dump_traj.cc "$ROOT/tools/h6/"
rm -rf "$T"/Data/states/mpas.h6_* "$T"/Data/os/obsout_h6_* "$T/Data/traj_h6" "$OUT/states" "$OUT/os" "$OUT/traj" \
  "$OUT/manifest.sha256"
FLAGS=$(sed -n 's/^CXX_INCLUDES = //p' "$ROOT/$B/mpas-jedi/src/mpasjedi/CMakeFiles/mpasjedi.dir/flags.make")
docker run --rm -u "$(id -u):$(id -g)" -v "$ROOT":/work -w /work/tools/h6 "$IMAGE" \
  g++ -std=c++17 -O2 -fPIC -shared $FLAGS -o dump_traj.so dump_traj.cc -ldl
run() {  # yaml [traj dir]
  local pre=()
  [ -n "$2" ] && pre=(-e LD_PRELOAD=/work/tools/h6/dump_traj.so -e WOOF_TRAJ_DIR=/work/$B/mpas-jedi/test/$2)
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e OMP_NUM_THREADS=1 \
    -e GFORTRAN_CONVERT_UNIT=big_endian:101-200 "${pre[@]}" -v "$ROOT":/work -w /work/$B/mpas-jedi/test \
    "$IMAGE" /opt/views/view/bin/mpiexec -n 1 "/work/$B/bin/mpasjedi_variational.x" "testinput/h6/$1.yaml" \
    > "$OUT/$1${2:+.traj}.log" 2>&1
}
for k in 3dfgat 4dfgat; do
  ref=$T/testoutput/h6_$k
  rm -f "$ref.ref" "$ref.run.ref"
  touch "$ref.ref"
  # OOPS needs a reference file for the test channel; the first run writes it (and fails the comparison)
  run ${k}_h6 || true
  [ -s "$ref.run.ref" ] || { tail -30 "$OUT/${k}_h6.log"; exit 1; }
  cp "$ref.run.ref" "$ref.ref"
  mkdir -p "$T/Data/traj_h6/$k"
  run ${k}_h6 Data/traj_h6/$k || { tail -30 "$OUT/${k}_h6.traj.log"; exit 1; }
  cmp "$ref.ref" "$ref.run.ref" || { echo "$k: the shim moved the test channel"; exit 1; }
  cp "$ref.run" "$ref.run.ref" "$OUT/"
done
mkdir -p "$OUT/states" "$OUT/os" "$OUT/traj"
cp "$T"/Data/states/mpas.h6_* "$OUT/states/"
cp "$T"/Data/os/obsout_h6_* "$OUT/os/"
cp -r "$T"/Data/traj_h6/* "$OUT/traj/"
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
