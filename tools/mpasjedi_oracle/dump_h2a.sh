#!/bin/bash
# H2a oracle lane for woof.hex.var (GeoVaLs, barycentric interpolation, UFO operators):
#   tools/mpasjedi_oracle/dump_h2a.sh [ROOT] [OUT]   (OUT default ROOT/dumps/h2a)
# Builds h2a/dump_f64.cc into an LD_PRELOAD shim (in the container, against the built tree's
# headers; nothing in MPAS-JEDI is patched or rebuilt), runs h2a/hofx3d_h2a.yaml (1 MPI task,
# OMP_NUM_THREADS=1) from the ctest directory and copies to OUT:
#   os/obsout_*.nc4        IODA output (MetaData, ObsValue, binary32 hofx)
#   os/geovals_*.nc        GOMsaver GeoVaLs (binary32)
#   f64/obsvec_*_hofx.f64  H(x) in binary64 (the shim; see dump_f64.cc for the layout)
#   f64/geovals_*.nc.f64   GeoVaLs in binary64
#   f64/bary.f64           every interpolation stencil and weight set (dump_f64.cc)
#   h2a_hofx3d.run.ref     the 17-digit H(x) min/max/RMS per obs space
# plus manifest.sha256 (as dump.sh: ncdump text minus file_id/history; raw bytes otherwise).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}
OUT=${2:-$ROOT/dumps/h2a}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
B=${BUILD:-build}
T=$ROOT/$B/mpas-jedi/test
mkdir -p "$OUT" "$T/testinput/h2a" "$ROOT/tools/h2a"
cp "$HERE"/h2a/hofx3d_h2a.yaml "$T/testinput/h2a/"
cp "$HERE"/h2a/dump_f64.cc "$ROOT/tools/h2a/"
rm -rf "$T/Data/os/h2a" "$OUT/os" "$OUT/f64" "$OUT/manifest.sha256"
mkdir -p "$T/Data/os/h2a"
FLAGS=$(sed -n 's/^CXX_INCLUDES = //p' "$ROOT/$B/ufo/src/ufo/CMakeFiles/ufo.dir/flags.make")
docker run --rm -u "$(id -u):$(id -g)" -v "$ROOT":/work -w /work/tools/h2a "$IMAGE" \
  g++ -std=c++17 -O2 -fPIC -shared -DH5_BUILT_AS_DYNAMIC_LIB -Dioda_SHARED=1 $FLAGS \
  -o dump_f64.so dump_f64.cc -ldl
run() {
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e OMP_NUM_THREADS=1 -e GFORTRAN_CONVERT_UNIT=big_endian:101-200 \
    -e LD_PRELOAD=/work/tools/h2a/dump_f64.so -e WOOF_F64_DIR=/work/$B/mpas-jedi/test/Data/os/h2a \
    -v "$ROOT":/work -w /work/$B/mpas-jedi/test "$IMAGE" \
    /opt/views/view/bin/mpiexec -n 1 /work/$B/bin/mpasjedi_hofx3d.x testinput/h2a/hofx3d_h2a.yaml \
    > "$OUT/hofx3d_h2a.log" 2>&1
}
# OOPS needs a reference file for the 17-digit .run.ref; the first run writes it (and fails the
# comparison), the second run must reproduce it under OOPS's compare.
rm -f "$T/testoutput/h2a_hofx3d.ref" "$T/testoutput/h2a_hofx3d.run.ref"
touch "$T/testoutput/h2a_hofx3d.ref"
run || true
[ -s "$T/testoutput/h2a_hofx3d.run.ref" ] || { tail -30 "$OUT/hofx3d_h2a.log"; exit 1; }
cp "$T/testoutput/h2a_hofx3d.run.ref" "$T/testoutput/h2a_hofx3d.ref"
run || { tail -30 "$OUT/hofx3d_h2a.log"; exit 1; }
mkdir -p "$OUT/os" "$OUT/f64"
cp "$T"/Data/os/h2a/*.nc "$T"/Data/os/h2a/*.nc4 "$OUT/os/"
cp "$T"/Data/os/h2a/*_hofx.f64 "$T"/Data/os/h2a/*.nc.f64 "$T"/Data/os/h2a/bary.f64 "$OUT/f64/"
cp "$T/testoutput/h2a_hofx3d.run.ref" "$OUT/"
docker run --rm -u "$(id -u):$(id -g)" -v "$OUT":/d -w /d "$IMAGE" bash -c '
  set -eo pipefail
  for f in $(find . -type f ! -name "*.log" ! -name manifest.sha256 | sort); do
    case $f in
      *.nc|*.nc4) h=$(ncdump $f | grep -v "^[[:space:]]*:file_id\|^[[:space:]]*:history\|^netcdf" | sha256sum | cut -d" " -f1);;
      *) h=$(sha256sum $f | cut -d" " -f1);;
    esac
    echo "$h  $f"
  done > manifest.sha256.partial
  mv manifest.sha256.partial manifest.sha256'
wc -l "$OUT/manifest.sha256"
