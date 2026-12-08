#!/bin/bash
# Build MPAS-JEDI 4.0.1 (mpas-bundle 4.0.1, MPAS v8.4.1) CPU-only on pb inside
# the pinned JCSDA spack-stack 1.9 container.  Host-side entry point:
#   tools/mpasjedi_oracle/build.sh [ROOT]      (ROOT default /mnt/NVME1/woof-work/mpasjedi)
# Never put ROOT on /mnt/NVME2 (98% full).  Source pins: PINS.txt.
set -ex
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
J=${J:-12}   # pb has 32 cores shared with GPU jobs: never above 12
HERE=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD:-build}
mkdir -p "$ROOT"/home "$ROOT/$BUILD"
if [ ! -d "$ROOT/src/.git" ]; then
  git clone -q https://github.com/JCSDA/mpas-bundle.git "$ROOT/src"
fi
git -C "$ROOT/src" fetch -q --tags
git -C "$ROOT/src" checkout -q 4.0.1
[ "$(git -C "$ROOT/src" rev-parse HEAD)" = de74d3271854300cfbe4a27bcdd057d466e7ce22 ] || { echo "mpas-bundle pin mismatch" >&2; exit 1; }
# mpas-bundle follows the moving branch release/4.0.1 for mpas-jedi; pin it to
# the 4.0.1 tag commit (7047ef5) in the working copy (not committed upstream).
sed -i 's|BRANCH release/4.0.1 UPDATE|TAG 7047ef584055af2eebe9eca1bb45f2bd4519ccac UPDATE|' "$ROOT/src/CMakeLists.txt"
# oops 1.13 requires atlas >= 0.35 but the bundle pins 0.34.0 (a bundle bug): use 0.35.0.
sed -i 's|atlas.git" TAG 0.34.0|atlas.git" TAG 0.35.0|' "$ROOT/src/CMakeLists.txt"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e J="$J" -e FOPT="$FOPT" -e SKIP_OFF="$SKIP_OFF" -e EXTRA_CMAKE="$EXTRA_CMAKE" -e BUILD="$BUILD" \
  -v "$ROOT":/work -v "$HERE":/oracle:ro -w /work/$BUILD "$IMAGE" bash -lc '
  set -ex
  git lfs install --skip-repo
  git config --global --add safe.directory "*"
  git config --global advice.detachedHead false
  # libesmf.a (spack view) needs libgfortran named explicitly at link time.
  # MPAS_DOUBLE_PRECISION=ON is the bundle default (binary64 oracle).
  ecbuild -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DMPAS_DOUBLE_PRECISION=ON ${EXTRA_CMAKE} ${SKIP_OFF:+-DBUNDLE_SKIP_ECKIT=OFF -DBUNDLE_SKIP_FCKIT=OFF -DBUNDLE_SKIP_ATLAS=OFF -DFortran=Fortran -DENABLE_OMP=ON} \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -lgfortran" /work/src
  # The container is spack-stack 1.9 (eckit 1.28, fckit 0.13, atlas 0.40; oops 1.13
  # itself needs atlas >= 0.35; the older skylab-v8 stack cannot compile oops 1.13).
  # With gfortran 13 the default Release Fortran flags (-O3 -funroll-all-loops
  # -finline-functions) give crashes in BUMP/ESMF code.  FOPT (default -O1) replaces
  # them in every generated Fortran flags.make.
  find /work/$BUILD -name flags.make | xargs sed -i "/Fortran_FLAGS/ s/-O3 -DNDEBUG -funroll-all-loops -finline-functions/${FOPT:--O3 -DNDEBUG -funroll-all-loops -finline-functions}/"
  make -j"$J" 2>&1 | tail -n 40 > /work/$BUILD-make.tail || true
  ls /work/$BUILD/bin/mpasjedi_*.x
' 
# record the resolved pin of every fetched project
for d in "$ROOT"/src/*/; do
  [ -d "$d/.git" ] || continue
  echo "$(basename "$d") $(git -C "$d" describe --tags --always 2>/dev/null) $(git -C "$d" rev-parse HEAD)"
done > "$ROOT/PINS.resolved.txt"
cat "$ROOT/PINS.resolved.txt"
