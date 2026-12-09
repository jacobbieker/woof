#!/bin/bash
# Harvest the oracle dumps later hex items (H1+) compare against, and prove
# they are reproducible.
#   tools/mpasjedi_oracle/dump.sh [ROOT] [OUT]   (OUT default ROOT/dumps/run1)
# Re-runs the listed ctests (prerequisite tests, e.g. parameters_bumpcov, must
# have run already: run_ctest.sh) and copies what each writes:
#   testoutput/<t>.run      full log (J, Jb, Jo per obs space, gradient norms,
#                           inner iterations; OOPS prints 17 significant
#                           digits, so no source patch is needed)
#   testoutput/<t>.run.ref  the 17-digit reference-format lines
#   Data/states/*, Data/os/*  analyses, increments, Dirac responses,
#                           H(x) (obsdataout) and GeoVaLs written by the test
# plus manifest.sha256 (content hash of every harvested file, see below).  Compare two runs:
#   diff run1/manifest.sha256 run2/manifest.sha256   (empty = 0 B differences)
# One MPI task, OMP_NUM_THREADS=1 (set in the container invocation).
set -e
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}
OUT=${2:-$ROOT/dumps/run1}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
TESTS=${TESTS:-"linvarcha hofx3d hofx4d dirac_bumpcov dirac_diffusion_univariate 3dvar 3dvar_bumpcov 3dfgat 4dfgat"}
mkdir -p "$OUT"
T=$ROOT/${BUILD:-build}/mpas-jedi/test
touch "$OUT/.stamp"
RE="^mpasjedi_($(echo $TESTS | tr ' ' '|'))\$"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e OMP_NUM_THREADS=1 \
  -e OMPI_MCA_rmaps_base_oversubscribe=1 -v "$ROOT":/work -w /work/${BUILD:-build} "$IMAGE" \
  ctest -R "$RE" -j1 > "$OUT/ctest.log" 2>&1 || { tail -20 "$OUT/ctest.log"; exit 1; }
for t in $TESTS; do cp "$T/testoutput/$t.run" "$T/testoutput/$t.run.ref" "$OUT/" 2>/dev/null || true; done
(cd "$T" && find Data/states Data/os -type f -newer "$OUT/.stamp" 2>/dev/null) | sort > "$OUT/files.txt"
while read -r f; do mkdir -p "$OUT/$(dirname "$f")"; cp "$T/$f" "$OUT/$f"; done < "$OUT/files.txt"
rm -f "$OUT/.stamp"
# Manifest.  Raw .nc/.nc4 bytes are not stable (random MPAS/IODA file_id attribute,
# HDF5 headers) and .run logs carry wall-clock timings, so: .run is not hashed,
# netCDF files are hashed as `ncdump` text minus the file_id/history lines (all data,
# attributes and dimensions), everything else (.run.ref J/Jb/Jo text) as raw bytes.
docker run --rm -u "$(id -u):$(id -g)" -v "$OUT":/d -w /d "$IMAGE" bash -c '
  for f in $(find . -type f ! -name "*.run" ! -name ctest.log ! -name manifest.sha256 ! -name files.txt | sort); do
    case $f in
      *.nc|*.nc4) h=$(ncdump $f | grep -v "^[[:space:]]*:file_id\|^[[:space:]]*:history\|^netcdf" | sha256sum | cut -d" " -f1);;
      *) h=$(sha256sum $f | cut -d" " -f1);;
    esac
    echo "$h  $f"
  done > manifest.sha256'
wc -l "$OUT/manifest.sha256"
