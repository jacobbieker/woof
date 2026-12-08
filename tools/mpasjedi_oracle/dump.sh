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
# plus manifest.sha256 (sha256 of every harvested file).  Compare two runs:
#   diff run1/manifest.sha256 run2/manifest.sha256   (empty = 0 B differences)
# One MPI task, OMP_NUM_THREADS=1 (set in the container invocation).
set -e
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}
OUT=${2:-$ROOT/dumps/run1}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
TESTS=${TESTS:-"linvarcha hofx3d hofx4d dirac_bumpcov dirac_bumploc dirac_diffusion_univariate 3dvar_bumpcov 3dfgat 4dfgat 3denvar_bumploc 3dhybrid_bumpcov_bumploc 4denvar_bumploc 3denvar_amsua_bc"}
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
(cd "$OUT" && find . -type f ! -name ctest.log ! -name manifest.sha256 | sort | xargs sha256sum > manifest.sha256)
wc -l "$OUT/manifest.sha256"
