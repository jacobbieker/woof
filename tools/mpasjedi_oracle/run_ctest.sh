#!/bin/bash
# Run the mpas-jedi ctests (the 61 `mpasjedi_*` tests; the oops/saber/ioda/ufo
# suites are upstream's own and not part of this gate) in the built container.
#   tools/mpasjedi_oracle/run_ctest.sh [ROOT] [extra ctest args]
# Serial (-j1): several tests consume the output of earlier ones (bump
# parameters, ensembles), and pb's cores are shared.  Results: ROOT/ctest-<date>.log
set -e
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}; shift || true
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e OMP_NUM_THREADS=1 \
  -e OMPI_MCA_rmaps_base_oversubscribe=1 -v "$ROOT":/work -w /work/${BUILD:-build} "$IMAGE" \
  bash -lc 'ctest -R "^mpasjedi_" -j1 --output-on-failure "$@"' _ "$@" \
  2>&1 | tee "$ROOT/ctest-$(date +%Y%m%d-%H%M).log"
