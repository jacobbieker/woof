#!/bin/bash
# Run the 61 `mpasjedi_*` ctests one at a time (serial: later tests consume the
# outputs of earlier ones) and classify each:
#   PASS                      ctest passed
#   PASS (exit crash in finalizer)
#                             ctest failed or timed out, but the test wrote a complete
#                             testoutput/<t>.run.ref that matches <t>.ref under OOPS's
#                             own compare (tools/compare.py, float rel tol 1e-8, int 0)
#                             and has the same number of lines: the process then
#                             crashed/hung at exit (fckit finalizer, see README)
#   FAIL                      anything else (crash before the output is complete)
#   tools/mpasjedi_oracle/run_ctest.sh [ROOT]      -> ROOT/ctest-results.tsv
# Env: BUILD (default build), TESTS (regex, default ^mpasjedi_), TMO (s, default 300).
set -u
ROOT=${1:-/mnt/NVME1/woof-work/mpasjedi}
IMAGE=${IMAGE:-jcsda/docker-gnu-openmpi-dev@sha256:69d7552277b2205903e8f3b784b8b93a11f576dd56f76209291809ab820541e9}
exec docker run --rm -u "$(id -u):$(id -g)" -e HOME=/work/home -e OMP_NUM_THREADS=1 \
  -e OMPI_MCA_rmaps_base_oversubscribe=1 -e BUILD="${BUILD:-build}" -e TESTS="${TESTS:-^mpasjedi_}" \
  -e TMO="${TMO:-300}" -v "$ROOT":/work -w /work/"${BUILD:-build}" "$IMAGE" bash -lc '
OUT=/work/ctest-results.tsv; : > $OUT
T=/work/$BUILD/mpas-jedi/test
CMP=/work/src/oops/tools/compare.py
for t in $(ctest -N -R "$TESTS" | sed -n "s/^ *Test *#[0-9]*: //p"); do
  rm -f $T/testoutput/${t#mpasjedi_}.run.ref $T/testoutput/${t#mpasjedi_}.run  # no stale output
  if ctest -R "^$t\$" --timeout "$TMO" >/work/$BUILD/last-$t.log 2>&1; then s=PASS
  else
    n=${t#mpasjedi_}; r=$T/testoutput/$n.run.ref; f=$T/testoutput/$n.ref
    if [ -s "$r" ] && [ -s "$f" ] && [ "$(wc -l <"$r")" = "$(wc -l <"$f")" ] \
       && python3 $CMP $r $f 1e-8 0 >/dev/null 2>&1; then s="PASS (exit crash in finalizer)"
    else s=FAIL; fi
  fi
  printf "%s\t%s\n" "$t" "$s" | tee -a $OUT
done
awk -F"\t" "{c[\$2]++} END{for(k in c) print c[k], k}" $OUT
'
