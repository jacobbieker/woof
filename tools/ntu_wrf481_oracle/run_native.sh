#!/usr/bin/env bash
# Run build.sh's executables over make_batches.py's batches.
#
#   run_native.sh BUILD_DIR BATCH_DIR OUT_DIR TAG
#
# Writes OUT_DIR/ntu481-TAG-<batch>.bin (run481cr when TAG is "crgamma",
# run481 otherwise) and OUT_DIR/ntu480-TAG-<batch>.bin (the v4.8.0 control), every v4.8.1 batch with
# has_reqc = has_reqi = has_reqs = 1 and diagflag, do_radar_ref = 1, plus
# OUT_DIR/ntu481-TAG-A-nodiag.bin (all three off) for the invariance check.
# TAG names the C library the run used: run it in wrf-oracle:u2404 for
# glibc 2.39 (TAG stock239 or crgamma) and in an Ubuntu 26.04 image for
# glibc 2.43 (TAG stock243).
set -euo pipefail
b=$(realpath "$1"); in=$(realpath "$2"); out=$(realpath -m "$3"); tag=$4
mkdir -p "$out"
exe=$b/run481; [[ $tag == crgamma ]] && exe=$b/run481cr
for f in "$in"/ntu_batch_*.bin; do
    n=$(basename "$f" .bin); n=${n#ntu_batch_}
    "$exe" "$f" "$out/ntu481-$tag-$n.bin" 1 1
    "$b/run480" "$f" "$out/ntu480-$tag-$n.bin"
done
"$exe" "$in/ntu_batch_A.bin" "$out/ntu481-$tag-A-nodiag.bin" 0 0
ldd --version | sed -n 1p > "$out/glibc-$tag.txt"
