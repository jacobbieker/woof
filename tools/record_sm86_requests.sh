#!/bin/bash
# record_sm86_requests.sh OUTDIR COMMAND [ARGS...]
# Run COMMAND on a CUDA card with an EMPTY CuPy kernel cache and every compile request recorded to OUTDIR/rec-<pid>.json
# (WOOF_AOT_RECORD), for tools/build_sm86_pack.py.  Run it in the exact CuPy/NVRTC environment the pack is for, once per
# lane, and again when a kernel source the lanes use changes: the lanes the shipped sm86 pack covers are
#   - a cold RDA 4dvar:  woof rda run --engine 4dvar ... (any recipe; the DA stages and the free forecast)
#   - the WRF-exact 4D-Var lanes:  woof var ... --4dvar (L0 and L1)
# then:  python tools/build_sm86_pack.py --recordings OUTDIR/rec-*.json --workers 4   (woof.kernel_aot lanes)
#        python tools/build_sm86_pack.py --hex --recordings OUTDIR/hex-*.json   (hex core: WOOF_HEX_AOT_RECORD=OUTDIR/hex-{pid}.json)
set -euo pipefail
OUT=$1; shift
mkdir -p "$OUT"
CACHE=$(mktemp -d "$OUT/cupy-cache.XXXXXX")
trap 'rm -rf "$CACHE"' EXIT
CUPY_CACHE_DIR=$CACHE WOOF_AOT_RECORD="$OUT/rec-{pid}.json" WOOF_HEX_AOT_RECORD="$OUT/hex-{pid}.json" "$@"
