#!/usr/bin/env bash
# Build and run the AFWA turbulence column oracle from byte-unmodified WRF v4.8.1 (CPU only).
#
#   build.sh WRF481_SOURCE_ROOT OUT_DIR
#
# Compiles phys/module_diag_functions.F as it is, and the part of phys/module_diag_afwa.F after
# afwa_diagnostics_driver (the lines between "END SUBROUTINE afwa_diagnostics_driver" and
# "END MODULE module_diag_afwa", cut by marker) wrapped in a module of its own; both files must match
# wrf481_sha256.txt.  run_turb.F90 writes out the driver's glue.  Leaves OUT_DIR/{columns.bin,oracle.bin,receipt.txt};
# the committed copies are fixture/.  gfortran -O0 -ffp-contract=off.
#
# -finit-local-zero: turbulence_diagnostics passes terrain_dx and terrain_dy to LLT_MountainWave, but nothing
# declares or sets them (implicit REAL locals of an IMPLICIT-typed routine), so WRF reads undefined stack words
# there.  This oracle zeroes them, which takes the mountain-wave term to 0 (woof's definition, both modes:
# docs/public/PHYSICS.md "AFWA turbulence").  No other local of the routines it runs is read before it is set,
# except LLT_MountainWave's min_uv_term on its first pass, which is overwritten before use.
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: build.sh WRF481_SOURCE_ROOT OUT_DIR" >&2; exit 2; }
root=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python3}
for name in module_diag_afwa.F module_diag_functions.F; do
    want=$(grep -F "phys/$name" "$here/wrf481_sha256.txt" | cut -d' ' -f1)
    have=$( (sha256sum "$root/phys/$name" 2>/dev/null || shasum -a 256 "$root/phys/$name") | cut -d' ' -f1)
    [[ "$want" == "$have" ]] || { echo "$name differs from WRF v4.8.1" >&2; exit 3; }
done
cd "$out"
"$python" "$here/make_columns.py" .
afwa=$root/phys/module_diag_afwa.F
first=$(grep -n 'END SUBROUTINE afwa_diagnostics_driver' "$afwa" | cut -d: -f1)
last=$(grep -n '^END MODULE module_diag_afwa' "$afwa" | tail -1 | cut -d: -f1)
{ printf 'MODULE module_diag_afwa_cut\n    USE diag_functions\nCONTAINS\n'; sed -n "$((first+1)),$((last-1))p" "$afwa"; printf 'END MODULE module_diag_afwa_cut\n'; } > afwa_cut.F90
flags="-O0 -ffp-contract=off -fno-fast-math -ffree-form -ffree-line-length-none -cpp -DNMM_CORE=0 -DEM_CORE=1 -finit-local-zero"
gfortran $flags -c "$root/phys/module_diag_functions.F"
gfortran $flags -c afwa_cut.F90
gfortran $flags -c "$here/run_turb.F90"
gfortran -o run_turb run_turb.o afwa_cut.o module_diag_functions.o
./run_turb columns.bin oracle.bin
{ echo "gfortran: $(gfortran --version | head -1)"; echo "host: $(uname -sm)"; echo "libc: $(ldd --version 2>&1 | head -1)"; echo "flags: $flags"; } > receipt.txt
