#!/usr/bin/env bash
# Build and run the WRF 4.8.1 Ruiz-Arias split oracle (CPU only).
#
#   bash build.sh WRF_SOURCE_ROOT BUILD_DIR NPZ
#
# extract.py cuts module_radiation_driver.F:2896-2912 unchanged from the
# v4.8.1 bytes; it is compiled with WRF's stock GNU serial flags
# (configure option 32: -O2 -ftree-vectorize -funroll-loops, no -march, so
# no fused multiply-add; the object is checked for one) and linked against
# the toolchain's glibc libm, as wrf.exe is.  Writes the oracle npz the test
# reads, and SOURCES.sha256 / TOOLCHAIN.txt beside it.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$(realpath "$1")"; out="$(realpath -m "$2")"; npz="$(realpath -m "$3")"
python3 "$here/extract.py" "$src" "$out"
python3 "$here/make_fixture.py" inputs "$out"
cp "$here/driver.F90" "$out/"
cd "$out"
flags=(-ffree-form -ffree-line-length-none -O2 -ftree-vectorize -funroll-loops -w)
gfortran "${flags[@]}" -c wrf_ruiz_arias.F90
gfortran -O0 -c driver.F90
if objdump -d wrf_ruiz_arias.o | grep -Eqi 'vfn?m(add|sub)'; then
  echo "refusing: the WRF object holds a fused multiply-add" >&2
  exit 1
fi
gfortran -o oracle driver.o wrf_ruiz_arias.o
./oracle
python3 "$here/make_fixture.py" pack "$out" "$npz"
dest="$(dirname "$npz")"
( cd "$src" && sha256sum phys/module_radiation_driver.F ) > "$dest/SOURCES.sha256"
( cd "$here" && sha256sum extract.py driver.F90 make_fixture.py build.sh ) > "$dest/HARNESS.sha256"
{
  echo "gfortran: $(gfortran --version | head -1)"
  echo "glibc: $(ldd --version | head -1)"
  echo "host: $(uname -srm)"
  echo "flags: ${flags[*]}"
  echo "release: 4.8.1"
} > "$dest/TOOLCHAIN.txt"
