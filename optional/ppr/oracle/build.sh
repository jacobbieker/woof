#!/usr/bin/env bash
# Build the column oracle: PPR's own rmap1d behind run_columns.F90.
#
#   bash optional/ppr/oracle/build.sh PPR_ROOT BUILD_DIR
#
# PPR_ROOT is a checkout of https://github.com/dengwirda/PPR at the commit in
# SOURCES.sha256; every file is checked before anything is compiled and none
# is changed. gfortran -O0 -ffp-contract=off, as the E3SM ocean oracle.
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: build.sh PPR_ROOT BUILD_DIR" >&2; exit 2; }
ppr=$(cd "$1" && pwd); mkdir -p "$2"; out=$(cd "$2" && pwd)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if command -v sha256sum >/dev/null; then sha=(sha256sum); else sha=(shasum -a 256); fi
( cd "${ppr}" && grep -v '^#' "${here}/SOURCES.sha256" | "${sha[@]}" -c --quiet - ) || {
    echo "a PPR source differs from SOURCES.sha256; refusing to build" >&2
    exit 3
}
fc=${GFORTRAN:-gfortran}
cd "${out}"
flags=(-c -cpp -O0 -ffp-contract=off -ffree-form -ffree-line-length-none -I"${ppr}/src")
"${fc}" "${flags[@]}" -o ppr_1d.o "${ppr}/src/ppr_1d.f90"
"${fc}" "${flags[@]}" -o run_columns.o "${here}/run_columns.F90"
"${fc}" -o run_columns run_columns.o ppr_1d.o
"${fc}" --version | head -1 > TOOLCHAIN.txt
echo "built ${out}/run_columns"
