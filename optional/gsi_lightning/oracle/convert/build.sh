#!/usr/bin/env bash
# WOOF-OPTIN: gsi_lightning
# Build and run the convert_lghtn2ref oracle against NOAA-EMC/GSI f5be29ce.
#
#   bash optional/gsi_lightning/oracle/convert/build.sh GSI_SRC BUILD_DIR [FIXTURE_ROOT]
#
# GSI's src/GSD/gsdcloud/{kinds.f90, read_Lightning_cld.f90, convert_lghtn2ref.f90}
# compile whole and UNCHANGED from YOUR tree (sha256-pinned in SOURCES.sha256),
# with gfortran -O0 -ffp-contract=off.  The winter driver links a copy of
# convert_lghtn2ref.f90 in which the one statement `season=1` reads `season=2`
# (GSI hard-wires summer; nothing else differs, and the build checks that the
# copy differs from the original in exactly that line).  Every case under
# FIXTURE_ROOT/<season>/<case>/input.bin (make_cases.py) runs in its own process,
# because convert_lghtn2ref rescales its SAVEd newlvlAll on every call.
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "usage: build.sh GSI_SRC BUILD_DIR [FIXTURE_ROOT]" >&2
    exit 2
fi
src=$(cd "$1" && pwd)
mkdir -p "$2"
build=$(cd "$2" && pwd)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fixtures=${3:-${here}/../fixtures}
mkdir -p "${fixtures}"
fixtures=$(cd "${fixtures}" && pwd)
if command -v sha256sum >/dev/null; then sha_cmd=(sha256sum); else sha_cmd=(shasum -a 256); fi
sha() { "${sha_cmd[@]}" "$@"; }

while read -r sum rel; do
    [[ -z "${sum}" || "${sum}" == \#* ]] && continue
    got=$(sha "${src}/${rel}" | cut -d' ' -f1)
    if [[ "${got}" != "${sum}" ]]; then
        echo "${rel}: sha256 ${got}, pinned ${sum}" >&2
        exit 3
    fi
done < "${here}/SOURCES.sha256"

cd "${build}"
fc=(gfortran -c -O0 -ffp-contract=off -fno-fast-math -I "${build}")
g="${src}/src/GSD/gsdcloud"
"${fc[@]}" -o kinds.o "${g}/kinds.f90"
"${fc[@]}" -o read_Lightning_cld.o "${g}/read_Lightning_cld.f90"
"${fc[@]}" -o convert_summer.o "${g}/convert_lghtn2ref.f90"
sed 's/^  season=1$/  season=2/' "${g}/convert_lghtn2ref.f90" > convert_lghtn2ref_winter.f90
changed=$(diff "${g}/convert_lghtn2ref.f90" convert_lghtn2ref_winter.f90 | grep -c '^[<>]' || true)
if [[ "${changed}" != "2" ]] || ! grep -q '^  season=2$' convert_lghtn2ref_winter.f90; then
    echo "the winter copy must differ from GSI's file in the one season line" >&2
    exit 4
fi
"${fc[@]}" -o convert_winter.o convert_lghtn2ref_winter.f90
"${fc[@]}" -cpp -o run_convert.o "${here}/run_convert.F90"
gfortran -o run_convert_summer kinds.o read_Lightning_cld.o convert_summer.o run_convert.o
gfortran -o run_convert_winter kinds.o read_Lightning_cld.o convert_winter.o run_convert.o

for season in summer winter; do
    for case in "${fixtures}/${season}"/*/; do
        [[ -f "${case}input.bin" ]] || continue
        "./run_convert_${season}" "${case%/}" > "${build}/$(basename "${case}")-${season}.log"
    done
done
(cd "${fixtures}" && find . -name '*.bin' | LC_ALL=C sort | xargs "${sha_cmd[@]}" > oracle-sha256sums.txt)
{
    echo "# gfortran: $(gfortran --version | head -1)"
    echo "# flags:    -O0 -ffp-contract=off -fno-fast-math"
    cat "${here}/SOURCES.sha256"
    (cd "${here}" && sha ./run_convert.F90 ./make_cases.py ./build.sh | sed 's#  \./#  optional/gsi_lightning/oracle/convert/#')
} > "${fixtures}/oracle-provenance.txt"
echo "convert_lghtn2ref oracle built in ${build}; fixtures in ${fixtures}"
