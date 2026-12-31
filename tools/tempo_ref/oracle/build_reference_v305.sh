#!/bin/bash
# TEMPO column oracle, referee side, for the v3.0.5 generation
# (tempo_version = "v3.0.5", woof/core/kernels/tempo305): unmodified NCAR/TEMPO
# tempo_v3.0.5 (881614f), the commit WRF v4.8.1 pins as phys/TEMPO, built with
# TEMPO's own Makefile.gfortran flags.  CPU only.
#
#   build_reference_v305.sh <work dir> <TEMPO table dir> [<WRF v4.8.1 phys/TEMPO/src>]
#
# With the third argument every source file of the clone is first checked to be
# byte-identical to that WRF tree's TEMPO.  Then as build_reference.sh: tempo_init
# on the pinned tables, the init dump (tempo_blob.bin), the column set
# (make_columns.py) and ref_out.bin.
# TEMPO_ORACLE_AWARE=off builds WRF v4.8's default configuration instead
# (mp_physics = 88, tempo_aerosolaware = tempo_hailaware = 0): tempo_init
# with both flags off and tempo_run without nc, nwfa, nifa, ng and qb, as
# module_microphysics_driver.F passes them when their packages are absent.
set -euo pipefail
WORK=${1:?usage: build_reference_v305.sh WORK_DIR TABLE_DIR [WRF_TEMPO_SRC]}
TABLES=${2:?usage: build_reference_v305.sh WORK_DIR TABLE_DIR [WRF_TEMPO_SRC]}
WRF_TEMPO_SRC=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd)
PIN=881614f68aa65de8f383d56139162049baf600fa
mkdir -p "$WORK"
cd "$WORK"
if [ ! -d TEMPO ]; then
  git clone -q https://github.com/NCAR/TEMPO.git TEMPO
fi
git -C TEMPO checkout -q $PIN
test "$(git -C TEMPO rev-parse HEAD)" = $PIN
test -z "$(git -C TEMPO status --porcelain --untracked-files=no)"   # unmodified
if [ -n "$WRF_TEMPO_SRC" ]; then
  for f in TEMPO/src/*.F90; do
    cmp "$f" "$WRF_TEMPO_SRC/$(basename "$f")"
  done
  echo "TEMPO $PIN src/*.F90 == $WRF_TEMPO_SRC" > WRF-TEMPO-IDENTITY.txt
fi

# TEMPO's Makefile.gfortran fcflags, verbatim
FCFLAGS="-c -g -O0 -fbacktrace -fcheck=all -ffree-line-length-0 -fdefault-real-8 -fdefault-double-8"
rm -rf build && mkdir -p build
for f in machine module_mp_tempo_cfgs module_mp_tempo_params module_mp_tempo_ml \
         module_mp_tempo_utils module_mp_tempo_aerosols module_mp_tempo_diags \
         module_mp_tempo_tables module_mp_tempo_main module_mp_tempo_driver; do
  gfortran $FCFLAGS -J build TEMPO/src/$f.F90 -o build/$f.o
done
gfortran $FCFLAGS -J build -I build "$HERE/../tempo_ref_driver.F90" -o build/tempo_ref_driver.o
DRIVER="$HERE/tempo_oracle_driver.F90"
if [ "${TEMPO_ORACLE_AWARE:-on}" = off ]; then
  sed -e 's/call tempo_init(tempo_cfgs=cfgs)/call tempo_init(aerosolaware_flag=.false., hailaware_flag=.false., tempo_cfgs=cfgs)/' \
      -e '/nc=nc, nwfa=nwfa, nifa=nifa, ng=ng, qb=qb, &/d' "$HERE/tempo_oracle_driver.F90" > build/tempo_oracle_driver_off.F90
  grep -q "aerosolaware_flag=.false." build/tempo_oracle_driver_off.F90
  ! grep -q "nc=nc, nwfa" build/tempo_oracle_driver_off.F90
  DRIVER=build/tempo_oracle_driver_off.F90
fi
gfortran $FCFLAGS -J build -I build "$DRIVER" -o build/tempo_oracle_driver.o
LIBOBJ=$(ls build/*.o | grep -v -e tempo_ref_driver.o -e tempo_oracle_driver.o)
gfortran -o build/tempo_ref_driver build/tempo_ref_driver.o $LIBOBJ
gfortran -o build/tempo_oracle_driver build/tempo_oracle_driver.o $LIBOBJ
gfortran --version | sed -n 1p > build/COMPILER.txt
ldd --version | sed -n 1p >> build/COMPILER.txt

# tempo_init reads the tables from the working directory
mkdir -p TEMPO/run_ref run_oracle
for t in ccn_activate.bin freeze_water_data_tempo_v3 qr_acr_qg_data_tempo_v3 qr_acr_qs_data_tempo_v3; do
  ln -sf "$TABLES/$t" TEMPO/run_ref/$t
  ln -sf "$TABLES/$t" run_oracle/$t
done
ulimit -s unlimited || true
(cd TEMPO/run_ref && "$WORK/build/tempo_ref_driver")
mv TEMPO/run_ref/tempo_blob.bin TEMPO/run_ref/tempo_ref_columns.bin .

"${PYTHON:-python3}" "$HERE/make_columns.py" "$WORK"
(cd run_oracle && "$WORK/build/tempo_oracle_driver" "$WORK/columns_in.bin" "$WORK/ref_out.bin")
sha256sum tempo_blob.bin tempo_ref_columns.bin columns_in.bin columns_catalog.json ref_out.bin \
  "$TABLES"/ccn_activate.bin "$TABLES"/*_tempo_v3 > SHA256SUMS
cat SHA256SUMS
