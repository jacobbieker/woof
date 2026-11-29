#!/usr/bin/env bash
# Build the standalone native UDM driver (run_udm.F90) against one pinned,
# otherwise unmodified WRF module_mp_udm.F, instrumented only by
# instrument_driver.py's boundary captures (every call is captured here).
#
# usage: UDM_WRF_RELEASE=4.8.0|4.8.1 build_native.sh WRF_SOURCE_ROOT BUILD_DIR
# (Linux: GNU sed, realpath -m, sha256sum; the oracle image wrf-oracle:u2404.)
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: build_native.sh WRF_SOURCE_ROOT BUILD_DIR" >&2; exit 2; }
source_root=$(realpath "$1")
build_dir=$(realpath -m "$2")
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ -n "${UDM_WRF_RELEASE:-}" ]] || { echo "set UDM_WRF_RELEASE=4.8.0 or 4.8.1" >&2; exit 2; }
case "$UDM_WRF_RELEASE" in
  4.8.0) expected=c76e37d6ad81dd0fd86064857fc8a352bc9075b1370262713a6b4abb53ef50b4 ;;
  4.8.1) expected=287c62dd42c3180c44719ca1ae38c110e34b3a627ef67091582dc7dff641c5b0 ;;
  *) echo "UDM_WRF_RELEASE must be 4.8.0 or 4.8.1" >&2; exit 2 ;;
esac
source="$source_root/phys/module_mp_udm.F"
echo "$expected  $source" | sha256sum -c --quiet
mkdir -p "$build_dir/obj" "$build_dir/evidence"
python3 "$script_dir/instrument_driver.py" "$source" "$build_dir/evidence"
gate='(itimestep==1.OR.itimestep==2.OR.itimestep==30.OR.itimestep==100)'
grep -qF "$gate" "$build_dir/evidence/module_mp_udm.F"
sed -i "s/(itimestep==1\.OR\.itimestep==2\.OR\.itimestep==30\.OR\.itimestep==100)/.true./" \
  "$build_dir/evidence/module_mp_udm.F"
cd "$build_dir/obj"
flags=(-O0 -cpp -ffree-form -ffree-line-length-none -DRWORDSIZE=4 -ffp-contract=off -fno-tree-vectorize)
gfortran -c "${flags[@]}" "$script_dir/../wdm5_wrf461_oracle/stub_wrf_error.F90"
gfortran -c "${flags[@]}" "$source_root/share/module_model_constants.F"
gfortran -c "${flags[@]}" "$source_root/phys/module_gfs_machine.F"
gfortran -c "${flags[@]}" "$source_root/phys/module_mp_radar.F"
gfortran -c "${flags[@]}" "$build_dir/evidence/module_mp_udm.F"
gfortran -c "${flags[@]}" "$script_dir/run_udm.F90"
gfortran -o ../run_udm ./*.o
if objdump -d ../run_udm | grep -E 'vfn?m(add|sub)' >/dev/null; then echo "unexpected FMA" >&2; exit 4; fi
sha256sum "$source" "$source_root/share/module_model_constants.F" "$source_root/phys/module_gfs_machine.F" "$source_root/phys/module_mp_radar.F" > ../oracle-sha256sums.txt
gfortran --version | head -1 > ../compiler.txt
