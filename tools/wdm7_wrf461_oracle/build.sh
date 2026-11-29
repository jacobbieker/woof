#!/usr/bin/env bash
# Build the unmodified public-domain WRF WDM7 module, one reference only.
#
# WDM7_WRF_RELEASE selects the pinned source: 4.6.1 (default, covers 4.6.1
# through 4.8.0) or 4.8.1. WDM7_FRESH_GHW=1 (4.8.1 only) builds the
# diagnostic arm: WRF 4.8.1 assigns the wet-growth terms ghw1..ghw4 only where
# qh and qg both exceed qcrmin (module_mp_wdm7.F:1643) but reads them for
# every pgwet and phwet, so the stock module reuses the last assigned point's
# values, or an undefined value before the first assignment of the call. The
# column port evaluates each point's own terms; the diagnostic arm makes that
# one guard unconditional (a copy of the module, the pinned source untouched).
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: build.sh WRF_SOURCE_ROOT BUILD_DIR" >&2; exit 2; }
source_root=$(realpath "$1")
build_dir=$(realpath -m "$2")
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "${WDM7_WRF_RELEASE:-4.6.1}" in
  4.6.1) pin=d66e442fccc04111067e29274c9f9eaccc3cef28
         expected=384aa324dc3664af1a8d0e6244f671a76ef888a0018feb50f511803b7732edbb ;;
  4.8.1) pin=e209f84a1a811424990a8f2f373a0b77c0d35f0d
         expected=816c2325d7055fb6197da35758d11d02d8aee88d9bad1e86ddfe9009e732b5be ;;
  *) echo "WDM7_WRF_RELEASE must be 4.6.1 or 4.8.1" >&2; exit 2 ;;
esac
source="$source_root/phys/module_mp_wdm7.F"
echo "$expected  $source" | sha256sum -c --quiet
if [[ "${WDM7_FRESH_GHW:-0}" == 1 ]]; then
  [[ "${WDM7_WRF_RELEASE:-4.6.1}" == 4.8.1 ]] || { echo "WDM7_FRESH_GHW needs 4.8.1" >&2; exit 2; }
  mkdir -p "$build_dir/fresh-source"
  guard='          if(qrs(i,k,4).gt.qcrmin.and.qrs(i,k,3).gt.qcrmin) then'
  [[ "$(sed -n 1643p "$source")" == "$guard" ]] || { echo "ghw guard moved" >&2; exit 3; }
  sed '1643s/.*/          if(.true.) then/' "$source" > "$build_dir/fresh-source/module_mp_wdm7.F"
  source="$build_dir/fresh-source/module_mp_wdm7.F"
  echo "c9d1c5b861af749427dd66daf2af701f1068518cb0c86349fafa3da9d0d41165  $source" | sha256sum -c --quiet
fi
mkdir -p "$build_dir/stock"
cd "$build_dir/stock"
flags=(-O0 -cpp -ffree-form -ffree-line-length-none -DRWORDSIZE=4 -ffp-contract=off -fno-tree-vectorize)
gfortran -c "${flags[@]}" "$script_dir/../wdm5_wrf461_oracle/stub_wrf_error.F90"
gfortran -c "${flags[@]}" "$source_root/share/module_model_constants.F"
gfortran -c "${flags[@]}" "$source_root/phys/module_mp_radar.F"
gfortran -c -O0 -cpp -ffixed-form "$source_root/frame/libmassv.F"
gfortran -c "${flags[@]}" "$source"
gfortran -c "${flags[@]}" "$script_dir/run_wdm7.F90"
gfortran -o ../run_wdm7_stock ./*.o
nm -u module_mp_wdm7.o > undefined-O0.txt
if grep -q _ZGV undefined-O0.txt; then echo "unexpected vector libm reference" >&2; exit 4; fi
if objdump -d ../run_wdm7_stock | grep -E 'vfn?m(add|sub)' >/dev/null; then echo "unexpected FMA" >&2; exit 4; fi
sha256sum "$source" "$source_root/share/module_model_constants.F" "$source_root/phys/module_mp_radar.F" "$source_root/frame/libmassv.F" > ../oracle-sha256sums.txt
printf '%s\n' "$pin" > ../wrf-commit.txt
gfortran --version | head -1 > ../compiler.txt
