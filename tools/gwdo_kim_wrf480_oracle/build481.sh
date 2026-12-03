#!/usr/bin/env bash
# The WRF v4.8.1 gwd_opt = 1 replay oracle (gwdo_version = "wrf_481").
#
#   build481.sh TREE_481 SRC_480 INPUT_DIR OUT_DIR
#
# TREE_481 is a native WRF v4.8.1 serial build (tag v4.8.1, e209f84a, with
# MMM-physics d524bc9b; GNU Fortran 13.3.0, FCOPTIM -O2 -fno-fast-math
# -ffp-contract=off -fno-tree-vectorize).  Its phys/module_bl_gwdo.o,
# phys/ccpp_kind_types.o and share/module_model_constants.o are linked as
# they are (module_bl_gwdo.F is byte-identical 4.8.0 -> 4.8.1).
# bl_gwdo.F90 is compiled here, twice, with the build's own flags: from
# TREE_481 (the result disassembles identically to TREE_481's own
# phys/physics_mmm/bl_gwdo.o, which this script checks) and from SRC_480,
# WRF v4.8.0's phys/physics_mmm/bl_gwdo.F90, whose words must reproduce
# the gwdo-kim480-wrf480-*.npz fixture bit for bit before the 4.8.1 words
# are trusted.  Run it inside the recipe's container:
#
#   docker run --rm -u $(id -u):$(id -g) -v $TREE:/r:ro -v $SRC480:/s:ro \
#     -v $TOOLS:/t:ro -v $D:/d wrf-oracle:u2404 \
#     bash /t/build481.sh /r /s/phys/physics_mmm/bl_gwdo.F90 /d/inputs /d
#
# For every input set S (gwdo-kim480-inputs-S.bin, written from the
# fixture by woof.verify.gwdo_kim480_oracle.write_inputs_bin) it writes
# OUT_DIR/out480/gwdo-kim480-wrf480-S.bin and
# OUT_DIR/out481/gwdo-kim480-wrf481-S.bin.
set -euo pipefail
if [[ $# -ne 4 ]]; then
    echo "usage: build481.sh TREE_481 SRC_480 INPUT_DIR OUT_DIR" >&2
    exit 2
fi
r=$(realpath "$1"); src480=$(realpath "$2"); inputs=$(realpath "$3")
out=$(realpath -m "$4")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "$(gfortran --version | sed -n 1p)" in *"13.3.0"*) ;; *)
    echo "REFUSED: the v4.8.1 objects were built by GNU Fortran 13.3.0" >&2
    exit 3 ;; esac
fl="-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -w -ffree-form
    -ffree-line-length-none -fconvert=big-endian -frecord-marker=4
    -fallow-argument-mismatch -fallow-invalid-boz"
for g in 480 481; do
    b="$out/build$g"; mkdir -p "$b" "$out/out$g"
    src=$src480; [[ $g == 481 ]] && src="$r/phys/physics_mmm/bl_gwdo.F90"
    /lib/cpp -P -nostdinc -traditional "$src" > "$b/bl_gwdo.f90"
    # shellcheck disable=SC2086
    gfortran -c $fl -I "$r/phys" -I "$r/share" -J "$b" "$b/bl_gwdo.f90" \
        -o "$b/bl_gwdo.o"
    if nm -u "$b/bl_gwdo.o" | grep -q '_ZGV'; then
        echo "REFUSED: bl_gwdo.o ($g) pulls a libmvec vector symbol" >&2
        exit 5
    fi
    gfortran -c -O0 -ffp-contract=off -cpp -ffree-form \
        -ffree-line-length-none -J "$b" -I "$b" -I "$r/phys" -I "$r/frame" \
        -I "$r/share" -o "$b/driver.o" "$here/run_gwdo_kim480.F90"
    gfortran -o "$b/run" "$b/driver.o" "$r/phys/module_bl_gwdo.o" \
        "$b/bl_gwdo.o" "$r/phys/ccpp_kind_types.o" \
        "$r/share/module_model_constants.o"
    for f in "$inputs"/gwdo-kim480-inputs-*.bin; do
        s=$(basename "$f" .bin); s=${s#gwdo-kim480-inputs-}
        "$b/run" "$f" "$out/out$g/gwdo-kim480-wrf$g-$s.bin"
    done
done
dis() { objdump -d "$1" | tail -n +4 | sha256sum | cut -d' ' -f1; }
if [[ $(dis "$r/phys/physics_mmm/bl_gwdo.o") != $(dis "$out/build481/bl_gwdo.o") ]]; then
    echo "REFUSED: the recompiled 4.8.1 bl_gwdo.o differs from the tree's" >&2
    exit 4
fi
echo "gwdo-kim481 oracle: wrote $out/out480 and $out/out481"
