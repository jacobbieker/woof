#!/usr/bin/env bash
# Build and run the WRF-Solar EPS (multi_perturb = 1) scheme-hook oracle from
# byte-unmodified WRF v4.8.1, CPU only.
#
#   build.sh WRF_SOURCE_ROOT OUT_DIR
#
# Two records:
#  1. FARMS, Deng, Thompson and the icloud = 3 inputs: the v4.7.1 harness
#     (tools/wrfsolar_eps_wrf471_oracle: extract.py, make_inputs.py,
#     run_eps.F90) run on the v4.8.1 tree.  The hook text is unchanged
#     between the releases, so the cut sources, inputs.bin and eps.out.bin
#     must equal the v4.7.1 record's (tests/data/oracles/wrfsolar_eps);
#     this script stops if they do not.
#  2. MYNN and Noah (extract.py, make_inputs.py, run_eps481.F90 here):
#     inputs481.bin and eps481.out.bin.
# Same compiler, flags and platform rule as the v4.7.1 harness (x86-64 is
# the reference of record: gfortran -O0 lowers MAX/MIN to maxss/minss, whose
# signed-zero tie is the operand order GCC picks per statement).  On pb, in
# the repository's WRF oracle container,
#
#   E=$(pixi exec -s gfortran sh -c 'echo $CONDA_PREFIX')
#   docker run --rm -u $(id -u):$(id -g) -v $E:$E:ro -v $WRF:/wrf:ro \
#       -v $PWD:$PWD -w $PWD -e PATH=$E/bin:/usr/bin:/bin \
#       -e PYTHON=$PWD/.pixi/envs/default/bin/python ubuntu:26.04 \
#       bash tools/wrfsolar_eps_wrf481_oracle/build.sh /wrf OUT_DIR
#
# tests/test_wrfsolar_eps_wrf481_oracle.py grades the port against it.
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: build.sh WRF_SOURCE_ROOT OUT_DIR" >&2; exit 2; }
root=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
v471=$here/../wrfsolar_eps_wrf471_oracle
record471=$here/../../tests/data/oracles/wrfsolar_eps
python=${PYTHON:-python3}
nm=${NM:-$(command -v nm || command -v x86_64-conda-linux-gnu-nm)}
[[ -n "$nm" ]] || { echo "no nm on PATH" >&2; exit 2; }

pinned=e209f84
while read -r want f; do
    have=$(sha256sum "$root/$f" | cut -d' ' -f1)
    [[ "$want" == "$have" ]] || { echo "$f differs from WRF v4.8.1 ($pinned)" >&2; exit 3; }
done < "$here/wrf481_sha256.txt"
[[ "$(uname -m)" == "x86_64" ]] || { echo "not x86-64; see the header" >&2; exit 4; }

cd "$out"
flags="-O0 -ffp-contract=off -fno-fast-math -ffree-form -ffree-line-length-none"
# 1. the v4.7.1 harness on the v4.8.1 tree
"$python" "$v471/extract.py" "$root" .
"$python" "$v471/make_inputs.py" .
for m in eps_rad_cut eps_shcu_cut eps_mp_cut eps_cld3_cut; do
    gfortran $flags -c $m.F90 -o $m.o
done
gfortran $flags -c "$v471/run_eps.F90" -o run_eps.o
gfortran eps_rad_cut.o eps_shcu_cut.o eps_mp_cut.o eps_cld3_cut.o run_eps.o -o run_eps
./run_eps
for f in eps_rad_cut.F90 eps_shcu_cut.F90 eps_mp_cut.F90 eps_cld3_cut.F90 inputs.bin eps.out.bin; do
    want=$(grep -E "  $f\$" "$record471/receipt.txt" | cut -d' ' -f1)
    have=$(sha256sum "$f" | cut -d' ' -f1)
    [[ "$want" == "$have" ]] || { echo "$f differs from the v4.7.1 record" >&2; exit 6; }
done
# 2. MYNN and Noah
"$python" "$here/extract.py" "$root" .
"$python" "$here/make_inputs.py" .
for m in eps_pbl_cut eps_lsm_cut; do
    gfortran $flags -c $m.F90 -o $m.o
done
gfortran $flags -c "$here/run_eps481.F90" -o run_eps481.o
gfortran eps_pbl_cut.o eps_lsm_cut.o run_eps481.o -o run_eps481
for m in eps_rad_cut eps_shcu_cut eps_mp_cut eps_cld3_cut eps_pbl_cut eps_lsm_cut; do "$nm" -u $m.o; done > undefined.txt
if grep -qE '(powf|expf|logf|log10f|sqrtf|sinf|cosf|_ZGV)' undefined.txt; then echo "libm symbol in a hook" >&2; cat undefined.txt >&2; exit 5; fi
./run_eps481
{
    echo "wrf v4.8.1 commit $pinned"
    gfortran --version | sed -n 1p
    echo "flags: $flags"
    echo "machine: $(uname -m)"
    echo "undefined symbols in the hooks: $(tr -s ' ' < undefined.txt | tr '\n' ' ')"
    echo "v4.7.1 record reproduced on v4.8.1: eps_rad_cut eps_shcu_cut eps_mp_cut eps_cld3_cut inputs.bin eps.out.bin"
    (cd "$root" && sha256sum $(cut -d' ' -f3 "$here/wrf481_sha256.txt"))
    sha256sum eps_rad_cut.F90 eps_shcu_cut.F90 eps_mp_cut.F90 eps_cld3_cut.F90 \
        eps_pbl_cut.F90 eps_lsm_cut.F90 \
        "$here/extract.py" "$here/run_eps481.F90" "$here/make_inputs.py" "$here/build.sh" \
        inputs.bin eps.out.bin inputs481.bin eps481.out.bin | sed "s#$here/#tools/wrfsolar_eps_wrf481_oracle/#"
} > receipt.txt
cat receipt.txt
