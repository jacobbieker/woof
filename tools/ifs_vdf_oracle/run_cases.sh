#!/usr/bin/env bash
# Runs the IFS vertical-diffusion oracle cases in the OpenIFS CY48R1.1 SCM with libvdfdump.so preloaded
# (after tools/openifs_scm_oracle/run_cases.sh and tools/ifs_vdf_oracle/build.sh), every case with the
# IFS flux boundary condition (NAM1C LSFCFLX, the SCM's own path): the package's BOMEX, TWPICE and
# DYCOMS (first 6 h at 450 s), and the cases cases.py constructs (stable, dry and moist convective, on
# L60, L91 and L137).  Each run leaves <work>/ifs_vdf/runs/<case>/vdf.bin (every VDFMAIN call).
# Then the check that the instrumented copy changes nothing: BOMEX again with the library preloaded but
# recording off, and without it; their SCM output files must be byte-identical.
#   tools/ifs_vdf_oracle/run_cases.sh <scm-work-dir>
set -euo pipefail
work=$(realpath "${1:?usage: run_cases.sh <scm-work-dir>}")
here=$(cd "$(dirname "$0")" && pwd)
pixi=${PIXI:-$HOME/.pixi/bin/pixi}
set +u; eval "$(cd "$work/env" && "$pixi" shell-hook --frozen)"; set -u
lib="$work/ifs_vdf/libvdfdump.so"
test -f "$lib"
ver="$work/expt/scm_openifs/48r1"
runs="$work/ifs_vdf/runs"
rm -rf "$runs"; mkdir -p "$runs"
python -I "$here/cases.py" "$ver" "$runs/inputs"

export OIFS_HOME="$work/src/openifs" SCM_EXEC="$work/build/bin/MASTER_scm.DP"
export SCM_VERSIONDIR="$ver" SCM_PROJDIR="$runs" OMP_NUM_THREADS=1

run() { # name scm_in namelist nflevg duration mode (dump | quiet | plain)
  local name=$1 sin=$2 nam=$3 lev=$4 dur=$5 mode=$6 exe="$SCM_EXEC"
  export SCM_IN="$sin" SCM_RUNDIR="$runs/$name" SCM_LOGFILE="$runs/$name/log.txt" NFLEVG=$lev
  mkdir -p "$SCM_RUNDIR"
  if [ "$mode" != plain ]; then
    exe="$SCM_RUNDIR/master.sh"
    { echo '#!/usr/bin/env bash'
      [ "$mode" = dump ] && echo "export WOOF_VDF_DUMP='$SCM_RUNDIR/vdf.bin'"
      echo "LD_PRELOAD='$lib' exec '$SCM_EXEC' \"\$@\""; } > "$exe"
    chmod +x "$exe"
  fi
  (cd "$SCM_RUNDIR"
   bash "$OIFS_HOME/scripts/scm/run.scm" -c "$name" -n "$nam" -t 450 -d "$dur" -x o \
     -X "$exe" > run.log 2>&1
   grep -q "Single Column Model Completed Successfully" run.log)
  echo "$name done"
}
while read -r name sin nam lev dur; do
  run "$name" "$sin" "$nam" "$lev" "$dur" dump
done < "$runs/inputs/cases.txt"
# recording changes nothing
b=$(awk '$1=="BOMEX"' "$runs/inputs/cases.txt")
read -r _ sin nam lev dur <<< "$b"
run BOMEX_plain "$sin" "$nam" "$lev" "$dur" plain
run BOMEX_quiet "$sin" "$nam" "$lev" "$dur" quiet
for f in "$runs"/BOMEX_plain/scmout*/*.nc; do
  n=$(basename "$f")
  [ "$n" = scm_in.nc ] && continue
  for g in "$runs"/BOMEX_quiet/scmout*/"$n" "$runs"/BOMEX/scmout*/"$n"; do
    cmp "$f" "$g" || { echo "instrumented VDFMAIN changed $n"; exit 1; }
  done
done
echo "instrumented VDFMAIN: SCM output byte-identical"
