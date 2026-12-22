#!/bin/bash
# WRFDA radar assimilation (use_radarobs) on an existing WRFDA run, inside the oracle container
# (docs/var.md "Radar"; tests/test_var_radar.py).
#
# SRC is a finished run directory of run_tutorial.sh (3D-Var), run_fgat.sh da (FGAT), run_hybrid.sh,
# run_4denvar.sh or run_4dvar.sh.  Its inputs are copied to DEST, the *.radar files of RDIR are copied in
# (ob.radar for one slot; ob01.radar .. obNN.radar for several), &wrfvar4 gets use_radarobs = .true. and
# USE's switches (default rv: use_radar_rv; also rhv, rqv, rf), WRFVAR2/WRFVAR4/WRFVAR5/WRFVAR7 and RADAR_DA
# (comma-terminated name=value lines) go to their namelist groups, and da_wrfvar.exe of $W/src/$TREE runs.
# ONLY=1 also switches off every conventional type the tutorial files hold.  DUMP=1 requires woof_iv.bin
# (a build with woof_dump.inc: TREE=WRFV4.8.1-dump).
#
# python tests/_var_radar_case.py FG OUT writes a synthetic case.
# usage: [TREE=WRFV4.8.1-dump] [ONLY=1] [DUMP=1] [USE='rv rhv'] [WRFVAR7=...] [RADAR_DA=...]
#        run_radar.sh SRC DEST RDIR   (absolute paths)
set -eux
SRC=${1:?usage: run_radar.sh SRC DEST RDIR}
DEST=${2:?usage: run_radar.sh SRC DEST RDIR}
RDIR=${3:?usage: run_radar.sh SRC DEST RDIR}
W=${W:-/d/scratch/wrfda}; S=$W/src/${TREE:-WRFV4.8.1-dump}
[ -x "$S/var/build/da_wrfvar.exe" ] || { echo "no da_wrfvar.exe under $S" >&2; exit 2; }
[ -s "$SRC/namelist.input" ] || { echo "$SRC has no namelist.input" >&2; exit 2; }
SRC=$(realpath -e "$SRC"); RDIR=$(realpath -e "$RDIR"); DEST=$(realpath -m "$DEST")
for d in "$SRC" "$RDIR"; do   # DEST is deleted: it must not be, hold or sit inside an input
  case "$DEST/" in "$d"/*) echo "DEST must not be $d or inside it" >&2; exit 2;; esac
  case "$d/" in "$DEST"/*) echo "DEST must not contain $d" >&2; exit 2;; esac
done
ls "$RDIR"/ob*.radar > /dev/null || { echo "no ob*.radar in $RDIR" >&2; exit 2; }
rm -rf "$DEST"; mkdir -p "$DEST"; cd "$DEST"
for f in "$SRC"/*; do b=$(basename "$f")
  case $b in
    wrfvar_output*|gts_omb_oma*|cost_fn|grad_fn|jo|statistics|qcstat*|check_max_iv|buddy_check|time.txt|\
    wrfda.out|rsl.*|namelist.output*|be_print.dat|be_rf.dat|files.sha256|woof_*.bin|da_wrfvar.exe|\
    *.radar|*.log|fort.*|unpert_obs*|pert_obs*|rand_obs_error*|filtered_obs*|ob.etkf*|*_detail*|\
    af_d01_*|auxhist*_d01_*|nl_d01_*|tl_d01_*|gradient*_d01_*|analysis_increments) ;;
    *) cp -RP "$f" "$b";;
  esac
done
ln -sf "$S/var/build/da_wrfvar.exe" .
cp "$RDIR"/ob*.radar .
insert() {   # insert GROUP "k=v, k=v,": each key exactly once, replacing the template's own setting
  [ -z "$2" ] && return 0
  case "$2" in */*|*\&*|*\\*) echo "$1 settings must not contain / & or \\" >&2; exit 2;; esac
  grep -q "^&$1 *\$" namelist.input || printf '&%s\n/\n' "$1" >> namelist.input
  local kv k
  for kv in ${2//,/ }; do
    k=${kv%%=*}
    sed -i "/^ *$k *=/Id" namelist.input
    sed -i "s/^&$1 *\$/\&$1\n$kv,/" namelist.input
  done
}
X="use_radarobs=.true.,"
for u in ${USE:-rv}; do X="$X use_radar_$u=.true.,"; done
if [ -n "${ONLY:-}" ]; then
  for t in synop ships metar sound pilot airep geoamv polaramv buoy profiler satem gpspw gpsref qscat bogus; do
    X="$X use_${t}obs=.false.,"
  done
fi
insert wrfvar4 "$X ${WRFVAR4:-}"
insert wrfvar2 "${WRFVAR2:-}"; insert wrfvar5 "${WRFVAR5:-}"; insert wrfvar6 "${WRFVAR6:-}"
insert wrfvar7 "${WRFVAR7:-}"
insert radar_da "${RADAR_DA:-}"
status=0
ulimit -s unlimited   # WRFDA's automatic arrays overrun the default 8 MB stack (as in run_4dvar.sh)
/usr/bin/time -v ./da_wrfvar.exe > wrfda.out 2> time.txt || status=$?
grep -q "WRF-Var completed successfully" rsl.out.0000 wrfda.out 2>/dev/null \
  || { echo "da_wrfvar.exe did not complete (exit $status)" >&2; exit 1; }
[ -z "${DUMP:-}" ] || [ -s woof_iv.bin ] || { echo "DUMP=1 but woof_iv.bin is missing" >&2; exit 1; }
grep -E "jo%radar|Starting cost|Final:" wrfda.out | head -20
sha256sum ob*.radar namelist.input > files.sha256
