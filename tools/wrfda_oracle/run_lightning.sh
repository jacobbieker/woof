#!/bin/bash
# WRFDA lightning data assimilation (use_lightningobs) on an existing WRFDA run, inside the oracle container
# (docs/var.md "Lightning"; tests/test_var_lightning.py).
#
# SRC is a finished run directory of run_tutorial.sh (3D-Var), run_fgat.sh da (FGAT) or run_4dvar.sh (4D-Var).
# Its inputs (first guesses, obNN.ascii, be.dat, namelist.input, the WRFPLUS table links) are copied to
# DEST, the *.lightning files of LDIR are copied in (ob.lightning for 3D-Var; ob01.lightning ..
# obNN.lightning, one per slot, for FGAT and 4D-Var), &wrfvar4 gets
#   use_lightningobs, use_lightning_w, use_lightning_div, use_lightning_qv = .true.
# plus WRFVAR4 (comma-terminated extra lines, e.g. 'min_flashrate=2.0,'), and da_wrfvar.exe of
# $W/src/$TREE runs.  ONLY=1 also switches off every conventional type the tutorial files hold, so
# lightning is the only observation.
#
# The lightning files are synthetic: python tests/_var_lightning_case.py FG OUT [DATE] writes the test case.
# usage: [TREE=WRFV4.8.1] [ONLY=1] [WRFVAR4=...] run_lightning.sh SRC DEST LDIR   (absolute paths)
set -eux
SRC=${1:?usage: run_lightning.sh SRC DEST LDIR}
DEST=${2:?usage: run_lightning.sh SRC DEST LDIR}
LDIR=${3:?usage: run_lightning.sh SRC DEST LDIR}
W=${W:-/d/scratch/wrfda}; S=$W/src/${TREE:-WRFV4.8.1}
[ -x "$S/var/build/da_wrfvar.exe" ] || { echo "no da_wrfvar.exe under $S" >&2; exit 2; }
[ -s "$SRC/namelist.input" ] || { echo "$SRC has no namelist.input" >&2; exit 2; }
SRC=$(realpath -e "$SRC"); LDIR=$(realpath -e "$LDIR"); DEST=$(realpath -m "$DEST")
for d in "$SRC" "$LDIR"; do   # DEST is deleted: it must not be, hold or sit inside an input
  case "$DEST/" in "$d"/*) echo "DEST must not be $d or inside it" >&2; exit 2;; esac
  case "$d/" in "$DEST"/*) echo "DEST must not contain $d" >&2; exit 2;; esac
done
ls "$LDIR"/*.lightning > /dev/null || { echo "no *.lightning in $LDIR" >&2; exit 2; }
rm -rf "$DEST"; mkdir -p "$DEST"; cd "$DEST"
for f in "$SRC"/*; do b=$(basename "$f")
  case $b in
    wrfvar_output*|gts_omb_oma*|cost_fn|grad_fn|jo|statistics|qcstat*|check_max_iv|buddy_check|time.txt|\
    wrfda.out|rsl.*|namelist.output*|be_print.dat|be_rf.dat|files.sha256|woof_*.bin|da_wrfvar.exe|\
    *.lightning|*.log|fort.*|unpert_obs*|pert_obs*|rand_obs_error*|filtered_obs*|ob.etkf*|*_detail*) ;;
    *) cp -RP "$f" "$b";;
  esac
done
ln -sf "$S/var/build/da_wrfvar.exe" .
cp "$LDIR"/*.lightning .
X="use_lightningobs=.true.,\nuse_lightning_w=.true.,\nuse_lightning_div=.true.,\nuse_lightning_qv=.true.,"
if [ -n "${ONLY:-}" ]; then
  for t in synop ships metar sound pilot airep geoamv polaramv buoy profiler satem gpspw gpsref qscat bogus; do
    sed -i "/^ *use_${t}obs *=/Id" namelist.input   # the template's own setting would follow ours and win
    X="$X\nuse_${t}obs=.false.,"
  done
fi
V4=${WRFVAR4:-}; for kv in ${V4//,/ }; do X="$X\n$kv,"; done
case "$X" in */*|*\&*) echo "WRFVAR4 must not contain / or &" >&2; exit 2;; esac
grep -q '^&wrfvar4$' namelist.input || { echo "namelist.input has no &wrfvar4 line" >&2; exit 2; }
for k in use_lightningobs use_lightning_w use_lightning_div use_lightning_qv; do
  grep -q "^ *$k *=" namelist.input && { echo "$k is already in namelist.input" >&2; exit 2; }
done
sed -i "s/^&wrfvar4\$/\&wrfvar4\n$X/" namelist.input
status=0
ulimit -s unlimited   # WRFDA's automatic arrays overrun the default 8 MB stack (as in run_4dvar.sh)
/usr/bin/time -v ./da_wrfvar.exe > wrfda.out 2> time.txt || status=$?
grep -q "WRF-Var completed successfully" rsl.out.0000 wrfda.out 2>/dev/null \
  || { echo "da_wrfvar.exe did not complete (exit $status)" >&2; exit 1; }
grep -E "jo_lightning|Starting cost|Final:" wrfda.out | head -20
sha256sum *.lightning namelist.input > files.sha256
