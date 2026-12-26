#!/bin/bash
# WRFDA multi-incremental 4D-Var (multi_inc = 1, 2; var/mri4dvar/README.MRI-4DVar)
# on lane L1 of the tutorial's 4D-Var case, the three stages of
# run_mri3d4dvar.csh_pbs's first outer loop with thinning factor 3.  Run on the
# HOST (pb): the input preparation needs netCDF4 (multi_inc_prep.py with $PY and
# PYTHONPATH=$WOOF), the WRFDA steps run in wrf-oracle:u2404 with
# /mnt/NVME2/woof-work mounted on /d.  Into $W/run (host paths):
#
#   NAME-prep   tools: da_thin.exe, da_bdy.exe, da_bilin.exe built from
#               $TREE/var/mri4dvar with $TREE's configure.wrf;
#               fg_hires/fg02_hires: the 12Z and 18Z wrfinputs cropped by one
#               point a side to 88x58 (multi_inc_prep.py's docstring);
#               bdy_hires: da_bdy of the two on the tutorial's wrfbdy
#               (wrfbdy_orig);
#               fg_lores/fg02_lores: da_thin -thin 3 (30x20), bdy_lores: da_bdy;
#               be_lores: the tutorial's be.dat on 29x19;
#               wrfvar_output_hires: da_bilin of stage 2's analysis (stage 3)
#   NAME-s1     stage 1: run_4dvar.sh l1, MULTI_INC=1, the 88x58 grid
#               (dx 60 km, time_step 360): the NL trajectory, the
#               innovations, gts_omb.00N.<type>
#   NAME-s2     stage 2: MULTI_INC=2 on 30x20 (dx 180 km, time_step 900, the
#               driver's 6 dx lowered to divide var4d_bin), be_lores, stage 1's
#               gts_omb: the minimisation, wrfvar_output
#
# STAGE2="lbc ens" (default none) adds stage-2 lanes on the same stage 1:
#   NAME-s2lbc  var4d_lbc = .true., fg02_lores the end of the window
#               (UPDATE_BC: da_update_bc.exe, build_update_bc.sh, a host path)
#   NAME-s2ens  hybrid 4D-Var, ENS (default 10) of the gen_be sample forecasts
#               cropped and thinned like the first guess
# REUSE=1 keeps NAME-prep, NAME-s1 and NAME-s2 and runs only those lanes.
#
# usage: run_multi_inc.sh NAME   (env: TREE, default WRFDAV4.7.1-4dvar-dump, and
#        PLUS_TREE, default WRFPLUSV4.7.1: WRFDAV4.8.1-4dvar-dump and WRFPLUSV4.8.1 for 4.8.1;
#        PY, WOOF: python with netCDF4 and the woof tree for PYTHONPATH)
set -eux
NAME=${1:?usage: run_multi_inc.sh NAME}
case "$NAME" in */*|.*) echo "NAME must be a plain directory name" >&2; exit 2;; esac
HOSTW=/mnt/NVME2/woof-work
W=$HOSTW/scratch/wrfda; D=$W/data; P=$W/run/$NAME-prep
TREE=${TREE:-WRFDAV4.7.1-4dvar-dump}; PLUS_TREE=${PLUS_TREE:-WRFPLUSV4.7.1}
PY=${PY:?set PY to a python with netCDF4}; WOOF=${WOOF:?set WOOF to the woof tree}
HERE=$(cd "$(dirname "$0")" && pwd)
c() { echo "/d${1#$HOSTW}"; }   # host path -> container path
in_box() { docker run --rm -u "$(id -u):$(id -g)" -v $HOSTW:/d -w "$(c "$P")" "${@:1:$#-1}" wrf-oracle:u2404 \
             bash -c "${!#}"; }
CP=$(c "$P"); S=$(c "$HERE")
if [ "${REUSE:-0}" != 1 ]; then
rm -rf "$P" "$W/run/$NAME-s2lbc" "$W/run/$NAME-s2ens"; mkdir -p "$P/tools/var"
cp -r "$W/src/$TREE/var/mri4dvar" "$P/tools/var/"; cp "$W/src/$TREE/configure.wrf" "$P/tools/"
in_box "cd tools/var/mri4dvar && make -j1 da_thin.exe da_bdy.exe da_bilin.exe >make.log 2>&1 && cp da_*.exe ../../.."
PYTHONPATH=$WOOF "$PY" "$HERE/multi_inc_prep.py" crop "$D/rc/2008020512/wrfinput_d01" "$P/fg_hires" 1
PYTHONPATH=$WOOF "$PY" "$HERE/multi_inc_prep.py" crop "$D/rc/2008020518/wrfinput_d01" "$P/fg02_hires" 1
PYTHONPATH=$WOOF "$PY" "$HERE/multi_inc_prep.py" be "$D/be/be.dat" "$P/be_lores" 29 19
cp "$D/rc/2008020512/wrfbdy_d01" "$P/wrfbdy_orig"; B=wrfbdy_orig
in_box "./da_bdy.exe -fg fg_hires -fg02 fg02_hires -bdy $B -o bdy_hires > bdy_hires.log 2>&1
        ./da_thin.exe -i fg_hires -o fg_lores -thin 3 > thin_fg.log 2>&1
        ./da_thin.exe -i fg02_hires -o fg02_lores -thin 3 > thin_fg02.log 2>&1
        ./da_bdy.exe -fg fg_lores -fg02 fg02_lores -bdy $B -o bdy_lores > bdy_lores.log 2>&1
        ls -la bdy_hires fg_lores fg02_lores bdy_lores"
in_box -e FG=$CP/fg_hires -e BDY=$CP/bdy_hires -e MULTI_INC=1 -e "GRID=88 58 60000 360" -e TREE=$TREE -e PLUS_TREE=$PLUS_TREE \
  "bash $S/run_4dvar.sh l1 $NAME-s1"
in_box -e FG=$CP/fg_lores -e BDY=$CP/bdy_lores -e BE=$CP/be_lores -e MULTI_INC=2 \
  -e "GRID=30 20 180000 900" -e OMB_DIR=$(c "$W/run/$NAME-s1") -e TREE=$TREE -e PLUS_TREE=$PLUS_TREE "bash $S/run_4dvar.sh l1 $NAME-s2"
in_box "./da_bilin.exe -fg_lores fg_lores -an_lores $(c "$W/run/$NAME-s2")/wrfvar_output -fg_hires fg_hires \
          -ns 3 -o wrfvar_output_hires > bilin.log 2>&1; ls -la wrfvar_output_hires"
fi
grep -E "minimize_cg" "$W/run/$NAME-s2/wrfda.out" | sed -n '1p;$p'
for lane in ${STAGE2:-}; do
  case "$lane" in
    lbc) more=(-e VAR4D_LBC=1 -e FG02=$CP/fg02_lores -e "UPDATE_BC=$(c "${UPDATE_BC:?STAGE2=lbc needs UPDATE_BC}")");;
    ens) ENS=${ENS:-10}
         rm -rf "$P/fc"; n=0
         for f in $(ls "$W"/genbe/gen_be_fc/*/wrfout_d01_* | sort | head -"$ENS"); do
           t=$P/fc/$(basename "$(dirname "$f")"); mkdir -p "$t"; n=$((n + 1))
           PYTHONPATH=$WOOF "$PY" "$HERE/multi_inc_prep.py" crop "$f" "$P/fc/crop" 1
           in_box "./da_thin.exe -i fc/crop -o $(c "$t")/$(basename "$f") -thin 3 >> thin_fc.log 2>&1"
         done
         rm -f "$P/fc/crop"; [ "$n" = "$ENS" ]
         more=(-e ENS=$ENS -e ENS_FC=$CP/fc);;
    *) echo "STAGE2: lbc or ens, not $lane" >&2; exit 2;;
  esac
  in_box -e FG=$CP/fg_lores -e BDY=$CP/bdy_lores -e BE=$CP/be_lores -e MULTI_INC=2 "${more[@]}" \
    -e "GRID=30 20 180000 900" -e OMB_DIR=$(c "$W/run/$NAME-s1") -e TREE=$TREE -e PLUS_TREE=$PLUS_TREE "bash $S/run_4dvar.sh l1 $NAME-s2$lane"
  grep -E "minimize_cg" "$W/run/$NAME-s2$lane/wrfda.out" | sed -n '1p;$p'
done
