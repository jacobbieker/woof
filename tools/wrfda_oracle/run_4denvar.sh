#!/bin/bash
# WRFDA 4DEnVar (use_4denvar = .true.) and the FGAT hybrid (use_4denvar =
# .false.) on run_fgat.sh's case (num_fgat_time = 7, 2008-02-05 12-18Z,
# analysis at 15Z), inside the oracle container (docs/dev/WRFDA-4DVAR-PLAN.md
# section 4D.6.A8).  The ensemble is NE of the WRFDA gen_be sample forecasts
# ($W/genbe/gen_be_fc, the tutorial's domain; see run_gen_be.sh), as in
# run_hybrid.sh: not a real ensemble, the same members for WRFDA and woof.
# Slot NN's members are the sorted forecasts NN .. NN+NE-1 (so each slot has
# its own perturbations); gen_be_ep2.exe writes them to epNN/ (ep_format 1).
#
#   MODE=4denvar  (default) use_4denvar = .true.: ep01/ .. ep07/, one per slot
#   MODE=fgat     use_4denvar = .false.: one ensemble, ep/ (slot 4's, the
#                 analysis time's), applied to every slot (WRFDA's FGAT hybrid)
#
# da_wrfvar.exe of TREE (default WRFV4.8.1; WRFV4.7.1-dump adds woof's dumps,
# whose woof_final.bin holds xhat and so the alpha fields), with
#   &wrfvar3  num_fgat_time=7
#   &wrfvar7  je_factor=JE
#   &wrfvar16 ensdim_alpha=NE, alpha_corr_scale=SCALE, alpha_vertloc_opt=2, use_4denvar
# OUTER=1 sets max_ext_its=2 and print_detail_outerloop so that the first
# outer loop's analysis lands in wrfvar_output_01 (da_solve.inc 1103-1106)
# before da_deallocate_y (1108): WRFDA 4.8.1's 4DEnVar aborts there ("free():
# invalid pointer") after the minimisation, before writing wrfvar_output.
# The gate reads outer loop 1 only (the 'minimize_cg    1' lines).
# SEVIRI=dir adds the 4D.6.A2 gate's synthetic SEVIRI radiances
# (seviri_setup.sh; TREE then a build with the radiance dump, e.g.
# WRFDAV4.8.1-4dvar-raddump): radiances with the FGAT hybrid or 4DEnVar
# (4D.6.R-a), VarBC when the directory holds VARBC.in.
# Needs 'run_fgat.sh fc FGAT' first (FGAT, default fgat: the first guesses).
# MEMBERS=DIR takes DIR/slot1/wrfout.e001 .. DIR/slot7/ instead of the sample forecasts; MP, WRFVAR7,
# WRFVAR15, WRFVAR16 and WRFVAR19 as namelist_extra.sh (alpha_hydrometeors: MP=6, a WSM6 FGAT run and members).
# Layout under $W (default /d/scratch/wrfda) as run_tutorial.sh.
# usage: [MEMBERS=DIR] [MP=6] [WRFVAR7=...] [MODE=4denvar|fgat] [OUTER=0|1] [NE=10] [JE=2.0] [SCALE=200.0] [TREE=...] [FGAT=fgat] [SEVIRI=dir] run_4denvar.sh NAME
set -eux
NAME=${1:?usage: run_4denvar.sh NAME}
case "$NAME" in */*|.*) echo "NAME must be a plain directory name" >&2; exit 2;; esac
HERE=$(cd "$(dirname "$0")" && pwd)   # before any cd: the helper scripts sit beside this script
MODE=${MODE:-4denvar}; OUTER=${OUTER:-0}; NE=${NE:-10}; JE=${JE:-2.0}; SCALE=${SCALE:-200.0}; FGAT=${FGAT:-fgat}
case "$MODE" in 4denvar) USE=.true.;; fgat) USE=.false.;; *) echo "MODE must be 4denvar or fgat" >&2; exit 2;; esac
case "$OUTER" in 0) EXT=1;; 1) EXT=2;; *) echo "OUTER must be 0 or 1" >&2; exit 2;; esac
case "$NE$JE$SCALE" in *[!0-9.]*) echo "NE, JE and SCALE must be numbers" >&2; exit 2;; esac
case "$FGAT" in */*|.*) echo "FGAT must be a plain directory name" >&2; exit 2;; esac
W=${W:-/d/scratch/wrfda}; W=$(cd "$W" && pwd); S=$W/src/${TREE:-WRFV4.8.1}; D=$W/data; R=$W/run/$NAME; export W
FC=$W/run/$FGAT/fc
[ -s "$FC/fg.sha256" ] || { echo "run 'run_fgat.sh fc $FGAT' first" >&2; exit 2; }
H="2008-02-05_"
# a relative SEVIRI is the invoking directory's: resolve it before the cd
if [ -n "${SEVIRI:-}" ]; then SEVIRI=$(cd "$SEVIRI" && pwd) || exit 2; export SEVIRI; fi
[ -z "${MEMBERS:-}" ] || MEMBERS=$(cd "$MEMBERS" && pwd)
rm -rf "$R"; mkdir -p "$R"; cd "$R"
[ -n "${MEMBERS:-}" ] || mapfile -t FCS < <(ls "$W"/genbe/gen_be_fc/*/wrfout_d01_* | sort)
ensemble() {  # ensemble FIRST DIR: members FIRST .. FIRST+NE-1 (1-based) -> DIR/ ep files
  local first=$1 dir=$2 n=0 k
  mkdir -p "members_$dir" "$dir"
  if [ -n "${MEMBERS:-}" ]; then   # slot FIRST's own members
    mapfile -t FCS < <(ls "$MEMBERS/slot$first"/wrfout.e* | sort); first=1
  fi
  for k in $(seq "$first" $((first + NE - 1))); do
    [ "$k" -le "${#FCS[@]}" ] || { echo "only ${#FCS[@]} forecasts for slot ensemble $first..$((first + NE - 1))" >&2; exit 1; }
    n=$((n + 1)); ln -sf "${FCS[$((k - 1))]}" "members_$dir/wrfout.e$(printf %03d $n)"
  done
  ls -l "members_$dir" > "members_$dir.txt"
  (cd "$dir" && "$W/genbe/bin/gen_be_ep2.exe" 2008020512 "$NE" "$R/members_$dir" wrfout > "../gen_be_ep2_$dir.log" 2>&1)
  rm -f "$dir"/tmp.e*
}
if [ "$MODE" = 4denvar ]; then
  for n in 1 2 3 4 5 6 7; do ensemble "$n" "ep0$n"; done
else
  ensemble 4 ep
fi
ln -sf "$S/var/build/da_wrfvar.exe" .
ln -sf "$S/run/LANDUSE.TBL" .
cp "${BE:-$D/be/be.dat}" be.dat
for n in 1 2 3 4 5 6 7; do
  h=$((11 + n)); cp "$D/ob/20080205$h/ob0$n.ascii" "ob0$n.ascii"
  if [ "$n" = 1 ]; then cp "$FC/wrfinput_d01" fg01; else cp "$FC/fgat_input_d01_${H}$h:00:00" "fg0$n"; fi
done
cp fg04 fg
NL=$S/var/test/tutorial/namelist.input
for l in "^&wrfvar1\$" "^max_ext_its=1," "^ob_format=2," "^analysis_date=" "^time_window_min=" "^time_window_max=" "^start_hour=12," "^end_hour=12," \
         "^&wrfvar7\$" "^&wrfvar16\$"; do
  grep -q "$l" "$NL" || { echo "$NL has no $l line" >&2; exit 2; }
done
sed "s/^ob_format=2,/ob_format=2,\nnum_fgat_time=7,/" "$NL" \
  | sed "s/^analysis_date=.*/analysis_date=\"${H}15:00:00.0000\",/" \
  | sed "s/^time_window_min=.*/time_window_min=\"${H}12:00:00.0000\",/" \
  | sed "s/^time_window_max=.*/time_window_max=\"${H}18:00:00.0000\",/" \
  | sed "s/^start_hour=12,/start_hour=15,/; s/^end_hour=12,/end_hour=15,/" \
  | sed "s/^start_year=2008,/force_use_old_data=.true.,\nstart_year=2008,/" \
  | sed "s/^&wrfvar7\$/\&wrfvar7\nje_factor=${JE},/" \
  | sed "s/^&wrfvar16\$/\&wrfvar16\nensdim_alpha=${NE},\nalpha_corr_scale=${SCALE},\nalpha_vertloc_opt=2,\nuse_4denvar=${USE},/" \
  | sed "s/^max_ext_its=1,/max_ext_its=${EXT},/" \
  | sed "s/^&wrfvar1\$/\&wrfvar1\nprint_detail_outerloop=.true.,/" \
  | sed "s/^&dynamics\$/\&dynamics\nhybrid_opt=0,\nuse_theta_m=0,/" > namelist.input
for l in "^max_ext_its=${EXT}," "^num_fgat_time=7," "^use_theta_m=0," "^ensdim_alpha=${NE}," "^je_factor=${JE}," "^use_4denvar=${USE},"; do
  grep -q "$l" namelist.input || { echo "$l did not reach namelist.input" >&2; exit 2; }
done
bash "$HERE/namelist_extra.sh" namelist.input
# SEVIRI=dir: also the synthetic SEVIRI radiances of the 4D.6.A2 gate (seviri_setup.sh)
if [ -n "${SEVIRI:-}" ]; then bash "$HERE/seviri_setup.sh" "$S"; fi
status=0
GFORTRAN_UNBUFFERED_ALL=y /usr/bin/time -v ./da_wrfvar.exe > wrfda.out 2> time.txt || status=$?
grep -E "Elapsed|Maximum resident" time.txt
grep -q "WRF-Var completed successfully" rsl.out.0000 wrfda.out 2>/dev/null \
  || { [ "$OUTER" = 1 ] && [ -s wrfvar_output_01 ] && echo "exit $status after wrfvar_output_01 (outer loop 1 kept)"; } \
  || { echo "da_wrfvar.exe did not complete (exit $status)" >&2; exit 1; }
grep -E "jb_factor, je_factor|Applying ensemble|minimize_cg|Final cost" wrfda.out | tail -6
sha256sum fg fg0? ob0?.ascii ep*/* be.vertloc.dat wrfvar_output wrfvar_output_01 woof_*.bin \
  seviri0?.bufr scenes.npz VARBC.* 01_inv_* 2>/dev/null > files.sha256 || true  # the optional files may be absent
