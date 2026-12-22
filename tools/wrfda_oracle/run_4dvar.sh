#!/bin/bash
# WRFDA 4D-Var lanes on the tutorial's 4D-Var case (2008-02-05
# 12-18Z, hourly ob01..ob07.ascii, var4d_bin = 3600 so 7 slots), inside the
# oracle container (docs/dev/WRFDA-4DVAR-PLAN.md, PR 4D.0).  The 4dvar
# build (build_4dvar.sh, default the -dump copy) runs into $W/run/NAME:
#
#   lid  enable_identity: WRFPLUS's TL and AD models are the identity.  The
#        transfers (xatowrftl, wrftltoxa and their adjoints) and the
#        per-slot H' are all that is left, the gate for woof's
#        transfer4d (4D.1) and FourDObsTerm (4D.2).
#   l1   adiabatic: no physics in the nonlinear, TL or AD model
#        (mp/cu/bl/ra/sfclay/surface 0, diff_opt 0) on WRF's default
#        dynamics (damp_opt 3, emdiv 0.01, moist_adv_opt 1), which P3a's
#        window covers since #884-#889, with mp_zero_out 0 (the window has
#        no zero-out; the namelist says 2).  The 4D.4 gate (#883) ran
#        before those: damp_opt 0, emdiv 0 and moist_adv_opt 0 (L1_NARROW=1
#        restores them).
#   l0   the tutorial's namelist as shipped (warm rain, PBL 98, CU 98).
#
# Every lane: hybrid_opt = 0 and use_theta_m = 0 (the testdata are
# V3-style files), var4d_detail_out so the TL perturbations at each slot,
# the adjoint forcings and the gradient at 0h are written to disk (checked
# non-empty), and files.sha256 over every input and output.
#
# MAX_EXT_ITS (default 1) sets max_ext_its, the outer loops (the 4D.4 L1
# gate runs 2), with print_detail_outerloop so every loop but the last
# leaves its analysis (wrfvar_output_NN, da_solve.inc).  The detail files
# are the last loop's (each loop rewrites them); run MAX_EXT_ITS=1 for
# loop 1's.  trajectory_io stays .true. (the trajectory in memory): with
# .false. this build's auxhist6 trajectory files hold only XLAT, XLONG,
# HGT and LANDMASK (WRFDA's Registry puts no state on stream 6), the TL
# reads no base state and the run is wrong (J0 7.03e4 against 6.04e4, a
# zero gradient).
#
# VAR4D_LBC=1 sets var4d_lbc = .true. (the boundary at the window's end in
# the control variable): fg02 is the testdata's 18Z wrfinput (the end-of-window
# first guess WRFDA reads, da_wrfvar_init2.inc:230). WRFDA then stops while
# writing ana02 (da_update_firstguess.inc:136-142 refuses fg02's date, after
# copying fg02 to ana02 and before writing a field: ana02 is fg02 byte for
# byte, and "WRF-Var completed successfully" is never printed; 4.7.1 and
# 4.8.1 alike), so this lane accepts that stop when ana02 is there. Then
# da_update_bc.exe (UPDATE_BC, built by build_update_bc.sh) writes
# wrfbdy_d01_updated with var4d_lbc = .true.: the first record the
# analysis's coupling, its tendency toward ana02's; later records unchanged
# (da_update_bc.f90:554-1000).
# SEVIRI=dir adds the 4D.6.A2 gate's synthetic SEVIRI radiances
# (seviri_setup.sh; TREE then a build with the radiance dump).
#
# Multi-incremental stages (run_multi_inc.sh drives them): FG, FG02 (var4d_lbc)
# and BDY replace the tutorial's 12Z and 18Z wrfinputs and wrfbdy, ENS_FC the
# directory of the hybrid's sample forecasts, GRID="e_we e_sn dx
# time_step" the namelist's grid, MULTI_INC (0, 1 or 2) sets multi_inc and,
# for 2, OMB_DIR is the stage-1 run whose gts_omb.* files are copied in.
# Stage 1 (MULTI_INC=1) stops after the innovations: no analysis, no
# detail files, its gts_omb.* checked instead.
#
# VER (default 4.8.1, the gate of record; 4.7.1 the earlier oracle) picks
# the WRFDA + WRFPLUS pair build_4dvar.sh built with the same VER:
# $W/src/WRFDAV$VER-4dvar-dump (TREE overrides it) and $W/src/WRFPLUSV$VER
# (PLUS_TREE overrides it).
# The tutorial namelist is the pair's own var/test/4dvar/namelist.input.
#
# NL_SET adds or overrides namelist entries after the lane's own, as
# space-separated group.key=value words (a group the namelist lacks is
# appended), e.g. NL_SET="wrfvar1.var4d_lbc=.true. wrfvar4.use_lightningobs=.true."
# The value is written as given (Fortran syntax: quote strings yourself).
#
# ENS=NE (default 0: none) runs hybrid 4D-Var (var4d with ensdim_alpha = NE,
# 4D.6.H4): the ensemble is NE of the WRFDA gen_be sample forecasts
# ($W/genbe/gen_be_fc, the tutorial's domain), the sorted forecasts ENS_FIRST
# (default 1) .. ENS_FIRST+NE-1, as run_4denvar.sh builds a slot's; gen_be_ep2.exe
# writes them to ep/ (ep_format 1).  &wrfvar7 je_factor=JE (default 2.0),
# &wrfvar16 alpha_corr_scale=SCALE (default 200.0), alpha_vertloc_opt=2.
# WRFDA adds the ensemble increment at the window's start before the TL model
# (da_transform_vtoy.inc:45-50) but writes the analysis without it
# (da_solve.inc:1030-1033).
#
# JCDFI_USE=1 sets jcdfi_use = .true. (the weak digital-filter constraint
# Jc joins J and its gradient; the shipped namelist has jcdfi_diag = 1 and
# jcdfi_penalty = 1000, so Jc is reported either way).
#
# Layout under $W (default /d/scratch/wrfda) as run_tutorial.sh.
# usage: run_4dvar.sh lid|l1|l0 NAME
set -eux
LANE=${1:?usage: run_4dvar.sh lid|l1|l0 NAME}
NAME=${2:?usage: run_4dvar.sh lid|l1|l0 NAME}
case "$NAME" in */*|.*) echo "NAME must be a plain directory name" >&2; exit 2;; esac
case "$LANE" in lid|l1|l0) ;; *) echo "LANE must be lid, l1 or l0" >&2; exit 2;; esac
HERE=$(cd "$(dirname "$0")" && pwd)   # before any cd: the helpers sit beside this script
W=${W:-/d/scratch/wrfda}; W=$(cd "$W" && pwd); D=$W/data; R=$W/run/$NAME; export W
VER=${VER:-4.8.1}
case "$VER" in 4.7.1|4.8.1) ;; *) echo "VER must be 4.7.1 or 4.8.1" >&2; exit 2;; esac
S=$W/src/${TREE:-WRFDAV$VER-4dvar-dump}
PLUS=$W/src/${PLUS_TREE:-WRFPLUSV$VER}
export HOME=/tmp
MAX_EXT_ITS=${MAX_EXT_ITS:-1}
L1_NARROW=${L1_NARROW:-0}
VAR4D_LBC=${VAR4D_LBC:-0}
case "$VAR4D_LBC" in 0|1) ;; *) echo "VAR4D_LBC must be 0 or 1" >&2; exit 2;; esac
if [ "$VAR4D_LBC" = 1 ]; then
  UPDATE_BC=${UPDATE_BC:?VAR4D_LBC=1 needs UPDATE_BC, da_update_bc.exe (build_update_bc.sh)}
  [ -x "$UPDATE_BC" ] || { echo "UPDATE_BC=$UPDATE_BC is not an executable" >&2; exit 2; }
  UPDATE_BC=$(cd "$(dirname "$UPDATE_BC")" && pwd)/$(basename "$UPDATE_BC")   # absolute: the run cd-s to $R
fi
JCDFI_USE=${JCDFI_USE:-0}
case "$JCDFI_USE" in 0|1) ;; *) echo "JCDFI_USE must be 0 or 1" >&2; exit 2;; esac
ENS=${ENS:-0}; ENS_FIRST=${ENS_FIRST:-1}; JE=${JE:-2.0}; SCALE=${SCALE:-200.0}
case "$ENS$ENS_FIRST" in *[!0-9]*) echo "ENS and ENS_FIRST must be whole numbers" >&2; exit 2;; esac
[ "$ENS_FIRST" -ge 1 ] || { echo "ENS_FIRST must be >= 1 (forecasts are numbered from 1)" >&2; exit 2; }
case "$JE$SCALE" in *[!0-9.]*) echo "JE and SCALE must be numbers" >&2; exit 2;; esac
export ENS JE SCALE
case "$L1_NARROW" in 0|1) ;; *) echo "L1_NARROW must be 0 or 1" >&2; exit 2;; esac
case "$MAX_EXT_ITS" in [1-9]) ;; *) echo "MAX_EXT_ITS must be 1-9" >&2; exit 2;; esac
MULTI_INC=${MULTI_INC:-0}
case "$MULTI_INC" in 0|1) ;; 2) [ -d "${OMB_DIR:-}" ] || { echo "MULTI_INC=2 needs OMB_DIR" >&2; exit 2; };;
  *) echo "MULTI_INC must be 0, 1 or 2" >&2; exit 2;; esac
export MULTI_INC GRID=${GRID:-}
H="2008-02-05_"
NL=$S/var/test/4dvar/namelist.input
[ -s "$NL" ] || { echo "$NL is missing: the 4D-Var tutorial namelist ships with WRFDA" >&2; exit 2; }
[ -x "$S/var/build/da_wrfvar.exe" ] || { echo "build $S first (build_4dvar.sh)" >&2; exit 2; }
rm -rf "$R"; mkdir -p "$R"; cd "$R"
# WRFPLUS's run tables (the nonlinear model's physics reads them)
for f in "$PLUS"/run/*; do b=$(basename "$f")
  case $b in namelist.input|*.exe|wrfinput_d01|wrfbdy_d01|README*) ;; *) ln -sf "$f" "$b";; esac
done
# WRFPLUS (and so da_wrfvar.exe's nonlinear model) is a real*8 build: its
# radiation reads the _DBL tables under the plain names, as WRFPLUS's run
# directory is set up
for f in "$PLUS"/run/*_DBL; do [ -e "$f" ] && ln -sf "$f" "$(basename "${f%_DBL}")"; done
ln -sf "$S/var/build/da_wrfvar.exe" .
ln -sf "$S/run/LANDUSE.TBL" .
cp "${BE:-$D/be/be.dat}" be.dat
cp "${FG:-$D/rc/2008020512/wrfinput_d01}" fg
# WRFPLUS's nonlinear model (the trajectory run inside da_wrfvar.exe) opens
# wrfinput_d01 by name; the tutorial links it to fg
ln -sf fg wrfinput_d01
cp "${BDY:-$D/rc/2008020512/wrfbdy_d01}" wrfbdy_d01
[ "$VAR4D_LBC" = 1 ] && cp "${FG02:-$D/rc/2008020518/wrfinput_d01}" fg02
[ "$MULTI_INC" = 2 ] && cp "$OMB_DIR"/gts_omb.* .
for n in 1 2 3 4 5 6 7; do h=$((11 + n)); cp "$D/ob/20080205$h/ob0$n.ascii" "ob0$n.ascii"; done
if [ "$ENS" -gt 0 ]; then   # the hybrid's ep/: forecasts ENS_FIRST .. ENS_FIRST+ENS-1 (run_4denvar.sh's ensemble)
  mapfile -t FCS < <(ls "${ENS_FC:-$W/genbe/gen_be_fc}"/*/wrfout_d01_* | sort)
  mkdir -p members ep
  n=0
  for k in $(seq "$ENS_FIRST" $((ENS_FIRST + ENS - 1))); do
    [ "$k" -le "${#FCS[@]}" ] || { echo "only ${#FCS[@]} forecasts for members $ENS_FIRST..$((ENS_FIRST + ENS - 1))" >&2; exit 2; }
    n=$((n + 1)); ln -sf "${FCS[$((k - 1))]}" "members/wrfout.e$(printf %03d $n)"
  done
  ls -l members > members.txt
  (cd ep && "$W/genbe/bin/gen_be_ep2.exe" 2008020512 "$ENS" "$R/members" wrfout > ../gen_be_ep2.log 2>&1)
  rm -f ep/tmp.e*
fi
python3 - "$NL" "$LANE" "$MAX_EXT_ITS" "$L1_NARROW" "$VAR4D_LBC" "$JCDFI_USE" > namelist.input <<'PY'
import os, re, sys
src, lane, ext_its, narrow, lbc, jcdfi = sys.argv[1:4] + [sys.argv[4] == "1", sys.argv[5] == "1", sys.argv[6] == "1"]
H = "2008-02-05_"
want = {
    "wrfvar1": {"var4d": ".true.", "var4d_bin": "3600", "var4d_lbc": ".true." if lbc else ".false.", "write_increments": ".true.",
                "print_detail_outerloop": ".true." if int(ext_its) > 1 else ".false."},
    "wrfvar6": {"max_ext_its": ext_its},
    "wrfvar18": {"analysis_date": f"'{H}12:00:00.0000'"},
    "wrfvar21": {"time_window_min": f"'{H}12:00:00.0000'"},
    "wrfvar22": {"time_window_max": f"'{H}18:00:00.0000'"},
    # input_from_file: the Registry default is .false. and the shipped
    # namelist omits it, so start_em skips the base-state and V3-input
    # set-up (c1f..c4h, pb/phb/alb, the old-data t_2 fix) and the nonlinear
    # model steps from garbage (NaN in sfclayrev, KF out of bounds)
    # io_form_auxhist7/8: the Registry default 0 makes the transfer
    # routines' var4d_detail_out writes (af_d01_*, gradient_d01_*, the TL
    # slot states) no-ops; 2 = netCDF. frames_per_auxhist7/8 = 1: at the
    # Registry default 999999 med_hist_out keeps the first file open and
    # puts every later slot in it, so there is one file, not one per slot.
    # The fields themselves need the dump build (apply_dump_patch.sh puts
    # the a_/g_ fields on streams 7 and 8); WRFPLUS's own
    # gradient_wrfplus_d01_* stays a header, its Registry has no such
    # stream on the a_ fields
    "time_control": {"run_hours": "6", "start_hour": "12", "end_hour": "18", "force_use_old_data": ".true.",
                     "input_from_file": ".true.", "io_form_auxhist7": "2", "io_form_auxhist8": "2",
                     "frames_per_auxhist7": "1", "frames_per_auxhist8": "1"},
    "perturbation": {"trajectory_io": ".true.", "var4d_detail_out": ".true.",
                     "enable_identity": ".true." if lane == "lid" else ".false.",
                     "jcdfi_use": ".true." if jcdfi else ".false.", "jcdfi_diag": "1"},
    "dynamics": {"hybrid_opt": "0", "use_theta_m": "0"},
    # the shipped var/test/4dvar namelist says 1; the testdata files carry
    # HYPSOMETRIC_OPT = 2 (their own namelist.input.4dvar omits it, so the
    # Registry default 2) and da_wrfvar refuses the mismatch
    "domains": {"hypsometric_opt": "2"},
}
if os.environ["ENS"] != "0":
    want["wrfvar7"] = {"je_factor": os.environ["JE"]}
    want["wrfvar16"] = {"ensdim_alpha": os.environ["ENS"], "alpha_corr_scale": os.environ["SCALE"],
                        "alpha_vertloc_opt": "2"}
if os.environ["MULTI_INC"] != "0":
    want["wrfvar1"]["multi_inc"] = os.environ["MULTI_INC"]
if os.environ["GRID"]:
    e_we, e_sn, dx, time_step = os.environ["GRID"].split()
    want["domains"].update(e_we=e_we, e_sn=e_sn, dx=dx, dy=dx, time_step=time_step)
if lane == "l1":
    want["physics"] = {k: "0" for k in ("mp_physics", "cu_physics", "bl_pbl_physics", "ra_lw_physics",
                                        "ra_sw_physics", "sf_sfclay_physics", "sf_surface_physics",
                                        "mp_physics_ad")}
    # WRFPLUS has no cu/bl_pbl _ad keys: its simplified TL/AD PBL and
    # cumulus (98) follow cu_physics / bl_pbl_physics being non-zero
    want["dynamics"]["diff_opt"] = "0"
    # WRF's default dynamics (damp_opt 3, emdiv 0.01, moist_adv_opt 1:
    # P3a's window covers them); mp_zero_out 0 so nothing clips qv (the
    # window has no zero-out).  L1_NARROW=1: the 4D.4 gate's narrowed
    # dynamics (damp_opt 0, emdiv 0, moist_adv_opt 0)
    # (written out, not left to the Registry, so the lane does not depend on
    # what the shipped namelist sets)
    want["dynamics"].update({"damp_opt": "0", "emdiv": "0", "moist_adv_opt": "0"} if narrow else
                            {"damp_opt": "3", "emdiv": "0.01", "moist_adv_opt": "1"})
    want["physics"]["mp_zero_out"] = "0"
import os
for word in os.environ.get("NL_SET", "").split():
    m = re.fullmatch(r"(\w+)\.(\w+)=(.+)", word)
    if not m:
        sys.exit(f"NL_SET: {word!r} is not group.key=value")
    g, k, v = m.group(1).lower(), m.group(2).lower(), m.group(3)
    want.setdefault(g, {})[k] = v
lines = open(src).read().splitlines()
out, group, seen = [], None, set()
for line in lines:
    s = line.strip()
    m = re.match(r"&(\w+)", s)
    if m:
        group = m.group(1).lower()
        out.append(line)
        continue
    if s == "/" and group is not None:
        for k, v in want.get(group, {}).items():
            if (group, k) not in seen:
                out.append(f"{k}={v},")
                seen.add((group, k))
        group = None
        out.append(line)
        continue
    m = re.match(r"\s*(\w+)\s*=", line)
    if group in want and m and m.group(1).lower() in want[group]:
        k = m.group(1).lower()
        out.append(f"{k}={want[group][k]},")
        seen.add((group, k))
        continue
    out.append(line)
missing = [f"&{g} {k}" for g, kv in want.items() for k in kv if (g, k) not in seen]
for g in want:  # a group the tutorial namelist lacks
    if missing and any(m.startswith(f"&{g} ") for m in missing):
        out.append(f"&{g}")
        out += [f"{k}={v}," for k, v in want[g].items() if (g, k) not in seen]
        out.append("/")
print("\n".join(out))
PY
grep -qi "^var4d=.true.," namelist.input && grep -qi "^use_theta_m=0," namelist.input \
  && grep -qi "^var4d_detail_out=.true.," namelist.input \
  || { echo "the 4D-Var settings did not reach namelist.input" >&2; exit 2; }
# SEVIRI=dir: also the synthetic SEVIRI radiances of the 4D.6.A2 gate (seviri_setup.sh)
if [ -n "${SEVIRI:-}" ]; then bash "$HERE/seviri_setup.sh" "$S"; fi
status=0
# WRF's automatic arrays (dolph's DFI weights onward) overrun the default 8 MB stack
ulimit -s unlimited
/usr/bin/time -v ./da_wrfvar.exe > wrfda.out 2> time.txt || status=$?
grep -E "Elapsed|Maximum resident" time.txt
if [ "$VAR4D_LBC" = 1 ] && [ "$status" = 0 ] && [ -s ana02 ] && grep -q "^date info mismatch" wrfda.out; then
  echo "var4d_lbc: da_wrfvar.exe stopped writing ana02 (da_update_firstguess's date check), as WRFDA does"
else
  [ "$status" = 0 ] && grep -q "WRF-Var completed successfully" rsl.out.0000 wrfda.out 2>/dev/null \
    || { echo "da_wrfvar.exe did not complete (exit $status)" >&2; exit 1; }
fi
if [ "$VAR4D_LBC" = 1 ]; then
  [ -s ana02 ] || { echo "var4d_lbc: WRFDA wrote no ana02" >&2; exit 1; }
  cp wrfbdy_d01 wrfbdy_d01_updated
  cat > parame.in <<'NML'
&control_param
 da_file            = 'wrfvar_output'
 da_file_02         = 'ana02'
 wrf_bdy_file       = 'wrfbdy_d01_updated'
 wrf_input          = 'fg'
 domain_id          = 1
 var4d_lbc          = .true.
 update_lateral_bdy = .true.
 update_low_bdy     = .false.
 update_lsm         = .false.
/
NML
  "$UPDATE_BC" > update_bc.out 2>&1 || { echo "da_update_bc.exe failed" >&2; tail update_bc.out >&2; exit 1; }
  grep -q "Update_bc completed successfully" update_bc.out || { echo "da_update_bc.exe did not complete" >&2; exit 1; }
fi
ls -la
shopt -s nullglob
if [ "$MULTI_INC" = 1 ]; then
  omb=(gts_omb.*)
  [ ${#omb[@]} -gt 0 ] || { echo "multi_inc 1 wrote no gts_omb files" >&2; exit 1; }
  sha256sum namelist.input fg wrfbdy_d01 ob0?.ascii gts_omb.* > files.sha256
  exit 0
fi
grep -E "Starting outer|Final cost|Original gradient|Final: |jb_factor, je_factor" wrfda.out | tail -$((12 * MAX_EXT_ITS))
for ((n = 1; n < MAX_EXT_ITS; n++)); do
  [ -s "$(printf wrfvar_output_%02d "$n")" ] || { echo "no analysis for outer loop $n" >&2; exit 1; }
done
# var4d_detail_out, last inner iteration: the TL
# perturbation at each of the 7 slots (auxhist8_d01_*, in G_*), the adjoint
# forcing at each slot (af_d01_*, also in G_*: WRFDA reuses the g_ arrays)
# and the 0h gradient (gradient_d01_*, in A_*).  A header-only file (no
# fields on the stream) is about 23 kB
for g in "auxhist8_d01_* 7" "af_d01_* 7" "gradient_d01_* 1"; do
  read -r pat n <<< "$g"; f=($pat)
  [ ${#f[@]} = "$n" ] || { echo "expected $n $pat files, found ${#f[@]}" >&2; exit 1; }
  for x in "${f[@]}"; do
    [ "$(stat -c %s "$x")" -gt 65536 ] || { echo "$x holds no fields" >&2; exit 1; }
  done
done
# not analysis_increments: da_write_increments writes q/ph/mu_cgrid over
# 1:ix+1, 1:jy+1 and their last row and column are never set, so the file
# differs run to run there (the analysis itself is wrfvar_output)
files=(namelist.input fg wrfbdy_d01 be.dat ob0?.ascii gts_omb.* wrfvar_output wrfvar_output_?? cost_fn grad_fn
       woof_*.bin tl_d01_* af_d01_* gradient_d01_* gradient_wrfplus_d01_*
       auxhist*_d01_* nl_d01_*)
[ "$VAR4D_LBC" = 1 ] && files+=(fg02 ana02 parame.in wrfbdy_d01_updated)
[ "$ENS" -gt 0 ] && files+=(ep/* $(ls be.vertloc.dat 2>/dev/null))
[ -n "${SEVIRI:-}" ] && files+=(seviri0?.bufr scenes.npz $(ls VARBC.* 01_inv_* 2>/dev/null))
sha256sum "${files[@]}" > files.sha256
