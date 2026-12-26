# `woof var`: 3D-Var analysis (experimental)

`woof var` runs the woof port of WRFDA 4.7.1's regional 3D-Var. It takes
WRFDA's background-error file, OBSPROC's observations and a WRF first guess.
It prints WRFDA's minimiser log and writes the analysis as a
[`wrf-analysis-bundle/1`](analysis-bundle-wrf.md). A forecast starts from
the bundle with `woof run --analysis BUNDLE`.

```
woof var --be be.dat --obs ob.ascii --first-guess wrfinput_d01 --out BUNDLE \
    [--tier auto|reference|oracle|production] [--ntmax 50] [--eps 0.01] [--max-ext-its 1]
```

`woof var` is one of the fork's three variational systems. WOOF-RDA
(`woof rda`, upstream's rapid-update 4D-Var on hex meshes, CUDA and Metal)
and hex var (`woof.hex.var`, below) are the others; they share no analysis
file. RDA's water-vapour and lightning proxies are RDA's own and are not
offered here.

The port lives in `woof.da.var`. Only this command and its tests import it
(`tests/test_var_import_graph.py`), so no forecast path changes. The plan is
[docs/dev/WRFDA-3DVAR-PLAN.md](dev/WRFDA-3DVAR-PLAN.md); provenance is in
`PROVENANCE.md` under "EXPERIMENTAL WRFDA 3D-Var".

## What it runs

1. **`da_transfer_wrftoxb`** (`woof.da.var.analysis.wrftoxb`). The background
   comes from the first guess. WRFDA recomputes the base state (`mub`, `phb`,
   `pb`) from `P00`/`T00`/`TLP`/`TISO`. Roughness comes from `LANDUSE.TBL`
   (woof's packaged copy, or `--landuse-table`).
2. **Observations.** OBSPROC's `ob.ascii` is read within ±`--window-minutes`
   (default 60) of the first guess's time. Innovations and the background
   check follow WRFDA:
   - surface, sounding, aircraft, wind profiler, AMV and scatterometer;
   - GNSS PW and refractivity;
   - SATEM thickness.
3. **Cost and minimiser.** The cost is `J = Jb + Jo` with the cv5 control
   variable transform `U` from `be.dat`. WRFDA's `da_minimise_cg` minimises
   it:
   - `--ntmax` sets the iteration limit, `--eps` the stopping threshold and
     `--max-ext-its` the number of outer loops;
   - `orthonorm_gradient` is on by default; `--no-orthonorm-gradient` turns
     it off;
   - the log lines are WRFDA's (`minimize_cg  1  k  J  |g|  step`).
4. **`da_transfer_xatowrf`.** The increment becomes WRF's
   `U V T QVAPOR MU P PH PSFC`:
   - Guo's tangent-linear pressure;
   - hydrostatic `PH` (`HYPSOMETRIC_OPT` 1 or 2);
   - C-grid winds with WRFDA's boundary extrapolation;
   - `--check-rh 1` for WRFDA's `check_rh = 1`.
5. **The bundle.** The analysis file is the first guess with those eight
   fields replaced (`da_update_firstguess`), written through
   `woof.io.analysis_bundle`.
   - The bundle is `kind = control`, with `recipe_id woof-var-3dvar` and the
     door's settings digested into `recipe_sha256`.
   - Each outer loop's iteration count and final cost go into
     `notes.var`.
   - `--ph balance` lets the bundle writer rebuild `PH` instead of keeping
     WRFDA's.
   - `--iau-window-s` records an IAU window.
   - `--increment PATH` also writes analysis minus first guess (the
     bundle's `increment.nc` form, float64) beside the bundle, for a nested
     cycle that applies it to a tree checkpoint
     (`woof.da.tree_increments`).
   - A first guess from the middle of a forecast keeps the forecast's
     `START_DATE`. As WRFDA's `wrfvar_output` does, the analysis is
     restamped to start at its valid time: `START_DATE`,
     `SIMULATION_START_DATE`, `GMT`, `JULYR` and `JULDAY`. A first guess
     that already starts at its valid time is written byte for byte as
     before.

## Hybrid 3DEnVar (opt-in)

WRFDA's hybrid adds the alpha control variable to the cost. Jb is weighted
by `jb_factor = je/(je-1)` and the ensemble term Je by `je_factor`. The
increment is `U_s v_s + sum_n alpha_n o x'_n`. With an
ensemble, `woof var` runs it (the Python door is
`analyse(..., ensemble=, hybrid=, vertloc=)`):

```
woof var --be be.dat --obs ob.ascii --first-guess fg --out bundle \
    --ensemble-member m01/wrfout --ensemble-member m02/wrfout ... --je-factor 2
```

- **Members.**
  - `--ensemble-member` (repeated) takes the members' history files. Each
    member's record at the first guess's time is used, and a member without
    one is refused. The perturbations are `gen_be_ep2`'s
    (`woof.da.var.hybrid.ep_from_wrf`): `u` and `v` at mass points, `t`
    from theta and pressure, `q` as specific humidity, and `PSFC`, each
    about the members' running mean.
  - `--ep-dir` with `--ensdim-alpha` (and `--ep-format` 1 or 11) instead
    reads WRFDA `ep` files. All the files must be present.
  - Every alpha flag without an ensemble is refused, as is
    `--ensdim-alpha` or `--ep-format` with members.
  - The files hold unscaled `x - mean`. The `1/sqrt(N-1)` comes later, in
    WRFDA's `da_setup_flow_predictors.inc` 43-44 and in
    `Ensemble.from_perturbations`.
  - Hydrometeor perturbations are not used.
- **`--je-factor` is required.** WRFDA's default of 1.0 means a pure
  ensemble `B` (`jb_factor` -999, no static term), so woof asks rather than
  assuming it. 2 weights the two equally.
- **Localisation.**
  - `--alpha-corr-scale` is the horizontal scale in km (default 200).
  - `--alpha-vertloc-opt` selects the vertical localisation:
    - 2 (default): WRFDA's log-p function from `znw` and `ptop`;
    - 1: a `be.vertloc.dat` given with `--be-vertloc`;
    - 0: none.
  - `--max-vert-var-alpha` sets the share of eigenvalues kept (default 99%).
- **The bundle.** The hybrid settings go into `recipe_sha256` and are listed
  under `notes.var.hybrid`. That includes the SHA-256 of the perturbations'
  words and of `be.vertloc.dat`, so changed member or `ep` contents change
  the digest even when the names do not.

Checked against WRFDA 4.7.1 on the tutorial case, with ten members of
WRFDA's gen_be sample forecasts, `je_factor = 2` and `alpha_corr_scale =
200` (`tests/test_var_hybrid_o6.py`, `tests/test_var_hybrid_cli.py`):

- `ep_from_wrf` is `gen_be_ep2`'s files. `u`, `v`, `q` and `ps` match word
  for word; `t` is within 2.8e-13 K, from `**kappa`.
- The 50 iterations follow WRFDA's log to 3.5e-14 relative.
- The analysis increments against WRFDA's `wrfvar_output` have max
  |difference| at most 4.7e-5 of the RMS (PSFC; the other fields at most
  7.2e-6) and correlation of at least 0.9999999996.

### Paired with an LETKF cycle (opt-in, Python API)

`woof.da.var.pairing` is the usual hybrid EnKF-Var pairing. The LETKF's
forecast ensemble gives the hybrid its `x'_n` (`ensemble_from_letkf`: the
LETKF's `(R, nz, ny, nx)` stacks, perturbations about their mean), 3DEnVar
analyses the first guess, the LETKF updates the members, and `recentre` moves
the analysis members' mean to the variational analysis (`gamma` of the way,
default all of it) while keeping the LETKF's perturbations. `hybrid_step`
runs one such step. The pairing works in `u`, `v`, `t`, `q` and `ps`, the
hybrid's own fields. The LETKF takes only 3-D fields, so `ps` is not analysed
by it: its members keep the prior's perturbations about the recentred mean.
Writing the recentred fields back to member files, and the hydrostatic and
column-mass consistency of a recentred member, belong to the cycle
controller that owns those files; `analyse` does that for the mean only.
It is not on the `woof var` door, which takes members' history files
(`--ensemble-member`) and so already analyses with any cycle's forecasts.
Tested on synthetic grids with the real LETKF (`tests/test_var_pairing.py`);
no cycling skill claim (the OSSE half of GV3) is made.

## FGAT (opt-in)

WRFDA's FGAT (`num_fgat_time > 1`, first guess at appropriate time) compares
each observation with the first guess at its time slot, not at the analysis
time. The increment, `H'` and the analysis stay at the analysis time. Only
the innovations change. `woof var` runs it with one observation file and one
first guess per slot (`woof.da.var.fgat`; the Python door is
`analyse(..., fgat=[fg01, ...])` with `obs=[ob01.ascii, ...]`):

```
woof var --be be.dat --first-guess fg --out bundle --window-minutes 180 \
    --fgat-obs ob01.ascii --fgat-first-guess fg01 \
    --fgat-obs ob02.ascii --fgat-first-guess fg02 ...
```

- **Slots.** As in WRFDA, `fg01` is at the window's start and the last
  first guess at its end, evenly spaced between. Each `obNN.ascii` is
  filtered by the whole window, not by its slot (`da_read_obs_ascii`). woof
  refuses a first guess that is not at its slot's time; WRFDA reads `fgNN`
  without checking.
- **Per slot.** Each slot gets its own vertical positions, background check,
  surface correction and GNSS-RO QC, against its own first guess
  (`da_get_innov_vector`). `--first-guess` is the analysis-time background
  that `H'` is linearised about and the analysis is added to.
- **Refused.**
  - `--max-ext-its` above 1: WRFDA 4.7.1 re-reads `fgNN` and `fg` from
    disk in every outer loop, which drops the earlier loops' increments.
  - An analysis-time first guess (`--first-guess`) that is not at one of
    the slot times (WRFDA's `itime_ana`).
  - Mixing `--obs` with `--fgat-obs`.
- **The bundle.** Each slot's file names and SHA-256 go into `recipe_sha256`
  and are listed under `notes.var.fgat`.
- **Radiances** (`--fgat-radiance-scene`, repeatable; the Python door's
  `radiances=`). As WRFDA 4.8.1 does it (`da_get_innov_vector.inc:85-227`,
  unchanged from 4.7.1):
  - each record is binned by its time into the slot whose `time_slots`
    interval holds it (`da_read_obs_bufrseviri.inc:386-394`; seconds
    dropped, half-width first and last slots). A record before the
    window's start or at or after its end is dropped and reported;
  - per slot and sensor: the zenith and domain screens, GSI thinning on
    the slot's own grid (`thinning_grid(inst, ifgat)`), the slot's own
    first guess for the CRTM columns, `H(x_b)` and the K-matrix, and the
    VarBC predictors;
  - over the whole window: one set of VarBC coefficients per sensor
    (cold start, bias and preconditioning over every slot's pixels), and
    the QC;
    scenes of one sensor with different bands are first widened to one
    channel layout (the sorted union; a channel a scene lacks is missing
    there and QC rejects it), as one set of coefficients needs;
  - `H'` is the K-matrix with WRFDA's surface-pressure term
    (`ps_jacobian`) when the operator returns it; FGAT applies every
    slot's to the one increment, 4D-Var each slot's to its own slot
    (`H' M'`).
  `--radiance-scene` (3D-Var's) is refused with FGAT and `--4dvar`.

  Checked against WRFDA 4.8.1 FGAT (the gate of record) and 4.7.1 FGAT
  with a synthetic SEVIRI-like clear-sky scene
  (`tests/test_var_fgat_radiance_wrfda.py`;
  `tools/wrfda_oracle/seviri_scene.py`, `run_fgat.sh` with `SEVIRI=dir`;
  `WOOF_WRFDA481_FGAT_RAD_DIR`, `WOOF_WRFDA481_FGAT_RADBC_DIR`, or the
  `WOOF_WRFDA471_*` pair). WRFDA links CRTM 2.3.0, so `H(x_b)` and the K-matrix are replayed from
  WRFDA's dump; the binning, screens, thinning, columns, QC, VarBC and
  minimisation are woof's. Per slot the pixel counts and order equal
  WRFDA's, and so do the surface types, QC flags and errors; the columns
  agree to 4e-13 relative and the innovations to 6e-14 K. `J0` and the
  final `J` agree to 2e-15 relative with the same 33 log lines, with and
  without VarBC, and the increments to max|d|/rms 8.4e-5. With
  `VarBCSettings(jp_form="wrfda_exact")`, `VARBC.out` agrees to its 3
  decimals, on both versions.
  4D-Var with the scene and VarBC on lane L1 (`run_4dvar.sh l1` with
  `SEVIRI`; `WOOF_WRFDA481_4DVAR_RAD_DIR` or `WOOF_WRFDA471_4DVAR_RAD_DIR`,
  CUDA): against 4.8.1 `J0` agrees to 2.0e-4 and the final `J` to 8.8e-4,
  with the same 36 log lines, and the increments correlate at >= 0.9995;
  against 4.7.1, 2.1e-4 and 6.8e-4, >= 0.99987, with 12,048 values used
  on both sides. These are L1's tolerances, because woof runs its own
  trajectory. With `jcdfi_use` too (penalty 1000; `WOOF_WRFDA481_4DVAR_RAD_JCDFI_DIR`
  or `WOOF_WRFDA471_4DVAR_RAD_JCDFI_DIR`): against 4.8.1 `J0` agrees to
  2.0e-4, the final `J` to 8.6e-4 and `Jc` to 5.1e-3 (99.218 / 99.727),
  with 36 / 36 log lines, increments correlating at >= 0.9995 and
  `VARBC.out` within 9.1e-4; against 4.7.1, 2.1e-4, 6.7e-4, 1.2e-3
  (99.564 / 99.687), >= 0.9998 and 8.8e-4 (4D.6.R-b).
  With two outer loops (`MAX_EXT_ITS=2`; `WOOF_WRFDA481_4DVAR_RAD_X2_DIR` or
  `WOOF_WRFDA471_4DVAR_RAD_X2_DIR`, a build that dumps each loop's
  innovations), VarBC is updated after each loop as `da_varbc_update` does.
  Against 4.8.1 loop 2's `J0` agrees to 1.3e-3 and its final `J` to
  6.1e-4, with 36 / 36 log lines in each loop, increments after each loop
  correlating at >= 0.9994, and `VARBC.out_01` / `VARBC.out` within
  8.4e-4 / 6.4e-4. Against 4.7.1 the figures are 4.8e-4, 1.7e-4, >= 0.9998,
  and 9.3e-4 / 1.0e-3 (4D.6.R-c).

Checked against WRFDA 4.8.1 FGAT, the gate of record, and WRFDA 4.7.1 FGAT
(`tests/test_var_fgat.py`; `tools/wrfda_oracle/run_fgat.sh` with `VER=4.8.1`
or `VER=4.7.1`; `WOOF_WRFDA481_FGAT_DIR` or `WOOF_WRFDA471_FGAT_DIR`). The case
uses the testdata's 4D-Var observations: seven hourly files from 12 to 18Z.
The first guesses come from a WRF forecast of the same release from the 12Z
`wrfinput`, and the analysis is at 15Z. WRFDA's `var/` is the same code in
both releases, but WRF 4.8.1's forecast differs (the held lateral MU
relaxation), so each release has its own pins (`tests/data/wrfda481/` and
`tests/data/wrfda471/`, `fgat`). At 4.8.1 WRFDA uses 69,151 observations,
`J0` 57277.33, and its final `J` is 37598.32 after 31 iterations. At 4.7.1
the numbers are 69,144, 57243.18 and 37587.53 after 31 iterations. Both lanes
pass every check below with the same tolerances.

- **Innovations.** The qc flags equal WRFDA's everywhere. Every innovation
  agrees to 1e-10 relative. The exception is metar `p`, whose O-B is small:
  it is measured at 2.3e-10 and tested to 3e-10. These differences are the
  crmath-against-glibc ulps of O5.
- **Initial cost.** `Jo` at the background is WRFDA's `J_0` to 1e-13.
- **Minimisation.** It takes WRFDA's 31 iterations to its final `J`,
  tested to 1e-12 relative (measured 5e-16).
- **Analysis.** The increments against `wrfvar_output` have max
  |difference| at most 8.4e-5 of the RMS (PSFC; the other fields at most
  1.1e-5) and correlation of at least 0.999999998.

### FGAT with the hybrid, and 4DEnVar (opt-in)

With an ensemble, FGAT runs WRFDA's two ensemble schemes over the window
(every tier; one outer loop, as FGAT):

- **The FGAT hybrid** (`use_4denvar = .false.`): one ensemble
  (`--ensemble-member` read at the analysis time, or `--ep-dir`) for every
  slot. Only the innovations are per slot, as in FGAT without an ensemble.
- **4DEnVar** (`--4denvar`, WRFDA's `use_4denvar`; Python:
  `HybridConfig(use_4denvar=True)` with `ensemble=` one `Ensemble` per slot;
  `woof.da.var.envar4d`). Each slot has its own perturbations and there is
  one alpha control variable for the window. Slot `n` sees
  `xa_static + sum_k alpha_k o x'_k(n)` through `H'` about the analysis
  time's first guess (`da_transform_vtoy.inc` 166-221 and its adjoint).
  There is no tangent-linear model: the ensemble carries the time
  dimension. The analysis is the static increment plus the ensemble
  increment of the analysis time's slot (`da_solve.inc` 1018-1024).

```
woof var --be be.dat --first-guess fg --out bundle --window-minutes 180 --je-factor 2 \
    --fgat-obs ob01.ascii --fgat-first-guess fg01 --fgat-ep-dir ep01 \
    --fgat-obs ob02.ascii --fgat-first-guess fg02 --fgat-ep-dir ep02 ... \
    --4denvar --ensdim-alpha 10
```

- **Per-slot ensembles.** `--fgat-ep-dir` (one per `--fgat-obs`, in slot
  order; WRFDA's `ep01/` .. `epNN/`) with `--ensdim-alpha`. Or
  `--ensemble-member` history files, each slot taking every member's record
  at its first guess's time; a slot with fewer than two such members is
  refused. Every slot needs the same member count.
- **Refused.** `--4denvar` without the FGAT slots, with `--ep-dir`, or with
  `--4dvar`; `--fgat-ep-dir` without `--4denvar` or with a different count
  from the slots.
- **Device tiers.** `--tier oracle` (binary64 on CUDA, Metal's soft
  binary64) and `--tier production` (binary32) run 4DEnVar's slot loop on
  the device: per slot the hybrid's `U` and `U^T` kernels (3DEnVar's
  `HybridDeviceU`, the static part once per `vtoy`) and that slot's
  conventional `H'` and `H'^T` kernels. The analysis's `xa` is taken from
  the solution on the host, as 3D-Var's device tiers do.
  On the WRFDA 4.8.1 case below (`test_var_4denvar_oracle.py`), the
  oracle tier's 50 iterations (every `J`, `|g|` and `cvt`) are the
  reference tier's words on Metal and on CUDA; the production tier ends
  7.7e-9 from WRFDA's final `J` in the same 50 iterations, with increments
  max|d|/rms <= 3.4e-5 and correlation >= 0.99999999983 against WRFDA's.
  On the synthetic slots (`test_var_4denvar.py`) the oracle tier is the
  reference's words under fast and strict numerics, and the production
  tier's words hash to one digest on Metal (strict) and CUDA. The two
  device-tier gates together (reference, oracle and production runs of the
  89x59x40 case, 7 slots, 50 iterations each) take 17 minutes on the M3
  Max; the oracle tier is the slow one.
- **The bundle.** `notes.var.hybrid` lists `use_4denvar`, each slot's
  members (or `ep` directory) and each slot's perturbation SHA-256.
- **Radiances** (`--fgat-radiance-scene`; Python `radiances=`, with VarBC
  or without). They are binned, thinned, simulated and quality-controlled
  per slot as in FGAT ("Radiances" above). The FGAT hybrid applies every
  slot's `H'` to the one increment. 4DEnVar applies each slot's `H'` to
  that slot's increment, the static part plus that slot's ensemble part
  (`da_transform_vtoy.inc` 166-221 sets `iv%instid(:)%info%n1:n2` per
  slot under `use_4denvar`). VarBC's block follows the alpha control
  variables, and `da_varbc_tl` runs once after the slot loop (231).

Checked against WRFDA 4.8.1 on the FGAT case above
(`tests/test_var_4denvar_oracle.py`; `tools/wrfda_oracle/run_4denvar.sh`;
`WOOF_WRFDA_4DENVAR_DIR`, `WOOF_WRFDA_FGATHYB_DIR`). Each slot had ten of
WRFDA's gen_be sample forecasts, `je_factor = 2`, `alpha_corr_scale = 200`
and `alpha_vertloc_opt = 2`:

- **4DEnVar.** All 51 `minimize_cg` lines (50 iterations) follow WRFDA's
  log to 1.9e-13 relative. The control vector, including the alpha fields,
  matches WRFDA's `xhat` to 1.6e-13 of its largest value (the alpha section
  to 1.1e-13), from the 4.7.1 dump build, whose log is 4.8.1's word for
  word. The increments against WRFDA's analysis have max |difference| at
  most 3.1e-5 of the RMS (PSFC; the other fields at most 6.0e-6) and
  correlation of at least 0.99999999983.
- **The FGAT hybrid.** All 51 lines follow WRFDA's log to 2.2e-14
  relative (4.7.1's log is the same words). The increments have max
  |difference| at most 4.6e-5 of the RMS (PSFC; the others at most 6.8e-6)
  and correlation of at least 0.99999999963.
- **A WRFDA bug.** WRFDA 4.8.1 (and 4.7.1) 4DEnVar aborts with `free():
  invalid pointer` in `da_solve`'s deallocations after the last outer loop
  (with `max_ext_its = 1` in `da_deallocate_y`, before `wrfvar_output` is
  on disk). The oracle runs `max_ext_its = 2` with
  `print_detail_outerloop`, which writes the first loop's analysis to
  `wrfvar_output_01`, and the gate reads that loop. The FGAT hybrid does not
  abort. woof has no such abort.
- **With radiances and VarBC** (`tests/test_var_4denvar_radiance_wrfda.py`;
  `run_4denvar.sh` with `SEVIRI=dir` and a radiance-dump build;
  `WOOF_WRFDA481_FGATHYB_RADBC_DIR`, `WOOF_WRFDA481_4DENVAR_RADBC_DIR`, or
  the `WOOF_WRFDA471_*` pair). The scene is FGAT's SEVIRI-like scene with a
  cold `VARBC.in`. `H(x_b)` and the K-matrix are replayed from WRFDA's dump
  (CRTM 2.3.0 against woof's 2.4.1). On both versions both schemes use the
  same radiance values as WRFDA (12,655 at 4.8.1, 12,623 at 4.7.1, with 40
  VarBC controls). `J0` agrees to 5e-16 and the final `J` to at most
  3.1e-14 relative, with the same 51 log lines (worst line 2.8e-13). The
  increments have max |difference| at most 4.7e-5 of the RMS (PSFC) and
  correlation of at least 0.99999999962. `VARBC.out` agrees to its 3
  decimals (`VARBC.out_01` for 4DEnVar).

## 4D-Var (opt-in, experimental)

WRFDA's `var4d`: the increment is at the window's start, and each slot's
observations see it through the tangent-linear model (`H' M'`), with the
adjoint for the gradient. The plan is
[docs/dev/WRFDA-4DVAR-PLAN.md](dev/WRFDA-4DVAR-PLAN.md). Checked against
compiled WRFDA 4.8.1 + WRFPLUS 4.8.1, the gate of record, and 4.7.1 on
lanes L1 and L0 (below), to tolerance.

The Python door is `analyse(..., fgat=[fg01, ...], var4d=Var4D(...),
time_window=(tmin, tmax))` with `woof.da.var.fourd.Var4D`:

- `model`: the TL/AD model. The default is `IdentityModel` (each slot's
  increment is the start's). `woof.da.var.window4d.WindowModel` runs P3a's
  WRFPLUS-style window (`woof.grad.wrfplus`) and is binary64 only: it is
  refused in a Metal process unless `WOOF_VAR4D_METAL=1` is set
  (experimental; "The window on the Metal GPU" below). Otherwise run it on
  the host or CUDA backend (`woof var --4dvar` on Metal does this for you in
  a host-backend child, with or without that switch).
- `var4d_bin`, `time_step`: WRFDA's namelist entries, in whole seconds.
  Refused, as WRFDA refuses them: a zero `time_step`, a bin that does not
  divide the window, and a time step that does not divide the bin. A bin
  shorter than the time step becomes the time step, as in WRFDA. woof also
  refuses a slot count other than `window / var4d_bin + 1`, and a
  `WindowModel` that reads its slots at a spacing other than
  `var4d_bin / time_step`.
- `press`, `ph`: the transfer's word-exact defaults or their corrections
  (`woof.da.var.transfer4d.xa_to_tl`).
- `nl_model`, `base_rtol`: see outer loops below.

**Outer loops** (`max_ext_its > 1`, `woof.da.var.outer4d.outer_loops`)
follow `da_solve`'s var4d branch (WRFDA `da_solve.inc`, the same in 4.7.1 and 4.8.1). In each loop
after the first:

1. `Var4D.nl_model(it, state)` reruns the nonlinear model over the window
   from the previous loop's analysis (WRFDA's `da_nl_model`). It returns a
   `Trajectory`: the run's state at each slot time, and its per-step states.
2. The TL/AD model is relinearised about that run
   (`model.relinearise(trajectory)`; for a `WindowModel`,
   `Window.forward(trajectory=...)`).
3. Every slot's innovations are recomputed against the run.
4. CG runs again.

As in WRFDA:

- `xhat` restarts at zero in every loop.
- `Jb` stays measured from the first guess: `0.5 (cvt + xhat)^T (cvt +
  xhat)`.
- `cvt` accumulates every loop's `xhat`.
- Each loop's increment is added to the previous loop's analysis.
- Each loop logs and reports its own `J`; the last loop's is the result's.
- `U`, the transfer and the analysis are linearised about the run's first
  slot (the previous analysis), because WRFDA's var4d innovations do not
  restore `fg`.

With radiances, as in WRFDA (`da_solve.inc`, `da_get_innov_vector.inc`
200-224):

- VarBC's coefficients are updated after every loop from that loop's
  `xhat` (`da_varbc_update`), and the next loop's bias uses them.
- The preconditioning (`da_varbc_precond`) runs in loop 1 only; the later
  loops keep loop 1's.
- A pixel whose pressure is not monotonic in any loop stays missing in the
  later loops (WRFDA sets its `tb_inv` to `missing_r` and recomputes only
  the others), and the QC rejects it.
- `crtm=` may be a list with one operator per loop.

`base_rtol` checks a `WindowModel`'s base against each rerun's slot states.
Without `nl_model`, `max_ext_its > 1` is refused by name.

Differences from WRFDA (open questions, recorded in the plan):

- In later loops woof recomputes the qc flags from the raw observations.
  WRFDA carries them across loops and resets only `fails_error_max` to 0
  before redoing the max-innovation check (`da_get_innov_vector_sound.inc:47-56`
  and its siblings). On L1 this changes nothing measurable (loop 2's `J0`
  agrees to 5.7e-6), so it is not ported.
- One background-error scaling serves every loop. WRFDA rescales per loop
  (`da_scale_background_errors.inc:19-51`, `var_scaling1..5(it)` and
  `len_scaling1..5(it)`), but their defaults are 1.0 in every loop
  (`Registry/registry.var:307-316`), which reloads loop 1's errors: woof
  refuses nothing here because it takes no scaling options.

**Lateral boundaries** (a `WindowModel` on a specified domain,
`lbc="wrfda"`, the default there). WRFDA perturbs the boundary tables even
with `var4d_lbc = .false.`: `da_transfer_xatowrftl.inc:282` couples the TL
start into the value tables (`da_transfer_wrftl_lbc_t0`), and
`da_transform_vtoy.inc:75` sets each tendency table to `-g_b /
interval_seconds` (`da_transfer_xatowrftl_lbc`, whose end perturbation is
zero without `var4d_lbc`). `window4d.lbc_tl` / `lbc_ad` are that map and
its adjoint. After each loop but the last, `analyse` adds the loop's own
table perturbation to the tables, as `da_transfer_xatowrf.inc:665-727`
does: into the `WindowModel`'s window, and onto the analysis state
(`FirstGuess.lbc_increment`) for an `nl_model` with its own tables.
`lbc="fixed"` keeps the tables unperturbed (not WRFDA's).

**The boundary at the window's end** (`var4d_lbc = .true.`;
`Var4D(lbc=True, lbc_first_guess=fg02)`, `--var4d-lbc`). The control vector
grows a second part as long as `U`'s (`da_setup_cv.inc:84-92`), with its
own background term `Jl = 0.5 |v + xhat_l|^2` (`da_calculate_j.inc:214-220`)
and no `jb_factor`.

- **The end state.** `U` about `fg02` (the first guess at
  `time_window_max`, read once and held for every outer loop;
  `da_wrfvar_init2.inc:230-257`) makes the end increment `x6a`.
  `da_transfer_xatowrftl_lbc` (`fourd.xa_to_tl_lbc`) transfers it with
  `g_ph = 0`. `window4d.lbc_end_tl` couples it about `fg02` into the
  tendency tables: each tendency becomes `(end - start) /
  interval_seconds` (`da_transform_vtoy.inc:54-75`).
- **The adjoint.** `window4d.lbc_end_ad` and `fourd.xa_to_tl_lbc_adj`
  are the adjoints (`da_transform_vtoy_adj.inc:180-200`), so
  `WindowModel.ad` returns the end's gradient as `"end"`.
- **Each loop's table increment** (`da_transfer_xatowrf.inc:665-727`)
  includes the end's share.
- **The end-of-window analysis** (`VarResult.lbc`, WRFDA's `ana02`;
  `Var4D(lbc_end_increment=)`, `--var4d-lbc-end`) is `fg02` plus one of:
  - `"total"` (default, a correction): `U_end` of every loop's end
    control (`cvt`), the end the boundary tables carry after the loops;
  - `"last"`: the last loop's `xhat` only, the `x6a` that
    `da_solve.inc:1137-1150` computes (the same as `"total"` with one
    loop);
  - `"wrfda"`: nothing, which is what WRFDA 4.7.1 and 4.8.1 write. That
    code is identical in both versions. Two things leave `ana02` a
    byte-for-byte copy of `fg02` (measured on L1):
    - `da_solve.inc:1146` puts the start's increment back over that `x6a`
      before `da_transfer_xatoanalysis`;
    - `da_update_firstguess.inc:136-142` then stops on `fg02`'s date,
      which is not `start_date`, after copying `fg02` to `ana02` but before
      writing a field.

    `da_wrfvar.exe` exits 0 without "WRF-Var completed successfully".
    `da_update_bc` then runs the tendency to `fg02`.
- **Files for the forecast.** `write_var4d_lbc(result, first_guess, dir,
  wrfbdy=...)` writes `wrfvar_output`, `ana02` and the updated
  `wrfbdy_d01`. That is WRFDA's `da_update_bc` with `var4d_lbc`:
  - the first record becomes the start analysis's coupling;
  - its tendency runs to `ana02`'s coupling over the interval;
  - every later record, and `W`, stay as they were
    (`analysis_boundary.rebase_first_record(..., end=)`).
- **Refused.**
  - `ana02` not valid at the end of the first boundary interval
    (`da_update_bc` divides by the interval), unless the window runs over
    several (`--var4d-multi-interval` below).
  - `fg02` not at the window's end.
  - A window that is not the boundary's first interval (it must start at
    the interval's start and end at its end): the end's share is divided
    by the interval, and `da_update_bc` writes it as the first record's
    tendency. With `--var4d-multi-interval` it must start at the first
    interval's start and end at a later interval's end.
  - A TL model without `set_lbc_end`. The identity model has no boundary,
    so there the end only adds `Jl`.
  - `lbc` other than `"wrfda"`.
- **Gate.** Against compiled WRFDA 4.7.1 and 4.8.1 with
  `var4d_lbc = .true.` on the L1 lane (CUDA on pb, exact mode,
  `ana02` `"wrfda"`), one and two loops:
  - `J0` within 4.5e-4 and the final `J` within 2.5e-4;
  - the same 37 iterations per loop;
  - the increments correlate to >= 0.99954;
  - the updated `wrfbdy_d01`'s first-record `B` and `BT` increments
    correlate to >= 0.99939;
  - the window's dot product with the end perturbation agrees to 4e-15.

  Details are in docs/dev/WRFDA-4DVAR-PLAN.md, "4D.6.A5".

**The digital-filter constraint `Jc`** (`Var4D(jcdfi=JcDFI(...))`,
`woof.da.var.jcdfi`; WRFDA's `jcdfi_use`). WRFPLUS's TL model accumulates
`jcdfi_x = sum_n c(n) g_x(n)` over every time step of the window, for `x` in
`u_2`, `v_2`, `t_2` and `p` (`frame/module_integrate.F:323`, `:481`). Here
`c = -h` with 1 added at the middle step, and `h` are WRF's digital-filter
weights (`wrftladj/jcdfi.F`, `share/dfi.F:775`). So `jcdfi_x` is the TL
state at the window's middle minus its filtered value. `Jc` is then
`0.5 jcdfi_penalty sum w (u^2 + v^2 + (g/3)^2 t^2 + (1/300)^2 p^2)`, with
`w` the grid box's share of the domain's area times `-dnw(k)`
(`da_calculate_j.inc:123-152`). The AD model adds `c(n)` times the weighted
accumulation at every step (`jcdfi_add_forcing`).

- `JcDFI(use, diag, penalty, nfilter, cutoff_seconds, region)` holds WRFDA's
  `jcdfi_use`, `jcdfi_diag` and `jcdfi_penalty` (default 10, as in WRFDA's
  registry; the 4D-Var tutorial sets 1000), and `&dfi_control`'s
  `dfi_nfilter` (0-7, default 7 Dolph) and `dfi_cutoff_seconds` (default
  3600).
- As in WRFDA, `Jc` is computed only after the first iteration. It joins
  `J` only with `use`; `diag=1` without `use` only reports it.
- `Jc` enters CG's Hessian-vector products, but not the gradient at the
  loop's start or end: `da_calculate_gradj` zeroes its forcing whenever it
  is given the residual (`jcdf_flag`).
- The log gains WRFDA's `   Final value of Jc           = ` line, and
  `CGResult.jc_final` and `JCost.jc` carry the value. `Jc` is not part of
  `Jo`.
- `region="wrfda"` (the default) sums over WRFDA's serial memory
  dimensions, with the halo holding edge copies, as WRFDA does.
  `region="domain"` counts each point once.
- Refused by name: `jcdfi_use` with `jcdfi_diag` other than 1 (WRFDA's
  `init_4dvar` then never sets the coefficients), `dfi_nfilter 8`
  (`rhofil`, which overruns its array in WRF), and a window that is not a
  whole number of time steps.
- On the CLI: `--jcdfi-use`, `--jcdfi-diag`, `--jcdfi-penalty`,
  `--dfi-nfilter` and `--dfi-cutoff-seconds`. `--tl window` accumulates
  `Jc` through the window. With `--tl identity`, every step's state is the
  start's, so `Jc` is about zero, as with WRFDA's `enable_identity`.

Gate: `test_l1_jcdfi_against_wrfda` in `tests/test_var_outer4d.py`
(`WOOF_WRFDA481_4DVAR_L1_JCDFI_DIR` or `WOOF_WRFDA471_4DVAR_L1_JCDFI_DIR` =
`tools/wrfda_oracle/run_4dvar.sh l1`'s run directory with `JCDFI_USE=1` and
`VER=4.8.1` or `4.7.1`; backends as L1). On the two-loop L1 run with
`jcdfi_diag` alone (pb, 2026-12-08), `Jc` is 137.479 / 137.388 (woof /
WRFDA) in loop 1 and 27.330 / 27.166 in loop 2. The dot product of the
window's DFI accumulation with its adjoint agrees to 2.2e-15. Those numbers
are diagnostic only (`Jc` reported, not in `J`). With `jcdfi_use` (`Jc` in
`J`), `Jc` agrees as follows:

- WRFDA 4.7.1: 101.649 / 101.781 in loop 1 and 21.208 / 21.163 in loop 2.
- WRFDA 4.8.1: 101.259 / 101.780 in loop 1.

The final `J` agrees to 1e-3, the iterations match (36 / 36), and the
increments correlate to >= 0.9995. The full table is in
docs/dev/WRFDA-4DVAR-PLAN.md, section 4D.6.A6.

**Hybrid 4D-Var** (`ensdim_alpha > 0` with `var4d`; `analyse(...,
var4d=Var4D(...), ensemble=, hybrid=, vertloc=)`, or `woof var --4dvar`
with `--ensemble-member` or `--ep-dir`). There is one ensemble, at the
window's start (the first guess's time), as WRFDA reads `ep/` once. The
control vector is 3DEnVar's `[v, alpha]` followed by the 4D-Var terms'
blocks (`Jl`, VarBC), WRFDA's `cv_size` order. The start increment is the
hybrid's, `B^(1/2) v + sum_n alpha_n x'_n` (`da_transform_vtoy.inc` 45-50:
`vtox`, `vpatox` and `da_add_xa`), and the TL model carries it as before.
`Je` and `je_factor` are 3DEnVar's (above).

- **The analysis** (`Var4D(hybrid_increment=)`,
  `--var4d-hybrid-increment add|wrfda`). WRFDA's `da_solve.inc` 1030-1033
  rebuilds the final `xa` with `vtox` and `vpatox` but does not call
  `da_add_xa`, so the analysis it writes holds the static increment only:
  the ensemble part the cost was minimised with is dropped. woof's default,
  `"add"` (a correction), writes the hybrid increment the cost measured.
  `"wrfda"` is WRFDA's analysis (exact mode; the parity gates run it). Each
  outer loop starts from the previous loop's analysis, so with `"wrfda"`
  loop 2 relinearises about the static-only analysis, as WRFDA does. The
  boundary tables' perturbation after each loop is the last TL run's, which
  started from the hybrid increment in either mode (WRFDA's
  `da_transfer_xatowrf.inc` 665-727), and the reported O-A fit is the
  minimisation's (the hybrid increment's).
- **`write_increments`** (`Var4D(write_increments=)`; the CLI reads
  `&wrfvar1 write_increments` from `--namelist`, default `.false.` as
  WRFDA's). Read only with `"wrfda"` and more than one outer loop. With it,
  WRFDA's `da_transfer_xatoanalysis` (lines 24-27) runs
  `da_transfer_xatowrftl` on the static-only analysis, which rewrites the
  boundary value tables (`da_transfer_wrftl_lbc_t0`,
  `da_transfer_xatowrftl.inc` 282) before the TL tables are added: loop
  2's boundary values carry the static increment and its tendencies the
  hybrid one. woof reproduces those mixed tables in exact mode with
  `write_increments`; otherwise both come from the hybrid increment. A
  WRFDA quirk (QUIRKS.md): an output switch changes the next loop's
  boundary.
- **Refused by name.**
  - A list of ensembles (one per slot) and `use_4denvar`. 4D-Var reads one
    ensemble at the window's start, and WRFDA reads `use_4denvar` only
    outside `var4d`.
  - The hybrid with `var4d_lbc`. WRFDA's end-of-window `vtox` reads the
    alpha block past `Jl`'s part of the control vector, and no oracle
    covers it.
  - On the CLI: `--4denvar` and `--fgat-ep-dir` with `--4dvar`, and
    `--var4d-hybrid-increment` without an ensemble.
- **Gate.** `test_l1_hybrid_against_wrfda` in `tests/test_var_outer4d.py`
  (`WOOF_WRFDA481_4DVAR_L1HYB_DIR` or `WOOF_WRFDA471_4DVAR_L1HYB_DIR` =
  `tools/wrfda_oracle/run_4dvar.sh l1`'s run directory with `ENS=10` and
  two loops, `NL_SET=wrfvar1.write_increments=.false.`; backends as L1) runs
  `"wrfda"` against WRFDA 4.8.1 and 4.7.1 to the L1 tolerances.
  `test_l1_hybrid_write_increments_against_wrfda`
  (`WOOF_WRFDA481_4DVAR_L1HYBWI_DIR`, the lane with `.true.`, the script's
  default) checks the mixed tables against 4.8.1 (loop-2 final J 2e-3). `test_l1_hybrid_corrected_default_against_wrfda` runs `"add"`
  against 4.8.1: loop 1's minimisation is WRFDA's, and the analysis then
  differs by the ensemble increment. The ten members are WRFDA's gen_be
  sample forecasts (`gen_be_ep2.exe`), with `je_factor = 2`,
  `alpha_corr_scale = 200` km and `alpha_vertloc_opt = 2`.

**On the CLI** (`woof var --4dvar`) the inputs are WRFDA 4D-Var's: the
first guess at the window's start, its lateral boundary file, WRFDA's
`namelist.input` and one observation file per slot:

```
woof var --4dvar --be be.dat --first-guess fg --boundary wrfbdy_d01 \
    --namelist namelist.input --out bundle \
    --fgat-obs ob01.ascii ... --fgat-obs ob07.ascii --var4d-bin 3600 \
    [--max-ext-its 2 --ntmax 50,75] [--wrfvar-output wrfvar_output] [--increment inc.nc]
```

- **The nonlinear model** is woof's own forecast of the window
  (`woof.da.var.nlmodel4d.ForecastModel`, WRFDA's `da_nl_model`). It runs
  the engine `woof run` drives from a real.exe handoff: the first guess as
  `wrfinput_d01`, the boundary file's tables and the namelist's full
  physics, at the namelist's `time_step`. The namelist's `&wrfvar` and
  `&perturbation` groups are ignored. The run is the trajectory and every
  slot's first guess (WRFDA's `nl_d01` states). Its state at each slot time
  replaces the first guess's `U V W PH T MU P QVAPOR`; the other fields stay
  the first guess's. The forecast runs at woof's production precision.
- **The TL and AD** (`--tl window`, the default) are P3a's binary64 window
  with WRFPLUS's simplified physics in place of the namelist's (as
  `da_tl_model.inc` swaps them), linearised about every step of that
  forecast (`Window.forward(trajectory=...)`). The window covers the
  boundary file's first interval; a window running past it is refused, as
  WRFDA refuses it, unless `--var4d-multi-interval` is given (below).
  `--tl identity` is WRFPLUS's `enable_identity`.
- **Outer loops** (`--max-ext-its N`; `--ntmax` takes one count per loop,
  `50,75`) rerun the forecast in each loop after the first. The rerun starts
  from the previous loop's analysis (written as the run's `wrfinput_d01`),
  and its first interval's tables carry every earlier loop's boundary
  increment. The window is relinearised about it, and every slot's
  innovations are recomputed against it. Everything else is as on the
  Python door above.
- **`--trajectory fgat`** (the default when `--fgat-first-guess` is given
  per slot) keeps the old file trajectory: loop 1's slot first guesses are
  those files, for example WRF's own `nl_d01` states. With `--tl window`
  the window is still linearised about woof's forecast. Later loops rerun
  the forecast.
- **`--nl-model window`** makes the window's own binary64 run the
  nonlinear model (WRFPLUS's simplified physics, or none). WRFDA's
  adiabatic lane needs it: woof's forecast refuses `diff_opt = 0`. The
  door imports `diff_opt 0` and `mp_physics 0` (all physics off) as
  `diff_opt 1, km_opt 4` and Kessler, then runs WRF's options (no mixing;
  qc and qr zero), as the L1 harness did.
- **`--scheme KEY=VALUE`** sets the forecast's and window's generation
  selectors (`mu_relax_generation=wrf_471` for the WRF 4.7.1
  lanes).
- **Outputs.** The bundle (`kind = control`) holds the analysis at the
  window's start. `--wrfvar-output PATH` also writes it as a WRF file
  (WRFDA's `wrfvar_output`), and `--increment PATH` writes analysis minus
  first guess for a cycle that inserts it at once. `notes.var.var4d.outer_loops`
  records each loop's iterations, starting and final `J` and gradient.
  The settings, with the boundary file's and namelist's sha256, go into
  `recipe_sha256`.
- **Backends.** The forecast and the window run on the host
  (`WOOF_BACKEND=host`) or CUDA backend. On Metal the door reruns the whole
  command in a host-backend child process (CPU binary64; it prints that it
  does): a process has one backend, and Metal has binary64 in software only.
  The Python API's window runs on the Metal GPU with `WOOF_VAR4D_METAL=1`
  ("The window on the Metal GPU" below). The child is slow (about 150 s per TL or AD sweep of the
  L0 tutorial on an M3 Max). `--tl window` runs in either mode. The
  window ports WRF's strict-order step; in the default (fast) mode the
  forecast's states are re-expressed in its storage (`theta - 300` and
  p'), and on CUDA the L0 simplified physics take the fused kernels
  (`WOOF_WRFPLUS_FUSED_PHYSICS=0` keeps the tape). The receipt's
  `recipe.window` names the mode and the physics route. Fast mode is not
  word-exact: on the L0 4.8.1 lane its starting cost is 57,416 against
  WRFDA's 57,215 (3.5e-3; exact mode 57,248, 6e-4), a tolerance the
  user accepted (2026-12-19). Parity gates run in exact mode
  (`GPUWM_WRF_EXACT=1`), whose words are unchanged.
  `GPUWM_WRF_EXACT=1` with `WOOF_WRF_EXACT_DIAGNOSTICS=0` is refused: it
  keeps no p'.
- **Defaults.** The window runs from `--first-guess`'s time to
  `--time-window-max`, or to the last slot at `--var4d-bin` spacing.
  `--time-step` defaults to the first guess's `DT` and must equal the
  namelist's `time_step`; an adaptive time step is refused, unless
  `--var4d-adaptive-step` is given (below).
- **`--var4d-lbc`** adds the boundary at the window's end (above):
  `--var4d-lbc-first-guess fg02` (at the window's end), `--var4d-lbc-out DIR`
  (must not exist) and `--var4d-lbc-end total|last|wrfda`. `DIR` receives
  `wrfvar_output`, `ana02` and, given `--boundary`, the updated
  `wrfbdy_d01`. Each outer loop's forecast rerun carries the end's share
  of the boundary increment.
- **`--var4d-adaptive-step`** (`ForecastModel(adaptive_step=True)`, off by
  default) takes a namelist with `use_adaptive_time_step = .true.`. This is
  woof's own and has no WRFDA oracle: WRFPLUS's TL and AD models each call
  `adapt_timestep` themselves (`solve_em_tl.F:283`, `solve_em_ad.F:320`),
  the AD on a clock running backwards, so neither repeats the nonlinear
  run's steps. It is checked by dot products, by the TL against the
  forward's differences, and, with equal steps, against the fixed clock.
  - Loop 1's forecast chooses each step from the CFL it measures, as
    `woof run` does, and lands on every slot (`--var4d-bin`).
  - Later loops' forecasts, the TL and the AD repeat those steps, with each
    step's acoustic substep count and Davies weights. The choice of the step
    is not differentiated.
  - It needs `--nl-model forecast`. The digital filter (`--jcdfi-use`,
    `--jcdfi-diag`) is refused: WRF's weights are for equal steps.
- **`--var4d-multi-interval`** (`ForecastModel(multi_interval=True)`, off by
  default) lets the window run over several boundary intervals. This is
  woof's own and has no WRFDA oracle: WRFDA stops there (`init_4dvar`,
  `da_4dvar_io.inc:16-22`: "In 4D-Var assimilation window, lateral boundary
  update is not allowed"). It is checked by dot products, by the TL against
  the forward's differences, and against one interval cut in two.
  - Each TL and AD step runs on the tables of the interval it starts in, as
    WRF reads the next record at that step. Every interval must be a whole
    number of steps.
  - With `var4d_lbc` off, the start's perturbation fills the first interval's
    tables and decays to zero at its end; the later records are not perturbed.
    So the analysis depends on the first record's length: the same boundary
    cut in two gives another analysis, by the edge's perturbation only (on a
    30x20 lane the TL from an interior start agrees to 3e-8).
  - With `--var4d-lbc`, the window must end at an interval's end. The end's
    share goes into the last interval's tendencies, and `da_update_bc`'s rule
    is applied to that record: it keeps its value and its tendency runs to
    `ana02`. The first record is rebased as for any analysis. From Python,
    pass `end_record="any"` to `write_var4d_lbc`.
- **Gate.** tests/test_var_4dvar_cli.py runs the CLI as a child process
  against compiled WRFDA 4.7.1 on pb (docs/dev/WRFDA-4DVAR-PLAN.md,
  "4D.6.A4"). The L1 lane passes at one and two loops, and at one loop
  against WRFDA 4.8.1. On the L0 lane (one loop) the CLI reproduces the
  Python door (`analyse(var4d=...)`, tests/_var4d_l0.py) to every printed
  digit. Each lane runs at its own generation (4.7.1 at `wrf_471`,
  4.8.1 at `wrf_481`). The final J agrees to 5.0e-4 against 4.7.1 and to
  2.8e-3 against 4.8.1; the earlier 2.1e-3 against 4.7.1 was `wrf_481`
  measured against the 4.7.1 oracle. The two-loop L0 lanes (WRFDA
  `max_ext_its 2`) gate loop 2 too (L0_LOOP2_* in the test;
  docs/dev/WRFDA-4DVAR-PLAN.md, "4D.6.A1"). On the host backend the
  full-physics forecast of the L0 case is finite again (#1117).
- **Refused by name.**
  - `--multi-inc 1|2` is ported ("Multi-incremental" below).
  - `--var4d-lbc` without `--var4d-lbc-first-guess` (at the window's end)
    and a new `--var4d-lbc-out`.
  - WRFDA's bin and time-step rules above.
  - A first guess that is not at the window's start (WRFDA's 4D-Var
    analysis is at `time_window_min`).
  - The forecast without `--boundary` and `--namelist`.
  - The device tiers; radiances with `--max-ext-its` above 1.
  - The hybrid with `--var4d-lbc`, `--4denvar` or `--fgat-ep-dir`
    ("Hybrid 4D-Var" above).
  - The 4D-Var flags without `--4dvar`.

Without `--4dvar`, 3D-Var and FGAT are unchanged.

Tests:

- `tests/test_var_outer4d.py`:
  - unit tests of the outer loop with toys and a fake window;
  - an L2-style OSSE on a dry periodic ridge case through P3a's real
    window. There, two outer loops lower the nonlinear cost (215 to 11.71
    to 11.68), and the gradient test passes in each loop. The dot test
    agrees to 5e-14, and TL against finite differences agrees to 1e-6.
- `tests/test_var_4dvar_cli.py`: the CLI.
- The L1 gate, `test_l1_two_outer_loops_against_wrfda`
  (`WOOF_WRFDA481_4DVAR_L1_DIR` or `WOOF_WRFDA471_4DVAR_L1_DIR` =
  `tools/wrfda_oracle/run_4dvar.sh l1`'s run
  directory (`VER=4.8.1` or `4.7.1`), `MAX_EXT_ITS` 1 or 2; `WOOF_TEST_VAR4D_BACKEND` `cuda` or `host`;
  `tests/_var4d_l1.py`). L1 is the tutorial case (2008-02-05 12-18Z, 7
  slots) with no physics and `diff_opt 0`, on WRF's default dynamics
  (`damp_opt 3`, `emdiv 0.01`, `moist_adv_opt 1`), which P3a's window
  covers. `mp_zero_out` stays 0, because the window has no zero-out.
  `L1_NARROW=1` gives the 4D.4 lane, with those three options at 0. P3a's window is both
  woof's nonlinear and TL/AD model, because WRFPLUS's trajectory cannot be
  read out of this WRFDA build (`trajectory_io = .false.` is broken). So
  the two sides run two models from one start, and agreement is a
  tolerance, not word for word. Two loops on pb against WRFDA 4.8.1 +
  WRFPLUS 4.8.1 at `wrf_481` (2026-12-08), the gate of record:

  | | loop 1 | loop 2 |
  |---|---|---|
  | `J0` (woof / WRFDA) | 60449.86 / 60436.54 (2.2e-4) | 43956.49 / 43995.66 (8.9e-4) |
  | `|grad J0|` | 2005.96 / 2003.54 (1.2e-3) | 1179.10 / 1187.60 (7.2e-3) |
  | final `J` | 35715.10 / 35679.43 (1.0e-3) | 39084.20 / 39095.28 (2.8e-4) |
  | iterations | 35 / 35 | 35 / 35 |
  | increment correlation (U V T QVAPOR MU PH) | >= 0.99949 | >= 0.99964 |

  woof's side depends only on the inputs and the generation, so it is the
  same run against either oracle. Against WRFDA 4.7.1 at `wrf_481`, loop 1
  is 5.7e-4 / 2.1e-3 / 1.0e-3 off and loop 2 is 3.8e-4 / 6.0e-3 / 1.4e-4 off
  (J0 / |grad J0| / final J). At `wrf_471` against 4.7.1 (2026-11-28):

  | | loop 1 | loop 2 |
  |---|---|---|
  | `J0` (woof / WRFDA) | 60429.27 / 60415.39 (2.3e-4) | 43963.57 / 43973.14 (2.2e-4) |
  | `|grad J0|` | 2003.17 / 2001.77 (7.0e-4) | 1181.13 / 1186.21 (4.3e-3) |
  | final `J` | 35705.87 / 35678.27 (7.7e-4) | 39084.57 / 39078.59 (1.5e-4) |
  | iterations | 35 / 35 | 35 / 35 |
  | increment correlation (U V T QVAPOR MU PH) | >= 0.99986 | >= 0.99983 |
  | increment rms ratio | within 0.16% | within 0.22% |

  The narrowed lane (2026-11-27) agrees more closely in loop 2, because
  loop 1 lands closer to WRFDA. There, loop 1's `J0` and final `J` are
  4.2e-4 and 1.1e-3 off, and loop 2's are 5.7e-6 and 6.8e-6 off.
  Without the boundary-table perturbation (`lbc="fixed"`), loop 1's final
  `J` is 2.3% off and the increments correlate to only 0.91-0.97.
  The window's dot product with the tables agrees to 3e-16. The lane
  needs two importer workarounds, which live in the test only
  (`tests/_var4d_l1_case.py`): `diff_opt 0` and a qv-only state at
  `mp_physics 0`.
- The L0 gate, `test_l0_tutorial_against_wrfda`
  (`WOOF_WRFDA481_4DVAR_L0_DIR` or `WOOF_WRFDA471_4DVAR_L0_DIR` =
  `tools/wrfda_oracle/run_4dvar.sh l0`'s run
  directory; backends as L1; `tests/_var4d_l0.py`). L0 is the tutorial as shipped:
  - the nonlinear model runs full physics (WSM3, Kain-Fritsch, YSU, the
    MM5 surface layer, thermal diffusion, RRTM and Dudhia, and
    `mp_zero_out 2`), with `diff_opt 1` / `km_opt 4`;
  - the TL and AD run WRFPLUS's simplified physics, as WRFDA swaps them in
    (`Window(physics="wrfplus")`: the modified Kessler, the surface drag
    and DUCU);
  - one outer loop.

  The window linearises about woof's own full-physics forecast of the
  lane, taken every step (`Window.forward(trajectory=...)`). The slots are
  that forecast, so the innovations are woof's physics against WRF's, and
  agreement is a tolerance. Against WRFDA 4.8.1 + WRFPLUS 4.8.1 at
  `wrf_481` (2026-12-08), the gate of record:

  | | woof / WRFDA (relative) |
  |---|---|
  | `J0` | 57470.44 / 57214.72 (4.5e-3) |
  | `|grad J0|` | 1765.69 / 1646.63 (7.2e-2) |
  | final `J` | 35947.80 / 35848.65 (2.8e-3) |
  | iterations | 40 / 34 |
  | increment correlation | U 0.9973, V 0.9975, T 0.9946, MU 0.9931, PH 0.9924, QVAPOR 0.943 |
  | increment rms ratio | within 2.6% |

  The increments agree as closely as at 4.7.1. The final `J` is looser
  because it carries the larger `J0` gap between woof's full-physics slots
  and WRF 4.8.1's. At `wrf_471` against 4.7.1 (2026-11-28):

  | | woof / WRFDA (relative) |
  |---|---|
  | `J0` | 57455.85 / 57252.46 (3.6e-3) |
  | `|grad J0|` | 1768.71 / 1693.06 (4.5e-2) |
  | final `J` | 35887.37 / 35871.25 (4.5e-4) |
  | iterations | 40 / 35 |
  | increment correlation | U 0.9970, V 0.9974, T 0.9945, MU 0.9928, PH 0.9921, QVAPOR 0.941 |
  | increment rms ratio | within 2.6% |

  The window's dot product with the boundary tables agrees to 1.2e-15. The
  gap is larger than L1's because the trajectories differ. WRF's
  full-physics states cannot be read out of this build, so woof's forecast
  stands in for them. QVAPOR's increment follows the moist physics most
  closely, and it is the field that agrees least.
- **About a convective forecast** (4D.6.A1). `Window(physics="wrfplus")`
  also linearises about a forecast run with:
  - an ice microphysics scheme. The window carries every moist species of
    the scheme (WRFPLUS's `g_moist` package for that `mp_physics`: qv, qc,
    qr, qi, qs and qg under Thompson). The ice enters `calc_cq`'s sum,
    `phy_prep`'s `qtot` and the zero-outs; the modified Kessler reads and
    writes qv, qc and qr only, as WRFPLUS's does.
  - any PBL scheme (MYNN included) and no cumulus, swapped to WRFPLUS's
    surface drag;
  - `diff_opt 2` / `km_opt 4` on a moist state. Each species gets its
    horizontal row. There are no vertical rows under a PBL scheme, because
    WRFPLUS's TL runs `vertical_diffusion_2` only at `bl_pbl_physics 0`.
  - `diff_6th_opt 1` and `2`, with `diff_6th_slopeopt`, on a specified
    domain (also without physics). The rows are WRF 4.8.1's
    `sixth_order_diffusion` and its tangent, with hybrid `c1`/`c2`, map
    factors and the slope damping. WRFPLUS's own `G_`/`A_SIXTH_ORDER_DIFFUSION`
    drops all three; it is selectable with `WOOF_WRFPLUS_SIXTH_FORM=wrfplus`.
    Both forms match their Fortran routines (4.8.1, the same words as
    4.7.1) to 1e-13 (`tests/test_grad_wrfplus_sixth.py`).
  - `zadvect_implicit 1`. WRFPLUS's TL has no IEVA, so the window's
    vertical advection is the explicit one, and its `w_damp` measures the
    excess from `w_beta`, as `G_W_DAMP` does.

  `tests/test_var_window_fullphys.py` (`tests/_var4d_fullphys.py`) is the
  gate: the tutorial case's files with a convective namelist (Thompson,
  MYNN, no cumulus, `diff_opt 2`, `diff_6th_opt 2`, `zadvect_implicit`),
  woof's forecast as the trajectory, and a two-loop OSSE on theta. On pb
  CUDA the window's dot product holds to 6.5e-15, the two loops take the
  nonlinear J from 39.41 to 2.870 and 2.861, and the TL matches finite
  differences of the window's own step to 3.4e-6. Against finite
  differences of the full-physics forecast the TL's error, relative to
  the forecast's response, is 0.30 after 3 steps and 0.72 after 6: that is WRFPLUS's simplified physics
  (docs/dev/WRFDA-4DVAR-PLAN.md, 4D.6.A1).

## Lightning (opt-in, experimental)

WRFDA's lightning data assimilation (`use_lightningobs`; `var/da/da_lightning`, by Z. Chen, J. Sun and
X. Qie, Chen et al. 2020), ported from WRFDA 4.8.1 (its lightning code and `da_max_error_qc` are 4.7.1's
unchanged) in `woof.da.var.lightning_wrfda`. A flash rate at a point becomes three pseudo-observation
profiles on the model levels:

- vertical velocity `w(k) = wmax coff(k)`, with `wmax` 5, 8, 12 or 15 m/s for flash rates up to
  `min_flashrate` + 10, + 20, + 30 and above, error `max(1, 0.2 |w|)`;
- divergence `-wmax (coff(k) - coff(k-1)) / (height(k) - height(k-1))`, error `max(1e-4, 0.2 |div|)`;
- water vapour `(2 rh_indicator + lightning_min_rh) %` of the background's saturation `qs`, between the
  lifting condensation level and 15 km, for flash rates of 10 and above and `rh_indicator > -1`, error
  `max(0.001, 0.2 qv)`.

`w` and `div` start at level 2, and `Jo` and its gradient sum levels 2 and up. `height` and `coff` (the
normalised updraft profile) are the observation file's, one row per model level. The innovation
interpolates `xb%w` bilinearly, takes the divergence from `da_div_profile`'s 2x2 stencil and floors the
`qv` innovation at zero; the max-innovation check (`max_error_lda_w`, `_div`, `_qv`, default 5) sets
`fails_error_max`. `H'` is WRFDA's: `w` is `xa%w` at the report's south-west point, `div`
the same stencil on `xa`, and `qv` adds `17.67 * 243.5 / (t_b + 243.5)^2 q_b t'`. That Magnus factor is written
for degrees Celsius, but WRFDA evaluates it on kelvin, which makes it 4 to 5 times too small. woof converts `t_b` to
Celsius by default and keeps WRFDA's words in exact mode (`GPUWM_WRF_EXACT=1`). On the synthetic case (12 flash
reports) with the conventional data the correction changes the 3D-Var analysis by at most 0.15 K, 0.11 g/kg and 0.05 m/s
(RMS 0.006 K, 0.002 g/kg and 0.005 m/s, about 1 % of the increments' RMS), FGAT's by 0.17 K, 0.16 g/kg and 0.04 m/s. With lightning
as the only observation it matters more: at most 0.22 K, 0.06 g/kg and 0.18 m/s, against increments of at most 0.13 K, 5 g/kg and
0.27 m/s. In 3D-Var and FGAT `xa%w` is zero (no
`cloud_cv_options`, no radar), so the `w` pseudo-observations only add a constant to `Jo`. In 4D-Var each
slot's `xa%w` is the TL model's `w`, and they act. In 4DEnVar (`--4denvar`) slot `n`'s lightning sees slot
`n`'s increment (the static part plus slot `n`'s ensemble part), after that slot's conventional types, as
WRFDA's 4DEnVar `da_transform_vtoy` takes every type's slot reports (`iv%info(:)%n1:n2`, lines 205-209);
`xa%w` is zero, as in FGAT.

```
woof var --be be.dat --obs ob.ascii --first-guess fg --out bundle --lightning-obs ob.lightning
woof var ... --fgat-obs ob01.ascii --fgat-first-guess fg01 --fgat-lightning-obs ob01.lightning ...   # FGAT, --4dvar, --4denvar
    [--lightning-use w,div,qv] [--min-flashrate 2] [--lightning-min-rh 85]
```

- **The file.** WRFDA's own format (`ob.lightning`; `obNN.lightning` per FGAT/4D-Var slot, an empty slot
  being `TOTAL = 0`). `woof var-lightning-obs --flashes 'LI-2-LFL/*.nc' --first-guess fg --start ...
  --end ... [--slots N] --out DIR` writes it from a flash list (MTG LI or a `time,lat,lon` CSV, as
  [`woof obs lightning`](lightning-da.md) reads): one report per lit mass cell at the cell's centre, the
  flash rate in the unit of the flashes' product by default (`--unit-product from-flashes`: 9 km2 per 600 s
  for MTG LI and GLM; WRFDA does not fix the unit its `min_flashrate` bins compare with).
  `--unit-product wrfda` uses WRFDA's convention, 81 km2 per 1800 s, and `--reference-area-km2` with `--reference-seconds` override; a CSV
  table is named with `--flash-product`, and a product with no unit is refused, slot `n` taking the flashes within half a slot interval of its time,
  and a level table of the first guess's mean level heights with a half-sine `w` profile from
  `--w-base` to `--w-top`. Python: `lightning_wrfda.lightning_slots`, `flashes_to_reports`,
  `write_ob_lightning`.
- **Reading.** As WRFDA, every report in the domain is read (no time window), against the analysis-time
  first guess (`zlcl`, `qs`), also in FGAT and 4D-Var; each slot's innovations use its own first guess.
- **Refused.** A report whose divergence stencil leaves the domain (within two points of the east or north
  edge, where WRFDA reads its halo), a file with more levels than the model, one lightning file for FGAT
  or one per slot for 3D-Var, and a slot count other than the observation files'.
- **Differences from WRFDA.** WRFDA 4.8.1 (and 4.7.1) cannot read lightning with `num_fgat_time > 1`: it
  writes `'ob', n, '.lightning'` into a 10-character name and stops ("End of record",
  `da_setup_obs_structures_lightning.inc:33`). Past that, its scan stores each file's own count as
  `plocal(n)` and `da_read_obs_lightning` restarts at 0 for each file, so a later slot overwrites an
  earlier one. woof keeps every slot's reports (cumulative `plocal`, as WRFDA's other types);
  `tools/wrfda_oracle/apply_lightning_patch.sh` fixes the three in an oracle copy, and the 3D-Var run is
  unchanged by it. A variable switched off (`--lightning-use`) is `missing_data` in woof and `qc = 0`,
  `inv = 0` in WRFDA; `Jo` and the analysis are the same. `proc_domain` is never set by WRFDA's reader; in
  the 4.8.1 build every report counts, as in woof.
- **The bundle.** The files' names and SHA-256 and the options go into `recipe_sha256`; `notes.var.lightning`
  has the report count and per variable the pseudo-observations used and failing the check.

This is a separate method from the lightning nudging and the GSI lightning-to-reflectivity proxy of
[docs/lightning-da.md](lightning-da.md), which feed the forecast or an LETKF, not `woof var`.

Checked against compiled WRFDA 4.8.1 (`tests/test_var_lightning.py`, `WOOF_WRFDA481_LIGHTNING_DIR`;
`tools/wrfda_oracle/run_lightning.sh`) with a synthetic case (`tests/_var_lightning_case.py`: twelve
reports at fixed grid fractions, every `wmax` bin, one below `min_flashrate`, `rh_indicator` -1 to 7):

| run | `J0` | final `J` (iterations) | woof vs WRFDA |
|---|---|---|---|
| tutorial 3D-Var + lightning | 33964.608 | 25877.143 (29) | `J0` and ‖g0‖ equal to the printed 16 digits; final `J` 4e-16, ‖g‖ 2e-14 |
| lightning only | 4254.150 | 4196.260 (3) | `J0`, ‖g0‖, final `J` equal; ‖g‖ 1.4e-14 |
| FGAT, all reports in slot 7 | 60192.141 | 40505.945 (31) | 5e-16; ‖g‖ 9e-15 |
| FGAT, reports in slots 1, 4, 7 | 60480.938 | 40794.227 (31) | 5e-16; ‖g‖ 2.6e-14 |
| 4D-Var L1 (adiabatic tutorial, one loop) + lightning in slots 1, 4, 7, WRFDA 4.8.1 4D-Var patched | 63230.888 | 38447.748 (35) | `J0` 4.1e-4, ‖g0‖ 1.2e-3, final `J` 1.3e-3, same iterations: the L1 lane's 4.8.1 tolerances (`test_l1_4dvar_with_lightning_against_wrfda`, CUDA) |
| 4DEnVar (the 4DEnVar case below, ten members per slot) + lightning in slots 1, 4, 7, WRFDA 4.8.1 patched | 60480.938 | 33186.355 (50) | all 51 `minimize_cg` lines 1.2e-13; increments max\|d\|/rms <= 3.1e-5 (PSFC), corr >= 0.99999999984 (`test_var_4denvar_oracle.py`, `WOOF_WRFDA_4DENVAR_LIGHTNING_DIR`) |

(All on patched 4.8.1 builds. The 4D-Var row was first gated on the patched 4.7.1 4D-Var build, whose
lightning code is 4.8.1's: `J0` 63209.740, final `J` 38446.604, WRFDA's lightning `Jo` at the end `w`
1088.3, `div` 1577.2, `qv` 77.8.) Every qc flag is WRFDA's, and every `O-B` and error agrees with
`gts_omb_oma_01` to its seven printed decimals. The increments against `wrfvar_output`: max |difference|
at most 1.3e-4 of the RMS (PSFC) with the conventional observations, correlation at least 0.999999997;
lightning alone moves PSFC by 0.4 Pa RMS, at the file's binary32 spacing. `H'` and its adjoint pass the
dot-product test with and without `w`, and through `FourDObsTerm` with a TL model that makes `w`.

## Radar (opt-in, experimental)

WRFDA's radar assimilation (`use_radarobs`; `var/da/da_radar`, the same code in 4.8.1 and 4.7.1), ported from
WRFDA 4.8.1 in `woof.da.var.radar_wrfda`: Doppler radial velocity (`use_radar_rv`) and rain, snow and graupel
retrieved from reflectivity (`use_radar_rhv`, `radar_rhv_opt = 1`), and humidity (`use_radar_rqv`), for 3D-Var,
FGAT, the hybrid 3DEnVar and 4DEnVar.

```
woof var --be be.dat --obs ob.ascii --first-guess fg --out bundle --radar-obs ob.radar [--radar-max-error-rv 5]
woof var ... --fgat-obs ob01.ascii --fgat-first-guess fg01 --fgat-radar-obs ob01.radar ...   # one per slot
    [--radar-use rv,rhv --cloud-cv-options 3] [--radar-null-echo] [--radar-rhv-errors 0.15,0.15,0.15]
    [--radar-use rqv] [--radar-cloud-base surface|level1] [--radar-saturated-dbz 25] [--radar-rqv-heights LO,HI]
```

- **The file.** WRFDA's `ob.radar` (`obNN.radar` per slot): radars with their positions, each with
  super-observation columns of height, radial velocity and reflectivity (value, QC flag, error). An error of
  0 or missing is read as 1.0, as in WRFDA. Reports outside `[time_window_min, time_window_max)` or the
  domain are dropped. Nothing is thinned. Python: `radar_wrfda.read_ob_radar`, `write_ob_radar`.
- **The operator.** `Vr = (u x + v y + (w - vt) z) / r` with `x`, `y` the grid distance from the radar times
  `ds`, `z` the height above the antenna, and the rain's fall speed
  `vt = 5.4 (ps/p)^0.4 qr^0.125 rho^0.125` (`qr` in g/kg, none up to 0.01; Sun and Crook 1997). The
  background needs `QRAIN` (a WSM3 file's rain below freezing counts as snow, as WRFDA has it); a file
  without it has no fall speed. A level outside the model column is not used, a value of -999.99
  marks no echo, and one more than `max_error_rv` errors from the first guess gets `fails_error_max`. With several outer loops
  (`--max-ext-its`) woof's 3D-Var keeps the first loop's innovations and checks, as for its other observations.
- **Retrieved hydrometeors** (`--radar-use rhv`). Each reflectivity (at most 65 dBZ) becomes mixing ratios with
  `Z = c (rho q)^1.75`, `c` 3.63e9 for rain, 4.26e11 wet snow, 9.80e8 dry snow, 4.33e10 graupel (Gao and Stensrud
  2012). The first guess's temperature shares `Z` out: all rain from 5 C up, none below -5 C, linear between; the
  rest goes to snow (wet from 0 C up) and graupel in proportion to `c`. Their errors come from the
  reflectivity's, held between 0.5 and 1 g/kg, or from `--radar-rhv-errors`. No max-error check applies.
  They observe the hydrometeor control variables directly, so `--cloud-cv-options` 2 or 3 is needed (without
  it WRFDA reads them and changes nothing; woof refuses).
- **Retrieved humidity** (`--radar-use rqv`). An echo of 25 dBZ or more (`--radar-saturated-dbz`) above the cloud base
  means cloud: it observes the first guess's saturation humidity, 85 % of it below 40 dBZ and 95 % below 50 dBZ,
  with an error of 20 % (at least 1 g/kg), and only where the first guess is drier. The cloud base is
  `125 (T - Td)` m above the ground from the first guess's 2 m fields, at least 500 m, and at most 3000 m above sea level
  (`cloudbase_calc_opt = 1`), or from its lowest level, at least the domain's mean, above the antenna (`level1`,
  option 2). `H'` is `q' + q dln(qs)/dT T'` about the analysis-time first guess. With `--radar-null-echo` an echo-free
  level above the cloud base where the first guess has 20 dBZ or more observes 95 % over water and 85 % over
  ice, only where the first guess is moister. The thresholds and percentages are `RadarOptions`' in Python.
- **Echo-free levels** (-999.99 dBZ). With `--radar-null-echo` (`radar_non_precip_opt = 1`) they count as -15 dBZ
  where the first guess has more than that, which removes rain the radar does not see. Without it they are not used.
- **The increment.** `H'` sees `u` and `v`. With `--cloud-cv-options` 2 or 3 it also sees the rain increment through
  `vt`. WRFDA's 3D-Var gives `w` an increment for radar only with `cloud_cv_options = 1`, which is not ported. `p`, `ps`
  and `rho` in `vt` are not perturbed, as in WRFDA. In FGAT each slot's `H'` is about its own first guess.
- **Ensembles.** The hybrid 3DEnVar and 4DEnVar take radar as they take other observations; in 4DEnVar a slot's radar
  sees that slot's increment. With `--alpha-hydrometeors` the retrieved hydrometeors and the rain in `Vr` also draw on
  the members' hydrometeors.
- **Refused.** `--4dvar` and `--multi-inc` with radar, one file for FGAT or one per
  slot for 3D-Var, and a slot count other than the observation files'. The reflectivity operators (`use_radar_rf`), the
  background-dependent retrieval (`radar_rhv_opt = 2`) and `cloud_cv_options = 1` are not ported.
- **The bundle.** The files' names and SHA-256 and the options go into `recipe_sha256`; `notes.var.radar` has the
  counts of reports, levels, levels outside the column, velocities used (and how many of them had a fall speed) and rejected, and hydrometeors and humidities used.

Checked against compiled WRFDA 4.8.1 (`tests/test_var_radar.py`, `WOOF_WRFDA481_RADAR_DIR`;
`tools/wrfda_oracle/run_radar.sh`). The synthetic case (`tests/_var_radar_case.py`) puts four radars on the
tutorial's first guess, with missing, echo-free, out-of-column and rejected values; the last row is WRFDA's own
radar tutorial (typhoon Fanapi, 2010-09-19, 42 radial velocities of one radar, `cv_options = 7`):

| run | `J0` | final `J` (iterations) |
|---|---|---|
| one radial velocity | 3.556 | 2.071 (1) |
| radial velocity only | 1212.560 | 1004.032 (15) |
| the same, `cloud_cv_options = 3` | 1212.560 | 1004.032 (15) |
| conventional + radial velocity | 30923.017 | 22904.806 (29) |
| the same, `cloud_cv_options = 3` | 30923.017 | 22904.806 (29) |
| FGAT, 7 slots | 61720.520 | 42142.650 (32) |
| WRFDA's radar tutorial | 2419.069 | 1202.250 (15) |

In exact mode `J0`, the first gradient norm and the final `J` agree with WRFDA to 1e-12, with its iteration
counts; every QC flag and error is equal, every `O-B` within 1e-11 m/s, and the analysis within one binary32
spacing of each field's largest value.

**Two WRFDA faults are corrected by default** (exact mode, `GPUWM_WRF_EXACT=1`, keeps them). Both concern the
rain's fall speed: `da_get_innov_vector_radar` interpolates the surface pressure with two corner weights
exchanged, and `da_radial_velocity_adj` multiplies the rain gradient by 0.001 where the transpose of its forward
operator needs 1000, so the minimisation all but ignores rain in the radial velocity's fit.
On the synthetic case (66 of its 1692 velocities have a fall speed) the corrections change the winds by at most
1.3e-5 m/s without hydrometeor control variables. With `cloud_cv_options = 3` and radar only they change them by at
most 0.019 m/s (0.0005 m/s RMS, of 0.32), and the largest rain increment goes from 3e-10 to 2.2e-4 kg/kg.

With the retrieved hydrometeors (`cloud_cv_options = 3`), in the same way:

| run | `J0` | final `J` (iterations) |
|---|---|---|
| conventional + `rv,rhv` | 35044.544 | 25293.218 (30) |
| `rv,rhv`, no conventional, `--radar-null-echo` | 5334.084 | 3309.909 (15) |
| `rhv` only, no conventional, `--radar-null-echo`, fixed errors (`--radar-rhv-errors`) | 120850.951 | 9254.920 (26) |
| FGAT, 7 slots, conventional + `rv,rhv`, `--radar-null-echo` | 68720.834 | 46646.483 (32) |

On the synthetic case with conventional data, `rv,rhv` and no `--radar-null-echo`, the corrections change rain by at most
2.1 g/kg and snow and graupel by at most 1.2 g/kg (RMS 0.03 g/kg, of 0.13), and
the winds by at most 0.012 m/s. In the FGAT run they change rain by at most 0.17 g/kg and the winds by 0.003 m/s.

Three more faults are corrected by default and kept in exact mode. With `radar_non_precip_opt = 0`
("off") WRFDA still retrieves from echo-free levels, and so assimilates zero rain, snow and graupel there. At
exactly 0 C it retrieves dry snow from a reflectivity whose snow part is all wet, which gives zero snow. In FGAT with
a WSM3 first guess, a slot keeps the ice and snow of the slot set up before it wherever it is above freezing, and a slot whose
file lacks a species (a `wrfinput` as the first slot has no snow or graupel) that slot's.

With the retrieved humidity, in the same way:

| run | `J0` | final `J` (iterations) |
|---|---|---|
| conventional + `rv,rhv,rqv`, `--radar-null-echo` | 35858.942 | 25829.115 (30) |
| `rqv` only, `--radar-cloud-base level1`, 30 dBZ, 1.5 to 7 km | 694.512 | 463.720 (3) |
| FGAT, 7 slots, conventional + `rv,rqv`, `--radar-null-echo` | 62769.681 | 42959.707 (32) |

The humidity operator's `dln(qs)/dT` is the Magnus derivative `17.67 * 243.5 / (t + 243.5)^2` with `t` in degrees Celsius.
WRFDA puts kelvin into it, which makes the temperature's part 4 to 5 times too small. woof uses Celsius by default and WRFDA's
words in exact mode. The cloud base's surface fields (2 m temperature and humidity, terrain) have the surface pressure's
exchanged corner weights in WRFDA; those are corrected and kept in the same way. With both corrections
the synthetic case's analyses move by at most 0.14 m/s, 0.30 K and 0.15 g/kg with conventional data, 0.13 m/s, 0.40 K
and 0.40 g/kg in FGAT, and 0.69 m/s, 0.56 K and 0.10 g/kg with radar alone, where the temperature and wind increments
are about four times WRFDA's.

With an ensemble of ten members and their hydrometeors (`--alpha-hydrometeors`), all three observed quantities,
conventional data and `--radar-null-echo`, in the same way:

| run | `J0` | final `J` (iterations) |
|---|---|---|
| hybrid 3DEnVar | 35858.942 | 25372.904 (37) |
| 4DEnVar, 7 slots, first outer loop | 69990.148 | 44972.212 (38) |

## Multi-incremental (opt-in, experimental)

WRFDA's `multi_inc` (MRI-4DVar, `var/mri4dvar/README.MRI-4DVar`): the
innovations come from the full-resolution model, and the minimisation (`B`,
the TL and the AD) runs on a thinned grid. One outer loop of WRFDA's driver
(`run_mri3d4dvar.csh_pbs`) is three stages. woof ports each stage and the
three file tools (`woof.da.var.multi_inc`). The sources are the same in
WRFDA 4.7.1 and 4.8.1.

1. **Stage 1** (`multi_inc = 1`, full resolution). The nonlinear run and
   every slot's innovations, written per slot as `gts_omb.NNN.<type>`
   (`da_write_iv_for_multi_inc`). No `be.dat` is read and nothing is
   minimised.
2. **Stage 2** (`multi_inc = 2`, low resolution). The first guesses are
   thinned (`thin`, `da_thin`) and the boundaries are made from them (`bdy`,
   `da_bdy`). The innovations are computed on the thinned run, then
   replaced, with their QC and errors, by stage 1's (`read_iv`,
   `da_read_iv_for_multi_inc`). The minimisation uses a `be.dat` for the
   thinned grid. One outer loop.
3. **Stage 3**. The low-resolution increment is interpolated bilinearly
   and added to the full-resolution first guess (`bilin`, `da_bilin`):
   `an_hires = fg_hires + S (an_lores - fg_lores)`.

The CLI:

```
# stage 1: innovations only (no --be, no --out)
woof var --multi-inc 1 --omb-dir omb --first-guess fg --fgat-obs ob01.ascii ... \
    [--4dvar --boundary wrfbdy_d01 --namelist namelist.input --var4d-bin 3600]
# the low-resolution inputs (WRFDA's tools' flags)
python -m woof.da.var.multi_inc thin -i fg -o fg_lores -thin 3
python -m woof.da.var.multi_inc thin -i fg02 -o fg02_lores -thin 3
python -m woof.da.var.multi_inc bdy -fg fg_lores -fg02 fg02_lores -bdy wrfbdy_d01 -o wrfbdy_lores
# stage 2: minimise on the thinned grid with stage 1's innovations
woof var --multi-inc 2 --omb-dir omb --be be_lores.dat --first-guess fg_lores --out bundle \
    --fgat-obs ob01.ascii ... [--4dvar --boundary wrfbdy_lores --namelist namelist_lores.input \
    --var4d-bin 3600 --wrfvar-output an_lores]
# stage 3: the increment back onto the full grid
python -m woof.da.var.multi_inc bilin -fg_lores fg_lores -an_lores an_lores \
    -fg_hires fg -ns 3 -o an_hires
```

The Python door is `analyse(..., multi_inc=1|2, omb_dir=...)`. Stage 1
works with 3D-Var, FGAT and 4D-Var. Its `VarResult.omb` lists the files.
The stage-2 4D-Var trajectory is the thinned run, as in WRFDA. For P3a's
window, that is a `WindowModel` on the thinned first guess at the
low-resolution time step.
On the CLI, `--4dvar` runs woof's forecast of the window (see "On the
CLI" above) at each stage's resolution. Stage 2's namelist is the thinned
grid's (`e_we`, `e_sn`, `dx`, `dy` and `time_step`, as WRFDA's driver
writes it). `test_cli_multi_inc_against_wrfda` runs the CLI's stages in
sequence against WRFDA's (below).

- **The grid.** Thinning by an odd `f` needs `(e_we - 1) mod f = 0` and
  `(e_sn - 1) mod f = 0` (staggered points). Mass points are taken from the
  `(f + 1) / 2`-th, staggered ones from the first, then every `f`-th. The
  corners stay, so the domain keeps its extent. WRFDA's driver sets
  `dx` to `f dx` and the time step to `6 dx` (km), lowered until it divides
  `var4d_bin` (`stage2_time_step`). The `be.dat` must be the thinned
  grid's: `setup_be_regional` refuses another size, as WRFDA does.
- **The files.** These are WRFDA's formatted files: the same text, except
  `sens`/`imp`, which nothing reads back into the minimisation. Values are
  `E22.13`, so stage 2's innovations are stage 1's rounded to 13
  significant digits, as in WRFDA. Either side can read the other's files.
- **Matching (a WRFDA quirk with a default correction).** WRFDA finds a
  report by station id, latitude and longitude (`da_search_obs`,
  1e-6). It compares the report's whole id with the file's five
  characters, so a report whose id is longer is never found, and it keeps
  its low-resolution O-B (`found_flag` is never false). On the tutorial
  this hits every aircraft report, the AMVs whose ids are like `G-2  IR`, and SATEM. woof's
  default compares five characters on both sides. It pairs the k-th report
  of an (id, latitude, longitude) key with the k-th record, because one
  aircraft's reports at one place share a key. `GPUWM_WRF_EXACT=1` (or
  `read_iv(match="wrfda")`) is WRFDA's matching. In the same way,
  `da_bilin` does not check that a variable exists. On the tutorial, which
  has no QICE, QSNOW or QGRAUP, it adds QRAIN's increment four times.
  woof skips a missing variable unless `GPUWM_WRF_EXACT=1` or
  `bilin(missing="wrfda")` is set.
- **Refused by name.**
  - `--max-ext-its` above 1 with either stage. WRFDA's stage 2 resets it to
    1, and the multi-resolution outer loops are the driver's.
  - Radiances (WRFDA writes them to their own per-sensor files).
  - `xb_override`, and 4DEnVar.
  - The hybrid's ensemble and `--var4d-lbc` with stage 1, which uses no `B`.
  - Observation types the files do not cover (radar, rain, ...).
  - A missing file for a type that has reports in a slot.
  - A grid the thinning rule refuses.
  - `--be`/`--out` with stage 1; `--omb-dir` without a stage.
- **With the other options.**
  - `--var4d-lbc` goes to stage 2, with `fg02` thinned as the first guess is
    (`thin -i fg02`), as WRFDA's driver runs it.
  - The hybrid (`--ep-dir`/`--ensemble-member`) goes to stage 2, with the
    ensemble on the thinned grid.
  - Lightning (`--lightning-obs`, `--fgat-lightning-obs`) goes to both stages,
    in `gts_omb.NNN.lightning`. WRFDA has no working lane to compare with:
    `da_write_iv_for_multi_inc.inc:904-917` heads the file `radar` and writes
    the integer QC flag with an `E` edit descriptor (a run-time error in
    gfortran), and `da_read_iv_for_multi_inc.inc:838` stops unless the head is
    `lightning`. woof writes the layout `da_search_obs.inc:743-768` reads.
    The records have no id, so reports pair by position. Stage 2 takes the
    reports' use, innovations and errors from the files, so
    `--lightning-use`, `--min-flashrate` and `--lightning-min-rh` go to
    stage 1 and are refused at stage 2. A report that uses its divergence
    within two points of the thinned grid's east or north edge is refused
    there, as on any grid. Stage 2 without lightning refuses an `--omb-dir`
    that holds lightning files.
  - Stage 1 removes the `gts_omb.NNN.<type>` files of an earlier run that it
    did not write itself.
- **Not ported.** The driver itself (it is a csh script; the CLI steps
  above replace it); `use_inverse_squarerootb`
  / `use_interpolate_cvt` (the stage-to-stage control-vector carry,
  `da_vp_bilin`/`da_vp_split`).

Tests:

- `tests/test_var_multi_inc.py`: the `E22.13` writer, the read/write round
  trip, the matching rules, the thinning, the bilinear increment and the
  refusals. With `WOOF_WRFDA_MULTI_INC_RUN` (the run of
  `tools/wrfda_oracle/run_multi_inc.sh NAME`) it also checks woof's `thin`,
  `bdy` and `bilin` word for word against WRFDA's `da_thin`, `da_bdy` and
  `da_bilin` (both grids). WRFDA's stage-1 files, read into woof's
  observation set and written back, give the same text (`sens`/`imp`
  aside), and WRFDA's matching finds exactly the reports whose ids fit in
  five characters.
- The gate, `test_multi_inc_against_wrfda` in `tests/test_var_outer4d.py`
  (backends as L1; `tests/_var4d_mi.py`). The tutorial's 90x60 grid cannot be
  thinned (89 and 59 are prime), so the lane crops it by one point per
  side to 88x58. That thins by 3 to 30x20 (dx 180 km, time step 900 s, a
  29x19 `be.dat` from the tutorial's bin-type-5 file). The lane is L1
  (adiabatic). woof's window is the model on both grids, so this is a
  tolerance, as for L1 (above). Stage 2 reads WRFDA's stage-1 files, so
  each stage is compared on its own.

Measured on pb (A6000, CUDA, exact mode, 2026-12-08):

| | WRFDA 4.7.1 lane | WRFDA 4.8.1 lane |
|---|---|---|
| stage 1: `gts_omb` files | 46, the same reports in each | 46, the same reports in each |
| stage 1: QC flags agree | >= 0.99973 (two metar files; 1.0 elsewhere) | >= 0.99920 (two metar, one airep file) |
| stage 1: slot-1 O-B | within 5e-12 | within 1.1e-11 |
| stage 1: later slots' O-B rms difference / O-B rms | <= 1% in files with more than 10 reports; 6% in a 3-report buoy file | <= 1.2% with more than 10 reports; 5% in a 3-report buoy file |
| stage 2: J0 (woof / WRFDA) | 58172.08 / 58202.26 (5.2e-4) | 58179.38 / 58210.74 (5.4e-4) |
| stage 2: \|grad J0\| | 1063.80 / 1082.60 (1.7e-2) | 1063.32 / 1084.32 (1.9e-2) |
| stage 2: final J | 43736.44 / 43707.50 (6.6e-4) | 43736.66 / 43705.56 (7.1e-4) |
| stage 2: iterations | 26 / 27 | 26 / 27 |
| increments, 30x20 and 88x58: corr | >= 0.99928 (PH lowest) | >= 0.99923 for U, V, T, QVAPOR; 0.99722 for MU, PH, PSFC |
| increments: rms ratio | within 0.77% (QVAPOR) | within 1.43% (MU) |
| woof wall time, stage 1 / stage 2 | 59 s / 549 s | 54 s / 583 s |
| WRFDA wall time, stage 1 / stage 2 | 49 s / 6 min 47 s | 58 s / 9 min 12 s |

WRFDA's single-resolution L1 run of the same window takes 1 h 40 min.
The 4.7.1 and 4.8.1 lanes differ through WRFPLUS's nonlinear model
(J0 58202.26 against 58210.74, final J 43707.50 against 43705.56, 27
iterations each); the file tools agree word for word with both.
On the 4.8.1 lane (woof's window at `wrf_481`), the mass fields' increments
agree less well than on 4.7.1 (correlation 0.9972 against 0.9993), while J0,
the final J and the winds, temperature and moisture are as close. The
cause is WRFPLUS 4.8.1's TL and AD. Its nonlinear model adds the held lateral `MU` relaxation
on all three Runge-Kutta stages, but its TL/AD still linearise 4.7.1's, which is folded into
`mu_tend` on the first stage only, so they are not the derivative of its own forward. woof's
`wrf_481` window is. With WRFPLUS's TL in stage 2 (2026-12-21, the same lane), MU, PH and PSFC
go from 0.99724, 0.99780 and 0.99725 to 0.99933, 0.99929 and 0.99935, and the final J's
difference is 6.5e-4. The relaxation zone covers most of the 30x20 grid, so the gap shows
there; the single-resolution L1 gate reaches 0.99931. The gate runs both: the mass-field bound
is 0.995 for woof's own TL and 0.999 for WRFPLUS's.

**The lateral `MU` relaxation: woof keeps its own, consistent TL** (decided 2026-12-22). woof's
tangent-linear and adjoint models are the derivative of the forward model they run about; WRFPLUS
4.8.1's are not, and woof does not copy them. The cost is a correlation of 0.997 with WRFDA 4.8.1 for
the increments of `MU`, `PH` and `PSFC` on this lane, where WRFPLUS's TL gives 0.9993. WRFPLUS's form
exists only in the test that measures this.

The speed-up on a case-sized grid (`tests/_var4d_mi_speed.py`, a synthetic
periodic ridge, 256 levels, one 540 s bin, 3 slots, P3a's window on pb's
A6000): one TL plus AD sweep takes 78.8 s at 99x99 (dx 3 km, 18 s steps,
14.0 GB pool) and 14.4 s at 33x33 (thinned by 3, dx 9 km, 54 s steps,
1.16 GB), so each inner iteration is 5.5 times cheaper; building the
window is 1.95 times faster. The two case domains (98x98 and 102x102)
cannot be thinned (97 and 101 are prime); 100x100 (f = 3, 34x34) or
103x103 (f = 3, 35x35) can.

## CRTM emulator (opt-in, experimental)

`woof var --rtm-emulator ARTEFACT` (Python: `analyse(..., rtm_emulator=ARTEFACT,
rtm_emulator_options={...})`) replaces CRTM's clear-sky forward model and
K-matrix with a small MLP (`woof/rtm/emulator.py`). It is off by default and
refused under `GPUWM_WRF_EXACT=1`. The emulator has `ClearSkyOperator`'s
`simulate`, so it works in observation space on any `Profiles`. The WRF
route's 3D-Var, FGAT and 4D-Var radiance terms, the LETKF radiance adapters
and, once they exist, hex and RDA radiance operators can all use it
(`woof.rtm.profiles.profiles_from_hex_state` and
`woof.rtm.emulator.regrid_profiles` put a hex column on an artefact's grid).

- **Artefact.** A `woof.nn` `mlp-npz` column model, so it runs on CUDA (CuPy,
  or torch when installed), Metal (MLX) and the host. There is one artefact
  per sensor, channel set and level grid; `training.crtm_emulator` names
  them. The inputs are T, ln p and ln w on every layer, plus the surface
  pressure, skin temperature, surface fractions, 10 m wind, sec(zenith) and
  surface altitude. The outputs per channel are Tb, dTb/dT, dTb/d(ln w) and
  dTb/dTskin. The K-matrix is predicted directly (see the gates below); the
  ozone Jacobian is returned as zero. Only infrared channels without a solar
  term are emulated.
- **TL/AD.** The radiance term is built from K exactly as it is from CRTM's
  K, so `<H'x, y> = <x, H'^T y>` and the gradient check hold by construction
  (`tests/test_rtm_emulator.py`).
- **Fallback.** A column outside the trained input range, or with a
  non-finite input, goes to the real CRTM (`--rtm-emulator-margin` widens the
  range). So does any call for another sensor, channel or layer count.
- **Spot check and receipt.** On every call, `--rtm-emulator-spot-fraction`
  of the emulated columns (default 1 %, seeded) are re-run through CRTM. The
  emulator's values are kept; the check only measures. The bundle's
  `notes.var.radiance.rtm_emulator` records the artefact (name, weights and
  manifest SHA-256), the backend, the counts (emulated, each kind of
  fallback, spot-checked), the seconds spent and the spot check's Tb and
  dominant-level K errors. The recipe digests the artefact identity and the
  margin.
- **Training.** `tools/crtm_emulator.py generate` takes columns from woof
  states and labels them with the host CRTM. The sources are woof.da.var's
  own columns on the target grid (with perturbed copies), WRF-route
  wrfout/wrfinput through `profiles_from_wrf_state`, and hex histories through
  `profiles_from_hex_state`, regridded onto the grid. `train` (NumPy, or CuPy
  with `--device gpu`) writes the artefact, and `score` reports held-out
  errors. The data and trained artefacts are not in the repository;
  regenerate them with these commands.

### Gates (GOES-16 ABI channels 8, 9, 10 and 14, GR-V3 grid, 2026-12-14)

The training data were about 600,000 columns labelled with the host CRTM.
They came from the GR-V3 first guess (with perturbed copies), WRF-route
wrfout files from four cases and a global hex history. The held-out sets
were a second perturbed draw of the first guess, all of one WRF case and
the last six hex history files. Two networks were trained (SiLU, Adam,
cosine schedule, on CUDA):

| | run b: 3 x 512, 150 epochs | run c: 4 x 768, 250 epochs | gate |
|---|---|---|---|
| held-out Tb RMSE, ch 8/9/10/14 (K) | 0.061 / 0.061 / 0.067 / 0.110 | 0.059 / 0.064 / 0.073 / 0.111 | < 0.2 |
| worst family, Tb (K) | 0.159 (hex, ch 14) | 0.181 (hex, ch 14) | < 0.2 |
| held-out dTb/dT, dominant levels | 1.4-3.2 % | 1.1-2.4 % | < 5 % |
| held-out dTb/d(ln w), dominant levels | 1.6-4.9 % | 1.3-3.4 % | < 5 % |
| worst family, dTb/d(ln w) | 6.0 % (WRF, ch 14) | 4.3 % (WRF, ch 14) | < 5 % |
| GR-V3 3D-Var, 60 km thinning (4,718 columns): RMS(xa_emu - xa_crtm) / RMS(xa_crtm), u / v / t / q / psfc | 1.9 / 1.9 / 3.0 / 9.7 / 1.3 % | 3.8 / 3.3 / 5.0 / **11.1** / 2.6 % | < 10 % |
| the same, 15 km thinning (73,432 columns) | 2.3 / 2.1 / 2.6 / 9.0 / 2.5 % | 2.5 / 2.5 / 2.3 / 9.2 / 3.2 % | < 10 % |

"Dominant levels" are the layers where |K| is at least 10 % of the
column's largest |K|. The water-vapour Jacobian is scored as
dTb/d(ln w), and layers above 75 hPa are left out, because WRFDA holds the
mixing ratio there at 0.001 g/kg and its TL drops them. The "held-out" row
pools all three held-out families; the "worst family" row is the
worst of them alone. Run b passes every gate on the pooled held-out set but
misses the water-vapour K gate on the WRF family alone (6.0 %). Run c passes
every per-column gate but misses the 3D-Var humidity gate at 60 km (11.1 %);
it passes at 15 km. The humidity increment is the hardest gate for both.
The two runs share the training data, seed (0), batch 1024, learning rate
1e-3 and Tb weight 40; they differ in width, depth and epochs. No artefact is
committed or selected by default: `--rtm-emulator` takes the path you give it.

In the original 60 km comparison the emulated analysis used fewer radiances
than CRTM's 10,924 (10,909 in run b, 10,884 in run c, through the clear-sky
QC), and run c needed 30 CG iterations instead of 29. Both were tested on
2026-12-22 (gate and threshold unchanged, criterion fixed before the runs):
q as % of the increment, with CRTM and emulator run at the same stop setting.

| arm | b 60 km | c 60 km | b 15 km | c 15 km |
|---|---|---|---|---|
| QC free, CG natural stop (the original gate) | 9.7 | **11.1** | 9.0 | 9.2 |
| QC free, CG fixed at N | 9.7 | **11.3** | 9.0 | 9.2 |
| QC frozen to CRTM's, natural stop | 9.0 | **10.4** | 9.0 | 9.1 |
| QC frozen, fixed N (deciding arm) | 9.0 | **10.6** | 9.0 | 9.1 |
| QC frozen, fixed N + 1 | 9.1 | **10.5** | 9.0 | 9.1 |

"Frozen" replaces the emulator run's QC flags and errors with the CRTM run's
(at 60 km that overrides 19 flags in run b and 46 in run c).
N is CRTM's own iteration count: 29 at 60 km, 50 at 15 km. **At 15 km CG stops
at the 50-iteration cap in every natural-stop run, so those analyses are capped, not
converged.** u, v, t and psfc pass in every arm. Run b passes; run c still
fails the 60 km humidity gate with both suspected causes removed, so neither
the QC flips nor the extra iteration explains it. On the GR-V3 scene itself, the 1 % spot check
measured Tb RMSE 0.03-0.07 K and K errors of 1-2 % for run c (0.04-0.09 K
and 1.5-3 % for run b). Autodiff K (the derivative of the Tb network) was
5-20 times worse than the directly predicted K on every set (for example,
dTb/dT 15-68 % against 1.1-2.4 %). So the artefact predicts K directly
(`training.crtm_emulator.jacobian = "direct"`).

Speed (one outer loop's operator call; the minimisation, setup and I/O are
unchanged):

| | CRTM forward | CRTM K-matrix | emulator Tb + K | network only |
|---|---|---|---|---|
| pb, A6000 + 32 host threads, 50,000 columns (run b / run c) | 5.9 / 4.5 s | 12.5 / 11.2 s | 0.71 / 0.91 s | 0.037 / 0.082 s |
| GR-V3 15 km, 73,432 columns, run c, pb | | 7.4-9.6 s | 1.1-1.3 s | |
| Mac (M-series, MLX + 16 host threads), 50,000 columns (run b / run c) | 1.1 / 1.2 s | 2.8 / 3.0 s | 0.20 / 0.19 s | 0.017 / 0.033 s |
| GR-V3 15 km, 73,432 columns, run c, Mac | | 4.4-4.8 s | 0.35-0.41 s | |

The Mac's 3D-Var analysis differences match pb's to four digits (run b:
q 9.7 % at 60 km; run c: q 11.1 % at 60 km, 9.2 % at 15 km).

The emulator is 12-18 times faster than the K-matrix call. Most of what
remains is host work: building the features, unpacking K into the
`Simulation` arrays, and the spot check's CRTM call. pb's load average was
65-100 during these timings, so the CRTM numbers carry noise. On GR-V3 the
whole analysis gained only 4-30 % on pb and 12-16 % on the Mac. Scene
ingest and setup (20-45 s on pb, 11-18 s on the Mac) and the minimisation
(50 iterations at 15 km) dominate it, not the operator. The saving per
outer loop grows with the column count (about 10 s per 50,000 columns on
pb, 3 s on the Mac). So it matters where CRTM dominates: large scenes,
several outer loops, or 4D-Var slots.

To regenerate (data and artefacts stay out of the repository):

```bash
python tools/crtm_emulator.py generate DATA --grid FG --var-first-guess FG --var-first-guess FG \
    --holdout var1 --wrf WRFOUT ... --hex HISTORY ... --holdout wrfN --holdout hexN --per-file 4000 \
    --perturb 4 --seed 1
python tools/crtm_emulator.py train DATA ART --device gpu --keep-best --hidden 512,512,512 \
    --epochs 150 --batch 1024 --lr 1e-3 --bt-weight 40
python tools/crtm_emulator.py score DATA ART --out score.json
python tools/crtm_emulator.py bench ART --grid FG --columns 50000 --backend cupy
```

Limitations: one sensor, channel set and level grid per artefact, clear sky
and infrared channels without a solar term only. The ozone Jacobian is
zero. As with `ClearSkyOperator`, no surface-pressure Jacobian is
returned.

## Tiers

| `--tier` | arithmetic | where |
|---|---|---|
| `auto` (default) | `oracle` on a CUDA device or Metal, `reference` otherwise | CUDA or Metal, else CPU |
| `reference` | NumPy binary64 | CPU |
| `oracle` | binary64, WRFDA's serial dot product | CUDA or Metal |
| `production` | binary32, fixed-tree dot product | CUDA or Metal |

`auto` changes no word: the oracle tier is the reference tier's words
(every log line, `cvt`, the increment, the WRF fields and VarBC's
coefficients; `tests/test_var_tier_auto.py` on the GR-V3 radiance + VarBC
case, on CUDA and Metal). It picks the oracle tier on a CUDA device and on Metal
(where, with the serial sum on the host, the oracle tier's GR-V3 3D-Var
minimisation takes 3-4 s against the reference's 6.1 s), and keeps the
reference tier, printing one line naming the reason (`var: --tier auto:
reference (...)`), for 4D-Var (its observation term has no device tier),
with the host backend and without a CUDA device. A hybrid or 4DEnVar run
on Metal takes the oracle tier too: on the tutorial hybrid (10 members) it
takes 13.1 s against the reference's 68.3 s with the same analysis words,
and the radiance 4DEnVar 37 s against 199 s. The bundle's recipe records the tier that ran. The oracle tier's analysis
increment is the device `U` of the solution (the reference `U`'s words,
`test_oracle_analysis_increment_is_xa_from_cv`); the production tier and
the hybrid take it from the host transforms.

## Speed

Minimisation only (no I/O, no innovation step), the tutorial's namelist
(50 iterations at most, `orthonorm_gradient`), measured 2026-11-20. The
A6000 was shared with two or three other jobs, so its times are upper
bounds and vary with the load.

| case | tier | M3 Max (Metal) | A6000 (CUDA) |
|---|---|---|---|
| tutorial, 90x60x41, 41,857 observations, 29 iterations | `reference` | 10.5 s | 13.4 s |
| | `oracle` | 81 s | 29 s |
| | `production` | 1.4 s | 2.3-2.4 s |
| synthetic 200x200x50, 101,000 obs values, 50 iterations | `production` | 2.9-3.1 s | 3.2-4.5 s |

The plan's targets (section 4.12) are 20 s on the M3 Max and 5 s on the
A6000 for the 200x200x50 case. `WOOF_VAR_PERF=1 pytest
tests/test_var_perf.py` runs that gate; `tests/_var_perf_case.py` builds the
case (a random cv5 `be.dat` through the writer, a smooth first guess and
sound, synop, airep and geoamv innovations). Serial WRFDA takes 7.9 s for
the whole tutorial run.

- `H'` and `H'^T` run on the device (`kernels/var_obs.cu`). `H'` is a
  gather. `H'^T` is WRFDA's scatter written as a gather: one thread per
  model point adds its contributions in the serial loops' order, so there
  are no atomics. The words are the host operators', in both tiers.
  `gpspw` and `satem` keep their host code; they feed the same gather.
- Per iteration at 200x200x50, production: `U` 10-13 ms, `U^T` 12-18 ms,
  `H'` under 1 ms, `H'^T` about 4 ms. The re-orthonormalisation's dot
  products stay on the device (`fixed-tree`), so an iteration waits on the
  host three times rather than once per stored gradient; the oracle tier's
  serial sum runs on the host and waits once per dot product, still sooner.
- The `oracle` tier keeps `da_dot`'s serial order: the device forms the
  products and the host adds them in index order (a dependent chain of
  binary64 adds runs far faster on a CPU core than on one GPU thread: 12.3 M
  values in about 0.1 s against 0.63 s on pb's A6000).
  `WOOF_VAR_SERIAL_DOT=device` adds them with one device thread
  (`var_dot_serial`); the words are the same. Its time is recorded, not
  gated.

## Single-observation tests

`woof.da.var.pseudo_wrfda.pseudo_obs` is WRFDA's pseudo observation (`num_pseudo = 1`, `pseudo_var`
`u`, `v`, `t`, `p` or `q`): one report at a fractional grid position and level with a given innovation and
error, and nothing else. `analyse` takes it in place of an `ob.ascii`. Tested against WRFDA on the tutorial
(`tests/test_var_pseudo.py`, `WOOF_WRFDA471_PSEUDO_DIR`; position 40.4, 30.6, level 15.3; `u`, `v`, `t`
with value and error 1, `q` with 0.001 and 0.0005):

- `J_0`, `|g_0|`, the final `J` and the one iteration match WRFDA's log (reference tier 1e-12 relative; the
  binary32 production tier 1e-6);
- all eight WRF fields of the analysis are `wrfvar_output`'s float32 words to at most 0.5 ulp of the field's
  largest value, on both tiers (the limit is 1 ulp of the field's maximum); where WRFDA's increment is
  non-zero ours is non-zero with correlation at least 0.9999.

The hydrometeors (`qcw`, `qrn`, `qci`, `qsn`, `qgr`, kg/kg) need the control variables below.

## Hydrometeor control variables (opt-in)

`woof var --cloud-cv-options 3` (Python: `analyse(..., be_config=BeConfig(cloud_cv_options=3))`) is
WRFDA's `cloud_cv_options = 3`: cloud water, rain, ice, snow and graupel join the control variables
(`v6`-`v10`). WRFDA fixes their statistics in the code: a standard deviation of 0.001 kg/kg and a length
scale of one grid length, at every level, with no vertical correlation and no balance with the other
variables. `--cloud-var-scaling` and `--cloud-len-scaling` are its `var_scaling6`-`10` and
`len_scaling6`-`10` (one value, or five for qc, qr, qi, qs, qg). The default, 0, changes nothing.

`--cloud-cv-options 2` takes the statistics from `be.dat` instead, which must then hold eigenvector and
length-scale records for `qcloud`, `qrain`, `qice`, `qsnow` and `qgraup`. They are used as those of `v1`-`v4`
are: the filter, then the vertical modes, truncated by `max_vert_var6`-`10` (99 %;
`BeConfig(cloud_max_vert_var=...)`). WRFDA's `gen_be_v3` makes them from forecasts with the ice species, and
its `combine_be_cv7_ccv2` joins them to cv7 statistics with a `w` record; WRFDA reads such a file only
with `use_cv_w`, while woof passes over the record. `tools/wrfda_oracle/cloud_be.py` joins them to a cv5 file. Such statistics
give no weight where the forecasts had no cloud, and are averages over cloudy and clear columns, so their
standard deviations are small (at most 3e-5 kg/kg in the test's); option 3 is the same everywhere.

- The analysis is `max(q + dq, 0)` for the species the first guess has: `QCLOUD` and `QRAIN` (needed),
  `QICE` with `QSNOW`, and `QGRAUP`. As in WRFDA, negative first-guess values become 0 even without an
  increment.
- In 3D-Var, of the observations `woof var` reads, only a hydrometeor pseudo observation sees these variables
  (WRFDA's others are radar and all-sky radiances, not ported). With any other observations the
  hydrometeors get no increment and the rest of the analysis is option 0's (except with
  `precondition_cg`, whose weights count the new variables, as WRFDA's do). An ensemble's
  hydrometeors (below) do reach the analysis with any observations.
- In 4D-Var (`--4dvar`) they start the window's tangent-linear hydrometeors, as WRFPLUS's `g_moist`, and
  the adjoint returns their gradient. Conventional observations in later slots then see them through the
  linear microphysics (evaporation, latent heat, loading). So this needs a window with microphysics;
  in others they do nothing, and in slot 1 no observation reads them. The boundary tables
  (`var4d_lbc`) have no hydrometeors, as in WRFDA, and the outer loops' reruns start from the analysed ones.
- 3D-Var, FGAT, 4D-Var, their hybrids and 4DEnVar take it. FGAT was run once (8 iterations, conventional observations) and gave option 0's words. Refused: `multi_inc`, option 1 (total
  water), `vert_evalue = 2` with option 3, and a scaling of 0 (WRFDA then skips the
  filter and the standard deviation together).

Against WRFDA 4.8.1 (`tests/test_var_cloud_cv.py`, `WOOF_WRFDA481_CLOUD_DIR`; one pseudo observation of
each species, 0.001 with error 0.0005, on the tutorial's first guess given the hydrometeors of a WSM6
forecast; a negative one with `var_scaling8 = 4`, `len_scaling8 = 2.5`; and one on the tutorial's own first
guess): `J_0`, `|g_0|` and the final `J` agree to 1e-12 relative, and every field of the analysis to one
binary32 ulp of its largest value. With the tutorial's conventional observations WRFDA's cost and
gradient are the same with option 3 as with 0, and woof's analysis with option 3 has WRFDA's binary32 words
in all 13 fields after the same 29 iterations (a manual run, 2026-12-22).

Option 2 was compared in the same way, with statistics from ten 6-h WSM6 forecasts (four times each): one
observation of each species at the level where it has spread, and a negative one with both scalings and
`max_vert_var8 = 70`. The same limits hold, and the conventional case again has WRFDA's words.

4D-Var was compared on lane L0 (above) with option 3 (`NL_SET=wrfvar7.cloud_cv_options=3`,
`tests/_var4d_l0.py`, 2026-12-22). As there, the slots are woof's own forecast, so this is agreement to a
tolerance, and it is as close as the same lane's with option 0:

| | woof / WRFDA (relative) |
|---|---|
| `J0` | 57236.80 / 57214.72 (3.9e-4) |
| `|grad J0|` | 1788.01 / 1646.65 (8.6e-2) |
| final `J` | 35834.05 / 35845.54 (3.2e-4) |
| iterations | 40 / 34 |
| increment correlation | U 0.9991, V 0.9993, T 0.9986, MU 0.9971, PH 0.9973, QVAPOR 0.956, QCLOUD 0.990, QRAIN 0.990 |
| increment rms ratio | within 1.1%; QCLOUD and QRAIN 3.2% |

Option 2 in 4D-Var has not been compared with WRFDA.

### Hydrometeors from the ensemble (`--alpha-hydrometeors`)

WRFDA's `alpha_hydrometeors` (Python: `HybridConfig(alpha_hydrometeors=True)`; opt-in) gives the hybrid the
members' cloud water, rain, ice, snow and graupel perturbations. The same `alpha` fields weight them as the
members' wind, temperature, humidity and surface pressure, so any observation changes the hydrometeors
through the ensemble's covariances, and a hydrometeor observation changes the other variables. It needs:

- `--cloud-cv-options 2` or `3`. WRFDA stops with option 1; with option 0 it computes the increments and
  drops them, and woof refuses it. With `--je-factor 1` (no static `B`) the hydrometeors come from the
  ensemble alone.
- Members with all five of `QCLOUD`, `QRAIN`, `QICE`, `QSNOW` and `QGRAUP`, or `gen_be_ep2`'s files
  `qcloud.e001` .. `qgraup.eNNN` (written for `mp_physics` 6 and most later ones).

It works in the hybrid 3DEnVar, the FGAT hybrid and 4DEnVar (each slot its own perturbations). Hybrid 4D-Var
takes it by the same code at the window's start, with no WRFDA comparison.

Against WRFDA 4.8.1 (`ah3-*` in `tests/test_var_cloud_cv.py`; option 3, ten perturbed WSM6 forecasts as members,
200 km, `alpha_vertloc_opt = 2`): a snow observation with
`je_factor` 2 and 1, a cloud-water one, the conventional observations (34 iterations), and 4DEnVar with seven
slots (35 iterations). `J_0`, `|g_0|` and the iteration counts agree (1e-12 relative), and of the 13 fields of
each analysis at most one binary32 word differs from WRFDA's.

## Checked against WRFDA 4.7.1

The reference is a serial GNU WRFDA 4.7.1 on the WRFDA tutorial case:
90x60x41, 41,857 observations, the tutorial's namelist. Every check needs
`WOOF_WRFDA471_DIR`; no WRFDA data is in the repository.

- **O6, the minimisation** (`tests/test_var_o6.py`):
  - 29 iterations, as in WRFDA;
  - every logged `J` and `|g|` within 1e-14 relative of WRFDA's log;
  - `xhat` within 6e-14 of WRFDA's.
  - The oracle tier gives the reference's words on Metal and CUDA.
  - The production tier ends within 7e-9 of WRFDA's final `J`. Its words
    hash to one digest under fast and strict numerics, on Metal and on CUDA.
- **O7, the analysis** (`tests/test_var_analysis.py`). Each field's
  increment (analysis minus first guess) is compared with WRFDA's
  (`wrfvar_output` minus first guess):
  - the largest difference is at most 1.3e-4 of the increment's RMS for
    `PSFC`, and at most 1.2e-5 for the other seven fields;
  - correlation is at least 0.999999997.
  - Rounded to the file's float32, all eight fields are `wrfvar_output`'s
    words.
  - The bundle's `analysis.nc` carries those words, and the
    `woof run --analysis` door accepts the bundle.
- **A forecast from the analysis** (`tests/test_var_forecast.py`). A 6 h woof forecast
  (the tutorial's physics, direct insertion) from the reference-tier analysis and one from WRFDA's
  `wrfvar_output` give byte-identical `wrfout` files at the three history times (12, 15, 18 UTC), and a run without the analysis differs from both. WRFDA's
  analysis enters as the first guess with its eight updated fields replaced, because `wrfvar_output`'s `TITLE`
  is not the audited pre-hybrid writer's and the bundle writer refuses its `HYBRID_OPT = -1`.
  A one-off measurement on Metal (12 h, not a test): the binary32 production tier differs at float32 noise at the
  start and the difference grows with the tutorial's convection: 3% of the no-assimilation difference at 6 h
  and 13-30% at 12 h. The forecast is
  deterministic, so that is the model's sensitivity.
- **Known residual in the background.** `wrftoxb` from the first guess
  is not WRFDA's `xb` word for word. Most fields are exact, but some differ
  by a few ulps, at most 9e-14 relative:
  - `p` differs at 22% of points; `t`, `es`, `qs` and `ref` follow from it;
  - `rho`, `psac` and `h` differ at about 0.1% of points.
  - The differences are the same on glibc (Linux) and macOS. They do not
    come from the maths library: glibc's scalar `pow`, `log` and `exp` per
    element give the same words. WRFDA's build does not use FMA. The source
    is not yet found.
  - The minimiser's `J` and `|g|` are within 1.5e-15 of WRFDA's. The float32
    analysis is still WRFDA's words.

## Desroziers diagnostics

`woof.da.var.desroziers` (plan gate G4a, tests in `tests/test_var_desroziers.py`). `run` solves the
cost twice, once as is and once with Gaussian noise `sigma z` on the observations, and gives:

- WRFDA's randomised-trace table (`da_tune_obs_desroziers`): per type and variable the trace
  `Tr(HK) = sum (y_p - y) z / sigma`, the expected `Jo = (n - Tr(HK)) / 2`, the actual `Jo` and the error
  factor `sqrt(Jo_actual / Jo_expected)`, with the totals. `format_report` prints it as the tool does.
- The classic O-B / O-A / A-B statistics (`classic`): `<(O-A)(O-B)>` against the specified error variance and
  `<(A-B)(O-B)>` for `H B H^T`.

On the tutorial (the noise is read from WRFDA's `rand_obs_error`, so both use one draw), against the tool
run on WRFDA's own runs (`tools/wrfda_oracle/run_desroziers.sh`):

- all 210 numbers of the table and the totals agree with the tool to 3e-5 absolute plus 1e-6 relative (it
  prints five decimals and sums in binary32; at most 2e-5 apart measured);
- `H'(xhat)` agrees with WRFDA's `unpert_obs` to the file's seven digits (4e-7 of the largest value);
- the classic statistics agree with those computed from WRFDA's own `gts_omb_oma` O-B and O-A, within the
  file's printed precision.

On the tutorial the specified errors are too small for the wind, too large for scatterometer, satellite
thickness and GNSS refractivity: the error factors range from 0.34 (satem) to 1.95 (ships v), and the total
`Jo` factor is 0.978. These tune `R` only; `Jb` has the tool's own `NaN` factor here because 4.7.1 does not
print `Jb factor used`.

## The window on the Metal GPU (experimental)

`WOOF_VAR4D_METAL=1` lets the two window models run in a Metal process: `woof.da.var.window4d.WindowModel` (WRF) and
`woof.hex.var.window.HexWindowModel`. Unset or 0 refuses them, and any other value is an error. Metal has no hardware
binary64, so the TL and AD kernels do it in software on the GPU. `woof var --4dvar` still reruns in a host-backend child.

**How the two GPUs are compared.** The TL and AD are compared about one shared trajectory, on identical inputs. Two GPUs'
binary32 forwards are not word-equal: `powf` rounds differently, and in strict numerics CUDA contracts multiply-adds
where Metal does not (`WOOF_FMAD_OFF=1` turns that off on CUDA). TL and AD about each GPU's own trajectory also carry
that difference, and on hex the limiter's branches amplify it. For hex, `tools/hex_var4d_replay.py` records every
forward launch on one GPU and gives the arrays to the other:

    python -m tools.hex_var4d_replay record --grid GRID.nc --background MPASOUT.nc --file F.npz --steps 3
    python -m tools.hex_var4d_replay replay --grid GRID.nc --background MPASOUT.nc --file F.npz

For WRF, the window is run from CUDA's dumped states. A minimisation is compared from one start state, or against the
effect of a one-rounding change on CUDA. Results in strict numerics (2026-12-26), as the largest difference from CUDA
over each field's largest value:

| case | TL | AD |
|---|---|---|
| WRF 16x12x10, 8 steps | 2.3e-15 | 3.3e-14 |
| WRF 90x60x41, 20 steps | 1.3e-14 | 4.0e-14 |
| hex 2,562 cells x 6 levels, 3 steps (replay) | 8.1e-15 | 3.9e-15 |

| minimisation | J, first to last | J against CUDA | increment against CUDA |
|---|---|---|---|
| WRF 16x12x10, 3 slots, 4 iterations, CUDA's start | 214.732 to 11.422 | within 8e-15 | theta within 7e-16 |
| hex 2,562 x 6, 6 iterations, own start | 10751.01 to 2297.87 | within 3.1e-7 (one-rounding change: 2.6e-6) | 1 - correlation at most 1.5e-9 (5.5e-9) |

Both minimisations are small cases without physics. The WRFDA lanes (L0, L1) have not been run in a Metal process.

## Metal and 4DEnVar: what is refused (audit, 2026-12-08)

Every refusal of Metal (`mlx`) or of 4DEnVar across `woof/da` and
`woof/obs`, on main after #1113 and in the open PRs #1111 and #1114. "Fix"
names the item of the Metal-DA program that lifts it; "keep" marks a
refusal that is WRFDA's own behaviour or out of this program's scope.

| where | refused | why | fix |
|---|---|---|---|
| `woof/da/var/analysis.py` `_fgat_refusals` (was line 916) | 4DEnVar with `tier` `oracle` or `production` | the slot loop ran on the host in binary64 | lifted (M1): the slot loop runs on `HybridDeviceU` |
| `woof/da/var/analysis.py:577` | lightning (`use_lightningobs`) with 4DEnVar | not ported | lifted (M2): lightning per slot; WRFDA's 4DEnVar `vtoy` sets `iv%info(:)%n1:n2` per slot for every type, lightning included (`da_transform_vtoy.inc` 205-209) |
| #1114 `woof/da/var/analysis.py:849` | FGAT radiances with the hybrid or 4DEnVar | not checked against WRFDA | lifted (4D.6.R-a): each slot's radiances through that slot's increment (`da_transform_vtoy.inc` 210-213), VarBC after alpha; gated against WRFDA 4.8.1 and 4.7.1 |
| `woof/da/var/window4d.py:302` `_refuse_metal` | the 4D-Var window (TL/AD) on Metal | binary64 only, and Metal has no hardware binary64 | M4: step 1 (done) runs `woof var --4dvar` in a host-backend child on Macs; step 2: `WOOF_VAR4D_METAL=1` runs the window model in software binary64 on the Metal GPU, opt-in and Python API only (plan 4D.6.M4) |
| #1111 `woof/var_cli.py` (was `_refuse_metal`) | `woof var --4dvar` with the forecast on Metal | as above | lifted (M4 step 1): the command reruns in a host-backend child |
| (no refusal) | radiances on Metal: FGAT, the FGAT hybrid, 4DEnVar and 4D-Var | 4D-Var's window is binary64 | checked (4D.6.R-d): FGAT, FGAT-hybrid and 4DEnVar radiances on the `oracle` tier give the reference tier's words in a Metal process; `woof var --4dvar --fgat-radiance-scene` reruns in the host-backend child (M4 step 1) and the L1 radiance lanes pass there (`WOOF_TEST_VAR4D_BACKEND=mlx`) |
| `woof/da/var/analysis.py:988`, `woof/var_cli.py:452` | 4D-Var with `tier` `oracle`/`production` | the 4D-Var observation term and window are host binary64 | keep until M4 step 2 (a Metal run uses the reference tier) |
| `woof/da/var/analysis.py` `_hybrid4d_refusals` | 4D-Var with the hybrid B | not ported; WRFDA allows it (`da_transform_vtoy.inc` 45-50) | lifted (4D.6.A8): one ensemble at the window's start; hybrid with `var4d_lbc` or `use_4denvar` still refused; not a Metal refusal |
| `woof/da/var/lightning_wrfda.py` | (no refusal) | the lightning operator runs on the host in binary64 and joins any tier as a host term | checked (M3): 3D-Var with lightning on the oracle tier is the reference's words on CUDA and Metal; production within binary32 |
| `woof/da/obsop.py:877-915`, `woof/da/radar_assimilation.py:1455`, `woof/da/radar_tten.py:960` | reflectivity `H(x)` of Thompson, WDM6, Milbrandt-Yau, NSSL; radar latent heating | "the CUDA path only": the device path, which on a Mac is the Metal facade | checked (M3): `lhn_apply` counted its increments with a 64-bit `atomicAdd`, which Metal lacks; it now counts per step in 32 bits and sums into the 64-bit totals on the device. The Thompson, NSSL, Milbrandt-Yau, P3 and radar latent-heating device tests pass on Metal under strict numerics, as on CUDA |
| `woof/da/obsop.py:1036`, `:1100` | schemes with no reflectivity route, or no step-separable `Z` | no operator exists | keep: not a backend refusal |

## Hex meshes: MPAS-JEDI's variable changes (experimental, Python API)

Variational assimilation on hex (MPAS) meshes is being ported from MPAS-JEDI 4.0.1
(docs/dev/WRFDA-4DVAR-PLAN.md, "H1"). The first piece, `woof.hex.var`, holds the
mesh-specific operators between a solver and a hex state. It is binary64 NumPy, has no
command yet, and no forecast path imports it.

- `geometry.HexVarGeometry`: the mesh tables MPAS-JEDI's geometry holds, from an MPAS
  grid/static/invariant file or a `woof.hex.mesh.Mesh`. It recomputes the edge normals,
  cell tangent planes and RBF reconstruction coefficients as MPAS does at start-up
  (`mpas_initialize_vectors`, `mpas_init_reconstruct`), because files store them as
  zeros or in binary32.
- `psichi`: stream function and velocity potential to edge-normal wind to cell
  zonal/meridional wind (`psichi_to_uv_edge_step1..3`), and the cell-to-edge wind
  projection `uv_cell_to_edges`, each with its adjoint in MPAS-JEDI's order.
- `varchange.Control2Analysis`: MPAS-JEDI's `Control2Analysis` (identity, pseudo
  relative humidity, psi/chi), with its adjoint and inverse.
- `varchange.AnalysisToModel` and `add_increment`: the analysis-to-model change of
  MPAS-JEDI's `add_incr` (T, specific humidity, surface pressure and cell winds to
  theta, dry density, mixing ratio, pressure and edge wind, through the linearised
  hydrostatic balance), as tangent linear, adjoint and the full update.
- `increment_io`: reads a background and an MPAS-JEDI-form increment, writes the
  analysis as a copy of the background with only the changed fields rewritten, and
  writes analysis minus background as the analysis bundle's `increment.nc`
  (`woof.hex.analysis_bundle.write_increment`).

Corrections are on by default; `mode="exact"` reproduces MPAS-JEDI. MPAS-JEDI converts
every cell's mixing ratio to specific humidity and back, so a cell with no humidity
increment changes in its last bits. It also sets every negative hydrometeor to zero,
analysed or not, and rebuilds `pressure_p` as `(base + p' + dp) - base`. Its psi/chi
"inverse" copies u into psi and v into chi. Correct mode keeps the background where the
increment is zero, adds `dp` to `pressure_p`, and refuses the psi/chi inverse. A zero
increment then gives an analysis file byte-identical to the background.

Gates (x1.2562, `tools/mpasjedi_oracle/dump_h1.sh`, `tests/test_hex_var_h1.py`;
`WOOF_MPASJEDI_H1_DATA` enables the parity tests):

| Check | Result |
|---|---|
| K K^T Dirac (B = Control2Analysis . I . Control2Analysis^T), psi/chi to u, v; pseudo-RH | max error / max response <= 3.8e-16 (u, v, spechum) and 2.6e-15 (the cross-wind response, 1/17 the size) |
| `add_incr` after one 3D-Var outer loop (`3dvar_bumpcov`, both modes) | theta, pressure_p, surface pressure, cell winds equal; rho 3.5e-15, u 1.6e-14 of the increment's max; qv equal (exact), 5.2e-15 (correct) |
| dot tests (K, psi/chi steps, uv-to-edges, balance, analysis-to-model) | < 1e-14 |
| zero increment | analysis file byte-identical to the background |

MPAS-JEDI has no dump of K alone, so K is checked through K K^T and the dot tests.

### Hex observations: GeoVaLs and UFO operators (H2a)

`woof.hex.var` also holds the observation side of a hex analysis, ported from the
OOPS 1.13.0 / UFO / IODA 2.12.0 that MPAS-JEDI 4.0.1 builds with (plan item H2a):

- `interp.BarycentricInterpolator`: OOPS's `UnstructuredInterpolator` from cell
  centres to observation locations. It finds the containing Delaunay triangle among
  the 8 nearest by centre (atlas `Triag3D`, eckit's sphere) and sorts the barycentric
  weights largest first; `apply_ad` is the adjoint.
- `geovals`: MPAS-JEDI's `Model2GeoVars` (identity fields, virtual temperature,
  mid-level and surface heights, the 10 m wind reduction factor) and its linear
  form, then the interpolation; GeoVaLs are top-down as in UFO.
  The factor needs the background's `u10` and `v10`; without them it is refused, or
  `10 m winds: {roughness: znt}` (or metres) in the configuration makes them from the
  lowest level's wind on a neutral profile (opt-in, not MPAS-JEDI's, so not in exact mode;
  the receipt names the files it was made for).
- `ioda.read_obs_space`: an IODA ObsGroup file and the window `(begin, end]`.
- `ufo`: `VertInterp` (linear/log-linear, optional scaling field), `GnssroRefNCEP`,
  `SfcCorrected` (UKMO, nonlinear only, as in UFO) and `Identity`, built from their
  YAML blocks by `make_operator`.
- `obs.HexObsTerm`: the `ObsTerm` the solver takes (`d`, `err`, `mask`, `tl`, `ad`,
  `jo_split` per obs space), with an optional separate linear operator per obs
  space (MPAS-JEDI pairs `SfcCorrected` with `Identity`).

Exact mode reproduces UFO, with three differences from correct mode (the default).
UFO's linear `VertInterp` reads its GeoVaL scaling field one element early
(`vals(0,:)`): exact mode scales each location by the one before it and the first by
the word before the array (glibc's block size, zero as a real), correct mode by its
own factor. MPAS-JEDI minimising with scaled winds (`dump_h2e.sh`,
`tests/test_hex_var_h2e.py`) gives the same quadratic costs to 2e-15. `SfcCorrected` rounds to binary32 where UFO's C++ does in
exact mode only. Exact mode also takes `log`, `exp`, `sin` and `pow` from the C
library, and a profile's log from glibc's libmvec (UFO's `-O3` build vectorises
that loop); without libmvec (macOS) a log-pressure `VertInterp` is a few ULP off.
`GnssroRefNCEP`'s linear operator is UFO's in both modes: the refractivity's
gradient at the extrapolated pressure, without the extrapolation's own derivative.

Gates (x1.2562, the `hofx3d` ctest's head with six obs spaces,
`tools/mpasjedi_oracle/dump_h2a.sh`, `tests/test_hex_var_h2a.py`;
`WOOF_MPASJEDI_H2A_DATA` enables the parity tests). The dump records H(x), GeoVaLs
and stencils in binary64 through an `LD_PRELOAD` shim, since IODA and the GeoVaLs
writer store binary32.

| Check | pb (glibc 2.39, x86-64) | Mac (Apple libm) |
|---|---|---|
| stencils (3848 locations) | indices and weights word for word | indices equal; weights within 9.3e-15 |
| GeoVaLs, all six obs spaces | binary64 word for word; binary32 files equal | 3.3e-13 relative (winds), 4e-14 otherwise; binary32 files equal |
| 3dvar ctest `geoval_out_0000.nc` (background) | binary32 equal | binary32 equal |
| H(x), exact mode (13820 values) | word for word; obsout binary32 equal; `H(x)` Min/Max/RMS lines identical to 17 digits | within 1.9e-15 of the obs space's RMS |
| H(x), correct mode | VertInterp within 1.1e-12 relative (NumPy's log); SfcCorrected 9.4e-8 (binary64, not binary32) | the same |
| dot test, `HexObsTerm` (x1.2562; synthetic 642-cell mesh) | 5.8e-16; < 1e-13 | 7.8e-16; < 1e-13 |

### Hex observations: WRFDA's innovation/QC and operators on hex columns (H2b)

`woof.hex.var.wrfda_columns` runs the WRF route's observation chain on hex columns, with no change to it.
WRFDA works on the column at each report (horizontal weights first, then `da_to_zk` and the vertical
interpolation), so only the horizontal step differs on a hex mesh:

- `HexColumnProvider` is the projection `obs_wrfda.read_obs_ascii` takes (`provider.read_obs_ascii(path, ...)`;
  `provider.adopt(obs)` for built reports). It records each report's latitude/longitude and places it on a virtual
  tile. Winds are earth-relative.
- `provider.tile(field)` puts the barycentric column (H2a's `BarycentricInterpolator`) at every corner of the
  report's 2x2 block, so WRFDA's bilinear step with `dx = dy = 0` returns the column word for word; `untile` is the
  adjoint.
- `HexWrfdaObsTerm(provider, obs, state, balance=..., ptop=...)` runs `innovations` (all types of
  `innov_wrfda`, `check_max_iv` and the per-type QC included) and `FlatObsTerm` on the tile, as an `ObsTerm`.
  Pressure comes from an `air_pressure` increment or a hydrostatic `balance` (`AnalysisToModel`); the density
  increment is `da_transform_xtoxa`'s. Reports with no stencil (outside, or touching a limited-area boundary cell)
  get `qc = -88`. Surface types need `surface_roughness_length` in the state, `satem` needs `landmask` and `ptop`;
  `pseudo` is refused.

Gates (`tests/test_hex_var_h2b.py`, synthetic, run everywhere): the dot test to 1e-13 over every type, and on a hex
column copied from a WRF column the innovations, QC flags, errors and H'x are word-equal to the WRF route's.
The tile costs `2 * nreports` columns per field (fine to a few 1e5 reports).

### Hex 3D-Var: static B, DRPCG and `woof hex var` (H3)

Hex 3D-Var is MPAS-JEDI 4.0.1's incremental 3D-Var (OOPS 1.13.0 `Variational`,
`cost type: 3D-Var`, `algorithm: DRPCG`), with the H2a observation term.

SABER's BUMP sources are under CeCILL-C, so the two BUMP readers below are the
`bump` opt-in (`optional/bump`, `WOOF_ENABLE_BUMP=1` in a source checkout, in
no wheel). Without it, `NicasB` refuses and hex 3D-Var uses `RdaB`.

- `woof_bump.NicasCorrelation`: SABER's `BUMP_NICAS` central block, univariate, read
  from BUMP's local NICAS file (`<prefix>_nicas_local_000001-000001.nc`, one task).
  It applies the convolution, the horizontal and vertical interpolations and the
  normalisation, with sums in the file's own order. Files written for several
  tasks, several components or filter mode are refused.
- `woof_bump.VerticalBalance`: `BUMP_VerticalBalance` (K, K^T, K^-1, K^-T) from BUMP's
  local sampling and vertical-balance files. Only BUMP's default sampling
  interpolation is ported: `si` with no averaging radius, which is the nearest C2
  point.
- `bmatrix.HexB`: the covariance interface (`variables`, `multiply`,
  `inverse_multiply`), with two forms. `NicasB` is SABER's chain (NICAS inside
  `StdDev` and, optionally, the vertical balance; outer blocks innermost first, as
  the SABER YAML lists them), for MPAS-JEDI parity. `RdaB` wraps WOOF-RDA's
  `MultiScaleMpasB` on the GPU (CuPy, float32), the production covariance; without
  WOOF-RDA's fast engine and CuPy it refuses. In float32, B is symmetric only to
  about 1e-7, so DRPCG with `RdaB` stops reducing the residual near there: give it
  a gradient norm reduction of 1e-6 or more, not the parity lane's 1e-10. B^-1 is SABER's: GMRESR from zero,
  10 iterations, tolerance 1e-3. It gives only the printed nonlinear Jb.
- `woof hex var` refuses a `kind: rda` covariance (also the `static` part of
  `rda hybrid`) unless `stddev` gives every analysed variable a standard deviation,
  as a mapping or a control-stream file (user decision, 2026-12-19). `RdaB` would
  otherwise take 1.0 for each missing variable, which is 1 kg/kg for humidity and
  1 Pa for surface pressure. The first 60 km H5c cycle ran that way by mistake.
  The Python `RdaB` keeps its 1.0 default. Test: `tests/test_hex_var_rdab_stddev.py`.
- `RdaB` options (H4a; `normalise` is the default since 2026-12-17, `synoptic` is
  opt-in). As RDA builds it, S S
  is not a correlation. Its diagonal is about 0.008 at RDA's storm-scale scales,
  so `stddev` is not the error standard deviation it reads as. In the
  `covariance` block:
  - `normalise: {samples: 256, seed: 0}` (the default) makes it one. It uses
    B = Sigma N S S N Sigma with N = diag(S S)^-1/2. The diagonal is estimated
    from `samples` Rademacher probes as mean((S z)^2), with a relative error
    of about sqrt(2 / samples) per point. The probes are drawn on the host, so
    CUDA and Metal use the same ones.
    - Before 2026-12-17 the default was un-normalised, B = Sigma S S Sigma. With
      RDA's sigmas, increments came out about 0.09 sigma, for example
      T 0.005 K RMS on the comparison case.
    - After 2026-12-17 the default is normalised: `stddev` is the standard
      deviation. The same case gives the hand-scaled analysis (held-out sonde T
      1.113 -> 1.108 K, DA-set sonde T 0.92 -> 0.39 K). Building B costs 256
      extra filter applications per field shape (a few seconds).
    - `normalise: false` gives the old B.
  - `synoptic: {weight: 0.5, dx_km: 25, topology: auto}` (needs `normalise`)
    adds RDA's 240 km synoptic block. That is `SynopticCoarseB` on a regional
    mesh, or `SphericalSynopticCoarseB` on a global or high-latitude one,
    chosen as RDA's `SynopticPlusConvControlTransform` chooses it. Each block
    is normalised on its own, giving
    B = Sigma ((1 - w) N S S N + w M P P^T M) Sigma. `weight` is a number or a
    mapping from variable to number; variables it doesn't name take 0.5.
  - Gates (`tests/test_hex_var_h4a.py`, CUDA and Metal): B symmetric to 1e-4
    (float32), with or without the synoptic block. diag(B) / sigma^2 at 40
    Dirac points is within 0.05 of 1 on average and within 0.3 at each point
    (1,024 probes). The estimate is reproducible from its seed.
  - On the regional comparison case (`~/woof-scratch/hex-var/RDA-COMPARISON.md`),
    `normalise` reproduces the hand-scaled result. With the synoptic block,
    held-out radiosonde T improves from 1.11 to 0.95 K and RO refractivity
    from 1.56 to 1.43. Held-out winds and humidity get worse: sonde u goes
    from 1.90 to 2.05 m/s. AMVs (no QC or bias correction yet) cause about
    half of the wind loss, so the block stays opt-in.
- `woof.da.var.minimise.minimise_drpcg` and `gmresr`: OOPS's `DRPCGMinimizer`
  (identity preconditioner, full re-orthogonalisation) and `GMRESR`. WRFDA's
  conjugate gradient (`minimise_cg`) is unchanged.
- `threedvar.HexThreeDVar`: the outer loops. Each computes the nonlinear Jo (and
  Jb after the first), runs DRPCG on B and H^T R^-1 H about the current state,
  carries OOPS's `gradJb` and quadratic Jb between loops, and updates the state
  with MPAS-JEDI's `add_incr`.
- `woof hex var CONFIG --out DIR [--mode exact] [--bundle DIR]`: runs it from a
  YAML file (window, geometry, background, covariance, observations, outer loops;
  the format is in `woof hex var --help`). It writes `analysis.nc`, the
  background with the analysed MPAS fields rewritten, plus each loop's increment
  in MPAS-JEDI's control form and `receipt.json` with every cost. `--bundle`
  also writes an analysis bundle: form `init` from an init-file background,
  `mpasout` otherwise (that bundle's copy takes `zgrid` from the geometry).
- `--bundle DIR --iau-window S` (H5a) also writes the bundle's `increment.nc`
  (analysis minus background, float64), so `woof hex forecast --analysis DIR`
  starts from the background and admits the increment over S seconds of IAU
  (`--iau on` is its default then). The bundle is init-form. An init-file
  background is its own IAU background. An `mpasout` background needs
  `--iau-background NC`, the same state in init form; the bundle's analysis is
  then that file with each field the analysis changed rewritten
  (`woof.hex.var.initform.init_form_analysis`). It refuses a file whose rho,
  theta, qv, u or other shared fields are not the background's values.
  `pressure_p` and the reconstructed winds have no init-form slot; the forecast
  recomputes them. `woof.hex.var.initform.init_form_background` writes the
  init-form state at forecast hour N from what the forecast already writes: its
  history frame at N and its own init (`woof.hex.cycle.delayed_start` on one
  mesh, plus qi, qs, qg and number concentrations where the init has slots).
  Fields the history stream does not publish (tke, sst, sea ice) keep their
  init-hour values, and the receipt lists them.

Without `obs filters` no UFO filter runs: every observation with a value, an
error and an H(x) enters Jo, as in this lane. With them, see H2c below.

Gates (x1.2562, `tools/mpasjedi_oracle/dump_h3.sh`, `tests/test_hex_var_h3_bump.py`
with `WOOF_ENABLE_BUMP=1`; `WOOF_MPASJEDI_H3_DATA` enables the parity tests;
`tests/test_hex_var_h3.py` covers the rest without the opt-in). The 3D-Var lane is
`3dvar_bumpcov` restricted to its Radiosonde, GnssroRefNCEP and SfcCorrected obs
spaces, without filters, with 2 outer loops of 10 iterations, in exact mode.

| Check | Mac (host backend) | Gate |
|---|---|---|
| B Dirac, `dirac_bumpcov` (22 Diracs on each of 5 variables) | 0 (bit for bit) | 1e-12 |
| B Dirac with vertical balance (`[BUMP_VerticalBalance, StdDev]`, t and u) | 0 (bit for bit) | 1e-12 |
| J0 (Jo per obs space, nobs 1461/20/53) | 2.8e-16 relative | 1e-12 |
| quadratic J, every DRPCG iteration (10 + 10) | 1e-15 relative | 1e-10 |
| nonlinear J and Jb, loop 2 and final | 8e-16 relative | 1e-10 |
| increment of each outer loop | 2.1e-12 relative to its maximum | 1e-10 |
| analysis (`theta`, `rho`, `qv`, `u`, `pressure_p`, `surface_pressure`, `uReconstruct*`) | 2.1e-15 | 1e-10 |

In correct mode (the default) the same run differs only through H2a's corrected
`SfcCorrected` (final J 7314.2993 against 7314.3007).

H5a gates (`tests/test_hex_var_h5a.py`, synthetic mesh, CPU): with zero
observations the analysis is the background byte for byte, and the bundle's
increment is zero, through both an init-form and an `mpasout` background. The
forecast half was run on Metal, x1.40962, 2022-09-24, in correct mode. A
1 h forecast wrote its history and `mpasout` at hour 1. `woof hex var
--iau-window 1800` with no observations and identity B made a bundle. That
bundle's forecast with IAU on, by both `--iau-route hex` and `--iau-route
native`, has the same words as the free forecast from the init-form background,
in all 327 history, `mpasout` and diag variables at hour 2. In those runs the
IAU made 3 active calls and admitted the whole increment. On the Metal
translation, `iau_v842` records that no NVRTC ran instead of refusing the
compile; CUDA is unchanged.

### Hex 3D-Var cycling: `woof hex var-cycle` (H5b)

`woof hex var-cycle CONFIG --out DIR --route restart|iau --init INIT --start-time T0
--cycles N --cycle-hours H --mesh M --grid G --static S` cycles `woof hex var` with the
hex forecast (`woof.hex.var.cycle`). Each cycle is a forecast leg, then the 3D-Var
on the leg's JEDI background (`mpasout`) at the cycle time, then the bundle the next
leg starts from. Every step is its own process (`python -m woof hex forecast|var`),
so a leg's device memory is released before the next step.

- `--route restart`: MPAS's DA cycling. The legs are one run continued from its own
  checkpoints: `--restart-from fcNN/checkpoint.fHHH.pkl --analysis anNN` with the first
  leg's `--init` and `--start-time`, `--hours` growing by a cycle. The bundle is
  `mpasout`-form; the analysis replaces the dycore state and the physics carries on
  from the checkpoint. In correct mode an unchanged column keeps the forecast's words.
- `--route iau --iau-window S`: every leg is a cold start. The background at the cycle
  time goes into init form (`init_form_background`, from the leg's history frame and
  its own init), the bundle carries `increment.nc`, and the next leg starts from
  `--analysis` with IAU on. Fields the history frame does not publish (TKE, SST, sea
  ice) keep the leg's init values, and the physics starts cold at each cycle; the
  receipt lists what was not carried.
- The configuration is a template. Per cycle the driver writes `varNN.yaml`: `background`
  is the leg's `mpasout` at the cycle time, `window` is centred on it (`--window-hours`,
  default one cycle), relative paths become absolute, and each observation `file` goes
  through `strftime` of the cycle time (`obs_%Y%m%d%H.nc4`).
- `--first-leg-hours` lengthens the first leg (a cycle that starts from an older
  analysis); `--forecast-args='...'` (with `=`) adds flags to every leg (`--jedi-background` is
  always on; the flags the driver sets per leg are refused there); `--mode` is the
  3D-Var's.
- `DIR/var-cycle.json` records each step's command, return code, time and outputs, and
  each analysis's final J and observation count. `--resume` reruns only the steps it
  does not record as done; `--prune` deletes each finished cycle's checkpoints, bundle,
  door work and init-form background (histories, `mpasout` files and var receipts stay).

Gates (x1.40962 global mesh, 2022-09-24 00 UTC, Metal, zero observations, B = 4I, two
1-hour cycles):

- restart route: the cycled run's 03:00 history (138 variables), `mpasout` (80) and diag
  (109) equal the uninterrupted 3-hour free forecast's word for word;
- IAU route: the second leg's 02:00 history, `mpasout` and diag equal a cold forecast
  started from the same init-form background word for word (a zero increment adds nothing).

### Hex OSSE harness: `woof hex var-osse` (H5c)

`woof hex var-osse` makes and scores observing-system simulation experiments for
`woof hex var-cycle`. Every observation is synthetic and seeded. Locations are drawn
uniformly on the sphere; no station list or site is read.

```
woof hex var-osse obs --start-time T0 --cycles N --cycle-hours H [--first-leg-hours F] \
    --geometry MESH --nature NATURE_RUN --out OBS --seed S --sondes 150 --aircraft 1500 --surface 800
woof hex var-osse score --geometry MESH --obs OBS --run cycled=CYCLE_OUT --run free=FREE_RUN --out score.json
```

- `obs` reads the nature run's `mpasout` (a hex forecast run with `--jedi-background`) at
  each analysis time of the cycle (`T0 + F + k H`, as `var-cycle` places them). It sees
  that state through the 3D-Var's own UFO operators (`HexObsTerm`) and adds Gaussian
  noise: T 1 K, winds 2 m/s, q 1e-3 kg/kg (not clipped at zero) and station pressure
  100 Pa.
  - Sondes report the 11 mandatory levels from 1000 to 100 hPa.
  - Aircraft report T and winds at a uniform pressure in 200-850 hPa.
  - Surface stations sit at the model's surface height (`SfcCorrected`, UKMO), so their
    H(x) is the surface pressure.
- The draws depend only on the seed, the valid time and the kind
  (`numpy.random.default_rng([seed, time, kind])`).
- It writes one IODA file per kind and time (`{kind}_%Y%m%d%H%M.nc4`), `osse-obs.json`
  (the request and per-file counts) and `observations.yaml`. That file is the
  `observations` block for a `var-cycle` template; `var-cycle` strftimes each `file` per
  cycle.
- `score` reports, at each cycle time and for each run, the departures (count, mean and
  RMS per kind and variable) and the RMS error against the nature run for theta, qv,
  zonal and meridional wind, and surface pressure.
  - A `var-cycle` folder is scored about both its background (O-B) and its analysis (O-A).
  - A free forecast folder is scored about its `mpasout` at that time.
  - The cycle times, the nature run and the mode come from `osse-obs.json`.
- The door refuses an empty request, negative counts or seed, a non-empty `--out`, a
  `%` in `--out`, a missing nature state at any cycle time (before writing anything),
  and an unnamed `--run`.

Gate (identical twin, x1.40962 global mesh, Metal, 2022-09-24 00 UTC; 3 cycles of 1 hour on
the restart route). The nature run is a free forecast. The control and the cycled runs
start from the same init with theta + 1.5 K cos(2 lon) cos(lat). Each cycle has 150
sondes, 1500 aircraft and 800 surface reports, and assimilates T only.

| 03 UTC | O-B sonde T (K) | O-B aircraft T (K) | theta error vs nature (K) |
|---|---|---|---|
| control (no DA) | 1.16 | 1.16 | 0.716 |
| cycled, B = 4 I (no correlation) | 1.16 | 1.16 | 0.715 |
| cycled, smooth B (about 400 km, gate-only) | 1.13 | 1.12 | 0.688 |
| nature | 1.00 | 0.98 | 0 |

An uncorrelated B fits the observations where they are (O-A 0.54 K) and leaves the
next background as it was. A correlated B carries the fit into the next leg: O-B and
the error against the nature run fall in every cycle.

The files are in IODA's own types: float32 values, metadata and errors, an int32
`Location` coordinate, an int64 `dateTime` and string `stationIdentification`, with the
`_ioda_layout` attributes. IODA's reader refuses float64 variables, so MPAS-JEDI can read
the same files that `woof hex var` reads.

J-hex lane (`tests/test_hex_var_h5c_jhex.py`, data from `tools/mpasjedi_oracle/dump_h5c.sh`).
MPAS-JEDI 4.0.1 and `woof hex var` run the same 3D-Var on the same files:
- The background is a hex forecast: a `woof hex forecast --jedi-background` 1-hour
  `mpasout` on x1.40962, valid 2022-09-24 01 UTC.
- The observations are synthetic var-osse files.
- Both use the MPAS static B and 2 x 10 DRPCG in exact mode.

| | MPAS-JEDI 4.0.1 | hex var |
|---|---|---|
| J(0) | 5742.504360063868 | 5742.504363205279 (rel 5.5e-10) |
| increment corr, T/u/v/q/ps, both loops | | 1.000000000000 |
| increment rel max, T/u/v | | 3e-7 to 7e-7 |

The gate is corr >= 0.999999 and a max difference within 1e-5 of the largest value, per variable and loop, and J(0) within 1e-8.

60 km, 5-day cycle with the production hybrid B (identical twin, x1.163842 global mesh,
Metal, from 2022-09-24 00 UTC). The nature run is a 120-hour free forecast. The control
(no DA) and the cycled run start from init + 1.5 K cos(2 lon) cos(lat) in theta.
- `var-cycle` runs 20 cycles of 6 hours on the restart route, with `--prune`.
- Each cycle assimilates 400 sondes (T, u, v, q), 4,000 aircraft (T, u, v) and 2,000
  surface pressures (seed 1218), with 2 x 15 DRPCG iterations.
- B is `kind: rda hybrid` with `beta_ens: 0.5`. The static part is `RdaB` (normalised),
  with stddev T 1 K, q 1e-3 kg/kg, u and v 2.5 m/s and ps 100 Pa. The ensemble part is
  `RdaEnsembleB` on 8 members: 6-hour forecasts from seeded 1 K RMS theta perturbations.
- A 3D-Var takes about 2.2 minutes and a 6-hour leg about 6 minutes.

Means over the 20 cycles (the last 5 cycles in brackets):

| | cycled O-B | control O-B | cycled O-A |
|---|---|---|---|
| sonde T (K) | 1.24 (1.40) | 1.31 (1.49) | 0.83 |
| sonde u (m/s) | 2.69 (3.13) | 3.54 (4.47) | 1.63 |
| sonde q (g/kg) | 1.1 (1.1) | 1.2 (1.3) | 0.9 |
| aircraft T (K) | 1.19 (1.32) | 1.29 (1.50) | 0.82 |
| station pressure (Pa) | 125 (124) | 180 (199) | 71 |

| background error vs nature | cycled, mean | control, mean | cycled, day 5 | control, day 5 |
|---|---|---|---|---|
| theta (K) | 1.29 | 1.75 | 1.72 | 2.32 |
| zonal wind (m/s) | 1.71 | 2.68 | 2.38 | 3.93 |
| meridional wind (m/s) | 1.66 | 2.41 | 2.34 | 3.80 |
| surface pressure (Pa) | 71 | 149 | 83 | 220 |
| qv (g/kg) | 0.5 | 0.7 | 0.7 | 1.0 |

- The cycle is stable. In cycle 1, J falls by 71 %. In cycles 2 to 20 it falls by 56
  to 60 %: from between 17,700 and 33,800 at the start to between 7,600 and 13,600.
- From the second cycle on, the cycled run's error against the nature run is below
  the control's at every time and in every variable. Its O-B is lower too, except
  for T at two times (cycles 7 and 8: aircraft 1.19 against 1.18 K, sonde 1.26
  against 1.25 K). The first background is the control itself.
- The error against the nature run still grows in both runs: theta from 0.76 K to
  1.72 K cycled, and to 2.32 K in the control. This is the twin's fast error growth;
  by day 5, cycling has cut it by about a quarter in theta and by about 40 % in wind.
- The analysis fits the observations closely (sonde T O-A 0.83 K), but it barely
  lowers the global theta error between the stations after cycle 1 (for example
  1.55 K before and after at 2022-09-28 00 UTC).
- An earlier run left out `stddev`, so RdaB took 1.0 for every variable. Its
  increments were about 1e-3 K, and the cycled run did worse than the control.
  `woof hex var` now refuses a `kind: rda` B without a stddev for every analysed
  variable.

### Hex 3D-Var and WOOF-RDA 4D-Var, one cycle and its forecast (H5d)

Both analyse the same regional case: a 3 km core, 250 km radius, IFS 0.1 degree background and hrrrv5 physics, with
WIS2 observations at 12 UTC (some held out) and at 15 UTC.
- WOOF-RDA 1.2.7: `woof rda run --engine 4dvar`.
- Hex: `woof hex var` with `RdaB` (normalised).
- Then three 3-hour hex forecasts run on the same mesh and boundaries: from the background and from each analysis.

| RMS | background | RDA 4D-Var | hex 3D-Var |
|---|---|---|---|
| analysis, assimilated sonde T (K) | 0.919 | 0.649 | 0.391 |
| analysis, assimilated AMV v (m/s) | 5.18 | 3.58 | 4.42 |
| analysis, assimilated station pressure (Pa) | 74.9 | 75.3 | 21.7 |
| analysis, held-out sonde T (K) | 1.113 | 1.123 | 1.108 |
| analysis, held-out sonde v (m/s) | 1.680 | 1.833 | 1.685 |
| 3 h forecast, 15 UTC sonde T (K) | 1.488 | 1.422 | 1.486 |
| 3 h forecast, 15 UTC sonde u (m/s) | 0.839 | 0.776 | 0.846 |
| 3 h forecast, 15 UTC aircraft v (m/s) | 1.663 | 1.692 | 1.655 |
| 3 h forecast, 15 UTC station pressure (Pa) | 92.0 | 94.0 | 92.4 |

- Hex 3D-Var fits the assimilated sondes, aircraft and station pressure more closely than RDA does. RDA fits the
  assimilated AMVs more closely.
- On the held-out sondes, hex 3D-Var stays within 0.5% of the background. RDA's analysis is further from the
  held-out sonde winds.
- At 3 hours, RDA's forecast is better for sondes (T 4%, u 8% better than the background forecast). Hex 3D-Var's
  forecast is within 1% of the background forecast's. Both are slightly worse for station pressure.
- Run times on an A6000: RDA 20 minutes and 11 GiB of GPU memory; hex 3D-Var 4.4 minutes and 0.5 GiB.

### Hex observations: UFO QC filters and Huber VarQC (H2c, opt-in)

`woof.hex.var.filters` ports the subset of UFO 1.13.0's filters that the
conventional lanes and GFS's AMV setup use, in binary32 as UFO computes them.
An obs space runs them only when its YAML entry lists `obs filters`; without
them nothing changes.

- Filters: `PreQC`, `Domain Check`, `BlackList`, `Bounds Check`,
  `Difference Check`, `Background Check` (`threshold`, `absolute threshold`,
  or a function absolute threshold), `Perform Action` and
  `ROobserror` (`GnssroRefNCEP`'s NCEP error model). Actions are `reject`,
  `inflate error` and `assign error`. `where` takes `minvalue`, `maxvalue`,
  `is_in`, `is_not_in`, `is_defined` and `is_not_defined`, with `and`/`or`.
  Any other filter, action or option is refused, not skipped.
- AMV obs functions: `Velocity`, `WindDirAngleDiff`, `SatWindsLNVDCheck` and
  `WindsSPDBCheck`; `Difference Check` also reads surface GeoVaLs (for GFS's
  "pressure below the surface" check).
- Stages follow OOPS and UFO: pre filters before GeoVaLs, prior filters on
  GeoVaLs, post filters on H(x) (or `defer to post`). Filters run at each
  nonlinear evaluation, and `apply at iterations` defaults to the first only.
  QC flags and the effective error persist across outer loops, as OOPS's
  `CostJo` keeps them. The QC manager's steps (missing values, failed H(x),
  missing error) and UFO's flag numbers are kept. `receipt.json` counts each
  space's flags.
- `varqc: {huber: 1.5}` (the threshold delta, in obs-error units) on an obs space (woof's own, opt-in, not
  in MPAS-JEDI): each outer loop reweights the error to
  sigma sqrt(max(1, |z| / delta)), z = d / sigma, from that loop's departures, and the
  nonlinear Jo reported is the Huber norm.

Gates (x1.2562, `tools/mpasjedi_oracle/dump_h2c.sh`, `tests/test_hex_var_h2c.py`;
`WOOF_MPASJEDI_H2C_DATA` and `WOOF_ENABLE_BUMP=1` enable the parity tests). The
lane is H3's with the ctest filters restored on Radiosonde, GnssroRefNCEP and
SfcCorrected, plus a Satwind space with GFS's AMV checks (bounds, speed,
inflation above 400 hPa, pressure below the surface, direction difference,
LNVD and the speed-dependent background check), 2 outer loops of 10
iterations, in exact mode.

| Check | Mac (host backend) | Gate |
|---|---|---|
| QC flags and effective errors, every obs space (EffectiveQC2/EffectiveError2) | equal | equal |
| nobs per evaluation (Radiosonde 974/972/972, GNSS-RO 1, Sfc 47, Satwind 92) | equal | equal |
| nonlinear Jo per obs space, every evaluation | 6.3e-16 relative | 1e-10 |
| increment of each outer loop and the analysis | 6.1e-11 relative to its maximum | 1e-10 |

The synthetic tests (filters one by one, the obs term's adjoint with filters,
the Huber minimum, QC carried across loops) run without the oracle data.

### Hex observations: RDA's surface operator (H2d, opt-in)

`woof.hex.var.rda_surface` is WOOF-RDA's global surface operator
(`_CompiledSurfaceOp`) as a hex 3D-Var obs operator. It is RDA's operator, not
MPAS-JEDI's, so there is no MPAS-JEDI oracle. An obs space uses it only when its
YAML names it:

```yaml
obs operator: {name: RdaSurface, gross check sigma: 8.0, station_altitude: stationElevation}
```

- Simulated variables, any subset: `stationPressure`, `airTemperature`,
  `specificHumidity`, `windEastward`, `windNorthward`. All read the lowest
  model level. Pressure is scaled hypsometrically by the station elevation
  minus the model surface height. Temperature and humidity add RDA's clipped
  2 m offsets and a lapse-rate term. Winds are scaled by RDA's 10 m factor.
- The factors come from RDA's `compute_surface_transfer_fields`. The 10 m
  wind, 2 m temperature, 2 m humidity (`q2`) and land mask (`xland`) are
  used when the background state has them; without them RDA's own defaults apply.
- The linear operator is RDA's `forward(linear=True)`: the offsets drop out and
  the factors stay at the background's values. Only the lowest level gets
  increments in the adjoint.
- The gross check (default 8 sigma, 0 = off) sets H(x) missing for a
  `stationPressure` or `airTemperature` row that departs from the observation
  by more than that many ObsErrors. It is about the state the term is built on.
- Without WOOF-RDA installed the operator is refused with an install hint.

Gate (`tests/test_hex_var_h2d.py`, CPU, synthetic): with observations at cell
centres, H(x), the TL, the adjoint and the gross-check masks equal RDA's
operator (k_nn=1) to 1e-12 relative. The obs term passes the dot-product test,
and a short 3D-Var run lowers Jo.

### Hex FGAT: 3D-FGAT and 4DFGAT (H6, opt-in, Python API)

`woof.hex.var.fgat` ports MPAS-JEDI's two FGAT cost functions from OOPS 1.13.0
(`CostFctFGAT`, and `CostFct4DVar` with the identity linear model). Each
observation is compared with the background trajectory at its own time: the
trajectory holds a state every model step `tstep` from the window start to its
end, and an observation goes to the slot whose sub-window
(t_k - tstep/2, t_k + tstep/2], clipped to the window (begin, end], holds it.
`read_obs_space` now keeps each location's time (`ObsSpace.times`).

- **3D-FGAT** (`HexFGAT(..., kind="3dfgat")`): the increment lives at the
  window midpoint, which must be a slot. The first outer loop's linear GetValues
  is taken about the midpoint state; later loops, and the final evaluation, are
  3D-Var at the midpoint, as in OOPS.
- **4DFGAT** (`kind="4dfgat"`): the increment lives at the window start and
  the identity model carries it to every slot; each slot's linear GetValues is
  taken about that slot's state. Every later loop needs a new trajectory from
  the updated start state: `runner(state, k)` returns it (MPAS-JEDI runs MPAS
  here). Without a runner, each slot's background has the increments added by
  `add_incr` (woof's own choice; the first loop is the same either way).
- `MpasStaticB(var_scaling=...)` is MPAS-JEDI's `MPASstatic` B: the identity,
  scaled per variable. In exact mode its inverse is a copy, as in MPAS-JEDI.

```python
from woof.hex.var.fgat import HexFGAT, Slots
slots = Slots.make("2018-04-14T21:00:00Z", "2018-04-15T03:00:00Z", 2700)
var = HexFGAT(geom, trajectory, B, spaces, slots=slots, kind="3dfgat", mode="exact")
```

3D-Var is unchanged. The CLI door takes it too (H6b, opt-in; without `cost type`
nothing changes):

```yaml
cost type: 3dfgat            # or 4dfgat; default 3dvar
tstep: 2700                  # slot spacing, seconds or PT45M
slot backgrounds: [bg.t0.nc, ..., bg.t8.nc]   # one file per slot, window start to end inclusive
covariance: {kind: mpas static, var scaling: {air_temperature: 0.25}}   # MPASstatic (or any other kind)
```

`background` defaults to the anchor slot (3dfgat: the window midpoint, so the
analysis is valid there; 4dfgat: the window start). The door has no model: 4dfgat
re-linearises about each slot background plus the increments through `add_incr`
after the first loop (the first loop is MPAS-JEDI's; its later loops rerun MPAS).
The receipt gains `cost_type` and `tstep_s`. Refused: `tstep` that does not divide
the window, a 3dfgat midpoint that is not a slot, a wrong number of slot files, FGAT
keys without a `cost type`. Gates: a constant trajectory gives the 3D-Var run through
the CLI (3dfgat's J to 1e-12, analysis to 1e-6; 4dfgat's first loop); and on the
ctests' observations, UFO filters and MPASstatic B the CLI is the Python API word
for word (`tests/test_hex_var_h6b.py`). The ctest arithmetic parity stays with the
dumped trajectories above: the oracle's `State::write` files differ from them
(Radiosonde Jo to 2%, GNSS-RO and surface more), so they gate the wiring only.

`linearisation: full` (opt-in; `ufo` is the default, and MPAS-JEDI's) minimises with
the derivative of each observation's nonlinear H(x) about its own slot's state
(`woof.hex.var.fulltl`), for 3D-Var, FGAT and 4DEnVar. UFO's linear operators hold
some things fixed: `VertInterp`'s weights and 10 m wind factor, `GnssroRefNCEP`'s
extrapolation temperature, the pressure increment `add_incr` makes, and in 3D-FGAT's
first outer loop (later loops are 3D-Var at the midpoint) every observation's slot state; `SfcCorrected` has no UFO linear operator. The full
form keeps them. It covers `VertInterp`, `Identity`, `GnssroRefNCEP` and
`SfcCorrected`, and refuses `RdaSurface` and `mode: exact`. The receipt gains
`linearisation`. It has no MPAS-JEDI counterpart: its gates are central differences of
the nonlinear operator (relative difference < 1e-6, second-order convergence) and dot
products < 1e-13 (`tests/test_hex_var_fulltl.py`). An obs space's `linear obs operator`
is not used, so locations only that operator lacks stay in Jo. QC masks, Huber weights and
horizontal stencils are still held within an outer loop.

### Hex 4D-Var's window model (H9, opt-in, Python API, CUDA)

`woof.hex.var.window.HexWindowModel` runs hex's v8.4.1 dynamical core and scalar transport in
binary32 over the time slots, from the background's MPAS fields at the window's start. Its
`run` gives the slots' states and, about that run, the compiled binary64 tangent linear and
adjoint of `woof.hex.ad.compiled` with the changes of variables between the analysis variables
and the core's prognostics: what `HexFourDObsTerm` takes as `model`, `start` and `at_slots`.

Limits: CUDA, or Metal with `WOOF_VAR4D_METAL=1` (experimental); global meshes only; no physics in the window (its slots are not the
full forecast's); every step's start state stays in host memory. The core runs without
horizontal mixing, which the forecast has on by default.

The core's monotonic limiter (on by default) makes the humidity response poorly linear. Of the
change over 1 to 2 h that a humidity increment causes, the tangent linear misses, on x1.2562:

| Humidity increment | Limiter on: humidity, temperature | Limiter off: humidity, temperature |
|---|---|---|
| smooth, 5% | 0.36 to 0.49 | below 0.01 |
| smooth, 0.5% | 0.19 to 0.23 | below 0.07 (binary32 rounding) |
| grid-scale noise, 5% | 1.5 to 2.4 | 0.01 |
| grid-scale noise, 0.5% | 0.7 to 1.0 | below 0.04 (binary32 rounding) |

Pressure and wind are missed by 0.02 to 0.03 for smooth increments and 0.16 to 0.28 for noise with
the limiter on. Temperature increments are predicted to a few percent either way. Humidity
increments larger than the humidity itself are not predicted. Give the background error a
humidity variance that falls with height, or turn the limiter off
(`config_monotonic: false`), which changes the window's forecast.

**Fast and strict numerics.** Each mode's adjoint is the transpose of its own tangent linear (3.6e-14 or
better on x1.2562), and for smooth increments its gradient matches differences of its own forecast to 0.3% or better.
The two adjoints can still differ in a few scalar values, by tens of percent of the largest, where
rounding decides whether the limiter's scale factor is at its 0 or 1 bound, or whether a transported value
is clipped at zero. Most of these are hydrometeors with a value of exactly zero, where the forecast's response to
an increase and to a decrease differs and neither adjoint is a good guide. Hydrometeors are not in the
control. The control's gradient, about each mode's own run, agrees to 0.2% of its largest value in temperature,
wind and surface pressure; one or two of 15,372 humidity values differ by about 10%.

There is no external oracle: MPAS-JEDI has no tangent-linear MPAS. The gates
(`tests/test_hex_var_window.py`) are finite differences and dot products of every change of
variables and of the window itself on x1.2562.

### Hex 4D-Var (H9, opt-in, CUDA)

`woof.hex.var.var4d.HexVar4D` is strong-constraint incremental 4D-Var: the control is the
analysis increment at the window's start, and each observation is compared with the
forecast at its own slot. `woof.hex.var.window.HexWindowModel` is the forecast: hex's
v8.4.1 dynamical core and scalar transport in binary32, with the compiled binary64
tangent linear and adjoint of `woof.hex.ad.compiled` about each outer loop's own run.

```yaml
cost type: 4dvar
background: mpasout.window-start.nc     # with w
tstep: 3600                             # slot spacing
window model: {dt: 600}                 # seconds, dividing tstep; config: {...} overrides the core's settings
linearisation: full                     # recommended: the inner loops then use the cost's own derivative
```

The analysis and increments are valid at the window's start. The receipt gains
`window_model` (its `dt_s` and settings), and for each outer loop `j_change` beside
`predicted_j_change`, the inner loop's own prediction; both are printed as the loop ends, and a
loop that raises J gives the warning `OuterLoopRaisedJ`. The covariance is any 3D kind (static,
NICAS, RDA).

Limits: CUDA, or Metal with `WOOF_VAR4D_METAL=1` (experimental); global meshes only; no physics in the window (its slots are not the
full forecast's); no digital filter or model-error term; every step's start state stays in
host memory. The core runs without horizontal mixing, which the forecast has on by default.
Refused: a background whose `xtime` is not the window's start, operators that read 2 m, 10 m
or skin fields (the core does not forecast them), `mode: exact`, ensemble covariances (use
`4denvar`) and `slot backgrounds`.

**J and the monotonic limiter.** The limiter (on by default, as in the forecast) does not answer to
grid-scale humidity increments as its tangent linear does (above), so later outer loops can gain
less than predicted, or raise J. An identical twin on x1.2562, two outer loops of 15 iterations,
uncorrelated B, humidity observed unless said, change of J in loop 2 (J is about 2,200; g^T B g / 2 bounds how far J ends above
its minimum):

| Humidity background error | Limiter | Predicted | Actual | g^T B g |
|---|---|---|---|---|
| a tenth of the humidity | on | -2.50 | +3.41 | 308 |
| a tenth of the humidity | off | -0.957 | -0.943 | 0.04 |
| uniform 1e-3 | on | -22.95 | -10.88 | |
| uniform 1e-3 | off | -4.93 | -4.06 | |
| uniform 1e-3, not observed | on | -11.24 | +0.21 | 17 |
| uniform 1e-3, not observed | off | -2.02 | -0.85 | 3.0 |
| none | on | -0.580 | -0.572 | 0.02 |

The uniform error is hundreds of times the humidity aloft, and there part of the gain is lost without
the limiter too, probably to the increments `add_incr` clips at zero (some 900 cells). In the first
two rows the analysis is closer to the truth than the background and than 4DFGAT's in temperature,
wind and humidity. With a humidity error scaled to the humidity,
`config: {config_monotonic: false}` lets the outer loops converge, at the price of a window
forecast without the limiter.

There is no external oracle. MPAS-JEDI has no tangent-linear MPAS, and WRFDA's 4D-Var is
another model's. The gates (`tests/test_hex_var_window.py`, `tests/test_hex_var_4dvar.py`)
are finite differences and dot products of every change of variables and of the window, the
gradient of the driver's own cost, equality with 4DFGAT for a window that stands still, and
an identical twin that must beat the background and 4DFGAT.

Gates (x1.2562, MPAS-JEDI's `3dfgat` and `4dfgat` ctests with `MPASstatic` B,
`tools/mpasjedi_oracle/dump_h6.sh`, `tests/test_hex_var_h6.py`;
`WOOF_MPASJEDI_H6_DATA` enables the parity tests, no BUMP needed). The dump
reads each model state MPAS-JEDI's forecast makes through an `LD_PRELOAD` shim
that only copies it, and checks that the run's test channel is the same without
the shim. Exact mode, on the Mac's host backend:

| Check | 3D-FGAT | 4DFGAT | Gate |
|---|---|---|---|
| Jo per obs space, Jb and nobs, every evaluation | below gate | below gate | 1e-10 relative |
| QC flags (EffectiveQC, last loop) | equal | equal | equal |
| increment of each outer loop | 2e-14 | 2e-14 | 1e-10 relative to its maximum |
| analysis fields | below gate (most 1e-15) | below gate (p for pressure; see below) | 1e-10 |

MPAS-JEDI's 4DFGAT analysis file is the start state of its final forecast,
after MPAS has diagnosed `pressure_base` again (2e-7 away from the background's).
Its `pressure_p` therefore differs from `add_incr`'s by 3e-6, so the 4DFGAT
check compares pressure through p against that forecast's first state.

### Hex EnVar: ensemble covariances and 3DEnVar (H7, opt-in, Python API)

`woof.hex.var.ensemble` gives hex 3D-Var an ensemble B. Any `HexB` drops into
`HexThreeDVar`, so 3DEnVar is 3D-Var with one of these:

- `EnsembleB(members, localization)` is OOPS 1.13.0's `EnsembleCovariance`
  (`covariance model: ensemble`), the MPAS-JEDI parity form. The perturbations
  are the members minus their mean (summed in member order, then times 1/N),
  and B dx = 1/(N-1) sum_m x'_m o L(x'_m o dx). Without a localisation it is the
  raw ensemble covariance. B^-1 is OOPS's GMRESR, which gives the nonlinear Jb
  that MPAS-JEDI prints. `read_member(path)` reads a member's analysis
  variables from an `EnsForCov`/`mpasout` file, as MPAS-JEDI's `ensemble`
  stream does.
- `NicasLocalization.from_file(nicas_local)` is the EnVar ctests'
  localisation: SABER's `BUMP_NICAS` with `multivariate strategy: duplicated`.
  One NICAS block is shared by every variable, so it also localises the
  cross-covariances, and the surface field sits on the bottom level. It is part
  of the `bump` opt-in (`WOOF_ENABLE_BUMP=1`; BUMP is CeCILL-C), as `NicasB` is.
- `RdaEnsembleB(mesh_xyz, members, ...)` is the production ensemble B
  (decision D4): WOOF-RDA's `HybridEnsembleB`, B = S S^T. Its localisation is
  fifth-order Gaspari-Cohn, horizontally on `n_loc_nodes` Fibonacci nodes
  (`L_h_km`) and vertically in levels (`L_v_levels`), with one localised weight
  field per member shared by all variables. WOOF-RDA builds the operator;
  S and S^T run through CuPy, on CUDA or on Metal through woof's facade, in
  float32 (`device=False` runs RDA's own NumPy binary64). On Metal the facade
  currently does the matmul and the gather on the host words.

```python
from woof.hex.var import ensemble as ens
members = [ens.read_member(f) for f in member_files]
B = ens.EnsembleB(members, ens.NicasLocalization.from_file("mpas_bumploc_nicas_local_000001-000001.nc"))
# production:
B = ens.RdaEnsembleB(ens.unit_xyz(geom["latCell"], geom["lonCell"]), members)
res = HexThreeDVar(geom, background, B, spaces).run((10, 10))
```

The CLI door takes it too (H7 door, below).

#### The CLI door: ensemble, 4DEnVar and hybrid (H7 door, opt-in)

`woof hex var` reads MPAS-JEDI's ensemble and hybrid shapes. Without these
keys nothing changes. 3DEnVar is `cost type: 3dvar` (the default) with an
ensemble or hybrid covariance, as in MPAS-JEDI; 4DEnVar is `cost type: 4denvar`.

```yaml
cost type: 4denvar            # 3D runs leave it out
subwindow: PT3H               # seconds or ISO duration (not tstep); slots at begin + k * subwindow
slot backgrounds: [mpasout.21.nc, mpasout.00.nc, mpasout.03.nc]   # one per slot, no `background` key
covariance:
  kind: hybrid                # ensemble | rda ensemble | hybrid | rda hybrid
  components:                 # OOPS HybridCovariance, weight: {value: w}
  - covariance: {kind: nicas, nicas: bump/bumpcov.nc, stddev: bump/stddev.nc}   # a 3D static B
    weight: {value: 0.5}      #   is duplicated in time for 4DEnVar (TimeDuplicatedB)
  - covariance:
      kind: ensemble          # OOPS EnsembleCovariance
      members:                # >= 2; a date template is expanded at the window midpoint (3D)
      - {filename: ens/mem01/EnsForCov.$Y-$M-$D_$h.$m.$s.nc}   # or at each slot time (4D);
      - {filename: ens/mem02/EnsForCov.$Y-$M-$D_$h.$m.$s.nc}   # filename: [a.nc, b.nc, c.nc] is one per slot
      localization: {kind: nicas, nicas: bump/bumploc.nc}      # optional; BUMP NICAS, bump opt-in
    weight: {value: 0.5}
```

- `kind: ensemble` is `EnsembleB` (`inflation value` optional);
  `kind: rda ensemble` is `RdaEnsembleB` (`options: {n_loc_nodes, L_h_km, L_v_levels, device, dtype}`).
- `kind: hybrid` is `HybridB`; any covariance kind is a component.
  `kind: rda hybrid` is the production form, `rda_hybrid_b(static, ensemble, beta_ens)`:
  `static:` an rda block, `ensemble:` an rda ensemble block, `beta_ens` (default 0.5).
- 4DEnVar writes `increment.loop<k>.slot<t>.nc` and `analysis.slot<t>.nc` per slot;
  `analysis.nc` is the midpoint slot's (the first when the midpoint is no slot) and is what
  `--bundle` takes. The receipt gains `cost_type`, `tstep_s` (the sub-window) and `covariance`.
- Refused: an ensemble with FGAT, a 3D covariance under `cost type: 4denvar`, `tstep` with
  4denvar (or `subwindow` without it), a `background` key with 4denvar, a wrong number of
  slot files or per-slot member files, fewer than 2 members, `weight: {increment: ...}`
  (field weights are not ported), a hybrid inside a hybrid, and stray keys.
- The bundle's `notes` key now carries the cost type's name (it was `3dvar` for FGAT runs too).

Gate: the CLI is the Python API word for word (every J, Jo, Jb, increment and
analysis bit) on the four H7 oracle lanes, and MPAS-JEDI's costs to 1e-10
(`tests/test_hex_var_h7door.py`; needs `WOOF_MPASJEDI_H7_DATA` and the bump opt-in),
and on the synthetic mesh for every kind that runs without them.

Gates (x1.2562, MPAS-JEDI's `3denvar_bumploc` ctest: 5 members, BUMP NICAS
localisation, UFO filters, 2 x 10 DRPCG; `tools/mpasjedi_oracle/dump_h7.sh`,
`tests/test_hex_var_h7_bump.py`, `WOOF_MPASJEDI_H7_DATA`; every input is a
file, so the dump runs the ctest's own code with no shim). Exact mode, on the
Mac's host backend:

| Check | 3DEnVar | Gate |
|---|---|---|
| J0 (first outer loop) | 4e-16 | 1e-12 relative |
| Jo per obs space, Jb, J and nobs, every evaluation | below gate | 1e-10 relative |
| QC flags (EffectiveQC, last loop) | equal | equal |
| increment of each outer loop | 2e-15, 1.2e-13 | 1e-10 relative to its maximum |
| total increment, analysis fields | below gate | 1e-10, 1e-12 |

`RdaEnsembleB` (`tests/test_hex_var_h7.py`, synthetic 642-cell mesh): S and
S^T are `HybridEnsembleB.forward` and `adjoint` word for word through the
variable map; the device pair (float32) is within 1e-5 of them; S^T is S's
adjoint to 1e-12 (binary64); and 3DEnVar on the device ends at the binary64
host run's J to 1e-4.

#### 4DEnVar (H7b, opt-in, Python API)

`woof.hex.var.envar.HexEnVar4D` is MPAS-JEDI's `cost type: 4D-Ens-Var` (OOPS
`CostFct4DEnsVar`). The window is cut into `subwindow`-long slots
(`fgat.Slots.make(begin, end, subwindow)`; slot k holds the observations in
`(t_k - subwindow/2, t_k + subwindow/2]`, clipped to the window). There is no
model: the background and the analysis are one state per slot, the increment
is one dx per slot, each observation's H and its linear GetValues are taken
about its slot's state and see only that slot's dx, and each outer loop adds
each slot's dx to that slot's state with `add_incr`. Jb is `CostJb4D`'s over
the slots.

4D states and increments are single dicts keyed `<variable>@<slot>`
(`varchange.join_slots`, `split_slots`, `slot_keys`), so the DRPCG loop,
QC over the loops and the nonlinear Jb are `HexThreeDVar`'s. Both ensemble Bs
take a slot axis when each member is a sequence of per-slot states:

- `EnsembleB`: perturbations about each slot's mean; OOPS's `Localization`
  without `time decay` sums x'_m o dx over the slots, localises once and gives
  the result to every slot, so (B dx)_t = 1/(N-1) sum_m x'_{m,t} o L(sum_s x'_{m,s} o dx_s).
- `RdaEnsembleB`: one control vector (one localised weight field per member)
  for the window, each slot's increment made with that slot's perturbations;
  S^T sums the slots. Slots share the localisation operator.

```python
from woof.hex.var.envar import HexEnVar4D
from woof.hex.var.fgat import Slots
members = [[ens.read_member(f) for f in member_slot_files] for member_slot_files in files]
B = ens.EnsembleB(members, loc)
var = HexEnVar4D(geom, slot_backgrounds, B, spaces, slots=Slots.make(begin, end, 10800))
res = var.run((10, 10)); analyses = var.slot_states(res.state)
```

Gates (MPAS-JEDI's `4denvar_bumploc` ctest, 3 slots of PT3H, 5 members, run on
one task with `parallel subwindows: false`; same files and test module as
3DEnVar). Exact mode, on the Mac's host backend and on pb:

| Check | 4DEnVar | Gate |
|---|---|---|
| J0 (first outer loop) | equal | 1e-12 relative |
| Jo per obs space, Jb, J and nobs, every evaluation | 1.7e-15, 1.1e-15, 1.4e-15 | 1e-10 relative |
| QC flags (EffectiveQC, last loop) | equal | equal |
| increment of each outer loop, every slot | 5.6e-16, 3.4e-14 | 1e-10 relative to its maximum |
| total increment, analysis fields, every slot | 8.6e-15, 9.1e-13 | 1e-10, 1e-12 |

The 4D `RdaEnsembleB` is checked against one 3D `RdaEnsembleB` per slot and
on the device (float32 within 1e-5 of binary64).

#### Hybrid B (H7c, opt-in, Python API)

`woof.hex.var.hybrid` gives hex 3D-Var and 4DEnVar a static plus ensemble B:

- `HybridB([(w1, B1), (w2, B2), ...])` is OOPS's `HybridCovariance` with
  `weight: value` components: B dx = sum_j w_j B_j dx, in component order, with
  GMRESR for B^-1. Components cover the same (3D or 4D) variables.
- `TimeDuplicatedB(B3, n_slots)` makes a 3D static B a 4D one, as SABER's
  `time covariance: multivariate duplicated` (its default) does: each slot's
  outer blocks' adjoints, the slots summed, the central block once, the result
  given to every slot, then each slot's outer blocks. A `NicasB` keeps its
  StdDev (and balance) blocks per slot; any other B is the central block.
- `rda_hybrid_b(static, ensemble, beta_ens=0.5)` is the production hybrid:
  WOOF-RDA's static `RdaB` and `RdaEnsembleB`, weights `1 - beta_ens` and
  `beta_ens` (the covariance of RDA's `GlobalHybridControlTransform`); a 3D
  static is duplicated in time for a 4D ensemble.

```python
from woof.hex.var.hybrid import HybridB, TimeDuplicatedB, rda_hybrid_b
B = HybridB([(0.5, bm.NicasB.from_files(bumpcov, stddev)), (0.5, ens.EnsembleB(members, loc))])  # parity
B = rda_hybrid_b(bm.RdaB(init_nc, stddev=sd), ens.RdaEnsembleB(xyz, members))                   # production
```

Gates (MPAS-JEDI's `3dhybrid_bumpcov_bumploc` and `4dhybrid_bumpcov_bumploc`
ctests: 0.5 x univariate BUMP NICAS in StdDev + 0.5 x the localised ensemble;
same files and test module). Exact mode, Mac host and pb:

| Check | 3D hybrid | 4D hybrid | Gate |
|---|---|---|---|
| J0 (first outer loop) | 2.9e-16 | equal | 1e-12 relative |
| Jo per obs space, Jb, J, every evaluation | 1.7e-15, 2.1e-15, 1.4e-15 | 3.5e-16, 2.0e-15, 2.5e-16 | 1e-10 relative |
| QC flags (EffectiveQC, last loop) | equal | equal | equal |
| increment of each outer loop (every slot) | 1.6e-16, 2.7e-14 | 4.6e-16, 6.6e-14 | 1e-10 relative to its maximum |
| total increment, analysis fields | 1.1e-14, 1.6e-13 | 1.3e-14, 4.5e-13 | 1e-10, 1e-12 |

## Not yet

- Radar and GOES (plan sections 6-11).
- `cv_options` other than 5.
- FGAT with outer loops or PREPBUFR observations.
- WRFDA's `A2C`; `cloud_cv_options = 1`; pseudo-observations of `p`, `tpw`, `ztd` and `ref`.
- 4D-Var: the multi-resolution driver's outer loops
  (`multi_inc` with `max_ext_its > 1`), and binomial checkpoint schedules
  for long windows. The window's checkpoint policy is `WindowModel(checkpoint=)`
  (docs/dev/WRFDA-4DVAR-PLAN.md section 6).
- Nested domains.
- Hex meshes: UFO filters beyond H2c's subset, bias correction, radiances,
  4D-Var with a linear model, and the hybrid
  (plan items H4 onwards); BUMP files written for several MPI tasks, NICAS's
  multivariate strategies, and vertical-balance interpolations other than BUMP's
  default nearest point.
