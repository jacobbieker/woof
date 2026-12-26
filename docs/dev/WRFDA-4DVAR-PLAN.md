# WRFDA 4D-Var (`var4d`) on woof: plan

Status (2026-11-27): 4D.1 (`transfer4d.py`, #737), 4D.2
(`FourDObsTerm`, `IdentityModel`, `analyse(var4d=)`, #741) and 4D.3
(`WindowModel`, #742) are merged. 4D.3b makes `WindowModel` advect `g_qv`
on a moist window (`moisture="advect"`). 4D.4 adds outer loops
(`outer4d.py`, `Var4D.nl_model`, `WindowModel.relinearise`) and `woof var
--4dvar` (identity TL, one loop); its L2-style OSSE passes. The 4D.4 L1
gate passes to tolerance on pb, for one and two outer loops. It needed
WRFDA's boundary-table perturbation (`WindowModel(lbc="wrfda")`,
var4d_lbc off) and the loop's table update. The QC carry is measured at
no effect on L1 and is not ported. `var_scaling(it)` defaults to 1, which
is the identity. The 4D.4 gate narrowed L1 to `damp_opt 0`, `emdiv 0` and
`moist_adv_opt 0`. Since #884-#889, L1 runs WRF's default dynamics
(2026-11-28): `J0` and the final `J` agree to 8e-4 in both loops, and the
increments correlate to 0.9998 (docs/var.md). `L1_NARROW=1` restores the
narrowed lane. It is not word for word, because WRFPLUS's trajectory cannot
be read out of this build. The checkpoint policy and its G3 receipt are
section 6 (2026-11-28). 4D.5 (L0) is unblocked (2026-11-28): the window
runs WRFPLUS's simplified physics (`Window(physics="wrfplus")`) about a
woof full-physics forecast; see "4D.5 (L0)" for its gate.
It is the
second half of V5 in
[WRFDA-3DVAR-PLAN.md](WRFDA-3DVAR-PLAN.md) section 7 (V5.2 and the
differentiable plan's P4.2). The model TL/AD is P3a's
(`woof/grad/wrfplus/window.py`, #718; see
[P3A-WRF-DRYCORE-ADJOINT.md](P3A-WRF-DRYCORE-ADJOINT.md)). Interface
requests to P3a go through the coordinator. This lane does not edit
`woof/grad/wrfplus`.

4D-Var is opt-in, like FGAT, and the 3D-Var defaults do not change. The
first deliverable is the tutorial case agreeing with WRFDA 4.7.1 plus
WRFPLUS 4.7.1.

## 1. What WRFDA 4.7.1 does with `var4d = .true.`

Sources: `var/da/da_main/da_solve.inc`, `da_minimisation/da_transform_vtoy.inc`
(and `_adj`), `da_transfer_model/da_transfer_xatowrftl{,_adj,_lbc,_adj_lbc}.inc`,
`da_transfer_model/da_transfer_wrftltoxa{,_adj}.inc`, `da_4dvar/da_{nl,tl,ad}_model.inc`,
`da_4dvar/da_4dvar_io.inc`.

- **Window and bins.** `var4d_bin` must divide `time_window_max -
  time_window_min`, and `time_step` must divide `var4d_bin`.
  `num_fgat_time = window / var4d_bin + 1`. The tutorial has a 6-h window
  and 3600-s bins, which gives 7 slots. The slot edges come from
  `da_get_time_slots` exactly as for FGAT: a half-width first and last slot,
  with slot `n` centred on `tmin + (n-1) var4d_bin`. The analysis time is
  the window start. The tutorial's `analysis_date` is `time_window_min`, so
  the analysis is a wrfinput valid at the start of the window. This avoids
  FGAT's `START_DATE` limitation for the bundle.
- **Observation binning** is FGAT's: one `obNN.ascii` per slot, `plocal`
  per type, and `ntotal` carried across slots. woof already has this:
  `woof.da.var.fgat.read_obs_ascii_fgat` and `slot`/`concat`.
- **Nonlinear trajectory.** Each outer loop, `da_nl_model(it)` runs WRF
  over the window from the current state with the namelist's full physics.
  For `it > 1` the state is the updated analysis: `da_solve` copies
  `grid` into `model_grid`, the lateral boundaries included. With
  `trajectory_io = .true.` the trajectory is kept in memory, every time
  step. The slot states (`nl_d01_<date>`) are the per-slot first guesses
  that `da_get_innov_vector` reads, through the FGAT path.
- **Inner loop, `y = H' M' U v`** (`da_transform_vtoy`, var4d branch):
  1. `da_transform_vtox` gives `xa` at the window start. The hybrid's
     `vpatox` is added when `be%ne > 0`.
  2. `da_transfer_xatowrftl` maps `xa` (A-grid, WRFDA variables) to the WRF
     TL state (C-grid):
     - `g_qv = q'/(1-q_b)^2`;
     - `g_mu` from `psfc'` and the column `qv'`;
     - `g_p` by hydrostatic integration down from the top;
     - `g_t = (t0+t_2)(t'/t_b - kappa p'/p_b)`;
     - `u, v` averaged A to C, with `(3a-b)/2` at the domain edges;
     - `w` copied;
     - hydrometeors per `cloud_cv_options`;
     - `g_ph_2 = 0`.

     It then calls `da_transfer_wrftl_lbc_t0`/`da_transfer_xatowrftl_lbc`
     for the boundary perturbation.
  3. `da_tl_model` runs the WRFPLUS TL over the window. It uses simplified
     physics, set from the namelist:
     - `mp_physics_ad` (Registry default 99, warm rain);
     - `bl_pbl_physics = 98` and `cu_physics = 98` if the original physics
       was non-zero;
     - radiation and surface layer off;
     - `ifsnow = 1`, `icloud = 0`.

     It writes `tl_d01_<date>` every `var4d_bin`.
  4. For each slot `n`, last to first:
     - `da_read_basicstates` makes `xb` the slot's NL state;
     - `da_transfer_wrftltoxa` (the inverse map, linearised about *that*
       slot's `xb`);
     - `da_transform_xtoxa`;
     - `da_transform_xtoy` on the slot's reports `plocal(n-1)+1 .. plocal(n)`.

  So both `H'` and the transfer are linearised about the slot's trajectory
  state. In FGAT they are linearised about the analysis time's state. This
  is the one difference in the observation side.
- **Adjoint** (`da_transform_vtoy_adj`) is the exact reverse:
  1. for each slot, `xtoy_adj`, `xtoxa_adj` and `wrftltoxa_adj`, which
     give the adjoint forcing at that bin;
  2. `da_ad_model`, with the same simplified physics, sweeps back
     through the window, adding each bin's forcing;
  3. `xatowrftl_adj`;
  4. `vtox_adj`.
- **Outer loops.** Each outer loop re-runs the NL model from the updated
  state and recomputes the innovations, so `H` and `M` are both
  relinearised. The increments are kept: the grid carries them, unlike
  FGAT's re-read of `fgNN`. The minimiser (`da_minimise_cg`/`_lz`) and
  `J = Jb + Jo` are unchanged. `Jo` sums over all slots.
- **Not in scope for the first port** (refused by name):
  - `var4d_lbc` (the boundary control at the window end, `x6a`);
  - `jcdfi_use` (the digital-filter constraint; ported since, 4D.6.A6);
  - `use_rainobs`/`var4d_bin_rain`;
  - radiances under var4d;
  - `multi_inc` (since ported: 4D.6.A7);
  - `var4d_detail_out`.

**Quirk to keep word-exact, with an opt-in correction:**
`da_transfer_xatowrftl` sets `g_ph_2 = 0` while perturbing `g_mu` and `g_p`.
The initial TL state is therefore not in hydrostatic balance, and the TL
model's first steps adjust it. The default reproduces this. The opt-in
`transfer="balanced"` would integrate the TL hypsometric relation for
`g_ph`.

**The mu halo at a specified window's start (`WindowModel(halo_start=)`):**
WRFPLUS's `start_domain` resets the primal `mu_2` halo to the edge row at
each window's start. Its TL `g_start_domain_em` calls `g_set_physical_bc2d`
(`wrftladj/start_em_tl.F:706`, `module_bc_tl.F`), which copies `g_mu`'s
edge row into the halo. woof's window carries the halo of the forecast it
starts from. On a warm specified window the two bases therefore differ.
The default, `halo_start="wrfplus"`, matches WRFPLUS: the primal halo
(`model.HALO`) is reset to `mup`, and the TL halo is seeded from `g_mu`
(`wrfda_tl_start(..., specified=True)`). `halo_start="carried"` keeps woof's
carried halo and starts the TL halo at zero. A cold start, or a periodic
domain, is the same under both.

## 2. How it maps onto woof

| WRFDA | woof |
|---|---|
| `da_get_time_slots`, `plocal`, ob per slot | `woof.da.var.fgat` (exists) |
| per-slot innovations against `nl_d01_<date>` | `fgat.innovations_fgat` against the trajectory's slot states (exists) |
| `da_transfer_xatowrftl` (+ `_adj`) | new `woof/da/var/transfer4d.py`: `xa_to_tl(xa, xb0, base0)` / `_adj` |
| `da_transfer_wrftltoxa` (+ `_adj`) | same module: `tl_to_xa(dx_n, xb_n, base_n)` / `_adj` |
| `da_tl_model` / `da_ad_model` | P3a `Window.tl(dx0, save_at=bins)` / `Window.ad(forcing={bin: ...})` |
| per-slot `H'` about the slot's `xb` | `obsop_wrfda` terms built per slot from that slot's `xb` (the FGAT path builds them all from `xb` at the analysis time) |
| `J`, CG, Lanczos | `VarCost` and `minimise` unchanged |

**The seam** is one `ObsTerm`, `FourDObsTerm` (d, err, mask, tl, ad,
jo_split), so `VarCost` itself does not change:

- `tl(xa)`:
  1. `dx0 = xa_to_tl(xa)`;
  2. `Window.tl(dx0, save_at=bins)`;
  3. for each slot, `tl_to_xa`, then that slot's `H'`;
  4. concatenate in slot order.
- `ad(y)`: slot by slot, `H'^T` and `tl_to_xa_adj` give `forcing[bin]`.
  Then `Window.ad(forcing=...)` and `xa_to_tl_adj`.
- The `Window` holds the trajectory. Its `forward` is run once per outer
  loop. Bin `n` is state `k_n = (n-1) var4d_bin / time_step`.
- `analyse(..., var4d=Var4dConfig(bin_s, window))` is the Python door.
  `woof var --4dvar --var4d-bin` follows only after the oracle gates pass.

## 3. What P3a must still provide

Via the coordinator. They are listed in the order the oracle lanes
(section 4) need them. Where they stand (2026-11-26): 1 is
`Window.forward(trajectory=)`; 2 is `wrfda_tl_start` and
`Window.tl(partial=True)`; 3 is the specified window (#743); 4 is the moist
window (qv, qc, qr, mp_physics 0), which `WindowModel(moisture="advect")`
uses; 5 is the diff_opt 1 / km_opt 4 binding (dry merged, the moist rows in
#825); 6 is not started; 7 holds on CUDA, and a Metal 4D-Var analysis is
refused (no binary64 there; PERF-QUEUE has the follow-up).

1. **The trajectory comes from outside the window.** WRFPLUS linearises
   about the NL run's states, read every time step (`auxinput6`). That run
   has full physics. P3a's `Window` linearises about its own dry rerun. For
   comparison with WRFDA, `Window` needs a mode that takes the base state
   per step from a supplied trajectory: a woof forecast with physics, or
   for isolation, WRF's own states. Without that mode only the
   identity-model and adiabatic lanes can agree with WRFDA.
2. **A cold TL start.** WRFDA gives the TL its prognostics (`g_u, g_v, g_w,
   g_t, g_mu, g_moist`) plus `g_p`, with `g_ph = 0`, and zeroes `g_al`/`g_alt`.
   `Window.tl` takes all of `STEP_INPUTS` (`p, al, alt, p_pert, muts`
   included). Needed: either the meaning of a dx0 whose diagnosis entries
   are zero or given, or a `diagnose_tl` helper. Also needed: which arrays
   carry `g_p` and `g_mu`, `mup` against `muts`.
3. **Specified lateral boundaries** (`spec_bdy_width = 5`, relaxation zone)
   in TL/AD, with the boundary perturbation that `da_transfer_wrftl_lbc_t0`
   sets and zero tendency (`var4d_lbc = .false.`). The tutorial is a
   regional domain. Map factors are listed as covered in `model.py`'s
   docstring; please confirm.
4. **Moisture.** Needed: `qv` (and `qc`/`qr` when `cloud_cv_options >= 1`)
   as TL state, the moist coupling in the dynamics, and scalar advection of
   the moist arrays. This gives an *adiabatic moist* TL/AD: physics-free,
   but moist. It is enough for oracle lane L1.
5. **Mixing:** `diff_opt = 1`, `km_opt = 4` TL/AD. The tutorial uses it.
   Lane L1 can switch it off, but L0 cannot.
6. **WRFPLUS's simplified physics** TL/AD: `mp_physics_ad = 99` (warm
   rain), `bl_pbl_physics = 98` (surface drag) and `cu_physics = 98`. This
   comes last. Only the full-tutorial lane L0 needs it.
7. **binary64** (`Window(dtype=np.float64)`, as now) on CUDA. A Metal port
   of the window comes later.

## 4. The oracle case

The **WRFDA 4D-Var tutorial case**:

- testdata `WRFDAV3.9-testdata`, 2008-02-05;
- window 12-18Z, `var4d_bin = 3600`, 7 slots;
- `ob01..ob07.ascii` hourly;
- the tutorial's cv5 `be.dat`;
- `rc/2008020512` wrfinput/wrfbdy;
- `namelist.input.4dvar`.

Build on pb, in `wrf-oracle:u2404`:

1. WRFPLUS 4.7.1 (`./configure wrfplus`, `./compile wrfplus`, r8).
2. WRFDA 4.7.1 with `./configure 4dvar` and `WRFPLUS_DIR`, plus the dump
   hooks of `WRFV4.7.1-dump` (`woof_dump_iv`, `woof_dump_u`).
3. New dumps: `xatowrftl` in and out, `tl_d01_<date>` per bin, and the
   adjoint forcing per bin.

The script is `tools/wrfda_oracle/run_4dvar.sh`, written as
`run_fgat.sh` was.

The lanes:

| lane | WRFDA namelist | needs from P3a | checks |
|---|---|---|---|
| L-id | `enable_identity = .true.` (WRFPLUS `&perturbation`: TL/AD are the identity) | nothing | binning, per-slot `H'` about the slot's `xb`, transfer and its adjoint, J0, iterations, J final, increments |
| L2 | none (woof-only OSSE) | nothing new (dry, periodic) | dot product and Taylor tests through `Window`; 4D-Var beats FGAT/3D-Var on a dry periodic case with synthetic obs |
| L1 | adiabatic: `mp_physics = 0`, `cu/bl/ra/sf_sfclay = 0`, `diff_opt = 0` | 1-4 | TL/AD per bin against `tl_d01_<date>`; full minimisation |
| L0 | the tutorial as shipped | 1-6 | J0 / iterations / J final; increments (O7 criteria) |

The gates (GV6) follow GV5:

- QC identical;
- innovations to 1e-10;
- J0 to 1e-12;
- the same iteration count;
- final J to 1e-12;
- increments to max|d|/rms 1e-4 with correlation >= 0.999999.

The trajectory comes from WRF's own NL states until woof's forecast is
shown to agree with them. The innovation gate then isolates the DA side.
It does not depend on how closely woof's forecast reproduces WRF.

## 5. PRs

1. **4D.0**: the oracle build and `run_4dvar.sh`, lanes L-id and L1 (and L0
   once built). No woof code.
2. **4D.1**: `transfer4d.py` (`xatowrftl`, `wrftltoxa` and their adjoints,
   with the `g_ph = 0` default plus the opt-in balanced `g_ph`).
   Dot-product tests, and word agreement with the L-id dumps.
3. **4D.2**: `FourDObsTerm` with a pluggable model (the identity first),
   per-slot `H'`, and the `analyse(var4d=...)` door. Gate: L-id.
4. **4D.3**: coupling with P3a's `Window`. The L2 OSSE first; then L1 once
   P3a items 1-4 land.
5. **4D.4**: outer loops (NL rerun from the updated analysis), `woof var
   --4dvar`, docs/var.md, README. Gate: L1 with `max_ext_its = 2`.
6. **4D.5**: L0. Unblocked: the simplified physics' TL/AD is in the
   window (see "4D.5 (L0)" below).

**Refused throughout:**

- rain and radiance obs under var4d (`var4d_lbc`: 4D.6.A5; `jcdfi_use`: 4D.6.A6);
- `multi_inc` (ported since: 4D.6.A7);
- a first-guess time other than the window start;
- a `var4d_bin` that does not divide the window, or that is not divisible
  by the time step.

The bin rules are WRFDA's own errors, refused with the same remedy.

## 6. Trajectory checkpointing and the G3 receipt

**Policy** (`WindowModel(checkpoint=...)`, `woof/da/var/window4d.py`).
WRFPLUS keeps the nonlinear run's state at every time step in memory
(`trajectory_io = .true.`) and rebuilds each step's tape inside its
adjoint step (`solve_em_ad`'s recompute into `adBuffer`). P3a's window
already works this way (`Window(checkpoint_every=1)`; P3A plan section 3).
The policy picks how many step-start states the window keeps:

| `checkpoint` | states kept | AD recompute | memory, tutorial window (90x60x41, 60 steps, binary64) |
|---|---|---|---|
| `"all"` (WRFPLUS's) | every step's | each step once, taped | 1.23 GB |
| `"slot"` | one per slot, plus one slot's states during the AD | each step twice (once untaped, once taped) | 0.12 GB stored, 0.31 GB peak |
| int `c` (divides `var4d_bin / time_step`) | one every `c` steps | as `"slot"` | between the two |

- `None` (the default) keeps the window's own `checkpoint_every`. That is 1
  unless the caller set it, so the default behaves as `"all"`.
- The TL needs only state 0, because it advances the base with the
  perturbation.
- Every policy gives the same gradient to the word. The recompute is the
  same base build (`model.step_base`).
  `test_real_window_checkpoint_policy_is_word_exact` pins this on the host.
- An outer loop whose rerun is the window's own model passes
  `Trajectory.start` (the rerun's start state). `relinearise` then reruns
  the window from it under the policy.
- A rerun handed over as per-step states (`Trajectory.states`, for example
  a forecast with physics) is held in full. The window cannot rerun a base
  it did not run.
- `WindowModel.checkpoint_report()` gives the stored and peak states, their
  bytes, and the untaped steps each AD reruns.

**Why `"all"` is the recommended policy** (and what the L1 harness and
the receipt use). It is the simplest policy that meets G3, and the
cheapest. At the tutorial's size its memory (1.2 GB) is far below
the A6000's 48 GB and the Mac's unified memory. `"slot"` cuts the stored
states tenfold and the AD's peak about fourfold, for one more forward step
per step, which costs about 1x the
forward window per AD. Binomial (revolve) schedules for long windows remain
P4.1's `woof/grad/checkpoint.py` and are not needed here.

Storing the whole window's tape instead would make each AD a pure sweep.
The 8a/8b measurement puts that sweep at 3.3x where the full adjoint step
costs 4.8x, in binary32. But the tape is about 80 fields per step (about
145 MB per step at the tutorial size in binary64, 8.7 GB per window), and
it needs a new mode in `woof/grad/wrfplus/window.py`, which this lane does
not edit. It is the next lever if G3 must be met against the binary32
forecast (below).

**G3 receipt** (`python -m tools.var4d_g3_receipt`; 2026-11-28).

- Medians of 3 interleaved repeats, after a warm-up repeat. Each row
  reads back one value of every output array, so Metal's lazy arrays are
  evaluated. Ranges are two runs.
- The window: P3a's `Window` over 60 steps of a moist ridge case at the
  tutorial's 90x60x41, with 7 slots 10 steps apart.
- The rows are:
  - the forward window (the base-only build, in the window's precision);
  - the TL with all slots saved;
  - the AD forced at every slot, under each policy.
- pb A6000, card idle (`run_idle.sh`: no other compute app, under 10%
  utilisation for 60 s).
- Metal: M-series, binary32 only (Metal has no binary64). The host CI run
  of another worker was using the CPU at the time.

| backend, precision | TL / forward | AD `all` / forward | AD `slot` / forward | AD `all` / woof binary32 forecast |
|---|---|---|---|---|
| CUDA binary64 | 1.24-1.26 | 2.70-2.72 | 3.65-3.66 | 12.5-13.5 |
| CUDA binary32 | 1.10-1.11 | 2.81-2.84 | 3.57-3.65 | 5.3-6.0 |
| Metal binary32 | 1.40-1.58 | 2.95-3.23 | 3.85-4.15 | 3.9-4.0 |
| CUDA binary64, 200x200x49, 12 steps | 1.11 | 2.48 | 3.32 | 24.8 |
| CUDA binary32, 200x200x49, 12 steps | 1.60 | 3.80 | 4.64 | 5.57 |

`WindowModel` on lane L1's real window measures one inner iteration's
model cost:

- the window: 89x59x40 mass points, specified, moist, binary64, CUDA;
- the TL and AD include the host transfers and the boundary-table maps;
- against the forward window, the TL is 1.56x;
- the AD is 3.35-3.36x under `"all"` and 4.25x under `"slot"`.

The L1 gate itself (`tests/_var4d_l1.py`, two outer loops, the second
relinearised through `Trajectory.start`) gives the same `minimize_cg` lines
and increments to the word under `WOOF_L1_CHECKPOINT=all` and `slot`
(pb, lane `l1x2`, the narrowed 4D.4 lane). They match #883's numbers. Each run takes about 12
minutes.

**Verdict.**

- Against the forward window in the same precision, the TL (1.1-1.6x) and
  the AD (2.5-3.8x under `"all"`) are inside G3's ~5x on every backend.
- Against woof's binary32 forecast, the forward step that P3a's G3 rows
  divide by, the result depends on the precision:
  - the binary32 window: 3.9-4.0x on Metal and 5.3-6.0x on CUDA, which is
    about G3's 5x and a little over on CUDA. At these sizes the CUDA
    forecast step (6 ms) is launch-bound, so the CUDA ratio moves between
    runs;
  - the binary64 window, which 4D-Var requires (`WindowModel` refuses
    binary32, because the minimiser needs adjointness to 1e-12): 12-25x on
    the A6000, whose fp64 rate is 1/32. The forward window alone is already
    4.6-10x the binary32 forecast.
- G3's per-step rows (P3A plan 8b) are unchanged by this lane.
- **Decision (user, 2026-11-28): G3 is measured against the
  same-precision forward window, not woof's binary32 forecast.** G3
  therefore passes on every backend. The binary32-forecast ratios above
  are kept as a record; storing the tape or a binary32 TL/AD are not
  pursued for G3.

## Receipts at `wrf_481` (2026-12-03)

The window follows `mu_relax_generation` / `diffusion_generation` (#1041, #1045), and the
receipts are recorded for both generations. The `wrf_471` receipts keep their
pins and are re-run on current main here (the 2026-11-28 numbers above stay as recorded); `tests/_var4d_l1_case.py`, `tests/_var4d_osse.py` and `tools/var4d_g3_receipt.py`
take the generation from `WOOF_VAR4D_GENERATION` (G3: `--generation`), default `wrf_471`.
`tests/test_var_outer4d.py` runs the L1 and OSSE gates in both.

- pb A6000, binary64, lane `l1x2` (the narrowed 4D.4 lane's run directory, WRFDA 4.7.1 as
  the oracle), two outer loops, 36 CG iterations per loop in both generations:

| woof, loop | quantity | `wrf_471` | `wrf_481` | WRFDA 4.7.1 |
|---|---|---|---|---|
| 1 | J0 | 60582.758 | 60564.665 | 60557.169 |
| 1 | abs(grad J0) | 2002.034 | 1998.119 | 1998.476 |
| 1 | final J | 35712.308 | 35718.460 | 35672.881 |
| 2 | J0 | 43933.475 | 43933.807 | 43933.225 |
| 2 | abs(grad J0) | 1193.655 | 1191.955 | 1205.397 |
| 2 | final J | 39012.680 | 39018.494 | 39012.415 |

  Both generations meet the L1 tolerances unchanged; the dot-product check is 1.5e-15
  (`wrf_471`) and 1.7e-15 (`wrf_481`). The held MU relaxation moves J0 by 3e-4 in
  loop 1 and the final J by 1.7e-4. The increments correlate with WRFDA's to at least
  0.99947 (`wrf_471`) and 0.99931 (`wrf_481`) over every field, with rms ratios within 0.5%.
- The periodic OSSE has no boundary relaxation and `diff_opt 0`, so it does not depend on the
  generation: the two records are identical to 1e-15 (J 214.713 to 11.421 to 11.682).
- G3 (the window, 90x60x41, 60 steps) on the A6000, card idle, ratio to the forward window
  (TL / AD `all` / AD `slot`): binary64 1.23 / 2.61 / 3.57 (`wrf_471`) and 1.25 / 2.69 / 3.59
  (`wrf_481`); binary32 1.37 / 3.49 / 4.41 and 1.14 / 2.71 / 3.32. `WindowModel` on lane
  L1: 1.59 / 3.07 / 3.98 and 1.59 / 3.11 / 5.17 (one run each; the `slot` AD ratio differs most). The `wrf_471` row is a re-run on current
  main, not the 2026-11-28 table's numbers.
- G3 on Metal (M-series, binary32 only, one job under the Metal lock, 2026-12-04), ratio to
  the forward window (TL / AD `all` / AD `slot`): 1.54 / 3.26 / 4.13 (`wrf_471`) and
  1.57 / 3.26 / 4.22 (`wrf_481`); the binary32 forecast ratio of the window's forward is 0.65
  and 0.63. Every row is inside G3's ~5x against the same-precision forward window, in both
  generations.

## 4D.5 (L0) (2026-11-28)

**Status: unblocked.** Items 1-5 below are ported, and item 6 is the
L0 harness:

- `woof/grad/wrfplus/mkessler.py`, `sfcdrag.py` and `ducu.py`: the three
  schemes' TL and AD, each on a linear tape, so the AD is the TL's
  transpose. Each agrees with WRFPLUS 4.7.1's Fortran in binary64 to
  about 1e-15 (NL, TL and AD; `tools/wrfplus_oracle`, the
  `tests/data/wrfplus/*.npz` fixtures).
- `woof/grad/wrfplus/physics.py`: WRFDA's physics swap on a RunConfig
  (`wrfplus_physics`) and two step composites. The first is rk_step 1's
  `g_phy_prep`, the drag and DUCU drivers, `calculate_phy_tend` and
  `update_phy_ten`, into the held rows. The second is the post-RK
  `g_moist_physics_prep_em`, `G_MKESSLER`, `mp_zero_out` (`zero_outb`, then
  `zero_outa`) and `g_moist_physics_finish_em`. `model.py` adds
  `rk_addtend_dry`'s heating on every stage, and runs `calc_p_rho_phi`
  again after the microphysics, as `solve_em` does.
- `Window(physics="wrfplus")` (also `step_geometry` and `run_state`) takes
  the forecast's RunConfig. `physics=None`, the default, still refuses
  any physics.
- Still refused: `mp_physics 98`, `mp_zero_out_all`, `no_mp_heating`,
  `gwd_opt` with the drag, non-specified domains and `use_theta_m`.
- The L0 harness is `tests/_var4d_l0_case.py` and `tests/_var4d_l0.py`.
  Its gate is `test_l0_tutorial_against_wrfda` in
  `tests/test_var_outer4d.py`. The window linearises about woof's own
  full-physics forecast of the lane, handed over step by step
  (`Window.forward(trajectory=...)`). The gate is tolerance-level, like
  L1's: its slots are woof's physics, not WRF's.
- Measured on pb (2026-11-28; docs/var.md): `J` 57455.85 to 35887.37 in 40
  iterations, against WRFDA's 57252.46 to 35871.25 in 35. That is `J0`
  3.6e-3 off and the final `J` 4.5e-4 off. The increments correlate to
  0.992-0.997, and QVAPOR to 0.941. The window's dot product agrees to
  1.2e-15.

The rest of this section is the gap analysis that led to the port.

### What was missing

Lane L0 is the tutorial as shipped (`run/l0`: 35 iterations, `J`
57252.461 to 35871.246). It runs the NL model with full physics
(`mp_physics 3`, `cu_physics 1`, `bl_pbl_physics 1`, `sf_sfclay_physics 1`,
`sf_surface_physics 1`, `ra_lw/sw_physics 1`, `mp_zero_out 2`; namelist.output).
`da_tl_model.inc:115-129` (WRFDA 4.7.1) switches the TL and AD models to
WRFPLUS's simplified physics:

- `mp_physics_ad = 99`;
- `bl_pbl_physics = 98` and `cu_physics = 98` (with `cudt = 0`);
- radiation and the surface layer off;
- `ifsnow = 1`, `icloud = 0`.

The dynamics (`diff_opt 1`/`km_opt 4`, `damp_opt 3`, `emdiv 0.01`,
`moist_adv_opt 1`) are covered. L0 does not need the two importer
requests L1's harness works around (the importer accepting `diff_opt 0`,
and P3a's moist binding accepting a qv-only state at `mp_physics 0`),
since it runs `diff_opt 1` and `mp_physics 3`.

What the window does not have, and what lane L0 needs, by WRFPLUS 4.7.1 file
(`wrftladj/`):

1. **`mp_physics 99`, WRFPLUS's modified Kessler** (`mkesslerscheme`,
   `frame/module_state_description.F:351`). This also needs `g_qc`/`g_qr`
   TL state (`registry.var:639`, package `mkessler_4dvar`).
   - TL: `module_mp_mkessler_tl.F:9` `G_MKESSLER`, with `RFALL_D`:152,
     `AUTOCA_D`:234 and `SATADJ_D`:306.
   - AD: `module_mp_mkessler_ad.F:14` `A_MKESSLER`.
   - Driver: `module_microphysics_driver_tl.F` (the scheme select near
     :468) and its `_ad`.
   - Called from `solve_em_tl.F:3540` (`g_microphysics_driver`), between
     `g_moist_physics_prep_em` (:3482) and `g_moist_physics_finish_em`
     (:3733). `solve_em_ad.F` makes the matching calls at :3818, :3758 and
     :4104.
2. **`bl_pbl_physics 98`, surface drag** (`surfdragscheme`, :352).
   - TL: `module_bl_surface_drag_tl.F:12` `G_SURFACE_DRAG`.
   - AD: `module_bl_surface_drag_ad.F:11` `SURFACE_DRAG_B`.
   - Called through `module_pbl_driver_tl.F:707` from
     `module_first_rk_step_part1_tl.F:251`. The tendency is coupled by
     `module_physics_addtendc_tl.F:216` `g_phy_bl_ten` (case at :724).
3. **`cu_physics 98`, WRFPLUS's simplified cumulus** (`ducuscheme`, :353).
   - TL: `module_cu_du_tl.F:19` `DUCU_D`, with `DUCU1D_D`:178.
   - AD: `module_cu_du_ad.F:19` `DUCU_B`.
   - Called through `module_cumulus_driver_tl.F:429-451` from
     `module_first_rk_step_part1_tl.F:375`. The tendency is coupled by
     `module_physics_addtendc_tl.F:842` `g_phy_cu_ten` (case at :1180).
4. **Physics prep and the tendency update**, which all three share:
   - `g_phy_prep` (`module_first_rk_step_part1_tl.F:217`);
   - `g_phy_prep_part2` (`solve_em_tl.F:3420`);
   - `g_update_phy_ten` (`module_first_rk_step_part2_tl.F:598`, defined at
     `module_physics_addtendc_tl.F:28`).
5. **`mp_zero_out 2` in the TL**: `g_microphysics_zero_outb`/`outa`
   (`solve_em_tl.F:3658-3724`). The window has no zero-out. L1 runs
   `mp_zero_out 0`.
6. **The nonlinear trajectory with full physics.** WRFPLUS linearises
   about WRF's full-physics run. In woof that is a physics forecast handed
   to `Window.forward(trajectory=)`, which needs its states on the TL
   window's physics configuration. `model.py` `_refuse` refuses
   `microphysics` and `physics` today.

Items 1-5 are P3a item 6 (section 3), a P3b-sized port. Item 6 is
P3a item 1's external-trajectory mode fed by a woof physics forecast. It
also needs the window to accept that configuration. The three
schemes' TL and AD files alone are 2.9 k lines (`module_mp_mkessler`,
`module_bl_surface_drag` and `module_cu_du`, `_tl` and `_ad`). The
drivers, the tendency coupling and woof's kernels come on top. It was not
started, pending coordinator sign-off.


## 4D.6.A8 Ensemble covariances in the 4D schemes (2026-12-08)

WRFDA 4.8.1's `var/da` is 4.7.1's (identical sources but the unused
`da_residual.inc`), so the 4.7.1 dump build reproduces 4.8.1's arithmetic;
the two 4DEnVar runs' minimiser logs are the same words.

- **4DEnVar** (`use_4denvar`, `var4d = .false.`): ported as
  `woof.da.var.envar4d` (reference tier), on `analyse` and `woof var`
  (`--4denvar`, `--fgat-ep-dir`). Per-slot `ep` (`epNN`,
  `da_setup_flow_predictors.inc` 68-77; member `n` of slot `it` at
  `(it-1)*ne+n`, `da_calc_flow_dependence_xa.inc` 27-28), the slot loop of
  `da_transform_vtoy.inc` 166-221 and its adjoint (`_adj.inc` 210-260), FGAT
  innovations, and the analysis at `ifgat_ana` (`da_solve.inc` 1018-1024).
  `HybridReferenceU` is split into `split`/`combine` so the static part runs
  once per `vtoy`, as WRFDA's `xa_static`. `fourd.slot_jo_groups` is shared
  by FGAT-in-4D-Var and 4DEnVar.
- **The FGAT hybrid** (`use_4denvar = .false.` with `num_fgat_time > 1`): no
  new code; the FGAT refusal of an ensemble is lifted.
- **Gate** (`tests/test_var_4denvar_oracle.py`,
  `tools/wrfda_oracle/run_4denvar.sh`): the FGAT case (7 slots, 69,144
  observations), ten gen_be sample forecasts per slot (slot `n`: sorted
  forecasts `n..n+9`), `je_factor = 2`, `alpha_corr_scale = 200`,
  `alpha_vertloc_opt = 2`. Results in docs/var.md.
- **WRFDA bug found.** 4.8.1 and 4.7.1 4DEnVar abort with `free():
  invalid pointer` in `da_solve`'s deallocations after the last outer loop
  (with `max_ext_its = 1` in `da_deallocate_y`, `da_solve.inc` 1108, before
  `wrfvar_output` is on disk). With `max_ext_its = 2` and
  `print_detail_outerloop` loop 1's analysis is written to
  `wrfvar_output_01` first; the gate reads loop 1. The FGAT hybrid does not
  abort.
- **Measured** (Mac, CPU, reference tier): 4DEnVar 51 log lines to
  1.9e-13, `xhat` to 1.6e-13 (alpha 1.1e-13), increments max|d|/rms
  <= 3.1e-5, corr >= 0.99999999983; FGAT hybrid 51 lines to 2.2e-14,
  increments <= 4.6e-5, corr >= 0.99999999963.
- **Hybrid 4D-Var** (`var4d` with `ensdim_alpha > 0`): WRFDA 4.8.1 allows it
  (`da_transform_vtoy.inc` 45-50: `vtox` on `cv(1:size_jb)`, `vpatox` and
  `da_add_xa` before the TL model). Its final analysis (`da_solve.inc`
  1030-1033) calls `vpatox` but not `da_add_xa`, so WRFDA writes the
  analysis without the ensemble increment. Ported in 4D.6.H4.
- **`alpha_hydrometeors`**: ported 2026-12-22 with `cloud_cv_options` 2 and 3
  (docs/var.md); lanes `ah3-*`: `MP=6 MEMBERS=... WRFVAR7='cloud_cv_options=3,'
  WRFVAR16='alpha_hydrometeors=.true.,'` with `run_hybrid.sh` and `run_4denvar.sh`.

## 4D.6.M1: 4DEnVar on the device tiers (2026-12-08)

- `HybridDeviceU` gains `split`/`combine` (as `HybridReferenceU`'s, A8)
  and a per-slot `ep` for `combine` and `adjoint`; `apply` is
  `combine(split(cv))`, the same launches as before.
- `FourDEnVarCost` takes the tier from its `U`: on `oracle` and
  `production` the slot loop (`da_transform_vtoy.inc` 166-221 and its
  adjoint) runs `HybridDeviceU` with each slot's `ep` on the device, and
  each slot's conventional `H'` is its `DeviceObsTerm`. `y` and the
  gradient of `Jo` cross to the host per call, as `VarCost`'s do. The
  analysis increment is taken on the host from the solution (`slot_xa`
  through `HybridReferenceU`), as 3D-Var's device tiers do.
- `analyse(..., tier=)` no longer refuses 4DEnVar on a device tier.
- The Metal/4DEnVar refusal audit (M0) is the table in docs/var.md
  ("Metal and 4DEnVar: what is refused").
- Gates: see docs/var.md, 4DEnVar "Device tiers".

## 4D.6.M2: lightning with 4DEnVar (2026-12-08)

- WRFDA 4.8.1 supports it: the 4DEnVar branch of `da_transform_vtoy.inc`
  (205-209) sets `iv%info(:)%n1:n2` from `plocal` for every type, lightning
  included, and `da_transform_xtoy_lightning` loops over `n1:n2`; it needs
  `apply_lightning_patch.sh`'s `plocal` fix, as FGAT does.
- `SlotObsTerm.from_fgat(..., lightning=)`: per slot `fourd._SlotTerm([conventional,
  LightningTerm(slot n)])`, `H'` about the analysis-time `xb` with `xa%w`
  zero (FGAT's). On the device tiers the conventional part is the
  `DeviceObsTerm` and the lightning part stays host binary64.
- Gate: `run_lightning.sh` on the 4DEnVar oracle run with the FGAT
  `slots` lightning files (slots 1, 4, 7), WRFDA 4.8.1 patched; results in
  docs/var.md's lightning table. Plus a synthetic dot-product and Taylor
  test, and slot `n`'s lightning rows equal to FGAT's `LightningTerm` of
  slot `n`'s increment word for word.

## 4D.6.M3: the remaining DA refusals on Metal (2026-12-08)

- No DA code outside the 4D-Var window refuses Metal by name; the audit's
  "CUDA path only" rows run on Metal through the device facade. Running
  them there found one break: `radar_tten.lhn_apply` used a 64-bit
  `atomicAdd` for its increment counts, which Metal has no form of. The
  kernel now counts each step in a `uint32` pair that is added into the
  `uint64` totals on the device and cleared; the counts are the same on
  both backends.
- Lightning joins the device tiers as a host term: 3D-Var with
  `LightningTerm` on the oracle tier gives the reference tier's words,
  and the production tier stays within binary32 (tests/test_var_lightning.py).
- Gates (strict numerics): on Metal (M3 Max) the lightning, Thompson,
  NSSL, Milbrandt-Yau, P3 reflectivity, radar latent-heating, radar
  assimilation and obsop tests give 205 passed, 18 skipped (oracle data
  directories not set); on CUDA (A6000) the lightning and LHN cycle tests
  give 34 passed.

## 4D.6.M4: the 4D-Var window on Metal (2026-12-10)

**Step 1: done.** The host binary64 window, on a Metal Mac.

- A process has one backend, and the window's trajectory comes from the
  forecast in the same process. `woof var --4dvar` with the forecast (`--tl
  window`, the forecast's trajectory or outer loops) used to refuse Metal.
  It now reruns the whole command line in a child process with
  `WOOF_BACKEND=host` (`var_cli._rerun_on_host`). The child runs the
  forecast, the window and the minimisation in CPU binary64. Its output and
  exit status are the command's. It runs after every door check, so a
  refusal still comes from the Metal parent. `woof.cli` keeps the parsed
  command line on `args._argv` for this. Called in-process without one, the
  door refuses as before. `WindowModel` in a Metal process is refused
  unless `WOOF_VAR4D_METAL=1` is set (step 2).
- Splitting the work, with the forecast on Metal and only the window in a
  host child, was considered and not done. The window takes every step's
  binary64 state (gigabytes per window, all of it over IPC), and its `relinearise`
  and outer loops need the forecast again. The host forecast is not the
  slow part (below).
- The host facade read free memory only from `/proc/meminfo`. On macOS it
  reported 0 bytes, so resident admission refused every domain state. It
  now reads `sysconf` and `vm_stat`'s free, inactive, speculative and
  purgeable pages.
- Gate: the CLI's L0 and L1 WRFDA lanes (`tests/test_var_4dvar_cli.py`,
  `test_cli_l0_against_wrfda`, `test_cli_l1_against_wrfda`; lanes (4.8.1,
  wrf_481) and (4.7.1, wrf_471)) accept `WOOF_TEST_VAR4D_BACKEND=mlx` and
  check that the door reran on the host. The tolerances are CUDA's. Mac
  run (M3 Max, 8 host threads, data copied from pb's
  `run/{l0,l0-481,l1dx2,l1dx2-481}`, 2026-12-11/13): all four lanes pass,
  woof against WRFDA as follows.

  | lane | J0 | final J | CG lines | increments |
  |---|---|---|---|---|
  | L0, 4.8.1 | 57262.33 / 57214.72 | 35855.71 / 35848.65 | 42 / 35 | U, V, T, MU, PH corr >= 0.9970; QVAPOR 0.953 |
  | L0, 4.7.1 | 57260.56 / 57252.46 | 35816.08 / 35871.25 | 41 / 36 | U, V, T, MU, PH corr >= 0.9971; QVAPOR 0.957 |
  | L1 loop 1, 4.8.1 | 60449.86 / 60436.54 | 35715.10 / 35679.43 | 36 / 36 | corr >= 0.9996 |
  | L1 loop 2, 4.8.1 | 43956.49 / 43995.66 | 39084.20 / 39095.28 | 36 / 36 | |
  | L1 loop 1, 4.7.1 | 60429.27 / 60415.39 | 35705.87 / 35678.27 | 36 / 36 | corr >= 0.9998 |
  | L1 loop 2, 4.7.1 | 43963.57 / 43973.14 | 39084.57 / 39078.59 | 36 / 36 | |

  Each L0 lane takes about 4 h 15 min, and each L1 lane 1 to 1.75 h.
  The earlier host-backend L0 failure at 4.7.1 (final J 35948 against
  35871, item A0-J0gap) did not recur here.
- Mac timings for L0 (90x60x41, 60 steps of 360 s, strict numerics, 12
  host threads): the forecast with its trajectory takes 70 s on the host.
  One TL or AD sweep of the window takes about 150 s, so a 40-iteration
  minimisation takes about 3.5 h.

**Step 2: opt-in (`WOOF_VAR4D_METAL=1`), experimental.** A soft-binary64 window on Metal.

- Built: `WindowModel` and hex's `HexWindowModel` run in a Metal process with the switch. The CLI keeps the host child.
- Standard comparison: TL and AD about one shared trajectory on identical inputs, not about each GPU's own forward
  (`tools/hex_var4d_replay.py` for hex, CUDA's dumped states for WRF). Results are in docs/var.md, "The window on the
  Metal GPU".
- One strict WRF forward step replayed launch by launch (16x12x10, 85 launches): Metal differs from CUDA in
  `calc_p_alpha`'s p (`powf`) and in advection and acoustic kernels that CUDA contracts. CUDA with `WOOF_FMAD_OFF=1`
  shows the same difference statistics as Metal in those kernels.
- Open: timings on a quiet Mac, the L0/L1 lanes in a Metal process, and items 1 and 2 below. The default stays off until
  the user decides on the timings.

The design and estimate of 2026-12-10, before it was built:

- Spike (L0, 4.8.1, M3 Max, the refusal bypassed in a probe): the window
  already runs in a Metal process. Its kernels are `RawModule` CUDA sources
  with `double`, which the translator emits as soft-float `f64`. The facade
  stores float64 arrays as `uint64` words and does their elementwise
  arithmetic on the host. There are no 64-bit atomics in `woof.grad.wrfplus`.
  The window's dot product is 3.5e-15, against 2.0e-15 on the host. It is
  slow, though: the forecast with its trajectory takes 223 s (host 70 s),
  and two TL sweeps plus one AD take 1250 s (host 450 s). That is about
  2.8 times the host child.
- So step 2 is a performance item, not a port. Lifting the refusal alone
  would make Metal runs slower than step 1. To make it worth having:
  1. Profile the sweep to split kernel time (soft `f64` ALU) from the
     facade's host-side float64 traffic (`zeros_like`, slicing, `astype`,
     the `_copy` of every saved state, and `trajectory_state`'s copies).
     Keep the window's float64 state device-resident and do those
     operations with kernels.
  2. Fuse the per-operator TL/AD kernels within each stage, so that each
     soft-`f64` value is loaded and stored once.
  3. Gate it: the dot product (1e-12), word-for-word agreement with CUDA's
     TL and AD on the L1 window (both are the same binary64 operations),
     and the L0/L1 CLI lanes in-process on Metal to CUDA's tolerances.
     Then lift `_refuse_metal` and make the host child a fallback
     (`WOOF_VAR4D_METAL=host`).
- Estimate: item 1 and the gate take about a week. Beating the host
  child (item 2) is 2-4 weeks, and the gain is uncertain: soft binary64
  costs roughly 20-50 ALU operations per binary64 operation. A df64
  (double-float) window would be faster but would not give binary64
  words, so it is not WRFDA-parity. Recommendation: keep step 1 as the
  Metal path and queue step 2 as performance work.

## 4D.6.A3: lightning (WRFDA `use_lightningobs`) (2026-12-08)

`woof.da.var.lightning_wrfda` ports WRFDA 4.8.1's `var/da/da_lightning` (identical to 4.7.1's) as an
observation type of 3D-Var, FGAT and 4D-Var; docs/var.md, "Lightning", has the method and the gates.

- **3D-Var and FGAT.** `LightningTerm` beside the conventional `FlatObsTerm`, `H'` about the
  analysis-time background. `xa%w` is zero, as in WRFDA without `cloud_cv_options`.
- **4D-Var.** `FourDObsTerm(lightning=)` puts each slot's `LightningTerm` (about the slot's `xb`) after
  its conventional term (`_SlotTerm`; WRFDA's `da_transform_xtoy_adj` order). `tl_to_xa`'s `w` feeds
  the `w` pseudo-observations, and the adjoint's `w` goes back through `tl_to_xa_adj` (`a_w_2`).
  The innovations are recomputed per outer loop against each loop's slot states; the reports are read
  once against the window-start first guess, as WRFDA reads them.
- **Oracle.** WRFDA cannot read lightning with `num_fgat_time > 1` (a 14-character file name written
  into `filename(1:10)`; non-cumulative `plocal`; `nlocal` reset per file).
  `tools/wrfda_oracle/apply_lightning_patch.sh` fixes the three in a copy of a tree. The 3D-Var run on
  the patched 4.8.1 build is the unpatched one's to every printed digit.
- **Gates.** 3D-Var, lightning only and two FGAT cases against WRFDA 4.8.1: `J0` and final `J` to
  5e-16, final `|g|` to 3e-14, every qc flag, `O-B` to the printed precision, the increments to the
  3D-Var gate's tolerances (`tests/test_var_lightning.py`).
  4D-Var L1 + lightning (slots 1, 4, 7) against the patched WRFDA 4.8.1 4D-Var build
  (re-gated 2026-12-15; window at `wrf_481`): `J0` 63256.65 vs 63230.89 (4.1e-4), `|g0|` 2006.59
  vs 2004.18 (1.2e-3), final `J` 38495.84 vs 38447.75 (1.3e-3), 35 iterations each, within the L1
  lane's 4.8.1 tolerances (CUDA on pb). The first run was against the patched 4.7.1 4D-Var build
  (lightning code identical to 4.8.1's): `J0` 63236.07 vs 63209.74 (4.2e-4), final `J` 38486.68 vs
  38446.60 (1.0e-3).

## 4D.6.A4: 4D-Var on the CLI (2026-12-08)

`woof var --4dvar` now runs the real TL/AD and WRFDA's outer loops
(docs/var.md, "On the CLI").

- **Nonlinear model** (`woof.da.var.nlmodel4d.ForecastModel`, WRFDA's
  `da_nl_model`, `da_nl_model.inc`; called from `da_solve.inc` per loop).
  It is woof's own forecast of the window, prepared as `woof run` prepares
  a real.exe handoff: the first guess (or the previous loop's analysis) as
  `wrfinput_d01`, the given `wrfbdy_d01` and WRFDA's `namelist.input` with
  `&wrfvar*` and `&perturbation` dropped. Every step is handed to
  `Window.forward(trajectory=)`; every `var4d_bin` step gives a slot's
  first guess.
- **Boundary increments.** Each loop's `FirstGuess.lbc_increment` (the
  window's table names) is added to the forecast's first boundary
  interval for every later loop, as `da_solve.inc:857-918` (4.7.1) copies
  the analysis grid's boundary tables to the model grid and turns the
  model's boundary reading off (`da_model_lbc_off`).
- **TL/AD.** The window is built from the forecast's own prepared state,
  physics (`physics="wrfplus"` when the namelist has physics) and first
  boundary interval, `checkpoint_every=1`.
- **The adiabatic lane.** woof's forecast refuses `diff_opt 0`
  (`validate_km_opt`), so `--nl-model window` makes the window's own
  binary64 run the nonlinear model, as the L1 harness
  (tests/_var4d_l1_case.py) does.
- **woof's own, opt-in (2026-12-21; docs/var.md).** A window longer than one
  boundary interval (`--var4d-multi-interval`) and an adaptive time step
  (`--var4d-adaptive-step`); both are refused without the flag.
- **Slots for the other 4D items.** `_var4d_kwargs` in `woof/var_cli.py`
  still refuses `--var4d-lbc`, `--jcdfi-use`, `--multi-inc`, the radiances
  and the hybrid by name. Each one's flag goes in `_VAR4D_FLAGS` and its
  setting in `Var4D(...)`/the recipe there. The forecast plan
  (`kw["_forecast"]`) is independent of them.

### Gate (pb, CLI subprocess vs WRFDA 4.7.1 and the Python door)

`tests/test_var_4dvar_cli.py` `test_cli_l1_against_wrfda` and
`test_cli_l0_against_wrfda`, to the tolerances in
tests/test_var_outer4d.py:

| lane, loops | woof / WRFDA J0 | woof / WRFDA \|g0\| | woof / WRFDA final J | CG lines | increment vs WRFDA |
|---|---|---|---|---|---|
| L1 (`--nl-model window`, wrf_471), 1 | 60429.27 / 60415.39 | 2003.17 / 2001.77 | 35705.87 / 35678.27 | 36 / 36 | corr 0.9999, rms 0.999-1.002 (U V T QVAPOR MU PH PSFC) |
| L1, 2: loop 1 | 60429.27 / 60415.39 | 2003.17 / 2001.77 | 35705.87 / 35678.27 | 36 / 36 | |
| L1, 2: loop 2 | 43963.57 / 43973.14 | 1181.13 / 1186.21 | 39084.57 / 39078.59 | 36 / 36 | corr 0.9998-1.0000, rms 0.998-1.000 |
| L1 (`--nl-model window`, wrf_481) vs WRFDA 4.8.1 (`l1dx2-481` loop 1), 1 | 60449.86 / 60436.54 | 2005.96 / 2003.54 | 35715.10 / 35679.43 | 36 / 36 | not compared (no one-loop 4.8.1 `wrfvar_output`) |
| L0 (forecast, full physics), 1 | 57470.44 / 57252.46 | 1765.69 / 1693.06 | 35947.80 / 35871.25 (**2.1e-3, over the 1e-3 bound**) | 41 / 36 | corr 0.992-0.997 (U V T MU PH PSFC), 0.941 QVAPOR; rms 0.973-1.005 |
| L0, 2 (wrf_471 vs 4.7.1, `a4-l0x2`): loop 2 | 41630.98 / 41230.20 | 817.99 / 762.13 | 38597.26 / 38480.77 | 40 / 36 | corr 0.993-0.997 (U V T MU PH PSFC), 0.926 QVAPOR; rms 0.980-1.002 (4D.6.A1) |

The L1 loop-1 numbers are the Python door's (tests/_var4d_l1.py) to every
printed digit. The host backend reproduces J0 and the gradient
(6.042926619272931D+04, 2.003173827760310D+03) but needs about 5 minutes
per CG iteration on pb. L0 was gated on CUDA only: when this was measured,
woof's full-physics forecast went non-finite at step 2 on the host backend.
The host facade fix in #1117 (strided ElementwiseKernel outputs) addresses
that, but no host L0 run was made here.

Against WRFDA 4.8.1 the CLI ran one L1 loop with `--scheme
mu_relax_generation=wrf_481 --scheme diffusion_generation=wrf_481`, compared
with loop 1 of A0's two-loop lane `l1dx2-481`. J0 differs by 2.2e-4,
|g0| by 1.2e-3 and the final J by 1.0e-3, all within L1_* loop 1. The
increment could not be compared: that lane's `wrfvar_output` is the
two-loop analysis.

**Resolved (4D.6.A1, 2026-12-09): the L0 "drift" was a generation
mismatch.** The 2.1e-3 final-J gap above was woof at `wrf_481` measured
against the WRFDA 4.7.1 oracle. Since #1116 each oracle runs at its own
generation. At `wrf_471` against 4.7.1 the CLI gives J0 57455.85 / 57252.46
(3.6e-3), |g0| 1768.65 / 1693.06 (4.5e-2) and final J 35889.24 / 35871.25
(5.0e-4, inside L0_JF_RTOL 1e-3), with 40 / 36 CG lines. That is the
2026-11-28 measurement again. At `wrf_481` against 4.8.1 the gaps are J0
4.5e-3, |g0| 7.2e-2 and final J 2.8e-3 (item A0-J0gap, resolved in 4D.6.J0gap). Both lanes now
pass `test_l0_tutorial_against_wrfda` and `test_cli_l0_against_wrfda`, and
the two-loop lanes have loop-2 bounds (4D.6.A1).

## 4D.6.A5: the boundary at the window's end (WRFDA `var4d_lbc`) (2026-12-09)

Ported from WRFDA 4.8.1. The `da_4dvar`, `da_transfer_model`, `da_update_bc` and
`da_minimisation` code is identical in 4.7.1 and 4.8.1.

- **Control.** `cv = [U | Jl]` with `size_jl = size_jb` (`da_setup_cv.inc:84-92`).
  `Jl = 0.5 |cv + xhat|^2` over its block with no `jb_factor`, and its gradient
  is `cv` (`da_calculate_j.inc:214-220`, `da_calculate_gradj.inc:217`). In woof
  this is `FourDObsTerm(lbc_end=)`, a `control_key`/`control_term` block of
  `VarCost`, and `JCost.jl`.
- **TL/AD.**
  - The end's `U` is about `fg02`, which is read once and held
    (`da_wrfvar_init2.inc:230-257`).
  - `fourd.xa_to_tl_lbc` / `_adj` is `da_transfer_xatowrftl_lbc`'s transfer
    (`g_ph = 0`, no `w`).
  - `window4d.lbc_end_tl` / `lbc_end_ad` couple it about `fg02` into the
    tendencies, `(end - start) / interval_seconds`
    (`da_transform_vtoy.inc:54-75`, `_adj.inc:180-200`).
  - `WindowModel.set_lbc_end`, `tl(g_end=)` and `ad()["end"]` wire it in. Each
    loop's table update includes the end's share
    (`da_transfer_xatowrf.inc:665-727`).
- **Dot products.**
  - Unit tests: `lbc_end_tl`/`_ad`, the window with `g_end`, `xa_to_tl_lbc`,
    and `FourDObsTerm` with its `Jl` block.
  - L1's real window with the end perturbation: 1.3e-15 (4.7.1, one loop) to
    4.0e-15.
- **WRFDA's `ana02` is `fg02`.** Measured on all four L1 lanes, 4.7.1 and
  4.8.1:
  - `da_solve.inc:1146` puts the start's `xa` back over the `x6a` it has just
    made.
  - `da_update_firstguess.inc:136-142` then stops on `fg02`'s date ("date info
    mismatch", exit 0, no "WRF-Var completed successfully"). It has already
    copied `fg02` to `ana02` and has not written a field.
  - So `da_update_bc` (`var4d_lbc = .true.`) runs the first record's tendency
    to `fg02`'s coupling.

  `Var4D.lbc_end_increment` selects `ana02`:
  - `"total"` (default, a correction): `fg02 + U_end(cvt)`.
  - `"last"`: the last loop's `x6a`, what `da_solve` meant.
  - `"wrfda"`: `fg02`, the parity mode, which the L1 gate runs.
- **The boundary file.**
  - `rebase_first_record(..., end=ana02)` is `da_update_bc`'s var4d_lbc path:
    record 1 is the start analysis's coupling, and its tendency is
    `(B_end - B) / dt`. Later records are unchanged
    (`da_update_bc.f90:554-1000`).
  - It refuses an `ana02` that is not at the end of the first interval.
  - `write_var4d_lbc` writes `wrfvar_output`, `ana02` and `wrfbdy_d01`.
  - The CLI adds `--var4d-lbc-first-guess`, `--var4d-lbc-out` and
    `--var4d-lbc-end`; the updated boundary is `--boundary` rewritten.
- **Oracle.**
  - `run_4dvar.sh VAR4D_LBC=1 UPDATE_BC=...` accepts WRFDA's stop when `ana02`
    is there.
  - `build_update_bc.sh` builds `da_update_bc.exe` from a WRFDA tree.
  - Lanes on pb: `run/a5-l1lbc-x{1,2}` (4.7.1) and `run/a5-l1lbc481-x{1,2}`
    (4.8.1), L1 default dynamics, exact mode.
- **Gate** (`test_l1_two_outer_loops_against_wrfda` on a `var4d_lbc` lane,
  CUDA on pb). Every lane is within the L1 tolerances. Iterations are 37 in
  every loop on both sides.

  | lane | J0 | final J | min increment corr | min wrfbdy B/BT increment corr | dot |
  |---|---|---|---|---|---|
  | 4.7.1, 1 loop | 60429.27 vs 60415.39 (2.3e-4) | 35140.45 vs 35138.93 (4.3e-5) | 0.99988 | 0.99971 | 1.3e-15 |
  | 4.7.1, loop 2 | 43389.19 vs 43378.85 (2.4e-4) | 38523.94 vs 38520.96 (7.7e-5) | 0.99986 | 0.99980 | 1.5e-15 |
  | 4.8.1, 1 loop | 60449.86 vs 60436.54 (2.2e-4) | 35148.69 vs 35139.77 (2.5e-4) | 0.99954 | 0.99939 | 4.0e-15 |
  | 4.8.1, loop 2 | 43393.24 vs 43412.62 (4.5e-4) | 38529.44 vs 38533.25 (9.9e-5) | 0.99970 | 0.99967 | 9.9e-16 |

  More on the gate numbers:
  - `|grad J0|`: at most 2.0e-3 in loop 1 and 5.0e-3 in loop 2.
  - rms ratios: within 1.8e-3 of 1 for the increments and 7.5e-3 for the
    tables.
  - Loop 1 of the two-loop lanes is the one-loop run.
  - `J0` equals the run without `var4d_lbc` (`Jl` starts at zero). The final
    `J` is lower: 35138.93 against 35678.27 at 4.7.1.
- **Open.** `"total"` and `"last"` have no oracle, because WRFDA cannot write
  them. Hybrid `var4d_lbc` (an ensemble with `Jl`) is untested.

## 4D.6.A7 Multi-incremental 4D-Var (2026-12-08)

WRFDA's `multi_inc` (MRI-4DVar). `var/da` and `var/mri4dvar` are the same in
4.7.1 and 4.8.1; the lanes differ only through WRFPLUS's nonlinear model.

- **Stage 1** (`multi_inc = 1`): no `B` (`da_solve.inc` 495); each slot's
  innovations are written after `da_get_innov_vector` (181-189,
  `da_write_iv_for_multi_inc`), and `da_solve` returns (933-937). Ported as
  `analyse(multi_inc=1, omb_dir=...)` (`_multi_inc_stage1`) and
  `woof.da.var.multi_inc.write_iv` (gfortran `E22.13`).
- **Stage 2** (`multi_inc = 2`): the thinned run's innovations, replaced by
  stage 1's (`da_read_iv_for_multi_inc`, `da_search_obs`), with
  `max_ext_its` reset to 1 (659-664). Ported as `read_iv`, called from the
  3D-Var/FGAT path and from `_analyse_var4d`'s setup.
- **Tools** (`var/mri4dvar`): `da_thin`, `da_bdy`, `da_bilin` as `thin`,
  `bdy`, `bilin` and `python -m woof.da.var.multi_inc`; word for word
  against both builds. The driver's stage-2 time step (`6 dx`, lowered to
  divide `var4d_bin`) is `stage2_time_step`.
- **WRFDA quirks, corrected by default** (exact mode restores them):
  `da_search_obs` compares the whole id against the file's five characters,
  so reports with longer ids (aircraft, `G-2  IR` AMVs, SATEM) keep the
  low-resolution O-B; woof matches five characters and pairs the k-th report
  of a key with the k-th record. `da_bilin` does not check `inq_varid`, so a
  missing variable re-adds the previous one (QRAIN four times on the
  tutorial); woof skips it.
- **Oracle** (`tools/wrfda_oracle/run_multi_inc.sh`, `multi_inc_prep.py`,
  `run_4dvar.sh`'s `FG`/`BDY`/`GRID`/`MULTI_INC`/`OMB_DIR` hooks): the
  tutorial cropped to 88x58, thinned to 30x20, a 29x19 `be.dat` cut from the
  bin-type-5 file, lane L1. Gate `test_multi_inc_against_wrfda`
  (`tests/_var4d_mi.py`); numbers in docs/var.md.
  4.7.1: J0 5.2e-4, final J 6.6e-4, increments >= 0.99928. 4.8.1 (`wrf_481`):
  J0 5.4e-4, final J 7.1e-4, winds/T/QVAPOR >= 0.99923 but MU/PH/PSFC 0.99722;
  explained 2026-12-21: WRFPLUS 4.8.1's TL/AD keep 4.7.1's relaxation, and with that TL the mass
  fields reach 0.99929 or better (docs/var.md).
- **Refused**: `max_ext_its > 1` (the multi-resolution outer loops are the
  csh driver's), radiances (per-sensor files), 4DEnVar, `xb_override`, unported observation types.
  Lifted since: lightning (WRFDA's own file does not work, docs/var.md), `var4d_lbc` and the hybrid
  (stage 2). **Not ported**: the driver, `use_inverse_squarerootb` /
  `use_interpolate_cvt` (`da_vp_bilin`, `da_vp_split`). `da_bdy` ignores
  `hybrid_opt`; 4D-Var refuses `hybrid_opt > 0` anyway.
- **Case domains**: 98x98 and 102x102 cannot be thinned (97 and 101 are
  prime); 100 or 103 points thin by 3.

## 4D.6.A0 The WRFDA 4.8.1 + WRFPLUS 4.8.1 oracle (2026-12-08)

**Built on pb** (`wrf-oracle:u2404`, GNU serial, r8), as 4D.0 built 4.7.1:
`tools/wrfda_oracle/build_4dvar.sh` takes `VER=4.8.1` (the default now; `VER=4.7.1` rebuilds
the earlier pair). WRF 4.8.1 pulls NoahMP, MMM-physics, MYNN-EDMF, MYNN-SFC, TEMPO, GFL and
fire_behavior in as git submodules, which the v4.8.1 release tarball lacks; WRFPLUS's
physics does not link without them (`phys/Makefile`'s `submodules` target needs a git
checkout). So the 4.8.1 `src` step copies a recursive clone of tag v4.8.1 without its
`.git` directories and checks every file against the clone's sha256 manifest (pinned).
`run_4dvar.sh` and `run_fgat.sh` take `VER` too; `run_4dvar.sh` gained `NL_SET` (extra
`group.key=value` namelist entries) for the sibling items' lanes. The pb run directories and
how to drive them are in `/mnt/NVME2/woof-work/scratch/wrfda/README-481-4dvar.md`.

**What changed from 4.7.1 to 4.8.1** (diff of the two source trees):

- WRFDA (`var/`): no code change. CMake files are added, the unused
  `da_minimisation/da_residual.inc` is removed, and `#ifndef __GFORTRAN__` guards wrap an
  external declaration in `da_util/da_advance_time.f90` and three gen_be programs (the P9
  identity receipt, `tools/wrfda_oracle/wrf481-3dvar-identity.json`). `da_4dvar`,
  `da_minimisation`, `da_transfer_model`, `da_main/da_solve.inc`, `da_radiance`,
  `da_lightning`, `da_vtox_transforms` and `Registry/registry.var` are byte-identical, so
  `var4d_lbc`, `jcdfi_use`, `multi_inc`, lightning, radiances, the hybrid and 4DEnVar
  behave as at 4.7.1.
- WRFPLUS nonlinear model (`dyn_em`, the trajectory run inside `da_wrfvar.exe`): R1 (the
  held lateral MU relaxation, `solve_em.F` / `module_small_step_em.F advance_mu_t`), R2
  (`diff_opt 1`'s v row with the column mass, `module_big_step_utilities_em.F`
  `horizontal_diffusion`), R3 (km_opt 5, not on any lane), the GF -> GFL cumulus rename, and
  Noah-MP / urban / CORDEX plumbing in `start_em.F` and `module_first_rk_step_part1.F`.
- WRFPLUS TL/AD (`wrftladj`): `g_advance_mu_t` / `a_advance_mu_t`, `g_relax_bdy_dry` /
  `a_relax_bdy_dry`, the diffusion TL/AD and the simplified physics (`module_mp_mkessler`,
  `module_bl_surface_drag`, `module_cu_du`, `_tl`/`_ad`) are byte-identical: the TL/AD
  linearise 4.7.1's relaxation and 4.7.1's `diff_opt 1` v row. `solve_em_ad.F`'s forward
  sweep (the per-step trajectory recompute) does follow R1 (`zero_tend2d(mu_relax_tend)` and
  `advance_mu_t(..., mu_tend, mu_relax_tend, ...)`, 4.8.1 `solve_em_ad.F:842-858,1352-1361`).
  The rest is argument plumbing: the new GWD arguments (`dx_factor`, `if_nonhyd`, `elvmax`)
  to the nonlinear PBL driver in `module_pbl_driver_ad.F` / `module_first_rk_step_part1_ad.F`,
  the new urban arguments in `module_physics_init_{tl,ad}.F` / `start_em_{tl,ad}.F`, the GFL
  rename in `module_cumulus_driver_{tl,ad}.F`, and GWDO units strings in
  `Registry/registry.wrfplus`.
- Nothing to port into woof: woof's window already follows R1 and R2 at `wrf_481`
  (#1041, #1045) in the nonlinear model and, consistently, in its TL/AD. WRFPLUS 4.8.1's
  TL/AD are not the derivative of its own 4.8.1 forward in the relaxation zone (and under
  `diff_opt 1`); woof keeps the consistent linearisation rather than replaying that, and the
  L1/L0 gates below measure the difference to be within the tolerances.
- `use_theta_m = 1`: still refused by WRFDA 4.8.1 under var4d
  (`da_med_initialdata_input.inc:169-176`, "4DVAR does not work with moist potential T"),
  and WRFPLUS 4.8.1's TL/AD have no moist-theta terms (`use_theta_m` reaches only the
  nonlinear `calc_p_rho_phi` calls in `solve_em_ad.F:3092,4215`).
- Hybrid 4D-Var: allowed (nothing refuses `ensdim_alpha > 0` with `var4d`). The alpha-CV
  ensemble increment is formed at the window start and the TL carries it through the window:
  `alphacv_method = 2` (the default) adds it in `da_transform_vtoy.inc:47-50`
  (`da_transform_vpatox`) before `da_transfer_xatowrftl`, and `alphacv_method = 1` inside
  `da_transform_vptox.inc:38` (`da_add_flow_dependence_vp`). `use_4denvar` (time-binned
  ensemble) is read only in the non-var4d branch (`da_transform_vtoy.inc:185,207`).

Gate numbers (pb, 2026-12-08). WRFDA 4.8.1 lanes (4.7.1 in brackets), J0 / |grad J0| / final J /
iterations:

| lane | WRFDA 4.8.1 | WRFDA 4.7.1 |
|---|---|---|
| L-id | 57214.72 / - / 37704.34 / 31 | 57252.46 / - / 37726.00 / 31 |
| L1 loop 1 | 60436.54 / 2003.54 / 35679.34 / 35 | 60415.39 / 2001.77 / 35678.27 / 35 |
| L1 loop 2 | 43995.66 / 1187.60 / 39095.27 / 35 | 43973.14 / 1186.21 / 39078.59 / 35 |
| L0 | 57214.72 / 1646.63 / 35855.61 / 34 | 57252.46 / 1693.06 / 35871.25 / 35 |
| FGAT | 57277.33 / 1605.45 / 37598.32 / 31 | 57243.18 / 1605.39 / 37587.53 / 31 |

woof (`wrf_481`) against them, relative J0 / |grad J0| / final J:

- L1 against 4.8.1: loop 1 2.2e-4 / 1.2e-3 / 1.0e-3, loop 2 8.9e-4 / 7.2e-3 / 2.8e-4, 35/35
  iterations, increments >= 0.99949.
- L1 against 4.7.1: loop 1 5.7e-4 / 2.1e-3 / 1.0e-3, loop 2 3.8e-4 / 6.0e-3 / 1.4e-4.
- L0 against 4.8.1: 4.5e-3 / 7.2e-2 / 2.8e-3, 40 against 34 iterations, increments 0.992-0.997
  (QVAPOR 0.943), as close as 4.7.1's. The final J is looser than 4.7.1's 4.5e-4 because it carries
  the J0 gap of woof's full-physics slots against WRF 4.8.1's.
- FGAT: every GV5 check passes against both, with the same tolerances.

The tolerances in tests/test_var_outer4d.py are per oracle; 4.8.1 is the default lane.

**Item A0-J0gap (resolved 2026-12-10, see 4D.6.J0gap; bounds tightened there).** The 4.8.1 L0 bounds (J0 1e-2, |grad J0| 1.5e-1, final J 6e-3) are wide
because of a J0 gap that is not root-caused. The gap is between woof's full-physics nonlinear
slots and WRF 4.8.1's on the V3 testdata: J0 differs by 4.5e-3. From 4.7.1 to 4.8.1, WRF's J0
moves -38 while woof's moves +15.

Checked so far:
- On these inputs woof's YSU and solar already run their wrf_480 engine defaults, which match
  WRFPLUS 4.8.1's YSU entrainment cap.
- The other 4.8.1 physics diffs in the lane are driver plumbing and sfclayrev's `kim_tofd`
  option, which is off.

Resolved in 4D.6.J0gap (2026-12-10): woof radiated WSM3's cold cloud as liquid.

## 4D.6.J0gap: the L0 J0 gap was WSM3's cold cloud in the radiation (2026-12-10)

**Cause.** WSM3 (`mp_physics = 3`, the L0 lane's scheme) keeps cloud ice in
`qc` and snow in `qr` below freezing, and its Registry package has no `F_QI`.
WRF's Dudhia SWRAD and RRTMLWRAD therefore re-phase their columns: below
273.15 K cloud becomes ice and rain becomes snow (`module_ra_sw.F:181-202`,
`module_ra_rrtm.F:1941-1960`). woof's adapters skipped that branch and
radiated the cold cloud as liquid. In WRF's longwave the branch goes further:
RRTMLWRAD then overwrites the ice column with `QI3D` whatever `F_QI` is
(`:1962-1968`). The driver passes `moist(P_QI)`, which for WSM3 is the zero
dummy slot, so WRF's longwave sees no cold cloud at all. That is a WRF bug
(the branch plainly meant ice), so it became correct-mode finding FQ19,
`rrtm_lw_cold_cloud_ice`. Correct mode radiates the cold cloud as ice;
exact mode (and a strict process) drops it as WRF does. Dudhia's shortwave
re-phases correctly in WRF and now does in woof in both modes.

**How it was found.** The NL trajectories were compared directly, outside
4D-Var, on pb.
- WRFPLUS 4.8.1 standalone (r8) slots reproduce WRFDA's J0 exactly (57214.717),
  and woof's J0 operators reproduce woof's reported J0 from its own slots. So
  the gap is in the forecast, not in the J0 operators.
- wrf.exe 4.8.1 built r4 is the fair comparison for woof's binary32 forecast.
  Its J0 is 57254.90, 7e-4 from WRFPLUS r8: that is the precision floor.
- Step by step against r4, woof stayed within 3e-2 Pa MU rms for five steps,
  then jumped at step 6, the second radiation call (`radt` 30 min). There
  GLW was 27 W m-2 rms from WRF's (157 against 252 at a cold cloudy point)
  and SWDOWN 9 W m-2 rms. The first call had matched because the first
  guess has no cold cloud. With the re-phasing (exact), the second call is
  within 0.28 W m-2 rms (GLW) and 0.015 W m-2 rms (SWDOWN) of r4, and MU at
  18Z is within 0.85 Pa rms instead of 12 Pa.
- One smaller difference: woof's prognostic sea ice (`seaice_prognostic`, a
  woof-only model) was on in strict mode. On the lane's land-ice cells and a
  lake below freezing it set TSK from step 1. A strict WRF process now
  defaults it off, as it does the correct-mode keys. Alone it moved J0 by
  -26 (5e-4).

**J0 after the fix** (strict exact, host forecast, woof / WRFDA):
- 4.8.1 (`l0-481`, wrf_481): 57218.23 / 57214.72, 6.1e-5 (was 4.5e-3).
- 4.7.1 (`l0`, wrf_471): 57246.01 / 57252.46, 1.1e-4 (was 3.6e-3).

WRF's own J0 moves -37.7 from 4.7.1 to 4.8.1 and woof's now moves -27.8; it
moved +15 before the fix.

**On CUDA** (pb, the gate of record) the J0 gap is 3.9e-4 (57236.80) at
4.8.1 and 4.8e-4 (57224.75) at 4.7.1. That is inside the 7e-4 r4 floor. The
gates (`test_l0_tutorial_against_wrfda`, `test_cli_l0_against_wrfda` on the
one- and two-loop lanes) measured:

| lane | J0 | \|g0\| | final J | CG lines | increments |
|---|---|---|---|---|---|
| 4.8.1, loop 1 | 3.9e-4 | 8.6e-2 | 3.2e-4 | 41 / 35 | corr 0.9986-0.9993, QVAPOR 0.956 |
| 4.7.1, loop 1 | 4.8e-4 | 5.3e-2 | 2.2e-3 | 41 / 36 | corr 0.9986-0.9993, QVAPOR 0.956 |
| 4.8.1 (`l0x2-481`), loop 2 | 4.3e-3 | 7.6e-2 | 3.5e-5 | 40 / 35 | |
| 4.7.1 (`a4-l0x2`), loop 2 | 3.4e-3 | 5.6e-1 | 9.6e-4 | 37 / 36 | |

The increments now correlate 0.999 (0.992-0.997 before). The bounds are about
twice these. Loop 1: J0 1e-3 for both (was 1e-2), final J 1e-3 at 4.8.1 (was
6e-3). Loop 2: J0 1e-2 (was 2e-2), final J 2e-3 / 1e-3 (was 6e-3 / 8e-3),
\|g0\| 1.5e-1 at 4.8.1 (was 2e-1). Two bounds widen:
- 4.7.1's loop-1 final J (1e-3 to 5e-3). The old 5.0e-4 was a +3.6e-3 J0
  offset cancelling woof's extra descent (41 CG iterations against 36). With
  the offset gone, woof ends 2.2e-3 below WRFDA (1.5e-3 at WRFDA's last
  iteration).
- 4.7.1's loop-2 \|g0\| (1.5e-1 to 1.2). Open: woof 1187.6 against WRFDA's
  762.1 (818.0 before the fix). Loop 2's first CG step barely lowers J
  (41368.5 to 41367.3), yet loop 2 ends 9.6e-4 from WRFDA. The 4.8.1 lane
  does not show it.

The remaining \|g0\| gap (5-9% in loop 1) is the TL/AD's: WRFPLUS's
simplified physics against woof's window. It is not in the slots.

**Host backend.** Host and CUDA agree per CG iteration on the fixed code
(4.8.1, `--ntmax 3`): J 57218.23 / 57236.80, 53111.90 / 53127.24,
51263.44 / 51274.50, 49469.74 / 49505.14, within 7e-4. The host path has no
divergence of its own. Two host failures were reported earlier:
- The 6 h timeout's iteration 2 (J 52952.05 against CUDA's 51103.88) came
  from old code.
- A host L0 gate at 35947.80 against 35871.25 (2.1e-3, over 1e-3) matches,
  to every printed digit, CUDA's `wrf_481` run against the 4.7.1 oracle
  (4D.6.A1 table). That pairing is a generation mismatch, not a host
  divergence. Both in-tree gates pair each oracle with its own generation.

## Hex H1: MPAS-JEDI variable changes on hex meshes (2026-12-09)

The first item of the hex 3D-Var/4D-Var plan (MPAS-JEDI 4.0.1, commit 7047ef5; the
plan's H0 oracle is `tools/mpasjedi_oracle/`). `woof/hex/var/` is binary64 NumPy:

- `geometry.py`: mesh tables from an MPAS file or `woof.hex.mesh.Mesh`. MPAS
  recomputes the edge normals, tangent planes and RBF reconstruction coefficients at
  start-up (`atm_mpas_init_block`: `mpas_rbf_interp_initialize`,
  `mpas_init_reconstruct` with `mpas_legs`/`elgs`), and the x1.2562 invariant stores
  them as zeros, so they are ported and recomputed.
- `psichi.py`: `psichi_to_uv_edge_step1..3` and `mpas_reconstruct_2d`, the
  `..AD` routines in MPAS-JEDI's accumulation order, and `uv_cell_to_edges`
  (`mpas4da_mod.F90:1713`) with its adjoint.
- `varchange.py`: `Control2Analysis` (`mpasjedi_linvarcha_c2a_mod.F90`: identity,
  `pseudorh_to_spechum` with `da_tp_to_qs` about the first guess, psi/chi), the
  `add_incr` analysis-to-model change (`mpas_state_mod.F90:64`: the dsh cut at
  levels >= 20 with p <= 150 hPa, `q_to_w_tl`, `linearized_hydrostatic_balance`
  from `mpas2ufo_vars_mod.F90:448`, `uv_cell_to_edges`) as TL/AD, and
  `add_increment`.
- `increment_io.py`: MPAS-JEDI-form increments in and out, the analysis as a copy of
  the background with changed fields rewritten, and the bundle's `increment.nc`.

**Oracle lanes** (`tools/mpasjedi_oracle/dump_h1.sh`, pb, 1 task, OMP 1). The
`linvarcha` ctest writes no fields, so the gate is Dirac through the
covariance toolbox with `covariance model: MPASstatic` (identity) wrapped in a
`linear variable change: Control2Analysis` block: the output is K K^T delta.
`dirac_id` gives the 22 deltas (level 3); `dirac_c2a_psichi_{u,v}`,
`dirac_c2a_psichi_rh` and `dirac_c2a_uv_rh` the responses. `3dvar_bumpcov_inc` is
the `3dvar_bumpcov` ctest with one outer loop and `online diagnostics: write
increment`, so its analysis is `add_incr(background, increment)`. A second run
reproduces the manifest (ncdump text, 0 B difference).

**Gates (x1.2562).**

| Check | Tolerance | Result |
|---|---|---|
| K K^T Dirac, psi/chi (u, v responses) | 1e-13 of max | 2.5e-16, 2.6e-15 (u delta); 2.3e-15, 3.7e-16 (v delta) |
| K K^T Dirac, pseudo-RH (psi/chi and u/v controls) | 1e-13 | 2.8e-16 |
| `add_incr` analysis minus background, exact mode | 1e-13 of the increment's max | theta, qv, pressure_p, ps, cell winds 0; rho 3.5e-15; u 1.6e-14 |
| same, correct mode | 1e-13 | as exact, qv 5.2e-15, pressure_p 6.1e-15 |
| dot tests (synthetic 642-cell graded mesh, 24 levels; x1.2562) | 1e-14 | pass |
| zero increment | byte-identical | analysis file == background file |

**Corrections (default) vs exact.** Exact mode keeps MPAS-JEDI's qv round trip
(`q_to_w(max(0, w_to_q(qv) + dsh))` in every cell), its posdef of every
hydrometeor, `pressure_p = (base + p' + dp) - base`, and its dummy psi/chi
inverse (u copied into psi). Correct mode keeps the background where the
increment is zero, adds dp to `pressure_p`, and refuses the inverse.

**Open.** No K-only dump (K is checked through K K^T and the dot tests). The
humidity cut (level >= 20) never fires on the 6-level x1.2562 ctest mesh; the
synthetic 24-level test covers it. Halo exchanges are not modelled (one domain,
no MPI decomposition).

## 4D.6.A6 `jcdfi_use`: the weak digital-filter constraint `Jc` (2026-12-08)

WRFDA 4.8.1 and 4.7.1 are identical here (`wrftladj/jcdfi.F`, `share/dfi.F`,
`frame/module_integrate.F`, `da_calculate_j.inc`, `da_calculate_gradj.inc`,
`da_transform_vtoy(_adj).inc` and `registry.var:550-552` diff empty).
WRFDA 3.x's `jcdfi_tauc`, `jcdfi_gama` and `jcdfi_error_*` are gone. The
namelist is `jcdfi_use`, `jcdfi_diag` (default 1) and `jcdfi_penalty`, plus
`&dfi_control`'s `dfi_nfilter` and `dfi_cutoff_seconds`.

The port is `woof/da/var/jcdfi.py`:

- **Coefficients.** `jcdfi_init_coef` uses `optfil_driver`'s `dfcoef`
  (filters 0-7), mirrored about the middle step. Then `c = -h`, with 1
  added at the middle. The Dolph weights match WRFDA's printed `W(0..30)` to
  5e-7, the precision of the print.
- **The TL and AD.** In `woof/grad/wrfplus/window.py`, `Window.tl(...,
  accumulate=)` and `Window.ad(..., accumulated=)` are `jcdfi_tl` and
  `jcdfi_add_forcing`. `WindowModel.tl_jcdfi` and `ad(jcdfi=)` carry them
  into `FourDObsTerm`.
- **`Jc` in the cost.** `Jc` is extra pseudo-observation entries, `sqrt(penalty
  w) jcdfi_x`, in Jo group `"jcdfi"`. `VarCost` reports them as `JCost.jc`
  and adds them to `J` only with `use`.
- **`jcdf_flag`.** With the residual given, `calculate_gradj` drops their
  gradient, as `jcdf_flag = .false.` does.
- **The weights.** WRFDA's serial build sums over the memory dimensions,
  with an edge-copied halo (`region="wrfda"`).
- **Refused:** `dfi_nfilter 8` (`rhofil` overruns `H` in WRF), and
  `jcdfi_use` with `jcdfi_diag` other than 1 (WRFDA then leaves the
  coefficients unset).

**Diagnostic check, L1** (pb, CUDA, `wrf_471`, penalty 1000, `jcdfi_diag =
1` alone; `tests/_var4d_l1.py` with `WOOF_L1_JCDFI=diag`). This is not the
`jcdfi_use` gate: it compares against the existing two-loop L1 run, where
`Jc` is reported but not in `J`:

| | loop 1 | loop 2 |
|---|---|---|
| `Jc` (woof / WRFDA) | 137.479 / 137.388 (6.7e-4) | 27.330 / 27.166 (6.0e-3) |
| final `J` | 35712.31 / 35672.88 (1.1e-3) | 39012.68 / 39012.41 (6.8e-6) |
| iterations | 36 / 36 | 36 / 36 |

The DFI accumulation's dot product (`tl_jcdfi` / `ad(jcdfi=)` on the lane's
window) agrees to 2.2e-15. `region="domain"` gives the same `Jc` to 1.3e-8
(137.479466 against 137.479468), so on L1 the halo's edge copies do not
decide between the two conventions. `"wrfda"` stays the default because it
follows WRFDA's loop bounds. The loop-2 gap is the two models' trajectories,
as for `J` (section 4D.4).

**The `jcdfi_use` gate** (`test_l1_jcdfi_against_wrfda`, `Jc` in `J`, penalty
1000, the default filter; pb, CUDA, 2026-12-08). WRFDA's run directories are
`tools/wrfda_oracle/run_4dvar.sh l1` with `JCDFI_USE=1` and `VER=4.7.1` (two
loops) or `VER=4.8.1` (one loop: pb was loaded), given to the test as
`WOOF_WRFDA471_4DVAR_L1_JCDFI_DIR` / `WOOF_WRFDA481_4DVAR_L1_JCDFI_DIR`.

| woof / WRFDA (relative) | 4.7.1 loop 1 | 4.7.1 loop 2 | 4.8.1 loop 1 |
|---|---|---|---|
| `Jc` | 101.649 / 101.781 (1.3e-3) | 21.208 / 21.163 (2.1e-3) | 101.259 / 101.780 (5.1e-3) |
| `J0` | 60429.27 / 60415.39 (2.3e-4) | 43975.27 / 43984.65 (2.1e-4) | 60449.86 / 60436.54 (2.2e-4) |
| final `J` | 35816.27 / 35788.77 (7.7e-4) | 39108.70 / 39122.37 (3.5e-4) | 35825.08 / 35789.93 (9.8e-4) |
| iterations | 36 / 36 | 36 / 36 | 36 / 36 |
| increment correlation | >= 0.99986 | >= 0.99959 | >= 0.99950 |
| increment rms ratio | within 0.13% | within 0.21% | within 0.14% |

With `Jc` in `J`, WRFDA's own `Jc` drops from 137.39 (diagnostic) to
101.78 in loop 1. Both models reproduce that drop. The window's dot product
agrees to 3.0e-15 (4.7.1) and 6.9e-16 (4.8.1), and the DFI accumulation's
to 7.8e-15 and 2.2e-15. All of this is within L1's tolerances
(section 4D.4), with `Jc` at `L1_JC_RTOL` = 1e-2.

## Hex H2a: GeoVaLs, barycentric interpolation and four UFO operators (2026-12-09)

The observation side of the hex program, against the OOPS 1.13.0 / UFO 28e9c14 /
IODA 2.12.0 that MPAS-JEDI 4.0.1 builds with. New in `woof/hex/var/` (binary64 NumPy):

- `interp.py`: `oops::UnstructuredInterpolator` as MPAS-JEDI's geometry feeds it
  (`Geometry.cc`: cell centres in degrees, triangles `cellsOnVertex(1:3)`, regional
  meshes without `bdyMaskVertex == 7`): atlas `BuildXYZField`/`BuildCellCentres`,
  eckit `convertSphericalToCartesian`, the 8 nearest triangle centres (ties by
  index), `Triag3D::intersects` with its edge snapping, weights sorted largest first
  (`std::sort` on three is stable), and `doApply`/`doApplyAD`.
- `geovals.py`: `Model2GeoVars` and `LinearModel2GeoVars` for the variables the four
  operators ask for, and `GetValues` (levels reversed to top-down).
- `ioda.py`: IODA ObsGroup files (`seconds since` any epoch; window `(begin, end]`).
- `ufo.py`: `vert_interp_weights`/`apply`/`apply_ad`, `VertInterp`,
  `GnssroRefNCEP` (`geometric2geop`, the hydrostatic pressure extrapolation, UFO's
  Jacobians), `SfcCorrected` UKMO (`EvalSurfacePressure.cc`, its binary32 storage)
  and `Identity`.
- `obs.py`: `HexObsTerm`, the solver's `ObsTerm`, over obs spaces in order
  (`ioda::ObsVector` location-major), with an optional linear operator per space.

**Oracle lane** (`tools/mpasjedi_oracle/dump_h2a.sh`, pb, 1 task, OMP 1). The YAML
`h2a/hofx3d_h2a.yaml` is the `hofx3d` ctest's head with six obs spaces (Radiosonde
and Aircraft VertInterp, GnssroRefNCEP, SfcCorrected UKMO, a surface U,V VertInterp on
height with the 10 m reduction factor, and Identity on surface T, q, ps), each with a
`GOMsaver` and an obsout file. IODA (`put_db`) and the GeoVaLs writer store binary32,
so `h2a/dump_f64.cc`, an `LD_PRELOAD` shim built in the container against the UFO
headers, also writes `ioda::ObsVector::save`, `ufo::GeoVaLs::write` and each
`containingTriangleAndBarycentricCoords` call in binary64; no oracle source changes.
The run prints the same `H(x)` lines as the official `hofx3d` ctest for the obs
spaces they share. Two runs give the same manifest (27 files).

**Gates (x1.2562).**

| Check | Tolerance | pb (glibc 2.39) | Mac |
|---|---|---|---|
| stencils, 3848 locations | indices equal | indices and weights word for word | weights within 9.3e-15 (Apple libm) |
| GeoVaLs vs the binary64 dump | 1e-12 relative (floor 1e-3 of the field's max) | word for word | 3.3e-13 (winds) |
| GeoVaLs vs the `GOMsaver` files, 3dvar `geoval_out_0000.nc` | binary32 equal | equal | equal |
| H(x), exact mode, 13820 values | 1e-12 (floor: the obs space's RMS) | word for word; obsout equal; Min/Max/RMS lines equal to 17 digits | 1.9e-15 |
| dot test, `HexObsTerm` | 1e-13 | 5.8e-16 (x1.2562) | 7.8e-16 |

What made pb word for word: OOPS's interpolation weights only matched once the
geometry followed eckit exactly (`cos_phi = sqrt(1 - sin^2)`, the [-180, 180)
canonicalisation, `PointLonLat::normalise` on the target). UFO's Release build
(`-O3 -funroll-all-loops`) vectorises the profile `log` loop in
`ufo_vertinterp_simobs` into glibc libmvec's `_ZGVbN2v_log`, which differs from
`log` by up to 4 ULP on about 5% of arguments; exact mode calls it through `ctypes`
(one lane, a call into the system's libmvec, as host_libm calls libm), pairs of levels
from the top and `log` for an odd last level. IODA's RMS sums each location's
variables, then the locations.

**Corrections (default) vs exact.** UFO's `ufo_vertinterp_tlad_mod` `settraj` reads
the scaling field as `vals(0,:)`: location i is scaled by location i-1's factor and the
first by memory before the array. Exact mode refuses a linear VertInterp with a GeoVaL
scaling field (MPAS-JEDI's ctests use Identity there); correct mode uses `vals(1,:)`.
`SfcCorrected` keeps binary64 in correct mode (9.4e-8 from UFO). `GnssroRefNCEP`'s
linear operator is UFO's approximate Jacobian in both modes: it is the gradient of the
refractivity at the extrapolated pressure, without the extrapolation's dependence on
T and q (8% from a finite difference on the synthetic mesh), and it is what
MPAS-JEDI minimises with.

**Open.** `SfcCorrected` has no linear operator in UFO, so `HexObsTerm` needs a linear
operator for it. The vector/scalar split of the profile log is verified at 6 levels
only; for odd level counts it follows the object code (a scalar `log` after the vector
loop). No QC filters, bias correction or obs errors beyond `ObsError` (H2b, H3). No
ctest that fails on the oracle (H0b) was needed.

## 4D.6.A1: the window about a full-physics convective forecast (2026-12-08)

**Status: done.** `Window(physics="wrfplus")` now linearises about a
forecast with the options a convective case runs. The TL/AD runs them as
WRFDA 4.8.1's `da_tl_model.inc` / `da_ad_model.inc` and WRFPLUS 4.8.1's
`wrftladj` do. WRFPLUS's TL/AD files are word-identical in 4.7.1 and
4.8.1.

- **Moist species.** The step carries WRFPLUS's `g_moist` package for the
  forecast's `mp_physics` (`registry.var:610-630`; Thompson's
  `thompson_4dvar` is qv, qc, qr, qi, qs and qg). `calc_cq` sums every
  species past qv, so the window uses `n_mass 3` with the ice folded into
  one load (`q_load`). `G_PHY_PREP`'s `qtot` sums them all, and
  `zero_outb` / `zero_outa` loop over n_moist
  (`module_microphysics_zero_out_tl.F`). The modified Kessler reads qv, qc
  and qr only. Number concentrations and other scalars are not TL state
  (as in WRFPLUS); they stay on the trajectory. This changes L0's window
  (WSM3's qc and qr now enter `calc_cq`, as in WRFPLUS). Rerun on pb CUDA
  (2026-12-09, `woof var --4dvar`, woof / WRFDA), each lane at its own
  generation:

  | lane | J0 | \|g0\| | final J | CG lines |
  |---|---|---|---|---|
  | 4.8.1 (`l0-481`, wrf_481), loop 1 | 57470.44 / 57214.72 (4.5e-3) | 1765.63 / 1646.63 (7.2e-2) | 35947.84 / 35848.65 (2.8e-3) | 41 / 35 |
  | 4.7.1 (`l0`, wrf_471), loop 1 | 57455.85 / 57252.46 (3.6e-3) | 1768.65 / 1693.06 (4.5e-2) | 35889.24 / 35871.25 (5.0e-4) | 40 / 36 |
  | 4.8.1 (`l0x2-481`), loop 2 | 41558.54 / 41181.81 (9.1e-3) | 819.71 / 749.96 (9.3e-2) | 38596.45 / 38436.61 (4.2e-3) | 40 / 35 |
  | 4.7.1 (`a4-l0x2`), loop 2 | 41630.98 / 41230.20 (9.7e-3) | 817.99 / 762.13 (7.3e-2) | 38597.26 / 38480.77 (3.0e-3) | 40 / 36 |

  The one-loop increments correlate 0.992-0.997 (U, V, T, MU, PH, PSFC)
  and 0.94 for QVAPOR, and the two-loop ones 0.993-0.997 and 0.93. The
  final J moved by 1e-6 against the base (35947.80 before this change at
  wrf_481). `l0x2-481` is a new WRFDA 4.8.1 run (`VER=4.8.1 MAX_EXT_ITS=2
  run_4dvar.sh l0 l0x2-481`). Loop 2's bounds (L0_LOOP2_* in
  tests/test_var_4dvar_cli.py) are about twice these numbers. Loop 2
  inherits loop 1's gap. 4.8.1's carried A0-J0gap; 4D.6.J0gap remeasures both.
- **`diff_opt 2` / `km_opt 4` on a moist state.** Each species gets its
  horizontal row into its held source (`g_horizontal_diffusion_2`'s moist
  loop, `module_diffusion_em_tl.F:4114-4123`). There are no vertical rows
  under a PBL scheme (`module_first_rk_step_part2_tl.F:683-693`). The qv
  row reads qv0 as its field and as the density's moisture; the binding
  passes a copy and sums the two adjoints. Moist `diff_opt 2` without a PBL
  scheme, or without physics, stays refused, as does `km_opt 3` on a moist
  state.
- **Sixth-order diffusion** (`woof/grad/wrfplus/sixth.py`, `diff_6th_opt`
  1 and 2, `diff_6th_slopeopt`, specified domains, with or without
  physics). The dry rows run at rk_step 1 into the held tendencies
  (`module_em.F:880-930`, the step's `dt` and `grid%mut`). The scalar rows
  run in `rk_scalar_tend` at rk_step 1 with `muts` and `dt/3`
  (`module_em.F:1421-1434`). The default form is WRF 4.8.1's
  `sixth_order_diffusion` (`module_big_step_utilities_em.F:6220-6636`):
  hybrid `c1`/`c2`, map factors and the slope damping. Its TL is the
  derivative of the forward model. WRFPLUS's `G_`/`A_SIXTH_ORDER_DIFFUSION`
  (`_tl.F:6968-7208`, `_ad.F:14400-14804`) drop all three and read
  the memory halo next to the boundary.
  `WOOF_WRFPLUS_SIXTH_FORM=wrfplus` selects that arithmetic on the interior.
  - Oracle: `tools/wrfplus_oracle/sixth.F90` with fixture `sixth`, built
    against WRFPLUS 4.8.1's `libwrflib.a`. The 4.7.1 build writes the same
    words.
  - On 8 cases (u, v, w, mass; `diff_6th_opt` 1 and 2; slope on and off),
    the "wrf" form's NL matches WRF to about 5e-16 and its TL matches
    finite differences to about 2e-10.
  - The "wrfplus" form's TL/AD matches WRFPLUS to about 3e-16. The dot
    product holds to 1e-13 in both forms.
  - Still refused: the NOAA fork's `diff_6th_form noaa_wrf39`, and
    periodic domains.
  - The flux limiter (`flux * (f(i) - f(i-1)) <= 0`) jumps where neighbours
    are equal. This is true in WRF and in WRFPLUS, so finite differences
    across a uniform field or a zero species region do not converge.
- **`zadvect_implicit`.** `wrftladj` has no IEVA, so the swapped view sets
  `zadvect_implicit 0`. `G_`/`A_W_DAMP` measure the excess from `w_beta`
  (`_tl.F:3028-3048`), so the view also sets `w_crit_cfl 1`. WRF's NL
  measures the excess from `w_crit_cfl` (`module_big_step_utilities_em.F:2601-2689`).
- **Physics without mixing** (`diff_opt 0`) is accepted: the start
  composite fills the held rows.
- **Host backend.** `cp.broadcast_to` is now as writeable as CuPy's. A
  real case's physics could not initialise on the host before.
  (main had a second definition, writeable only at the source's own
  shape, which overrode this one; it is removed.) With #1117 the
  convective case's full-physics forecast stays finite on the host
  (checked to 4 steps at about 58 s per step on pb). The L0 lane through
  the CLI on the host backend (4.8.1, pb, `WOOF_HOST_THREADS=8`,
  2026-12-09) did not finish within the test's 6 h child timeout. Its
  output shows the forecast and CG iteration 2, at J 52952.05 where CUDA
  has 51103.88 (3.6% apart). That host/CUDA gap is open and is not
  investigated here.

Tests:

- `tests/test_grad_wrfplus_sixth.py`: the oracle, dot and FD tests.
- `tests/test_grad_wrfplus_fullphys_step.py` covers five cases:
  - Thompson + MYNN + `diff_opt 2` + `diff_6th_opt 2` with slope +
    `zadvect_implicit`, over one step and two;
  - WSM3 + YSU + KF with `diff_6th_opt 1`;
  - sixth-order without physics;
  - Thompson + YSU + KF with `diff_opt 0`.

  On these it checks the dot product (1e-12), TL against FD, and that the
  base-only build reproduces the joint build's words.
- The gate, `tests/test_var_window_fullphys.py` (pb CUDA, 2026-12-10, at
  `WOOF_VAR4D_GENERATION` wrf_481; wrf_471 passes the same bounds, with
  a window dot of 1.1e-14, nonlinear J 39.41, 2.871, 2.860 and FD
  responses 0.30, 0.59):

  | measure | value | bound |
  |---|---|---|
  | window dot product (every input, the boundary tables) | 6.5e-15 | 1e-13 |
  | `WindowModel` dot products | 9e-14, 1e-14 | 1e-12 |
  | gradient Taylor test | 5-6 digits, ratio 0.999999 | 4 digits, 1e-3 |
  | loop 1: J0 / final J / iterations | 39.41 / 2.81 / 3 | lower, J0 = J_nl(background) to 1e-12 |
  | loop 2: J0 / final J / iterations | 2.870 / 2.858 / 10 | lower |
  | nonlinear J: background, loop 1, loop 2 | 39.41, 2.870, 2.861 | loop 1 < 0.1 x background, loop 2 < loop 1 |
  | window's own TL vs FD (eps 1e-2, 1e-4, 1e-6) | 5.7e-2, 1.3, 3.4e-6 | min < 1e-5, last < first |
  | TL error relative to the full-physics forecast's FD response (3 and 6 steps) | 0.30, 0.72 | 0.4, 1.0 |

  The eps 1e-4 point is the flux limiter's jump (above). The last row is
  the gap between WRFPLUS's simplified physics in the TL (no Thompson, no
  MYNN) and woof's full physics; it grows with lead time, and the bound
  only holds the TL to a better prediction than none.

Phase 2 (not started):

- **Nests.** The window is one domain on specified boundaries. A nest
  needs the parent's TL boundary tables, with `force_feedback`/`feedback`
  TL/AD between the two windows. WRFDA's 4D-Var analyses one domain, so
  there is no WRFDA oracle for this.
- **Binomial checkpointing.** `WindowModel(checkpoint=)` holds every Nth
  state. A revolve schedule needs `Window.ad` to recompute segments, and
  memory is measured below.

  One window step at the convective case's size (256 levels, 98x98,
  Thompson's six species, binary64; `timing.py` on pb, 2026-12-08):

  | | CUDA (A6000) | host (CPU) |
  |---|---|---|
  | forward (with the checkpoints) | 1.32 s | 29.4 s |
  | TL | 2.35 s | 114 s |
  | AD | 5.15 s | 148 s |
  | checkpoints per step | 0.32 GB | 0.32 GB |

  The start dictionary is 1.66 GB. The CUDA pool reaches 10.9 GB after the
  TL and 19.8 GB after the AD; the host run's peak RSS is 15.8 GB. With
  `checkpoint="all"` a window of N steps holds about 0.32 N GB, so a window
  over 100 steps at this size needs thinned checkpoints or revolve.

## 4D.6.A2: radiances in FGAT and 4D-Var (2026-12-08)

WRFDA's per-slot radiance handling, ported into `analyse(fgat=...)`, its
`var4d` door and `woof var --fgat-radiance-scene`. The radiance code is
the same file in WRFDA 4.7.1 and 4.8.1, for every routine below (`cmp` on
pb). The lanes run on both: WRFDA 4.8.1 (the gate of record, its own
first guesses and WRFPLUS trajectory) and 4.7.1.

What WRFDA does, and woof now does:

- **Binning** (`da_read_obs_bufrseviri.inc:386-394` and the other readers):
  each pixel goes to the slot `ifgat` with `time_slots(ifgat-1) <= t <
  time_slots(ifgat)`, `t` in whole minutes (seconds dropped); pixels before
  the window or at or after its end are dropped.
  `woof.da.var.radiance.bin_slots`.
- **Per slot** (`da_get_innov_vector.inc:85-227`, `n1..n2 =
  plocal(time-1)+1 .. plocal(time)` after `da_sort_rad`): the screens, GSI
  thinning on the slot's own grid (`thinning_grid(inst, ifgat)`), the
  slot's first guess for the columns, `H(x_b)`, the K-matrix and VarBC's
  predictors. `radiance_term_slots`.
- **Over the window**: VarBC's cold start, bias and preconditioning, one
  set of coefficients per sensor (`da_varbc_coldstart`, `_direct`,
  `_precond` after the slot loop), then `da_qc_rad`.
- **`H'`**: `da_transform_xtoy_crtm`'s K-matrix branch, now with the
  surface-pressure term (`ps_jacobian * 0.01 * psfc'` after the layers)
  when the operator returns `k_surface_pressure`. FGAT applies every
  slot's `H'` to the one increment; 4D-Var each slot's to its own slot
  (`FourDObsTerm(radiance=...)`: `tl_slots`/`ad_slots`, the VarBC block
  after the slots, as `da_transform_vtoy`'s `da_varbc_tl`).

Found by the gate and fixed in woof's columns (they change 3D-Var's
radiances too):

- WRFDA sets the humidity above 75 hPa to 0.001 g/kg for CRTM and VarBC
  (`da_get_innov_vector_crtm.inc:387-388`); woof passed the first guess's.
- Over sea (`isflg 0`) the skin temperature is `xb%tgrn` (`SST`, else
  `TMN`, `da_transfer_wrftoxb.inc:305-307, 564-566`), not `TSK`.
- WRF writes `xice` as `SEAICE`; woof read a missing `XICE` as zero, so
  `da_detsurtyp`'s ice branch (lake ice) never fired: 24 of 1,754 pixels
  had another surface type.
- Two WRFDA VarBC quirks, unchanged in 4.8.1, are now selectable as
  `VarBCSettings(jp_form="wrfda_exact")`: `grad_jp` is `z_i`, not `Jp`'s
  gradient (`da_calculate_gradj.inc:169-185`), and `da_varbc_update` adds
  `v_i sum_j vtox_ij`, not the `vtox v` that `da_varbc_tl` applies. The
  default stays the exact gradient and `vtox v`; with it the VarBC lane's
  final `J` is 4.0e-4 off WRFDA's.

**The gate** (`tests/test_var_fgat_radiance_wrfda.py`): a synthetic
SEVIRI-like clear-sky scene (`tools/wrfda_oracle/seviri_scene.py`, BUFR
by `seviri_bufr.f90`, the run by `seviri_setup.sh` from `run_fgat.sh` /
`run_4dvar.sh` with `SEVIRI=dir`), 4,002 pixels in 7 hourly files over the
tutorial's grid. Two scenes are outside the window, one sits in a file of
another hour, and some pixels fail the reader's zenith and cloud screens.
WRFDA (4.7.1 and 4.8.1) links CRTM 2.3.0 and woof CRTM 2.4.1, so `H(x_b)` and the
K-matrix are replayed from WRFDA's dump (`woof_dump_rad`, matched on
latitude and longitude); everything else is woof's. FGAT (`num_fgat_time
7`, analysis 15Z) on pb, without and with VarBC; the numbers are 4.8.1's,
and 4.7.1's are the same to the digits shown except where noted:

| | no VarBC | VarBC (cold) |
|---|---|---|
| pixels per slot (`plocal`) | 244 253 246 269 248 236 258, in WRFDA's order | same |
| surface type, QC flags, errors | equal | equal |
| columns (t, q, p) | 8.8e-15, 4.1e-13, 3.0e-14 relative | same |
| `inv` | 5.7e-14 K | 5.7e-14 K |
| VarBC predictors, cold-start coefficients | | 2.5e-13; equal to 1e-8 |
| used values (4.8.1; 4.7.1) | 12,087; 12,088 of 14,032 | 12,655; 12,623 of 14,032 |
| `J0` | 5e-16 relative | 5e-16 |
| iterations (log lines), final `J` | 33 / 33, 1.5e-15 | 33 / 33, 1.5e-15 |
| increments max\|d\|/rms, corr | <= 8.4e-5 (PSFC), >= 0.9999999987 | <= 8.4e-5, >= 0.9999999987 |
| `VARBC.out` | | to its 3 decimals |

Tolerances are GV5's for `J` and the increments, and about 100 times the
measurement for the rest. 4D-Var on lane L1
(`run_4dvar.sh l1` with `SEVIRI` and VarBC, `MAX_EXT_ITS=1`;
`test_4dvar_l1_with_radiances_against_wrfda`, CUDA, woof's window at
`wrf_481` / `wrf_471`): against 4.8.1, `J0` 6.53809e4 vs 6.53676e4 (2.0e-4)
and the final `J` 4.03918e4 vs 4.03564e4 (8.8e-4), 36 / 36 log lines,
increments correlated at >= 0.99950 (PH; U, V, QVAPOR >= 0.99992).
Against 4.7.1, both sides use 12,048 radiance values with equal per-channel
QC counts, `J0` agrees to 2.1e-4 and the final `J` to 6.8e-4, 36 / 36 log
lines, increments >= 0.99987. These are the L1 lane's own
tolerances, because woof runs its own trajectory (WRFPLUS's is not
readable): the slot columns differ by up to 0.15 K. The lane moves each
slot's `PSFC` with its lowest-level `P`, because the window carries no
`PSFC`. On 12Z's `PSFC` the moved columns failed woof's monotonic-pressure
screen for 53 pixels.

Still refused: 4D-Var with radiances and `max_ext_its > 1` (WRFDA updates
VarBC between loops, `da_varbc_update`, and recomputes the radiances'
bias and innovations from the rerun; not ported), and a Metal window
(binary64), and radiances with `jcdfi` (not checked against WRFDA). Not
done: a compiled-WRFDA run with CRTM matched to woof's (the replay stands
in).

## 4D.6.R-a: radiances with the FGAT hybrid and 4DEnVar (2026-12-10)

A2 refused FGAT radiances with an ensemble ("not checked against WRFDA").
What WRFDA 4.8.1 does (unchanged from 4.7.1):

- **4DEnVar** (`use_4denvar`): `da_transform_vtoy`'s non-`var4d` branch
  (166-221) sets `iv%instid(:)%info%n1:n2 = plocal(nobwin-1)+1 :
  plocal(nobwin)` per slot, so each radiance pixel's `H'` (its slot's
  K-matrix) reads that slot's increment: the static part plus that slot's
  ensemble part. `da_varbc_tl` runs once after the slot loop (231), and its
  adjoint before it.
- **The FGAT hybrid**: every slot's pixels read the one increment, as in
  FGAT.
- The control vector is `[jb, je (alpha), jp (VarBC)]`, so VarBC's block
  follows the alpha control variables.

woof: `SlotObsTerm(terms, radiance=)` appends the radiance rows after the
conventional slots. `FourDEnVarCost.vtoy` applies `tl_slots` to the slots'
increments, and `vtoy_adj` adds each slot's radiance adjoint into that
slot's `xa` before `U`'s adjoint with that slot's ensemble. The VarBC block
sits after `cv_u`. The FGAT hybrid needed only the refusal lifted, because
`VarCost` already puts a term's control block after `U`'s (alpha
included). `analyse` passes FGAT's slot radiance term to `envar_cost` and
updates VarBC from the block after the minimisation.

**The gate** (`tests/test_var_4denvar_radiance_wrfda.py`). The case is
4D.6.A8's (ten gen_be sample forecasts per slot, `je_factor = 2`,
`alpha_corr_scale = 200`, `alpha_vertloc_opt = 2`) plus A2's SEVIRI-like
scene with a cold `VARBC.in`. `run_4denvar.sh` takes `SEVIRI=dir` and runs
`seviri_setup.sh`, and `TREE` is the radiance-dump build. `H(x_b)` and the
K-matrix are replayed from the dump. 4DEnVar reads loop 1 of a
`max_ext_its = 2` run (`wrfvar_output_01`, `VARBC.out_01`), because WRFDA's
4DEnVar aborts after its last loop without radiances (4D.6.A8). With
radiances both WRFDA versions completed both loops, but woof's 4DEnVar
runs one outer loop, so the gate stays on loop 1.

| | FGAT hybrid 4.8.1 | 4DEnVar 4.8.1 | FGAT hybrid 4.7.1 | 4DEnVar 4.7.1 |
|---|---|---|---|---|
| radiance values used (= WRFDA's), VarBC controls | 12,655, 40 | 12,655, 40 | 12,623, 40 | 12,623, 40 |
| `J0` | 5e-16 | 5e-16 | 5e-16 | 5e-16 |
| log lines; worst line | 51 / 51; 2.8e-13 | 51 / 51; 9.7e-15 | 51 / 51; 1.6e-14 | 51 / 51; 6.3e-15 |
| final `J` | 2.7e-14 (pb; 3.1e-14 on the Mac) | 6.1e-15 | 1.0e-14 | 3.7e-15 |
| increments max\|d\|/rms (PSFC; others) | 4.7e-5; <= 7.0e-6 | 3.2e-5; <= 6.6e-6 | 4.7e-5; <= 7.0e-6 | 3.2e-5; <= 6.6e-6 |
| increments corr (min) | 0.99999999962 | 0.99999999982 | 0.99999999962 | 0.99999999982 |
| `VARBC.out` (3 decimals) | 4.8e-4 | 5.0e-4 | 5.0e-4 | 5.0e-4 |

The tolerances are A2's: `J0` 1e-13 and the final `J` 1e-12 relative,
increments max|d|/rms < 0.01 and correlation >= 0.9999, and `VARBC.out`
within its last digit. Synthetic checks (`tests/test_var_4denvar_radiance.py`):
the slot loop with radiances and VarBC is its own transpose to 1e-13,
`da_check_gradient`'s ratio is 1 to 1e-6, each pixel reads its own slot's
increment, and the conventional rows are the radiance-free cost's word for
word. On CUDA the oracle tier with radiances is the reference tier's
words.

4D-Var with the hybrid B was refused here; 4D.6.H4 lifts it. The radiance term runs on the host in binary64
and joins the device tiers as a host term.

## 4D.6.R-b: 4D-Var radiances with `jcdfi` (2026-12-11)

A2 refused 4D-Var with radiances and `jcdfi_use` ("not checked against
WRFDA"). In WRFDA the two do not interact: `Jc` is built from the TL
window's DFI accumulation (`jcdfi_u`, `_v`, `_t`, `_p`;
`da_calculate_j.inc` 123-141), the radiance rows are each slot's `H'` with
VarBC, and `da_calculate_j` adds `Jc` to the total (368). woof's 4D-Var term already stacks the conventional
rows, the radiance rows and `Jc` in that order, so the change is the
refusal lifted plus checks: the stacked term is its own transpose to 1e-12
(with and without VarBC), and each part equals the term without the other.

**The gate** (`test_4dvar_l1_radiances_with_jcdfi_against_wrfda` in
`tests/test_var_fgat_radiance_wrfda.py`; `run_4dvar.sh l1` with `SEVIRI`,
`JCDFI_USE=1` and the radiance-dump `TREE`; CUDA, pb, 2026-12-11):

| | 4.8.1 | 4.7.1 |
|---|---|---|
| radiance values used (= WRFDA's) | 11,922 | 12,048 |
| `J0` (woof / WRFDA) | 65,380.91 / 65,367.60 (2.0e-4) | 65,509.29 / 65,495.40 (2.1e-4) |
| final `J` | 40,499.19 / 40,464.37 (8.6e-4) | 40,650.10 / 40,622.79 (6.7e-4) |
| log lines | 36 / 36 | 36 / 36 |
| final `Jc` | 99.218 / 99.727 (5.1e-3) | 99.564 / 99.687 (1.2e-3) |
| increments corr (min) | 0.99951 (PH) | 0.99987 (T) |
| `VARBC.out` param worst | 9.1e-4 | 8.8e-4 |

The tolerances are L1's loop-1 bounds, as in A2's radiance L1 gate
(`L1_J0_RTOL` 1e-3, `L1_JF_RTOL` 3e-3, `L1_JC_RTOL` 1e-2 as in 4D.6.A6,
increments corr >= 0.999), because woof runs its own trajectory; the
measured `J0` and final `J` are within 1e-3. `VARBC.out`'s `pred_use` is equal and
`param` within 2e-3: the final `J`'s 1e-3 carried into the coefficients
plus the file's 3-decimal rounding. The `Jc` gap at 4.8.1 is A6's
(101.259 / 101.780 without radiances).

Still refused: radiances on Metal (R-d), and 4D-Var with radiances and
`max_ext_its > 1` until R-c.

## 4D.6.R-c: 4D-Var radiances with outer loops (2026-12-11)

A2 refused 4D-Var with radiances and `max_ext_its > 1`. What WRFDA 4.8.1
does with radiances in each outer loop (the same in 4.7.1):

- `da_get_innov_vector.inc` 200-224 recomputes the innovations against
  the loop's trajectory, then the bias with the current coefficients, then
  the QC. `da_varbc_precond` runs only when `it == 1`.
- `da_varbc_update(it, cv_size, xhat, iv)` (`da_solve.inc:1090`) applies
  `vtox` to that loop's `xhat` (not `cvt`). It turns `pred_use` on where a
  channel has `varbc_nobsmin` pixels, and it writes `VARBC.out_NN` for
  `it < max_ext_its` and `VARBC.out` at the end.
- A pixel whose pressure is not monotonic gets `tb_inv = missing_r`
  (`da_get_innov_vector_crtm.inc:474`). Later loops recompute only where
  `tb_inv > missing_r` (726-727), so the pixel stays missing, and
  `da_qc_seviri`'s gross check rejects it.

What changed in woof:
- The 4D-Var outer loop updates VarBC from each loop's block of `xhat`.
- `VarBC.attach(precondition=False)` keeps loop 1's preconditioning and
  `vtox`.
- `radiance_term_slots(missing=)` carries the earlier loops' non-monotonic
  pixels as missing, and `qc_wrfda` rejects them
  (`missing_from_earlier_loop`).
- `crtm=` may be a list with one operator per loop.
- The final `cvt`-based VarBC update is gone, and the report carries
  `varbc_loops`.

**The gate.** `test_4dvar_l1_radiances_two_outer_loops_against_wrfda` in
`tests/test_var_fgat_radiance_wrfda.py` reads an existing lane from
`WOOF_WRFDA481_4DVAR_RAD_X2_DIR` or `WOOF_WRFDA471_4DVAR_RAD_X2_DIR`, and
skips when the variable is unset. The lane must already have been run with
`run_4dvar.sh l1`, `SEVIRI` and `MAX_EXT_ITS=2`. The lane's build comes from
`apply_dump_patch.sh`, which now also dumps `woof_iv_02.bin` and
`woof_iv_03.bin`. WRFDA links CRTM 2.3.0, so each loop's `H(x_b)` and
K-matrix are replayed from that loop's dump. The run was on CUDA, on pb,
on 2026-12-11.

| | 4.8.1 | 4.7.1 |
|---|---|---|
| radiance values used (= WRFDA's) | 11,988 | 12,098 |
| loop 1 `J0`; final `J` | 2.0e-4; 8.8e-4 | 2.1e-4; 6.8e-4 |
| loop 2 `J0`; final `J` | 1.3e-3; 6.1e-4 | 4.8e-4; 1.7e-4 |
| log lines (loop 1, loop 2) | 36 / 36, 36 / 36 | 36 / 36, 36 / 36 |
| increments corr min (loop 1; final) | 0.99950 (PH); 0.99962 (PH) | 0.99987 (T); 0.99983 (T) |
| `VARBC.out_01`; `VARBC.out` param worst | 8.4e-4; 6.4e-4 | 9.3e-4; 1.0e-3 |

The tolerances are L1's per-loop bounds (`L1_J0_RTOL`, `L1_JF_RTOL`,
increments corr >= 0.999). Loop 2's `J0` at 4.8.1 (1.3e-3) is inside
L1's 2e-3 for that loop, the same bound the radiance-free L1 lane needs at
4.8.1, because woof runs its own trajectory. For each loop's
coefficients, `pred_use` must be equal and `param` within 2e-3, R-b's
bound: the loop's `J` (about 1e-3) carried into the coefficients, plus
the files' 3-decimal rounding.

Synthetic checks (`tests/test_var_radiance_outer_loops.py`):
- `attach(precondition=False)` keeps loop 1's `vtox` and preconditioning.
- A given missing-pixel mask is applied and the QC rejects those pixels
  (the carry-forward between loops runs only in `analyse`, the WRFDA
  gate's path).
- VarBC is updated once per loop with that loop's block.
- `crtm` lists of the wrong length are refused.

Radiances on Metal: 4D.6.R-d. 4D-Var with the hybrid B is 4D.6.H4.

## 4D.6.R-d: radiances on Metal (2026-12-15)

No radiance code refuses Metal. What runs where on a Metal Mac:

- FGAT, the FGAT hybrid and 4DEnVar run in the Metal process. On the
  `oracle` tier (Metal's soft binary64) each lane gives the reference
  tier's words: every `minimize_cg` line, every analysis field and the
  VarBC coefficients. The new tests are
  `test_oracle_tier_is_the_reference_words` in
  `tests/test_var_fgat_radiance_wrfda.py` (the VarBC lanes) and
  `tests/test_var_4denvar_radiance_wrfda.py` (FGAT hybrid and 4DEnVar),
  at 4.8.1 and 4.7.1. They skip on the host backend.
- 4D-Var's window is binary64 and still refused in a Metal process (M4
  step 2). `woof var --4dvar --fgat-radiance-scene` reruns in the
  host-backend child (M4 step 1). The Metal parent first checks the scenes
  (a missing one is refused before any rerun), and the child gets the
  whole command line, radiance flags included
  (`test_metal_rerun_carries_the_radiances`).
- The three L1 radiance gates (R-a's lane, R-b's `jcdfi`, R-c's two
  loops) accept `WOOF_TEST_VAR4D_BACKEND=host` or `mlx`. With `mlx` the
  lane's child runs on the host backend, as the door does.

Gates: on pb (CUDA, A6000) and on the Mac (Metal, M3 Max), the FGAT and
4DEnVar radiance lanes, the radiance device route and the 4D-Var CLI tests
give 83 passed and 11 skipped on each. The L1 radiance lanes on the Mac's
host child (`WOOF_TEST_VAR4D_BACKEND=mlx`, WRFDA 4.8.1, 2026-12-16) give 3 passed in
4 h 34 min:

- One loop: `J0` 65380.91 vs 65367.60 (2.0e-4), final `J` 40391.76 vs
  40356.43 (8.8e-4), 36 CG lines each, 11922 radiances used.
- `jcdfi`: final `J` 40499.19 vs 40464.37 (8.6e-4), `Jc` 99.22 vs 99.73,
  `VARBC.out` worst coefficient 9.1e-4.
- Two outer loops: loop 2 `J0` 48870.71 vs 48936.30 (1.3e-3), final `J`
  44002.19 vs 44028.99 (6.1e-4), `VARBC.out_01`/`VARBC.out` worst 8.4e-4 and
  6.4e-4.

## 4D.6.H4: hybrid 4D-Var (`var4d` with `ensdim_alpha > 0`) (2026-12-11)

WRFDA 4.8.1 and 4.7.1 run 4D-Var with the hybrid B; woof refused it by name
(4D.6.A8's item). Now `analyse(var4d=..., ensemble=, hybrid=)` and
`woof var --4dvar --ensemble-member ...` / `--ep-dir` run it.

- **Inner loop.** `da_transform_vtoy.inc` 45-50 (var4d): `vtox` on
  `cv(1:size_jb)`, `vpatox` (alpha from past `cv_size`, contiguous) and
  `da_add_xa`, then the TL model. woof builds the cost with
  `hybrid.hybrid_cost` in place of `VarCost.reference`: `U` is
  `HybridReferenceU`, the 4D-Var term's block (and VarBC's, `Jl`'s) sit
  after `cv_u`, which includes alpha, as WRFDA's `[jb, je, jp, jl]`. The
  term reads `U`'s start increment as before. One ensemble at the window's
  start: the members are read at the first guess's time.
- **The final analysis.** `da_solve.inc` 1030-1033 (var4d) rebuilds `xa`
  with `vtox(xhat(1:size_jb))` and `vpatox` but no `da_add_xa`, then
  `xtoxa`: WRFDA's analysis is the static increment only.
  `Var4D.hybrid_increment` / `--var4d-hybrid-increment`: `"add"` (default,
  the correction) writes `U v` (static plus ensemble); `"wrfda"` writes
  `xtoxa` of the static part (`_hybrid4d_increment`). With outer loops,
  loop 2's nonlinear run starts from that analysis, so `"wrfda"` follows
  WRFDA's relinearisation about the static-only analysis. Quirk logged in
  QUIRKS.md and docs/public/CONFIGURATION.md.
- **Boundary tables and `write_increments`.** After each loop
  `da_transfer_xatowrf.inc` 665-727 adds the last TL call's tables
  (`vtoy(xhat)` in `da_calculate_j`, `da_minimise_cg.inc` 258): values and
  tendencies from the hybrid increment. With `write_increments = .true.`
  (default `.false.`, Registry.var 85), `da_transfer_xatoanalysis.inc`
  24-27 first calls `da_transfer_xatowrftl` on the static-only `xa`, whose
  `da_transfer_wrftl_lbc_t0` (`da_transfer_xatowrftl.inc` 282) rewrites the
  `g_` value tables: loop 2's values are static, its tendencies hybrid.
  `Var4D.write_increments` (the CLI reads `&wrfvar1` from `--namelist`)
  reproduces that in `"wrfda"` mode; a second quirk key in QUIRKS.md. Found
  on the loop-2 J0 gap (woof 55325 against WRFDA 58735 on `.true.` lanes):
  geoamv u/v O-B differed by 1.2-2.1 m/s at 16-17Z within three points of
  the edges. WRFDA with `.false.`: loop-2 J0 55332.96 against woof's
  55325.01 (1.4e-4), final J 4.5e-4, 67 iterations each; woof's mixed
  tables against WRFDA's `.true.` lane: J0 1.2e-4, |grad J0| 3.2e-3, final J
  1.5e-3, 68 iterations each.
- **Refused by name.** A list of ensembles or `use_4denvar` (WRFDA reads
  `use_4denvar` only outside var4d, `da_transform_vtoy.inc` 185, 207);
  hybrid with `var4d_lbc` (WRFDA's end `vtox` reads the alpha block past
  `cv(jl_start:jl_end)`; no oracle lane); on the CLI `--4denvar` and
  `--fgat-ep-dir` with `--4dvar`, and `--var4d-hybrid-increment` without
  an ensemble.
- **Oracle.** `tools/wrfda_oracle/run_4dvar.sh l1` with `ENS=10` builds
  `ep/` from the sorted gen_be sample forecasts with `gen_be_ep2.exe`
  (`ENS_FIRST`, `JE` = 2, `SCALE` = 200 km, `alpha_vertloc_opt = 2`). On the
  L-id lane (identity TL, 4.8.1, one loop) WRFDA's J0 is 57214.72 (the
  non-hybrid J0, as at `xhat = 0`), it takes 50 iterations (ntmax) to
  J = 33100.47 (Jb 1035.71, Je 1630.43, Jo 30434.33; non-hybrid: 31
  iterations to 37704.34). L-id cannot be compared on woof's side: WRFDA
  keeps no `nl_d01` slot files (the trajectory is in memory).
- **Gates** (`tests/test_var_outer4d.py`, CUDA, two loops):
  `test_l1_hybrid_against_wrfda` (`"wrfda"`, `write_increments = .false.`,
  4.8.1 and 4.7.1, L1 tolerances),
  `test_l1_hybrid_write_increments_against_wrfda` (4.8.1 `.true.`, loop-2
  final J 2e-3) and `test_l1_hybrid_corrected_default_against_wrfda`
  (`"add"` against 4.8.1: loop 1's CG is WRFDA's, then the increment and
  loop 2's J0 move). Host unit tests: `tests/test_var_hybrid4d.py`. Host
  smoke run (tutorial, identity model, persistence slots, ntmax 5): loop 1's
  CG lines are the same words under `"add"` and `"wrfda"`; the `"add"`
  increment has T max 4.83 K and U rms 1.20 m/s, `"wrfda"`'s 0.109 K and
  0.079 m/s.
- **Not ported.** Hybrid with `var4d_lbc`, with `multi_inc`,
  `alphacv_method = 1`. Radiances and `jcdfi` with
  the hybrid run (their blocks follow alpha) but no oracle lane covers them.

## WOOF-RDA and the fork's DA (decisions D1-D8, 2026-12-10)

WOOF-RDA (`recast-woof-rda`) came in with upstream 1.2.4. Its 4dvar
engine is a full nonlinear FP32 4D-Var on hex meshes (no TL, no
outer/inner split, L-BFGS), with RDA's own simplified physics adjoints.
The user's decisions on how it relates to this plan and to hex var
(reconciliation plan, decisions D1-D8):

| | Decision | Effect on this plan and on hex var |
|---|---|---|
| D1 | Hex var's production static B is RDA's `MultiScaleMpasB` (with `MpasContinuityBalance`) behind a `HexB` interface | H4 shrinks to gen_be-derived scales, normalisation and the SABER gate as options; NICAS stays for MPAS-JEDI parity |
| D2 | Wrap RDA's inner-loop model and compiled adjoint as a `fourd.TLModel` ("route R", binary32, opt-in) | `Var4D`/`outer4d`/CG can run on it; route A (binary64) stays the gated lane; routes B/C are not replaced |
| D3 | RDA runs in any region from its recipe (`region`), from IFS/GFS backgrounds, with MTG and WIS2 observations | RDA is the regional rapid-update product; the LETKF nowcast stays; no OPERA radar for now |
| D4 | RDA's global 4D-Var is reused only: its CPU pieces (`BalancedSphericalB`, `HybridEnsembleB`, `incremental_projector`, `global_obs_ops`, `physics_calibration`) are building blocks | H9/H10 keep their dry global binary64 lane |
| D5 | Operators stay separate: CRTM radiances with VarBC and the WRFDA lightning operator for `woof var` and hex var; RDA's water-vapour proxy and GLM/LI term stay inside RDA | none here |
| D6 | Radar: port WRFDA radar for WRF parity later, and expose RDA's TEMPO Z/Vr operators to hex var as an `ObsTerm` when hex var reaches H5 | radar remains refused by `woof var` until then |
| D7 | RDA keeps its own Level II, dealias, superob and ASOS readers; fork code keeps upstream main's | none |
| D8 | An opt-in `--minimiser lbfgs` from RDA's `lbfgs_solver`, for route R only | CG stays the WRFDA-parity minimiser |

RDA's forecast legs run the fork's correct mode by default and upstream
1.2.4's forecast in `--physics-mode exact` (D9). RDA is installed from
source on the fork (D10).

