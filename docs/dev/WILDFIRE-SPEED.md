# Coupled WRF-SFIRE: where the time goes and how to make it faster

Measured 2026-12-03 on pb (RTX A6000, CUDA) and a Mac (Metal) against
fork main 77dcf8eba. Every number below comes from a synthetic case. No
campaign site, perimeter or fuel data is used or recorded here.

## The case

A three-domain ladder over an arbitrary inland polygon, forced by
HRRR-prs:

| domain | grid | dx | dt | nz | role |
|---|---|---|---|---|---|
| d01 | 84 x 84 | 1.5 km | 7.5 s | 60 | MYNN PBL |
| d02 | 120 x 120 | 300 m | 1.5 s | 60 | LES |
| d03 | 138 x 138 | 100 m | 0.5 s | 60 | LES and fire |

- Physics profile: thompson-mp8-mynn-mynn-noahmp-rte-rrtmgp-les-nest-v1.
- Fire: `ifire = 2`, `sr = 5`, so a 690 x 690 fire mesh at 20 m.
- Fuel and ignition:
  - uniform fuel category 6 (`fire_fuel_read = 0`)
  - one circular ignition at the d03 centre
  - fuel moisture model on
  - `fire_wind_height = 0.6`
  - default `fire_boundary_guard = 8`
- History: every 15 min on d02 and d03.
- Run length: 1 h.

This ladder and cost match the campaign's 100 m class: 410 s per forecast
hour there, 408 s here.

`tools/bench_sfire_step.py` is the fire-only microbenchmark. It uses
synthetic flat fuel, a slope, wind and, with `--coupled`, the exchange. It
prints a digest of the fire state, so two builds can be compared word for
word.

## Baseline: where a forecast hour goes (pb, CUDA)

From the step log of an unprofiled 1 h run (`base1h`), steps only:

| domain | steps | median step | sum | share |
|---|---|---|---|---|
| d01 | 480 | 38.3 ms | 20.6 s | 5 % |
| d02 | 2400 | 35.4 ms | 87.8 s | 22 % |
| d03 | 7200 | 40.9 ms | 299.9 s | 73 % |
| total | | | 408 s | |

History output costs 4.4 s per hour (about 0.4 s a frame), which is
negligible.

### Synced profile

This is a separate run with a device sync around each hooked call. The
syncs inflate every number by about 40 %, so read it for proportions only.

| per d03 step (138 x 138) | ms |
|---|---|
| whole step | 57.1 |
| physics.compute | 21.2 |
| of which Noah-MP | **12.2** |
| of which surface layer | 0.96 |
| radiation | 151 ms per call, every 5 min |
| fire coupler, total | 5.3 |
| fire grid step | 3.5 |
| fire feedback (sum + tendency) | 1.2 |
| fire wind interpolation | 0.5 |

Noah-MP costs the same 12.2 ms per step on all three grids: 84^2, 120^2
and 138^2 columns. A cost that does not scale with the column count is
overhead (launches, host syncs and staging), not arithmetic. Through the
synced profile it is about a fifth of every step on every domain.

### The fire's own cost

Turning the fire off (`nofire1h`, otherwise identical) gives a d03 median
of 35.7 ms against 40.9 ms. The fire therefore costs about 5 ms of a 41 ms
d03 step, about 13 %, and about 9 % of the whole run.

The fire microbenchmark on the A6000 takes 2.75 ms for the fire step alone
and 3.7 ms coupled. The fire step on main is bound by its own host reads,
because the synced and unsynced timings are equal. GPU utilisation through
the forecast is about 90 % and one CPU core about 95 %.

## Levers, ranked

"Gain" is wall time per forecast hour on this case. Under "accuracy",
*identical* means every wrfout variable on every domain is word for word
equal.

| # | lever | gain | accuracy | effort | status |
|---|---|---|---|---|---|
| 1 | Larger d03 step: `parent_time_step_ratio = 2` on d03, 0.75 s, 7.5 s/km | d03 steps -33 %, run -21 % | within the dt spread (below) | config | measured |
| 2 | Adaptive step: `use_adaptive_time_step`, `step_to_output_time` | d01 -37 %, d03 -33 % steps, run -26 % | within the dt spread | config | measured |
| 3 | Noah-MP per-call overhead (12 ms flat on every domain step) | up to ~20 % if made size-proportional | identical if done as sync/launch removal | M, general perf | handed off |
| 4 | Fire step host reads deferred to the health ledger | d03 median -8.6 %; Metal fire step -20 to -25 % | identical | S | PR (perf/sfire-deferred-reads) |
| 5 | d01 at 6 s/km (9 s instead of 7.5 s) | steps -17 %, run about -8 % | within the dt spread | config | measured |
| 6 | Narrow-band fire kernels | at most the fire's ~3 ms of 41, under 5 % | not word-identical | L | not recommended now |
| 7 | CUDA graphs for the fire step | small, since the fire is 13 % of d03 | identical | M | not recommended now |

Two settings refused or failed:

- **d02 at 2.5 s** (`parent_time_step_ratio = 3` on d02, 8.3 s/km): d03
  went non-finite at step 3. Do not use.
- **Adding** `parent_time_step_ratio = 4` on d03 (0.375 s, a smaller step)
  costs +34 % and is no more "accurate" (below).

### The dt spread: why a larger step is acceptable here

The coupled fire and atmosphere system is chaotic at 100 m. Burnt area at
1 h (LFN < 0 cells on d03), measured against the default step:

| variant | d03 dt | burnt cells | IoU vs default | T2 RMSE | U10 RMSE |
|---|---|---|---|---|---|
| default | 0.5 s | 3712 | 1 | 0 | 0 |
| ratio 4 (smaller step) | 0.375 s | 4922 | 0.73 | 0.81 K | 1.31 m/s |
| d01 9 s | 0.6 s | 5385 | 0.69 | 1.10 K | 1.79 m/s |
| adaptive | 0.74 s mean | 4594 | 0.78 | 0.76 K | 1.41 m/s |
| ratio 2 | 0.75 s | 3590 | 0.91 | 0.48 K | 1.30 m/s |

Halving the step moves the 1 h fire as much as doubling it. No step choice
in the stable range is a reference for another. The burnt area varies by
-3 % to +45 % from step choice alone.

Two consequences:

- A larger stable step is a free speed-up for this configuration.
- Single-member fire forecasts should be read with a spread of that size.
  A small time-step ensemble is a cheap way to show it.

The adaptive route also picks its own step. It settled d01 at the
8 s/km cap and d03 at about 0.74 s, close to ratio 2. It needs
`step_to_output_time = true` (WRF's default) for fixed history times.

Recommendation: for 100 m fire nests, use `parent_time_step_ratio = 2` on
the fire nest, or the adaptive step. Keep d02 at or below 5 s/km.

### Deferred fire reads (lever 4, PR)

Every coupled fire step made seven or more blocking device reads:

- the guard-band hit
- the CFL bound
- one ignition count per ignition line
- four `bool(cp.any(...))` checks on the exchange inputs

Each read drains the whole queued atmosphere step. The guard and the input
check now report through the resident health ledger (site prefix
`sfire-`). They raise the same exception type: at once without a ledger,
and at the end of the step with one. The diagnostics (CFL bound, ignition
counts) are read only when something asks for them.

| measurement | main | patch |
|---|---|---|
| pb forecast, d03 median step | 40.9 ms | 37.4 ms |
| pb forecast, wrfout d01 to d03 | | identical, every variable |
| pb microbench digest, fast and strict numerics | | identical |
| Metal microbench, fire step | 5.8 to 7.0 ms | 4.8 to 5.2 ms (same digest) |
| Metal microbench, coupled | 8.2 to 8.3 ms | 6.3 ms (same digest) |

What is left in the fire step: the moisture and parameter status reads,
which run only on moisture steps. With the default `fire_sfc_flx = 0`, a
healthy step reads nothing back. `fire_sfc_flx = 1` keeps two reads in
`sfire_atm`: `truncated_gaussian`'s status and the canopy-plane check.

### Noah-MP (lever 3, handed off)

`woof/core/noahmp_runtime.py` has a flat 12 ms per call, independent of
grid size. That is the single largest overhead in the fire ladder, and it
also hits non-fire LES ladders. It is outside the fire files, so it is
listed in PERF-QUEUE for the general perf worker. A word-identical fix
would remove the per-call host work; whether that is staging, a sync or
the launch count is to be measured with nsys.

## The boundary guard: moving or growing instead of stopping

Today `fire_boundary_guard` counts fire-mesh cells: 8 by default, which
is 160 m on this 20 m mesh. A burnt node (LFN < 0) inside that band at the
fire-domain edge raises `FireBoundaryReached`, and the run fails. The campaign
lost whole runs that way: humid runaway fuels reached the guard after
about 56 min of wall time on three attempts. Options, cheapest first:

1. **Size the nest before the run (S).** Before the run, multiply a ROS
   estimate by the forecast length (Rothermel at the forecast's max 10 m
   wind, on the fuel map's fastest category) and widen the fire nest or
   its buffer until the expected run fits inside the guard. This is a
   preflight warning plus a suggested buffer. It changes no physics.
2. **Opt-in "contain" action (M).** At the guard, stop spread into the
   band (ROS 0 there, as WRF does outside the fire domain), continue the
   forecast, and flag the history and receipt "fire contained at the
   domain guard after T". The atmosphere and the rest of the fire stay
   valid. Downstream products must treat the perimeter as clipped. Off by
   default because it is not WRF.
3. **Checkpoint and expand (M to L).** On a guard hit, write a restart,
   rebuild the fire nest larger around the burnt area, and transplant the
   atmosphere (nest-down interpolation, as at start-up) and the fire state
   (lfn, tign, fuel_frac, moisture: a regrid on the same 20 m lattice is
   an exact copy) and resume. This needs a transplant routine and a static
   rebuild mid-run.
4. **Fire-following moving nest (L).** The WRF route already has a
   moving-nest relocation runner (`woof/core/relocation_runner.py`,
   `nest_relocation.relocate_child`). The fire would need the same
   relocation for its mesh (shift lfn, tign, fuel_frac and the static fuel
   and terrain by whole atmospheric cells) and a static bundle covering
   the reachable area. The `umove`/`vmove` moving frame refuses `ifire`,
and nest relocation has no fire support yet. This is the
   most general answer and the largest piece of work.

Recommendation: (1) now, (2) as the operational fallback, and (4) only if
fires routinely outrun a sized nest.

Status: (1) is implemented (`woof/sfire_nest_sizing.py`, `fire_nest_check`,
`fire_nest_check_wind`; docs/public/FORK.md "Fire-nest sizing check before
the run"). The coupled fire checks the nest when it builds the fire grid. It
warns by default and refuses before the first step with `"refuse"`, naming
the nest size the fire needs. The wind is the starting lowest-level wind
unless `fire_nest_check_wind` states the forecast's maximum.

## Other levers looked at and set aside

- **History and output:** 0.4 s per frame, about 1 % at 15 min cadence.
- **Radiation on the nests:** every 5 min, 0.5 % of the run. Not worth
  touching.
- **Narrow band:** the fire step is already small next to the atmosphere,
  and a band changes the words. Revisit only if the fire mesh grows (sr
  10, or 33 m atmosphere) so that the fire dominates.
- **CUDA graphs** (tilestream graphcap) capture tiled sweeps only, and the
  fire kernels take the time as a scalar argument. A capture would need
  device-resident time first. Small gain at this size.
- **Physics wasted at 100 m:** with LES nests there is no PBL scheme and no
  cumulus. Microphysics runs every step, as in WRF. Only Noah-MP stands
  out, and that is overhead, not wasted physics.
- **Kernel prewarm failing on fire runs** ("child exited 1"): fixed by
  #982 (synthetic fire static in the prewarm column).

## Stability note

The first 1.5 h profiling run stopped at about 85 min with RRTMGP "tlay
non-finite or outside table range" on d03: fire-heated layers from the
large constant-fuel fire leaving the radiation table. That run is not the
1 h runs above. Long fire runs on uniform heavy fuel should expect it.
`fire_ext_grnd` and `fire_ext_crwn` control the heat injection depth.
