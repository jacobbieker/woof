# Speeding up 10-50 m building-resolving LES

Date: 2026-12-03. This note asks where the time goes in a 10 m urban LES
leaf (km_opt 2 TKE LES, `obstacle_opt = 1` porous buildings, Thompson, no
PBL) and which levers would make it much faster. Every number here was
measured on the synthetic `urban` suite of `tools/profile_launch_overhead.py`.
That suite is a deterministic block city with no real site. The d04 baseline
is the suite as committed. The other tables used scratch scripts that are
not committed:
- the config-lever rows override the suite's config fields;
- the parent domains apply each domain's selectors and size;
- the dt probes add a jet profile and change dt and the sound steps. Each lever gets an
estimated speed-up, its accuracy and word-identity impact, and its effort.

## The case

The reference is a four-domain tree from a recent 10 m campaign: 1 km
(94x94x70), 200 m (70x70x70), 40 m (100x100x96, obstacles) and 10 m
(152x160x124, obstacles). The 10 m leaf (d04) runs at dt 0.075 s with 6 sound
steps. Its 124 levels reach 20 km, with the first layer a few metres deep. The
campaign's notes say the run costs about 3,750 s of wall time per simulated
hour on an L40S, and they put that down to kernel launches.

The `urban` suite reproduces d04's selectors and size on a periodic flat
domain:

- 152x160x124 cells, dx 10 m;
- 124 tanh-stretched eta levels;
- 40 m blocks on a 56 m pitch, with heights cycling from 24 m to 300 m;
- near-unit map factors, so the mapped (msf) kernels run as they would in a
  forecast;
- 3 m/s background wind.

The builder's seed perturbations are sized for coarse cells and blow up at
10 m, so the seed tables are switched off except for 0.05 K of theta
noise. The builder's own moisture noise (qv times 1 + 0.2 N, plus a noised
qc blob) stays.

```
python tools/profile_launch_overhead.py --suite urban --nx 152 --ny 160 \
    --nz 124 --lane timing
```

## Baseline

### CUDA (pb, RTX A6000, nothing else on the card)

d04 size, fast numerics: **87-92 ms per step**, with 399 launches per step.
The CUPTI kernel sum is within a few percent of the wall time, so the step is
**GPU-bound, not launch-bound**.

| group | ms/step | share |
|---|---|---|
| km_opt 2 diffusion (smag2d + TKE) | 36-39 | ~40% |
| acoustic substeps (10 per step) | 20-21 | ~22% |
| Thompson microphysics | 9.7 | ~11% |
| scalar advection + positive-definite | 9.3 | ~10% |
| CuPy elementwise glue | 4.2 | ~5% |
| obstacles (drag + heat) | 0.36-0.46 | <0.5% |
| other | ~7 | ~8% |

The acoustic group breaks down as advance_w_phi_msf 7.2-7.8 ms, mu_th
4.2-4.7 ms and uv 2.8 ms. The largest diffusion kernels (ms/step) are:

| kernel | ms/step |
|---|---|
| `wrf_smag_flux_s_multi` (3 launches) | 5.9 |
| `wrf_smag_hd_w_faces` (see note below) | 5.8 |
| `wrf_smag_hd_s_multi` | 4.8 |
| `wrf_smag_deform` | 4.1 |
| `wrf_smag_vd_s` (10 launches) | 3.2 |
| `wrf_smag_vd_u` | 1.4 |
| `wrf_smag_vd_v` | 1.4 |
| `wrf_smag_hd_u_faces` | 1.4 |
| `wrf_smag_hd_v_faces` | 1.4 |

Note (2026-12-04, upstream 1.2.0 sync): `wrf_smag_hd_w_faces` above was the
fork's default-on `smag2d_w_faces` route. The sync dropped it in favour of
upstream's opt-in `smag2d_wfaces` (`GPUWM_SMAG_W_STRESS_CACHE=1`), so the
default w stress is the per-point `wrf_smag_hd_w` again. Same suite and card,
one run each: fork route 90.3 ms/step, default after the sync 104.6 ms/step
(about 1.16x slower), upstream's opt-in route 90.8 ms/step. Upstream's route
is not word for word the reference under default numerics on real data
(smag2d_wfaces.cu header), which is why it is opt-in.

The parent domains, measured the same way:

| domain | grid | dt | ms/step | kernel share of wall |
|---|---|---|---|---|
| d01 (MYNN PBL) | 94x94x70 | 6 s | 29.7 | 91% |
| d02 | 70x70x70 | 1.2 s | 20.3 | 89% |
| d03 | 100x100x96 | 0.3 s | 37 | 98% |
| d04 | 152x160x124 | 0.075 s | 92 | ~100% |

Wall time per simulated hour on the A6000:

| domain | steps per hour | wall per hour | share |
|---|---|---|---|
| d04 | 48,000 | 4,416 s | 89% |
| d03 | 12,000 | 444 s | 9% |
| d02 | 3,000 | 61 s | 1% |
| d01 | 600 | 18 s | 0.4% |

This agrees with the campaign's L40S figure. The campaign's per-card wall
times (L40S, L4 at about 2.7x slower, A10G at about 1.6x slower) scale with
memory bandwidth, not with host speed. **The claim that the per-step cost is
fixed by kernel launches is wrong for d04.** The leaf is GPU-bound and it is
nearly the whole bill. Anything that only removes launches or syncs (CUDA
graphs, fewer readbacks) moves the tree by under 1%.

**Correction (2026-12-03): the smag2d diffusion kernels are not DRAM-bound.**
A prototype that computed rho = (1+qv)/alt once per step into a cached array
and had every smag kernel read it (instead of dividing per point) changed
nothing: `hd_w_faces` 5.77 against 5.78 ms, the smag group 36.5 against
36.6 ms, the step 91.6-92.1 ms either way. `hd_w_faces` moves about 31 GB/s
of effective traffic, a few percent of the A6000's 768 GB/s. Register counts
are moderate with no spills (`flux_s_multi` 83, `hd_s_multi` 64,
`hd_w_faces` 60, `deform` 62, `vd_s` 44). So these kernels are neither
bandwidth- nor divide-bound; they look latency-bound (dependent gathers over
many small arrays per point). There is no Nsight Compute on pb to confirm
the stall reasons. The card-to-card ratios of the campaign wall times
follow bandwidth and SM throughput alike, so they do not show which one
bounds the kernels.

### Metal (M3 Max)

At d04 size the step takes 250 ms of wall time. The isolated GPU sum is
215 ms over 417 launches:

| group | ms/step |
|---|---|
| diffusion | 81 (38%) |
| acoustic | 32 |
| Thompson | 24 |
| scalar advection + PD | 24 |

There is one anomaly. `mynn_surface_column` takes **8 ms per step on Metal
against 0.56 ms on CUDA**, about 3.3% of the Metal step. The kernel uses no
`double`, so fp64 emulation is not the cause. Open boundaries cost the same as
periodic ones (252 ms), so the periodic modulo is not the cause either.
Inlining the kernel's `__noinline__` psi and z/L helpers leaves it unchanged
(7.9 ms against 8.3 ms per call), so the call boundaries are not the cause
either. The remaining suspect is WOOF's software float32 libm (exp, log,
pow), which the kernel calls inside the z/L secant loop.

## What limits dt

These probes ran on a 64x64x124 periodic version of the suite for 180 s
each. They have obstacles and a jet profile: 5 m/s below 1 km, rising to
52 m/s at 12 km. `mix_upper_bound` is 0.1.

| dt (s) | sound steps | advective Courant at the jet | result |
|---|---|---|---|
| 0.075 | 6 | 0.39 | stable |
| 0.075 | 4 | | **blows up** (acoustic) |
| 0.1 | 6 | 0.52 | stable |
| 0.1 | 8 | 0.52 | stable |
| 0.125 | 6 | | **blows up** (acoustic) |
| 0.125 | 8 | 0.65 | stable |
| 0.125 | 10 | 0.65 | stable |
| 0.14 | 12 | 0.73 | **blows up**, with or without obstacles |
| 0.15 | 12 | 0.78 | **blows up** |

Without the jet (10 m/s everywhere), dt 0.2 s with 16 sound steps is stable
and dt 0.3 s with 24 blows up.

Three limits come out of this:

1. **Acoustic.** The sound step must stay at or below about 0.0167 s. Above
   that the vertically implicit solve still holds, but the horizontal
   acoustic modes do not.
2. **Set by the jet aloft, at the default smdiv 0.1.** The interior goes
   unstable between Courant 0.65 and 0.73 at the jet level. That is about
   dt 0.13 s at 10 m with a 52 m/s jet. The next section shows this is the
   divergence-damping limit of the split scheme, not a pure advective one:
   with smdiv 0.2-0.3 it moves out to Courant 0.78-0.91.
3. **Without the jet**, something else sets in between 0.2 and 0.3 s. It is
   probably the explicit vertical diffusion on 2-4 m layers, or the first RK
   stage's dt/3 acoustic step. It was not isolated.

The campaign's failure at dt 0.1 s was u growing near d04's **western nest
boundary** at the jet level, at Courant 0.52. A periodic interior at that
Courant (and at 0.65) is stable, so **the limit the campaign hit is a
boundary instability, not an interior advective one**. Reproducing it needs a
working specified-boundary harness for the suite. A first attempt
(`StateBoundaryFrames` with constant frames) blew up at the boundary within
5 s even without the jet, so the harness itself is wrong. The next section
reproduces it with a real nest and fixes it.

### The nest-boundary instability: root cause and fix (2026-12-03)

**Harness.** A synthetic dry two-domain tree
(`woof.verify.cases.nest_ideal_common.assemble_idealized_tree`): a
periodic 40x40 parent at 40 m and a one-way 96x96 child at 10 m (ratio 4),
both 124 levels to 20 km with the suite's stretching, a WK82 dry sounding,
km_opt 2, 6th-order filter, damp_opt 3, w damping, h orders 5 and v orders
3, and the jet profile above, blowing along +x. The child's dt is the parent
dt over `parent_time_step_ratio`. No site data, no coordinates.

**Reproduction.** At child dt 0.1 s (parent 0.3 s, ratio 3, 6 sound steps)
u grows from about 36 s at the first relaxation rows of the **west (inflow)
boundary** at k about 116, doubling every 6 s, and saturates near 100 m/s.
At dt 0.075 s the same mode is present but grows slowly; at 120 s it holds
an rms 2-dz u signal of 0.022 m/s above k 100, nine times what the fixed
run carries. A uniform 52 m/s wind blows up faster (step 570), so this is
not shear. Parent dt 0.4 s at ratio 4 (child 0.1 s) also blows up, so the
child dt sets it, not the ratio. The same domain run periodic at dt 0.1 s is
stable.

**What it is not.** The mode is a 2-dz vertical checkerboard in u, ph and
w with no theta signal, largest at the relaxation zone's first rows. It is
unchanged with the 6th-order filter off and with 8 sound steps (so it is not
acoustic), and present at 60 levels and on an unstretched grid. Stronger
relaxation (`relax_timescale_s` 0.3 s, about 3.3x WRF's 0.1/dt) holds it;
WRF's strength (1 s) and weaker (10 s) do not. Scaling the relaxation per
field shows ph is the field that matters: 3.3x on ph alone makes it stable,
while u, v, theta and mu do not.

**Root cause: a WRF quirk in `rhs_ph`.** On a specified or nested domain
WRF's sixth-order x loop (h_sca_adv_order 5/6) starts at `ids+3`, and the
fourth-order pickup at `ids+2`/`ide-3` is gated on `open_xs`/`open_xe` only
(`module_big_step_utilities_em.F` :1973, :1997). The y pickup is gated on
`open_ys .or. specified` (:1819, :1850). So mass columns 2 and nx-3 of a
forced domain get **no x-direction geopotential advection at all** (woof
transcribed this word for word). In a fast cross-boundary flow that
unadvected ph column, which neither the PGF nor the w equation can see in
the 2-dz pattern, drives the u/ph mode at the inflow edge. WRF's relaxation
coefficient is 0.1/dt, so per second it is weaker at larger dt; at 0.075 s
it only just held the mode.

**Fix: correct-mode finding FQ17, `rhs_ph_specified_x_fourth`.** With it
on, those x columns take the fourth-order stencil that y's rows 2 and ny-3
already take (dycore.cu `slow_geopotential`, `slow_geopotential_faces`,
`slow_geopotential_open`, and the WRFPLUS TL/AD's `geo_kind`). It is on by
default (correct mode) and off in exact mode (`physics.mode = 'exact'`,
`GPUWM_WRF_EXACT=1`), where rhs_ph stays WRF's word for word. Words move
only in x columns 2 and nx-3 of specified or nested domains at h orders
5/6. The same harness with the key off reproduces the blow-up.

**Measurements** (pb A6000, the harness above, 120 s per run):

| child dt (s) | sound steps | WRF form (key off) | FQ17 (default) |
|---|---|---|---|
| 0.075 | 6 | stable (slow 2-dz mode near the top) | stable |
| 0.1 | 6 | **blows up** at about 40 s (u 132 m/s) | stable, no growth |
| 0.11 | 6 | **blows up** at about 65 s | stable (periodic solo also stable) |
| 0.125 | 8 | not run (0.1 already fails) | **blows up** (see below) |

At dt 0.125 s this harness's interior is the limit, not the boundary: a
single periodic 10 m domain with the same sounding and jet blows up at
0.125 s with 8 or 10 sound steps, with epssm 0.7, and with the filter off.
That differs from the suite's periodic probes above (stable at 0.125/s8).
The later section "The interior limit at dt 0.125 s" shows why: the suite
stays stable dry, without f and without map factors, and the WK82 domain
still fails with map factors on, so the difference is the WK82 sounding's
strong stratosphere under smdiv 0.1, not map factors, Coriolis or moisture. So the claim this
harness supports is: **with FQ17 the nest is as stable as its periodic
interior.** On d04 that should make 0.125/s8 usable where the periodic
suite allows it; check it on the real tree before relying on it.

Accuracy against the dt 0.075 s baseline (WRF form, the campaign's
setting), at 120 s, below level 60 (the layer with the seeded turbulence),
5 cells in from the boundary. The numbers are rms differences relative to
the baseline's rms perturbation:

| run | u' | w | theta' |
|---|---|---|---|
| FQ17, dt 0.075 | 0.8% | 1.3% | 1.5% |
| FQ17, dt 0.1 | 17% | 3.8% | 3.0% |

The u' perturbation there is noise-level (rms 0.016 m/s). The domain-mean
u profile moves by at most 0.005 m/s. Above level 100 the fixed runs carry
a 2-dz u signal nine times smaller than the baseline.

Wall time: the harness runs 120 s in 45 s at dt 0.075 and in 35 s at dt 0.1
(1.29x, parent included). From the d04 cost model above:

| d04 setting | ms/step | steps/h | wall per simulated hour | tree | speed-up (tree) |
|---|---|---|---|---|---|
| dt 0.075, s6 (campaign) | 92.0 | 48,000 | 4,416 s | 4,939 s | 1.00x |
| dt 0.1, s6 (FQ17) | 92.0 | 36,000 | 3,312 s | 3,835 s | 1.29x |
| dt 0.125, s8, smdiv 0.2 | 98.1 | 28,800 | 2,825 s | 3,348 s | 1.48x |
| dt 0.15, s10, smdiv 0.2 (measured 99.3 ms against 90.1 at s6) | 99.3 x 92.0/90.1 = 101.4 | 24,000 | 2,434 s | 2,957 s | 1.67x |
| dt 0.175, s12, smdiv 0.3 (measured 104.6 ms against 90.1 at s6) | 104.6 x 92.0/90.1 = 106.8 | 20,571 | 2,197 s | 2,720 s | 1.82x |

The two rows above were measured on d04 (CUPTI, 10 steps, no radiation,
idle A6000) and scaled to the 92.0 ms baseline of this table: the acoustic
group grows from 20.1 to 29.6 (s10) and 34.4 ms (s12), everything else is
unchanged. The cost model overestimates the substep cost slightly.

Cost model, from the d04 measurement: about 71.7 ms of each step does not
depend on the sound-step count, and each acoustic substep costs about
2.03 ms. A step with ns sound steps runs 1 + ns/2 + ns substeps.

### The interior limit at dt 0.125 s: divergence damping (2026-12-03)

With FQ17 in, the 10 m leaf still fails at dt 0.125 s in some setups (the
nest harness at 8 sound steps, and a periodic single domain with the WK82
sounding). This is **genuine numerics of the time-split scheme, not a
WRF-faithful defect**: it is the stability limit that WRF's divergence
damping (`smdiv`) sets, and raising smdiv moves it.

**Single-domain harness.** One periodic dry 10 m domain, the suite's
124-level stretching to 20 km, WK82 sounding, the 52 m/s jet, seeded noise.
At dt 0.125 / 8 sound steps / smdiv 0.1 it blows up after about 27 s at
k 113-117, in the stratosphere just under the top. What does and does not
change that:

| change from dt 0.125, s8, smdiv 0.1 | result |
|---|---|
| none | **blows up** (~27 s, k 113-117) |
| top_lid off; damp_opt 0; w_damping 0; diff_6th off; map factors on; flat jet | **blows up** in each |
| emdiv 0 | **blows up** sooner |
| constant-N 0.01 sounding (no strong stratosphere) | stable |
| no seed noise | stable (so it is a linear instability seeded by noise) |
| smdiv 0.15 | stable 120 s |
| smdiv 0.2 | stable 120 s and 360 s |
| dt 0.15, s10, smdiv 0.2 | stable |
| dt 0.15, s12, smdiv 0.3 | stable |
| dt 0.125, s6 (any smdiv) | **blows up** at step 3: horizontal acoustic limit, dtau 0.0208 s > dx/(c·sqrt 2) ≈ 0.0204 s |

The defect hunt found nothing: woof's `pdmp` in `acoustic.cu` is WRF's
`calc_p_rho` (`p = p + smdiv*(p - pm1)`, module_small_step_em.F:562);
`advance_w_phi` and its map-factor form follow `advance_w`; the
`mix_upper_bound` limits match module_diffusion_em.F. The instability needs
the strong stratosphere (N ≈ 0.021) and the very flat upper layers
(dz 0.9-2.2 km at the top, aspect ratio up to 220), where acoustic-gravity
modes are least damped at smdiv 0.1.

**Urban suite (64x64, obstacles, Thompson, jet 52 m/s, 180 s):**

| dt (s) | sound steps | Courant at the jet | smdiv 0.1 | smdiv 0.2 | smdiv 0.3 |
|---|---|---|---|---|---|
| 0.125 | 8 | 0.65 | stable (also dry, no f, no map factors, no obstacles) | stable | |
| 0.14 | 12 | 0.73 | **blows up** | stable | |
| 0.15 | 12 | 0.78 | **blows up** | stable | |
| 0.175 | 12 | 0.91 | | | stable |
| 0.2 | 12 | 1.05 | | **blows up** at 140 s | **blows up** at 10 s |
| 0.25 | 14 or 16 | 1.31 | | | **blows up** |
| 0.3 | 18 | 1.57 | | | **blows up** |

**Nest harness (40 m to 10 m, ratio 4, 120 s):** child dt 0.125 / s8 is
stable for 120 s at smdiv 0.2 and fails at about 36 s (interior, k 111) at
smdiv 0.1. Children at 0.15 and 0.175 with ratio 4 fail in the first
steps because the 40 m parent itself (dt 0.6-0.7 s) is past its own limit;
use `parent_time_step_ratio` 2 (or a smaller parent dt) for them. With
ratio 2 (parent 6 sound steps), children at dt 0.125 / s8 / smdiv 0.2,
0.15 / s10 / smdiv 0.2 (120 s) and 0.175 / s12 / smdiv 0.3 (105 s) are all
stable, with the boundary and interior w the same as at 0.125.

So the practical limits for a 10 m leaf under a jet are:

- sound step dtau = dt/ns at or below about 0.0167 s (horizontal acoustic);
- dt at or below about 0.78·dx/U_max with smdiv 0.2, or 0.91·dx/U_max with
  smdiv 0.3 (smdiv 0.1 only reaches about 0.65);
- dt 0.2 s at 10 m failed in every run with s12 (with the jet at smdiv 0.2
  and 0.3, and in a jet-free 600 s run at smdiv 0.3). That is not an
  advective limit (the jet-free Courant number is about 0.08, and RK3 with
  5th-order advection holds to about 1.4); its cause was not isolated. A
  jet-free 180 s run at s16 and smdiv 0.1 was stable.

smdiv is a WRF namelist value (default 0.1). Raising it damps the acoustic
divergence more strongly every substep. It is not word-identical and changes
results, so it is a configuration choice, not a default change.

### Accuracy of the dt levers

Both cases restart from the same seeded state and compare at 120 s against
the dt 0.075 / s6 / smdiv 0.1 baseline. Pointwise numbers are rms
differences relative to the field's rms; "statistics" compares horizontally
averaged profiles of sigma_w and sigma_theta (worst level).

| case | change | pointwise u/v/w/theta | sigma_w | sigma_theta | mean u |
|---|---|---|---|---|---|
| WK82 solo | smdiv 0.2 | 1.8-3.5% | 0.1% | | ~1e-5 |
| WK82 solo | dt 0.1, s6 | 7-10% | 6.1% | | ~1e-5 |
| WK82 solo | dt 0.125, s8, smdiv 0.2 | 12-18% | 11.0% | | ~1e-5 |
| urban suite | Kessler (mp 1) | 0.1-0.6% | 0.0-0.1% | 0.0-0.1% | |
| urban suite | smdiv 0.2 | 1.6-4.3% | | | |
| urban suite | dt 0.1, s6 | 8-17% | 5.5% | | |
| urban suite | dt 0.125, s8, smdiv 0.2 | 12-27% | 8.4% | 10.8% | 0.077 m/s max |

These are spin-up snapshots. Pointwise differences of a turbulent field grow
with time whatever the change, so they mostly measure divergence of
trajectories, not bias. The smdiv change alone is small; the dt change is
the larger part. Mean wind and theta profiles are unchanged to the noise.
Time-averaged turbulence statistics against a second-seed noise floor
follow.

**Time-averaged statistics (urban suite, 64x64, no radiation, 600 s,
averaged over 300-600 s every 15 s, lowest 60 levels).** Each row is the rms
difference of the horizontally averaged profile from the dt 0.075 / s6 /
smdiv 0.1 baseline, relative to the baseline profile's rms. "seed2" is the
baseline with a different noise seed: it is the noise floor.

| run | ww (sigma_w²) | tt (sigma_theta²) | w'theta' | resolved TKE | u'w' | max mean-u diff | max mean-theta diff |
|---|---|---|---|---|---|---|---|
| seed2 (noise floor) | 6.9% | 3.0% | 9.3% | 5.1% | 20.5% | 0.030 m/s | 0.007 K |
| smdiv 0.2 | 0.9% | 2.0% | 1.6% | 0.3% | 2.2% | 0.003 m/s | 0.003 K |
| dt 0.1, s6 | 11.2% | 27.6% | 8.4% | 5.1% | 14.3% | 0.033 m/s | 0.011 K |
| dt 0.125, s12, smdiv 0.2 | 24.2% | 64.6% | 19.6% | 10.3% | 34.7% | 0.055 m/s | 0.044 K |
| dt 0.125, s8, smdiv 0.2 | 21.9% | 58.0% | 16.9% | 9.8% | 29.0% | 0.054 m/s | 0.033 K |
| dt 0.15, s10, smdiv 0.2 | 29.3% | 79.1% | 22.9% | 13.1% | 36.2% | 0.069 m/s | 0.041 K |
| Kessler (mp 1), dt 0.075 | 0.2% | 0.1% | 0.3% | 0.0% | 0.2% | 0.0003 m/s | 0.006 K |
| dt 0.2, s12, smdiv 0.3 | blew up | | | | | | |

The differences above the noise floor are one-signed, so they are a bias,
not noise. Averaged over the 60 levels, larger dt makes the resolved
turbulence **more energetic**:

| run | mean ww | mean tt | mean TKE | ww, lowest 10 levels | tt, lowest 10 levels |
|---|---|---|---|---|---|
| baseline | 0.0127 | 0.00312 | 0.0660 | 1.22e-4 | 0.0122 |
| seed2 | 0.0134 | 0.00315 | 0.0682 | 1.24e-4 | 0.0122 |
| smdiv 0.2 | 0.0128 | 0.00319 | 0.0661 | 1.21e-4 | 0.0124 |
| dt 0.1, s6 | 0.0139 (+9%) | 0.00356 (+14%) | 0.0703 (+6%) | 1.89e-4 (+55%) | 0.0152 (+25%) |
| dt 0.125, s12, smdiv 0.2 | 0.0155 (+22%) | 0.00437 (+40%) | 0.0745 (+13%) | 2.31e-4 (+89%) | 0.0191 (+57%) |
| dt 0.125, s8, smdiv 0.2 | 0.0152 (+19%) | 0.00416 (+33%) | 0.0742 (+12%) | 2.31e-4 (+89%) | 0.0184 (+51%) |
| dt 0.15, s10, smdiv 0.2 | 0.0161 (+26%) | 0.00455 (+46%) | 0.0770 (+17%) | 2.74e-4 (+125%) | 0.0206 (+69%) |

dt 0.2 / s12 / smdiv 0.3 blows up in this 600 s run even though this case
has no jet (winds of about 4 m/s). It is one run, and it changed both the
sound steps (dtau at the 0.0167 s edge) and smdiv, so it does not show that
dt 0.2 itself is unusable. It does show that 180 s probes can miss a late
blow-up, so the settings recommended below were rerun for 900 s (see
"Long runs").

So **smdiv 0.2 and Kessler are accuracy-neutral** (inside the noise floor in every
statistic), but **raising dt is not**. It is stable, the mean profiles stay
within about 0.07 m/s and 0.04 K, but near-ground w and theta variance grow by
50-125%. The canopy-level Courant number is small (winds of about 4 m/s), so
this is not advective truncation. dt 0.125 with 12 sound steps matches
dt 0.125 with 8, so the sound step is not the cause either: the bias grows
with the large step dt itself and is already 55% in near-ground w variance
at dt 0.1 (the FQ17 setting). The cause is the sixth-order filter's
per-step definition; see "dt bias: root cause" below.

### dt bias: root cause (2026-12-11)

WRF's sixth-order filter (`diff_6th_opt = 2`, `diff_6th_factor = 0.06` in
this suite) removes the fraction `diff_6th_factor` of the 2dx mode every
large step: `diff_6th_coef = diff_6th_factor*0.015625/(2*dt)`
(module_big_step_utilities_em.F), applied as a tendency over `dt`. Its
damping per second therefore goes as `1/dt`. Doubling dt halves the
near-grid-scale damping, and the near-ground eddies, shed at the building
edges, are exactly the scales it damps.

The probe: urban suite, 32x32x124, Kessler, no radiation, a 420 s run with
statistics over 180-420 s every 3 s (81 samples), host backend on pb. It
reports fluid-cell variances averaged over the lowest 10 levels (below
24 m) and the lowest 40 levels (below 235 m), as a change against dt
0.075 s / 6 sound steps:

| run | ww, 10 | ww, 40 | tt, 10 | tt, 40 | uu, 10 | w't', 10 |
|---|---|---|---|---|---|---|
| dt 0.075, seed 777 (noise floor) | +5% | -5% | +8% | +8% | +4% | +10% |
| dt 0.15, s10, smdiv 0.2 | **+128%** | +17% | **+33%** | +32% | +15% | +114% |
| same, `diff_6th_factor` 0.1164 (= 1-0.94^2, the 0.075 s rate per second) | +8% | +1% | -1% | -1% | 0% | +9% |
| same, `mix_upper_bound` 0.2 | +128% | +17% | +33% | +32% | +15% | +114% |
| no buildings: dt 0.15 vs dt 0.075 | +22% | -2% | +60% | +59% | +12% | +56% |

Matching the filter's rate per second removes the whole bias: every
statistic falls back inside the seed noise floor. The Smagorinsky/TKE
upper bound (`mix_upper_bound*dx^2/dt`) never binds here, since halving
it changes nothing to the last digit. The sound step was already ruled out
(s8 = s12). The bias also appears without buildings, so the obstacle
penalisation (`a/dt`) is not its source. The buildings make it larger in
w, because they feed the 2dx scales the filter damps.

Fix: correct-mode finding FQ20, `diff_6th_rate_per_second` (on by default,
off in exact mode). It composes `diff_6th_factor` over WRF's step
guideline, 6 s per km of grid spacing (0.06 s at 10 m), so the damping
per second no longer depends on dt. At 10 m the factor is then 0.0745 per
step at dt 0.075 s and 0.143 at dt 0.15 s. Exact mode keeps WRF's
per-step 0.06.

The same probe with FQ20 on (the default):

| run | ww, 10 | ww, 40 | tt, 10 | tt, 40 | uu, 10 | w't', 10 |
|---|---|---|---|---|---|---|
| dt 0.15 vs dt 0.075, both FQ20 | +9% | +3% | 0% | 0% | 0% | +12% |
| dt 0.075 FQ20 vs dt 0.075 WRF | -24% | -7% | -11% | -11% | -5% | -27% |

The dt bias is gone (at the noise floor). At 0.075 s the corrected filter
is stronger than WRF's (0.0745 against 0.06 per step), because 0.075 s is
above the 0.06 s guideline at 10 m. Near-ground variance falls by up to a
quarter against the WRF-arithmetic campaign baseline, at every dt.

### Long runs

The 180 s probes can miss a late blow-up, so the three recommended settings
were rerun in the urban suite with the 52 m/s jet, obstacles and Thompson
for 720 s each (the probe stops there because it skips radiation and the
12-min radiation output goes stale):

| dt (s) | sound steps | smdiv | Courant at the jet | 720 s |
|---|---|---|---|---|
| 0.125 | 8 | 0.2 | 0.66 | stable, w_max 2.3 m/s |
| 0.15 | 10 | 0.2 | 0.79 | stable, w_max 2.2 m/s |
| 0.175 | 12 | 0.3 | 0.92 | stable, w_max 2.3 m/s |

An hour-long run on the real d04 tree is still the check to do before
relying on any of them.

## Levers, ranked

"Word-identical" means the default path stays byte-identical in fast, strict
and exact numerics. Every lever that is not word-identical must be opt-in.

| # | lever | estimated d04/tree speed-up | accuracy / word identity | effort |
|---|---|---|---|---|
| 1 | Fix the nest-boundary instability so the jet-limited interior dt applies: dt 0.1/s6, or dt 0.125/s8 | **1.33x** (0.1/s6) to **1.56x** (0.125/s8) | **Done (2026-12-03): correct-mode FQ17, `rhs_ph_specified_x_fourth`, on by default.** The cause was WRF's rhs_ph skipping x columns 2/nx-3 on forced domains. dt 0.1/s6 is then a config change. **Extended (2026-12-03):** the remaining interior limit is divergence damping; with `smdiv` 0.2-0.3, dt 0.125/s8 to 0.175/s12 is stable in the 64x64 suite, the WK82 domain and the nest harness (1.56x modelled to 2.01x measured d04 cost); not yet run on the real d04 tree. Not word-identical (a config value); accuracy in "Accuracy of the dt levers" | done (config) |
| 2 | Partial-depth LES nest: run d04 only to a few km, below the jet, inside the 40 m parent | **about 1.4x on top of lever 1** (about 2.8x against the campaign) | Changes results; opt-in. The upper atmosphere comes from d03 | L, 4-5 PRs; see "Design: a partial-depth LES nest". Needs etac about 0.7 on the whole tree for a 2-3 km interface |
| 3 | Cheaper microphysics in the LES leaf (Kessler or a warm-rain scheme; fewer advected scalars) | Kessler measured at **1.32x** on CUDA and **1.62x** on Metal | Changes results; it is a configuration choice. Each advected scalar costs about 2.2 ms per step (advection, PD, diffusion). **Measured:** on the mostly cloud-free suite Kessler differs from Thompson by 0.1-0.6% pointwise and 0.0-0.1% in sigma_w/sigma_theta at 120 s | S (config) |
| 4 | Diffusion metric cache: compute rho = (1+qv)/alt, rdzw and zx/zy once per step, stored as quotients, instead of in every smag2d kernel at every point | **None measured (2026-12-03).** A rho cache prototype left the smag group at 36.5 ms; the kernels are not bandwidth- or divide-bound | Also not word-identical as prototyped: `smag2d_tke_faces` reads `alt` at k=0 for the surface flux | **dropped** |
| 5 | Domain split across cards (`[devices] count = 2`) | about **1.7-1.9x** on d04 with two cards (estimate; one halo swap per step on a 3 M-cell leaf) | **Broken with obstacles (2026-12-03):** sequential ranks fail with a shape mismatch (a slab attaches the full-domain faces) and threaded ranks segfault; the `[tiles]` streamed path fails the same way. Both are now **refused by name** with `obstacle_opt` (#1032) | M-L: slab-local face attach, then a byte-identity test against one card |
| 6 | Metal `mynn_surface_column` anomaly | **1.03x** on Metal only | Word-identical if it is a launch-shape or occupancy fix | S-M: root cause unknown |
| 7 | Batch `wrf_smag_vd_s` (10 launches to 2, multi-row like `flux_s_multi`) | **1.02x measured**: `vd_s` 3.19 to 0.99 ms, step 91.2 to 89.3 ms | Word-identical by construction (same per-point arithmetic). It goes in a new composed .cu (`smag2d_vd_s_multi.cu`) so the smag2d.cu pins do not move | PR #1046 (open when this was written): on by default once merged, `WOOF_SMAG_VD_MULTI=0` restores one launch per row |
| 8 | Level-parallel w-phi solve (`WOOF_ACOUSTIC_KPAR=1`, existing) | about **1.01x** (saves about 1 ms) | Not word-identical on CUDA; stays opt-in | none (exists) |
| 9 | Wider or narrower smag thread blocks | none measured (`_TPB` 32 or 64 against 128) | Word-identical | none |
| 10 | CUDA graphs, fused launches, fewer syncs | **under 1%** on d04 (GPU-bound); up to about 10% on d01/d02, which are 1.6% of the tree | Word-identical | M; not worth it here |
| 11 | Fuse the IBM into the momentum tendency | **under 0.5%** (obstacles are 0.4 ms of 92) | Word-identical only if the summation order is kept | M; not worth it |
| 12 | d04 history interval | 5-min history costs about 1%; 15-s history costs about 19% of d04 (240 frames per hour at about 3.5 s each, against 4,416 s per hour) | None | none: keep LES history at 1-5 min, or write a reduced field set |
| 13 | Radiation step | 0.3-0.9 s per call (measured on a shared card, so an upper bound) every 12 min, so under 0.1% | None | none |
| 14 | Time segmentation (independent segments in parallel) | wall-clock latency only; costs a spin-up hour per segment | None | exists (campaign practice) |

Precision and memory layout: the step is already float32 everywhere on the
fast path, and the diffusion kernels are not DRAM-bound (see the correction
under Baseline), so halving storage width would buy little there. fp16 or
bf16 state would roughly halve the traffic, but it is not credible for the acoustic and pressure fields and would
need a separate accuracy campaign. It is not recommended. The (nz, ny, nx)
layout with x fastest already gives coalesced access in every smag kernel. A
column-major layout would help only the implicit vertical solves (about 10% of
the step), and only if those kernels stayed the hot spot.

Physics wasted at LES scale: with PBL off and radiation every 12 min, the
only physics left on d04 are Thompson (11%), the surface layer and land
(about 1-2%) and the obstacles (0.4%). The real waste is microphysics and its
scalars in a dry or nearly dry urban LES (lever 3). The second waste is
resolving 124 levels to 20 km over a 1.5 km leaf, which lever 2 removes.

### Config levers measured

These are d04 size, with no radiation step, on Metal and on CUDA (pb A6000,
with nothing else on the card). Each run is 10 timed steps after 4 warm-up
steps.

| change | Metal ms/step | Metal speed-up | CUDA ms/step | CUDA speed-up |
|---|---|---|---|---|
| base | 250 | 1.00 | 91.9 | 1.00 |
| mp_physics 1 (Kessler) | 155 | 1.62 | 69.8 | 1.32 |
| km_opt 3 | 250 | 1.00 | 90.5 | 1.02 |
| moist_adv_opt 0 | 254 | 0.98 | 89.7 | 1.02 |
| diff_6th_opt 0 | | | 91.8 | 1.00 |

km_opt 3 (3-D Smagorinsky) buys almost nothing because it runs the same
smag2d kernels as km_opt 2. Only the TKE equation goes away. On CUDA,
Kessler saves 9.5 ms of microphysics. It also saves 8 ms of diffusion and
5 ms of scalar advection, because there are fewer moist scalars to carry. The
CUDA sixth-order-filter row may have overlapped another job at its end (its
kernel sum exceeds its wall time); read it only as "no large gain".

## Design: a partial-depth LES nest (lever 2)

Status (2026-12-11): built for an urban LES leaf. Items 1, 2, 4 and 5 below
are done; 3 stays as designed (damp_opt 3 is dropped on the child, emdiv is
refused). Item 6 (restart) was built 2026-12-21.

- **LES mixing on the band** (`woof/core/partial_nest_run.py`, "LES
  mixing"). km_opt 2 (TKE) and 3 (3-D Smagorinsky) with diff_opt 2 and no
  PBL scheme run on the child with the dycore's own mixing package, whose
  model-top conditions (zero stress and heat flux, TKE's wall dissipation at
  the top level) close the fluxes at the interface. TKE stays the child's
  own: WRF gives `tke` no boundary or nest-interpolation flags
  (Registry.EM_COMMON `state real tke ... r`), so a full-depth WRF nest is
  not forced with it either. Every other km_opt mixing stays refused.
- **etac.** The refusal for a terrain-following interface now names the etac
  that would make it pure pressure (`set etac above <eta of k_top>`).
- **Obstacles.** The child builds its faces from its own truncated levels.
  A building that reaches the top zone (the interface down to `strip_width`
  levels below it) is refused by name.
- **Lateral rows.** The band is a nested domain, so FQ17
  (`rhs_ph_specified_x_fourth`) runs on its frame as on any nest.
- **Test case.** `woof.verify.partial_nest_envelope.build_urban_les` builds
  a 40 m periodic root (24 x 24, 40 levels to 4 km, etac 0.8) over a block
  city, with a 10 m band (ratio 4, 48 x 48) to the first pure-pressure level
  above eta 0.66 (level 30, about 1.3 km). Both grids run km_opt 2 with
  obstacles and a 0.1 K m/s surface heat flux. Over 30 s on the host backend
  the band stays finite. TKE (up to 0.65 m2/s2) and w (up to 1.6 m/s) live
  below the building tops. The top zone's w stays under 0.021 m/s and the
  interface's under 0.001 m/s (`tests/test_partial_nest_les.py`).
- **Restart.** A band tree writes checkpoints at `restart_interval_s` and
  resumes with `--restart`. The interface planes, strips and lateral tables
  need no storage: at a root step boundary the parent's next step and the
  FORCE after it rebuild them all. A resumed run writes the continuous run's
  next checkpoint word for word (`tests/test_partial_nest_restart.py`: one
  band, a chain, one-way with map factors, moist physics with radiation, the
  urban LES leaf). A WRF restart file (wrfrst) stays refused.
- **Not done.** The accuracy questions below (band
  against a full-depth 10 m run at the same dt); a d04-sized timing.

The 2026-12-03 design follows unchanged.

### What it buys

With the dt fixes above, a full-depth leaf reaches dt 0.175 s, and it is
still the jet aloft that sets it. What is left is that d04 carries 124 levels to 20 km over a 1.5 km domain. Above about
2-3 km a 10 m grid resolves nothing: the layers there are 150 m to 2.2 km deep
(aspect ratio up to 220), and the parent at 40 m already carries that air.
With the urban suite's stretching, the levels below each height are:

| interface height | levels below | share of 124 |
|---|---|---|
| 1 km | 65 | 52% |
| 2 km | 80 | 65% |
| 3 km | 89 | 72% |
| 4 km | 95 | 77% |

Most of the d04 step scales with the number of levels. With the interface at
3 km, the step cost model above scales to about 51.6 ms plus 1.46 ms per
acoustic substep. The jet stays in the parent, so the child's dt is limited
only by the winds below 3 km. Without the jet the suite is stable at dt 0.2 s
with 16 sound steps over 180 s and blows up at 0.3 s with 24 ("What limits
dt"), but dt 0.2 / s12 / smdiv 0.3 blew up in a 600 s jet-free run
("Accuracy of the dt levers"). So 0.2 s is an optimistic planning figure
that needs its own stability work. At the 0.175 s that is measured stable,
the band's gain is only the level count. Estimated wall time per simulated
hour of d04, from the measured d04 steps (90.1 ms at s6, 104.6 ms at s12, so
about 74.1 ms fixed plus 1.60 ms per substep), with the band at 72% of
that:

| d04 | ms/step | steps/h | s per simulated h | vs campaign |
|---|---|---|---|---|
| full depth, dt 0.075, s6 (campaign) | 90.1 | 48,000 | 4,325 | 1.00x |
| full depth, dt 0.175, s12, smdiv 0.3 | 104.6 | 20,571 | 2,151 | 2.01x |
| 3 km interface, dt 0.175, s12 | 75.3 | 20,571 | 1,549 | 2.79x |

So on top of the dt levers the partial-depth nest is worth another
about 1.4x on d04, not the 2-2.5x estimated before the dt work, because most
of the dt part of that estimate is now available to a full-depth leaf too.

### What exists

`woof/core/partial_nest.py`, `partial_nest_dyn.py`, `partial_nest_run.py`
and `partial_nest_physics.py` (plans/sorted-mapping-hummingbird.md Phase D)
run a child that is its parent's own discrete column cut at a pure-pressure
full level `k_top`. It has a mass flux through its top, interface forcing
SINT-interpolated from the parent each acoustic substep, a top
specified/relaxation zone, moist scalars through the interface, radiation
columns, one band or a chain, and theta feedback (`feedback = 0` gives a
one-way band). It is configured with a `[[domain]] partial_nest` table.

### What is missing for an urban LES leaf, and the work for each

1. **km_opt 2 (TKE) mixing.** It is refused today ("its vertical fluxes close
   on a lid"), and `tke` on the child is refused. Work:
   - Close the child's vertical diffusion at the interface with a zero-flux
     top, as WRF does at its model top. With a one-way band nothing feeds
     back, so the lid is only wrong by the parent's mixing across the
     interface, which is small if the interface is well above the boundary
     layer.
   - Carry `tke` as a scalar through the interface: its value above is 0 or
     the tke_seed floor, since the parent above runs km_opt 2 too or no TKE.
   - Run the horizontal smag2d operators on the child's levels only.
   - Effort: M, about one PR, mostly launcher plumbing plus a refusal change.
2. **Interface height and etac.** The interface must be a pure-pressure level
   strictly above etac. With WRF's default etac 0.2 that means above about
   11 km, which removes the gain. With a 20 km top (p_top about 55 hPa) a
   3 km interface sits near eta 0.68 and a 2 km one near 0.78, so they
   need etac of about 0.7 and 0.8 respectively, strictly above the
   interface's eta, on the whole tree (the parent d03 shares the coordinate). That is a valid
   WRF setting (hybrid_opt 2, etac up to 1 - small), but over steep terrain
   it pulls pressure-coordinate levels close to the ground, so check the
   d03 terrain first. Effort: S (configuration plus a refusal message that
   names the etac needed).
3. **damp_opt 3 and emdiv.** Both are refused on the child. The child has no
   model top, and its top relaxation zone replaces the damping layer: drop
   damp_opt 3 on the child (child_damp_opt does this already) and leave the
   parent's layer above the interface. emdiv (the external-mode filter) needs
   a column-mass form for a column with a flux top, or it stays off on the
   child (smdiv is the filter that matters here; see "The interior limit at
   dt 0.125 s"). Effort: S to M.
4. **Obstacles.** Buildings are below the interface by construction (the
   tallest block in the suite is 300 m). `obstacles.attach` builds faces from
   the child's own grid, so it should work unchanged on a band. Add a refusal
   if any building reaches within the top relaxation zone. Effort: S, plus a
   test.
5. **Lateral boundaries.** A band's lateral frame is its parent's below the
   interface. FQ17 (`rhs_ph_specified_x_fourth`) applies to the band's own
   lateral rows as to any nested domain; check that the band's rhs_ph runs
   the specified branch. Effort: S (a test).
6. **Restart.** (Built 2026-12-21, see Status; the text here is the design.)
   Bands write no checkpoints today (`restart_interval_s = 0` in
   partial_nest_run). An urban LES needs restart for spin-up reuse and for
   segmenting. Work: add the band's child state, its interface time levels
   (start/end planes of the current parent step) and `stats` to the
   checkpoint writer and the nest restart classification, and prove a
   restarted band is byte-identical to a continuous one. Effort: M-L, the
   largest item.
7. **Exact mode.** Bands run in the default arithmetic build only. That is
   fine for this lever (it is opt-in and changes results by design).

Total: about 4-5 PRs (L overall). Prototype only after items 1 and 2 are
agreed, since they decide whether the gain survives: if the d03 terrain
forbids etac about 0.7, the interface must go above about 11 km and the lever
is worth little.

### Accuracy questions to answer before relying on it

- What the zero-flux lid at the interface does to the boundary-layer top when
  the urban plume or a deep convective boundary layer reaches it.
- Whether a one-way band leaves a theta or u jump at the interface that the
  relaxation zone has to absorb every parent step.
- The resolved TKE and w variance below 1 km against a full-depth d04 at the
  same dt (the statistics method of "Accuracy of the dt levers").

## Thompson at a lower cadence

Not built. Thompson is 9.7 ms of the 92 ms d04 step (11%). Calling it every
second step would save about 5% and is not a WRF option (WRF calls
microphysics every step; there is no `mp_cadence`). In a dry or mostly
cloud-free urban LES, Kessler (or `mp_physics = 0` when the case is dry)
already removes the scheme and its extra scalars for 1.32x on CUDA and 1.62x
on Metal, and differs from Thompson by under 1% there. So a cadence option is
not worth its accuracy campaign; use the cheaper scheme instead.

## Recommendations

1. d04 is GPU-bound, but its diffusion kernels are not DRAM-bound either
   (see the correction under Baseline). Launch-overhead work and metric
   caching do not help this tree.
2. The largest wins are in dt and domain depth, not in kernels. But dt
   above the campaign's 0.075 s cost **accuracy** in WRF's arithmetic: +50-125%
   near-ground w variance at dt 0.125-0.15 ("Accuracy of the dt levers").
   The cause is the sixth-order filter's per-step definition ("dt bias: root
   cause"). Correct mode's FQ20 (`diff_6th_rate_per_second`, the default)
   removes that bias. In exact mode, or with FQ20 skipped, treat a larger
   dt as a speed/fidelity choice and validate it against a dt 0.075 run.
3. Urban LES configuration for a 10 m leaf when speed matters more than
   near-ground variance fidelity (all WRF namelist values; none is a default
   change):
   - `smdiv = 0.2`: accuracy-neutral on its own (inside the noise floor), and
     it removes the interior stratospheric instability; use it whenever
     dt > 0.1;
   - `time_step`: at or below 0.78·dx/U_max with `smdiv = 0.2`, or
     0.91·dx/U_max with `smdiv = 0.3`, where U_max is the strongest wind
     anywhere in the column (usually the jet aloft, not the canopy wind),
     and in any case no more than 0.175 s at 10 m: dt 0.2 failed in every run, including a weak-wind one;
   - `time_step_sound`: at least dt/0.0167 (dt 0.125 needs 8, 0.15 needs
     10, 0.175 needs 12);
   - `epssm` 0.5, as the suite and the campaign use (all probes here ran
     with it), and FQ17 on (the default);
   - for d04 under a 52 m/s jet: **dt 0.15, ns 10, smdiv 0.2** (1.81x on
     d04, 1.67x on the tree) or **dt 0.175, ns 12, smdiv 0.3** (2.01x /
     1.82x). dt 0.125 / ns 8 / smdiv 0.2 is the conservative choice
     (1.56x / 1.48x);
   - keep the parent's own dt within its limits: at ratio 4 the 40 m
     parent fails at 0.6 s. Ratio 2 (parent 0.3-0.35 s, 6 sound steps) was
     tested and is stable; ratio 3 was not. Give the parent the same smdiv
     as the child;
   - none of these settings has been run on the real d04 tree (terrain,
     lateral boundaries, two-way feedback); do a short d04 run first;
   - `mp_physics = 1` (Kessler) in the leaf for a dry or nearly dry case
     (measured: 1.32x CUDA, 1.62x Metal, inside the noise floor on the
     suite). `0` for a fully dry case should be cheaper still, but was not
     measured. Built (2026-12-11): set it on the leaf's `[[domain]]` table
     only; the parents keep Thompson. A full-depth leaf takes the MP8 -> MP1
     edge two-way or one-way; a partial-depth band takes it one-way, or
     two-way with the parent's ice kept (2026-12-21)
     (`tests/test_urban_les_kessler_leaf.py`).
4. Give LES leaves a partial-depth nest (lever 2, about 1.4x more) only after
   the etac question is settled on the target terrain.
5. `[devices]` and `[tiles]` are refused with `obstacle_opt` (#1032). Making
   them work needs slab-local obstacle faces.
