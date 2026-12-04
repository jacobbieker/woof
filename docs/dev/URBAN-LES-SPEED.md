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
fixed by kernel launches is wrong for d04.** The leaf is bandwidth-bound and
it is nearly the whole bill. Anything that only removes launches or syncs
(CUDA graphs, fewer readbacks) moves the tree by under 1%.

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
2. **Advective, set by the jet aloft.** The interior goes unstable between
   Courant 0.65 and 0.73 at the jet level. That is about dt 0.13 s at 10 m
   with a 52 m/s jet.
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
That differs from the suite's periodic probes above (stable at 0.125/s8),
which run with map factors, Coriolis and moisture; the dry WK82 harness has
no map factors and so takes the column w-phi kernel. So the claim this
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
| dt 0.125, s8 (if the d04 interior allows it) | 98.1 | 28,800 | 2,825 s | 3,348 s | 1.48x |

Cost model, from the d04 measurement: about 71.7 ms of each step does not
depend on the sound-step count, and each acoustic substep costs about
2.03 ms. A step with ns sound steps runs 1 + ns/2 + ns substeps.

## Levers, ranked

"Word-identical" means the default path stays byte-identical in fast, strict
and exact numerics. Every lever that is not word-identical must be opt-in.

| # | lever | estimated d04/tree speed-up | accuracy / word identity | effort |
|---|---|---|---|---|
| 1 | Fix the nest-boundary instability so the jet-limited interior dt applies: dt 0.1/s6, or dt 0.125/s8 | **1.33x** (0.1/s6) to **1.56x** (0.125/s8) | **Done (2026-12-03): correct-mode FQ17, `rhs_ph_specified_x_fourth`, on by default.** The cause was WRF's rhs_ph skipping x columns 2/nx-3 on forced domains. dt 0.1/s6 is then a config change; 0.125/s8 is untested on d04 | done |
| 2 | Partial-depth LES nest: run d04 only to a few km, below the jet, inside the 40 m parent | **2.0-2.5x** (dt 0.2/s16 without the jet, and about 20% fewer levels) | Changes results; opt-in. The upper atmosphere comes from d03 | L. `woof/core/partial_nest.py` exists, but it needs a pure-pressure interface at or above etac, diff_opt 1 / km_opt 4 in the band, two-way feedback and no checkpoints. LES needs km_opt 2, obstacles, one-way feedback and restart |
| 3 | Cheaper microphysics in the LES leaf (Kessler or a warm-rain scheme; fewer advected scalars) | Kessler measured at **1.32x** on CUDA and **1.62x** on Metal | Changes results; it is a configuration choice. Each advected scalar costs about 2.2 ms per step (advection, PD, diffusion) | S (config) |
| 4 | Diffusion metric cache: compute rho = (1+qv)/alt, rdzw and zx/zy once per step, stored as quotients, instead of in every smag2d kernel at every point | 15-25% of diffusion, so about **1.06-1.12x** on the step (estimate) | Stored quotients round as the in-kernel ones do, so it can be word-identical. Each kernel must be checked for FMA contraction against the stored value (see `smag2d_w_faces.cu`'s header). Rebinds the rounding baseline | L: about 20 kernels and their launchers |
| 5 | Domain split across cards (`[devices] count = 2`) | about **1.7-1.9x** on d04 with two cards (estimate; one halo swap per step on a 3 M-cell leaf) | Byte-identical by contract. **Unverified with obstacles:** the rank factory and `tilestream/ranks.py` do nothing about `obstacle_opt`, and a slab attaches its faces lazily from the full-domain product. It needs a test or a refusal first | M: an obstacle slab test, then wiring |
| 6 | Metal `mynn_surface_column` anomaly | **1.03x** on Metal only | Word-identical if it is a launch-shape or occupancy fix | S-M: root cause unknown |
| 7 | Batch `wrf_smag_vd_s` (10 launches to 1, multi-row like `flux_s_multi`) | about **1.02x** | Word-identical by construction (same per-point arithmetic). It goes in a new composed .cu so the smag2d.cu pins do not move | M (mostly process: new pins and FTZ claims) |
| 8 | Level-parallel w-phi solve (`WOOF_ACOUSTIC_KPAR=1`, existing) | about **1.01x** (saves about 1 ms) | Not word-identical on CUDA; stays opt-in | none (exists) |
| 9 | Wider or narrower smag thread blocks | none measured (`_TPB` 32 or 64 against 128) | Word-identical | none |
| 10 | CUDA graphs, fused launches, fewer syncs | **under 1%** on d04 (GPU-bound); up to about 10% on d01/d02, which are 1.6% of the tree | Word-identical | M; not worth it here |
| 11 | Fuse the IBM into the momentum tendency | **under 0.5%** (obstacles are 0.4 ms of 92) | Word-identical only if the summation order is kept | M; not worth it |
| 12 | d04 history interval | 5-min history costs about 1%; 15-s history costs about 19% of d04 (240 frames per hour at about 3.5 s each, against 4,416 s per hour) | None | none: keep LES history at 1-5 min, or write a reduced field set |
| 13 | Radiation step | 0.3-0.9 s per call (measured on a shared card, so an upper bound) every 12 min, so under 0.1% | None | none |
| 14 | Time segmentation (independent segments in parallel) | wall-clock latency only; costs a spin-up hour per segment | None | exists (campaign practice) |

Precision and memory layout: the step is bandwidth-bound and already float32
everywhere on the fast path. fp16 or bf16 state would roughly halve the
traffic, but it is not credible for the acoustic and pressure fields and would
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

## Recommendations

1. Treat d04 as a bandwidth-bound kernel problem. Launch-overhead work does
   not help this tree.
2. The largest wins are in dt and domain depth, not in kernels:
   - the nest-boundary instability is fixed (lever 1, FQ17): run d04 at
     dt 0.1 s with 6 sound steps (1.33x), and try 0.125 s with 8;
   - give LES leaves a partial-depth nest (lever 2, 2-2.5x).
3. For a dry or nearly dry urban LES, choose a cheaper microphysics in the
   leaf (lever 3, 1.3-1.6x, a configuration change).
4. The kernel-side win worth landing is the diffusion metric cache
   (lever 4). The vd_s batch (lever 7) is word-identical but small.
5. Before anyone runs a split d04 (lever 5), make `[devices]` with
   `obstacle_opt = 1` either tested or refused.
