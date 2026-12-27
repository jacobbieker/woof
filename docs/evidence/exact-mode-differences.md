# Where ordinary exact mode differs from WRF

Exact mode is meant to run WRF word for word. Two things carry that name today:

- **Ordinary exact mode**: exact mode in a normal process. How it is chosen differs by route, see [Choosing exact mode](#choosing-exact-mode).
- **The strict process**: `GPUWM_WRF_EXACT=1`. The comparisons with compiled WRF run here.

Some of WRF's rules are followed only in the strict process. In ordinary exact mode these differ from WRF by a rule, not only by the order of the arithmetic. This page lists them. The plan is that ordinary exact mode follows WRF's rules everywhere, so that only the arithmetic differs. Exact results will change when that is done. Default (corrected) runs are not part of this plan.

Read on 27 December 2026. **Line numbers are those of commit `615e6d527`**, the head of the 1.2.13 sync (#1909) on that day, not of `main`. Paths are below `woof/`, unless they start with `tests/`. Every item must be checked again on the merged code before anything is built. WRF line numbers are from 4.8.1.

## Choosing exact mode

Before the differences below matter, a run has to be in exact mode. In an ordinary process that is harder than it looks. This was measured on the 1.2.13 sync branch by building configurations, without running a forecast. The regional check used one domain with Noah-MP and Thompson, where 48 correction keys exist.

| Regional model | Corrections on | Compiled text |
|---|---|---|
| Nothing set | 48 of 48 | corrected |
| `WOOF_PHYSICS_EXACT=1` alone | 48 of 48 | WRF's: a mixture of both modes |
| `woof_quirk_corrections = "none"` | 23 of 48: it covers only the fork's own list | not checked |
| All 48 keys set to false by name | 0 of 48; the run then marks itself exact | WRF's |
| Strict process | 0 of 48 | WRF's |

- **There is no single key for it.** `physics.mode` is not a key of the regional configuration (`docs/public/CONFIGURATION.md` 1690), although several comments and documents name it.
- **`physics_mode` is another setting.** It accepts `wrf-faithful` and `arwen-patched`. The branch at `experiment.py` 5349, which should choose WRF's sun for `exact`, can therefore never run.
- **The hexagonal model with this model's column physics** leaves every correction on under `--physics-mode exact`, unless the process is strict. The effect on a forecast is given under [The hexagonal model](#the-hexagonal-model). The repair is written and follows the 1.2.13 sync as its own pull request.

Three settings are not correction keys, so they keep their ordinary value even when all 48 keys are false:

| Setting (`config.py`) | Ordinary process | WRF, and the strict process | Affects |
|---|---|---|---|
| `solar_generation` (1595) | `almanac` | `wrf_480` | forecast |
| `seaice_prognostic` (2216) | on | off | forecast, with ice or cold open water |
| `noahmp_snow_tinit` (566) | 2 | 1 | start, Noah-MP with snow |

## How each item was established

| Mark | Meaning |
|---|---|
| read | The branch in the source was read. Nothing was run. |
| composed | The kernel text that each mode compiles was put together and compared. |
| measured | A run showed the difference. |

No item has a WRF reference case that shows it. Each repair needs one.

The last column of the first table says whether `GPUWM_NUMERICS=strict` alone, without the strict process, already follows WRF.

## Differences in the forecast

| No. | What ordinary exact mode does | What WRF does | Where | How | Numerics strict alone |
|---|---|---|---|---|---|
| 1 | Sets negative moist species to zero at the end of the transport, which adds water | Keeps them; `rk_update_scalar` and `rk_update_scalar_pd` have no floor (`module_em.F` 1587, 1803) | `core/moist.py` 1631, 1641, 1717, 1724, 1821, 1885; `core/kernels/pd_advection_fast.cu` 258. Strict: `core/moist.py` 1203, 1226 | read, measured | no |
| 2 | Keeps the source's cloud, rain and ice at the edges of a specified outer domain | Uses vapour alone unless `have_bcs_moist` is set | `boundary_fields.py` 207–225 | read | yes |
| 3 | Limits YSU's explicit entrainment flux by a Courant number | No limit | `core/kernels/ysu_480.cu` 711 | composed | no |
| 4 | WSM3: always counts the last fall term in the ground rain, and uses a repaired search when the fall is remapped | Counts it only below freezing (`module_mp_wsm3.F` 602–606); original search | `core/kernels/wsm3.cu` 489, 286 | composed | no |
| 5 | Slab land surface: caps the top soil layer at freezing under snow for any non-zero `IFSNOW` | Only for `IFSNOW = 1` (`module_sf_slab.F` 455) | `core/kernels/slab.cu` 165 | composed | no |
| 6 | Vertical order 5: replaces WRF's low-order flux by a semi-Lagrangian one where the vertical Courant number is above 1 | `flux_upwind` on every face (`module_advect_em.F` 7462–7543) | `core/state.py` 533; `core/moist.py` 542, 1322 | read | no |
| 7 | Grell-Freitas (3) and, for vapour, Tiedtke (6): takes the advective forcing from the first Runge-Kutta stage | `set_tend` runs at every stage, so the last one stays (`module_em.F` 654 and 1366) | `core/dycore.py` 1285, 6388; `core/moist.py` 1020, 1196, 1213; `core/tiedtke.py` 266; `core/gf.py` 541; `core/gfl.py` 181 | read | no |
| 8 | Works out the parent's pressure and density again after feedback from a nest, and at each step's first stage | Keeps those the solver left | `core/nest.py` 2076; `core/dycore.py` 6930 | read | no |
| 9 | Applies sixth-order diffusion and coordinate mixing of scalars at another point of the step, with another column mass | After the first acoustic loop, with that loop's mass | `core/dycore.py` 3023, 3704 | read | no |
| 10 | Old RRTMG with MYNN cloud: applies its own rule for particle sizes where MYNN adds cloud | Leaves the sizes as supplied | `core/rrtmg_legacy.py` 2793 | read | no |
| 11 | `aer_opt = 3`: uses the first interface's pressure in the halo above the top | Zero there | `core/wrf_stock_aer3.py` 19 | read | no |
| 12 | Stops long loops inside the schemes after 20,000 passes (fall and mixing passes, table searches). Only a step that has gone unstable reaches this | No limit | `core/pass_bound.py` 27, 80–84 | read | yes |

### Notes

**Item 1** has three parts that must change together.

- *The floor.* It was measured on a 1 km squall line of 90 minutes (900 steps), on one GPU, with the rest of the model unchanged. The table gives the water made (+) or lost (−) in kg, with its share of the rain:

  | Run | Transport and mixing | Scheme | Rain |
  |---|---|---|---|
  | WDM5 (14), default mode | +2.83 × 10⁸ (20 %) | −9.5 × 10⁴ | 1.41 × 10⁹ |
  | WDM5, sixth-order filter off | −8.2 × 10⁴ | −6.4 × 10⁴ | 1.53 × 10⁹ |
  | WDM5, strict process | +1.4 × 10⁴ | +1.32 × 10⁸ (9.5 %) | 1.38 × 10⁹ |
  | Thompson (8), default mode | +3.8 × 10⁷ (0.3 %) | not from the floor | 1.26 × 10¹⁰ |
  | Thompson, filter off | −7.7 × 10⁴ | not from the floor | 1.43 × 10¹⁰ |
  | P3 (50), default mode | +4.5 × 10⁷ (1.2 %) | +3.9 × 10⁴ | 3.80 × 10⁹ |
  | P3, filter off | +2.3 × 10⁴ | +4.7 × 10⁴ | 3.63 × 10⁹ |
  | P3, strict process | +1.8 × 10⁴ | −7.6 × 10⁷ (see below) | 5.68 × 10⁹ |

  The whole storm was not run in ordinary exact mode. Over the first ten steps with WDM5 it gained 1.80 × 10⁶ kg there, against 1.85 × 10⁶ kg in default mode.

  In all three schemes the negative values come from the sixth-order filter alone (`diff_6th_opt = 2`): it checks the direction of a flux but not whether the cell holds that much water. WRF has the same check (`module_big_step_utilities_em.F` 6469–6480). In the strict process the transport conserves water. WDM5 then sets the negatives to zero and gains as much, one stage later. P3 returns them to vapour, so no water is added. The strict runs also differ from default ones by WRF's other rules, so their rain cannot be compared directly.

  P3's loss in the strict process is a separate matter, and it is WRF's. P3 works out its fallout with the full pressure over (287.15 × T) (`module_mp_p3.F` 2323) and so leaves the vapour out of account, while the model's layers hold dry air. Ice that falls into moister layers then loses mass. With P3's own density, 96 % of the first step's loss disappears. Default mode corrects this (`P3_DRY_DENSITY`).
- *NSSL (18).* Its ordinary version floors vapour, masses and numbers at the end (`final_bounds`, `core/kernels/nssl2_fused_gs_default.cu` 514, called at 3246). The strict version and WRF have no such floor. WRF later returns the residue to vapour.
- *Checks that stop a run.* An ordinary process refuses negative water in the health check (`core/health.py` 484–575) and in RTE+RRTMGP (`core/rrtmgp.py` 1806, 2437, 3696, 3719). In a strict process the health check allows WRF's negatives, and the radiation reads them as zero (5739).

What the schemes do with a negative input decides how much the floor matters:

| Scheme | Negative water, in WRF and here |
|---|---|
| 1–9, 11, 13–16, 24, 26–30, 38, 95, 97, 106, 900 | set to zero, so the water is added one stage later |
| 18, 50–53, 55, 56 | returned to vapour, so no water is added |
| 10, 40 | returned to vapour below 90 % humidity for small amounts, otherwise set to zero |

NSSL, Morrison and P3's cloud water were checked twice at the source; the others were read once. Not settled: older Thompson and TEMPO versions, and NSSL's fallout with negative input. How the boundary-layer, cumulus and old RRTMG codes read negatives was not surveyed.

**Item 6** does not depend on the WRF release: `module_advect_em.F` is identical in 4.7.1 and 4.8.1. The semi-Lagrangian flux comes from NOAA's HRRR version of WRF. The strict process already tells the two apart by the namelist (`diff_6th_factor2`, or NOAA's pair of dynamics options), and the repair can use the same test.

**Item 7**: the two releases also agree on the stage. In these lists they differ only in the name of scheme 3 (`GFSCHEME` in 4.7.1, `GFLSCHEME` in 4.8.1).

## Differences in the start only

| What | Where | How |
|---|---|---|
| Skin temperature of water, soil and snow on ice, canopy water | `ingest/open_water.py` 20–25 | read |
| Frozen lakes | `core/lake.py` 350 | read |
| Missing number concentrations at the edges, Morrison family | `ingest/wrfinput.py` 3212 | read |
| Choice of `real.exe`'s start | `case_data.py` 1315 | read |
| Lookup tables made on the GPU | `table_assets.py` 475; `physics_compat.py` 360 | read |

## Differences in the output only

| What | Where | How |
|---|---|---|
| Reflectivity in the first frame | `core/refl.py` 1722 | read |
| Surface fields in the first frame | `core/start_surface.py` 68, 157 | read |
| RUC energy sums | `core/physics.py` 4555 | read |
| Hail diagnostic for more schemes | `core/hail.py` 145 | read |
| Reflectivity used for hourly maxima | `core/nwp_diagnostics.py` 146 | read |
| Settled cloud water booked for NSSL | `core/nssl2_driver_support.py` 447 | read |
| Fill value of downward longwave before the first radiation call | `core/physics.py` 9299 | read |

## Not compared

For these four, ordinary and strict processes run separate implementations. They were not compared line by line, so further differences of rule may be in them.

| Scheme | Where the two part |
|---|---|
| Thompson (8) | `core/microphysics.py` 679 |
| YSU 4.6.1 | `ysu_generations.py` 50 (`YSU_STRICT_ARMS`) |
| NSSL (18) | `core/kernels/nssl2_fused_gs_default.cu`; one difference found, see item 1 |
| RTE+RRTMGP | its `*_default.cu` kernels; one difference found: Planck fractions leave out pressure and water vapour (`core/rrtmgp.py` 6242) |

In the acoustic, dynamics, mixing and advection kernels, only the Python branches and the comments at the strict switches were read. A small difference of rule could still be there. The rest of what was read differs only in arithmetic: the order of sums, one or two divisions, the base value of theta, library functions, fused operations and very small numbers.

## The hexagonal model

See also [Choosing exact mode](#choosing-exact-mode). Nothing like item 1 was found: its floor on the last scalar stage is MPAS's own (8.4.2, `mpas_atm_time_integration.F` 5774 and 2799). In the hexagonal model's own code, exact and strict take the same path through `keeps_original()` (`hex/numerics.py` 88). It does not hold for a whole forecast that uses the regional model's column schemes, as measured below; the cause is open. The branches for strict alone are compile options, a bound at `hex/cuda_physics_v841.py` 1392, a refusal at the start (`hex/mpasphys/forecast_v842.py` 331), start repairs that a user names (`hex/start_corrections.py` 73) and repeats of ensemble members. When a hexagonal run uses the regional model's column schemes, items 3 to 5 can reach it through them.

Two routes were run with the repair described above, for one hour each: a regional 2.5 km storm case with 9,685 cells, CUDA, in strict numerics. Route A is the frozen column route. Route B is `arwen_mpas_column` with Thompson, Grell-Freitas and MYNN named.

| Compared | Start frame | Later |
|---|---|---|
| `--physics-mode exact` alone, before against after the repair | surface sunshine differs by up to 6.6 W/m2, in every cell | after 1 h, 2 m temperature differs by up to 2.2 K on route A and 2.8 K on route B |
| Repaired against the strict process | radiation is word-identical | after 1 h, 2 m temperature differs by up to 1.64 K on route A and 1.61 K on route B |
| Repaired, with the strict process's compile options and macros, against the strict process | route A: 0 of 96 fields differ; route B: latent heat and moisture flux differ in one cell, in the last bit | after 30 minutes, 66 fields differ on route A and 62 on route B |

The temperatures are the largest values in a single cell. On route A they are effects of the setting, not of a forecast that fails to repeat itself: there, exact mode and the strict process were each run twice for 30 minutes, and each pair is word-identical (0 of 96 fields in 7 frames). Route B was not repeated, so for its values this is not shown.

The compile options and macros alone do not remove the later differences, so something else that reads `GPUWM_WRF_EXACT` matters too. From reading, branches taken at run time are the likely place. Which ones, or whether the compile path of some kernel escaped the test, was not measured.

## Why the tests do not show this

The tests against WRF's words run in the strict process, or on input where the rule makes no difference. For item 1, `test_rk_update_scalar_matches_compiled_wrf471` (`tests/test_bigstep_rk_wrf471_parity.py` 52) runs with the floor on. None of WRF's reference values in its seven cases is below zero, so it passes either way.

## Suggested order

First, one key that puts a whole run in exact mode, with the three settings above included. Without it most users who ask for exact mode do not get it. The order after that is a judgement of the effect on a real forecast. Only item 1 has been measured. Each step is a small PR with a WRF reference case that fails before the change.

| Step | Item | Why here |
|---|---|---|
| 1 | 1, with NSSL's floor and the two checks | Every run with moisture, every step |
| 2 | 2 | Every real-data run with cloud in its boundary files |
| 3 | 8 | Every run with feedback from a nest |
| 4 | 9 | Every run with the sixth-order filter or coordinate mixing |
| 5 | 7 | Runs with Grell-Freitas or Tiedtke |
| 6 | 3 | YSU, where a weak inversion lets the flux cross layers |
| 7 | 4 and 5 | One scheme or one option each |
| 8 | 6 | Only vertical order 5, where the Courant number is above 1 |
| 9 | 10, 11, 12 | Rare combinations, or a limit that is seldom reached |
| 10 | Start | After the forecast |
| 11 | Output | Last; the forecast itself is unchanged |

The four implementations that were not compared need their own reading. Thompson comes first, because it is the most used.
