# WRF 4.8.1 dycore confirm (P1b: R1, R4)

Checks the WOOF-ArWen dycore in exact mode, word for word, against native WRF 4.8.1 and
native WRF 4.7.1 on one real-data case, at both settings of `mu_relax_generation`:

- `wrf_481` (the default) against native 4.8.1: change R1 holds the stage-1 lateral MU
  relaxation (`dyn_em/module_bc_em.F` relax_bdy_dry into `mu_relax_tend`, zeroed in
  `dyn_em/solve_em.F` on RK stage 1) and adds it to the mass update on all three stages
  (`dyn_em/module_small_step_em.F` advance_mu_t), while Omega keeps `mu_tend` alone;
- `wrf_471` against native 4.7.1 (and 4.8.0, whose dycore is 4.7.1's): the relaxation is
  folded into `mu_tend` on stage 1 only.

R4 (`dyn_em/couple_or_uncouple_em.F` now calls set_physical_bc2d on mub, mu_1 and mu_2 for
every boundary type) needs no engine change: the engine's face masses already read the
boundary column for the i-1/j-1 ghost on a non-periodic edge, the copy 4.8.1 now writes.
This case is specified, so it shows R4 changes nothing there; no open, symmetric or nested
4.8.1 case was run.

## Case

Real 101x81x50, 9 km, dt 45 s, 4 acoustic steps, 2026-11-07 00Z, `namelist.input` here:
hybrid_opt 2, 5/3 advection, PD moisture, diff_opt 2 km_opt 1 (khdif 100, kvdif 1), damp_opt 3,
w_damping 1, specified (spec_zone 1, relax_zone 4). Physics: Kessler, everything else off.
real.exe is 4.8.1 (scalar build) run with this namelist, so the door reads a 4.8.1 TITLE and
pins nothing older. Two arms: 450 s with history every step (10 steps), and 3600 s with
history every 900 s (80 steps; `run_seconds = 3600`, `history_interval_s = 900`).

km_opt 4 is not used: on this case the engine (main 7d4f83774 too, exact and default mode)
goes non-finite in the first step under diff_opt 2 km_opt 4 while native WRF runs it; that
is a separate engine defect, not a 4.8.1 change.

## Run

1. Native, in `wrf-oracle:u2404` with the shared Fortran toolchain
   (`/mnt/NVME2/woof-work/fortran/tools/wrfrun.sh`): `real` with `WRF-4.8.1-scalar`, then
   `wrf` with `WRF-4.8.1-scalar` and `WRF-4.7.1-scalar`.
2. WOOF-ArWen strict (`GPUWM_WRF_EXACT=1`): `replay_dycore.py ENGINE HANDOFF WORK [GEN]`,
   HANDOFF = the real.exe pair plus this namelist; GEN = `wrf_471` for the 4.7.1 arm.
   Needs the tree's Rust bridges (`cd tools/rustwx && cargo build --release --locked --offline`).
3. `compare_woof_native.py NATIVE_WRFOUT WORK/out OUT.json STEP_S` (45 or 900).

## Result (P1b)

| arm | CUDA (A6000) | Metal (M-series) |
|---|---|---|
| 10 steps, `wrf_481` vs native 4.8.1 | 0 different in U V W PH T MU P QVAPOR QCLOUD QRAIN | 0 different (39,169,020 words) |
| 10 steps, `wrf_471` vs native 4.7.1 | 0 different | 0 different (39,169,020 words) |
| 80 steps, `wrf_481` vs native 4.8.1 | 0 different | 0 different (17,804,100 words) |
| 80 steps, `wrf_471` vs native 4.7.1 | 0 different | 0 different (17,804,100 words) |
| 10 steps, `wrf_481` vs native 4.7.1 | 26,240,439 words differ (the case discriminates) | 19,754,787 of the nine prognostics differ |

Native 4.8.1 and native 4.7.1 differ from frame 1 in MU, U, V, W, PH, T, P, QVAPOR and
QCLOUD. The remaining non-prognostic differences (P_HYD, PSFC, ALBBCK) and the fields woof
does not write are the same, word for word, at the `wrf_471` arm and on main.

## P1c arms (R2, R3)

Two more cases on the same real.exe pair and grid; each namelist is the one native WRF ran:

- `namelist-diffopt1.input`: diff_opt 1, km_opt 4 (no khdif/kvdif). This tests R2, the v
  row's mass term in the 4.8.1 coordinate-surface horizontal mixing
  (`dyn_em/module_diffusion_em.F` horizontal_diffusion_v_2).
- `namelist-km5.input`: diff_opt 2, km_opt 5 (SMS-3DTKE), sf_sfclay_physics 1, no land
  model. This tests R3: the free_atmos_length sign, gamu/gamv zeroed in non-convective
  columns, and hfxpbl scaled by pth1 once.

`replay_dycore.py`'s GEN sets both `mu_relax_generation` and `diffusion_generation`. A
`KEY=VALUE[,KEY=VALUE]` form sets one of them alone. 10 steps, history every step, step 45 s.

| arm | CUDA (A6000) | Metal (M-series) |
|---|---|---|
| diff_opt 1, `wrf_481` vs native 4.8.1 | 0 of 39,169,020 differ | 0 of 39,169,020 differ |
| diff_opt 1, `wrf_471` vs native 4.7.1 | 0 of 39,169,020 differ | 0 of 39,169,020 differ |
| km_opt 5, `wrf_481` vs native 4.8.1 | 0 of 39,169,020 differ | 0 of 39,169,020 differ |
| km_opt 5, `wrf_471` vs native 4.7.1 | 0 of 39,169,020 differ | 0 of 39,169,020 differ |
| diff_opt 1, `wrf_481` vs native 4.7.1 (discrimination) | 25,016,940 differ | 25,016,940 differ |
| km_opt 5, `wrf_481` vs native 4.7.1 (discrimination) | 20,983,799 differ | 20,983,799 differ |
| diff_opt 1, only `diffusion_generation = wrf_471`, vs native 4.8.1 | 24,653,580 differ | |
| km_opt 5, only `diffusion_generation = wrf_471`, vs native 4.8.1 | 14,697,977 differ | |

The last two rows keep R1 at 4.8.1 and turn back only R2 or R3. They show that the diffusion
change, on its own, moves words in each case.

The km_opt 5 case has no PBL scheme and no land model, so a whole-model run does not reach
every R3 branch. All three branches are covered word for word by the SMS-3DTKE tile record
taken from byte-unmodified WRF 4.8.1 (`tests/data/oracles/sms3dtke/oracle-v4.8.1.bin`,
`tests/test_sms3dtke_wrf471_parity.py`).
