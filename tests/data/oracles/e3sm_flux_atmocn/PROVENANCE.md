# E3SM v3.2.0 atmosphere-ocean flux (seq_flux_atmocn_mct) oracle

Written by `tools/e3sm_coupler_oracle/build.sh` and
`tools/e3sm_coupler_oracle/make_fixture.py --oracle flux` on pb (Linux 6.12
x86_64, glibc 2.44), 2026-11-20; COARE, UA and the diurnal cycle's cases
added 2026-12-21 (the 18 earlier cases' inputs and outputs byte-unchanged);
the `tie_` cases added the same day (below).

- E3SM source: github.com/E3SM-Project/E3SM tag v3.2.0, commit
  `648b167b7f95267a159a9fdee25faf604c2bfc4f`, byte-unmodified:
  `driver-mct/main/seq_flux_mct.F90` (`seq_flux_init_mct` and
  `seq_flux_atmocn_mct`, cut verbatim from their `subroutine` lines to their
  `end subroutine` lines into a module whose head is the host module's own
  lines 1-24, 28, 30 and 32-214: its use lines, module arrays and
  parameters; the other routines' public lines are left out, harness
  setters for the namelist's `seq_flux_atmocn_minwind`, `seq_flux_mct_albdif`
  and `seq_flux_mct_albdir` are added, and `seq_flux_ocnalb_mct` is cut
  alongside for its own oracle, `tests/data/oracles/e3sm_ocnalb`). Compiled verbatim:
  `share/util/shr_flux_mod.F90` (`shr_flux_atmOcn` with COARE's `cor30a`,
  `psiuo` and `psit_30`, `shr_flux_atmOcn_UA` with `psi_ua`, `qsat_ua` and
  `rough_ua`, `shr_flux_atmOcn_diurnal` with `cuberoot`,
  `shr_flux_update_stress`), `share/util/water_isotopes.F90`,
  `share/util/shr_kind_mod.F90` and `share/util/shr_const_mod.F90`.
- MCT at `82b0071e69d14330b75d23b0bc68543ebea9aadc`, byte-unmodified, built
  with `--enable-mpiserial` (one task): the attribute vectors, the domain's
  general grid and the global segment map.
- build.sh checks `tools/e3sm_coupler_oracle/SOURCES.sha256` for both trees.
- `flux_standins_base.F90` and `flux_standins.F90` hold the rest, with no
  arithmetic: `shr_sys_abort` (stops with status 7), `shr_log_mod`
  (`shr_log_errMsg` as E3SM's: `ERROR in <file> at line <n>`),
  `seq_comm_mct` (the log is the standard error), `seq_flds_mod`'s and
  `seq_infodata_mod`'s switches, `component_type_mod` and `shr_orb_mod`
  (never reached).
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle` pixi
  environment), `-O0 -ffp-contract=off`, real(r8). build.sh checks the cut
  and `shr_flux_mod.o` for fused multiply-adds (none), that
  `shr_flux_atmOcn` calls exactly `__powidf2`, `atan`, `exp`, `log` and
  `pow` (glibc 2.44's libm here; `log(zref/ztref)` is folded by gfortran),
  each other scheme's routine its own set (build.sh lists them), and that
  the cut calls no libm. Run build.sh with `LC_ALL=C` (the lists are
  sorted in C order).
- Driver: `run_flux_atmocn.F90`. It reads the switches, the flux grid's
  domain (`lat:lon:hgt` and its other fields), its fractions, a2x, o2x and
  xao; builds the domain and segment map; calls `seq_flux_init_mct` and
  `seq_flux_atmocn_mct` once; and writes xao. E3SM's and MCT's stops go to
  the standard error. A diurnal flag of 2 is followed by four int32s: the
  time of day, the coupling step (s), infodata's `read_restart` and
  `ocn_prognostic` (otherwise tod 0, dt 1800).

Inputs are libm-free (numpy's generator, multiplies, adds and divides), so
every host builds the same bytes.

## Cases

Every case runs on the same 96 points (seed per case): the domain's mask 0
(points 3, 17), 0.5 (21, kept) and 0.4999 (22); no ocean or ice (5, 30),
+0 + -0 (31) and a tiny ocean fraction (32); cold air over warm water at
every fifth point; calm points moving with the ocean, stable (40), unstable
(41) and neutral (42, delt 0), a near-calm one (43), delt 0 (44), `zbot` at
the reference height (45); a density of 0 (50), between float32(1e-12) and
1e-12 (51), an ocean at 0.5 K (52) and at 1 K (53); no wind response and
the 0.99 * wind0 cap (60, 61), no gust (62).

| case | switches | what it covers |
|---|---|---|
| `explicit_default` | explicit, max -1 (2) | the E3SMv1 scheme as E3SM runs it by default |
| `implicit_stress` | implicit, tol 0.01 | the implicit stress, max -1 (30), the stress cap and its damping |
| `gustiness` | gust | the atmosphere's gustiness |
| `coldair_outbreak` | coldair | the cold-air outbreak scaling |
| `implicit_gust_coldair` | all three, tol 0.01 | together |
| `converges_early` | tol 1e-3, max 10 | points stopping before the cap |
| `dead_models`, `dead_implicit_gust` | dead | E3SM's constants, the mask set to 1, the diurnal fields 0 |
| `high_minwind` | minwind 4, max 3 | the minimum wind |
| `one_iteration` | max 1 | |
| `abort_no_iteration`, `abort_tolerance_one` | max 0; tol 1 | "No iterations performed" |
| `abort_sizes` | a2x of 95 points | "nloc sizes do not match" |
| `abort_a2x_without_pslv`, `abort_gust_without_ugust`, `abort_xao_without_ninc` | | MCT stopping on a missing field |
| `abort_scheme_3` | scheme 3 | shr_flux_atmOcn's scheme check |
| `abort_diurnal_ua` | scheme 2, diurnal | the diurnal cycle with the UA scheme |
| `coare_implicit` | scheme 1, implicit, tol 0.01 | COARE v3.0 (cor30a) |
| `coare_implicit_coldair_gust` | scheme 1, implicit, coldair, gust | with gustiness and cold air (neither reaches it) |
| `coare_dead_implicit` | scheme 1, dead | |
| `ua_explicit`, `ua_coldair_gust`, `ua_dead` | scheme 2, explicit | UA, its cold-air scaling, dead models |
| `diurnal_cold_start` | diurnal, tod 0, first call | the cold start |
| `diurnal_restart`, `diurnal_restart_coldair` | read_restart, tod 43200; 48600, coldair, minwind 2 | the state from xao, the 1:30 pm window |
| `diurnal_daily` | dt 86400 | the full day's averages |
| `diurnal_not_prognostic` | ocn_prognostic false | swpen and ocnsal folded |
| `diurnal_converges`, `diurnal_one_iteration` | tol 1e-3, max 10; max 0 | the iteration's count (`iter <= max`) |
| `diurnal_dead` | dead, cold start | |
| `diurnal_coare_implicit`, `diurnal_coare_cold_start` | scheme 1, implicit | the diurnal cycle over COARE |
| `abort_diurnal_coare_nan` | scheme 1, density 1e-12 | NaN u*: "No iterations performed" (line 1930) |
| `abort_diurnal_tolerance_one` | tol 1 | the same |
| `abort_diurnal_scheme_3` | scheme 3, diurnal | the diurnal cycle's scheme check |
| `tie_nan_minwind`, `tie_nan_minwind_implicit_gust` | minwind NaN; with implicit, gust, tol 0.01 | `max(seq_flux_atmocn_minwind, vmag)` gives vmag: finite words |
| `abort_tie_nan_wind` | point 10's eastward wind NaN | the same MAX keeps the NaN: "No iterations performed" (line 476) |
| `tie_nan_humidity` | point 10's `Sa_shum` NaN | `min(abs(hol), 10.0)` gives 10.0: finite friction velocity |
| `tie_nan_height` | point 10's `Sa_z` NaN | that MIN, and `max(1.0 + ..., 1.e-3)` gives 1.e-3 |
| `tie_nan_sst` | point 10's `So_t` NaN | that MIN with a NaN from the ocean: finite friction velocity; the NaN words keep their signs (`Faox_lwup`'s is negated) |

The diurnal cases put points 70-75 just inside the local-time windows
(midnight, 1:30 pm, 1:30 am, the day's end) and give 76 a negative local
second and 77-78 no sunlight. The `dense` cases (COARE) raise point 51's
density to 1.2 and keep point 41 from a NaN: E3SM's NaN bits are the
machine's, so E3SM's own NaNs appear only in aborts (the `tie_` cases
carry the quiet NaN put in, except `tie_nan_sst`, where the arithmetic
makes a NaN and its sign is the hardware's; that case is compared with every
NaN as one word).

Not in the fixture (refused by the port): COARE with the explicit stress
segfaults in E3SM (cor30a reads `wsresp(n)` of an unallocated array passed
as an absent optional); UA with the implicit stress, and the diurnal
cycle's scheme 0 with it, multiply by `vscl`, which is set only for a
cold-air point.

`aborts.json` keeps each stop's line, the stand-in's `shr_sys_abort: `
prefix left out.

### The `tie_` cases

Added 2026-12-21 on aero (Intel i7-10870H, x86_64, Linux): GNU Fortran
(conda-forge gcc 16.2.0-7) 16.2.0, `-O0 -ffp-contract=off`, the same sources
and build.sh. The same build rewrote the 37 earlier cases' inputs, outputs
and stops byte-unchanged. They grade exact mode alone.

Which operand MAX and MIN give on a NaN is not one rule at `-O0`: x86
`maxsd`/`minsd` give their source operand, and the compiler picks it per
call. Read from `shr_flux_atmocn`'s disassembly: `max(minwind, vmag)` gives
vmag; `min(abs(hol), 10.0)` gives 10.0; `max(1.0 + ..., 1.e-3)` gives
1.e-3; `max(sqrt(...), 0.01)`, `min(1.0 + ..., maxscl)` and
`max(sqrt(...), 1.0)` give the non-constant operand; `max(1.0, sqrt(...))`
gives 1.0. Another machine's compiler (arm64) may choose otherwise.

No input of scheme 0 found reaches a +0/-0 tie: every literal bound is
nonzero, and `max(minwind, vmag)` sees a vmag of zero only if the stress
response leaves exactly none of the wind. So no case holds a signed-zero tie.

## Grading

`tests/test_e3sm_flux_atmocn_parity.py` runs `woof.hex.coupled.flux_atmocn_e3sm`
with the opt-in glibc 2.39 atan (`WOOF_GLIBC239_LIBM64=1`): every word of
xao must be bit-identical, each E3SM stop the same line and each MCT stop
the same missing attribute. Every case runs in exact mode; all but the
`tie_` cases also run outside it.
