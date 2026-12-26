# E3SM v3.2.0 coupler budget diagnostics (seq_diag_mct) oracle

Written by `tools/e3sm_coupler_oracle/build.sh` and
`tools/e3sm_coupler_oracle/make_fixture.py --oracle diag` on pb (Linux 6.12
x86_64, glibc 2.44), 2026-12-15.

- E3SM source: github.com/E3SM-Project/E3SM tag v3.2.0, commit
  `648b167b7f95267a159a9fdee25faf604c2bfc4f`, byte-unmodified:
  `driver-mct/main/seq_diag_mct.F90`. The module's head (lines 29-65, 69-73
  and 77-453: its uses, the tables, their names and indices, less the
  `public` lines of the routines not cut) and `seq_diag_zero_mct`,
  `seq_diag_accum_mct`, `seq_diag_sum0_mct`, `seq_diag_atm_mct`,
  `seq_diag_ocn_mct`, `seq_diag_ice_mct` and `seq_diag_print_mct`, cut
  verbatim from their `subroutine` lines to their `end subroutine` lines;
  build.sh checks the head's lines and that each routine was cut whole.
  `share/util/mct_mod.F90`'s `use m_*, only:` renames make the `mct_mod`.
  Compiled verbatim: `share/util/shr_kind_mod.F90` and `shr_const_mod.F90`.
- MCT at `82b0071e69d14330b75d23b0bc68543ebea9aadc`, byte-unmodified, built
  with `--enable-mpiserial` (one task).
- build.sh checks `tools/e3sm_coupler_oracle/SOURCES.sha256` for both trees.
- `diag_standins_base.F90` and `diag_standins.F90` hold the rest, with no
  arithmetic: `shr_sys_abort` (writes its message, stops), `shr_mpi_sum` and
  `shr_mpi_max` on one task (the task's own words), the clock's date,
  `seq_comm_mct`'s CPL id and log unit, infodata's grid names (`atm`, and
  `lnd` or `atm` for the same grid) and the component type's domain and
  bundle pointers; the BGC, reprosum and glc modules stop if reached.
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle`
  pixi environment), `-O0 -ffp-contract=off -ffree-line-length-none`,
  real(r8). build.sh checks the cut objects for fused multiply-adds (none)
  and libm calls (none).
- Driver: `run_seq_diag.F90`. It reads the three grids' domains (an MCT
  gGrid with `lat:lon:hgt` and `area:aream:mask:frac`), fractions and
  bundles, then a script of calls: a bundle's or fraction's new words, the
  ocean, atmosphere or sea ice routine with its `do_*` arguments present or
  absent, accum, sum0, print (date, stop alarm and the six print levels;
  `do_bgc` false) and zero by clock or by mode; after each call it writes
  `budg_dataL`, `budg_dataG` and `budg_ns`, and each print's log lines
  follow a `#call <i>` line in `<out>.log`.

Inputs are libm-free (numpy's generator, multiplies, powers of 10 from a
table), so every host builds the same bytes. The fixture is compressed
(`np.savez_compressed`: the tables are mostly zeros).

## Cases

| case | grids (atm/ocn/ice points) | what it covers |
|---|---|---|
| `x1_atm_ocean` | 31/23/5 | the X1 shape (no sea ice, land and coastal atm points): three coupler steps in the driver's order (ocn, atm, accum, print, zero by clock) across 31 Dec 23:00, 1 Jan 00:00 (daily, monthly, annual and long-term tables) and 01:00 with the stop alarm; print levels inst 3, daily 2, the rest 1, ltend 3; the bundles changed between steps |
| `ice_hemispheres_fractions` | 37/29/29 | every bundle; fractional sea ice in both hemispheres; latitudes 0, -0, NaN and 1e-300; atm and land on different grids (`lfrin`); the polar o2x fields; x2o's turbulent fluxes as the ocean's receive (no xao); `max(0, x)` over NaN, -0 and negatives; areas over four decades; fractions changed between steps |
| `zero_modes_and_unaccumulated_print` | 17/41/3 | a print before any accumulation (0/0, x/0: NaN, Infinity); the atmosphere's x2a alone after a first call with both; o2x and xao without x2o; sum0 by hand; zero by every mode |
| `abort_x2o_without_bergh` | 31/23/23 | MCT stops: x2o without `PFioi_bergh` |
| `abort_ocn_without_a_bundle` | 31/23/23 | `shr_sys_abort`: the ocean routine with no `do_*` |
| `abort_zero_unknown_mode` | 31/23/23 | `shr_sys_abort`: zero with mode `week` |

## Grading

`tests/test_e3sm_seq_diag_parity.py` runs
`woof.hex.coupled.seq_diag_e3sm.SeqDiag` call by call: every word of the
three tables after every call and every byte of every print must be
identical, and the port must stop with E3SM's or MCT's line where they do.
