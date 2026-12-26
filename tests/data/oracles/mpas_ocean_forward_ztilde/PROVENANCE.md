# MPAS-Ocean v8.4.2 forward mode with the frequency-filtered thickness (split-explicit) oracle

Written by `tools/mpas_ocean_oracle/build.sh` and
`make_fixture.py --piece forward_ztilde` on macOS (Darwin 25.5 arm64), 2026-12-10.

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_ocean_oracle/SOURCES.sha256`, which pins
  `mpas_ocn_high_freq_thickness_hmix_del2.F` (compiled verbatim in place of
  the stand-in `stubs_unported.F90` carried before).
- Compiler: GNU Fortran (Homebrew GCC 16.2.0) 16.2.0, `-O0 -ffp-contract=off`,
  no FMA instruction in any object. libm (`exp`/`expf` only; no case is on the
  sphere): the repository's glibc transcriptions (`tools/oracle_libm`). The same build
  regenerates `mpas_ocean_forward` and `mpas_ocean_forward_rk4` byte for byte
  (written on pb, Linux, conda-forge gfortran 16.2.0).
- Driver: `run_forward.F90` (see `tests/data/oracles/mpas_ocean_forward/PROVENANCE.md`),
  which now also calls `ocn_high_freq_thickness_hmix_del2_init`, with
  `config_use_freq_filtered_thickness` and the `thicknessFilter` package on
  (`package:thicknessFilterActive`, which `ocn_ALE_thickness` reads):
  `ocn_time_integrator_split` (cut verbatim) calls `ocn_tend_freq_filtered_thickness` at stage 1 and updates the two fields at stage 1, before the last iteration and at it. The ALE thickness
  (`mpas_ocn_thick_ale.F`, verbatim) adds the new high-frequency thickness in
  `ocn_vert_transport_velocity_top`.
- The cold start draws `highFreqThickness` (±0.3 m) and `lowFreqDivergence`
  (±2e-6 s⁻¹) on both time levels; `mpas_pool_initialize_time_levels` and
  `mpas_pool_shift_time_levels` carry them as the other state fields.

## Cases

| case | torus | nVertLevels | steps | what it covers |
|---|---|---|---|---|
| `ztilde_split_three_steps` | 7 x 6 | 8 | 3 | the filter at the Registry defaults (5-day timescale, no restoring, no del2) |
| `ztilde_split_restore_del2` | 8 x 6 | 10 | 4 | a 0.25-day timescale, restoring over 2 days, del2 mixing (400 m² s⁻¹), JM, Richardson mixing, the min/max thickness in the ALE thickness |
| `ztilde_unsplit_two_steps` | 6 x 5 | 6 | 2 | `unsplit_explicit`, restoring on, constant mixing |
| `ztilde_split_nested_halos` | 12 x 6, 3 owned columns | 8 | 3 | one block of a decomposition, `config_n_ts_iter = 3` (two half steps), every filter option |

## Grading

`tests/test_mpas_ocean_ztilde_parity.py` runs `woof.hex.mpas_ocean.forward_v842`
(`cold_start`, `advance`, which calls `split_step_v842.split_step`) and every
word must be bit-identical, in exact physics mode; `woof hex ocean verify` runs it too.

RKIND 8 was rebuilt on 2026-12-23 (pb) with `-fdefault-real-8 -fdefault-double-8`, `FFLAGS_PROMOTION` of the MPAS
Makefile's `PRECISION=double`; the first build left them out. The fills `-1e34` and `-9.e30` are default-real literals,
so they were binary32 words widened. 4,079 of 233,224 words changed: 1,428 fills, 750 sums over a fill, 1,901 words of the
normalised vorticities, which divide by a fill thickness, and no other. RKIND 4 is unchanged.
