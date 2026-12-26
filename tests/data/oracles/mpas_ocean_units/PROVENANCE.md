# MPAS-Ocean v8.4.2 units oracle: fraction absorbed, coupled time averages, frequency-filtered thickness

Written by `tools/mpas_ocean_oracle/build.sh` and
`make_fixture.py --piece units` on macOS (Darwin 25.5 arm64), 2026-12-20.

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_ocean_oracle/SOURCES.sha256`.
- `mpas_ocn_forcing.F`, `mpas_ocn_time_average_coupled.F`, `mpas_ocn_tendency.F`
  and `mpas_ocn_high_freq_thickness_hmix_del2.F` are compiled verbatim; the
  binary links the split-explicit step's objects.
- Compiler: GNU Fortran (Homebrew GCC 16.2.0) 16.2.0, `-O0 -ffp-contract=off`,
  `-DSINGLE_PRECISION` for `oracle-r4.npz`, RKIND 8 for `oracle-r8.npz`; no FMA
  instruction in any object. libm (`exp` in the transmission): the repository's
  glibc transcriptions (`tools/oracle_libm`).
- Driver: `run_units.F90` (stream: `oracle_stream.F90`). The config
  `oracle_unit` picks one unit a case:
  `ocn_forcing_build_fraction_absorbed_array(mesh, state, diagnostics, forcing,
  err, oracle_time_level)`; `ocn_time_average_coupled_accumulate(diagnostics,
  state, forcing, oracle_time_level)` `oracle_n_accumulate` times, after
  `ocn_time_average_coupled_init(forcing)` when `oracle_reset`; or
  `ocn_tendency_init`, `ocn_high_freq_thickness_hmix_del2_init` and
  `ocn_tend_freq_filtered_thickness(tend, state, diagnostics, mesh,
  oracle_time_level)`. Every field is written back.

## Cases

| case | unit | nCells | nVertLevels | what it covers |
|---|---|---|---|---|
| `fraction_absorbed` | fraction absorbed | 40 | 12 | attenuation lengths 0.2 to 40 m (the -100 clamp binds), empty columns |
| `fraction_absorbed_halo_level2` | fraction absorbed | 46 | 15 | 15 halo cells beyond `nCellsArray(2)`, time level 2 |
| `time_average_reset` | time averages | 38 | 8 | the init's reset, three accumulations, land ice off |
| `time_average_running_coupled` | time averages | 42 | 8 | a running count, two accumulations, the land-ice means ('coupled'), time level 2 |
| `time_average_reset_coupled` | time averages | 36 | 6 | the reset with the land-ice means, four accumulations |
| `freq_filtered_thickness` | filter tendency | 40 | 12 | the Registry defaults (5-day timescale, no restoring, no del2) |
| `freq_filtered_thickness_restore_del2` | filter tendency | 44 | 10 | a 3-day timescale, restoring over 12.5 days, del2 (250 m² s⁻¹), time level 2 |

The connectivity is random (edges next to land, `maxLevelEdgeBot` below the top,
`edgeMask` gaps, both edge signs). The outputs start from noise, so a word a unit
must leave alone (halo cells, the missing cell, levels below `maxLevelCell`) is
checked.

## Grading

`tests/test_mpas_ocean_units_parity.py` and `woof hex ocean verify` run
`woof.hex.mpas_ocean.forcing_v842.fraction_absorbed`,
`split_step_v842.time_average_accumulate` (with `land_ice_v842.coupled_means`;
the init's reset is the zeroing it does) and `freq_filtered_thickness_v842.tend`,
and every word must be bit-identical.
