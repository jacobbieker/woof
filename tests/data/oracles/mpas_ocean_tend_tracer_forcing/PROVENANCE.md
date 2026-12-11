# MPAS-Ocean v8.4.2 ocn_tend_tracer oracle: tracer packages and ohlmann00

Written by `tools/mpas_ocean_oracle/build.sh` and
`make_fixture.py --piece tend_tracer_forcing` on pb (Linux 6.12 x86_64,
glibc 2.44), 2026-12-11. The same build regenerates every other MPAS-Ocean
fixture word-identically.

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_ocean_oracle/SOURCES.sha256`, which now also pins
  `src/core_ocean/tracer_groups/mpas_ocn_tracer_{surface_restoring,interior_restoring,exponential_decay,ideal_age,TTD}.F`
  and `src/core_ocean/shared/mpas_ocn_tracer_short_wave_absorption_variable.F`.
- The driver and the modules it reaches are as for `mpas_ocean_tend_tracer`
  (see that fixture's PROVENANCE.md), with these differences:
  - The interior restoring, exponential decay, ideal age and TTD modules are
    compiled verbatim.
  - The surface restoring module is cut verbatim (awk, in build.sh) to
    `ocn_tracer_surface_restoring_compute` and `_init`. The cut leaves out
    the monthly salinity readers (`ocn_get_surfaceSalinityData` and the
    rest, MPAS_forcing I/O). The cases hand `activeTracersSurfaceRestoringValue`
    in as the reader would leave it.
  - The variable short-wave module is cut verbatim to
    `ocn_tracer_short_wave_absorption_variable_tend`, `_init`,
    `ocn_get_variable_sw_fraction` and `ocn_get_os00_coeffs`. The monthly
    chlorophyll, zenith and clear-sky readers are left out:
    `ocn_init_shortwave_forcing_ohlmann` is a no-op stand-in, and the cases
    hand swForcing's fields in.
  - `stubs_unported.F90` no longer stands in for any of them.
- `ocn_tend_tracer` is called with `activeTracersOnlyIn` from the case's
  `oracle_active_tracers_only`, so the debug tracers group is iterated
  unless that is set. The forcing pool carries the packages' subpools
  (`tracersSurfaceRestoringFields`, `tracersInteriorRestoringFields`,
  `tracersExponentialDecayFields`, `tracersIdealAgeFields`,
  `tracersTTDFields`). The tracers pool holds `activeTracers`, then
  `debugTracers` (3 tracers).
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle` pixi
  environment), `-O0 -ffp-contract=off`, `-DSINGLE_PRECISION` for
  `oracle-r4.npz`, RKIND 8 for `oracle-r8.npz`. No object contains an FMA
  instruction. `exp` (Jerlov, ohlmann00, the v8.4.2 decay) is the host
  glibc's `expf`/`exp`. CVMix (for the KPP cases' input fields) is built from
  the source `CVMIX_SOURCE` names, as for the other KPP fixtures.

## Cases

| case | nCells | nVertLevels | what it covers |
|---|---|---|---|
| `ohlmann00_budgets` | 44 | 18 | ohlmann00: cloudy, clear and clamped cloud ratios; the buoyancy depth's level mid-column; the budgets |
| `ohlmann00_kpp_halos` | 40 | 14 | ohlmann00 under KPP, over `nCellsArray(3)` with distinct halo extents |
| `active_restoring_monthly_salinity` | 36 | 12 | active surface restoring, with salinity at the constant monthly piston velocity; interior restoring; Jerlov |
| `active_restoring_piston` | 32 | 10 | active surface restoring (per-cell piston velocity) and interior restoring, with the budgets |
| `active_decay_age_ttd` | 32 | 10 | active exponential decay, ideal age and TTD |
| `debug_all_packages` | 40 | 16 | debug tracers with every package, after the active bulk forcing and ohlmann00 |
| `debug_kpp_nonlocal` | 36 | 12 | debug restoring and decay, with KPP's non-local flux on their own surface flux |
| `debug_age_ttd` | 28 | 9 | debug ideal age and TTD alone |
| `debug_off` | 24 | 8 | debug tracers in the pool with `config_use_debugTracers` off: untouched |
| `debug_active_only` | 24 | 8 | `activeTracersOnlyIn`: the debug group is skipped |

## Grading

`tests/test_mpas_ocean_tracer_forcing_parity.py` runs
`woof.hex.mpas_ocean.tend_tracer_v842` in exact mode, and every word must
be bit-identical. Two v8.4.2 quirks are kept in exact mode, and the
corrected (default) mode changes them:

- `woof_exponential_decay`: v8.4.2 multiplies by `exp(-rate)` where the
  Registry gives a rate in s^-1.
- `woof_ideal_age_mask`: v8.4.2 masks every level where the Registry
  describes the top layer.

The corrections are checked against their formulas.
