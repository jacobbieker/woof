# MPAS-Seaice v8.4.2 conservation-check oracle

Written by `tools/mpas_seaice_oracle/build.sh` and `make_conservation_fixture.py`, 2026-12-16; rebuilt
on pb (Linux x86_64) with the same words (`test_the_oracle_rebuilt_here_writes_the_fixture`).

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_seaice_oracle/SOURCES.sha256`.
- Compiled verbatim: `src/core_seaice/analysis_members/mpas_seaice_conservation_check.F` (the whole
  module) and the colpkg constants (`ice_kinds_mod`, `ice_constants_colpkg`: rhoi, rhos, Lvap, Lfresh,
  ice_ref_salinity).
- Stand-ins: `conservation_standins.F90` (the stream manager's alarm test, answered per step by the driver)
  and, in `tools/mpas_ocean_oracle/stubs.F90`, the one-rank `mpas_dmpar_sum_real_array` (the rank's own
  words, as `mpas_dmpar_sum_real` there). No arithmetic in either.
- Compiler: gfortran `-O0 -ffp-contract=off` at RKIND 8. No FMA instruction in any object. No libm call
  (the member adds, multiplies, divides and takes max(0, x) only).
- Driver: `run_conservation_check.F90`. The member's four structs are the driver's and persist across a
  case's steps (`performConservationPrecompute` starts at the Registry's 1); each step's pools come from
  that step's stream; per step it calls `seaice_precompute_conservation_check` then
  `seaice_compute_conservation_check` with the step's alarm, and writes 31 words
  (`woof.verify.mpas_seaice_conservation_oracle.WORDS`).
- `inputs.sha256` pins each case's rings and step streams.

## Cases

| case | nCells (nCellsSolve) | categories, ice/snow layers | dt | rings | what it covers |
|---|---|---|---|---|---|
| `bl99_surface_temperature` | 40 (33) | 5, 7/5 | 1800 s | 001 | the surface temperature computed, BL99 (no frazil rows), halo cells |
| `mushy_frazil_topo_two_periods` | 36 (36) | 5, 7/5 | 3600 s | 0101 | surface heat less latent heat, the frazil rows (mushy with the ocean fluxes), the topographic ponds' mass, two output periods (the precompute re-armed) |
| `no_logfile_runs_on` | 30 (24) | 3, 4/2 | 600 s | 011 | the log file off: one precompute, the accumulators run on across rings; mushy with the ocean fluxes |
| `one_category_mushy_no_ocean_fluxes` | 20 (20) | 1, 1/1 | 900 s | 11 | one category and one layer each; mushy without the ocean fluxes (no frazil rows) |

Every case has negative freezing potentials (`max(0, .)`) and open-water cells.
