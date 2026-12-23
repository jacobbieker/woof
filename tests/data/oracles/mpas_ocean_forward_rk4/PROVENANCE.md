# MPAS-Ocean v8.4.2 forward mode on the RK4 integrator oracle

Written by `tools/mpas_ocean_oracle/build.sh` and
`make_fixture.py --piece forward_rk4` on pb (Linux 6.12 x86_64, glibc 2.44),
2026-12-10.

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_ocean_oracle/SOURCES.sha256`, which pins
  `mpas_ocn_time_integration_rk4.F`.
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle` pixi
  environment), `-O0 -ffp-contract=off`, no FMA instruction in any object.
  libm: the host glibc 2.44 (`exp`/`expf` only; no case is on the sphere).
  The same bytes come from a macOS build (Homebrew gfortran 16.2.0) with the
  repository's libm transcriptions.
- Driver: `run_forward.F90` (see `tests/data/oracles/mpas_ocean_forward/PROVENANCE.md`)
  with `config_time_integrator = 'RK4'`: `ocn_timestep` (cut verbatim) calls
  `ocn_time_integrator_rk4`, and `mpas_ocn_time_integration_rk4.F` is compiled
  whole, verbatim, against every module the split step reaches. Its pool
  calls (`mpas_pool_clone_pool`, `_add_subpool`, `_remove_subpool`,
  `_create_pool`, `_destroy_pool`, `_link_pools`, `_link_parinfo`) are the
  stubs' (`tools/mpas_ocean_oracle/stubs.F90`): the clone copies every array
  of the state pool at time level 1, subpools recursively. `ocn_filter_btr_mode_tend_vel`
  is cut verbatim out of `mpas_ocn_diagnostics.F`, and
  `ocn_reconstruct_gm_vectors` reaches RK4 through an external wrapper to
  the cut routine (`stubs_split.F90`).
- RK4's cold start does none of `ocn_time_integration_split_init`'s split
  work (v8.4.2 does nothing there for it); the state part of
  `ocn_init_routines_block` is the forward oracle's.

## Cases

The forward oracle's culled hexagonal tori with `config_time_integrator = 'RK4'`
(dt 60-90 s; `config_btr_dt` is read by the split init and unused):

| case | torus | nVertLevels | steps | what it covers |
|---|---|---|---|---|
| `rk4_three_steps` | 7 x 6 | 8 | 3 | the defaults, an odd number of time-level shifts |
| `rk4_jm_rich_bulk` | 8 x 6 | 10 | 4 | JM, `Jacobian_from_TS`, Richardson mixing, bulk forcing with Jerlov, tracer del2, the budgets |
| `rk4_nested_halos` | 12 x 6, 3 owned columns | 8 | 3 | one block of a decomposition: nested `nCellsArray`/`nEdgesArray`/`nVerticesArray` |
| `rk4_filter_btr_mode` | 6 x 6 | 7 | 2 | `ocn_filter_btr_mode_tend_vel` in the tracer-tendency stage |
| `rk4_prescribed` | 6 x 5 | 6 | 2 | `config_prescribe_velocity` and `_thickness` in the substeps and the cleanup, constant vertical mixing |
| `rk4_active_tracers_off` | 6 x 5 | 6 | 3 | `config_use_activeTracers = .false.`: the substep and accumulation skip the tracers, the start and cleanup do not |

## Grading

`tests/test_mpas_ocean_forward_rk4_parity.py` runs
`woof.hex.mpas_ocean.forward_v842` (`cold_start`, `advance`, which calls
`rk4_v842.rk4_step`) and every word must be bit-identical, in exact physics
mode; `woof hex ocean verify` runs it too.

RKIND 8 was rebuilt on 2026-12-23 (pb) with `-fdefault-real-8 -fdefault-double-8`, `FFLAGS_PROMOTION` of the MPAS
Makefile's `PRECISION=double`; the first build left them out. The fills `-1e34` and `-9.e30` are default-real literals,
so they were binary32 words widened. 5,345 of 304,525 words changed: 2,108 fills, 563 sums over a fill, 2,674 words of the
normalised vorticities, which divide by a fill thickness, and no other. RKIND 4 is unchanged.
