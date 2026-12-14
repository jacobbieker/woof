# E3SM v3.2.0 MPAS-Ocean split-explicit step oracle

Written by `tools/e3sm_ocean_oracle/build.sh` and `make_fixture.py` on pb
(Linux 6.12 x86_64, glibc 2.44), 2026-12-11.

- E3SM source: github.com/E3SM-Project/E3SM tag v3.2.0, commit
  `648b167b7f95267a159a9fdee25faf604c2bfc4f`, byte-unmodified (a sparse
  checkout of `components/mpas-ocean/src`, `components/mpas-framework/src`
  and `share/util`). build.sh checks `tools/e3sm_ocean_oracle/SOURCES.sha256`.
- Compiled verbatim with E3SM's ocean cpp switches (`MPAS_ESM_SHR_CONST`,
  `CORE_OCEAN`, `EXCLUDE_INIT_MODE`): `mpas_ocn_time_integration_split.F`,
  every forward-mode module it reaches (the list is build.sh's), the
  framework's constants, hash, sort and operators, `shr_kind_mod` and
  `shr_const_mod`. `mpas_ocn_config.F` includes the registry parser's
  `config_*.inc`, generated from the preprocessed `Registry.xml`.
- Stand-ins: the v8.4.2 oracle's `stubs.F90` (pools, timekeeping, logging),
  `stubs_e3sm.F90` (stream manager, forcing, global sums) and
  `stubs_unported.F90` (CVMix, GOTM, the BGC tracer groups, self-attraction
  and loading, vertical remapping: each stops by name if reached).
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle` pixi
  environment), `-O0 -ffp-contract=off`, RKIND 8; no FMA instruction in any
  object. libm: the host glibc 2.44.
- Driver: `run_split_step.F90`. It follows `ocn_forward_mode_init` from the
  point the streams are read (config and constants init, `ocn_meshCreate`,
  every module init, `ocn_time_integration_split_init` with
  `config_do_restart`), replaces E3SM's advection stencils with the
  stream's, computes the starting state's diagnostics, takes one step and
  writes every field back. With `mesh` it writes the fields back after
  `ocn_meshCreate` and stops.

## Cases

| case | nCells | nVertLevels | what it covers |
|---|---|---|---|
| `e3sm_split_defaults` | 40 | 8 | the v8.4.2 `split_defaults` case's mesh and state under E3SM's configs (registry defaults, the shared options at the v8.4.2 values, `split_explicit`, no CVMix); every field after one step |
| `e3sm_mesh_stretching` | 40 | 8 | `ocn_meshCreate` alone on that mesh with the derived fields scrambled, `minLevelCell` in 1..`maxLevelCell`, unmatched kites; `uniform_stretching` |
| `e3sm_mesh_fixed` | 40 | 8 | the same with `config_vert_coord_movement = 'fixed'` |

The mesh cases keep only the fields `ocn_meshCreate` writes
(`MESH_OUTPUTS`). The split-step outputs are the reference
`woof.hex.mpas_ocean_e3sm.split_step` is held to word for word in exact
mode (plan E0b, `tests/test_e3sm_ocean_oracle.py`).

Regenerated 2026-12-11 (plan E0b) with the same build: the stream's halo
tables now have MPAS's sizes at `config_num_halos = 3` (`nCellsArray` 4
entries, `nEdgesArray` and `nVerticesArray` 5). The first fixture's
4-entry edge table was one short: E3SM's split step reads
`nEdgesHalo(config_num_halos+1)` = `nEdgesArray(5)` for the baroclinic
thickness, and the oracle read past the end (0), so stage 2's
`baroclinicThickness` was 0 on every edge. Only the split case's inputs
and outputs changed.
