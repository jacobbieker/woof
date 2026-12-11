# MPAS-Ocean v8.4.2 init-mode oracle

Written by `tools/mpas_ocean_oracle/build.sh` and
`make_fixture.py --piece init` on pb (Linux 6.12 x86_64, glibc 2.44),
2026-12-10.

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_ocean_oracle/SOURCES.sha256`.
- Compiled verbatim: `mode_init/mpas_ocn_init_vertical_grids.F`,
  `mpas_ocn_init_cell_markers.F`, `mpas_ocn_init_baroclinic_channel.F`,
  `mpas_ocn_init_lock_exchange.F`, `mpas_ocn_init_overflow.F`, with
  `ocn_init_routines_compute_mesh_scaling` cut verbatim out of
  `shared/mpas_ocn_init_routines.F` (`init_routines_cut_head.F90`).
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle` pixi
  environment), `-O0 -ffp-contract=off`, `-DSINGLE_PRECISION` for
  `oracle-r4.npz`, RKIND 8 for `oracle-r8.npz`; no FMA instruction in any
  object. libm: host glibc 2.44 (`powf`, `sinf`, `tanhf` at RKIND 4; `pow`,
  `sin`, `tanh` at RKIND 8).
- Driver: `run_init.F90` (stream: `oracle_stream.F90`). A case's
  `oracle_init_piece` is `case` (`ocn_init_mode_run`'s case calls,
  `mpas_ocn_init_mode.F:257-271`, for the three cases compiled) or `shared`
  (every `ocn_generate_vertical_grid` whose output the stream carries;
  per cell `ocn_alter_bottomDepth_for_pbcs` and
  `ocn_compute_layerThickness_zMid_from_bottomDepth` three ways; the five cell
  markers; the forward mode's maximum mesh density,
  `mpas_ocn_forward_mode.F:296-308` transcribed, and the mesh scaling). Every
  field is written back.

## Cases

| case | nCells (owned) | nVertLevels | what it covers |
|---|---|---|---|
| `shared_partial_cell` | 48 | 12 | partial bottom cells (a level dropped, a depth raised), single-level and dry columns, mesh scaling with the maximum density computed |
| `shared_full_cell_given_density` | 42 | 9 | full bottom cells, `config_maxMeshDensity` given, `on_a_sphere` (the markers warn and mark) |
| `shared_unaltered_cvt` | 30 | 17 | the bottom cells unaltered, configured 1dCVTgenerator stretches, mesh scaling off |
| `shared_partial_cell_coarse` | 36 | 5 | partial cells at a 0.45 fraction |
| `baroclinic_channel` | 120 (106) | 20 | the Registry defaults, debug tracers |
| `baroclinic_channel_distances_60layer` | 60 (52) | 60 | `60layerPHC`, the front width as a distance |
| `lock_exchange_y` | 72 (62) | 20 | z-level, y direction |
| `lock_exchange_x_42layer` | 72 (64) | 42 | `42layerWOCE`, x direction |
| `lock_exchange_z_odd` | 42 (36) | 9 | z direction, an odd level count |
| `lock_exchange_isopycnal` | 72 (66) | 2 | isopycnal layers |
| `overflow_z_level` | 96 (88) | 30 | z-level, the slope crossing levels |
| `overflow_sigma_distances` | 80 (72) | 12 | sigma layers, plug and slope as distances |
| `overflow_isopycnal` | 80 (74) | 2 | isopycnal layers (temperature over the whole block) |
| `overflow_z_level_100layer` | 48 (44) | 100 | `100layerACMEv1` |

Each mesh is a perturbed planar hexagonal layout with its cells permuted, so
the halo (cells beyond `nCellsSolve`) is a scattered share; the halo edges are
the shortest, so a minimum taken over them would show. Every output field
starts from noise, so a word the routines must leave alone is checked too.

## Grading

`tests/test_mpas_ocean_init_parity.py` and `woof hex ocean verify` run
`woof.hex.mpas_ocean.init_v842`, and every word must be bit-identical. At
RKIND 8 the baroclinic_channel cases call glibc's binary64 `sin`: they are
graded word for word in exact mode with `WOOF_GLIBC239_LIBM64=1`; in correct
mode (the default) their temperatures are held to the correctly rounded sine.
