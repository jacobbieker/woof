# MPAS-Ocean v8.4.2 init-mode oracle

Written by `tools/mpas_ocean_oracle/build.sh` and
`make_fixture.py --piece init` on pb (Linux 6.12 x86_64, glibc 2.44),
2026-12-10; regenerated 2026-12-12 with the P1b cases (P1a's cases carry the
new fields, so their inputs and noise differ) and 2026-12-13 with the P1c
rx1 and haney cases and 2026-12-15 with the C6c isomip_plus cases and again
2026-12-15 with two more isomip_plus cases (the earlier cases' words unchanged each time).

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_ocean_oracle/SOURCES.sha256`.
- Compiled verbatim: `mode_init/mpas_ocn_init_vertical_grids.F`,
  `mpas_ocn_init_cell_markers.F`, `mpas_ocn_init_baroclinic_channel.F`,
  `mpas_ocn_init_lock_exchange.F`, `mpas_ocn_init_overflow.F`,
  `mpas_ocn_init_internal_waves.F`, `mpas_ocn_init_sea_mount.F`,
  `mpas_ocn_init_soma.F`, `mpas_ocn_init_ziso.F`,
  `mpas_ocn_init_isomip_plus.F`, `mpas_ocn_init_ssh_and_landIcePressure.F`,
  `mpas_ocn_init_interpolation.F` and the equation of state
  (`shared/mpas_ocn_equation_of_state*.F`), with
  `ocn_init_routines_compute_mesh_scaling` cut verbatim out of
  `shared/mpas_ocn_init_routines.F` (`init_routines_cut_head.F90`).
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle` pixi
  environment), `-O0 -ffp-contract=off`, `-DSINGLE_PRECISION` for
  `oracle-r4.npz`, RKIND 8 for `oracle-r8.npz`; no FMA instruction in any
  object. libm: host glibc 2.44 (`powf`, `expf`, `sinf`, `cosf`, `tanhf` at RKIND 4;
  `pow`, `exp`, `sin`, `cos`, `tanh` at RKIND 8). `mpas_stream_manager` is a
  stub with no streams (`stubs_stream.F90`, init build only; ziso's `y_period` attribute goes nowhere).
  `mpas_io` and `mpas_io_streams` are stand-ins (`stubs_io.F90`, init build
  only) that answer isomip_plus's topography-file reads from the input
  stream's `topography` pool.
- Driver: `run_init.F90` (stream: `oracle_stream.F90`). A case's
  `oracle_init_piece` is `case` (`ocn_init_mode_run`'s case calls,
  `mpas_ocn_init_mode.F:257-271`, for the seven cases compiled), `isomip_plus`
  (`ocn_equation_of_state_init`, then `ocn_init_validate_isomip_plus` and
  `ocn_init_setup_isomip_plus` with the topography pool named) or `shared`
  (every `ocn_generate_vertical_grid` whose output the stream carries;
  per cell `ocn_alter_bottomDepth_for_pbcs` and
  `ocn_compute_layerThickness_zMid_from_bottomDepth` three ways; the five cell
  markers; the forward mode's maximum mesh density,
  `mpas_ocn_forward_mode.F:296-308` transcribed, and the mesh scaling), `rx1`
  (`ocn_init_vertical_grid_with_max_rx1`) or `haney`
  (`ocn_compute_Haney_number`). Every field is written back; the scratch
  fields are allocated filled with `huge()`.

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
| `internal_waves_z_level` | 84 (76) | 20 | z-level, the temperature perturbation, debug tracers |
| `internal_waves_isopycnal_distances` | 70 (64) | 12 | isopycnal layers displaced, the width as a distance |
| `sea_mount_sigma_exponential` | 144 (134) | 10 | the Registry defaults: sigma layers, exponential stratification |
| `sea_mount_z_level_linear` | 132 (124) | 16 | z-level (columns stopping at different levels), linear stratification |
| `soma_100layer` | 120 (110) | 100 | `100layerACMEv1` on a sphere: dry (culled) and wet columns |
| `soma_restoring_wrapped` | 90 (82) | 30 | the surface restoring, longitudes wrapped past pi |
| `ziso_flat` | 156 (148) | 30 | flat bottom, the Gaussian wind stress, both sponges |
| `ziso_slope_asf_frazil_debug` | 156 (148) | 40 | the slope, the easterly wind stress's three bands, the frazil mix, debug tracers |
| `ziso_no_cull_mask` | 120 (114) | 12 | `config_write_cull_cell_mask` off |
| `rx1_partial_cell` | 64 | 14 | the rx1 grid with partial bottom cells, 6 outer and 5 inner iterations, the mask grown 2 cells |
| `rx1_full_cell_tight` | 56 | 10 | full bottom cells, `config_rx1_max` 1.5, a 5 m minimum layer, one level minimum |
| `rx1_single_iterations_unaltered` | 57 | 12 | one outer and one inner iteration, the mask not grown (a fraction under the threshold left out), bottom cells unaltered, non-default weights |
| `rx1_defaults` | 50 | 16 | the Registry defaults (20 outer, 10 inner iterations) |
| `haney` | 71 | 14 | the Haney number of z* columns |
| `haney_shallow` | 46 | 6 | the same on 6 levels |
| `isomip_plus_ocean0` | 84 | 12 | `landIcePressure_from_top_density`, the rx1 grid, the Ocean0 linear EOS and T/S profiles, restoring and evaporation, debug tracers |
| `isomip_plus_coupled_partial_cell` | 72 | 10 | `config_vert_levels` given, partial bottom cells, `coupled` land-ice flux mode with its effective density |
| `isomip_plus_ssh_full_cell_jm` | 84 | 14 | `ssh` from `landIcePressure` iterated, full bottom cells, the Jackett-McDougall EOS, a minimum ocean fraction and maximum depth |
| `isomip_plus_pressure_rx1` | 78 | 9 | `landIcePressure` iterated with the rx1 grid (6 outer, 4 inner), minimum levels 4, non-default Coriolis, restoring rate and evaporation |
| `isomip_plus_pressure_no_rx1` | 84 | 11 | `landIcePressure` iterated without the rx1 grid (`config_use_rx1_constraint` off), partial bottom cells at a 0.3 fraction, minimum levels 2 |
| `isomip_plus_ssh_rx1` | 91 | 10 | `ssh` iterated with the rx1 grid (5 outer, 4 inner, `config_rx1_max` 2.5), minimum levels 3, debug tracers |

The rx1 and haney meshes are hexagonal tori (`woof.verify.mpas_ocean_hexmesh`)
with some cells removed as land (their neighbours' sentinels), a few dry
columns, a few cells flagged in `cullCell`, bathymetry partly below the grid,
and an ice shelf (land ice with a depressed sea surface, one cell in four of
it under the mask's 1e-6 threshold).

Each other mesh is a perturbed planar hexagonal layout with its cells permuted, so
the halo (cells beyond `nCellsSolve`) is a scattered share; the halo edges are
the shortest, so a minimum taken over them would show. The soma cases' latitude
and longitude span 0.3 rad either side of (35 N, 0 E); the ziso cases' channel
is scaled to the meshes (`config_ziso_meridional_extent` 220 km). Every output field
starts from noise, so a word the routines must leave alone is checked too.

The isomip_plus meshes are hexagonal (`woof.verify.mpas_ocean_hexmesh`) placed
in a planar x-y box, and their topography is SYNTHETIC
(`_isomip_topography` in `woof.verify.mpas_ocean_init_oracle`): non-uniform
x/y axes a little inside the cells' extent, a polynomial bed with noise and a
shallow bank, land from the west and south walls with fractional edges, a
floating fraction with a draft rising to the ice front, a keel, and a
smoothed draft mask ramp. Nothing in it is derived from the ISOMIP+ geometry
file (`Ocean1_input_geom_v1.01.nc`, CC BY-SA 4.0), which is neither read nor
committed.

## Grading

`tests/test_mpas_ocean_init_parity.py` and `woof hex ocean verify` run
`woof.hex.mpas_ocean.init_v842`, and every word must be bit-identical. At
RKIND 8 the baroclinic_channel, internal_waves, soma and ziso cases call
glibc's binary64 `sin`/`cos`: they are graded word for word in exact mode with
`WOOF_GLIBC239_LIBM64=1`; in correct mode (the default) their real fields are
held within a few units in the last place of the correctly rounded ones.
