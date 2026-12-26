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
  environment), `-O0 -ffp-contract=off`, RKIND 8, the operators with
  `-ffrontend-optimize` (inlined `MATMUL`, since 2026-12-23: every recorded word
  unchanged, on an AMD Ryzen 9 5950X and an Intel Core i7-10870H, both with
  FMA); no FMA instruction in any
  object. libm: the host glibc 2.44, with its FMA
  variants: glibc picks them by CPU, and without FMA and AVX2 73 RKIND 8 words
  differ (RKIND 4: none).
- Driver: `run_split_step.F90`. It follows `ocn_forward_mode_init` from the
  point the streams are read (config and constants init, `ocn_meshCreate`,
  every module init, `ocn_time_integration_split_init` with
  `config_do_restart`, off in the cold-start cases), replaces E3SM's advection stencils with the
  stream's, computes the starting state's diagnostics, takes one step and
  writes every field back. With `mesh` it writes the fields back after
  `ocn_meshCreate` and stops.

## Cases

| case | nCells | nVertLevels | what it covers |
|---|---|---|---|
| `e3sm_split_defaults` | 40 | 8 | the v8.4.2 `split_defaults` case's mesh and state under E3SM's configs (registry defaults, the shared options at the v8.4.2 values, `split_explicit`, no CVMix); every field after one step |
| `e3sm_wright_sshgrad_rayleigh` | 40 | 8 | plan E1: `config_eos_type = 'wright'` (reference pressure 2e6 Pa), `'ssh_gradient'`, `'constant_and_rayleigh'` with the bottom friction and depth-variable damping, harmonic-mean drag thickness |
| `e3sm_linear_forced_loglaw` | 40 | 8 | plan E1: `'linear'`, `'constant_forced'` (zonal 1.5e-6, meridional -2.5e-6), `'loglaw'` (roughness 0.05 m, layers to 300 m, Cd in [1e-3, 2e-2]) |
| `e3sm_variable_drag` | 40 | 8 | plan E1: `'spatially-variable'` with `bottomDrag` in [1e-3, 5e-3] |
| `e3sm_mannings_vegetation` | 40 | 8 | plan E1: `'mannings'` (`bottomDrag` as Manning's n in [0.02, 0.035]) with the vegetation drag (coefficient 1.09; random mask, every fifth cell's density 0), harmonic-mean |
| `e3sm_explicit_drag` | 40 | 8 | plan E1: `config_bottom_drag_mode = 'explicit'` (coefficient 2.5e-3) |
| `e3sm_gm_constant_ramp` | 40 | 8 | plan E2a: GM with `config_GM_closure = 'constant'` (kappa 900), the 'ramp' taper (15 to 25 km), Redi's kappa `'equalGM'` (Redi itself off); the Earth's radius for `betaEdge` |
| `e3sm_gm_n2_rossby` | 40 | 8 | plan E2a: `'N2_dependent'`, the 'RossbyRadius' tapers (GM and Redi), `config_GM_minBclModeSpeed_method = 'computed'` |
| `e3sm_gm_visbeck` | 40 | 8 | plan E2a: `'Visbeck'`, no taper, `config_GM_Visbeck_max_depth = 150` |
| `e3sm_gm_eden_greatbatch_submeso` | 40 | 8 | plan E2a: `'EdenGreatbatch'` with the submesoscale eddies and the fixed-depth mixed layer depth (`config_eddyMLD_use_old = .false.`, reference depth 15 m) |
| `e3sm_submeso` | 40 | 8 | plan E2a: the submesoscale eddies alone (tau 1 day, the old mixed layer depth at 2e5 Pa, threshold 1 kg m-3) |
| `e3sm_ab2_defaults` | 40 | 8 | plan E4a: `'split_explicit_ab2'` on a restart (AB2 on the stream's `normalVelocityTendOld` and `CoriolisTermOld`, drawn in +-1e-5 m s-2 from a stream of their own, seed + 41) |
| `e3sm_ab2_cold_start` | 40 | 8 | plan E4a: the same without `config_do_restart` (the init's barotropic split, the forward-Euler first step with the configured iteration counts) |
| `e3sm_ab2_upwind_submeso` | 40 | 8 | plan E4a: AB2 on a restart with upwind thickness fluxes, the submesoscale eddies, gam1 0.4, gam2 0.7, one barotropic correction |
| `e3sm_ab2_cold_filter_upwind` | 40 | 8 | plan E4a: a cold start with `config_filter_btr_mode` (fixed coordinates, as E3SM's init requires), upwind thickness fluxes, two first-iteration baroclinic iterations |
| `e3sm_split_cold_start` | 40 | 8 | W04: `'split_explicit'` without `config_do_restart` (`ocn_time_integration_split_init`'s barotropic split) |
| `e3sm_split_cold_filter_upwind` | 40 | 8 | W04: the same with `config_filter_btr_mode` (fixed coordinates) and upwind thickness fluxes |
| `e3sm_split_ssh2` | 40 | 8 | W04: `config_btr_solve_SSH2`, the barotropic SSH corrector, with the registry's gam3 (1.0) and two velocity corrections |
| `e3sm_split_ssh2_upwind_gam3` | 40 | 8 | W04: the corrector with upwind thickness fluxes, gam3 0.6, gam2 0.7, one velocity correction |
| `e3sm_ab2_ssh2_gam3` | 40 | 8 | W04: the corrector under `'split_explicit_ab2'` on a restart, gam3 0.6 |
| `e3sm_ztilde_split` | 40 | 8 | W04: `config_use_freq_filtered_thickness`, a quarter-day filter |
| `e3sm_ztilde_split_restore_iter3` | 40 | 8 | W04: with the restoring, min/max thickness, three iterations |
| `e3sm_ztilde_ab2` | 40 | 8 | W04: with the restoring under `'split_explicit_ab2'`, a restart (one iteration) |
| `e3sm_ztilde_ab2_cold` | 40 | 8 | W04: the same on a cold start (two iterations, no recomputed thickness) |
| `e3sm_ztilde_si` | 40 | 8 | W04: the filter under `'split_implicit'` |
| `e3sm_rk4_defaults` | 40 | 8 | W04: `'RK4'`, `ocn_time_integrator_rk4` |
| `e3sm_rk4_gm_redi` | 40 | 8 | W04: RK4 with GM and Redi (`equalGM`) |
| `e3sm_rk4_submeso` | 40 | 8 | W04: RK4 with the submesoscale eddies |
| `e3sm_rk4_ztilde` | 40 | 8 | W04: RK4 with the frequency-filtered thickness and its restoring |
| `e3sm_rk4_filter_btr` | 40 | 8 | W04: RK4 with `config_filter_btr_mode`, upwind thickness fluxes, explicit bottom drag |
| `e3sm_rk4_wetting_factor` | 40 | 8 | W04: RK4 with a drawn `wettingVelocityFactor` (0 to 0.4) |
| `e3sm_rk4_prescribed` | 40 | 8 | W04: RK4 with prescribed velocity and thickness, no tracer tendency |
| `e3sm_rk4_no_coriolis` | 40 | 8 | W04: RK4 with `config_disable_vel_coriolis` |
| `e3sm_split_no_coriolis` | 40 | 8 | W04: `split_explicit` with `config_disable_vel_coriolis` |
| `e3sm_mesh_stretching` | 40 | 8 | `ocn_meshCreate` alone on that mesh with the derived fields scrambled, `minLevelCell` in 1..`maxLevelCell`, unmatched kites; `uniform_stretching` |
| `e3sm_mesh_fixed` | 40 | 8 | the same with `config_vert_coord_movement = 'fixed'` |
| `e3sm_mesh_density` | 40 | 8 | plan S2b: `config_hmix_scaleWithMesh` without the reference width (the mesh-density form), `meshDensity` drawn in [0.02, 1), the dummy cell's 0, `config_maxMeshDensity` -1 (the array's maximum) |
| `e3sm_mesh_density_given_max` | 40 | 8 | plan S2b: the same with `config_maxMeshDensity` 0.6 (scalings above and below one) and a drawn dummy density |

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

Regenerated 2026-12-16 (plan E1) with the same build: the five E1 cases
added (each starts from `split_defaults`; the drag and vegetation fields
are drawn in their physical ranges from a stream of their own, seed + 23).
The defaults and mesh cases' inputs and outputs are unchanged.

Regenerated 2026-12-16 (plan E2a) with the eddy helpers module
(`mpas_ocn_eddy_parameterization_helpers.F`) compiled and the driver's
pre-step: before `ocn_time_integrator_split` it calls what
`ocn_forward_mode_run` does before `ocn_timestep` (the mixed layer depth
always; the buoyancy gradient with GM or the submesoscale eddies; the
submesoscale velocity; the GM bolus velocity). The five E2a cases added.
Since the mixed layer depth now runs in every case, the earlier cases'
`indMLD` and `dThreshMLD` changed; no other field did.

Regenerated 2026-12-16 (plan E4a) with `mpas_ocn_time_integration_split_ab2.F`
compiled (pinned in SOURCES.sha256) and the driver calling
`ocn_time_integration_split_ab2_init` and `ocn_time_integrator_split_ab2`
when `config_time_integrator = 'split_explicit_ab2'`. The four AB2 cases
added; every earlier case's inputs and outputs are unchanged.

Regenerated 2026-12-18 (E4b leftovers) on pb with the E4c build (E3SM
648b167b, Reference LAPACK 3.12.0): two split-implicit cases added.
`e3sm_si_fallback_1210` is `split_defaults`' mesh drawn at 1210 cells (same
seed) under E3SM's default 'ras': above 1200 cells per rank the LAPACK build
switches to Jacobi and 's-step CG' with serial sums. The fixture keeps only
its step's state, `barotropicThicknessFlux` and four solver vectors.
`e3sm_si_two_iter_large1_sunk` runs two iterations of one large iteration,
with cell 1's layers thinned so its column top is 12 m down (the init's
minimum SSH is below -10 m, so ismf = 0). Every earlier case's inputs and
outputs are byte-identical.

Regenerated 2026-12-18 (plan S2b, after the E4b leftovers) with the same sources and driver: the two
mesh-density mesh cases added (densities drawn after the scrambled fields,
so the other cases' draws are unchanged). Every earlier case's inputs and
outputs are unchanged.

Extended 2026-12-21 (W04) with the same sources and driver: five cases of
`split_explicit`'s cold start and the barotropic SSH corrector. They are in a
file of their own, `oracle-r8-w04.npz`, so later cases do not rewrite the
earlier 15 MB; `oracle-r8.npz` was regenerated word for word and is unchanged.
Five cases of the frequency-filtered thickness were added the same day (its
state and tendencies drawn from a stream of their own, seed + 59); no earlier
case changed. `config_use_highFreqThick_del2` has no case: E3SM's
`ocn_high_freq_thickness_hmix_del2_tend` reads four local pointers it never
associates, and the oracle crashes there as E3SM would.
Seven RK4 cases were added the same day with a build that also compiles
`mpas_ocn_time_integration_rk4.F` verbatim (pinned in SOURCES.sha256); no
earlier case changed.
`oracle-r8-w03.npz` (2026-12-22, W03) holds five cases of the bulk surface
forcing and the short-wave absorption, compiled before from the same pinned
sources but never switched on. The stubs' `MPAS_forcing_init_*` now return
for the group `shortwave_monthly_observations` (the stream gives its three
fields), and `mpas_ocn_tracer_short_wave_absorption_variable.F` alone is
compiled with `-finit-integer=1`: it reads `minLevelCell(iCell)` ahead of its
cell loop, with `iCell` unset. Seven more cases hold the active tracers'
surface and interior restoring, exponential decay, ideal age and
transit-time distribution (their forcing subpools are in those cases'
streams only). No earlier case changed.

Two cases (`e3sm_outside_zero_split`, `e3sm_outside_zero_rk4`, the same file)
hold zeros where E3SM's step reads outside the water (below each column, and in
row nCells+1), for `woof_e3sm_outside_columns = 'zero'`.

One case (`e3sm_one_level_edges_redi`, the same file, 2026-12-22, the CVMix
build) gives every fifth cell a single level, so Redi's along-layer term runs
on one-level edges, where E3SM adds it twice; tracer advection is off, since
the lane refuses one-level columns under the monotone advection.

Eight cases of CVMix and KPP (`e3sm_cvmix_*`, the same file, 2026-12-22) come
from a build with `CVMIX_SOURCE`: E3SM's `mpas_ocn_vmix_cvmix.F` (pinned in
SOURCES.sha256) and the ten modules of CVMix-src
`52aac958e05cdb2471dc73f9ef7fb4e816c550f2`, the commit of E3SM's submodule
(CVMIX_SOURCES.sha256), compiled verbatim at RKIND 8 in place of the stand-in.
None of CVMix is in this repository. The previous step's boundary layer and
non-local flux, and the ice, are drawn from a stream of their own (seed + 83).
No earlier case changed.

That CVMix commit and the Apache-2.0-licensed `fce42219` the port is taken
under (NOTICE, section 18; `../mpas_ocean_cvmix/PROVENANCE.md` for v8.4.2's)
were compared for the routines E3SM reaches, `lStokesMOST` off as E3SM leaves
it:

| result | routines |
|---|---|
| identical | `cvmix_kpp_compute_nu_at_OBL_depth_LMD94`, `cvmix_kpp_compute_enhanced_diff`, `cvmix_kpp_compute_kOBL_depth`, the 'ParabolicNonLocal' shapes in `cvmix_coeffs_kpp_low` |
| differ, same result on E3SM's path | `cvmix_kpp_compute_OBL_depth_low` (the Ekman limit included: both cap under stable forcing off the equator), `cvmix_kpp_compute_bulk_Richardson`, `cvmix_kpp_compute_unresolved_shear` (no Langmuir entrainment), the turbulent scales, `cvmix_init_kpp`, `cvmix_math_evaluate_cubic` (its derivative, unused with `lnoDGat1`), `cvmix_coeffs_shear_low` (`PP_kappa_b`, 0 here), the convection |
| not ported | `cvmix_coeffs_kpp_low` with `config_cvmix_kpp_use_enhanced_diff = .false.`, where E3SM's commit leaves the interface under the boundary layer at zero and `fce42219` keeps the interior value: refused by name |

`oracle-r8-landice.npz` (2026-12-22) holds ten cases of the land-ice fluxes and the subglacial
runoff, from sources already pinned and compiled. With either on, the driver now calls
`ocn_forcing_build_fraction_absorbed_array`, `ocn_surface_land_ice_fluxes_build_arrays` and
`ocn_surface_land_ice_fluxes_accumulate_fluxes` before the step, as `ocn_forward_mode_run` does.
Their inputs come from a stream of their own (seed + 89): ice over about half the cells, a fifth
of it grounded, and in the melt cases water on both sides of its freezing point. In exact mode the
ISOMIP case only freezes: E3SM evaluates its freezing point at the boundary layer's temperature,
not its salinity. The kinetic energy in row nCells+1, which a boundary edge's top drag reads, is
0 in these cases, as MPAS allocates it. No earlier case changed.

`oracle-r8-latitude.npz` (2026-12-22) holds two cases of CVMix's latitude-dependent background, from
sources already pinned and compiled. Its cells lie between 79 S and 77 N, some of them inside each
case's taper. In the PP shear case E3SM's diffusivity goes down to minus the background. No earlier
case changed.

`oracle-r8-waves.npz` (2026-12-22) holds four cases of Langmuir turbulence with the theory wave, from
sources already pinned and compiled: every mixing and entrainment option, two matchings, land ice, and
a fixed boundary layer. Every ninth cell has no wind. In the 'LF17' case two cells have no friction
velocity, and E3SM's bulk Richardson numbers there are not numbers. No earlier case changed. CVMix's
Langmuir routines (`cvmix_kpp_EFactor_model`, `cvmix_kpp_ustokes_SL_model`, the three entrainment forms of
`cvmix_kpp_compute_unresolved_shear` and the enhancement in `cvmix_coeffs_kpp_low`) do the same arithmetic
at 52aac958 and at the Apache-2.0-licensed fce42219, which only takes the surface buoyancy flux level by level.

`oracle-r8-waves.npz` also holds three cases with a wave model's Stokes drift (`e3sm_active_wave_*`), in
6, 4 and 3 wavenumber partitions, from inputs of their own (seed + 97). `ocn_stokes_drift_init` allocates that
many wavenumbers and always writes six, past the end of the array with 3 or 4: E3SM crashed with 3 here.
make_fixture.py runs those two with room behind each allocation (`pad_malloc.c`), which changes no word.

`oracle-r8-halo.npz` (2026-12-22) holds 13 of the land-ice, frazil and tide cases again, on a block with
halo cells (`HALO_CASES`): 28 of the 40 cells are owned, with 84 of the 120 edges and 56 of the 80
vertices, and the rest lie in three halo layers (four of edges and vertices). The driver's halo
exchanges do nothing, so the owned part is linked to itself alone: its words are E3SM's, and a halo
row's show how far each loop runs. Only the state, the forcing and the land-ice diagnostics are kept.
Same sources and driver; no earlier case changed.

`oracle-r8-tides.npz` (2026-12-22) holds six cases of the tidal potential, the tidal boundary and the
topographic wave drag, from sources already pinned and compiled. The driver now sets the calendar when
the potential is on, repeats `ocn_vel_forcing_topographic_wave_drag_init` after the starting
diagnostics (`ocn_forward_mode_init` runs it there: it reads `layerThickEdgeMean`), and calls
`ocn_tidal_forcing_build_array` after the land-ice arrays, as `ocn_forward_mode_run` does. The inputs
come from a stream of their own (seed + 101). No earlier case changed.

`oracle-r8-frazil.npz` (2026-12-22) holds four cases of frazil ice, from sources already pinned and
compiled. The driver now calls `ocn_frazil_forcing_build_arrays` before the land-ice arrays, as
`ocn_forward_mode_run` does; it returns at once with the option off. The inputs come from a stream
of their own (seed + 97): water within 0.2 C of -1.9 C, so ice forms and melts in one column, a third
of the columns too warm and some fresher than the ice's reference salinity. The cases set E3SM's own
open-ocean freezing coefficients: with the v8.4.2 table's -1.8 C on top of E3SM's liquidus no ice
forms. No earlier case changed.

`oracle-r4.npz` (2026-12-21) holds 11 of the cases at RKIND 4
(`run_split_step_r4`, the same sources with `-DSINGLE_PRECISION`; the case
list is `R4_CASES`). Each real input is the r8 case's rounded once to
binary32. E3SM does not run its ocean at RKIND 4. The split-implicit step
does not compile there, so it has no r4 case. The intrinsics are the host
glibc 2.44's binary32 ones.
