# MPAS-Ocean v8.4.2 oracles: momentum and thickness tendency terms

`run_oracle.F90` drives `ocn_vel_coriolis_tend`, `ocn_vel_vadv_tend`,
`ocn_thick_hadv_tend` and `ocn_thick_vadv_tend`, with their `_init`
routines, from MPAS-Model v8.4.2 (`f34984b2c89353cf31c235b08d3b4acd96b37bb3`),
byte-unmodified. Each routine adds into its own tendency array. `stubs.F90`
stands in for the framework. It uses the name-lookup pool of
`tools/mpas_seaice_oracle/stubs.F90`, extended with character and real
configs and the 1-D dimension arrays, and it carries no arithmetic.
`mpas_ocn_constants.F` is compiled verbatim for its `ocnConfigs` pointer.

`run_pgrad_hmix.F90` drives `ocn_vel_pressure_grad_tend` (every
`config_pressure_gradient_type`) and `ocn_vel_hmix_tend` (del2, Leith, del4
and the del2 and del4 tensor forms, through `ocn_vel_hmix_del2`, `_leith` and
`_del4`), byte-unmodified, with `mpas_constants.F` (gravity, pii). The tensor
forms' operators are cut verbatim (awk ranges in build.sh) out of
`src/operators/mpas_{matrix,vector,tensor}_operations.F` into
`mpas_ocn_vel_hmix_operators_cut.F` (module heads in `operators_cut_head.F90`;
the routines need no domain or block framework); stubs.F90 is compiled with
`-DMPAS_OCEAN_OPERATORS_VERBATIM` so its stand-ins for those modules drop out
(the seaice, coupler and MALI builds keep them). The stubs add the scratch
fields (`field2DReal`, `field3DReal`, `mpas_allocate_scratch_field`),
`mpas_threading` and `mpas_log`, which drops informational lines and stops on
an error or critical one.

`run_tendency.F90` drives `ocn_tend_vel` and `ocn_tend_thick` from
`mpas_ocn_tendency.F` (byte-unmodified), with every term they call compiled
verbatim (bulk forcing, `ocn_forcing`, the velocity forcing modules and the
thickness surface flux added to the above). It also drives
`ocn_vel_forcing_tend` and `ocn_thick_surface_flux_tend` on their own.
`stubs_tendency.F90` stands in for the modules `mpas_ocn_tendency.F` USEs
but `ocn_tend_vel`/`ocn_tend_thick` never reach: tracers, diagnostics, vmix
and the equation of state. Their dummy declarations are copied from v8.4.2
and their bodies stop by name. Land-ice fluxes and frazil return when
switched off and stop by name when on.

`run_eos.F90` drives `ocn_equation_of_state_density` ('linear' and 'jm'),
byte-unmodified, as `ocn_diagnostic_solve` and `ocn_vmix_coefs_rich` call it
(the five displacement/coefficient combinations, and an 'absolute' one at the
deepest level), and `ocn_freezing_temperature` with its salinity derivative.
build.sh compiles the three equation-of-state modules in a directory of their
own (`eos/`), so the real `ocn_equation_of_state` replaces
`stubs_tendency.F90`'s stand-in there; `stubs.F90` gains the `dm_info` type
they declare.

`run_diagnostics.F90` drives `ocn_diagnostic_solve`, cut verbatim with
`ocn_diagnostics_init` and `ocn_compute_land_ice_flux_input_fields` out of
`mpas_ocn_diagnostics.F` (awk ranges, in `eos/`) into
`diagnostics_cut_head.F90`'s module, with the real equation of state and
`mpas_ocn_diagnostics_routines.F`. It is self-describing (configs and fields
by pool and name; an inactive package's fields are unassociated pointers),
so later pieces can reuse its pattern.

`run_tracer_advection.F90` drives `ocn_tracer_advection_init` and
`ocn_tracer_advection_tend` (the three advection modules verbatim, the two
vertical stencils cut out of `src/operators/mpas_tracer_advection_helpers.F`).
`run_tracer_hmix.F90` drives `ocn_tracer_hmix_init`, `ocn_tracer_hmix_redi_init`
and `ocn_tracer_hmix_tend` (the four mixing modules verbatim).
`run_tend_tracer.F90` drives `ocn_tend_tracer` with `mpas_ocn_tendency.F`
compiled in `eos/` against the real tracer modules, bulk forcing,
diagnostics and equation of state, and the tracer packages: interior
restoring, exponential decay, ideal age and TTD verbatim, the surface
restoring and ohlmann00's variable short wave cut verbatim (awk ranges in
build.sh) without their monthly-forcing readers (`surface_restoring_cut_head.F90`,
`sw_variable_cut_head.F90`). `stubs_unported.F90` stands in for the
modules no oracle compiles; `stubs_tendency.F90` keeps the stand-ins the
tendency oracle uses for modules others compile for real.
`run_vmix.F90` drives `ocn_vmix_init` and `ocn_vmix_implicit` (`mpas_ocn_vmix.F`
and its coefficient modules verbatim; `stubs_vmix.F90` stands in for CVMix).
`run_vert_transport.F90` drives `ocn_vert_transport_velocity_top` (in the
diagnostics cut) with `mpas_ocn_thick_ale.F` verbatim.
`run_btr_subcycle.F90` drives the split-explicit step's barotropic stage:
build.sh cuts `ocn_time_integrator_split`'s declarations, config lookups and
stage 2 verbatim out of `mpas_ocn_time_integration_split.F` (awk ranges)
into `btr_subcycle_cut_head.F90`'s module. The stubs give a field's time
level 2 as the pool entry `NAME@2` and make a halo exchange the identity.
`run_split_step.F90` drives one whole `ocn_time_integrator_split` (cut
verbatim) over every module it reaches, compiled verbatim:
`mpas_ocn_time_average_coupled.F`, `mpas_ocn_effective_density_in_land_ice.F`,
and the two `mpas_reconstruct` routines cut out of
`mpas_vector_reconstruction.F` (`vector_reconstruction_cut_head.F90`), GM
(`mpas_ocn_gm.F`, at RKIND 4 with `-fno-range-check`) and
`ocn_reconstruct_gm_vectors` cut out of `mpas_ocn_diagnostics.F`
(`gm_vectors_cut_head.F90`). The driver computes the starting
diagnostics first, as MPAS's init does.
`run_forward.F90` drives the forward mode over N steps: `ocn_timestep` and
`ocn_timestep_init` cut verbatim out of `mpas_ocn_time_integration.F`
(`timestep_cut_head.F90`), `ocn_time_integration_split_init` with the step's
cut, the state part of `ocn_init_routines_block` transcribed (with GM's
bolus velocity, its transport and its vectors under `config_use_standardGM`), the absorbed
fractions and the time-level shift. stubs.F90 carries the time manager on
whole seconds, the two-level shift and initialisation (`NAME`/`NAME@2`), and
character and real scalar fields.
`run_init.F90` drives the init mode in its own build directory (`init/`): the
vertical grids, the cell markers and the baroclinic_channel, lock_exchange and
overflow setups compiled verbatim, `ocn_init_routines_compute_mesh_scaling` cut
out of `mpas_ocn_init_routines.F` (`init_routines_cut_head.F90`); its
`oracle_init_piece` config picks the cases (`case`) or the shared machinery
(`shared`: every grid, the partial bottom cells, the thickness from the bottom
depth, the markers, the maximum mesh density and the mesh scaling). It calls
`powf`/`sinf`/`tanhf` (RKIND 4) and `pow`/`sin`/`tanh` (RKIND 8).
`run_diagnostics.F90`, `run_tracer_advection.F90`, `run_tracer_hmix.F90`, `run_tend_tracer.F90`, `run_vmix.F90`, `run_vert_transport.F90`, `run_btr_subcycle.F90`, `run_split_step.F90` and `run_forward.F90` read and write
`oracle_stream.F90`'s self-describing streams.

gfortran calls `expf`/`cosf`/`sinf` (RKIND 4) and `exp` (RKIND 8). On glibc
these are the host's. Elsewhere build.sh links `tools/oracle_libm/glibc_host.cpp`,
the repository's MIT glibc transcriptions compiled for the host, which the
MALI oracles share.

## Build and run (Linux, gfortran, CPU only)

```bash
pixi run -e mpas-oracle bash tools/mpas_ocean_oracle/build.sh "$MPAS_V842" "$BUILD_DIR"
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR"
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece pgrad_hmix
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece tendency
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece eos
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece diagnostics
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece tracer_advection
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece tracer_hmix
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece tend_tracer
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece tend_tracer_forcing
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece vmix
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece vmix_tanh
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece vert_transport
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece btr_subcycle
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece split_step
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece forward
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece split_step_gm
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece forward_gm
pixi run -e default python tools/mpas_ocean_oracle/make_fixture.py "$BUILD_DIR" --piece init
```

build.sh checks `SOURCES.sha256` and builds `run_oracle_r4` and
`run_pgrad_hmix_r4` (`-DSINGLE_PRECISION`, MPAS's default) and their `_r8`
twins (RKIND 8), all at
`-O0 -ffp-contract=off`. It fails if an object contains an FMA instruction.

## Grade the GPU port

```bash
pixi run -e default python -m pytest tests/test_mpas_ocean_tend_parity.py tests/test_mpas_ocean_pgrad_hmix_parity.py \
    tests/test_mpas_ocean_tendency_parity.py tests/test_mpas_ocean_eos_parity.py \
    tests/test_mpas_ocean_diagnostics_parity.py tests/test_mpas_ocean_tracer_advection_parity.py \
    tests/test_mpas_ocean_tracer_hmix_parity.py tests/test_mpas_ocean_tend_tracer_parity.py \
    tests/test_mpas_ocean_vmix_parity.py tests/test_mpas_ocean_vert_transport_parity.py \
    tests/test_mpas_ocean_btr_subcycle_parity.py tests/test_mpas_ocean_split_step_parity.py \
    tests/test_mpas_ocean_forward_parity.py tests/test_mpas_ocean_split_step_gm_parity.py \
    tests/test_mpas_ocean_forward_gm_parity.py tests/test_mpas_ocean_init_parity.py
pixi run -e default woof hex ocean verify
```
