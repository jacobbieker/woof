# E3SM v3.2.0 MPAS-Ocean oracle

The reference the E3SM lane (`woof.hex.mpas_ocean_e3sm`, plan Lane B) is
held against: E3SM v3.2.0's ocean forward step compiled verbatim.

```
bash tools/e3sm_ocean_oracle/build.sh E3SM_SOURCE_ROOT BUILD_DIR
pixi run -e default python tools/e3sm_ocean_oracle/make_fixture.py BUILD_DIR
```

`E3SM_SOURCE_ROOT` is E3SM at tag v3.2.0 (648b167b7f); a sparse checkout of
`components/mpas-ocean/src`, `components/mpas-framework/src` and
`share/util` is enough. build.sh checks every file it uses against
`SOURCES.sha256`, preprocesses `Registry.xml` and runs the framework's
registry parser for `mpas_ocn_config.F`'s include files, and links
`run_split_step_r8` and `run_split_step_r4` (`-DSINGLE_PRECISION`, the
framework's own RKIND 4 switch). E3SM runs its ocean at RKIND 8 only; the r4
build is a reference for single-precision ports. It has no split-implicit
step: `mpas_ocn_time_integration_si.F` calls `dsqrt` on RKIND reals, which
no compiler accepts at RKIND 4. gfortran, cpp and the C compiler are the `mpas-oracle`
pixi environment's unless `GFORTRAN`, `CPP`, `CC` name others.

- `run_split_step.F90`: the driver (`INPUT OUTPUT [mesh]`); the stream is
  the v8.4.2 oracle's (`tools/mpas_ocean_oracle/oracle_stream.F90`). It
  steps `ocn_time_integrator_split`, or with `config_time_integrator =
  'split_explicit_ab2'` `ocn_time_integrator_split_ab2`, or with
  `'split_implicit'` `ocn_time_integrator_si`, or with `'RK4'`
  `ocn_time_integrator_rk4`, each after its init.
  `mpas_ocn_time_integration_si.F` is compiled with `-DUSE_LAPACK`. Its
  one-rank global sums (`mpas_global_sum_nfld`'s Knuth double-double
  accumulation, `MPI_Allreduce`) are in `stubs_e3sm.F90`, with `mpif.h`'s
  constants. The packed LAPACK and BLAS routines that 'ras' and
  'block_jacobi' call (`DPPTRF`, `DPPTRI`, `DSPMV` and what they call) are
  Reference-LAPACK v3.12.0's, verbatim in `lapack/` (modified BSD,
  `lapack/LICENSE`), compiled with the oracle's flags.
- `stubs_e3sm.F90`, `stubs_unported.F90`: what the v8.4.2 oracle's
  `stubs.F90` does not stand in for (that file is shared; E3SM's framework
  calls add pool and timekeeping entry points to it).
- `registry_defaults.py`: the processed registry's namelist defaults into
  `woof/hex/mpas_ocean_e3sm/data/registry-defaults.json` (482 options, the
  analysis members' left out); the cases send every one.
- `make_fixture.py`: the cases of `woof.verify.e3sm_ocean_split_step_oracle`
  into `tests/data/oracles/e3sm_ocean_split_step`.

Reuse from v8.4.2: the stream format and its Python side, the framework
stubs, and the v8.4.2 cases' meshes and states (each E3SM case starts from
one). E3SM's own modules are compiled from E3SM's tree, including those
byte-identical with v8.4.2's (the P0 source-diff manifest lists them), so the
build has one pin.

Before the step the driver calls what `ocn_forward_mode_run` does before
`ocn_timestep` (plan E2a): the mixed layer depth, the buoyancy gradient,
the submesoscale velocity and the GM bolus velocity
(`mpas_ocn_eddy_parameterization_helpers.F`, `mpas_ocn_gm.F`).

Not compiled (plan follow-ups): CVMix (E3SM pins 52aac958), GOTM, the BGC
tracer groups, self-attraction and loading, vertical remapping (E3), the
tapered vertical coordinate (the mesh port refuses it), and `ocn_init_routines_block`'s cold-start preparation (the
cases restart: the stream gives the state, and the advection coefficients
replace E3SM's `computeDerivTwo` ones).
