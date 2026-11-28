# MPAS-Seaice v8.4.2 column-package oracle: the coupled step with the incremental remap and the vertical tracers

Written by `tools/mpas_seaice_oracle/build.sh` and
`make_column_fixture.py --cases bgc_remap_step` on pb (Linux 6.12 x86_64,
glibc 2.44), 2026-11-28.

- MPAS source: MPAS-Model v8.4.2 (`f34984b2`), every file checked against
  `tools/mpas_seaice_oracle/SOURCES.sha256`, compiled verbatim as in
  `../mpas_seaice_bgc_brine/PROVENANCE.md` (gfortran 16.2.0, `-O0
  -ffp-contract=off`, RKIND 8). The build is the same as the one for
  `../mpas_seaice_bgc_nonreactive_step`. `run_column.F90` and `build.sh` are
  unchanged: the `seaice_step` stage already compiles
  `seaice_init_advection` and the incremental remap verbatim, with
  `rbf_standins.F90`, so `coeffs_reconstruct` is the input's.
- Configuration: the coupled step (`_COUPLED_BASE`: the column package, the
  variational velocity solver, BL99, the delta-Eddington shortwave) with
  `config_use_advection` (`incremental_remap`), the column biogeochemistry
  with the brine height and `config_use_vertical_tracers`, two dynamics
  subcycles (revised EVP, 12 elastic subcycles), exponential ridging, 3
  categories, 4 ice layers, `nBioLayers` 7, two steps of 1800 s. The oracle
  gives `totalChlorophyll` an array that is not compared (the step runs with
  the opt-in correction `bgc_inactive_diagnostics`, as in
  `../mpas_seaice_bgc_nonreactive_step`).
- Blocks: the remap oracle's planar blocks
  (`woof.verify.mpas_seaice_remap_oracle.case_mesh`, owned radius 2: a
  hexagonal one, 58 cells with 17 owned, and a quadrilateral one, 94 cells
  with 23 owned, each with its halo layers), whose geometry the remap's init
  derives. The time-step oracle's dynamics state, the column step's state
  and the vertical tracers' state are drawn on top, as for the torus cases.
  Without halo exchanges the separated `*Snow` and `*Ice` fields of the halo
  cells start as the tracer's own layers, as a run's separate and halo
  exchange leave them.
- Cases (`BGC_REMAP_STEP_CASES`):
  - `seaice_remap_nonreactive_bl99_dedd_two_subcycles_gregorian` (hexagonal
    block, the nonreactive tracer, Gregorian calendar);
  - `seaice_remap_zaero_nonreactive_types_bl99_dedd_two_subcycles_quad`
    (quadrilateral block, the z-aerosols after the nonreactive tracer, a
    transport type per band).
  Each subcycle runs the velocity solver, the remap (its list holds the
  separated `*Snow` and `*Ice` fields, children of `snowVolumeCategory` and
  `brineFraction`) and the column dynamics (the combine, then the ridging).
  The pre-dynamics separate once a step, so the second subcycle's remap moves
  the pre-dynamics `*Snow`/`*Ice` (v8.4.2's order; the opt-in correction
  `subcycle_snow_ice_tracers` is not held to the oracle). Neither case aborts.
- Stream: the column stream plus the remap's pools (`incremental_remap` and
  the per-tracer pools), the latter only for the remap's active tracers.
- `oracle-r8.npz`: per case, every output field whose words differ from the
  input's, without the remap's triangle values (scratch). The init's geometry
  is in it: the GPU run takes it as input and it is not graded.
  `column-logs.json`: the tracer object and the log lines. `inputs.sha256`:
  the input-stream digests.
- libm: the steps' delta-Eddington shortwave and BL99 call glibc's `exp`,
  `atan` and the rest, compared under the opt-in LGPL transcription
  (`WOOF_GLIBC239_LIBM64=1`).
