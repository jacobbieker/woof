# MPAS-Seaice v8.4.2 column-package oracle: the vertical biochemistry through the ITD thermodynamics and the ridging

Written by `tools/mpas_seaice_oracle/build.sh` and
`make_column_fixture.py --cases algae_carry` on pb (Linux 6.12 x86_64,
glibc 2.44), 2026-11-22.

- MPAS source: MPAS-Model v8.4.2 (`f34984b2`), every file checked against
  `tools/mpas_seaice_oracle/SOURCES.sha256`, compiled verbatim as in
  `../mpas_seaice_bgc_brine/PROVENANCE.md` (gfortran 16.2.0, `-O0
  -ffp-contract=off`, RKIND 8). Same build as `../mpas_seaice_bgc_algae`.
- Configuration: `config_use_column_biogeochemistry`, `config_use_brine`,
  `config_use_vertical_tracers`, `config_use_vertical_biochemistry` and
  `config_use_nitrate`, with and without `config_use_ammonium` and
  `config_use_silicate`, the z-aerosols and the nonreactive tracer. One
  case carries nitrate, ammonium and silicate with the nonreactive tracer
  and no vertical biochemistry. Every other biogeochemistry flag is off.
  `nAlgae` is 3 and `nBioLayers` 7.
- Driver: `run_column.F90`, stages `itd_thermodynamics`
  (`column_itd_thermodynamics`) and `ridging` (`column_ridging`). These run
  the vertical tracers' branches over every tracer, each at its own
  `bio_index`, `bio_index_o`, `zbgc_init_frac` and `oceanBioFluxes` entry:
  - `add_new_ice_bgc`;
  - `adjust_tracer_profile` with `regrid_stationary`;
  - `lateral_melt`'s snow and `lateral_melt_bgc`;
  - `zap_small_bgc` and `zap_snow`.
  Neither stage has a branch of its own for the algae or the nutrients.
- Cases: `BGC_ALGAE_CARRY_CASES`.
  - Five ITD cases:
    - the algae and nitrate, mushy with level ponds;
    - with ammonium and silicate, BL99 and the ocean flux update;
    - with a transport type per band, BL99, the delta-function conversion,
      four layers and four categories;
    - everything (ten tracers) with transport types and frazil fractions on
      three layers;
    - the nutrients and the nonreactive tracer without the algae.
  - Two ridging cases:
    - the algae and nitrate, mushy with level ponds;
    - everything, BL99, Thorndike and Hibler, two subcycles.
  - `_nonreactive_carry_state` draws the nonreactive tracer's, the
    z-aerosols' and then (`_algae_layers`) the algae's and nutrients' layers.
- `oracle-r8.npz`: per case, every output field whose words differ from the
  input's. `column-logs.json`: the tracer object and the log lines.
  `inputs.sha256`: the input-stream digests.
- libm: none of these cases needs an opt-in.
