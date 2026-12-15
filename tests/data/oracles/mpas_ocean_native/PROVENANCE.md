# MPAS-Ocean v8.4.2 native stream fixture

Written by MPAS-Model v8.4.2's own `ocean_model` (init and forward modes,
MPAS's stream layer: SMIOL over PnetCDF), built by
`tools/mpas_ocean_native/build.sh` and run by
`tools/mpas_ocean_native/make_fixture.py` on pb (Linux 6.12 x86_64, glibc
2.44), 2026-12-13.

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`; `src/core_ocean/Registry.xml`
  checked by sha256 in build.sh. CVMix v0.84-beta and Ocean-BGC 9c31e70
  fetched as core_ocean's `get_cvmix.sh` and `get_BGC.sh` do. build.sh's
  edits (none in code these cases run):
  - the Makefile's gfortran optimisation flags (below);
  - the fetched CVMix and BGC `makedep.py` build scripts made to run under
    Python 3 (`print` statements);
  - RKIND 4 only, which v8.4.2 does not compile as released: CVMix's
    `cvmix_r8` and BGC's `BGC_r8`, `DMS_r8` and `MACROS_r8` kinds bound to
    RKIND 4, and `analysis_members/mpas_ocn_okubo_weiss.F`'s `c_double`
    interfaces made `c_float` (no case here runs CVMix, BGC or the analysis
    members).
- Compiler: GNU Fortran (conda-forge gcc 16.2.0) 16.2.0, `-O0
  -ffp-contract=off -ffrontend-optimize` (MATMUL inlined: libgfortran's
  run-time AVX2/FMA variant would make `mpas_poly_fit_2`'s words depend on
  the host), `PRECISION=double` (RKIND 8, `-fdefault-real-8
  -fdefault-double-8`) and `PRECISION=single` (RKIND 4,
  `-fno-range-check`). OpenMPI 5.0.11, PnetCDF 1.14.1. libm: host glibc
  2.44.
- Meshes: mpas_tools 2.2.2 (`make_planar_hex_mesh`, `build_planar_mesh`,
  `cull`, `convert`), JIGSAW 0.9.14 / jigsawpy 0.3.3.
- Init: `namelist.ocean.init` as the build writes it with
  `config_init_configuration = 'baroclinic_channel'` and
  `config_baroclinic_channel_vert_levels = 10`; `streams.ocean.init`.
- Forward: `namelist.ocean.forward` with `config_run_duration = '00:15:00'`
  (dt 5 minutes, split-explicit, the Registry defaults otherwise); the
  output stream (mesh, state, diagnostics, tracers) on startup and every 5
  minutes: 4 records.

Each `<case>/<r4|r8>/` holds `init.nc` byte for byte as the init mode wrote
it (`ocean.nc`; its `file_id` and `parent_id` attributes are random per run,
every word is reproducible), the forward `namelist.ocean` and
`streams.ocean`, and `output.nc`, the forward output re-stored as netCDF-4
with zlib (every word as written). `inputs.sha256` pins every file.

## Cases

| case | mesh | nCells | sides | periodic |
|---|---|---|---|---|
| `channel` | `planar_hex` 6 x 12, 10 km | 72 | 6 | x |
| `varres` | JIGSAW 80 x 140 km box, 8 km in the middle band to 16 km at the walls | 82 | 5, 6, 7 | no |

`log.ocean.0000.err` of every run carries only SMIOL's "1-d char variables
not yet implemented" for `forcingGroupNames` and `forcingGroupRestartTimes`
(restart-stream text fields, not in the init or output streams).
