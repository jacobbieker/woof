# MPAS-Ocean v8.4.2 native standard-case fixture (plan C6)

Written by MPAS-Model v8.4.2's own `ocean_model` (init and forward modes,
MPAS's stream layer: SMIOL over PnetCDF), the double build of
`tools/mpas_ocean_native/build.sh` (the same build, compiler, flags and
libraries as `../mpas_ocean_native/PROVENANCE.md`: gfortran 16.2.0 `-O0
-ffp-contract=off -ffrontend-optimize`, `PRECISION=double`, RKIND 8 with
`-fdefault-real-8 -fdefault-double-8`), run by
`tools/mpas_ocean_native/make_cases_fixture.py` on pb (Linux 6.12 x86_64,
glibc 2.44), 2026-12-14. Meshes: mpas_tools 2.2.2 (`make_planar_hex_mesh`,
`convert`, `MpasCellCuller.x`).

For each case, as v8.4.2's `testing_and_setup/compass/ocean/<case>/<res>/default`
does (internal_waves: `ten-day`): a doubly periodic planar hexagonal mesh of
the compass mesh database file's size, converted; the init mode with
`config_vert_levels = 1` writing the cull mask; `MpasCellCuller.x`; the
init mode on the culled mesh with the case's levels and compass's
`init_step2` options (`init.nc`, byte for byte; its `file_id` and
`parent_id` attributes are random per run, every word is reproducible);
the forward mode with `namelist.ocean.forward` and compass's forward options
for 100 steps, no output on startup, the output stream (`xtime`, `ssh`,
`normalVelocity`, `layerThickness`, the tracers, `density`,
`vertVelocityTop`, `kineticEnergyCell`) every 10 steps; `output.nc` keeps
the records at steps 10 and 100, re-stored as netCDF-4 with zlib (every
word as written).

For `lock_exchange`, `baroclinic_channel` and `sea_mount` the forward mode
also runs long (18 h, 15 days and 30 days), the output on startup and every
30 minutes, day and day: `long.nc` keeps its last record (as above) and
`long.json` the metrics of `woof.verify.mpas_ocean_cases.case_metrics` on
all its records. `inputs.sha256` pins every file.

## Cases

| case | mesh (compass database) | dx | nCells | levels | dt | forward options (compass) |
|---|---|---|---|---|---|---|
| `baroclinic_channel` | `planar_hex` 16 x 50 (160 x 500 km) | 10 km | 768 | 20 | 5 min | split-explicit, del2 10, convective 1, bottom drag 1e-2, const visc 1e-4 |
| `lock_exchange` | 4 x 128 (2 x 64 km) | 0.5 km | 504 | 20 | 2 min | const visc, no bottom drag, del2 10 |
| `overflow` | 4 x 24 (40 x 240 km) | 10 km | 88 | 100 | 3 min | const visc, bottom drag 1e-2, del2 1e3; `config_overflow_use_distances` |
| `internal_waves` | 4 x 50 (20 x 250 km) | 5 km | 192 | 20 | 5 min | as the channel |
| `sea_mount` | 48 x 48 (320 x 320 km) | 6.7 km | 2116 | 10 (sigma) | 3 min | del2 50, bottom drag 1e-2, `jm` EOS, `Jacobian_from_TS`; `config_sea_mount_radius = 0` |

## soma and ziso (plan C6b), 2026-12-15

Compass's `soma/32km/default` and `ziso/20km/default` at v8.4.2
(`soma_run.xml`, `ziso_run.xml`; ziso's `config_n_btr_subcycles = 28` is
not a v8.4.2 option and is left out), on the compass mesh database's own
meshes, downloaded from
`web.lcrc.anl.gov/public/e3sm/mpas_standalonedata/mpas-ocean/mesh_database`
and pinned by `make_cases_fixture.DATABASE_SHA256`:

| file | sha256 |
|---|---|
| `SOMA_32km_grid.161202.nc` | `942b292260f8bee05a37dec616b4c5a7c78535674995339dace17b8cf0bef734` |
| `doubly_periodic_20km_1000x2000km_planar.151117.nc` | `8575f672aca9252c8fdc2f7e6fe4c0fa8e80f53dbadbd105a1b5b0e5b7364aae` |

As above, except: the init mode's first pass marks land with the case's
own 100-level grid (compass's init_step1 on these meshes); the second
pass also writes `forcing.nc` (the `forcing_data_init` stream: the wind
stress, and ziso's restoring piston velocity, values and rates), which
the forward mode reads through its `forcing_data` stream (compass's
`forcing_data.xml` members). `init.nc` and `forcing.nc` are re-stored
losslessly (netCDF-4, zlib; 68 and 45 MB as written). The output
records are not kept: `words.json` holds the SHA-256 digests of their
words (little-endian bit patterns), each field whole and level by level,
for the 10th and 100th steps (`output`) and the long run's last record
(`long`); `long.json` the metrics on every long record.

| case | mesh | nCells | levels | dt | long run | forward options (compass) |
|---|---|---|---|---|---|---|
| `soma` | spherical 32 km | 8521 | 100 (`100layerACMEv1`) | 10 min | 10 days, daily | bulk wind stress, del4 2e11, KPP + background + convection, Richardson visc/diff, JM EOS, bottom drag 1e-3 |
| `ziso` | doubly periodic 20 km, 1000 x 2000 km | 5600 | 100 (`100layerACMEv1`), sloping shelf | 30 s | 12 h, hourly | bulk wind stress, del4 5e10, KPP + background + convection, surface and interior restoring, bottom drag 3e-3 |

`log.ocean.0000.err` of every run carries only SMIOL's "1-d char variables
not yet implemented" for `forcingGroupNames` and `forcingGroupRestartTimes`
(restart-stream text fields, not in the init or output streams).

## ISOMIP+ Ocean0 (C6c part 2): not in this fixture

`tests/test_mpas_ocean_isomip_ocean0.py` compares against a native v8.4.2
run that is NOT committed: the ISOMIP+ input geometry
`Ocean1_input_geom_v1.01.nc` (Cornford, S. L. and Asay-Davis, X. S.,
2016: ISOMIP+/MISMIP+ input geometry, GFZ Data Services,
doi:10.5880/PIK.2016.002; the experiments: Asay-Davis et al. 2016, GMD 9,
2471-2497) is licensed CC BY-SA 4.0, so neither it nor anything derived
from it (the processed geometry, the init, forcing and output files) is
in the repository or the wheels. The test downloads it, and compass's
5 km base mesh, from the E3SM standalone data server
(`web.lcrc.anl.gov/public/e3sm/mpas_standalonedata/mpas-ocean/`
`initial_condition_database` and `mesh_database`) into
`~/.cache/woof/isomip_plus` (`WOOF_ISOMIP_PLUS_CACHE`), pinned by
`make_isomip_ocean0.SHA256`:

| file | sha256 |
|---|---|
| `Ocean1_input_geom_v1.01.nc` | `765735a954e8b89e8845a2a11fc205e67514def3ab9f6319ab5be79a20e12be9` |
| `doubly_periodic_5km_100x20km_planar.160926.nc` | `30b97a7a68a17d5ac39f21d0726a661a8b6efe2dfcb87f5e5897fe2a89bb716b` |

and runs `tools/mpas_ocean_native/make_isomip_ocean0.py` with the native
double build (`WOOF_MPAS_OCEAN_NATIVE`; pixi environments
`WOOF_MPAS_OCEAN_NATIVE_ENV`) into `ocean0-v842/` there: compass's legacy
`ocean/isomip_plus/5km/Ocean0` steps (processInputGeometry with sigma 5
and a 100 m minimum ice thickness, written as 64-bit-offset netCDF-3 for
the build's PnetCDF where compass writes netCDF-4; init_step1 with the
cull mask, MpasCellCuller, init_step2; ten one-hour `pressure_only`
adjustment runs with iterate_init.py's land-ice pressure update; the
forward run, 100 steps of 5 min, the output every 10). The run took about
five minutes on pb (2026-12-15). Without a cached run or a native build the
test skips.
