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

`log.ocean.0000.err` of every run carries only SMIOL's "1-d char variables
not yet implemented" for `forcingGroupNames` and `forcingGroupRestartTimes`
(restart-stream text fields, not in the init or output streams).
