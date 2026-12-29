# MPAS-Ocean v8.4.2 native climate analysis-member fixture

Written by MPAS-Model v8.4.2's own `ocean_model`, the same native builds as the stream fixture
(`../mpas_ocean_native/PROVENANCE.md`), run by `tools/mpas_ocean_native/make_climate_fixture.py` on pb (Linux 6.12
x86_64, glibc 2.44), 2026-12-28. `inputs.sha256` pins every file. Output files are re-stored as netCDF-4 with zlib
(the same words); the init files are CDF-5, as the native build reads them.

`init/basin/<r4|r8>/init.nc`: v8.4.2's init mode (`baroclinic_channel`, `42layerWOCE` scaled to 4000 m, bottom
temperature 2 C) on the stream fixture's variable-resolution planar mesh (82 cells of 5 to 7 sides), then
`basin_init` of the script: columns of 15 to 42 levels (`bottomDepth` with them), a sheared `normalVelocity` on the
wet edges, a salinity gradient, `latCell` and `lonCell` (`on_a_sphere = NO` stays).

Each `<group>/<case>/<r4|r8>/` keeps the namelist, the streams file and the member's output. Three 5-minute steps
unless said.

## Groups

`high_frequency`: `highFrequencyOutput` (its var_struct, 82 fields, and `xtime`).

| case | mesh | settings | records |
|---|---|---|---|
| `basin` | basin | computed and written on startup and every step; standard GM, 600 m2/s | 4 |
| `varres` | varres (1000 m deep) | computed on startup and every 10 minutes, not written on startup | 3 |
| `channel_rk4` | channel | RK4, two 10 s steps (barotropic and baroclinic parts 0) | 3 |

The words carry v8.4.2's faults: `basin` the 100 to 250 m average's first weight, `varres` level 1 for the 2000 m the
grid does not reach, both `divergenceTransportVelAt250m` = 0, and
`basin`'s startup record -1e34 at 250 m on three edges below the sea floor (a NaN cell mean at RKIND 4). Graded in exact mode; the corrections are tested against
these cases. No case reaches a first level deeper than 250 m (v8.4.2 reads outside its arrays there).
