# MPAS-Ocean v8.4.2 diagnostics oracle with the land-ice fluxes on

Written by `tools/mpas_ocean_oracle/build.sh` and
`make_fixture.py --piece land_ice_diagnostics` on pb (Linux 6.12 x86_64,
glibc 2.44), 2026-11-20; the two HollandJenkins cases and the mesh's `fCell`
added 2026-12-11 (every earlier case regenerates byte for byte).

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_ocean_oracle/SOURCES.sha256`.
- The diagnostics oracle's binary (`run_diagnostics.F90`): `ocn_diagnostic_solve`
  and `ocn_compute_land_ice_flux_input_fields` cut verbatim out of
  `mpas_ocn_diagnostics.F`, with the real equation of state. The field table
  is `woof.verify.mpas_ocean_diagnostics_oracle`'s plus the land-ice flux
  package's diagnostics, `cellsOnCell`, `cellMask` and the boundary layer's two
  scratch fields (`woof.verify.mpas_ocean_land_ice_diagnostics_oracle`).
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0, `-O0
  -ffp-contract=off`, `-DSINGLE_PRECISION` for `oracle-r4.npz`, RKIND 8 for
  `oracle-r8.npz`; no FMA instruction in any object. libm: the host glibc 2.44.

## Cases

| case | nCells | nVertLevels | what it covers |
|---|---|---|---|
| `standalone_jenkins_neighbours` | 48 | 12 | Jenkins, the boundary layer weighted with its neighbours (0.5; masked and missing neighbours), nested halos |
| `standalone_isomip_thick_layer` | 40 | 10 | ISOMIP (transfer velocities left alone), 'jm', a 150 m boundary layer, attenuation 25, swapped indices |
| `coupled_jenkins_ke_vertex_apvm` | 52 | 14 | 'coupled', the vertex kinetic energy and APVM, neighbour weight 1.25, frazil's surface pressure, nested halos |
| `standalone_hollandjenkins_neighbours` | 44 | 10 | HollandJenkins's transfer velocities (the Coriolis parameter north, south, zero and -0.0), neighbour weight 0.75, nested halos |
| `coupled_hollandjenkins_swapped` | 40 | 12 | 'coupled', HollandJenkins, swapped indices |

HollandJenkins's turbulent term calls `log` (`logf` at RKIND 4); gfortran
folds `12.5*Pr**(2/3)` at compile time (MPFR), so no `pow` is called (the
objects' symbols list `logf`/`log` only). The port uses the MIT-licensed
transcriptions of glibc's `logf`/`log` and the folded words, which
`tests/test_mpas_ocean_land_ice_parity.py` checks. v8.4.2 writes the transfer
velocity `1/(Gamma_turb + Gamma_mole)`, without Holland and Jenkins (1999)
eq. 14's `u*` numerator; the fixture keeps it (`woof_land_ice_hj_transfer_velocity`).

The kinetic energy the loops do not reach is drawn non-negative (it feeds
the top drag's square root).

## Grading

`tests/test_mpas_ocean_land_ice_parity.py` runs
`woof.hex.mpas_ocean.diagnostics_v842`, and every word must be bit-identical.

RKIND 8 was rebuilt on 2026-12-23 (pb) with `-fdefault-real-8 -fdefault-double-8`, `FFLAGS_PROMOTION` of the MPAS
Makefile's `PRECISION=double`; the first build left them out. The fills `-1e34` and `-9.e30` are default-real literals,
so they were binary32 words widened. 752 of 208,059 words changed: 232 fills, 0 sums over a fill, 520 words of the
normalised vorticities, which divide by a fill thickness, and no other. RKIND 4 is unchanged.
