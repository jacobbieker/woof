# MPAS-Ocean v8.4.2 forward mode with config_hmix_scaleWithMesh oracle

Written by `tools/mpas_ocean_oracle/build.sh` and
`make_fixture.py --piece forward_mesh_scaling` on pb (Linux 6.12 x86_64,
glibc 2.44), 2026-12-13.

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_ocean_oracle/SOURCES.sha256`.
- The binary is the forward oracle's (`run_forward.F90`; see
  `tests/data/oracles/mpas_ocean_forward/PROVENANCE.md`). With
  `config_hmix_scaleWithMesh` on, its cold start takes the maximum of
  `meshDensity` when `config_maxMeshDensity` is negative
  (`mpas_ocn_forward_mode.F:296-308`, transcribed) and calls
  `ocn_init_routines_compute_mesh_scaling` (`mpas_ocn_init_routines.F`, cut
  verbatim into `ocn_init_routines_cut.F` by build.sh), which sets
  `meshScalingDel2`, `meshScalingDel4` and `meshScaling` in place of the
  input's. Every other forward fixture regenerates word for word with this
  binary (the option is off in all of them).
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle` pixi
  environment), `-O0 -ffp-contract=off`, `-DSINGLE_PRECISION` for
  `oracle-r4.npz`, RKIND 8 for `oracle-r8.npz`.

## Cases

The forward oracle's culled hexagonal tori, single blocks, with a
`meshDensity` of 0.2 to 3 drawn from the case's seed + 11 (one cell at 3, the
missing cell 0):

| case | torus | nVertLevels | steps | what it covers |
|---|---|---|---|---|
| `scaled_split_computed_density` | 7 x 6 | 8 | 3 | 'split_explicit', the maximum density computed; del2 momentum and tracer mixing |
| `scaled_rk4_given_density` | 6 x 6 | 7 | 2 | 'RK4', `config_maxMeshDensity` 2 (below the mesh's: scalings above one) |
| `scaled_unsplit_leith` | 6 x 5 | 6 | 2 | 'unsplit_explicit', Leith's viscosity scaled, del2 momentum off |

Del4 mixing is not exercised: the forward stream carries no del4 scratch.
`meshScalingDel4` is still set and compared.

## Grading

`tests/test_mpas_ocean_forward_mesh_scaling_parity.py` and `woof hex ocean
verify` run `woof.hex.mpas_ocean.forward_v842`, and every word must be
bit-identical.

RKIND 8 was rebuilt on 2026-12-23 (pb) with `-fdefault-real-8 -fdefault-double-8`, `FFLAGS_PROMOTION` of the MPAS
Makefile's `PRECISION=double`; the first build left them out. The fills `-1e34` and `-9.e30` are default-real literals,
so they were binary32 words widened. 2,493 of 130,425 words changed: 980 fills, 221 sums over a fill, 1,292 words of the
normalised vorticities, which divide by a fill thickness, and no other. RKIND 4 is unchanged.
