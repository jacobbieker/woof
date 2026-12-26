# MPAS-Seaice v8.4.2 mesh-init oracle (`seaice_init_mesh`)

Written by `tools/mpas_seaice_oracle/build.sh` and `make_mesh_init_fixture.py` on pb (Linux 6.12 x86_64,
glibc 2.44), 2026-12-17; the test `test_the_oracle_rebuilt_here_writes_the_fixture` rebuilds it.

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_seaice_oracle/SOURCES.sha256` (it pins `mpas_seaice_mesh.F` and `mpas_seaice_constants.F`).
- Cut verbatim out of `src/core_seaice/shared/mpas_seaice_mesh.F` (lines 53-615) into a module `seaice_mesh`
  (`mesh_init_cut_head.F90` is its USE list): `seaice_init_mesh`, `rescale_mesh`, `coriolis_parameter`,
  `init_boundary`, `interior_vertices`, `interior_cells`, `interior_edges`. Compiled verbatim: the
  seaice constants (`earthRadius`, `omega`) and the colpkg constants.
- Stand-ins: the ocean oracle's `stubs.F90` (pools, `blockID`, a no-op `mpas_dmpar_field_halo_exch`) and
  `conservation_standins.F90`'s stream manager (`begin_iteration`, `get_next_stream` returning `.false.`,
  `add_att` which stops: the oracle has no streams). No arithmetic in any of them.
- Compiler: gfortran (conda-forge gcc 16.2.0) `-O0 -ffp-contract=off` at RKIND 8. No FMA instruction in the
  objects. `sin` (`coriolis_parameter`) is the host glibc 2.44's; the port's words are the same under
  `WOOF_GLIBC239_LIBM64=1`, and within an ulp (the correctly rounded sin) without it.
- Driver: `run_mesh_init.F90`, one block (blockID 0), one call of `seaice_init_mesh`; it writes every real and
  integer field of the input and the mesh pool's `sphere_radius` after the call.
- Meshes: synthetic (random positions off the sphere, areas, connectivity with missing neighbours as 0 and
  `nCells + 1`, entries past `nEdgesOnCell`, halo elements); see `woof/verify/mpas_seaice_mesh_init_oracle.py`.
  `inputs.sha256` pins each case's input stream.

## Cases

| case | nCells / nEdges / nVertices (solve) | sphere_radius | covers |
|---|---|---|---|
| `unit_sphere_cold_start` | 60/150/100 (50/130/85) | 1 | the rescale, the Coriolis parameter, halo |
| `earth_radius_off_a_little` | 48/120/80 (all solve) | 6371220 | the rescale on a nearly-right radius |
| `earth_radius_cold_start` | 36/90/60 (30/80/50) | 6371229 | the rescale on `earthRadius` itself (still run) |
| `restart_on_earth_radius` | 40/100/66 (36/90/60) | 6371229 | a restart: nothing rescaled |
| `coriolis_off` | 30/75/50 (26/66/44) | 1 | `config_calculate_coriolis = .false.` (`fVertex` untouched) |
| `not_on_a_sphere` | 24/60/40 (all solve) | 1 | `on_a_sphere = .false.` (no rescale) |
