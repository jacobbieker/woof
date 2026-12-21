# MPAS-Ocean v8.4.2 `mpas_initialize_deriv_two` oracle (spheres)

Written by `tools/mpas_ocean_oracle/build.sh` and `make_fixture.py --piece deriv_two` on aero (Linux x86_64,
glibc 2.44), 2026-12-21: the Mac's libm is not glibc and the oracle's glibc objects (`oracle_libm/glibc_host.cpp`) carry no `asin`/`asinf`, which the sphere's
fit calls, so the words must come from a glibc host.

- MPAS source: tag v8.4.2, commit `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified (`SOURCES.sha256`).
- `mpas_initialize_deriv_two` (`mpas_tracer_advection_helpers.F`), `mpas_poly_fit_2`, `mpas_sphere_angle`,
  `mpas_arc_length`, `mpas_arc_bisect` (`mpas_geometry_utils.F`) and `mpas_migs`, `mpas_elgs`
  (`mpas_matrix_operations.F`) are cut verbatim (awk ranges, `build.sh`, `deriv/`) into modules of their names.
- Compiler: gfortran 16.2 (conda-forge) `-O0 -ffp-contract=off`, `-DSINGLE_PRECISION` for `oracle-r4.npz`, RKIND 8
  for `oracle-r8.npz`. Driver: `run_deriv_two.F90` (stream: `oracle_stream.F90`).
- Meshes: `woof.hex.graded_mesh.graded_sphere_mesh(level=2)`, 162 cells, 480 edges, 320 vertices, cast to the precision.

| case | radius | zoom | owned cells | covers |
|---|---|---|---|---|
| `unit_sphere` | 1 | 1 | 162 | every cell fitted, both sides of every edge |
| `earth_zoom3` | 6371229 | 3 | 162 | a variable-resolution mesh at the Earth's radius |
| `earth_halo_cut` | 6371229 | 2 | 120 | cells whose neighbours reach the halo are skipped (their `derivTwo` stays 0) |

Hex's sphere fit (`mesh_init_v842.initialize_deriv_two`) agrees to rounding, not word for word (xfail in
`tests/test_mpas_ocean_deriv_two_parity.py`).
