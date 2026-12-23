# MPAS-Ocean v8.4.2 `mpas_initialize_deriv_two` oracle (spheres)

Written by `tools/mpas_ocean_oracle/build.sh` and `make_fixture.py --piece deriv_two` on pb (AMD Ryzen 9 5950X, Linux
x86_64, glibc 2.44), 2026-12-23. The same binaries on aero (Intel Core i7-10870H, glibc 2.44) write the same bytes.
The host must be glibc's: the oracle's glibc objects (`oracle_libm/glibc_host.cpp`) carry no `asin`/`asinf`, which the
sphere's fit calls. The words are the libm's as well as the build's:

- RKIND 4 needs a recent glibc, whose binary32 functions changed: 2.39 gives other words than 2.44. FMA does not matter.
- RKIND 8 needs an x86-64 CPU with FMA (both hosts have it): glibc picks its binary64 variants by CPU, and without FMA
  (`GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA`) 351 words differ. 2.39 and 2.44 give the same words.

- MPAS source: tag v8.4.2, commit `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified (`SOURCES.sha256`).
- `mpas_initialize_deriv_two` (`mpas_tracer_advection_helpers.F`), `mpas_poly_fit_2`, `mpas_sphere_angle`,
  `mpas_arc_length`, `mpas_arc_bisect` (`mpas_geometry_utils.F`) and `mpas_migs`, `mpas_elgs`
  (`mpas_matrix_operations.F`) are cut verbatim (awk ranges, `build.sh`, `deriv/`) into modules of their names.
- Compiler: gfortran 16.2.0 (conda-forge build 7) `-O0 -ffp-contract=off`; the cut routines add `-ffrontend-optimize`, and
  at RKIND 8 `-fdefault-real-8 -fdefault-double-8` (`FFLAGS_PROMOTION` of the MPAS Makefile's `PRECISION=double`).
  `-DSINGLE_PRECISION` for `oracle-r4.npz`, RKIND 8 for `oracle-r8.npz`. Driver: `run_deriv_two.F90` (stream:
  `oracle_stream.F90`).
- Meshes: `woof.hex.graded_mesh.graded_sphere_mesh(level=2)`, 162 cells, 480 edges, 320 vertices, cast to the precision.

| case | radius | zoom | owned cells | covers |
|---|---|---|---|---|
| `unit_sphere` | 1 | 1 | 162 | every cell fitted, both sides of every edge |
| `earth_zoom3` | 6371229 | 3 | 162 | a variable-resolution mesh at the Earth's radius |
| `earth_halo_cut` | 6371229 | 2 | 120 | cells whose neighbours reach the halo are skipped (their `derivTwo` stays 0) |

Hex's sphere fit (`mesh_init_v842.initialize_deriv_two`) matches word for word
(`tests/test_mpas_ocean_deriv_two_parity.py`).

The first fixture (aero, 2026-12-21) was built without those three flags, and its `derivTwo` was wrong by rounding
(up to 3e-6 of the largest word at RKIND 4, 5e-15 at RKIND 8): at `-O0` the `MATMUL`s of `mpas_poly_fit_2` were calls to libgfortran,
which picks its variant by the CPU at run time, so another machine wrote other words; and at RKIND 8
`pii = 2.*asin(1.0)` was binary32 pi. The inputs are unchanged.
