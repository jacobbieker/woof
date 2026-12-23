# MPAS-Ocean v8.4.2 implicit vertical mixing oracle: tanh coefficients and debug tracers

Written by `tools/mpas_ocean_oracle/build.sh` and
`make_fixture.py --piece vmix_tanh` on pb (Linux 6.12 x86_64, glibc 2.44),
2026-12-11. The same build regenerates every other MPAS-Ocean fixture
word-identically.

- MPAS source: github.com/MPAS-Dev/MPAS-Model tag v8.4.2, commit
  `f34984b2c89353cf31c235b08d3b4acd96b37bb3`, byte-unmodified. build.sh checks
  `tools/mpas_ocean_oracle/SOURCES.sha256`.
- Build and driver are as for `mpas_ocean_vmix` (see that fixture's
  PROVENANCE.md): `run_vmix.F90`, with `mpas_ocn_vmix.F` and its coefficient
  modules, `mpas_ocn_vmix_coefs_tanh.F` among them, compiled verbatim.
- The tracers pool holds `activeTracers`, then, in the `_debug` cases,
  `debugTracers` (3 tracers). `ocn_vmix_implicit` mixes every associated
  group. Under `config_cvmix_kpp_nonlocal_with_implicit_mix`, the debug group
  takes its non-local term from `debugTracersSurfaceFlux`.
- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle` pixi
  environment), `-O0 -ffp-contract=off`, `-DSINGLE_PRECISION` for
  `oracle-r4.npz`, RKIND 8 for `oracle-r8.npz`. No object contains an FMA
  instruction. `tanh` is the host glibc 2.44's: CORE-MATH's correctly rounded
  `tanhf` at RKIND 4 and `tanh` at RKIND 8. The port uses the same
  functions (`sfire_libm.cuh`, `cr_tanh_flt64.cuh`). JM's `exp` is the host
  glibc's.

## Cases

| case | nCells | nVertLevels | what it covers |
|---|---|---|---|
| `tanh` | 40 | 20 | tanh viscosity and diffusivity (Registry profile) |
| `tanh_const_rich_budgets` | 44 | 24 | tanh on top of the constant and Richardson coefficients, the budget |
| `tanh_visc_only_narrow` | 36 | 16 | tanh viscosity alone, a narrow profile saturated down the column |
| `tanh_diff_only_redi_debug` | 36 | 12 | tanh diffusivity with Redi's `k33`; debug tracers |
| `const_debug` | 32 | 10 | debug tracers mixed beside the active tracers |
| `tanh_nonlocal_implicit_debug` | 32 | 10 | KPP's non-local term in the implicit solve, each group on its own surface flux |
| `tanh_debug_tracers_disabled` | 24 | 8 | `config_disable_tr_vmix`: neither group mixed |

## Grading

`tests/test_mpas_ocean_vmix_tanh_parity.py` runs
`woof.hex.mpas_ocean.vmix_v842`, and every word must be bit-identical.

RKIND 8 was rebuilt on 2026-12-23 (pb) with `-fdefault-real-8 -fdefault-double-8`, `FFLAGS_PROMOTION` of the MPAS
Makefile's `PRECISION=double`; the first build left them out. The fills `-1e34` and `-9.e30` are default-real literals,
so they were binary32 words widened. 5,929 of 107,240 words changed: 4,587 fills, 1,342 sums over a fill, 0 words of the
normalised vorticities, which divide by a fill thickness, and no other. RKIND 4 is unchanged.
