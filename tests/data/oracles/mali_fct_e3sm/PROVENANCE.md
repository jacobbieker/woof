# E3SM MALI flux-corrected transport oracle

Written by `tools/mali_oracle/build_e3sm.sh` (`run_e3sm_fct_r4`, `_r8`) and `make_e3sm_fixture.py`, 2026-12-28, in
an Ubuntu 24.04 container on x86_64 (GNU Fortran 13.3.0, glibc 2.39).

- Source: E3SM `f5749c3cb458d5501309bf31148ff08ce2136696`, `components/mpas-albany-landice` and
  `components/mpas-framework`, byte-unmodified (`tools/mali_oracle/SOURCES-E3SM.sha256`; BSD 3-Clause).
- Flags: `-O0 -ffp-contract=off`, with `-DSINGLE_PRECISION` at RKIND 4 and MPAS's `-fdefault-real-8
  -fdefault-double-8` at RKIND 8; `mpas_geometry_utils.F` adds `-ffrontend-optimize` (MATMUL inlined). E3SM builds RKIND 8 only; its shared
  constants (`share/util`) are compiled in binary32 for RKIND 4.
- Driver: `run_e3sm_fct.F90` calls `li_tracer_advection_fct_init`, `li_tracer_advection_fct_shared_init` and the
  transport choice of `mpas_li_advection.F` (lines 480-541, included verbatim).

| case | mesh (12 x 12 cells, 4 layers) | thickness | tracers | order |
|---|---|---|---|---|
| `fct_fct` | uniform | fct | fct | 3 |
| `fct_fct_varres` | variable resolution | fct | fct | 3 |
| `fct_fct_hole` | variable resolution, nine cells removed | fct | fct | 3 |
| `fct_none` | variable resolution | fct | none | 3 |
| `fo_fct` | variable resolution | fo | fct | 3 |
| `order_2`, `order_4` | variable resolution | fct | fct | 2, 4 |

Fields, `<case>/<field>`: `errors` (all 0), `nAdvCellsForEdge`, `advCellsForEdge`, `advCoefs`, `advCoefs3rd`,
`advMaskHighOrder`, `advMask2ndOrder` (one layer; all are the same), `layerThickness` and `tracer` after the step.
`inputs.sha256` is the digest of each case's input stream (`woof.verify.mali_fct_oracle.input_bytes`).

At RKIND 8 the stencil's weights call glibc's binary64 `sin` and `cos`: they are compared with
`WOOF_GLIBC239_LIBM64=1`, and taken from here without it. Graded by `tests/test_mali_e3sm_parity.py` and
`woof hex ice verify`; every word must be bit-identical.
