# MPAS-Ocean v8.4.2 split-explicit step oracle with dry edges

Written by `tools/mpas_ocean_oracle/build.sh` and `make_fixture.py --piece split_step_dry` on macOS (Darwin 25.5
arm64), 2026-12-21. Everything but the cases is the split-step oracle's (`../mpas_ocean_split_step/PROVENANCE.md`):
the same source pins, the same `run_split_step.F90`, gfortran 16.2 `-O0 -ffp-contract=off`, no FMA; libm is the
repository's glibc transcriptions (`expf`, `cosf`, `sinf`); these cases call no other libm function that differs.

## Cases (`woof/verify/mpas_ocean_split_step_oracle.py`, `DRY_CASES`)

| case | nCells | nVertLevels | what it covers |
|---|---|---|---|
| `split_dry_edges` | 40 | 8 | an eighth of the edges with both cells outside the mesh (`cellsOnEdge` = nCells+1 twice, `maxLevelEdgeTop` and `Bot` 0), the iteration defaults |
| `split_dry_edges_jm_rich` | 44 | 10 | the same, JM equation of state, Jacobian_from_TS pressure gradient, Richardson mixing, three outer iterations |

Dry columns (`maxLevelCell` 0) were tried first: v8.4.2 reads before the array there (SIGBUS at RKIND 8), so
they are not a reference. The words are all finite. Hex (`split_step_v842`) matches them word for word
(`tests/test_mpas_ocean_split_step_dry_parity.py`).

RKIND 8 was rebuilt on 2026-12-23 (pb) with `-fdefault-real-8 -fdefault-double-8`, `FFLAGS_PROMOTION` of the MPAS
Makefile's `PRECISION=double`; the first build left them out. The fills `-1e34` and `-9.e30` are default-real literals,
so they were binary32 words widened. 834 of 132,412 words changed: 694 fills, 0 sums over a fill, 140 words of the
normalised vorticities, which divide by a fill thickness, and no other. RKIND 4 is unchanged.
