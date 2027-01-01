# IFS vertical-diffusion oracle

The reference for WOOF's port of the IFS CY48R1.1 turbulent diffusion: `VDFMAIN` (arpifs/phys_ec) and its
call tree, the EDMF scheme (eddy diffusivity from `VDFEXCU`, the updraft mass flux from `VDFHGHTN`, the
implicit solvers `VDFDIFM`/`VDFDIFH`, turbulent orographic form drag `VDFTOFDC`, `VDFINCR`).

VDFMAIN needs the whole IFS model setup, so instead of a standalone driver the oracle records it where it
runs: in the OpenIFS single-column model of `tools/openifs_scm_oracle` (Apache-2.0,
`licenses/LICENSE-OpenIFS-Apache-2.0.txt`).

- `instrument.py` writes a copy of the cached tree's `vdfmain.F90` with recording calls (`vdfdump.F90`) at
  entry, after each section and at exit. The calls only read variables.
- `build.sh` compiles that copy with exactly the flags CMake gave `libarpifs.DP`'s own `vdfmain.F90.o` into
  `libvdfdump.so`.
- `run_cases.sh` preloads the library into `MASTER_scm.DP`, so VDFOUTER's calls reach the copy. It checks
  that the SCM output files are byte-identical with the copy recording, with it silent and without it.

No OpenIFS source is kept in WOOF; the copy is made at build time.

```
tools/ifs_vdf_oracle/build.sh <scm-work>        # the work dir of tools/openifs_scm_oracle
tools/ifs_vdf_oracle/run_cases.sh <scm-work>
<scm-work>/env/.pixi/envs/default/bin/python -I tools/ifs_vdf_oracle/generate.py <scm-work>
```

## Cases

Every case uses the IFS flux boundary condition (`NAM1C LSFCFLX = T`, the SCM's own path: sensible and
latent heat fluxes prescribed, momentum from the IFS surface layer). This is the path WOOF couples to, with
its own surface schemes' fluxes.

- The package's BOMEX, TWPICE and DYCOMS, the first 6 h at 450 s on L137. TWPICE's file has zero fluxes,
  so its copy gets -20/-120 W m-2.
- Columns `cases.py` constructs from BOMEX's file layout (geostrophic wind, no large-scale advection):
  - STABLE, GABLS1-like, L91.
  - DRYCBL, dry convective over land with 50 m subgrid orography, L91.
  - MOISTCBL, cumulus-topped over land, L137.
  - WINDY, near neutral at 20 m/s over the sea, L91.
  - NIGHT, stable over land with 200 m orography, L137.

## Fixtures

`tests/data/ifs_vdf_oracle/{L91,L137}.npz`, about 1 MB, with `manifest.json` giving the key scheme and the
sha256 of each file. Per case the fixtures keep the first call of each boundary-layer type the case reaches
and its last call: 20 columns covering all four `KPBLTYPE`s, the updraft, TOFD and subgrid-orography
coefficients.

Keys are `<stage>.<Fortran name>`:

- `in` and `out`: VDFMAIN's arguments at entry and exit.
- `sfc`: SURFEXCDRIVER's outputs, the surface seam a port receives from its host's surface scheme.
- The section stages between them.

VDFMAIN leaves some fields unset: the lowest level of `ZCFH` (snan) and of `PKM` (the caller's memory,
recorded as NaN so the files are byte-reproducible), and TKE (not kept). Two full runs give the same files.

## Compiler

The copy uses the library's own Bit flags (`-O2`, x86-64 baseline, `-finit-real=snan`, FP traps,
`-fconvert=big-endian`). The record file is opened `CONVERT='NATIVE'`.
