# OpenIFS single-column model oracle

The reference for WOOF's IFS column-physics lanes (in order: GWD, SPP, ecRad, EDMF, HTESSEL/ECLand,
CLOUDSC, convection; ecWAM separately). It is the OpenIFS CY48R1.1 single-column model (SCM),
`MASTER_scm.DP`, built from [ecmwf-ifs/openifs](https://github.com/ecmwf-ifs/openifs) at tag
`openifs-48r1.1_20261116` (commit `91bac08f`, Apache-2.0; `licenses/LICENSE-OpenIFS-Apache-2.0.txt`,
`licenses/NOTICE-ECMWF-OpenIFS.txt`). No OpenIFS source is in this tree, and the Meteo-France-owned
DDH and FULLPOS parts are not used.

## Recipe

```
w=~/woof-work/openifs-scm                       # any work dir outside the repo
systemd-run --user --scope -p MemoryMax=16G tools/openifs_scm_oracle/build.sh $w
tools/openifs_scm_oracle/run_cases.sh $w        # BOMEX and TWPICE, 6 h each, about 10 s
$w/env/.pixi/envs/default/bin/python -I tools/openifs_scm_oracle/generate.py $w
```

- `build.sh` makes a pixi env from `pixi.toml`/`pixi.lock` (conda-forge gfortran/gcc 13.4,
  OpenMPI 5, boost 1.84, netCDF-Fortran 4.6.1, cmake 3.31; no system packages), clones the tag,
  checks the commit, and builds the bundle (`openifs-bundle build --without-single-precision
  --init-snan --openifs-only --with-scmec --without-ifs-test`). It takes about an hour on 6
  threads; the build tree is 1.1 GB and the env 1.8 GB.
- Its one source change: the SCM's netCDF writer writes binary64 instead of rounding every value
  to binary32 (`sud1c_nc.F90`, `sup1c_nc.F90`, `varwrite1c_nc.F90`; 4 lines, checked by the
  script). Physics is untouched.
- Compiler words: build type Bit (`-O2`, x86-64 baseline so no FMA contraction, `-finit-real=snan`),
  glibc libm, OpenMP 1 thread. Two runs of the same build are bit-identical.
- `run_cases.sh` fetches ECMWF's 48r1 SCM test-case package
  (`scm_openifs_48r1.tar.gz`, sha256 `e87502d6...ebd`, not redistributed) and runs the package's
  own namelists unchanged at the 450 s step for 6 h. (The `ecmwf-ifs/scm-data` repository is the
  tool that makes SCM inputs from IFS analyses, not the cases.)
- Workarounds the build needs (in the script): `CMAKE_SKIP_INSTALL_RULES=ON` (atlas 0.44's
  bundled hic/pluto export sets do not generate under the bundle's ecbuild 3.7.2; nothing is
  installed), `ENABLE_JPG=OFF` (eccodes' JPEG packing, unused), ncurses for eckit's command
  library.

## Fixtures

`tests/data/openifs_scm_oracle/{bomex,twpice}.npz` and `manifest.json` (about 200 KB). Per case,
binary64 arrays `(record, level)` at SCM records 0, 1 and 48 (450 s, 900 s and 6 h; record k holds
k + 1 physics calls):

- the column state (`progvar.nc`): pressure, height, T, q, u, v, liquid, ice, cloud fraction;
- IFS's own per-process budgets (`diagvar2.nc`, LBUD23, `callpar.F90`): the time integral of each
  process's tendency for forcing, radiation, vertical diffusion, gravity-wave drag, convection and
  cloud, with the convective and large-scale precipitation fluxes;
- the instantaneous total physics tendencies, half-level radiative, turbulent, convective and GWD
  fluxes, and surface values (`diagvar.nc`).

The manifest names every array's source variable, units and process, and records each `.npz`'s
sha256; `generate.py` writes the `.npz` byte-reproducibly, so a rebuild reproduces the sha256.
`tests/test_openifs_scm_oracle_fixtures.py` checks the sha256, the shapes and that the budgets
are live. Levels run top to bottom (IFS ordering). A one-step process tendency is
`(budget[1] - budget[0]) / 450`.

Each port lane adds its own small driver here when it needs words below the SCM's output (for
example the GWD lane's per-scheme inputs), keeping this build and the same case package.
