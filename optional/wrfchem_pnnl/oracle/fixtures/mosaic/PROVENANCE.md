# mosaic oracle provenance

WRF v4.8.1. The MOSAIC files in `oracle/mosaic/SOURCES.sha256` (the data modules, `module_peg_util.F`,
`module_mosaic_movesect.F`, `module_mosaic_gly.F` and `module_mosaic_therm.F`) compile whole and unchanged,
sha256-checked. They are byte-identical in v4.7.1. The build reads WRF's code into its own build directory only.
What is committed here is the oracle's numeric output (float32 and int32 arrays) and no code.

Reference compiler: GNU Fortran (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0.

Reference libc: Ubuntu GLIBC 2.39-0ubuntu8.9 (docker image `noah-oracle:u2404`).

Flags: `-O0 -finit-local-zero -cpp -DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4 -DDWORDSIZE=8 -DLWORDSIZE=4 -DWRF_CHEM=1
-ffree-form -ffree-line-length-none -fallow-argument-mismatch`. `-finit-local-zero` because `mesa_estimate_eleliquid`
reads its local `nc(jc_h)` before setting it (found with `-finit-real=snan -ffpe-trap=invalid`): without it the
words of a few mixed-phase boxes depend on what the stack held. The kernel starts every local at zero too.

libm words the reference calls: binary64 `exp`, `log`, `log10`, `pow`, `acos`, `cos`; binary32 `expf`, `logf`,
`powf` (the section bounds the harness computes); libgcc `__powidf2`, `__powisf2`. No -O0 object has a libmvec
`_ZGV*` symbol.

`cases/` holds every box run in a fresh process (gfortran's zeroed static data, as WRF's first box sees it), one file
per array with the box the last dimension.
`sequential/` holds the same boxes run in turn in one process, as WRF's column loop calls them; the two differ
only in boxes with an empty section, through the stale `kg` that `equilibrium` reads (see
`woof_wrfchem_pnnl/mosaic.py`).

The 168 boxes (`run_mosaic.F90`) execute 85 % of the lines of the translated routines (7539 of 8822, gfortran
--coverage on the oracle). The routines never entered are those of calcium carbonate (`ASTEM_flux_wet_case1`,
`ASTEM_flux_dry_case1`: no calcium in these packages), the wet acid equilibration for ammonia-free particles
(`equilibrate_acids` and the three it calls, with `cubic`), `ASTEM_flux_wet_case3a`, `ASTEM_flux_mix_case4b`,
the solid and tiny NH4NO3/NH4Cl degassing (`degas_solid_*`, `degas_tiny_*`), `absorb_tiny_hcl` and
`dhr_approx`.
