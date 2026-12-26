# MEGAN v2.04 biogenic emission oracle provenance

WRF v4.8.1 (pb:/mnt/NVME2/woof-work/fortran/src/WRF-4.8.1, README "WRF Model
Version 4.8.1").  `share/module_model_constants.F`, `chem/module_data_radm2.F`,
`chem/module_data_sorgam.F`, `chem/module_data_megan2.F`,
`chem/module_data_mgn2mech.F`, `chem/module_bioemi_megan2.F` and
`chem/module_emissions_anthropogenics.F` are compiled whole and unchanged.
`aerosols_sorgam_init` and `sorgam_addemiss` are copied byte for byte from
`chem/module_aerosols_sorgam.F` (`tools/chem_wrf471_oracle/bioemi/routines.list`),
because add_biogenics USEs that module.  Nothing is edited.  Each file is
sha256-checked against `tools/chem_wrf481_oracle/megan/SOURCES.sha256` before
compilation.  `stub_megan.F90` supplies only the Registry-generated
`module_state_description` / `module_configure` (radm2sorg chem rows, every
chem_opt selector, bio_emiss_opt = 3) and stubs for branches no case reaches.

Reference compiler: GNU Fortran (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0.
Reference libc: Ubuntu GLIBC 2.39-0ubuntu8.9 (docker image `noah-oracle:u2404`).
Flags: `-O0 -cpp -DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4
-DDWORDSIZE=8 -DLWORDSIZE=4 -DWRF_CHEM=1 -ffree-form -ffree-line-length-none
-fallow-argument-mismatch`.  libm words module_bioemi_megan2.o calls: `expf`
(GAMMA_TISOP, GAMMA_TNISP), `sinf` and `cosf` (SOLARANGLE, GAMMA_P's Ptoa) and
`powf` (SOLARANGLE's `sindelta**2.`, a real exponent, called, not folded);
`SQRT` is the inline sqrtss; `LAI**2` and `PHI**2` are inline products;
`SIN(0.40907)` is folded at compile time to binary32 0.39775621891021728515625.
`__powisf2` comes from aerosols_sorgam_init (not on this path).  No -O0
object has a libmvec `_ZGV*` symbol; the positive control produced one.
Driver: `tools/chem_wrf481_oracle/megan/run_megan.F90`.

Six cases on 24 x 10 columns (2 levels), chem_opt = 2 (RADM2SORG):
(julday, month, gmt, curr_secs, dtstep, ktau) = (180, 6, 0, 0, 60, 1),
(15, 1, 6.5, 3725.25, 30, 7), (200, 7, 12, 43199.5, 90, 3),
(330, 11, 18, 1800.125, 120, 2), (59, 2, 23.75, 7200.75, 45, 5),
(365, 12, 23.75, 86399.5, 20, 10).  Inputs, e_bio and chem are written for
the 15 rows MEGAN's RADM2 branch can touch (`rows`, chem indices p_x:
iso oli hc3 olt ket ald hcho eth ora2 co no ol2 hc5 hc8 ora1), lowest level,
as (nx, ny, nrows); chem after one and two add_biogenics calls.  Flags (1 =
holds word for word): `ebio_rest_zero` (every other e_bio slot is +0.0),
`upper_unchanged` (level 2 of every row equals chem_in), `rest_unchanged`
(the lowest level of every other row equals chem_in).  `tables/` holds
module_data_megan2's tables and the RADM2 map after get_megan2radm2_table.
`curr_secs` is an f8 scalar (tools/chem_wrf481_oracle/megan/oracle_io.F90).

Rebuild:

```sh
docker run --rm -u $(id -u):$(id -g) -v /path/to/WRF-4.8.1:/wrf:ro -v "$PWD":/repo -v /path/to/build:/build \
    -w /repo noah-oracle:u2404 \
    bash tools/chem_wrf481_oracle/megan/build.sh /wrf /build/megan /build/megan/fixtures
```

then copy `/path/to/build/megan/fixtures/megan/*` here.  The build writes
`oracle-sha256sums.txt`, and the test checks it.
