# Guenther biogenic emission oracle provenance

WRF v4.8.1 (pb:/mnt/NVME2/woof-work/fortran/src/WRF-4.8.1, README "WRF Model
Version 4.8.1").  `share/module_model_constants.F`, `chem/module_data_radm2.F`,
`chem/module_data_sorgam.F`, `chem/module_bioemi_simple.F` and
`chem/module_emissions_anthropogenics.F` are compiled whole and unchanged.
`aerosols_sorgam_init` and `sorgam_addemiss` are copied byte for byte from
`chem/module_aerosols_sorgam.F` (`routines.list`), because add_biogenics USEs
that module.  Nothing is edited.  Each file is sha256-checked against
`tools/chem_wrf471_oracle/bioemi/SOURCES.sha256` before compilation.  All of
them except `module_emissions_anthropogenics.F` are byte-identical in v4.7.1,
and that file's add_biogenics is unchanged there.
`stub_bioemi.F90` supplies only the Registry-generated
`module_state_description` / `module_configure` (radm2sorg chem rows,
bio_emiss_opt = 1) and stubs for branches no case reaches.

Reference compiler: GNU Fortran (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0.
Reference libc: Ubuntu GLIBC 2.39-0ubuntu8.9 (docker image `noah-oracle:u2404`).
Flags: `-O0 -cpp -DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4
-DDWORDSIZE=8 -DLWORDSIZE=4 -DWRF_CHEM=1 -ffree-form -ffree-line-length-none
-fallow-argument-mismatch`.  libm words the reference calls: `expf` (biogen)
and `__powisf2` (aerosols_sorgam_init, not on this path).  No -O0 object
has a libmvec `_ZGV*` symbol; the positive control produced one.
Driver: `tools/chem_wrf471_oracle/bioemi/run_bioemi.F90`.

Rebuild:

```sh
docker run --rm -u $(id -u):$(id -g) -v /path/to/WRF-4.8.1:/wrf:ro -v "$PWD":/repo -v /path/to/build:/build \
    -w /repo noah-oracle:u2404 \
    bash tools/chem_wrf471_oracle/bioemi/build.sh /wrf /build/bioemi /build/bioemi/fixtures
```

then copy `/path/to/build/bioemi/fixtures/bioemi/*` here.  Only the oracle's
numeric output is committed here.  The build writes `oracle-sha256sums.txt`,
and the test checks it.
