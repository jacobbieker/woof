# BEIS 3.1.4 biogenic emission oracle provenance

WRF v4.8.1 (pb:/mnt/NVME2/woof-work/fortran/src/WRF-4.8.1).  `share/module_model_constants.F`,
`chem/module_data_radm2.F`, `chem/module_data_sorgam.F`, `chem/module_bioemi_beis314.F` and
`chem/module_emissions_anthropogenics.F` are compiled whole and unchanged; `aerosols_sorgam_init` and
`sorgam_addemiss` are copied byte for byte from `chem/module_aerosols_sorgam.F`
(`tools/chem_wrf471_oracle/bioemi/routines.list`) because add_biogenics USEs that module.  Nothing is
edited.  Each file is sha256-checked against `optional/wrfchem_pnnl/oracle/beis/SOURCES.sha256` before
compilation.  `stub_beis.F90` supplies only the Registry-generated `module_state_description` /
`module_configure` (radm2sorg chem rows, every chem_opt selector, bio_emiss_opt = 2) and stubs for
branches no case reaches.  The oracle lives in the optional package because `module_bioemi_beis314.F`'s
`getpar` is SMOKE code under an MCNC copyright that points at a COPYRIGHT file WRF does not carry.

Reference compiler: GNU Fortran (Ubuntu 15.2.0-16ubuntu1) 15.2.0.  Reference libc: Ubuntu GLIBC
2.43-2ubuntu2.4 (docker image `wesely-oracle:u2604`, ubuntu:26.04 + gfortran).  glibc 2.41 replaced tanf,
atanf and acosf with CORE-MATH's correctly rounded versions, which is what WOOF's device libm
(woof/core/kernels/glibc_trig_flt32.cuh, transcribed from glibc 2.43) carries; built against glibc 2.39 the
same unmodified WRF code differs from it by one ulp in the solar zenith angle of a few columns per case
(through calc_zenithb's tanf/atanf/acosf), and so in their isoprene.  expf, powf, sinf and cosf are the same in
both.  Flags: `-O0 -cpp -DEM_CORE=1 -DNMM_CORE=0
-DRWORDSIZE=4 -DIWORDSIZE=4 -DDWORDSIZE=8 -DLWORDSIZE=4 -DWRF_CHEM=1 -ffree-form
-ffree-line-length-none -fallow-argument-mismatch`.  libm words the -O0 objects call: `expf`, `sinf`,
`cosf`, `tanf`, `atanf`, `acosf` and `powf` (getpar's `(2.*ot)**0.3` and `(...)**0.666667`); `SQRT`
is the inline sqrtss; integer powers (`ec**2`, `yt**2`, `cw**2`, `sw**2`, `(tan(pepsi/2))**2`) are
inline products.  `__powisf2` comes from aerosols_sorgam_init (not on this path).  No -O0 object has
a libmvec `_ZGV*` symbol; the positive control produced one.  Driver:
`optional/wrfchem_pnnl/oracle/beis/run_beis.F90`.

Eight cases on 24 x 10 columns (2 levels), chem_opt = 2 (RADM2SORG), as (julday, gmt, curr_secs,
dtstep): (1, 0, 0, 60), (90, 6.5, 3725.25, 30), (91, 12, 43199.5, 90), (120, 18, 1800.125, 120),
(200, 23.75, 7200.75, 45), (304, 3, 86399.5, 20), (305, 15.25, 100.5, 75), (365, 21, 50000.25, 150).
julday is chem_driver's 0-based ijulian; growseason() stops WRF at 0, so no case uses it.  Written per
case: every input (lowest level for t_phy, p_phy, rho_phy, dz8w; the 17 sebio_* stacked as `sebio`
(nx, ny, 17) in run_beis.F90's se_names order, the three NO inputs as `noag`); `gmtp`; all 18 `ebio_*`
fluxes stacked as `ebio` (nx, ny, 18) in the subroutine's argument order; and the lowest level of the 13 rows add_biogenics'
BEIS314 case touches (`rows`, chem indices p_x: iso oli xyl hc3 olt ket ald hcho eth ora2 co no ol2)
as (nx, ny, nrows) before (`chem_in`) and after one and two adds.  Flags (1 = holds word for word):
`upper_unchanged` (level 2 of every row equals chem_in), `rest_unchanged` (the lowest level of every
other row equals chem_in).  Both are 1 in every case.
