# GOCART background oxidant oracle provenance

WRF v4.8.1 (tag commit e209f84a1a811424990a8f2f373a0b77c0d35f0d).
`chem/convert_emiss.F` lines 382-460 (the read of prep_chem_sources'
`wrf_gocart_backg`) and 496-602 (the log10-pressure interpolation of OH,
H2O2 and NO3 onto the WRF levels) are copied byte for byte into two include
files by `tools/chem_wrf481_oracle/gocart_bg/build.sh`, which checks both
sources against `SOURCES.sha256` and the first and last text of each range.
`share/module_model_constants.F` (g, r_d) is compiled whole.
`stub_gocart_bg.F90` supplies only the grid/config types and the namelist
getters (base_pres 100000 Pa, p_top_requested from `dims.txt`).  These are
the fields convert_emiss.exe writes to `wrfchemi_gocart_bg_d<nn>` and
real.exe copies into wrfinput (main/real_em.F:542-546).

Reference compiler: GNU Fortran (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0.
Reference libc: Ubuntu GLIBC 2.39-0ubuntu8.9 (docker image `noah-oracle:u2404`).
Flags: `-O0 -cpp -DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4
-DDWORDSIZE=8 -DLWORDSIZE=4 -DWRF_CHEM=1 -ffree-form -ffree-line-length-none
-fconvert=big-endian -frecord-marker=4` (WRF's gfortran BYTESWAPIO, so the
unformatted file is read big-endian as WRF reads it).  libm words the
reference calls: `expf`, `log10f`, `powf` (`**0.5`).  No object has a
libmvec `_ZGV*` symbol.

Inputs are synthetic (`tools/chem_wrf481_oracle/gocart_bg/make_cases.py`,
seeded): no GEOS-Chem, GMI or prep_chem_sources data is committed.
case1: 8 x 7 x 20, p_top 5000 Pa, terrain 0-3500 m.  case2: 6 x 5 x 30,
p_top 10000 Pa, terrain -40-5200 m, lowest GOCART level at sigma 0.95 so
the lowest model levels are extrapolated.  case3: 5 x 4 x 40, p_top
2000 Pa.  Each case holds the inputs (dims.txt, znu.f32, ht.f32,
wrf_gocart_backg) and the oracle's output (backg_*.f32, pb.f32: float32,
(nz, ny, nx) C order).

Rebuild:

```sh
python tools/chem_wrf481_oracle/gocart_bg/make_cases.py /path/to/cases
docker run --rm -u $(id -u):$(id -g) -v /path/to/WRF-4.8.1:/wrf:ro -v "$PWD":/repo -v /path/to:/work \
    -w /repo noah-oracle:u2404 \
    bash tools/chem_wrf481_oracle/gocart_bg/build.sh /wrf /work/build /work/cases
```

then copy each case's files here and regenerate `oracle-sha256sums.txt`
(`sha256sum case*/*`); the test checks it.
