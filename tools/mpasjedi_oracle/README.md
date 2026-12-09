# MPAS-JEDI 4.0.1 oracle (H0, partial)

CPU-only MPAS-JEDI reference for the hex 3D-Var/4D-Var program, built on pb in
`jcsda/docker-gnu-openmpi-dev:1.9` (spack-stack 1.9, gfortran 13.3, OpenMPI 5.0.5;
digest pinned in `build.sh`). Tree: `/mnt/NVME1/woof-work/mpasjedi/` (never NVME2; ~25 GB
plus ~70 MB per dump run). Nothing from the build is committed.

## Pins (`PINS.txt`, resolved SHAs)
mpas-bundle 4.0.1 de74d32; mpas-jedi 4.0.1 7047ef5 (the bundle follows the moving branch
`release/4.0.1`; `build.sh` pins the tag commit); oops 1.13.0; saber 1.13.0; ufo 28e9c14;
ioda 2.12.0; vader 1.10.0; CRTMv3 v3.1.4; MPAS v8.4.1; test data mpas-jedi-data 4.0.0,
ufo-data 1.13.0, ioda-data 2.12.0 (public git-lfs). MPAS v8.4.1 is the DA-side pin only (hex
parity is v8.4.2; the oracle compares B, H, the variable change and the minimiser, not the model).

## Licences
oops, saber, vader, ufo, ioda, mpas-jedi: Apache-2.0. MPAS: BSD-3 style. CRTMv3 v3.1.4: CC0 /
public domain (its LICENSE is the CRTM v2.4.0 CC0 text; README says "Public Domain"), so
CRTMv3 v3.1.4 is acceptable (R10). No source is vendored or patched in this repo.

## Scripts
- `build.sh [ROOT]`: ecbuild + `make -j12`. Two deviations from a plain build, both needed with this container:
  `-Wl,--no-as-needed -lgfortran` (libesmf.a link) and the saber library at `-O0` (see H0b).
- `run_ctest.sh [ROOT]`: runs the 61 `mpasjedi_*` ctests one at a time, writes `ROOT/ctest-results.tsv`.
  A failing test that wrote a complete `.run.ref` matching `.ref` under OOPS's `compare.py` (1e-8 / 0) would be
  reported `PASS (exit crash in finalizer)`; none occurred (the crashes happen before the output is complete).
- `dump.sh [ROOT] [OUT]`: re-runs the passing tests that H1+ compare against and harvests the 17-digit
  `.run.ref` (J, Jb, Jo per obs space, per outer loop; OOPS prints full precision, so no source patch), the
  analysis/increment/Dirac states, H(x) (`obsout_*`) and GeoVaLs (`geoval_out_*`), plus `manifest.sha256`.
- `dump_h1.sh [ROOT] [OUT]` (H1, `woof.hex.var`): runs the YAMLs in `h1/` from the ctest directory: K K^T
  Diracs through `MPASstatic` + `Control2Analysis` (psi/chi, pseudo-RH, u/v; `dirac_id` holds the deltas) and
  `3dvar_bumpcov` with one outer loop writing its increment before `add_incr`. Needs `run_ctest.sh`'s
  `Data/bump` files. Default OUT is `ROOT/dumps/h1`; two runs give the same manifest.
- `dump_h2a.sh [ROOT] [OUT]` (H2a, `woof.hex.var` GeoVaLs and UFO operators): runs `h2a/hofx3d_h2a.yaml`
  (the `hofx3d` ctest's head, six obs spaces, each with a `GOMsaver` and obsout) twice, the first run writing
  its `.ref`. `h2a/dump_f64.cc`, built in the container and loaded with `LD_PRELOAD`, also writes H(x)
  (`ioda::ObsVector::save`), the GeoVaLs (`ufo::GeoVaLs::write`) and every barycentric stencil in binary64,
  which IODA and the GeoVaLs writer store as binary32. Default OUT is `ROOT/dumps/h2a`; two runs give the same
  manifest (27 files).

## Reproducibility
Two `dump.sh` runs (1 MPI task, `OMP_NUM_THREADS=1`) give identical manifests (61 files, 9 tests). Raw netCDF
bytes are not stable (random `file_id` attribute), and `.run` logs hold timings, so the manifest hashes `ncdump`
text minus `file_id`/`history` for netCDF and raw bytes for the `.run.ref` text.

## What H1-H3 need
`3dvar_bumpcov`, `hofx3d` and `dirac_bumpcov` (plus `linvarcha`, `3dfgat`, `4dfgat`): all PASS.

## Results (39 PASS, 22 FAIL, 0 PASS-exit-crash)
Two stack problems with this container: the container's eckit 1.28 / fckit 0.13 / atlas 0.40 replace the bundle's
pinned eckit 1.24.4 / fckit 0.11 / atlas 0.34 (oops 1.13 needs eckit >= 1.28 and atlas >= 0.35, so the pins
cannot build; the older `skylab-v8` image fails the same way). With gfortran 13 the BUMP/saber code then
segfaults in an fckit finalizer, or hangs at exit (saber at -O0 fixes `dirac_bumpcov` and `3dvar_bumpcov`;
`-O1` for everything does not help). The geometry tests abort with ESMF "Object being used after deletion"
(external ESMF from the container; MPAS's internal ESMF did not compile with gfortran 13).

**Follow-up "H0b: BUMP finalizer crash"** (needed before H7, EnVar/hybrid): fix the FAIL rows below.

| ctest (mpasjedi_) | result |
|---|---|
| coding_norms | PASS |
| geometry | FAIL |
| state | PASS |
| model | PASS |
| increment | PASS |
| errorcovariance | PASS |
| linvarcha | PASS |
| geometry_iterator_2d_2pe | FAIL |
| geometry_iterator_3d_2pe | FAIL |
| getvalues | PASS |
| obslocalization | PASS |
| obslocalization_vertical | PASS |
| obslocalizations | PASS |
| forecast | PASS |
| hofx3d | PASS |
| hofx3d_nbam | PASS |
| hofx4d | PASS |
| hofx4d_pseudo | PASS |
| convertstate | PASS |
| converttostructuredgrid_latlon | PASS |
| parameters_bumpcov | FAIL |
| parameters_bumploc | FAIL |
| parameters_bumploc_regional | FAIL |
| parameters_diffusion | PASS |
| gen_ens_pert_B | PASS |
| dirac_bumpcov | PASS |
| dirac_bumploc | FAIL |
| dirac_diffusion_duplicated | PASS |
| dirac_diffusion_univariate | PASS |
| dirac_noloc | PASS |
| process_perts_spectral | PASS |
| dirac_spectral_loc | PASS |
| 3dvar | PASS |
| 3dvar_bumpcov | PASS |
| 3dvar_bumpcov_nbam | PASS |
| 3dfgat_cda | PASS |
| 3denvar_bumploc | FAIL |
| 3denvar_multi_resolution | FAIL |
| 3denvar_multi_resolution_regional | FAIL |
| 3denvar_amsua_allsky | FAIL |
| 3denvar_amsua_bc | FAIL |
| 3dhybrid_bumpcov_bumploc | FAIL |
| 3dfgat | PASS |
| 3dfgat_pseudo | PASS |
| 4denvar_ID | PASS |
| 4denvar_VarBC | FAIL |
| 4denvar_VarBC_nonpar | FAIL |
| 4denvar_bumploc | FAIL |
| 4dhybrid_bumpcov_bumploc | FAIL |
| 4dfgat | PASS |
| 4dfgat_cda | PASS |
| eda_3dhybrid | FAIL |
| rtpp | FAIL |
| ens_mean_variance | PASS |
| letkf_3dloc_4pe | PASS |
| lgetkf_4pe | PASS |
| forecast_2pe | PASS |
| parameters_bumpcov_2pe | FAIL |
| parameters_bumploc_2pe | FAIL |
| 3dvar_2pe | PASS |
| 3dhybrid_bumpcov_bumploc_2pe | FAIL |
